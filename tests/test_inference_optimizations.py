r"""
Check that the speed optimizations don't change what the model predicts.

WHY THIS FILE EXISTS
    fp16/bf16 use fewer bits per number and torch.compile rewrites the computation,
    so the outputs change very slightly. Usually that doesn't change the predicted
    class, but you have to check rather than assume. A speed-up that quietly costs
    accuracy isn't a real speed-up. These tests run all 2,500 validation images
    through each optimized version and compare against the plain FP32 model.

HOW TO RUN (from the repo root)
    $env:FOOD101_VAL_DIR = "C:\Users\ffati\OneDrive\Desktop\Programming\Datasets\food-101"
    python -m pytest tests -q
    (Use `python -m pytest`, not bare `pytest`: it puts the repo root on the import
    path so `import benchmarks...` works.)

HOW PYTEST WORKS (BRIEFLY)
    * pytest finds files named test_*.py and runs every function named test_*.
    * A test passes if it finishes without an `assert` failing.
    * A "fixture" (@pytest.fixture) is setup code pytest runs for you; a test asks for
      it by naming it as a parameter. scope="module" means it runs once and the
      result is shared by every test in this file.
    * @pytest.mark.parametrize runs the same test once per row of arguments.
    * skipif/skip mark a test as skipped (not failed) when it can't run here.
"""
import os
import pytest, torch
from torch.utils.data import DataLoader
from foodClassifier.data import Food101Subset, get_validation_transforms
from foodClassifier.predict import CLASSES
from benchmarks.common import load_model, prepare, forward

# Where the images are. Read from an environment variable, so the same file works
# on your laptop and on Colab without editing paths.
DATA_DIR = os.environ.get("FOOD101_VAL_DIR")

# pytestmark applies these skip conditions to every test in the file.
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
    pytest.mark.skipif(not DATA_DIR, reason="set FOOD101_VAL_DIR to the 10-class val subset"),
]
DOCUMENTED_ACC = 86.4   # fp32 validation accuracy recorded during training (food-cnn.ipynb)

# Minimum share of images whose top-1 prediction must match FP32.
# bf16 keeps only 8 bits of precision (fp16 keeps 11), so its rounding is ~8x coarser
# and flips more near-tied predictions. Measured on the RTX 4060 (2,500 images):
#   fp16 -> 99.92% agreement (2 changed),  bf16 -> 99.00% (25 changed: 12 fixed, 7 broke)
# with accuracy unchanged or slightly higher for both. So bf16 gets a lower agreement bar;
# the accuracy check below stays equally strict for every variant.
MIN_AGREEMENT = {"none": 0.995, "fp16": 0.995, "bf16": 0.985}


@torch.no_grad()
def predict_all(model, amp="none", channels_last=False):
    """Run every validation image through `model`.
    Returns (predicted class for each image, true class for each image)."""
    ds = Food101Subset(DATA_DIR, CLASSES, split="test", transform=get_validation_transforms(224))
    preds, labels = [], []
    for x, y in DataLoader(ds, batch_size=64, num_workers=2):
        x = x.cuda()
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        preds.append(forward(model, x, amp).argmax(1).cpu())   # argmax(1) = predicted class index
        labels.append(y)
    return torch.cat(preds), torch.cat(labels)   # join the per-batch results into one tensor


@pytest.fixture(scope="module")
def baseline():
    """Predictions of the plain FP32 model: the reference everything is compared to."""
    return predict_all(load_model())


def accuracy(preds, labels):
    """Percent of images where the predicted class equals the true class."""
    return 100 * (preds == labels).float().mean().item()


def test_baseline_reproduces_documented_accuracy(baseline):
    """Sanity check of the setup: the right checkpoint + the right data should give
    the accuracy measured during training. If this fails, the other tests are
    comparing against the wrong thing (e.g. best_resnet.pt was overwritten)."""
    assert abs(accuracy(*baseline) - DOCUMENTED_ACC) < 0.2   # *baseline unpacks (preds, labels)


# Each row: (channels_last?, AMP type, torch.compile mode). The test below runs once per row.
@pytest.mark.parametrize("cl,amp,compile_mode", [
    (True,  "none", None),
    (False, "fp16", None),
    (True,  "fp16", None),
    (True,  "bf16", None),
    (True,  "fp16", "default"),
])
def test_optimized_model_matches_baseline(baseline, cl, amp, compile_mode):
    """Two checks for each optimized variant:
      1. agreement: at least MIN_AGREEMENT[amp] of images (99.5%, or 98.5% for bf16)
         get the SAME predicted class as FP32.
         Catches individual predictions changing.
      2. accuracy: overall accuracy within 0.5 percentage points of FP32.
         Confirms the overall result held up.
    """
    if compile_mode and os.name == "nt":   # os.name == "nt" means Windows
        pytest.skip("torch.compile's GPU backend (Triton) isn't supported on native Windows")
    if amp == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("this GPU has no native bf16 (e.g. Colab's T4)")
    base_preds, labels = baseline
    preds, _ = predict_all(prepare(load_model(), cl, compile_mode), amp, cl)
    agreement = (preds == base_preds).float().mean().item()
    assert agreement >= MIN_AGREEMENT[amp], f"only {agreement:.2%} of top-1 predictions match fp32"
    assert abs(accuracy(preds, labels) - accuracy(base_preds, labels)) <= 0.5
