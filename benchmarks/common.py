"""
Shared building blocks for every benchmark, profiling script and test.

WHY THIS FILE EXISTS
    If each script loaded the model, built its inputs and timed things in its own
    way, their numbers couldn't be compared. Putting all of that here means every
    script measures the same thing the same way.

WHAT'S IN IT
    load_model()    -> the trained ResNet-50, on the GPU, in eval mode
    prepare()       -> optionally applies two speed-ups: channels_last and torch.compile
    make_input()    -> a fake batch of images (random numbers) of a given size
    forward()       -> one forward pass, optionally with mixed precision (AMP)
    time_forward()  -> times forward() correctly on a GPU and returns stats
    env_info()      -> which GPU / PyTorch / CUDA produced the numbers

KEY IDEAS FOR BEGINNERS
    * The GPU runs asynchronously. When Python calls model(x), PyTorch only *queues*
      the work on the GPU and returns almost immediately. To time the real work you
      must call torch.cuda.synchronize(), which waits until the GPU has finished.
    * Warm-up: the first few runs are slow (cuDNN picks algorithms, memory gets
      allocated, kernels get loaded). We run those first and don't time them.
    * Median instead of mean: one random slow run (e.g. Windows doing something in
      the background) would drag a mean up; the median ignores outliers like that.
"""
import os, time, statistics
import torch
from foodClassifier.model import get_model
from foodClassifier.predict import CLASSES

# Absolute paths, so the scripts work no matter which folder you run them from.
# __file__ is this file; two dirname() calls go up benchmarks/ -> repo root.
REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "best_resnet.pt")
DEVICE     = torch.device("cuda")   # these benchmarks only make sense on a GPU

# Maps the --amp command-line choice to the number type autocast should use.
#   none -> normal 32-bit floats (FP32)
#   fp16 -> 16-bit floats: half the memory, and Tensor Cores make them much faster
#   bf16 -> "brain float" 16-bit: same range as FP32, less precision; needs an Ampere+ GPU
AMP_DTYPES = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_model():
    """Build the ResNet, load the trained weights, move it to the GPU, switch to eval mode."""
    model = get_model("resnet", num_classes=len(CLASSES))
    # weights_only=True is the safe way to load: it refuses to run arbitrary pickled code.
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    # .eval() turns off dropout and makes BatchNorm use its stored statistics,
    # which is what you want at inference time.
    return model.to(DEVICE).eval()


def prepare(model, channels_last=False, compile_mode=None):
    """Apply optional speed-ups to a loaded model.

    channels_last:
        Images are normally stored as [Batch, Channels, Height, Width] ("NCHW").
        channels_last stores them as NHWC in memory instead (the shape you see stays the
        same; only the order of the numbers in memory changes). Tensor Cores on
        modern GPUs prefer NHWC, so convolutions can get faster, especially with fp16.

    compile_mode:
        torch.compile traces the model and generates fused GPU kernels, e.g. it merges
        "batch norm + add + ReLU" into one kernel instead of three, which saves trips
        to GPU memory. Needs Triton, so it only works on Linux (i.e. Colab), not Windows.
        Modes: "default", "max-autotune" (tries many kernel variants, slow to compile),
        "reduce-overhead" (uses CUDA graphs to cut Python/launch overhead at small batches).
    """
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    if compile_mode:
        model = torch.compile(model, mode=None if compile_mode == "default" else compile_mode)
    return model


def make_input(batch_size, channels_last=False):
    """A batch of random 224x224 RGB 'images' created directly on the GPU.

    For speed measurements the pixel values don't matter (a ResNet does the same
    amount of work for any image), so random data is fine and avoids disk I/O.
    The input must use the same memory format as the model, otherwise PyTorch
    converts it on every call and you'd be measuring that conversion too.
    """
    x = torch.randn(batch_size, 3, 224, 224, device=DEVICE)
    return x.to(memory_format=torch.channels_last) if channels_last else x


def forward(model, x, amp="none"):
    """Run the model once, optionally inside autocast (mixed precision).

    torch.autocast doesn't convert the whole model to 16-bit. It picks per operation:
    convolutions and matrix multiplies run in fp16/bf16 (fast), while numerically
    sensitive ops like softmax stay in fp32 (accurate). That's why it's called *mixed*
    precision.
    """
    dtype = AMP_DTYPES[amp]
    if dtype is None:
        return model(x)
    with torch.autocast("cuda", dtype=dtype):
        return model(x)


@torch.no_grad()   # decorator: no gradients are tracked inside, which saves memory and time
def time_forward(model, x, amp="none", warmup=20, iters=100):
    """Time `iters` forward passes after `warmup` untimed ones.

    Returns:
        median_ms         typical time for one forward pass of the whole batch
        p90_ms            90th percentile: 90% of runs were at least this fast
                          (shows how bad the slow runs get)
        throughput_img_s  images per second = batch size / median time
    """
    for _ in range(warmup):
        forward(model, x, amp)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()          # GPU calls are async: without these two syncs
        t0 = time.perf_counter()          # you'd only time how long it takes to *queue*
        forward(model, x, amp)            # the work, not how long it takes to run
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)   # seconds -> milliseconds
    times.sort()
    median = statistics.median(times)
    return {"median_ms": median, "p90_ms": times[int(len(times) * 0.9) - 1],
            "throughput_img_s": x.shape[0] / (median / 1000)}


def env_info():
    """Record what hardware/software produced a result, saved with every result row.
    Numbers from a laptop RTX 4060 and a Colab T4 are not comparable, and this is
    how you tell them apart later."""
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
