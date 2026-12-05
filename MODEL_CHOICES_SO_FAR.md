# Model Choices So Far

This file is a working reference for the model-related choices that already exist in the project.
It is meant to support later writing about the project by showing what was added, how it was added, and why it was added.

## What Has Been Added So Far

- A Basic CNN baseline.
- A deeper CNN variant.
- A ResNet transfer-learning option.
- A prediction script that loads a saved checkpoint and returns top-k class probabilities.
- Training code that handles device placement, history tracking, checkpoint saving, and plotting.
- Notebook cells that test each model and load saved `.pt` weights for later comparison.
- A GPU profiling and benchmarking setup for the served ResNet model (see "GPU Inference Profiling").

## Model Additions

### Basic CNN

What was added:
- A small convolutional baseline for food classification.

How it was added:
- Implemented as `BasicCNN` in `foodClassifier/model.py`.
- Uses four Conv-BatchNorm-ReLU-MaxPool blocks.
- Uses adaptive average pooling and a small fully connected head.
- Exposed through `get_model("basic", num_classes=10)`.
- Tested in the notebook with a dummy input tensor and parameter-count printout.

Why it was added:
- Gives a simple from-scratch baseline.
- Makes it easier to understand the effect of each layer.
- Provides a reference model before trying larger architectures.

### Deep CNN

What was added:
- A deeper version of the baseline CNN.

How it was added:
- Implemented as `DeepCNN` in `foodClassifier/model.py`.
- Extends the feature extractor to five convolution blocks.
- Uses a wider classifier head with more hidden units.
- Exposed through `get_model("deep", num_classes=10)`.
- Tested in the notebook the same way as the basic model.

Why it was added:
- Lets the project compare a deeper from-scratch model against the baseline.
- Helps show whether extra capacity improves validation performance.
- Gives a second architecture that still matches the same training pipeline.

### ResNet Transfer Model

What was added:
- A transfer-learning model based on pretrained ResNet-50 weights.

How it was added:
- Implemented as `ResNetTransfer` in `foodClassifier/model.py`.
- Loads pretrained ImageNet weights.
- Freezes the backbone parameters first.
- Replaces the final classifier with a custom head for the food classes.
- Adds an `unfreeze_backbone()` helper for later fine-tuning.
- Exposed through `get_model("resnet", num_classes=10)`.
- Tested in the notebook with a larger `224x224` input size.

Why it was added:
- Gives a stronger comparison point than training only from scratch.
- Reuses visual features that are already useful for image classification.
- Makes it possible to fine-tune later instead of retraining everything from zero.

## Training And Evaluation Choices

### Separate training and validation flow

What was added:
- Training and validation are split into separate functions.

How it was added:
- `train()` handles only the training loop.
- `run_validation()` handles validation later in the notebook.
- Separate plot functions were added for training history and validation history.

Why it was added:
- Lets the notebook show training output first and validation output later.
- Makes the project easier to explain step by step.
- Keeps the training slice and testing slice visually separate.

### Device-aware execution

What was added:
- Automatic CPU/GPU placement for model and batches.

How it was added:
- The training code selects CUDA when available.
- The model and each batch are moved to the same device before the forward pass.

Why it was added:
- Prevents tensor device mismatch errors.
- Lets the same code run on different machines without editing.

### Loss, optimizer, and scheduler

What was added:
- CrossEntropyLoss, Adam, and ReduceLROnPlateau.

How it was added:
- `nn.CrossEntropyLoss()` is used on raw logits.
- `torch.optim.Adam()` updates the weights.
- `ReduceLROnPlateau` lowers the learning rate when progress stalls.

Why it was added:
- These are strong defaults for a first multi-class image project.
- They make training easier to stabilize and easier to iterate on.

### Checkpoint saving

What was added:
- Best-model saving to separate `.pt` files.

How it was added:
- The notebook uses different save names such as `best_basic.pt`, `best_deep.pt`, and `best_resnet.pt`.
- Saved weights are restored later with `torch.load()` and `load_state_dict()`.

Why it was added:
- Keeps each model’s best weights separate.
- Makes it easy to compare runs later.
- Lets the notebook reload the best version without retraining.

### Prediction script

What was added:
- A standalone `predict.py` module for inference.

How it was added:
- Loads the ResNet model once at module import time.
- Restores weights from `best_resnet.pt`.
- Applies deterministic image preprocessing with resize, center crop, tensor conversion, and ImageNet normalization.
- Accepts either a file path or a PIL image.
- Converts model logits to probabilities and returns the top-k results.
- Includes a CLI entry point for terminal use.

Why it was added:
- Creates a reusable inference path outside the notebook.
- Makes it easier to connect the model to FastAPI later.
- Ensures the input pipeline matches the trained ResNet settings.

### FastAPI inference app

What was added:
- A FastAPI app in `foodClassifier/main.py` for serving predictions to a frontend.

How it was added:
- The API uses the existing ResNet transfer model and `best_resnet.pt` checkpoint.
- It keeps the existing ten-class label order used by training and prediction.
- It uses 224x224 inputs and the shared validation preprocessing function.
- The model is loaded once during the FastAPI lifespan and reused for requests.
- The `/predict` endpoint accepts an image, validates it, and returns top-5 predictions.
- The model path is built from the file location so Uvicorn can be launched from the project root.
- The endpoint accepts JPEG, PNG, and WebP uploads and rejects files larger than 10 MB.
- Uploaded images are converted to RGB before preprocessing so grayscale and transparent images have three channels.
- The response includes one `top` result plus the full `predictions` list for frontend confidence bars.

Why it was added:
- Provides an HTTP interface without changing the model architecture or trained weights.
- Reusing the existing model, labels, checkpoint, and validation transform keeps API results consistent with notebook evaluation and CLI prediction.
- Loading the model during application startup avoids loading the checkpoint for every request.
- Lifespan startup and shutdown provide a clear place to manage the shared model resource.
- CORS is enabled for local frontend development so a separate frontend origin can call the API.
- `async` file reading lets the server handle other requests while waiting for upload data.
- Early file-type and size checks avoid unnecessary image decoding and inference work.

### Inference timing and model loading

What was added:
- Module-level model loading in `predict.py`.

How it was added:
- The checkpoint is loaded once when the module is imported.
- Inference then reuses the same model object for every prediction.

Why it was added:
- Avoids reloading weights on every call.
- Makes CLI and API inference faster.

### Top-k prediction output

What was added:
- Top-k class predictions with confidence values.

How it was added:
- Uses `softmax()` to convert logits into probabilities.
- Uses `topk()` to choose the highest-probability classes.
- Maps class indices back to food labels.

Why it was added:
- Gives readable results for terminal output and later API responses.
- Makes the prediction output easy to compare across images.

## GPU Inference Profiling

### Benchmark harness

What was added:
- `benchmarks/` with a shared harness (`common.py`), an inference benchmark, and three profilers (GPU kernels, DataLoader, single-image request).

How it was added:
- Every script loads the model, builds inputs and times through `common.py`.
- Timing calls `torch.cuda.synchronize()` around each forward pass, discards 20 warm-up runs, and reports the median and p90 of 100 runs.
- Each optimization is a command-line flag, and each configuration runs in its own process.
- Every result row records the GPU, PyTorch, CUDA and cuDNN versions.

Why it was added:
- GPU calls are asynchronous, so timing without synchronize only measures how long it takes to queue the work.
- Warm-up removes one-off costs (cuDNN algorithm search, memory allocation); the median ignores outlier runs.
- Separate processes stop one configuration's settings or compiled kernels from affecting the next.
- Recording the environment keeps laptop and Colab numbers from being mixed up.

### Laptop for development, Colab for the numbers

What was added:
- A split: code, debugging and correctness tests on the laptop (RTX 4060); all reported benchmark numbers on one Colab GPU (L4).

How it was added:
- `scripts/make_val_subset.py` zips only the 2,500 test images of the 10 classes for upload to Colab.
- `notebooks/Food101_Profiling.ipynb` clones the branch and runs every benchmark in one session.

Why it was added:
- All numbers in the results table come from one GPU and one PyTorch version, so they are comparable.
- `torch.compile` needs Triton, which isn't supported on native Windows, so it can only be measured on Linux.
- Debugging locally avoids spending Colab compute on mistakes.
- On Colab, `requirements.txt` must not be installed: it pins CPU-only PyTorch and would replace Colab's GPU build.

### Correctness gate before speed

What was added:
- `tests/test_inference_optimizations.py`, which runs all 2,500 test images through each optimized variant.

How it was added:
- A baseline test reproduces the documented 86.4% FP32 accuracy.
- Each variant must agree with FP32's top-1 prediction on at least 99.5% of images (98.5% for bf16) and stay within 0.5 points of FP32 accuracy.

Why it was added:
- A faster model that gives different answers isn't an improvement.
- The baseline test caught a real problem: re-running the training notebook had overwritten `best_resnet.pt` with an 80.08% model.
- bf16 got a lower agreement bar after measurement: it changed 25 predictions against fp16's 2 (bf16 keeps 8 bits of precision, fp16 11), but accuracy did not drop (86.64% vs 86.44%). The accuracy check stays equally strict for every variant.

### Which optimizations were measured, and in what order

What was added:
- Configurations tested one change at a time: TF32 off (strict FP32), baseline, cuDNN benchmark, channels_last, fp16 autocast, channels_last + fp16, channels_last + bf16, and `torch.compile` in default, max-autotune and reduce-overhead modes.

How it was added:
- `bench_inference.py` flags, run at batch sizes 1, 8, 32 and 128.

Why it was added:
- Batch 1 is what the API sees (one upload at a time); large batches show maximum throughput. Optimizations often help one and not the other.
- The kernel profile showed about half of GPU time in batch norm, add and ReLU, which pointed at kernel fusion (`torch.compile`) as the most promising change.

### What the results led to

- **fp16 over bf16**: same speed at large batches, slower at small ones, and it changes far fewer predictions.
- **channels_last only together with fp16**: alone it gave no gain in FP32; with fp16 it adds about 10% at batch 32–128.
- **cuDNN benchmark not needed for gains**: this model's input shapes don't change, so it gave 1.00×.
- **`torch.compile` with `reduce-overhead` as the best option**: 3.4× at batch 32–128 from fusion, and 4.5× at batch 1 because CUDA graphs remove the CPU cost of launching ~236 kernels per pass. Its first call takes ~13 s to compile.
- **`max-autotune` rejected on the L4**: ~41 s of compiling for no gain, because the GPU has too few SMs for its GEMM tuning.
- **TF32 kept on (PyTorch default)**: 1.25× at batch 32 over strict FP32.

### Not applied to the live deployment

What was decided:
- The FastAPI app and the Render deployment are unchanged.

Why:
- The live Render deployment runs on CPU with CPU-only PyTorch, so these GPU optimizations don't apply to it.
- For large uploads, CPU image decoding and preprocessing already take longer than the forward pass (e.g. 14.6 ms decode + 4.3 ms preprocess against 7.3 ms forward for a 1.2 MB PNG on Colab). Speeding up the model alone wouldn't make those requests much faster.

## Older Facts Worth Preserving

These are smaller implementation details that are still worth remembering when describing the project later.

### Config values moved into the notebook

What was added:
- Notebook-side config loading from `foodClassifier/config.json`.

How it was added:
- The notebook reads the JSON file with `Path` and `json.load()`.
- The values are then passed into `train()` as arguments instead of being read inside `train.py`.

Why it was added:
- Keeps the training module focused on training logic.
- Makes notebook runs easier to customize per model.
- Preserves the project plan in the notebook while keeping the code modular.

### Training loop conventions

What was added:
- The usual PyTorch training pattern: `model.train()`, `optimizer.zero_grad()`, forward pass, loss, backward pass, optimizer step.

How it was added:
- Written into `train_one_epoch()`.
- Batches are moved to the active device before the forward pass.

Why it was added:
- Prevents gradient accumulation from previous batches.
- Makes the training behavior explicit and easy to explain.

### Validation conventions

What was added:
- A separate validation pass with `model.eval()` and `torch.no_grad()`.

How it was added:
- Written into `validate()`.
- Keeps inference-only behavior isolated from the training loop.

Why it was added:
- Makes validation deterministic.
- Reduces memory use and speeds up testing.

### Output for later comparison

What was added:
- Separate training and validation plots and separate `.pt` checkpoints per model.

How it was added:
- `plot_train_history()` and `plot_validation_history()` show the two phases separately.
- Each model saves its own checkpoint name, such as `best_basic.pt` or `best_resnet.pt`.

Why it was added:
- Makes it easier to compare models later in writing.
- Keeps the best learned weights available for reuse.

## What The Notebook Currently Shows

- A data-loading section for the Food-101 subset.
- A basic model check with shape and parameter count output.
- A deep model check with the same style of output.
- A ResNet section using a larger input size.
- A later cell that loads a saved `.pt` checkpoint and restores the model weights.
- A prediction-oriented workflow that can reuse the saved model for later inference work.

## Good Short Summary For Later Writing

The project started with a simple CNN baseline, then added a deeper CNN and a ResNet transfer-learning option for comparison. Each model was added directly in `foodClassifier/model.py`, exposed through `get_model()`, and tested in the notebook with shape checks and parameter counts. The training code was written to handle device placement, optimizer setup, checkpoint saving, and later validation so each model could be compared fairly and its best weights could be saved and reloaded from `.pt` files.
