# Food Classifier — Food-101 CNN + FastAPI + Next.js

A learning-focused project: train CNNs from scratch and via transfer learning in PyTorch on a 10-class subset of Food-101, serve the best model with a FastAPI backend, and classify food photos through a Next.js web app — upload or drag-and-drop an image, hit Classify, and get the top-5 predicted classes with confidence scores. Recent predictions are kept in a local history, stored in the browser.

## Live demo

Try the deployed app: <a href="https://food-classifier-pytorch.vercel.app/">Food Classifier</a>

## Classes

The project trains on a 10-class subset of Food-101 (not all 101 classes, to keep training/debugging fast):

`apple_pie` · `baklava` · `caesar_salad` · `eggs_benedict` · `frozen_yogurt` · `grilled_salmon` · `nachos` · `pizza` · `tacos` · `waffles`

## Project structure

```
foodClassifier/          Python package — models, data, training, inference, API
  model.py                 BasicCNN, DeepCNN, ResNetTransfer + get_model() factory
  data.py                  Food101Subset dataset, train/val transforms, get_dataloaders()
  train.py                 Training/validation loop, checkpointing, history plots
  predict.py               Standalone inference (CLI + importable predict())
  main.py                  FastAPI app — /health and /predict

food-cnn.ipynb            Working notebook: data → model checks → training → evaluation

benchmarks/               GPU inference benchmarks and profilers (see "GPU inference performance")
tests/                    Checks that GPU optimizations keep predictions and accuracy
scripts/                  make_val_subset.py — zips the 10-class test split for Colab
notebooks/                Food101_Profiling.ipynb — the Colab (L4) benchmark run

food-classifier-web/      Next.js (App Router) + TypeScript frontend
  app/page.tsx               Page state/orchestration
  app/components/            UploadZone, ResultsPanel, HistoryPanel
  lib/                       api.ts (backend client), validation.ts, format.ts, history.ts

best_basic.pt              Saved checkpoints (gitignored — trained locally, not in the repo)
best_deep.pt
best_resnet.pt

test_images/               Sample images for manual testing
```

## Models

All three share a common interface (`FoodClassifierBase`) so the same training loop, evaluation code, and inference path work for any of them, selected by name via `get_model(name)`.

| Model | Architecture | Why |
|---|---|---|
| **BasicCNN** | 4× Conv‑BatchNorm‑ReLU‑MaxPool blocks (3→32→64→128→256 channels) + adaptive avg pool + small FC head | A simple from-scratch baseline, chosen to make the effect of each layer easy to reason about before adding complexity. |
| **DeepCNN** | Adds a 5th block (256→512 channels) and a wider FC head (512→1024→classes), with higher dropout | Tests whether more from-scratch capacity actually helps on this dataset, or just overfits. |
| **ResNetTransfer** | Pretrained ResNet-50 (ImageNet weights), backbone **frozen**, with a custom FC head replacing `resnet.fc`; `unfreeze_backbone(layers=N)` is available for later fine-tuning | Reuses image features that are already useful instead of relearning them from only 10 classes' worth of data — the strongest of the three, and the one actually served by the API. |

Each model saves its best checkpoint separately (`best_basic.pt`, `best_deep.pt`, `best_resnet.pt`) via `state_dict()`, so runs can be compared and reloaded without retraining. (`best_model.pt` is a leftover from an early run before per-model save paths were wired up — not part of the active set.)

Training uses `CrossEntropyLoss` + `Adam`, with `ReduceLROnPlateau` halving the learning rate after 3 stagnant epochs on validation accuracy, and early stopping once accuracy plateaus for `patience` epochs. BasicCNN/DeepCNN train at 128×128; ResNetTransfer trains at 224×224 (matching its ImageNet pretraining) and is what `predict.py`/`main.py` load for inference.

## Backend (FastAPI)

`foodClassifier/main.py` loads `best_resnet.pt` once at startup (via the app's `lifespan`) and serves:

- `GET /health` — status, active device (`cuda`/`cpu`), and the class list
- `POST /predict` — accepts an uploaded image (`multipart/form-data`), returns the top prediction plus the full top-5 list with confidences

Upload validation happens before decoding: only `image/jpeg`, `image/png`, and `image/webp` are accepted, and files over 10MB are rejected. Images are converted to RGB so grayscale/transparent uploads don't break the 3-channel input. CORS is fully open (`*`) since this is local-dev only for now.

Inference (`foodClassifier/predict.py`) applies the same preprocessing used for validation during training (`get_validation_transforms()` in `data.py`), so results stay consistent with what training measured. It also has a CLI entry point:

```bash
python -m foodClassifier.predict path/to/image.jpg
```

## GPU inference performance

How fast the served ResNet-50 model runs on a GPU, and which optimizations make it faster. Every optimization was checked against FP32 on all 2,500 test images before being timed: the top-1 prediction must match on ≥99.5% of images (≥98.5% for bf16) and accuracy must stay within 0.5 points of 86.4%.

**Hardware:** NVIDIA L4, PyTorch 2.14.1, CUDA 13.0 (Google Colab).

> **Note:** the live Render deployment runs on **CPU** (`requirements.txt` installs CPU-only PyTorch), so these GPU numbers describe what the model can do on a GPU, not the latency of the live demo.

### Median latency (ms per batch)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| strict_fp32 (TF32 off) | 5.78 | 11.89 | 52.49 | 231.05 |
| baseline (TF32 on) | 6.59 | 7.83 | 41.92 | 194.26 |
| cudnn_bench | 6.79 | 7.53 | 41.35 | 194.32 |
| channels_last | 6.79 | 7.29 | 40.98 | 193.34 |
| amp_fp16 | 7.82 | 7.86 | 19.91 | 100.32 |
| cl_amp_fp16 | 7.67 | 7.59 | 18.06 | 89.87 |
| cl_amp_bf16 | 8.56 | 8.43 | 17.33 | 89.55 |
| compile_default | 3.25 | 3.31 | 12.24 | 56.49 |
| compile_max_autotune | 1.45 | 3.02 | 12.47 | 58.86 |
| compile_reduce_overhead | 1.48 | 2.96 | 12.04 | 56.79 |

All configs after baseline have cuDNN benchmark on; the compile configs also use channels_last + fp16.

### Speed-up vs baseline

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| strict_fp32 | 1.14 | 0.66 | 0.80 | 0.84 |
| cudnn_bench | 0.97 | 1.04 | 1.01 | 1.00 |
| channels_last | 0.97 | 1.07 | 1.02 | 1.00 |
| amp_fp16 | 0.84 | 1.00 | 2.11 | 1.94 |
| cl_amp_fp16 | 0.86 | 1.03 | 2.32 | 2.16 |
| cl_amp_bf16 | 0.77 | 0.93 | 2.42 | 2.17 |
| compile_default | 2.03 | 2.37 | 3.42 | 3.44 |
| compile_max_autotune | 4.54 | 2.59 | 3.36 | 3.30 |
| compile_reduce_overhead | 4.46 | 2.65 | 3.48 | 3.42 |

### Throughput (img/s)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| baseline | 152 | 1022 | 763 | 659 |
| cl_amp_fp16 | 130 | 1054 | 1772 | 1424 |
| compile_reduce_overhead | 677 | 2704 | 2658 | 2254 |

### One-time compile cost (first call, seconds)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| baseline | 0.41 | 0.07 | 0.04 | 0.19 |
| cl_amp_fp16 | 2.93 | 0.97 | 1.03 | 1.40 |
| compile_default | 14.58 | 15.42 | 15.44 | 16.20 |
| compile_max_autotune | 42.25 | 40.66 | 40.86 | 41.02 |
| compile_reduce_overhead | 12.75 | 12.75 | 13.06 | 13.21 |

### GPU time by operation (batch 32, 5 forward passes)

| Operation | baseline (ms) | share | cl_amp_fp16 (ms) | share |
|---|---|---|---|---|
| Convolution | 84.81 | 42.20% | 28.40 | 34.09% |
| Batch norm | 43.18 | 21.48% | 25.76 | 30.92% |
| Add | 37.84 | 18.83% | 13.06 | 15.67% |
| ReLU | 30.61 | 15.23% | 9.97 | 11.97% |
| NCHW→NHWC layout conversion | 13.81 | 6.87% | — | — |
| Max pool | 4.11 | 2.05% | 2.77 | 3.33% |
| Copy (autocast casts) | — | — | 3.23 | 3.88% |
| **Total** | **200.98** | | **83.31** | |

### Takeaways

- **`torch.compile` gives the largest gain** (3.4× at batch 32–128): batch norm, add and ReLU take about half the GPU time, and compile fuses them into fewer kernels.
- **At batch 1 the GPU waits on the CPU** to launch ~236 kernels per forward pass. CUDA graphs (`reduce-overhead`) remove that cost: 6.59 → 1.48 ms. fp16 alone doesn't help at batch 1.
- **fp16 + channels_last is the best setting without compile** (2.3× at batch 32). cuDNN benchmark and channels_last alone change nothing.
- **`max-autotune` isn't worth it on the L4**: 41 s of compiling for no gain, because the L4 has too few SMs for its GEMM tuning.

### Profiler traces (batch 32, one forward pass)

Top: CPU thread issuing work. Bottom: GPU stream running kernels.

Baseline (FP32/TF32):
![Baseline trace](benchmarks/perfetto_traces/baseline_bs32_trace.png)

channels_last + fp16:
![channels_last + fp16 trace](benchmarks/perfetto_traces/best_bs32_trace.png)

### Reproduce

```bash
python -m benchmarks.bench_inference --name baseline
python -m benchmarks.bench_inference --name compile_reduce_overhead --cudnn-benchmark --channels-last --amp fp16 --compile reduce-overhead
python -m benchmarks.profile_inference --name baseline_bs32
FOOD101_VAL_DIR=/path/to/food101_val10 python -m pytest tests -q
```

The full Colab run is in `notebooks/Food101_Profiling.ipynb`, raw results in `benchmarks/results/inference_colab_l4.jsonl`, and every measurement (including the RTX 4060 laptop runs, single-image and DataLoader profiles) in [`PROFILING_RESULTS.md`](PROFILING_RESULTS.md).

## Frontend (Next.js)

A single-page app (`food-classifier-web/`) built with Next.js 16 (App Router), React 19, TypeScript, and Tailwind CSS:

- **Upload** — click-to-browse or drag-and-drop, with client-side validation mirroring the backend's type/size rules
- **Classify button** — explicit submit (not auto-classify), with a loading state
- **Results** — the top prediction prominently, plus a top-5 confidence bar list
- **History** — the 10 most recent predictions (small thumbnail, label, confidence), persisted in the browser's `localStorage` via a `useSyncExternalStore`-backed store, with a Clear option

Component layout:
```
app/page.tsx              State + orchestration, plus small inline UI (classify button, error banner)
app/components/
  UploadZone.tsx             Drag/drop + file input + image preview
  ResultsPanel.tsx           Top prediction card + top-5 bars
  HistoryPanel.tsx           Recent predictions strip
lib/
  api.ts                      classifyImage(), checkHealth() — talks to the FastAPI backend
  validation.ts                Shared file-type/size validation
  format.ts                    Label formatting (apple_pie -> Apple Pie)
  history.ts                   localStorage-backed prediction history store
```

## Getting started

### Prerequisites

- Python 3.11+ with `pip`
- Node.js 20.9+ (required by Next.js 16) and `npm`
- A CUDA-capable GPU is optional but strongly recommended for training (inference runs fine on CPU)

### 1. Get the dataset

Download the [Food-101 dataset](https://www.kaggle.com/datasets/dansbecker/food-101) and extract it so you have a folder containing `images/` and `meta/` (with `classes.txt`, `train.txt`, `test.txt`).

### 2. Python environment

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

For a CUDA build of PyTorch instead of the default CPU wheels, see the note at the top of `requirements.txt` (or [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)).

### 3. Train (or skip this if you already have checkpoints)

Open `food-cnn.ipynb`, set `DATA_PATH` in the first cell to your extracted Food-101 folder, and run the cells top to bottom. Each model's best weights are saved automatically (`best_basic.pt`, `best_deep.pt`, `best_resnet.pt`) as training runs.

### 4. Run the backend

```bash
uvicorn foodClassifier.main:app --reload
```
Runs at `http://127.0.0.1:8000` by default; requires `best_resnet.pt` to be present at the project root.

### 5. Run the frontend

```bash
cd food-classifier-web
npm install
npm run dev
```
Runs at `http://localhost:3000`. It talks to the backend at `NEXT_PUBLIC_API_URL` (defaults to `http://127.0.0.1:8000` — set it in `.env.local` if your backend runs elsewhere).

## Status & roadmap

Done: data pipeline, all three models, training/evaluation, standalone inference (CLI), FastAPI backend, and a working frontend (upload, classify, results, history).

Not yet done:
- Webcam capture (live camera feed + frame capture) alongside file upload
- Deployment (backend to Render/Railway-style hosting, frontend to Vercel)
- Feature-map/Grad-CAM visualizations of what the CNN "sees"
- Expanding beyond the current 10-class subset

## Known gaps

- `MODEL_CHOICES_SO_FAR.md` mentions a `foodClassifier/config.json` used by the notebook to configure `train()` calls — this file doesn't currently exist in the repo.

See `MODEL_CHOICES_SO_FAR.md` for a more detailed running log of what was added, how, and why for each model/training/serving decision.
