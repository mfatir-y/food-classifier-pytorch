# GPU Profiling Results

## Laptop: RTX 4060 Laptop GPU (8 GB), PyTorch 2.14.1+cu126, Windows 11

### Correctness tests (2,500 images)

5 passed, 1 skipped (torch.compile, Windows).

### Inference latency (`laptop_baseline`, 100 iterations)

| Batch | Median (ms) | img/s | Peak mem (MB) |
|---|---|---|---|
| 1 | 4.97 | 201 | 113 |
| 8 | 12.20 | 656 | 186 |
| 32 | 58.60 | 546 | 439 |
| 128 | 237.92 | 538 | 1450 |

### GPU time by operation (batch 32, 5 forward passes)

| Operation | Self CUDA (ms) | Share |
|---|---|---|
| Convolution | 141.91 | 50.54% |
| Batch norm | 51.76 | 18.43% |
| Add | 43.45 | 15.48% |
| ReLU (clamp_min) | 39.21 | 13.96% |
| Max pool | 3.97 | 1.41% |
| NCHW→NHWC layout conversion | 3.89 | 1.39% |
| NHWC→NCHW layout conversion | 0.52 | 0.18% |

Self CUDA total: 280.77 ms (≈56.2 ms per forward pass).

### Single image, per stage (median, ms)

| Stage | nachos.jpg (9 KB) | pizza_image.png (1.2 MB) |
|---|---|---|
| Decode | 0.30 | 6.86 |
| Preprocess | 1.00 | 2.44 |
| To GPU | 0.15 | 0.21 |
| Forward | 5.63 | 5.57 |

### Data loading (batch 64, 2,500 images)

| Workers | Pin memory | img/s | Waiting on data | Accuracy |
|---|---|---|---|---|
| 0 | False | 201 | 59.1% | 86.44% |
| 0 | True | 203 | 61.6% | 86.44% |
| 2 | False | 232 | 42.9% | 86.44% |
| 2 | True | 248 | 43.8% | 86.44% |
| 4 | False | 156 | 54.5% | 86.44% |
| 4 | True | 172 | 59.5% | 86.44% |
| 8 | False | 100 | 69.3% | 86.44% |
| 8 | True | 106 | 74.2% | 86.44% |

## Colab: NVIDIA L4 (23 GB), PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.28.1, 12 CPU cores

### Correctness tests (2,500 images)

6 passed (including torch.compile and bf16).

### Median latency (ms)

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

cudnn_bench, channels_last and all amp/compile configs have cuDNN benchmark on; compile configs use channels_last + fp16.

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

### p90 latency (ms)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| strict_fp32 | 5.93 | 12.24 | 53.04 | 231.82 |
| baseline | 8.13 | 8.18 | 42.26 | 194.70 |
| cudnn_bench | 7.19 | 7.96 | 41.95 | 194.94 |
| channels_last | 7.55 | 7.59 | 41.54 | 193.75 |
| amp_fp16 | 7.96 | 8.10 | 20.26 | 100.91 |
| cl_amp_fp16 | 7.75 | 7.68 | 18.73 | 90.69 |
| cl_amp_bf16 | 8.84 | 8.80 | 17.80 | 89.99 |
| compile_default | 3.30 | 4.27 | 12.49 | 57.24 |
| compile_max_autotune | 1.48 | 3.13 | 12.79 | 59.67 |
| compile_reduce_overhead | 1.49 | 3.05 | 12.21 | 57.31 |

### Peak memory (MB)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| strict_fp32 | 130 | 186 | 439 | 1450 |
| baseline | 114 | 186 | 439 | 1450 |
| cudnn_bench | 2408 | 2461 | 2613 | 3219 |
| channels_last | 2412 | 2468 | 2633 | 3467 |
| amp_fp16 | 146 | 189 | 450 | 1487 |
| cl_amp_fp16 | 113 | 181 | 404 | 1294 |
| cl_amp_bf16 | 113 | 181 | 404 | 1294 |
| compile_default | 154 | 187 | 396 | 1286 |
| compile_max_autotune | 160 | 207 | 402 | 1286 |
| compile_reduce_overhead | 113 | 173 | 396 | 1286 |

### First call (s)

| Config | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| baseline | 0.41 | 0.07 | 0.04 | 0.19 |
| cl_amp_fp16 | 2.93 | 0.97 | 1.03 | 1.40 |
| compile_default | 14.58 | 15.42 | 15.44 | 16.20 |
| compile_max_autotune | 42.25 | 40.66 | 40.86 | 41.02 |
| compile_reduce_overhead | 12.75 | 12.75 | 13.06 | 13.21 |

Warning on every compile run: `Not enough SMs to use max_autotune_gemm mode`.

### GPU time by operation (batch 32, 5 forward passes)

| Operation | baseline (ms) | baseline share | cl_amp_fp16 (ms) | cl_amp_fp16 share |
|---|---|---|---|---|
| Convolution | 84.81 | 42.20% | 28.40 | 34.09% |
| Batch norm | 43.18 | 21.48% | 25.76 | 30.92% |
| Add | 37.84 | 18.83% | 13.06 | 15.67% |
| ReLU (clamp_min) | 30.61 | 15.23% | 9.97 | 11.97% |
| NCHW→NHWC layout conversion | 13.81 | 6.87% | — | — |
| Max pool | 4.11 | 2.05% | 2.77 | 3.33% |
| Copy (autocast casts) | — | — | 3.23 | 3.88% |
| **Self CUDA total** | **200.98** | | **83.31** | |

### Per forward pass, from traces (batch 32)

| Trace | GPU time (ms) | CPU time to issue (ms) | GPU busy | Kernels |
|---|---|---|---|---|
| laptop_baseline (RTX 4060) | 56.51 | 11.06 | 99.4% | 220 |
| baseline_bs32 (L4) | 40.95 | 15.59 | 98.2% | 236 |
| best_bs32 (L4, cl_amp_fp16) | 16.90 | 16.08 | 98.4% | 237 |

### Single image, per stage (median, ms)

| Stage | nachos.jpg | pizza_image.png |
|---|---|---|
| Decode | 0.45 | 14.64 |
| Preprocess | 1.78 | 4.27 |
| To GPU | 0.26 | 0.27 |
| Forward | 6.76 | 7.33 |

### Data loading (batch 64, fp16, 2,500 images)

| Workers | Pin memory | img/s | Waiting on data | Accuracy |
|---|---|---|---|---|
| 0 | False | 181 | 80.4% | 86.52% |
| 0 | True | 190 | 86.4% | 86.52% |
| 2 | False | 383 | 64.5% | 86.52% |
| 2 | True | 381 | 71.7% | 86.52% |
| 4 | False | 712 | 33.7% | 86.52% |
| 4 | True | 702 | 46.7% | 86.52% |
| 8 | False | 778 | 23.7% | 86.52% |
| 8 | True | 811 | 36.2% | 86.52% |
