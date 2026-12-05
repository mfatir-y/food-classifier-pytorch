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

## Colab: GPU ___, PyTorch ___
