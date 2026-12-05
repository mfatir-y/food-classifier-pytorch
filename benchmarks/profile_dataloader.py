"""
Check whether the GPU sits idle waiting for images to be loaded.

WHY THIS FILE EXISTS
    With real images, every batch has to be read from disk, decoded from JPEG,
    resized and normalized, all on the CPU, before the GPU can use it. If the CPU is
    slower than the GPU, the GPU waits, and no GPU optimization will make the
    pipeline faster. This script runs real validation images through the model with
    different DataLoader settings and reports how much of the time went to waiting.

HOW TO RUN
    python -m benchmarks.profile_dataloader --data-dir <folder containing meta/ and images/>
    That folder can be the full Food-101 folder or the small food101_val10 subset; only
    the 10 classes' test images are used either way.

THE TWO SETTINGS IT COMPARES
    num_workers  how many background processes load images in parallel.
                 0 = the main process loads each batch itself, so loading and GPU work
                 can't overlap. More workers let the next batches load while the GPU works.
    pin_memory   puts batches in "page-locked" CPU memory, which the GPU can copy from
                 faster and in the background (needed for non_blocking=True to really
                 overlap the copy with other work).

READING THE OUTPUT
    workers=4 pin=True    1234 img/s | waiting on data 12.3% | acc 86.44%
    * img/s: higher is better.
    * waiting on data: high % means the CPU side is the bottleneck.
    * acc: should be the same on every line; a sanity check that the right model and
      data were loaded. (Each run's first batch includes starting the worker
      processes, so compare the lines against each other rather than reading the
      numbers on their own.)
"""
import argparse, time
import torch
from torch.utils.data import DataLoader
from foodClassifier.data import Food101Subset, get_validation_transforms
from foodClassifier.predict import CLASSES
from benchmarks.common import load_model, forward

def run(data_dir, model, num_workers, pin_memory, amp):
    """One full pass over the 2,500 validation images with the given DataLoader settings."""
    ds = Food101Subset(data_dir, CLASSES, split="test", transform=get_validation_transforms(224))
    loader = DataLoader(ds, batch_size=64, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory)
    wait = 0.0
    correct = 0
    start = last = time.perf_counter()
    with torch.no_grad():
        # Each loop iteration first BLOCKS until the next batch is ready.
        # So: time when the batch arrived ("got") minus when we finished the previous
        # batch ("last") = time spent waiting for data.
        for images, labels in loader:
            got = time.perf_counter()
            wait += got - last                                # time spent waiting on data
            # non_blocking=True lets the CPU carry on while the copy runs; only
            # effective when the memory is pinned.
            images = images.cuda(non_blocking=pin_memory)
            labels = labels.cuda(non_blocking=pin_memory)
            # argmax(1) = index of the highest score per image = the predicted class.
            # .item() copies the number back to the CPU, which also waits for the GPU
            # to finish, so "last" below really marks the end of the GPU work.
            correct += (forward(model, images, amp).argmax(1) == labels).sum().item()
            last = time.perf_counter()
    total = time.perf_counter() - start
    print(f"workers={num_workers} pin={pin_memory!s:<5} {len(ds)/total:6.0f} img/s | "
          f"waiting on data {100*wait/total:4.1f}% | acc {100*correct/len(ds):.2f}%")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    args = p.parse_args()
    model = load_model()
    # Try every combination: 4 worker counts x pinned on/off = 8 runs.
    for workers in [0, 2, 4, 8]:
        for pin in [False, True]:
            run(args.data_dir, model, workers, pin, args.amp)

if __name__ == "__main__":   # required on Windows because the workers are separate processes
    main()
