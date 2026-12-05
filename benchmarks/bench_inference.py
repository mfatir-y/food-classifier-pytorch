"""
Measure inference speed and GPU memory for ONE configuration of the model.

WHY THIS FILE EXISTS
    This produces the numbers for your results table. Each optimization (TF32 off,
    cuDNN benchmark, channels_last, AMP, torch.compile) is a command-line flag, so
    you can switch them on one at a time and see what each one adds.

HOW TO RUN (from the repo root)
    python -m benchmarks.bench_inference --name baseline
    python -m benchmarks.bench_inference --name cl_fp16 --channels-last --amp fp16
    Run each configuration as a separate command. A new process starts clean, so
    one configuration's settings (or compiled kernels) can't leak into the next.

OUTPUT
    One printed line per batch size, plus one JSON line per batch size appended to
    benchmarks/results/inference.jsonl. ".jsonl" = one JSON object per line; pandas
    can read it with pd.read_json(path, lines=True).

WHY SEVERAL BATCH SIZES
    bs=1 is what your API sees (one upload at a time): latency matters there.
    Large batches show the GPU's maximum throughput. Optimizations often help one
    and not the other, so we measure both.
"""
import argparse, json, os, time
import torch
from benchmarks.common import (load_model, prepare, make_input, forward,
                               time_forward, env_info, REPO_ROOT)

def main():
    # argparse turns command-line flags into a Python object (args.name, args.amp, ...).
    # "store_true" flags are off unless you type them.
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)            # a label for this run in the results
    p.add_argument("--no-tf32", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "max-autotune", "reduce-overhead"], default="none")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128])  # nargs="+" = one or more values
    p.add_argument("--iters", type=int, default=100)
    args = p.parse_args()

    # TF32 is a GPU number format (Ampere and newer, so your 4060 yes, Colab's T4 no) that
    # runs FP32 math with fewer mantissa bits on Tensor Cores. PyTorch enables it for
    # convolutions by default. --no-tf32 turns it off to get a true FP32 baseline.
    if args.no_tf32:   # strict FP32: by default PyTorch runs convs in TF32 on Ampere+ GPUs
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    # cudnn.benchmark=True: on the first call for each input shape, cuDNN tries several
    # convolution algorithms and keeps the fastest. That costs time once and is
    # faster afterwards, as long as input shapes don't keep changing.
    torch.backends.cudnn.benchmark = args.cudnn_benchmark

    model = prepare(load_model(), args.channels_last,
                    None if args.compile == "none" else args.compile)
    out = os.path.join(REPO_ROOT, "benchmarks", "results", "inference.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)   # create the folder if it's missing

    for bs in args.batch_sizes:
        x = make_input(bs, args.channels_last)
        torch.cuda.reset_peak_memory_stats()   # so peak_mem below is for this batch size only

        # Time the very first call on its own. With torch.compile this includes the
        # compilation (can be tens of seconds), a real cost for an API that restarts.
        t0 = time.perf_counter()
        with torch.no_grad():
            forward(model, x, args.amp)      # first call includes compile time
        torch.cuda.synchronize()
        first_call_s = time.perf_counter() - t0

        stats = time_forward(model, x, args.amp, iters=args.iters)

        # {**a, **b} merges dictionaries. vars(args) turns the parsed flags into a dict,
        # so every result row records exactly which settings produced it.
        row = {**vars(args), "batch_size": bs, **stats, "first_call_s": round(first_call_s, 2),
               "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20), **env_info()}
        print(f"{args.name:<24} bs={bs:<4} {stats['median_ms']:8.2f} ms "
              f"{stats['throughput_img_s']:8.0f} img/s  peak {row['peak_mem_mb']} MB")
        with open(out, "a") as f:            # "a" = append, so earlier runs are kept
            f.write(json.dumps(row) + "\n")

# Code under this `if` runs only when the file is executed directly, not when imported.
# On Windows it's required for anything that starts subprocesses (e.g. DataLoader workers).
if __name__ == "__main__":   # required on Windows
    main()
