"""
Show WHICH GPU operations (kernels) take the time in a forward pass.

WHY THIS FILE EXISTS
    bench_inference.py tells you HOW LONG a forward pass takes; this tells you WHERE
    that time goes. That shows which optimizations are worth trying. E.g. if
    convolutions dominate, AMP/channels_last help; if many small element-wise ops
    (add, ReLU, batch norm) add up, kernel fusion via torch.compile helps.

HOW TO RUN
    python -m benchmarks.profile_inference --name baseline
    python -m benchmarks.profile_inference --name cl_fp16 --channels-last --amp fp16

OUTPUT
    1. A table in the terminal: the top 20 operations sorted by GPU time.
       Useful columns:
         Self CUDA     GPU time spent in this op itself (not counting ops it calls)
         Self CUDA %   share of total GPU time
         # of Calls    how many times it ran (5 forward passes x layers using it)
       Rows starting with "aten::" are PyTorch operations. Rows with names like
       "_ZN...", "cutlass...", "sm86_xmma..." are the actual GPU kernels those
       operations launched.
    2. A trace file in benchmarks/traces/<name>.json. Open it at https://ui.perfetto.dev
       to see a timeline: CPU work on top, GPU kernels below, and the gaps between them.
       Gaps on the GPU row mean the GPU was idle, waiting for the CPU.

    (On Windows you'll also see two "USDT ... profiler_start/stop" lines. They're harmless.)
"""
import argparse, os
import torch
from torch.profiler import profile, ProfilerActivity, record_function
from benchmarks.common import load_model, prepare, make_input, forward, REPO_ROOT

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)   # used as the trace file name
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    model = prepare(load_model(), args.channels_last)
    x = make_input(args.batch_size, args.channels_last)
    trace_dir = os.path.join(REPO_ROOT, "benchmarks", "traces")
    os.makedirs(trace_dir, exist_ok=True)

    with torch.no_grad():
        # Warm up BEFORE profiling, so one-off setup work (cuDNN algorithm search,
        # memory allocation) doesn't show up as if it were normal cost.
        for _ in range(10):               # warm up outside the profiler
            forward(model, x, args.amp)
        torch.cuda.synchronize()

        # Everything inside this `with` block is recorded.
        #   ProfilerActivity.CPU  -> Python/PyTorch calls on the CPU
        #   ProfilerActivity.CUDA -> kernels running on the GPU
        #   record_shapes=True    -> also store the tensor shapes of each op
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            for _ in range(5):
                # record_function puts a named label around each forward pass,
                # visible as the "resnet_forward" row in the table and in the trace.
                with record_function("resnet_forward"):
                    forward(model, x, args.amp)
            torch.cuda.synchronize()      # make sure all GPU work is captured before stopping

    # key_averages() groups all calls of the same op together.
    # Older PyTorch versions name this column "self_cuda_time_total"
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
    prof.export_chrome_trace(os.path.join(trace_dir, f"{args.name}.json"))

if __name__ == "__main__":
    main()
