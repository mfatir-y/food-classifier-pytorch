r"""
Time each stage of classifying ONE image, the same path your FastAPI /predict runs.

WHY THIS FILE EXISTS
    The other benchmarks measure only the model on ready-made GPU tensors. A real
    request also has to decode the uploaded file and preprocess it on the CPU. If
    those steps take longer than the forward pass, speeding up the model alone
    won't make the API much faster. This splits one request into four stages:

        decode      bytes -> PIL image          (JPEG/PNG decompression, CPU)
        preprocess  resize, crop, to tensor, normalize   (CPU)
        to_gpu      copy the tensor CPU -> GPU
        forward     run the model + softmax     (GPU)

HOW TO RUN
    python -m benchmarks.profile_single_image test_images\nachos.jpg
"""
import io, statistics, sys, time
import torch
from PIL import Image
from foodClassifier.data import get_validation_transforms
from benchmarks.common import load_model

def main(path):
    model, pre = load_model(), get_validation_transforms(224)   # the same preprocessing as the API
    raw = open(path, "rb").read()   # read the file once, like the bytes of an upload
    stages = {"decode": [], "preprocess": [], "to_gpu": [], "forward": []}
    with torch.no_grad():
        for i in range(60):
            # One timestamp before and after each stage. The synchronize() calls make
            # sure the GPU stages have actually finished before we take the timestamp.
            t0 = time.perf_counter(); img = Image.open(io.BytesIO(raw)).convert("RGB")
            t1 = time.perf_counter(); x = pre(img).unsqueeze(0)   # unsqueeze(0): [3,224,224] -> batch of 1 [1,3,224,224]
            t2 = time.perf_counter(); x = x.cuda(); torch.cuda.synchronize()
            t3 = time.perf_counter(); model(x).softmax(1); torch.cuda.synchronize()
            t4 = time.perf_counter()
            if i >= 10:   # skip warm-up iterations
                # Pair each stage name with its (start, end) timestamps and store the
                # duration in milliseconds.
                for k, (a, b) in zip(stages, [(t0, t1), (t1, t2), (t2, t3), (t3, t4)]):
                    stages[k].append((b - a) * 1000)
    for k, v in stages.items():
        print(f"{k:<11} {statistics.median(v):7.2f} ms")   # median of the 50 timed runs

if __name__ == "__main__":
    main(sys.argv[1])   # sys.argv[1] = the first thing typed after the script name
