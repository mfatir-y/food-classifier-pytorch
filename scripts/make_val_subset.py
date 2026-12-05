r"""
Zip the 10-class Food-101 *test* split (2,500 images) for use on Colab.

WHY THIS FILE EXISTS
    The full Food-101 dataset is about 5 GB and 101,000 images. The benchmarks only
    need the validation images of your 10 classes (250 per class = 2,500 images).
    Uploading just those to Google Drive is far faster than uploading everything.

HOW TO RUN (from the repo root)
    python -m scripts.make_val_subset <food-101 dir> <out.zip>
    The second argument is the zip FILE to create (ending in .zip), not a folder.
    Save it outside the repo so it can't get committed by accident. e.g.
    python -m scripts.make_val_subset "C:\Users\ffati\OneDrive\Desktop\Programming\Datasets\food-101" "C:\Users\ffati\Desktop\food101_val10.zip"

WHAT THE ZIP CONTAINS
    food101_val10/
        meta/test.txt          only the lines for your 10 classes
        images/<class>/<id>.jpg
    That's the same layout as the real dataset, so Food101Subset can read it unchanged.
"""
import os, sys, zipfile
from foodClassifier.predict import CLASSES

def main(src, out_zip):
    # meta/test.txt lists every test image as "class_name/image_id", one per line.
    # Keep only the lines whose class (the part before "/") is one of our 10.
    with open(os.path.join(src, "meta", "test.txt")) as f:
        lines = [l for l in f.read().splitlines() if l.split("/")[0] in CLASSES]
    # JPEGs are already compressed, so ZIP_STORED is faster and loses nothing
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as z:
        # writestr writes a file into the zip from a string (our filtered test.txt).
        z.writestr("food101_val10/meta/test.txt", "\n".join(lines) + "\n")
        for line in lines:
            # z.write(file on disk, path inside the zip)
            z.write(os.path.join(src, "images", line + ".jpg"),
                    f"food101_val10/images/{line}.jpg")
    print(f"Wrote {len(lines)} images to {out_zip}")   # should say 2500

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
