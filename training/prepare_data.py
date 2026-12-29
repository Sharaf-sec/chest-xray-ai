"""Download the public dataset, decode it once, and cache small arrays.

    python training/prepare_data.py --raw data/raw --out data/cache

Source: Kermany, Zhang, Goldbaum (2018), CC BY 4.0, doi:10.17632/rscbjbr9sj.2,
read from the TFRecord copy that the official Keras examples use.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import multiprocessing as mp
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One BLAS thread per worker process; must be set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chestxray.preprocess import center_square, resize, to_gray  # noqa: E402

BASE = "https://storage.googleapis.com/download.tensorflow.org/data/ChestXRay2017"


def as_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def decode(raw: bytes):
    image = Image.open(io.BytesIO(raw))
    gray = to_gray(image)
    return (
        as_uint8(resize(center_square(gray), 224)),
        as_uint8(resize(gray, 150)),  # squashed, as the 2023 baseline expects
        image.size,
        hashlib.sha256(raw).hexdigest(),
    )


def main() -> None:
    import tensorflow as tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    args = ap.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        files = {}
        for kind in ("images", "paths"):
            files[kind] = args.raw / f"{split}-{kind}.tfrec"
            if not files[kind].exists():
                part = files[kind].with_suffix(".part")
                urllib.request.urlretrieve(f"{BASE}/{split}/{kind}.tfrec", part)
                part.rename(files[kind])
        paths = [r.numpy().decode()[2:] for r in tf.data.TFRecordDataset(str(files["paths"]))]
        raws = [r.numpy() for r in tf.data.TFRecordDataset(str(files["images"]))]
        with ProcessPoolExecutor(mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(decode, raws, chunksize=32))
        np.savez(
            args.out / f"{split}.npz",
            crop=np.stack([r[0] for r in rows]),
            squash=np.stack([r[1] for r in rows]),
            size=np.array([r[2] for r in rows]),
            sha=np.array([r[3] for r in rows]),
            path=np.array(paths),
            y=np.array([p.startswith("PNEUMONIA") for p in paths]).astype(np.int64),
        )
        print(split, len(rows))


if __name__ == "__main__":
    main()
