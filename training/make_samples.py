"""Write four randomly drawn test images for the web demo (fixed seed, not hand-picked)."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from splits import calibration_half  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, default=Path("data/raw"))
args = ap.parse_args()
out = Path(__file__).resolve().parents[1] / "docs" / "samples"
paths = [r.numpy().decode() for r in tf.data.TFRecordDataset(str(args.raw / "test-paths.tfrec"))]
raws = [r.numpy() for r in tf.data.TFRecordDataset(str(args.raw / "test-images.tfrec"))]
held = ~calibration_half([p[2:] for p in paths])  # not used for recalibration either
rng = np.random.default_rng(2026)
index = []
for number, kind in enumerate(["NORMAL/", "bacteria", "NORMAL/", "virus"], 1):
    pick = int(rng.choice([i for i, p in enumerate(paths) if kind in p and held[i]]))
    image = Image.open(io.BytesIO(raws[pick])).convert("L")
    image.thumbnail((900, 900))
    image.save(out / f"{number}.jpg", quality=88)
    index.append({"file": f"{number}.jpg", "source": paths[pick][2:],
                  "truth": "normal" if kind == "NORMAL/" else "pneumonia"})
(out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
print(index)
