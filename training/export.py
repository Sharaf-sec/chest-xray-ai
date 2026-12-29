"""Calibrate on the validation split and export one ONNX file plus policy.json.

    python training/export.py --run runs/seed0

Nothing here touches the test set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
from keras import layers
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from model import build_model  # noqa: E402

CONFIDENCE = 0.9  # answer only when the calibrated probability is at least this, either way


@keras.saving.register_keras_serializable("chestxray")
class Distance(layers.Layer):
    """Distance from the training features: whitened PCA part plus residual."""

    def __init__(self, mean, components, scale, residual_scale, **kw):
        super().__init__(**kw)
        self.mean, self.components = mean, components
        self.scale, self.residual_scale = scale, residual_scale

    def call(self, f):
        ops = keras.ops
        centred = f - self.mean
        coords = ops.matmul(centred, self.components.T)
        inside = ops.mean(ops.square(coords / self.scale), axis=1)
        rest = centred - ops.matmul(coords, self.components)
        outside = ops.mean(ops.square(rest), axis=1) / self.residual_scale
        return ops.expand_dims((inside + outside) / 2, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "model")
    args = ap.parse_args()

    d = np.load(args.cache / "train.npz")
    split = np.load(args.run / "split.npz")
    model = build_model(weights=None)
    model.load_weights(args.run / "best.weights.h5")
    backbone = next(l for l in model.layers if l.name.startswith("mobilenetv2"))

    inputs = keras.Input((224, 224, 1), name="image")
    maps = backbone(model.get_layer("standardize")(inputs), training=False)
    pooled = layers.GlobalAveragePooling2D()(maps)
    features = keras.Model(inputs, pooled)

    def run(idx):
        return features.predict(d["crop"][idx][..., None].astype("float32"), 64, verbose=0)

    f_train, f_val = run(split["train"]), run(split["val"])
    y_val = d["y"][split["val"]]
    kernel, bias = model.get_layer("logit").get_weights()

    # Out-of-distribution score
    mean = f_train.mean(0)
    _, _, vt = np.linalg.svd(f_train - mean, full_matrices=False)
    comp = vt[:32].astype("float32")
    coords = (f_train - mean) @ comp.T
    rest = (f_train - mean) - coords @ comp
    distance = Distance(mean, comp, coords.std(0), float((rest**2).mean()), name="ood")

    # Exact class activation map: mean(cam) + bias == logit
    cam_layer = layers.Conv2D(1, 1, use_bias=False, name="cam")
    cam = cam_layer(maps)
    cam_layer.set_weights([kernel.reshape(1, 1, -1, 1)])
    head = layers.Dense(1, name="logit")
    logit = head(pooled)
    head.set_weights([kernel, bias])
    export = keras.Model(inputs, [logit, cam, distance(pooled)])
    export(np.zeros((1, 224, 224, 1), "float32"))  # Keras only exports a model that has run

    # Calibration and decision band, from validation patients only
    z = (f_val @ kernel + bias)[:, 0]
    platt = LogisticRegression().fit(z[:, None], y_val)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p = 1 / (1 + np.exp(-(a * z + b)))
    ood = np.asarray(distance(f_val))[:, 0]

    args.out.mkdir(exist_ok=True)
    target = args.out / "chestxray.onnx"
    export.export(str(target), format="onnx", verbose=False)
    rename_outputs(target)
    sure = (p >= CONFIDENCE) | (p <= 1 - CONFIDENCE)
    policy = {
        "platt_a": a,
        "platt_b": b,
        "negative_below": round(1 - CONFIDENCE, 6),
        "positive_from": CONFIDENCE,
        "max_ood": float(np.quantile(ood, 0.995)),
        "min_side": 150,
        "max_colour_spread": 12.0,
        "calibrated_on": f"{len(y_val)} validation images, no patient shared with training",
    }
    (args.out / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps(policy, indent=2))
    right = ((p > 0.5) == y_val)[sure].mean()
    print(f"validation: answered {sure.mean():.3f}, correct {right:.3f}")


def rename_outputs(path: Path) -> None:
    import onnx

    m = onnx.load(str(path))
    for value, new in zip(m.graph.output, ["logit", "cam", "ood"], strict=True):
        m.graph.node.append(onnx.helper.make_node("Identity", [value.name], [new]))
        value.name = new
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


if __name__ == "__main__":
    main()
