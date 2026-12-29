"""Run the exported ONNX model and turn its output into a cautious answer."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .preprocess import center_square, normalise_mode, preprocess

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"

PNEUMONIA = "pneumonia_pattern"
NORMAL = "no_pneumonia_pattern"
UNCERTAIN = "uncertain"
REJECTED = "rejected"


@dataclass(frozen=True)
class Result:
    label: str
    probability: float | None  # calibrated; None when the image was rejected
    reason: str | None  # why it was rejected
    ood_score: float | None
    heatmap: np.ndarray | None  # 7x7, contribution to the pneumonia logit


def colour_spread(image: Image.Image) -> float:
    """Mean difference between the largest and smallest channel, 0 for grey."""
    small = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32)
    return float((small.max(axis=2) - small.min(axis=2)).mean())


def decide(probability: float, policy: dict) -> str:
    if probability >= policy["positive_from"]:
        return PNEUMONIA
    if probability < policy["negative_below"]:
        return NORMAL
    return UNCERTAIN


class Classifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.policy = json.loads((model_dir / "policy.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "chestxray.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def raw(self, batch: np.ndarray):
        """(n, 224, 224) in [0, 255] -> logits (n,), cams (n, 7, 7), ood (n,)."""
        x = batch.astype(np.float32)[..., None]
        logit, cam, ood = self.session.run(["logit", "cam", "ood"], {"image": x})
        return logit[:, 0], cam[..., 0], ood[:, 0]

    def calibrated(self, logit: float) -> float:
        z = self.policy["platt_a"] * float(logit) + self.policy["platt_b"]
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))

    def predict(self, image: Image.Image) -> Result:
        image = normalise_mode(image)
        if min(image.size) < self.policy["min_side"]:
            return Result(REJECTED, None, "too_small", None, None)
        if colour_spread(image) > self.policy["max_colour_spread"]:
            return Result(REJECTED, None, "not_greyscale", None, None)
        logit, cam, ood = self.raw(preprocess(image)[None])
        score = float(ood[0])
        if score > self.policy["max_ood"]:
            return Result(REJECTED, None, "not_like_training_images", score, None)
        p = self.calibrated(logit[0])
        return Result(decide(p, self.policy), p, None, score, cam[0])


def overlay(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """The analysed square with the positive evidence tinted orange."""
    gray = normalise_mode(image).convert("L")
    square = Image.fromarray(center_square(np.asarray(gray))).resize((448, 448))
    heat = np.clip(heatmap, 0, None)
    heat = heat / max(float(heat.max()), 1e-6)
    alpha = Image.fromarray((heat * 255).astype(np.uint8)).resize((448, 448), Image.BICUBIC)
    a = np.asarray(alpha, dtype=np.float32)[..., None] / 255 * 0.6
    base = np.repeat(np.asarray(square, dtype=np.float32)[..., None], 3, axis=2)
    out = base * (1 - a) + np.array([255, 120, 0], dtype=np.float32) * a
    return Image.fromarray(out.astype(np.uint8))
