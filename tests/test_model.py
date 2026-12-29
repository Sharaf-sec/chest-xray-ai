import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chestxray.inference import Classifier, decide, overlay

DOCS = Path(__file__).resolve().parents[1] / "docs"
SAMPLES = json.loads((DOCS / "samples" / "index.json").read_text())


@pytest.fixture(scope="module")
def clf():
    return Classifier()


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s["file"])
def test_samples_are_analysed(clf, sample):
    r = clf.predict(Image.open(DOCS / "samples" / sample["file"]))
    assert r.label != "rejected"
    assert 0 <= r.probability <= 1
    assert r.heatmap.shape == (7, 7)


def test_heatmap_explains_the_whole_score(clf):
    """logit = mean(cam) + constant, so the map is the score, not an illustration."""
    x = np.random.default_rng(1).uniform(0, 255, (4, 224, 224))
    logit, cam, _ = clf.raw(x)
    bias = logit - cam.mean(axis=(1, 2))
    np.testing.assert_allclose(bias, bias[0], atol=1e-3)


def test_band_edges():
    policy = {"negative_below": 0.2, "positive_from": 0.8}
    got = [decide(p, policy) for p in (0.19, 0.2, 0.79, 0.8)]
    assert got == ["no_pneumonia_pattern", "uncertain", "uncertain", "pneumonia_pattern"]


def test_rejections(clf):
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    assert clf.predict(Image.new("L", (100, 400))).reason == "too_small"
    assert clf.predict(Image.fromarray(noise)).reason == "not_greyscale"
    assert clf.predict(Image.fromarray(noise[..., 0])).reason == "not_like_training_images"


def test_overlay_only_adds_positive_evidence():
    image = Image.new("L", (300, 200), 90)
    untouched = np.asarray(overlay(image, np.full((7, 7), -1.0)))
    assert np.abs(untouched.astype(int) - 90).max() <= 1


def test_web_demo_ships_the_same_model():
    root = DOCS.parent
    for name in ("chestxray.onnx", "policy.json"):
        assert (root / "model" / name).read_bytes() == (DOCS / "model" / name).read_bytes()
    assert (root / "reports" / "metrics.json").read_bytes() == (DOCS / "metrics.json").read_bytes()
