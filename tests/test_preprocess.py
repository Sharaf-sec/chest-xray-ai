import numpy as np
import pytest
from PIL import Image

from chestxray.preprocess import area_weights, preprocess


@pytest.mark.parametrize("src", [150, 224, 225, 1000, 2041])
def test_weights_average_to_one(src):
    w = area_weights(src, 224)
    assert w.shape == (224, src)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-4)
    assert (w >= 0).all()


def test_flat_image_stays_flat():
    out = preprocess(Image.new("L", (640, 400), 77))
    assert out.shape == (224, 224)
    np.testing.assert_allclose(out, 77, atol=0.02)


def test_aspect_ratio_leaves_no_trace():
    """Width and height predict the label in this dataset, so they must not reach the model."""
    square = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
    wide = np.pad(square, ((0, 0), (80, 80)))
    np.testing.assert_allclose(
        preprocess(Image.fromarray(square)), preprocess(Image.fromarray(wide)), atol=1e-3
    )


def test_sixteen_bit_is_scaled_not_clipped():
    ramp = np.linspace(0, 65535, 300 * 300).reshape(300, 300)
    wide = preprocess(Image.fromarray(ramp.astype(np.uint16)))
    narrow = preprocess(Image.fromarray(np.rint(ramp / 257).astype(np.uint8)))
    np.testing.assert_allclose(wide, narrow, atol=0.6)


def test_exif_rotation_is_applied(tmp_path):
    a = np.zeros((300, 300), np.uint8)
    a[:100] = 200
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated; viewers turn it 90 degrees clockwise
    Image.fromarray(a).save(tmp_path / "x.png", exif=exif)
    out = preprocess(Image.open(tmp_path / "x.png"))
    assert out[:, -40:].mean() > 190
    assert out[:, :40].mean() < 10
