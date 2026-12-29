"""Image preprocessing shared by training, the API and (re-implemented) the web demo.

The resize is an explicit area average rather than a library call, so that
`web/preprocess.js` can reproduce it exactly and the browser sees the same
pixels the model was trained on.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

SIZE = 224


def area_weights(src: int, dst: int) -> np.ndarray:
    """(dst, src) matrix; row i averages the source pixels covered by output i.

    When upscaling, each output cell lies inside one or two source pixels, so
    the same formula still yields weights that sum to one.
    """
    scale = src / dst
    lo = np.arange(dst)[:, None] * scale
    hi = lo + scale
    px = np.arange(src)[None, :]
    overlap = np.minimum(hi, px + 1) - np.maximum(lo, px)
    return (np.clip(overlap, 0, None) / scale).astype(np.float32)


def center_square(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return gray[top : top + side, left : left + side]


def normalise_mode(image: Image.Image) -> Image.Image:
    """Apply EXIF rotation and bring 16-bit greyscale down to 8 bits, as browsers do."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):
        wide = np.asarray(image, dtype=np.float32)
        image = Image.fromarray(np.clip(np.rint(wide / 257), 0, 255).astype(np.uint8))
    return image.convert("RGB")


def to_gray(image: Image.Image) -> np.ndarray:
    """ITU-R 601 luma as float32 in [0, 255]."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def resize(gray: np.ndarray, size: int = SIZE) -> np.ndarray:
    h, w = gray.shape
    return area_weights(h, size) @ gray @ area_weights(w, size).T


def preprocess(image: Image.Image, size: int = SIZE) -> np.ndarray:
    """PIL image -> (size, size) float32 in [0, 255]."""
    return resize(center_square(to_gray(normalise_mode(image))), size)
