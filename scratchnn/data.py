"""Data: the image sets fetched by ``tools/fetch_data.py`` and a few generated ones."""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

FASHION_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                 "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_images(name):
    """``name`` is "mnist" or "fashion". Returns uint8 arrays train_x, train_y, ..."""
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python tools/fetch_data.py`")
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def prepare_images(images, mean=0.1307, std=0.3081):
    """uint8 (N, H, W) to standardised float32 (N, 1, H, W)."""
    out = images.astype(np.float32)[:, None, :, :]
    out /= 255.0
    out -= mean
    out /= std
    return out


def batches(x, y, size, rng=None):
    """Yield (x, y) mini-batches; shuffled when an ``rng`` is given."""
    order = np.arange(len(x)) if rng is None else rng.permutation(len(x))
    for start in range(0, len(x), size):
        index = order[start:start + size]
        yield x[index], y[index]


def random_shift(images, limit, rng):
    """Move each image by up to ``limit`` pixels each way, filling with its background.

    ``images`` is (N, C, H, W) with the background equal to the top left pixel.
    """
    n, _, h, w = images.shape
    background = images[0, 0, 0, 0]
    padded = np.full((n, images.shape[1], h + 2 * limit, w + 2 * limit), background, images.dtype)
    padded[:, :, limit:limit + h, limit:limit + w] = images
    out = np.empty_like(images)
    down = rng.integers(0, 2 * limit + 1, size=n)
    right = rng.integers(0, 2 * limit + 1, size=n)
    for dy in range(2 * limit + 1):
        for dx in range(2 * limit + 1):
            pick = (down == dy) & (right == dx)
            out[pick] = padded[pick, :, dy:dy + h, dx:dx + w]
    return out


def spirals(points_per_class, classes=3, noise=0.05, turns=1.25, rng=None):
    """Interleaved spiral arms in the square [-1, 1]^2."""
    rng = rng if rng is not None else np.random.default_rng(0)
    radius = np.linspace(0.05, 1.0, points_per_class)
    xs, ys = [], []
    for c in range(classes):
        angle = radius * turns * 2 * np.pi + c * 2 * np.pi / classes
        arm = np.stack([radius * np.sin(angle), radius * np.cos(angle)], axis=1)
        xs.append(arm + rng.normal(scale=noise, size=arm.shape))
        ys.append(np.full(points_per_class, c))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)
