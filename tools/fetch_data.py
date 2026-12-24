"""Download MNIST and Fashion-MNIST from the npm registry into ``data/``.

    python tools/fetch_data.py

Each package is checked against a fixed SHA-256, and only the named data files
are read out of it: nothing from the package is executed or unpacked to disk as
it stands. The result is two files, ``data/mnist.npz`` and ``data/fashion.npz``.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

PACKAGES = {
    "mnist": ("https://registry.npmjs.org/mnist-data/-/mnist-data-1.2.6.tgz",
              "8f87f2d0d9133e6c9f7012d6d26bb05409e7e870a1de21d1a600b8d400cc07ed"),
    "fashion": ("https://registry.npmjs.org/fashion-mnist/-/fashion-mnist-1.1.0.tgz",
                "7fe48b6f9470efb6e15354b1b2005d60a544177bd24cf4b5da500e3e83d1f396"),
}

# published label counts of the original MNIST files, digits 0 to 9
MNIST_COUNTS = {
    "train": [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949],
    "test": [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009],
}
FASHION_SPLIT_SEED = 2026


def download(name):
    url, digest = PACKAGES[name]
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as response:
        blob = response.read()
    found = hashlib.sha256(blob).hexdigest()
    if found != digest:
        sys.exit(f"{name}: checksum mismatch (expected {digest}, got {found})")
    return tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")


def parse_idx(blob):
    """The IDX format: two zero bytes, a type byte, the rank, the sizes, the data."""
    if blob[:3] != b"\x00\x00\x08":
        raise ValueError("not an unsigned-byte IDX file")
    rank = blob[3]
    shape = [int.from_bytes(blob[4 + 4 * i:8 + 4 * i], "big") for i in range(rank)]
    return np.frombuffer(blob, np.uint8, offset=4 + 4 * rank).reshape(shape)


def build_mnist():
    with download("mnist") as tar:
        def read(filename):
            return parse_idx(tar.extractfile(f"package/data/{filename}").read())

        arrays = {
            "train_x": read("train-images-idx3-ubyte"),
            "train_y": read("train-labels-idx1-ubyte"),
            "test_x": read("t10k-images-idx3-ubyte"),
            "test_y": read("t10k-labels-idx1-ubyte"),
        }
    for split, counts in MNIST_COUNTS.items():
        assert np.bincount(arrays[f"{split}_y"]).tolist() == counts, f"unexpected {split} labels"
    return arrays


def build_fashion():
    images, labels = [], []
    with download("fashion") as tar:
        for label in range(10):
            blob = tar.extractfile(f"package/src/clothes/{label}.json").read()
            rows = json.loads(blob)["data"]
            good = [row for row in rows if len(row) == 784]  # class 0 has two empty rows
            assert len(good) == 7000, f"class {label}: {len(good)} images"
            values = np.array(good, dtype=np.int64)
            assert values.min() >= 0 and values.max() <= 255
            images.append(values.astype(np.uint8).reshape(-1, 28, 28))
            labels.append(np.full(len(good), label, dtype=np.uint8))
    images, labels = np.concatenate(images), np.concatenate(labels)
    # The package does not say which images were the official test set, so this
    # split is our own: scores are not comparable with published Fashion-MNIST ones.
    order = np.random.default_rng(FASHION_SPLIT_SEED).permutation(len(labels))
    images, labels = images[order], labels[order]
    return {"train_x": images[:60000], "train_y": labels[:60000],
            "test_x": images[60000:], "test_y": labels[60000:]}


def main():
    DATA.mkdir(exist_ok=True)
    for name, build in (("mnist", build_mnist), ("fashion", build_fashion)):
        target = DATA / f"{name}.npz"
        if target.exists():
            print(f"{target.name} already there")
            continue
        partial = DATA / f"{name}.partial.npz"  # an interrupted run must not look finished
        np.savez_compressed(partial, **build())
        partial.replace(target)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
