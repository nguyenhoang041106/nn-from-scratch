"""The JavaScript in the visualiser must compute what the NumPy library computes."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scratchnn import Tensor, functional as F, no_grad

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "experiments")]

import export_web  # noqa: E402
import train_attention  # noqa: E402
import train_viewer  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")


def node(request, tmp_path):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    done = subprocess.run(["node", str(ROOT / "tests" / "web_run.js"), str(path)],
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(done.stdout)


def quantised(model):
    """Encode the weights as the page gets them and put the rounded values back."""
    encoded = export_web.encode_weights(model)
    model.load_state_dict(export_web.decode_weights(encoded))
    return encoded


def test_image_network(tmp_path):
    model = train_viewer.image_model(np.random.default_rng(3))
    encoded = quantised(model)
    pixels = np.random.default_rng(4).normal(size=(1, 1, 28, 28)).astype(np.float32)
    reply = node({"kind": "image", "weights": encoded, "pixels": pixels.ravel().tolist()}, tmp_path)
    with no_grad():
        x = Tensor(pixels)
        first = model[1](model[0](x))
        second = model[4](model[3](model[2](first)))
        logits = model(x)
    np.testing.assert_allclose(reply["first"], first.data.ravel(), atol=1e-5)
    np.testing.assert_allclose(reply["second"], second.data.ravel(), atol=1e-5)
    np.testing.assert_allclose(reply["logits"], logits.data.ravel(), atol=1e-4)
    np.testing.assert_allclose(reply["probabilities"], F.softmax(logits).data.ravel(), atol=1e-5)


def test_spiral_network(tmp_path):
    model = train_viewer.spiral_model(np.random.default_rng(3))
    encoded = quantised(model)
    points = np.random.default_rng(5).uniform(-1, 1, size=(20, 2)).astype(np.float32)
    reply = node({"kind": "spiral", "weights": encoded, "points": points.tolist()}, tmp_path)
    with no_grad():
        expected = F.softmax(model(Tensor(points))).data
    np.testing.assert_allclose(reply["rows"], expected, atol=1e-5)


@pytest.mark.parametrize("task", ["addition", "sort"])
def test_transformer(task, tmp_path):
    model = train_attention.build(task, np.random.default_rng(6))
    encoded = quantised(model)
    ids, _ = train_attention.make(task, 1, np.random.default_rng(7))
    setup = train_attention.SETUPS[task]
    reply = node({"kind": "transformer", "weights": encoded, "config": setup,
                  "ids": ids[0].tolist()}, tmp_path)
    with no_grad():
        logits = model(ids).data[0]
    np.testing.assert_allclose(reply["logits"], logits, atol=1e-4)
    for layer, block in enumerate(model.blocks):
        np.testing.assert_allclose(reply["attention"][layer], block.attention.last_attention[0],
                                   atol=1e-5)


def reference_drawing(ink):
    """The same steps as NN.prepareDrawing, written separately with NumPy."""
    rows, cols = np.where(ink > 0.05)
    crop = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    scale = 20 / max(crop.shape)
    h, w = (max(1, int(np.floor(n * scale + 0.5))) for n in crop.shape)
    fine = 40  # average over a fine grid of sample points instead of exact areas
    ys = (np.arange(h * fine) + 0.5) / fine / scale
    xs = (np.arange(w * fine) + 0.5) / fine / scale
    ys, xs = ys[ys < crop.shape[0]], xs[xs < crop.shape[1]]
    samples = crop[ys.astype(int)][:, xs.astype(int)]
    small = np.array([[samples[i * fine:(i + 1) * fine, j * fine:(j + 1) * fine].mean()
                       for j in range(w)] for i in range(h)])
    yy, xx = np.mgrid[0:h, 0:w]
    off_y = int(np.clip(np.floor(13.5 - (small * yy).sum() / small.sum() + 0.5), 0, 28 - h))
    off_x = int(np.clip(np.floor(13.5 - (small * xx).sum() / small.sum() + 0.5), 0, 28 - w))
    out = np.zeros((28, 28))
    out[off_y:off_y + h, off_x:off_x + w] = small
    return out


def test_drawings_are_scaled_and_centred_like_mnist(tmp_path):
    ink = np.zeros((140, 140))
    ink[10:110, 20:45] = 1
    ink[90:110, 45:80] = 0.8
    reply = node({"kind": "drawing", "ink": ink.ravel().tolist(), "width": 140, "height": 140},
                 tmp_path)
    got = np.array(reply["pixels"]).reshape(28, 28)
    np.testing.assert_allclose(got, reference_drawing(ink), atol=0.03)
    rows = np.where(got.max(axis=1) > 0)[0]
    assert rows[-1] - rows[0] + 1 == 20
    assert abs((got.sum(axis=1) * np.arange(28)).sum() / got.sum() - 13.5) <= 0.5
