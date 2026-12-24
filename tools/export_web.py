"""Turn trained checkpoints and results into the files the visualiser loads.

    python tools/export_web.py

Needs data/ (tools/fetch_data.py) and the checkpoints written by the scripts in
experiments/. Writes web/data/*.js. Each file is a plain script, not JSON, so
that the page also works when opened straight from disk.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import common  # noqa: E402
import train_attention  # noqa: E402
import train_viewer  # noqa: E402
from scratchnn import Tensor, data, nn, no_grad, optim, tasks  # noqa: E402

OUT = ROOT / "web" / "data"
NAMES = {"mnist": [str(i) for i in range(10)], "fashion": data.FASHION_NAMES}


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def encode_weights(model):
    """16-bit integers plus one scale per array: a quarter the size of JSON numbers."""
    out = {}
    for name, value in model.state_dict().items():
        scale = float(np.abs(value).max()) / 32767 or 1.0
        out[name] = {"shape": list(value.shape), "scale": scale,
                     "data": b64(np.round(value / scale).astype("<i2"))}
    return out


def decode_weights(encoded):
    return {name: (np.frombuffer(base64.b64decode(e["data"]), "<i2").astype(np.float32)
                   * np.float32(e["scale"])).reshape(e["shape"])
            for name, e in encoded.items()}


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    path = OUT / f"{name}.js"
    path.write_text(f'(window.NN=window.NN||{{}},NN.data=NN.data||{{}}).{name}={text};\n',
                    encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def load_result(name):
    return json.loads((common.RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def to_bytes(images, mean, std):
    """Standardised images back to 0..255."""
    return np.clip((images * std + mean) * 255 + 0.5, 0, 255).astype(np.uint8)


def top_patches(model, x, mean, std, count=8):
    """For each second-layer filter, the test image patches that excite it most."""
    with no_grad():
        maps = np.concatenate([model[4](model[3](model[2](model[1](model[0](Tensor(x[i:i + 500])))))).data
                               for i in range(0, len(x), 500)])
    n, filters, h, w = maps.shape
    # one unit of this layer sees a 14 x 14 square of the input, starting 6 pixels
    # up and left of twice its position
    size = 14
    padded = np.full((n, 28 + 2 * size, 28 + 2 * size), -mean / std, dtype=np.float32)
    padded[:, size:size + 28, size:size + 28] = x[:, 0]
    result = []
    for f in range(filters):
        best_per_image = maps[:, f].reshape(n, -1)
        where = best_per_image.argmax(axis=1)
        value = best_per_image[np.arange(n), where]
        chosen = np.argsort(value)[::-1][:count]
        patches = []
        for i in chosen:
            row, col = divmod(int(where[i]), w)
            top, left = 2 * row - 6 + size, 2 * col - 6 + size
            patches.append(padded[i, top:top + size, left:left + size])
        result.append(to_bytes(np.stack(patches), mean, std))
    return np.stack(result)


def dreams(model, mean, std, steps=200, seed=0):
    """Start from faint noise and change the picture until the network is sure of each class."""
    rng = np.random.default_rng(seed)
    low, high = (0 - mean) / std, (1 - mean) / std
    picture = nn.Parameter((low + rng.random((10, 1, 28, 28)) * 0.1 / std).astype(np.float32))
    optimizer = optim.Adam([picture], lr=0.08)
    model.eval()
    for _ in range(steps):
        dy, dx = rng.integers(-2, 3, size=2)  # jiggling keeps the result from being static
        moved = picture[:, :, np.clip(np.arange(28) + dy, 0, 27)][:, :, :, np.clip(np.arange(28) + dx, 0, 27)]
        scores = model(moved)
        target = scores[np.arange(10), np.arange(10)].sum()
        ink = picture - low
        penalty = (ink * ink).sum() * 0.02
        optimizer.zero_grad()
        (penalty - target).backward()
        optimizer.step()
        np.clip(picture.data, low, high, out=picture.data)
    with no_grad():
        scores = model(picture).data
    probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return to_bytes(picture.data[:, 0], mean, std), probabilities[np.arange(10), np.arange(10)]


def export_images(name):
    sets = data.load_images(name)
    mean, std = train_viewer.STATS[name]
    x = data.prepare_images(sets["test_x"], mean, std)
    y = sets["test_y"].astype(int)
    result = load_result(f"viewer_{name}")
    model = train_viewer.image_model(np.random.default_rng(0))
    folder = common.CHECKPOINTS / f"viewer_{name}"
    snapshots = []
    for entry in result["snapshots"]:
        nn.load(model, folder / f"step{entry['step']:05d}.npz")
        weights = encode_weights(model)
        model.load_state_dict(decode_weights(weights))  # report what the page will compute
        with no_grad():
            guess = np.concatenate([model(Tensor(x[i:i + 500])).data.argmax(1)
                                    for i in range(0, len(x), 500)])
        snapshots.append({"step": entry["step"], "accuracy": float((guess == y).mean()),
                          "weights": weights})
    # the model now holds the final snapshot
    wrong = np.flatnonzero(guess != y)
    samples = np.concatenate([np.flatnonzero(y == c)[:5] for c in range(10)])
    dream, confidence = dreams(model, mean, std)
    shown = np.concatenate([samples, wrong[:24]])
    write(name, {
        "names": NAMES[name], "mean": mean, "std": std, "snapshots": snapshots,
        "images": b64(sets["test_x"][shown]), "labels": y[shown].tolist(),
        "sampleCount": len(samples), "guesses": guess[shown].tolist(),
        "mistakes": int(len(wrong)), "testSize": len(y),
        "patches": b64(top_patches(model, x, mean, std)),
        "dreams": b64(dream), "dreamConfidence": [float(c) for c in confidence],
    })


def export_attention():
    payload = {"symbols": tasks.SYMBOLS, "tasks": {}}
    for task, setup in train_attention.SETUPS.items():
        result = load_result(f"attention_{task}")
        model = train_attention.build(task, np.random.default_rng(0))
        test_ids, test_targets = train_attention.make(task, 2000, np.random.default_rng(12345),
                                                      split="test")
        snapshots = []
        for step in train_attention.SNAPSHOTS[task]:
            nn.load(model, common.CHECKPOINTS / f"attention_{task}" / f"step{step:05d}.npz")
            weights = encode_weights(model)
            model.load_state_dict(decode_weights(weights))
            snapshots.append({"step": step, "weights": weights,
                              "exact": tasks.exact_match(model, test_ids, test_targets)})
        payload["tasks"][task] = {"config": setup, "snapshots": snapshots,
                                  "history": result["history"],
                                  "parameters": result["parameters"]}
    write("attention", payload)


def export_spirals():
    result = load_result("viewer_spirals")
    model = train_viewer.spiral_model(np.random.default_rng(0))
    x, y = data.spirals(150, noise=0.03, rng=np.random.default_rng(1))
    snapshots = []
    for entry in result["snapshots"]:
        nn.load(model, common.CHECKPOINTS / "viewer_spirals" / f"step{entry['step']:05d}.npz")
        snapshots.append({**entry, "weights": encode_weights(model)})
    write("spirals", {"points": np.round(x, 4).tolist(), "labels": y.tolist(),
                      "snapshots": snapshots})


def export_results():
    def optional(name):
        path = common.RESULTS / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    runs = []
    for file, label in [("cnn_mnist", "Convolutional, digits"), ("cnn_fashion", "Convolutional, clothing"),
                        ("mlp_mnist", "Fully connected, digits"), ("mlp_fashion", "Fully connected, clothing")]:
        result = optional(file)
        if result:
            runs.append({"name": label, "parameters": result["parameters"], "epochs": result["epochs"],
                         "accuracy": result["history"]["test_accuracy"][-1]})
    write("results", {"runs": runs, "independent": optional("compare_independent"),
                      "lockstep": optional("compare_lockstep"), "speed": optional("compare_speed")})


def main():
    export_results()
    export_spirals()
    export_attention()
    for name in ("mnist", "fashion"):
        export_images(name)


if __name__ == "__main__":
    main()
