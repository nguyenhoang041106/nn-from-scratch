"""Compare scratchnn with PyTorch on accuracy and speed.

    python compare/compare.py lockstep      same weights, same batches
    python compare/compare.py independent   each library with its own random start
    python compare/compare.py speed         milliseconds per training step

Every part writes a JSON file to results/.
"""
import argparse
import os
import sys
import time
from pathlib import Path

THREADS = 2  # for both libraries; NumPy reads these only when it is first imported
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(THREADS)

import numpy as np
import torch
from torch.nn import functional as T

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "compare")]

import common  # noqa: E402
import train_attention  # noqa: E402
import train_cnn  # noqa: E402
import train_mlp  # noqa: E402
from mirror import mirror  # noqa: E402
from scratchnn import Tensor, data, functional as F, no_grad, optim, tasks  # noqa: E402

BATCH = 128


def image_sets(name):
    sets = data.load_images(name)
    stats = (0.1307, 0.3081) if name == "mnist" else (0.286, 0.353)
    return (data.prepare_images(sets["train_x"], *stats), sets["train_y"].astype(np.int64),
            data.prepare_images(sets["test_x"], *stats), sets["test_y"].astype(np.int64))


def build(kind, rng):
    if kind == "mlp":
        model = train_mlp.build(rng)
    elif kind == "cnn":
        model = train_cnn.build(rng)
    else:
        model = train_attention.build("sort", rng)
    return model


def without_dropout(model):
    for module in model.modules():
        if hasattr(module, "p"):
            module.p = 0.0
    return model


def fresh_torch(model, seed, kind):
    """The same architecture, initialised by PyTorch itself."""
    torch.manual_seed(seed)
    theirs = mirror(model)
    for module in theirs.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    if kind == "transformer":  # PyTorch's default embedding spread (1.0) is not ours (0.1)
        for table in (theirs.tokens, theirs.positions):
            torch.nn.init.normal_(table.weight, std=0.1)
    return theirs


def our_step(model, optimizer, x, y):
    optimizer.zero_grad()
    scores = model(Tensor(x) if x.dtype.kind == "f" else x)
    loss = tasks.sequence_loss(scores, y) if scores.ndim == 3 else F.cross_entropy(scores, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def torch_step(model, optimizer, x, y):
    optimizer.zero_grad()
    scores = model(torch.from_numpy(x))
    if scores.ndim == 3:
        loss = T.cross_entropy(scores.flatten(0, 1), torch.from_numpy(y).flatten(),
                               ignore_index=tasks.IGNORE)
    else:
        loss = T.cross_entropy(scores, torch.from_numpy(y))
    loss.backward()
    optimizer.step()
    return loss.item()


def our_accuracy(model, x, y):
    model.eval()
    with no_grad():
        guess = np.concatenate([model(Tensor(b) if b.dtype.kind == "f" else b).data.argmax(-1)
                                for b, _ in data.batches(x, y, 500)])
    model.train()
    return score(guess, y)


def torch_accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        guess = np.concatenate([model(torch.from_numpy(b)).argmax(-1).numpy()
                                for b, _ in data.batches(x, y, 500)])
    model.train()
    return score(guess, y)


def score(guess, y):
    if y.ndim == 1:
        return float((guess == y).mean())
    return float(((guess == y) | (y == tasks.IGNORE)).all(axis=1).mean())  # exact answers


def plan(kind, name, seed):
    """Batches, test data, step count and learning rate, identical for both libraries."""
    rng = np.random.default_rng(seed + 100)
    if kind == "transformer":
        steps = 1500
        test = train_attention.make("sort", 2000, np.random.default_rng(12345))
        batches = (train_attention.make("sort", 64, rng) for _ in range(steps))
        return batches, test, steps, 3e-3
    x, y, test_x, test_y = image_sets(name)
    epochs = {"mlp": 6, "cnn": 4}[kind]
    steps = epochs * int(np.ceil(len(x) / BATCH))
    batches = (batch for _ in range(epochs) for batch in data.batches(x, y, BATCH, rng=rng))
    return batches, (test_x, test_y), steps, 2e-3 if kind == "mlp" else 3e-3


WEIGHT_DECAY = {"mlp": 0.01, "cnn": 0.05, "transformer": 0.05}


def lockstep():
    """One random start, one order of batches, both libraries side by side (float32)."""
    results = []
    for kind, name in [("mlp", "mnist"), ("cnn", "mnist"), ("transformer", "sort")]:
        batches, test, steps, peak = plan(kind, name, 0)
        ours = without_dropout(build(kind, np.random.default_rng(0)))
        theirs = mirror(ours)
        a = optim.AdamW(ours.parameters(), lr=peak, weight_decay=WEIGHT_DECAY[kind])
        b = torch.optim.AdamW(theirs.parameters(), lr=peak, weight_decay=WEIGHT_DECAY[kind])
        rate = optim.cosine_schedule(peak, steps, warmup=200)
        mine, other = [], []
        for step, (x, y) in enumerate(batches):
            a.lr = rate(step)
            for group in b.param_groups:
                group["lr"] = rate(step)
            mine.append(our_step(ours, a, x, y))
            other.append(torch_step(theirs, b, x, y))
        gap = np.abs(np.array(mine) - np.array(other))
        row = {"model": kind, "data": name, "steps": steps,
               "max_loss_gap_first_10_steps": float(gap[:10].max()),
               "max_loss_gap_all_steps": float(gap.max()),
               "accuracy_scratchnn": our_accuracy(ours, *test),
               "accuracy_pytorch": torch_accuracy(theirs, *test)}
        print(row, flush=True)
        results.append(row)
    common.save_result("compare_lockstep", {"torch": torch.__version__, "rows": results})


def independent(seeds, first_seed=0, only=None):
    results = []
    for kind, name in [("mlp", "mnist"), ("mlp", "fashion"), ("transformer", "sort"),
                       ("cnn", "mnist"), ("cnn", "fashion")]:
        if only and only != f"{kind}-{name}":
            continue
        row = {"model": kind, "data": name, "scratchnn": [], "pytorch": []}
        for seed in range(first_seed, first_seed + seeds):
            for library in ("scratchnn", "pytorch"):
                batches, test, steps, peak = plan(kind, name, seed if library == "scratchnn"
                                                  else seed + 1000)
                model = build(kind, np.random.default_rng(seed))
                rate = optim.cosine_schedule(peak, steps, warmup=200)
                if library == "scratchnn":
                    optimizer = optim.AdamW(model.parameters(), lr=peak,
                                            weight_decay=WEIGHT_DECAY[kind])
                    for step, (x, y) in enumerate(batches):
                        optimizer.lr = rate(step)
                        our_step(model, optimizer, x, y)
                    row[library].append(our_accuracy(model, *test))
                else:
                    theirs = fresh_torch(model, seed, kind)
                    optimizer = torch.optim.AdamW(theirs.parameters(), lr=peak,
                                                  weight_decay=WEIGHT_DECAY[kind])
                    for step, (x, y) in enumerate(batches):
                        for group in optimizer.param_groups:
                            group["lr"] = rate(step)
                        torch_step(theirs, optimizer, x, y)
                    row[library].append(torch_accuracy(theirs, *test))
                print(kind, name, seed, library, row[library][-1], flush=True)
        results.append(row)
        common.save_result(f"compare_seeds_{only}" if only else "compare_independent",
                           {"torch": torch.__version__, "seeds": seeds, "first_seed": first_seed,
                            "rows": results})


def time_of(function, repeats):
    function()  # warm up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def speed():
    rng = np.random.default_rng(0)
    results = []
    for kind in ("mlp", "cnn", "transformer"):
        if kind == "transformer":
            x, y = train_attention.make("sort", 64, rng)
        else:
            x = rng.normal(size=(BATCH, 1, 28, 28)).astype(np.float32)
            y = rng.integers(0, 10, size=BATCH)
        ours = build(kind, np.random.default_rng(0))
        theirs = mirror(ours)
        a = optim.AdamW(ours.parameters())
        b = torch.optim.AdamW(theirs.parameters())
        row = {"model": kind, "batch": len(x), "parameters": ours.num_parameters(),
               "train_ms_scratchnn": time_of(lambda: our_step(ours, a, x, y), 30),
               "train_ms_pytorch": time_of(lambda: torch_step(theirs, b, x, y), 30)}
        row["ratio"] = row["train_ms_scratchnn"] / row["train_ms_pytorch"]
        print(row, flush=True)
        results.append(row)
    common.save_result("compare_speed", {"torch": torch.__version__, "threads": THREADS,
                                         "rows": results})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["lockstep", "independent", "speed"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--only", help="one independent row, such as cnn-mnist")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    if args.part == "independent":
        independent(args.seeds, args.first_seed, args.only)
    else:
        {"lockstep": lockstep, "speed": speed}[args.part]()


if __name__ == "__main__":
    main()
