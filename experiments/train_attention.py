"""Small transformers on generated sequence problems.

    python experiments/train_attention.py            # addition, reverse and sort

Snapshots of the weights are kept at chosen steps so the visualiser can show
the attention patterns forming.
"""
import argparse
import time

import numpy as np

import common
from scratchnn import nn, optim, tasks

SETUPS = {
    "addition": dict(length=11, dim=48, heads=4, layers=2, steps=3000, batch=128, digits=3),
    "reverse": dict(length=16, dim=48, heads=4, layers=2, steps=2000, batch=64, digits=8),
    "sort": dict(length=16, dim=48, heads=4, layers=2, steps=3000, batch=64, digits=8),
}
SNAPSHOTS = {"addition": [0, 100, 200, 250, 300, 400, 700, 3000],
             "reverse": [0, 25, 50, 75, 100, 150, 300, 2000],
             "sort": [0, 100, 200, 300, 500, 1000, 3000]}


def make(task, count, rng, split="train"):
    if task == "addition":
        return tasks.addition(count, rng, digits=SETUPS[task]["digits"], split=split)
    return tasks.copy_task(task, count, rng, length=SETUPS[task]["digits"])


def build(task, rng):
    s = SETUPS[task]
    return nn.Transformer(len(tasks.SYMBOLS), s["length"], dim=s["dim"], heads=s["heads"],
                          layers=s["layers"], hidden=2 * s["dim"], rng=rng)


def train_task(task, seed):
    setup = SETUPS[task]
    rng = np.random.default_rng(seed)
    model = build(task, rng)
    optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05)
    schedule = optim.cosine_schedule(3e-3, setup["steps"], warmup=200, floor=1e-4)
    test_ids, test_targets = make(task, 2000, np.random.default_rng(12345), split="test")
    history = {"step": [], "loss": [], "test_exact": []}
    folder = common.CHECKPOINTS / f"attention_{task}"
    folder.mkdir(parents=True, exist_ok=True)
    started, recent = time.perf_counter(), []
    for step in range(setup["steps"] + 1):
        if step in SNAPSHOTS[task]:
            nn.save(model, folder / f"step{step:05d}.npz")
        if step % 100 == 0:
            exact = tasks.exact_match(model, test_ids, test_targets)
            history["step"].append(step)
            history["loss"].append(float(np.mean(recent)) if recent else None)
            history["test_exact"].append(exact)
            recent = []
            print(f"{task} step {step:5d}  test exact match {exact:.4f}", flush=True)
        if step == setup["steps"]:
            break
        ids, targets = make(task, setup["batch"], rng)
        optimizer.lr = schedule(step)
        optimizer.zero_grad()
        loss = tasks.sequence_loss(model(ids), targets)
        loss.backward()
        optim.clip_grad_norm(optimizer.params, 1.0)
        optimizer.step()
        recent.append(loss.item())
    common.save_result(f"attention_{task}", {
        "parameters": model.num_parameters(), "seed": seed, "setup": setup,
        "test_examples": 2000, "seconds": time.perf_counter() - started, "history": history})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*", default=list(SETUPS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for task in args.tasks:
        train_task(task, args.seed)


if __name__ == "__main__":
    main()
