"""Fully connected network on MNIST.  python experiments/train_mlp.py"""
import argparse

import numpy as np

import common
from scratchnn import data, nn, optim, train


def build(rng):
    dropout = nn.Dropout(0.2, seed=int(rng.integers(1 << 31)))
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256, rng=rng), nn.ReLU(), dropout,
                         nn.Linear(256, 128, rng=rng), nn.ReLU(), nn.Linear(128, 10, rng=rng))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mnist", choices=["mnist", "fashion"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sets = data.load_images(args.data)
    train_x, test_x = data.prepare_images(sets["train_x"]), data.prepare_images(sets["test_x"])
    rng = np.random.default_rng(args.seed)
    model = build(rng)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(train_x) / 128))
    history = train.fit(model, train_x, sets["train_y"], optimizer, args.epochs, 128, rng,
                        test=(test_x, sets["test_y"]),
                        schedule=optim.cosine_schedule(2e-3, steps, warmup=200), verbose=True)
    common.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    nn.save(model, common.CHECKPOINTS / f"mlp_{args.data}.npz")
    common.save_result(f"mlp_{args.data}", {
        "parameters": model.num_parameters(), "epochs": args.epochs, "seed": args.seed,
        "history": history})


if __name__ == "__main__":
    main()
