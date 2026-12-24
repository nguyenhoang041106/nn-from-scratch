"""Convolutional networks on MNIST or Fashion-MNIST.

    python experiments/train_cnn.py --data mnist --epochs 8
"""
import argparse

import numpy as np

import common
from scratchnn import data, nn, optim, train


def build(rng, dropout=0.3):
    def block(inp, out):
        return [nn.Conv2d(inp, out, 3, padding=1, bias=False, rng=rng), nn.BatchNorm(out),
                nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(*block(1, 16), *block(16, 32), nn.Flatten(),
                         nn.Linear(32 * 7 * 7, 128, rng=rng), nn.ReLU(),
                         nn.Dropout(dropout, seed=int(rng.integers(1 << 31))),
                         nn.Linear(128, 10, rng=rng))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mnist", choices=["mnist", "fashion"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shift", type=int, default=2, help="random shift in pixels, 0 for none")
    args = parser.parse_args()

    sets = data.load_images(args.data)
    stats = (0.1307, 0.3081) if args.data == "mnist" else (0.286, 0.353)
    train_x = data.prepare_images(sets["train_x"], *stats)
    test_x = data.prepare_images(sets["test_x"], *stats)
    rng = np.random.default_rng(args.seed)
    model = build(rng)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    steps = args.epochs * int(np.ceil(len(train_x) / 128))
    augment = (lambda batch: data.random_shift(batch, args.shift, rng)) if args.shift else None
    history = train.fit(model, train_x, sets["train_y"], optimizer, args.epochs, 128, rng,
                        test=(test_x, sets["test_y"]), augment=augment,
                        schedule=optim.cosine_schedule(3e-3, steps, warmup=200), verbose=True)
    common.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    name = f"cnn_{args.data}" + ("" if args.seed == 0 else f"_seed{args.seed}")
    nn.save(model, common.CHECKPOINTS / f"{name}.npz")
    common.save_result(name, {"parameters": model.num_parameters(), "epochs": args.epochs,
                              "seed": args.seed, "shift": args.shift, "history": history})


if __name__ == "__main__":
    main()
