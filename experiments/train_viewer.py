"""Small models made to be looked at, with snapshots taken during training.

    python experiments/train_viewer.py

The image networks use 5x5 first filters and no batch normalisation, so that the
browser can run them and the filters are readable.
"""
import numpy as np

import common
from scratchnn import data, nn, optim, train

IMAGE_STEPS = [0, 10, 25, 50, 100, 200, 400, 800, 1600, 2814]
SPIRAL_STEPS = [0, 40, 150, 250, 300, 350, 400, 500, 600, 900, 1200, 2400]
STATS = {"mnist": (0.1307, 0.3081), "fashion": (0.286, 0.353)}


def image_model(rng):
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, padding=2, rng=rng), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 5, padding=2, rng=rng), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
        nn.Linear(16 * 7 * 7, 64, rng=rng), nn.ReLU(), nn.Linear(64, 10, rng=rng))


def spiral_model(rng):
    return nn.Sequential(nn.Linear(2, 16, rng=rng), nn.Tanh(), nn.Linear(16, 16, rng=rng),
                         nn.Tanh(), nn.Linear(16, 3, rng=rng))


def train_images(name, seed=0):
    sets = data.load_images(name)
    x = data.prepare_images(sets["train_x"], *STATS[name])
    test = (data.prepare_images(sets["test_x"], *STATS[name]), sets["test_y"])
    rng = np.random.default_rng(seed)
    model = image_model(rng)
    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    folder = common.CHECKPOINTS / f"viewer_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    snapshots = []

    def keep(step, current):
        if step in IMAGE_STEPS:
            nn.save(current, folder / f"step{step:05d}.npz")
            snapshots.append({"step": step, "accuracy": train.evaluate(current, *test)[1]})
            current.train()
            print(name, snapshots[-1], flush=True)

    keep(0, model)
    steps = IMAGE_STEPS[-1]
    epochs = int(np.ceil(steps / np.ceil(len(x) / 64)))
    train.fit(model, x, sets["train_y"], optimizer, epochs, 64, rng, on_step=keep,
              schedule=optim.cosine_schedule(2e-3, epochs * int(np.ceil(len(x) / 64)), warmup=100))
    common.save_result(f"viewer_{name}", {"parameters": model.num_parameters(),
                                          "snapshots": snapshots})


def train_spirals(seed=0):
    x, y = data.spirals(150, noise=0.03, rng=np.random.default_rng(1))
    test_x, test_y = data.spirals(150, noise=0.03, rng=np.random.default_rng(2))
    rng = np.random.default_rng(seed)
    model = spiral_model(rng)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    folder = common.CHECKPOINTS / "viewer_spirals"
    folder.mkdir(parents=True, exist_ok=True)
    snapshots = []

    def keep(step, current):
        if step in SPIRAL_STEPS:
            nn.save(current, folder / f"step{step:05d}.npz")
            snapshots.append({"step": step, "accuracy": train.evaluate(current, test_x, test_y)[1]})
            current.train()
            print("spirals", snapshots[-1], flush=True)

    keep(0, model)
    per_epoch = int(np.ceil(len(x) / 90))
    train.fit(model, x, y, optimizer, SPIRAL_STEPS[-1] // per_epoch, 90, rng, on_step=keep)
    common.save_result("viewer_spirals", {"parameters": model.num_parameters(),
                                          "snapshots": snapshots})


if __name__ == "__main__":
    train_spirals()
    for dataset in ("mnist", "fashion"):
        train_images(dataset)
