"""A training loop for classifiers."""
from __future__ import annotations

import time

import numpy as np

from . import data, optim
from .functional import cross_entropy
from .tensor import Tensor, no_grad


def evaluate(model, x, y, batch_size=500):
    """Mean loss and accuracy, with dropout off and running statistics in use."""
    was_training = model.training
    model.eval()
    total_loss, right = 0.0, 0
    with no_grad():
        for bx, by in data.batches(x, y, batch_size):
            scores = model(Tensor(bx))
            total_loss += cross_entropy(scores, by).item() * len(by)
            right += int((scores.data.argmax(axis=1) == by).sum())
    model.train(was_training)
    return total_loss / len(y), right / len(y)


def fit(model, x, y, optimizer, epochs, batch_size, rng, test=None, schedule=None,
        clip=None, augment=None, on_step=None, verbose=False):
    """Train ``model`` and return a history of loss (and accuracy on ``test``)."""
    history = {"loss": [], "test_loss": [], "test_accuracy": [], "seconds": []}
    step = 0
    for epoch in range(epochs):
        started, total, seen = time.perf_counter(), 0.0, 0
        model.train()
        for bx, by in data.batches(x, y, batch_size, rng=rng):
            if augment is not None:
                bx = augment(bx)
            if schedule is not None:
                optimizer.lr = schedule(step)
            optimizer.zero_grad()
            loss = cross_entropy(model(Tensor(bx)), by)
            loss.backward()
            if clip is not None:
                optim.clip_grad_norm(optimizer.params, clip)
            optimizer.step()
            total += loss.item() * len(by)
            seen += len(by)
            step += 1
            if on_step is not None:
                on_step(step, model)
        history["loss"].append(total / seen)
        history["seconds"].append(time.perf_counter() - started)
        line = f"epoch {epoch + 1}/{epochs}  loss {history['loss'][-1]:.4f}"
        if test is not None:
            test_loss, accuracy = evaluate(model, *test)
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(accuracy)
            line += f"  test accuracy {accuracy:.4f}"
        if verbose:
            print(f"{line}  ({history['seconds'][-1]:.1f} s)", flush=True)
    return history
