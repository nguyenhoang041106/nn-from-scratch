"""Small sequence problems, generated on the fly, for the attention models.

Every problem is a string of symbols that a model reads left to right. At each
position it must predict the next symbol, but only the answer part is scored:
the other targets are ``IGNORE``. A row and its targets are offset by one, so
the last symbol of the answer appears only as a target.
"""
from __future__ import annotations

import numpy as np

from .functional import cross_entropy
from .tensor import no_grad

SYMBOLS = "0123456789+="
PLUS, EQUALS = 10, 11
IGNORE = -100
HELD_OUT_EVERY = 10  # one sum in ten is kept for testing


def _digits(numbers, count):
    """Most significant digit first."""
    return (numbers[:, None] // 10 ** np.arange(count - 1, -1, -1)) % 10


def _held_out(a, b):
    # A fixed scramble of the pair, so the test set is the same for everyone. The
    # order of the two numbers is ignored: a+b and b+a are on the same side.
    low, high = np.minimum(a, b), np.maximum(a, b)
    return ((low * 7919 + high * 104729) % 1009) % HELD_OUT_EVERY == 0


def is_held_out(ids, digits=3):
    power = 10 ** np.arange(digits - 1, -1, -1)
    return _held_out(ids[:, :digits] @ power, ids[:, digits + 1:2 * digits + 1] @ power)


def addition(count, rng, digits=3, split="train"):
    """"123+456=975" -> answer 579 written smallest digit first, padded: 9750.

    Writing it backwards lets the model work like on paper: units first, then
    carry to the tens.
    """
    a, b = np.empty(0, np.int64), np.empty(0, np.int64)
    while len(a) < count:
        x = rng.integers(0, 10 ** digits, size=2 * count)
        y = rng.integers(0, 10 ** digits, size=2 * count)
        keep = _held_out(x, y) == (split == "test")
        a, b = np.concatenate([a, x[keep]]), np.concatenate([b, y[keep]])
    a, b = a[:count], b[:count]
    answer = _digits(a + b, digits + 1)[:, ::-1]
    full = np.concatenate([_digits(a, digits), np.full((count, 1), PLUS), _digits(b, digits),
                           np.full((count, 1), EQUALS), answer], axis=1)
    return _shift(full, 2 * digits + 2)


def copy_task(name, count, rng, length=8):
    """Read ``length`` digits and "=", then write them "reverse"d or "sort"ed."""
    digits = rng.integers(0, 10, size=(count, length))
    if name == "reverse":
        answer = digits[:, ::-1]
    elif name == "sort":
        answer = np.sort(digits, axis=1)
    else:
        raise ValueError(f"unknown task {name!r}")
    full = np.concatenate([digits, np.full((count, 1), EQUALS), answer], axis=1)
    return _shift(full, length + 1)


def _shift(full, answer_starts):
    ids, targets = full[:, :-1], full[:, 1:].copy()
    targets[:, :answer_starts - 1] = IGNORE
    return ids, targets


def sequence_loss(scores, targets):
    """Cross-entropy over all scored positions of a batch of sequences."""
    return cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1),
                         ignore_index=IGNORE)


def exact_match(model, ids, targets, batch_size=500):
    """Share of problems whose whole answer is right.

    Scoring with the true symbols as context gives the same result as letting the
    model write its own answer: both are right exactly when every step is.
    """
    was_training = model.training
    model.eval()
    right = 0
    with no_grad():
        for start in range(0, len(ids), batch_size):
            guess = model(ids[start:start + batch_size]).data.argmax(axis=-1)
            want = targets[start:start + batch_size]
            right += int(((guess == want) | (want == IGNORE)).all(axis=1).sum())
    model.train(was_training)
    return right / len(ids)
