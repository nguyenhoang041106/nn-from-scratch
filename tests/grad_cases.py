"""One or more gradient cases for every operation in the library.

Each case is (name, function, inputs). ``tests/test_gradients.py`` checks them
against finite differences, ``tests/test_against_torch.py`` against PyTorch's
autograd, and a coverage test fails if an operation exists with no case here.

Inputs are kept away from kinks (ReLU at 0, ties in a maximum), where a finite
difference has no single right answer.
"""
import numpy as np

import scratchnn as sn
from scratchnn import functional as F

rng = np.random.default_rng(1234)


def normal(*shape):
    return rng.normal(size=shape)


def positive(*shape):
    return rng.uniform(0.5, 2.0, size=shape)


def off_zero(*shape):
    x = rng.normal(size=shape)
    return x + np.sign(x) * 0.05


def distinct(*shape):
    """Values at least 0.01 apart, so no maximum is nearly tied."""
    n = int(np.prod(shape))
    return (rng.permutation(n) * 0.01 - n * 0.005).reshape(shape)


labels = np.array([0, 3, 1, 3])
tokens = np.array([[1, 4, 4], [0, 2, 1]])
causal = np.triu(np.ones((3, 3), dtype=bool), k=1)
filters = rng.normal(size=(3, 2, 3, 3))  # held fixed where only one side is differentiated
pictures = rng.normal(size=(2, 2, 4, 4))


def seeded_dropout(x):
    return F.dropout(x, 0.4, rng=np.random.default_rng(7), training=True)


def batch_norm_train(x, gamma, beta):
    return F.batch_norm(x, gamma, beta, np.zeros(x.shape[1]), np.ones(x.shape[1]), training=True)


def batch_norm_eval(x, gamma, beta):
    return F.batch_norm(x, gamma, beta, np.linspace(-1, 1, x.shape[1]),
                        np.linspace(0.5, 2, x.shape[1]), training=False)


CASES = [
    ("add", lambda a, b: a + b, [normal(3, 4), normal(3, 4)]),
    ("add broadcast", lambda a, b: a + b, [normal(2, 1, 4), normal(3, 1)]),
    ("sub", lambda a, b: a - b, [normal(3, 4), normal(4)]),
    ("mul", lambda a, b: a * b, [normal(3, 4), normal(3, 1)]),
    ("mul same tensor", lambda a: a * a, [normal(5)]),
    ("div", lambda a, b: a / b, [normal(3, 4), positive(4)]),
    ("neg", lambda a: -a, [normal(3)]),
    ("power", lambda a: a ** 3, [normal(3, 2)]),
    ("matmul", lambda a, b: a @ b, [normal(3, 4), normal(4, 5)]),
    ("matmul batched", lambda a, b: a @ b, [normal(2, 3, 4), normal(2, 4, 3)]),
    ("matmul broadcast", lambda a, b: a @ b, [normal(2, 3, 3, 4), normal(4, 2)]),
    ("exp", lambda a: a.exp(), [normal(3, 3)]),
    ("log", lambda a: a.log(), [positive(3, 3)]),
    ("sqrt", lambda a: a.sqrt(), [positive(3, 3)]),
    ("tanh", lambda a: a.tanh(), [normal(3, 3)]),
    ("sigmoid", lambda a: a.sigmoid(), [normal(3, 3) * 4]),
    ("relu", lambda a: a.relu(), [off_zero(4, 5)]),
    ("leaky_relu", lambda a: F.leaky_relu(a, 0.1), [off_zero(4, 5)]),
    ("gelu", lambda a: F.gelu(a), [normal(4, 5) * 2]),
    ("sum all", lambda a: a.sum(), [normal(3, 4)]),
    ("sum axis", lambda a: a.sum(axis=(0, 2)), [normal(2, 3, 4)]),
    ("sum keepdims", lambda a: a.sum(axis=-1, keepdims=True), [normal(2, 3)]),
    ("mean all", lambda a: a.mean(), [normal(3, 4)]),
    ("mean axis", lambda a: a.mean(axis=1), [normal(2, 3, 4)]),
    ("max all", lambda a: a.max(), [distinct(3, 4)]),
    ("max axis", lambda a: a.max(axis=1), [distinct(3, 4)]),
    ("max keepdims", lambda a: a.max(axis=(1, 2), keepdims=True), [distinct(2, 3, 4)]),
    ("reshape", lambda a: a.reshape(4, -1), [normal(2, 3, 4)]),
    ("transpose", lambda a: a.transpose(2, 0, 1), [normal(2, 3, 4)]),
    ("transpose all", lambda a: a.T, [normal(2, 3)]),
    ("getitem slice", lambda a: a[1:, ::2], [normal(3, 5)]),
    ("getitem repeated", lambda a: a[np.array([0, 2, 0, 0])], [normal(3, 4)]),
    ("concat", lambda a, b: sn.concat([a, b], axis=1), [normal(2, 3), normal(2, 2)]),
    ("stack", lambda a, b: sn.stack([a, b], axis=1), [normal(2, 3), normal(2, 3)]),
    ("embedding", lambda w: F.embedding(w, tokens), [normal(5, 3)]),
    ("softmax", lambda a: F.softmax(a, axis=-1), [normal(3, 5) * 3]),
    ("softmax axis 0", lambda a: F.softmax(a, axis=0), [normal(3, 5)]),
    ("log_softmax", lambda a: F.log_softmax(a, axis=1), [normal(3, 5) * 3]),
    ("cross_entropy", lambda a: F.cross_entropy(a, labels), [normal(4, 5)]),
    ("cross_entropy ignore", lambda a: F.cross_entropy(a, labels, ignore_index=3), [normal(4, 5)]),
    ("cross_entropy smoothing", lambda a: F.cross_entropy(a, labels, label_smoothing=0.1),
     [normal(4, 5)]),
    ("mse_loss", lambda a, b: F.mse_loss(a, b), [normal(3, 4), normal(3, 4)]),
    ("bce_with_logits", lambda a: F.bce_with_logits(a, (np.arange(12).reshape(3, 4) % 2) * 1.0),
     [normal(3, 4) * 3]),
    ("masked_fill", lambda a: F.masked_fill(a, causal, -5.0), [normal(2, 3, 3)]),
    ("dropout", seeded_dropout, [normal(4, 6)]),
    ("conv2d", lambda x, w: F.conv2d(x, w), [normal(2, 3, 5, 6), normal(4, 3, 3, 3)]),
    ("conv2d bias", lambda x, w, b: F.conv2d(x, w, b),
     [normal(2, 2, 4, 4), normal(3, 2, 3, 3), normal(3)]),
    ("conv2d stride padding", lambda x, w: F.conv2d(x, w, stride=2, padding=1),
     [normal(2, 2, 7, 6), normal(3, 2, 3, 3)]),
    ("conv2d uneven kernel", lambda x, w: F.conv2d(x, w, stride=(1, 2), padding=(2, 0)),
     [normal(1, 2, 4, 7), normal(2, 2, 5, 3)]),
    ("max_pool2d", lambda x: F.max_pool2d(x, 2), [distinct(2, 3, 4, 6)]),
    ("max_pool2d overlapping", lambda x: F.max_pool2d(x, 3, stride=1, padding=1),
     [distinct(1, 2, 4, 4)]),
    ("avg_pool2d", lambda x: F.avg_pool2d(x, 2), [normal(2, 3, 4, 6)]),
    ("avg_pool2d overlapping", lambda x: F.avg_pool2d(x, 3, stride=2, padding=1),
     [normal(1, 2, 5, 5)]),
    ("batch_norm 2d train", batch_norm_train, [normal(5, 3), positive(3), normal(3)]),
    ("batch_norm 4d train", batch_norm_train, [normal(3, 2, 4, 4), positive(2), normal(2)]),
    ("batch_norm eval", batch_norm_eval, [normal(3, 2, 4, 4), positive(2), normal(2)]),
    ("layer_norm", lambda x, g, b: F.layer_norm(x, g, b), [normal(2, 3, 5), positive(5), normal(5)]),
    # branches and argument forms inside an operation that the cases above never reach
    ("sub from a number", lambda a: 2.0 - a, [normal(3, 4)]),
    ("number over tensor", lambda a: 2.0 / a, [positive(3, 4)]),
    ("sub broadcast left", lambda a, b: a - b, [normal(4), normal(3, 4)]),
    ("div broadcast left", lambda a, b: a / b, [normal(3, 1), positive(3, 4)]),
    ("matmul broadcast right", lambda a, b: a @ b, [normal(3, 4), normal(2, 3, 4, 2)]),
    ("power negative", lambda a: a ** -1.5, [positive(3, 3)]),
    ("sum negative axis", lambda a: a.sum(axis=-2), [normal(2, 3, 4)]),
    ("mean keepdims", lambda a: a.mean(axis=1, keepdims=True), [normal(2, 3, 4)]),
    ("max negative axis", lambda a: a.max(axis=-1), [distinct(3, 4)]),
    ("transpose negative axes", lambda a: a.transpose(-1, 0, 1), [normal(3, 3, 3)]),
    ("concat last axis", lambda a, b: sn.concat([a, b], axis=-1), [normal(2, 3), normal(2, 2)]),
    ("stack last axis", lambda a, b: sn.stack([a, b], axis=-1), [normal(2, 3), normal(2, 3)]),
    ("log_softmax axis 0", lambda a: F.log_softmax(a, axis=0), [normal(3, 5) * 3]),
    ("softmax middle axis", lambda a: F.softmax(a, axis=1), [normal(2, 4, 3)]),
    ("masked_fill broadcast", lambda a: F.masked_fill(a, causal, -5.0), [normal(2, 2, 3, 3)]),
    ("conv2d input only", lambda x: F.conv2d(x, sn.Tensor(filters)), [normal(2, 2, 4, 4)]),
    ("conv2d weight only", lambda w: F.conv2d(sn.Tensor(pictures), w), [normal(3, 2, 3, 3)]),
    ("batch_norm 2d eval", batch_norm_eval, [normal(5, 3), positive(3), normal(3)]),
]
