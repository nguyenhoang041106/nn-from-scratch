"""A second, independent answer: every case again, against PyTorch's autograd."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
T = torch.nn.functional

from grad_cases import CASES, causal, filters, labels, pictures, tokens  # noqa: E402
from scratchnn import Tensor, nn  # noqa: E402
from scratchnn import functional as F  # noqa: E402


def dropout_mask(shape):
    return torch.from_numpy((np.random.default_rng(7).random(shape) >= 0.4) / 0.6)


def bn(x, gamma, beta, training, mean, var):
    return T.batch_norm(x, mean, var, gamma, beta, training=training, momentum=0.1, eps=1e-5)


def bn_train(x, g, b):
    c = x.shape[1]
    return bn(x, g, b, True, torch.zeros(c, dtype=x.dtype), torch.ones(c, dtype=x.dtype))


def bn_eval(x, g, b):
    c = x.shape[1]
    return bn(x, g, b, False, torch.linspace(-1, 1, c, dtype=x.dtype),
              torch.linspace(0.5, 2, c, dtype=x.dtype))


y = torch.from_numpy(labels)
checker = torch.from_numpy((np.arange(12).reshape(3, 4) % 2) * 1.0)

TORCH = {
    "add": lambda a, b: a + b,
    "add broadcast": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "mul same tensor": lambda a: a * a,
    "div": lambda a, b: a / b,
    "neg": lambda a: -a,
    "power": lambda a: a ** 3,
    "matmul": lambda a, b: a @ b,
    "matmul batched": lambda a, b: a @ b,
    "matmul broadcast": lambda a, b: a @ b,
    "exp": torch.exp,
    "log": torch.log,
    "sqrt": torch.sqrt,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
    "leaky_relu": lambda a: T.leaky_relu(a, 0.1),
    "gelu": lambda a: T.gelu(a, approximate="tanh"),
    "sum all": lambda a: a.sum(),
    "sum axis": lambda a: a.sum(dim=(0, 2)),
    "sum keepdims": lambda a: a.sum(dim=-1, keepdim=True),
    "mean all": lambda a: a.mean(),
    "mean axis": lambda a: a.mean(dim=1),
    "max all": lambda a: a.amax(),
    "max axis": lambda a: a.amax(dim=1),
    "max keepdims": lambda a: a.amax(dim=(1, 2), keepdim=True),
    "reshape": lambda a: a.reshape(4, -1),
    "transpose": lambda a: a.permute(2, 0, 1),
    "transpose all": lambda a: a.T,
    "getitem slice": lambda a: a[1:, ::2],
    "getitem repeated": lambda a: a[torch.tensor([0, 2, 0, 0])],
    "concat": lambda a, b: torch.cat([a, b], dim=1),
    "stack": lambda a, b: torch.stack([a, b], dim=1),
    "embedding": lambda w: T.embedding(torch.from_numpy(tokens), w),
    "softmax": lambda a: torch.softmax(a, dim=-1),
    "softmax axis 0": lambda a: torch.softmax(a, dim=0),
    "log_softmax": lambda a: torch.log_softmax(a, dim=1),
    "cross_entropy": lambda a: T.cross_entropy(a, y),
    "cross_entropy ignore": lambda a: T.cross_entropy(a, y, ignore_index=3),
    "cross_entropy smoothing": lambda a: T.cross_entropy(a, y, label_smoothing=0.1),
    "mse_loss": T.mse_loss,
    "bce_with_logits": lambda a: T.binary_cross_entropy_with_logits(a, checker),
    "masked_fill": lambda a: a.masked_fill(torch.from_numpy(causal), -5.0),
    "dropout": lambda a: a * dropout_mask(tuple(a.shape)),
    "conv2d": lambda x, w: T.conv2d(x, w),
    "conv2d bias": lambda x, w, b: T.conv2d(x, w, b),
    "conv2d stride padding": lambda x, w: T.conv2d(x, w, stride=2, padding=1),
    "conv2d uneven kernel": lambda x, w: T.conv2d(x, w, stride=(1, 2), padding=(2, 0)),
    "max_pool2d": lambda x: T.max_pool2d(x, 2),
    "max_pool2d overlapping": lambda x: T.max_pool2d(x, 3, stride=1, padding=1),
    "avg_pool2d": lambda x: T.avg_pool2d(x, 2),
    "avg_pool2d overlapping": lambda x: T.avg_pool2d(x, 3, stride=2, padding=1),
    "batch_norm 2d train": bn_train,
    "batch_norm 4d train": bn_train,
    "batch_norm eval": bn_eval,
    "layer_norm": lambda x, g, b: T.layer_norm(x, (x.shape[-1],), g, b),
    "sub from a number": lambda a: 2.0 - a,
    "number over tensor": lambda a: 2.0 / a,
    "sub broadcast left": lambda a, b: a - b,
    "div broadcast left": lambda a, b: a / b,
    "matmul broadcast right": lambda a, b: a @ b,
    "power negative": lambda a: a ** -1.5,
    "sum negative axis": lambda a: a.sum(dim=-2),
    "mean keepdims": lambda a: a.mean(dim=1, keepdim=True),
    "max negative axis": lambda a: a.amax(dim=-1),
    "transpose negative axes": lambda a: a.permute(-1, 0, 1),
    "concat last axis": lambda a, b: torch.cat([a, b], dim=-1),
    "stack last axis": lambda a, b: torch.stack([a, b], dim=-1),
    "log_softmax axis 0": lambda a: torch.log_softmax(a, dim=0),
    "softmax middle axis": lambda a: torch.softmax(a, dim=1),
    "masked_fill broadcast": lambda a: a.masked_fill(torch.from_numpy(causal), -5.0),
    "conv2d input only": lambda x: T.conv2d(x, torch.from_numpy(filters)),
    "conv2d weight only": lambda w: T.conv2d(torch.from_numpy(pictures), w),
    "batch_norm 2d eval": bn_eval,
}


def test_every_case_has_a_pytorch_twin():
    assert {c[0] for c in CASES} == set(TORCH)


@pytest.mark.parametrize("name,fn,inputs", CASES, ids=[c[0] for c in CASES])
def test_values_and_gradients_match_pytorch(name, fn, inputs):
    ours = [Tensor(a.copy(), requires_grad=True) for a in inputs]
    theirs = [torch.tensor(a, requires_grad=True) for a in inputs]
    out, expected = fn(*ours), TORCH[name](*theirs)
    np.testing.assert_allclose(out.data, expected.detach().numpy(), rtol=1e-12, atol=1e-12)

    weights = np.random.default_rng(1).normal(size=out.shape)
    out.backward(weights)
    expected.backward(torch.from_numpy(np.asarray(weights)).reshape(expected.shape))
    for mine, other in zip(ours, theirs):
        np.testing.assert_allclose(mine.grad, other.grad.numpy(), rtol=1e-10, atol=1e-10)


def lockstep(ours, batches, steps=15):
    """Train our model and its PyTorch mirror on the same batches, both in float64."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compare"))
    from mirror import mirror, their_name

    from scratchnn import optim, tasks

    theirs = mirror(ours)
    a = optim.AdamW(ours.parameters(), lr=3e-3, weight_decay=0.05)
    b = torch.optim.AdamW(theirs.parameters(), lr=3e-3, weight_decay=0.05)
    for x, y in batches[:steps]:
        a.zero_grad()
        b.zero_grad()
        scores = ours(Tensor(x) if x.dtype.kind == "f" else x)
        other = theirs(torch.from_numpy(x))
        if scores.ndim == 3:
            mine = tasks.sequence_loss(scores, y)
            their = T.cross_entropy(other.flatten(0, 1), torch.from_numpy(y).flatten(),
                                    ignore_index=tasks.IGNORE)
        else:
            mine = F.cross_entropy(scores, y)
            their = T.cross_entropy(other, torch.from_numpy(y))
        assert mine.item() == pytest.approx(their.item(), rel=1e-10)
        mine.backward()
        their.backward()
        a.step()
        b.step()
    state = theirs.state_dict()
    for name, value in ours.state_dict().items():
        np.testing.assert_allclose(value, state[their_name(name)].numpy(), rtol=1e-8, atol=1e-9,
                                   err_msg=name)


def test_a_cnn_with_batch_norm_trains_in_step_with_pytorch():
    rng = np.random.default_rng(0)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1, bias=False, rng=rng), nn.BatchNorm(4),
                          nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 5, rng=rng))
    batches = [(rng.normal(size=(8, 1, 8, 8)), rng.integers(0, 5, size=8)) for _ in range(15)]
    lockstep(model.to(np.float64), batches)


def test_a_transformer_trains_in_step_with_pytorch():
    from scratchnn import tasks

    rng = np.random.default_rng(0)
    model = nn.Transformer(len(tasks.SYMBOLS), 8, dim=16, heads=2, layers=2, rng=rng)
    batches = [tasks.copy_task("sort", 8, rng, length=4) for _ in range(15)]
    lockstep(model.to(np.float64), batches)
