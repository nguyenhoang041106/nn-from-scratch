import numpy as np
import pytest

from scratchnn import nn, optim


def param(values, grad):
    p = nn.Parameter(np.array(values, dtype=np.float64))
    p.grad = np.array(grad, dtype=np.float64)
    return p


def test_sgd_step_by_hand():
    p = param([1.0], [2.0])
    opt = optim.SGD([p], lr=0.1, momentum=0.5)
    opt.step()
    assert p.data.tolist() == pytest.approx([0.8])   # velocity 2
    opt.step()
    assert p.data.tolist() == pytest.approx([0.5])   # velocity 3


def test_adam_first_step_has_the_size_of_the_learning_rate():
    p = param([1.0, 1.0], [1000.0, -0.001])
    optim.Adam([p], lr=0.01).step()
    np.testing.assert_allclose(p.data, [0.99, 1.01], rtol=1e-4)


def test_parameters_without_a_gradient_are_left_alone():
    p = nn.Parameter(np.ones(2))
    optim.AdamW([p], lr=0.1, weight_decay=0.5).step()
    assert p.data.tolist() == [1.0, 1.0]


def test_clip_grad_norm():
    a, b = param([0.0], [3.0]), param([0.0], [4.0])
    assert optim.clip_grad_norm([a, b], 1.0) == pytest.approx(5.0)
    assert np.hypot(a.grad[0], b.grad[0]) == pytest.approx(1.0, rel=1e-5)


def test_cosine_schedule_warms_up_then_falls_to_the_floor():
    rate = optim.cosine_schedule(1.0, total_steps=110, warmup=10, floor=0.1)
    assert rate(0) == pytest.approx(0.1)
    assert rate(9) == pytest.approx(1.0)
    assert rate(59) > rate(60)
    assert rate(109) == pytest.approx(0.1, abs=1e-3)


@pytest.mark.parametrize("name,kwargs", [
    ("SGD", dict(lr=0.1)),
    ("SGD", dict(lr=0.1, momentum=0.9, weight_decay=0.01)),
    ("SGD", dict(lr=0.1, momentum=0.9, nesterov=True)),
    ("Adam", dict(lr=0.01, weight_decay=0.02)),
    ("AdamW", dict(lr=0.01, weight_decay=0.1)),
])
def test_twenty_steps_match_pytorch(name, kwargs):
    torch = pytest.importorskip("torch")
    start = np.random.default_rng(0).normal(size=(4, 3))
    mine = nn.Parameter(start.copy())
    theirs = torch.tensor(start.copy(), requires_grad=True)
    a, b = getattr(optim, name)([mine], **kwargs), getattr(torch.optim, name)([theirs], **kwargs)
    for step in range(20):
        grad = np.cos(mine.data * (step + 1))
        mine.grad = grad.copy()
        theirs.grad = torch.from_numpy(grad.copy())
        a.step()
        b.step()
    np.testing.assert_allclose(mine.data, theirs.detach().numpy(), rtol=1e-10, atol=1e-12)
