"""The checker itself must accept right gradients and reject wrong ones."""
import numpy as np
import pytest

from scratchnn import Tensor
from scratchnn.gradcheck import GradcheckError, gradcheck
from scratchnn.tensor import make_op


def square(x):
    return make_op(x.data ** 2, (x,), lambda g: (2 * x.data * g,), "test_square")


def wrong_square(x):
    return make_op(x.data ** 2, (x,), lambda g: (2.001 * x.data * g,), "test_wrong_square")


def test_accepts_a_correct_gradient():
    x = np.random.default_rng(0).normal(size=(3, 4))
    report = gradcheck(square, [x])
    assert report.checked == 12
    assert report.max_error < 1e-6


def test_rejects_a_gradient_that_is_off_by_a_twentieth_of_a_percent():
    x = np.random.default_rng(0).normal(size=(3, 4)) + 2.0
    with pytest.raises(GradcheckError):
        gradcheck(wrong_square, [x])


def test_backward_accumulates_when_a_tensor_is_used_twice():
    x = Tensor(np.array([3.0]), requires_grad=True)
    y = x * x + x
    y.backward()
    assert x.grad.tolist() == [7.0]


def test_backward_handles_a_long_chain_without_recursion():
    x = Tensor(np.array([1.0]), requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert x.grad.tolist() == [1.0]


def test_backward_needs_a_gradient_for_non_scalar_output():
    x = Tensor(np.ones((2, 2)), requires_grad=True)
    with pytest.raises(ValueError):
        (x * 2).backward()


def test_no_grad_builds_no_graph():
    from scratchnn import no_grad

    x = Tensor(np.ones(3), requires_grad=True)
    with no_grad():
        y = x * 2
    assert not y.requires_grad
