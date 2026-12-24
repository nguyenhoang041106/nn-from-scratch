"""Values of the basic operations against answers worked out by hand."""
import numpy as np
import pytest

from scratchnn import Tensor


def t(a):
    return Tensor(np.asarray(a, dtype=np.float64), requires_grad=True)


def test_product_rule_by_hand():
    a, b = t([2.0, 3.0]), t([5.0, 7.0])
    (a * b).sum().backward()
    assert a.grad.tolist() == [5.0, 7.0]
    assert b.grad.tolist() == [2.0, 3.0]


def test_broadcast_gradient_is_summed_back_to_the_input_shape():
    a, b = t(np.ones((2, 3))), t(np.ones((1, 3)))
    (a + b).sum().backward()
    assert b.grad.tolist() == [[2.0, 2.0, 2.0]]


def test_matmul_by_hand():
    a, b = t([[1.0, 2.0], [3.0, 4.0]]), t([[5.0, 6.0], [7.0, 8.0]])
    out = a @ b
    assert out.data.tolist() == [[19.0, 22.0], [43.0, 50.0]]
    out.sum().backward()
    assert a.grad.tolist() == [[11.0, 15.0], [11.0, 15.0]]
    assert b.grad.tolist() == [[4.0, 4.0], [6.0, 6.0]]


def test_matmul_refuses_vectors():
    with pytest.raises(ValueError):
        t([1.0, 2.0]) @ t([1.0, 2.0])


def test_float32_stays_float32():
    a = Tensor(np.ones((2, 2), dtype=np.float32), requires_grad=True)
    out = ((a * 2.0 + 1) / 3 - 0.5).mean()
    assert out.data.dtype == np.float32
    out.backward()
    assert a.grad.dtype == np.float32


def test_leaf_grad_is_not_shared_with_the_seed_gradient():
    a = t([1.0, 2.0])
    seed = np.array([1.0, 1.0])
    out = a + 0.0
    out.backward(seed)
    a.grad += 10
    assert seed.tolist() == [1.0, 1.0]
