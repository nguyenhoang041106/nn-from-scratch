"""Cases an independent review found that the first test set missed."""
import numpy as np
import pytest

from scratchnn import Tensor, data, functional as F, nn, optim
from scratchnn.gradcheck import gradcheck
from scratchnn.tensor import make_op

rng = np.random.default_rng(5)


@pytest.mark.parametrize("axes", [(0, -1, -2), (-1, 0, 1), (-2, -1, 0)])
def test_transpose_with_negative_axes(axes):
    gradcheck(lambda a: a.transpose(*axes), [rng.normal(size=(3, 3, 3))])
    x = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
    x.transpose(*axes).sum().backward()
    assert x.grad.shape == (2, 3, 4)


def test_backward_refuses_a_gradient_of_the_wrong_shape():
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    bad = make_op(x.data * 1.0, (x,), lambda g: (g.T,), "test_bad_shape")
    with pytest.raises(RuntimeError, match="test_bad_shape"):
        bad.sum().backward()


@pytest.mark.parametrize("loss", [F.bce_with_logits, F.mse_loss])
def test_losses_refuse_targets_of_another_shape(loss):
    with pytest.raises(ValueError, match="shape"):
        loss(Tensor(np.zeros((4, 1)), requires_grad=True), np.zeros(4))


def test_two_dropout_layers_use_different_masks():
    x = Tensor(np.ones((4, 50), dtype=np.float32))
    first, second = nn.Dropout(0.5), nn.Dropout(0.5)
    assert not np.array_equal(first(x).data, second(x).data)


def test_parameters_in_lists_and_dicts_are_found():
    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.many = [nn.Parameter(np.zeros(2)), nn.Parameter(np.zeros(3))]
            self.named = {"a": nn.Parameter(np.zeros(4)), "b": nn.Linear(2, 2)}

    assert [name for name, _ in Holder().named_parameters()] == [
        "many.0", "many.1", "named.a", "named.b.weight", "named.b.bias"]


def test_saving_without_an_extension_can_be_loaded_again(tmp_path):
    model = nn.Linear(3, 2)
    nn.save(model, tmp_path / "model")
    nn.load(nn.Linear(3, 2), tmp_path / "model")


def test_power_zero_has_no_gradient_at_zero():
    x = Tensor(np.array([0.0, 2.0]), requires_grad=True)
    (x ** 0).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.0, 0.0])


def test_clipping_scales_a_single_number_parameter():
    p = nn.Parameter(np.array(1.0))
    (p * 5.0).backward()
    (p * 5.0).backward()  # adding two 0-d arrays gives a NumPy scalar, not an array
    optim.clip_grad_norm([p], 1.0)
    assert abs(float(p.grad) - 1.0) < 1e-5


def test_average_pooling_refuses_too_much_padding():
    with pytest.raises(ValueError, match="padding"):
        F.avg_pool2d(Tensor(np.zeros((1, 1, 4, 4))), 2, padding=2)


@pytest.mark.parametrize("axis", [2, -3])
def test_a_reduction_over_a_missing_axis_is_an_error(axis):
    with pytest.raises(ValueError, match="axis"):
        Tensor(np.zeros((2, 3))).sum(axis=axis)


def test_an_array_can_multiply_a_tensor_from_the_left():
    w = Tensor(np.ones((3, 2)), requires_grad=True)
    out = np.ones((4, 3)) @ w
    out.sum().backward()
    np.testing.assert_array_equal(w.grad, np.full((3, 2), 4.0))


def test_shifting_fills_with_the_background_even_if_a_corner_is_inked():
    images = np.zeros((2, 1, 4, 4), dtype=np.float32) - 1.0
    images[0, 0, 0, 0] = 5.0  # the first picture touches its top left corner
    images[1, 0, 2, 2] = 3.0
    out = data.random_shift(images, 2, np.random.default_rng(0))
    assert (out[1] == 5.0).sum() == 0
    assert set(np.unique(out)) <= {-1.0, 3.0, 5.0}
