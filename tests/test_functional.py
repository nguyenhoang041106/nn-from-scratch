"""Values of the larger operations against slow, obvious implementations."""
import numpy as np
import pytest

from scratchnn import Tensor
from scratchnn import functional as F

rng = np.random.default_rng(3)


def naive_conv(x, w, stride, padding):
    n, c, h, wd = x.shape
    f, _, kh, kw = w.shape
    sh, sw = stride
    ph, pw = padding
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    oh, ow = (h + 2 * ph - kh) // sh + 1, (wd + 2 * pw - kw) // sw + 1
    out = np.zeros((n, f, oh, ow))
    for a in range(n):
        for b in range(f):
            for i in range(oh):
                for j in range(ow):
                    patch = x[a, :, i * sh:i * sh + kh, j * sw:j * sw + kw]
                    out[a, b, i, j] = (patch * w[b]).sum()
    return out


@pytest.mark.parametrize("stride,padding", [((1, 1), (0, 0)), ((2, 2), (1, 1)), ((1, 3), (2, 0))])
def test_conv2d_matches_four_nested_loops(stride, padding):
    x, w = rng.normal(size=(2, 3, 7, 8)), rng.normal(size=(4, 3, 3, 3))
    got = F.conv2d(Tensor(x), Tensor(w), stride=stride, padding=padding).data
    np.testing.assert_allclose(got, naive_conv(x, w, stride, padding), rtol=1e-12, atol=1e-12)


def test_max_pool_by_hand():
    x = np.arange(16.0).reshape(1, 1, 4, 4)
    assert F.max_pool2d(Tensor(x), 2).data.tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]


def test_max_pool_padding_never_wins():
    x = -np.ones((1, 1, 2, 2))
    out = F.max_pool2d(Tensor(x), 3, stride=1, padding=1).data
    assert out.tolist() == [[[[-1.0, -1.0], [-1.0, -1.0]]]]


def test_avg_pool_by_hand():
    x = np.arange(16.0).reshape(1, 1, 4, 4)
    assert F.avg_pool2d(Tensor(x), 2).data.tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]


def test_softmax_survives_huge_scores():
    out = F.softmax(Tensor(np.array([[1000.0, 1000.0, -1000.0]]))).data
    assert out.tolist() == [[0.5, 0.5, 0.0]]


def test_cross_entropy_of_equal_scores_is_log_of_the_class_count():
    loss = F.cross_entropy(Tensor(np.zeros((3, 10))), np.array([0, 5, 9]))
    assert loss.item() == pytest.approx(np.log(10), abs=1e-12)


def test_cross_entropy_stays_finite_when_very_wrong():
    loss = F.cross_entropy(Tensor(np.array([[0.0, 1000.0]])), np.array([0]))
    assert loss.item() == pytest.approx(1000.0)


def test_cross_entropy_skips_ignored_rows():
    scores = rng.normal(size=(3, 4))
    a = F.cross_entropy(Tensor(scores), np.array([1, 2, -100]), ignore_index=-100).item()
    b = F.cross_entropy(Tensor(scores[:2]), np.array([1, 2])).item()
    assert a == pytest.approx(b)


def test_bce_with_logits_at_zero_is_log_two():
    assert F.bce_with_logits(Tensor(np.zeros(4)), np.array([0.0, 1, 0, 1])).item() == \
        pytest.approx(np.log(2))


def test_dropout_is_off_at_evaluation_and_keeps_the_mean_in_training():
    x = Tensor(np.ones(200_000))
    assert F.dropout(x, 0.5, training=False) is x
    out = F.dropout(x, 0.3, rng=np.random.default_rng(0), training=True).data
    assert out.mean() == pytest.approx(1.0, abs=0.01)
    assert set(np.round(np.unique(out), 6)) == {0.0, round(1 / 0.7, 6)}


def test_batch_norm_training_output_is_standardised():
    x = Tensor(rng.normal(3, 5, size=(64, 4, 5, 5)))
    running_mean, running_var = np.zeros(4), np.ones(4)
    out = F.batch_norm(x, Tensor(np.ones(4)), Tensor(np.zeros(4)), running_mean, running_var,
                       training=True).data
    np.testing.assert_allclose(out.mean(axis=(0, 2, 3)), 0, atol=1e-10)
    np.testing.assert_allclose(out.var(axis=(0, 2, 3)), 1, atol=1e-4)
    np.testing.assert_allclose(running_mean, 0.1 * x.data.mean(axis=(0, 2, 3)))


def test_layer_norm_output_is_standardised_over_the_last_axis():
    x = Tensor(rng.normal(2, 3, size=(4, 6, 16)))
    out = F.layer_norm(x, Tensor(np.ones(16)), Tensor(np.zeros(16))).data
    np.testing.assert_allclose(out.mean(axis=-1), 0, atol=1e-10)
    np.testing.assert_allclose(out.var(axis=-1), 1, atol=1e-4)


@pytest.mark.parametrize("shape", [(2, 3, 8, 6), (2, 3, 9, 7)])
def test_max_pool_matches_loops_with_and_without_a_rim(shape):
    x = rng.integers(0, 3, size=shape).astype(np.float64)  # many ties on purpose
    n, c, h, w = shape
    tensor = Tensor(x, requires_grad=True)
    out = F.max_pool2d(tensor, 2)
    out.backward(np.ones(out.shape))
    value, grad = np.zeros((n, c, h // 2, w // 2)), np.zeros(shape)
    for a, b, i, j in np.ndindex(value.shape):
        patch = x[a, b, 2 * i:2 * i + 2, 2 * j:2 * j + 2]
        first = np.unravel_index(patch.argmax(), patch.shape)
        value[a, b, i, j] = patch[first]
        grad[a, b, 2 * i + first[0], 2 * j + first[1]] = 1
    np.testing.assert_array_equal(out.data, value)
    np.testing.assert_array_equal(tensor.grad, grad)
