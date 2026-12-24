import numpy as np
import pytest

from scratchnn import Tensor, data, nn, optim, train
from scratchnn.gradcheck import check_model_gradients


def small_cnn(seed=0):
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Conv2d(1, 3, 3, padding=1, rng=rng), nn.BatchNorm(3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(3, 4, 3, stride=2, rng=rng), nn.Tanh(), nn.AvgPool2d(2), nn.Flatten(),
        nn.Linear(4, 5, rng=rng), nn.LayerNorm(5), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(5, 3, rng=rng))


def test_every_parameter_of_a_whole_cnn():
    model = small_cnn().to(np.float64)
    x = Tensor(np.random.default_rng(1).normal(size=(4, 1, 10, 10)))
    y = np.array([0, 1, 2, 0])

    def loss():
        model[-2].rng = np.random.default_rng(5)  # the same dropout mask every call
        return nn.functional.cross_entropy(model(x), y)

    report = check_model_gradients(model, loss)
    assert report.checked == model.num_parameters()


def test_batch_norm_remembers_statistics_and_saves_them(tmp_path):
    layer = nn.BatchNorm(2)
    x = Tensor(np.random.default_rng(0).normal(5, 2, size=(512, 2)).astype(np.float32))
    for _ in range(60):
        layer(x)
    layer.eval()
    np.testing.assert_allclose(layer(x).data.mean(axis=0), 0, atol=0.02)
    nn.save(layer, tmp_path / "bn.npz")
    other = nn.load(nn.BatchNorm(2), tmp_path / "bn.npz").eval()
    np.testing.assert_array_equal(other(x).data, layer(x).data)


def test_a_cnn_tells_horizontal_from_vertical_bars():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.3, size=(600, 1, 12, 12)).astype(np.float32)
    y = rng.integers(0, 2, size=600)
    for i, label in enumerate(y):
        at = rng.integers(1, 11)
        if label:
            x[i, 0, :, at] += 1.5
        else:
            x[i, 0, at, :] += 1.5
    r = np.random.default_rng(1)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1, rng=r), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(4 * 36, 2, rng=r))
    train.fit(model, x[:500], y[:500], optim.Adam(model.parameters(), lr=0.01), 8, 32, r)
    assert train.evaluate(model, x[500:], y[500:])[1] >= 0.97
