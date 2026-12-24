import numpy as np
import pytest

from scratchnn import Tensor, nn
from scratchnn.gradcheck import GradcheckError, check_model_gradients

rng = np.random.default_rng(0)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        r = np.random.default_rng(1)
        self.first = nn.Linear(4, 8, rng=r)
        self.blocks = [nn.Linear(8, 8, rng=r), nn.ReLU()]
        self.last = nn.Linear(8, 3, bias=False, rng=r)

    def forward(self, x):
        h = self.first(x).tanh()
        for block in self.blocks:
            h = block(h)
        return self.last(h)


def test_parameters_are_found_inside_lists_and_named():
    names = [name for name, _ in Net().named_parameters()]
    assert names == ["first.weight", "first.bias", "blocks.0.weight", "blocks.0.bias",
                     "last.weight"]


def test_linear_is_x_times_w_transposed_plus_b():
    layer = nn.Linear(2, 2, rng=rng, dtype=np.float64)
    layer.weight.data[:] = [[1, 2], [3, 4]]
    layer.bias.data[:] = [10, 20]
    assert layer(Tensor(np.array([[1.0, 1.0]]))).data.tolist() == [[13.0, 27.0]]


def test_train_and_eval_reach_every_child():
    net = nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Dropout(0.5)))
    net.eval()
    assert [m.training for m in net.modules()] == [False] * 4
    net.train()
    assert all(m.training for m in net.modules())


def test_state_dict_round_trip_gives_the_same_outputs(tmp_path):
    a, b = Net(), Net()
    for p in b.parameters():
        p.data = p.data + 1
    path = tmp_path / "net.npz"
    nn.save(a, path)
    nn.load(b, path)
    x = Tensor(rng.normal(size=(5, 4)).astype(np.float32))
    np.testing.assert_array_equal(a(x).data, b(x).data)


def test_loading_a_wrong_shape_is_an_error():
    with pytest.raises(ValueError):
        nn.Linear(2, 3).load_state_dict(nn.Linear(2, 4).state_dict())


def test_to_dtype_converts_parameters():
    net = Net().to(np.float64)
    assert {p.dtype for p in net.parameters()} == {np.dtype(np.float64)}


def test_model_gradient_check_passes_for_a_whole_network():
    net = Net().to(np.float64)
    x = Tensor(rng.normal(size=(6, 4)))
    y = np.array([0, 1, 2, 0, 1, 2])
    report = check_model_gradients(net, lambda: nn.functional.cross_entropy(net(x), y))
    assert report.checked == sum(p.size for p in net.parameters())


def test_model_gradient_check_fails_when_a_parameter_is_cut_off_from_backward():
    class Leaky(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(np.ones(3))

        def forward(self):
            return (self.weight * 2).detach().sum() + self.weight.sum()

    model = Leaky()
    with pytest.raises(GradcheckError):
        check_model_gradients(model, model)
