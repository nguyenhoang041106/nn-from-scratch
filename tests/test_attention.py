import numpy as np
import pytest

from scratchnn import Tensor, nn, optim, tasks
from scratchnn.gradcheck import check_model_gradients

rng = np.random.default_rng(0)


def test_attention_matches_a_loop_written_from_the_formula():
    layer = nn.MultiHeadAttention(8, 2, causal=True, rng=np.random.default_rng(2),
                                  dtype=np.float64)
    x = rng.normal(size=(2, 5, 8))
    got = layer(Tensor(x)).data

    wq, bq = layer.qkv.weight.data, layer.qkv.bias.data
    expected = np.zeros_like(x)
    for b in range(2):
        heads = []
        for h in range(2):
            project = lambda part, t: (wq[part * 8 + h * 4:part * 8 + h * 4 + 4] @ x[b, t]
                                       + bq[part * 8 + h * 4:part * 8 + h * 4 + 4])
            out = np.zeros((5, 4))
            for t in range(5):
                scores = np.array([project(0, t) @ project(1, s) / 2.0 for s in range(t + 1)])
                weights = np.exp(scores) / np.exp(scores).sum()
                out[t] = sum(w * project(2, s) for s, w in enumerate(weights))
            heads.append(out)
        expected[b] = np.concatenate(heads, axis=1) @ layer.out.weight.data.T + layer.out.bias.data
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_attention_weights_are_probabilities_that_never_look_ahead():
    layer = nn.MultiHeadAttention(16, 4, causal=True)
    layer(Tensor(rng.normal(size=(3, 6, 16)).astype(np.float32)))
    w = layer.last_attention
    assert w.shape == (3, 4, 6, 6)
    np.testing.assert_allclose(w.sum(axis=-1), 1, rtol=1e-6)
    assert np.all(w[:, :, np.triu_indices(6, k=1)[0], np.triu_indices(6, k=1)[1]] == 0)


def test_a_later_token_cannot_change_an_earlier_output():
    model = nn.Transformer(vocab=10, length=6, dim=16, heads=2, layers=2, rng=rng)
    a = np.array([[1, 2, 3, 4, 5, 6]])
    b = np.array([[1, 2, 3, 9, 9, 9]])
    np.testing.assert_array_equal(model(a).data[:, :3], model(b).data[:, :3])
    assert not np.allclose(model(a).data[:, 3:], model(b).data[:, 3:])


def test_every_parameter_of_a_whole_transformer():
    model = nn.Transformer(vocab=7, length=5, dim=8, heads=2, layers=2, rng=rng).to(np.float64)
    ids = rng.integers(0, 7, size=(3, 5))
    targets = rng.integers(0, 7, size=(3, 5))
    targets[:, :2] = tasks.IGNORE
    report = check_model_gradients(model, lambda: tasks.sequence_loss(model(ids), targets))
    assert report.checked == model.num_parameters()


def test_addition_examples_are_right():
    ids, targets = tasks.addition(500, np.random.default_rng(1), digits=3)
    for row, target in zip(ids, targets):
        text = "".join(tasks.SYMBOLS[i] for i in row)
        left, rest = text.split("+")
        right, answer = rest.split("=")
        # the answer is written smallest digit first; the last one is only a target
        full = answer + tasks.SYMBOLS[target[-1]]
        assert int(full[::-1]) == int(left) + int(right)
        assert np.all(target[:7] == tasks.IGNORE)
        assert np.array_equal(target[7:-1], row[8:])


def test_held_out_sums_never_appear_in_training_batches():
    for seed in range(3):
        ids, _ = tasks.addition(4000, np.random.default_rng(seed), digits=3, split="train")
        assert not tasks.is_held_out(ids, digits=3).any()
    ids, _ = tasks.addition(1000, np.random.default_rng(0), digits=3, split="test")
    assert tasks.is_held_out(ids, digits=3).all()


@pytest.mark.parametrize("name,transform", [("reverse", lambda d: d[::-1]), ("sort", sorted)])
def test_reverse_and_sort_examples_are_right(name, transform):
    ids, targets = tasks.copy_task(name, 100, np.random.default_rng(1), length=6)
    for row, target in zip(ids, targets):
        digits = row[:6].tolist()
        assert tasks.SYMBOLS[row[6]] == "="
        assert target[6:].tolist() == list(transform(digits))
        assert np.array_equal(row[7:], target[6:-1])


def test_a_transformer_learns_to_reverse_four_digits():
    r = np.random.default_rng(0)
    model = nn.Transformer(vocab=len(tasks.SYMBOLS), length=8, dim=32, heads=2, layers=2, rng=r)
    optimizer = optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(400):
        ids, targets = tasks.copy_task("reverse", 64, r, length=4)
        optimizer.zero_grad()
        tasks.sequence_loss(model(ids), targets).backward()
        optimizer.step()
    ids, targets = tasks.copy_task("reverse", 500, np.random.default_rng(9), length=4)
    assert tasks.exact_match(model, ids, targets) > 0.95


def test_a_held_out_sum_stays_held_out_with_the_numbers_swapped():
    """Otherwise 1+2 could be a test problem while 2+1 is in the training data."""
    ids, _ = tasks.addition(500, np.random.default_rng(3), digits=3, split="test")
    swapped = ids.copy()
    swapped[:, :3], swapped[:, 4:7] = ids[:, 4:7], ids[:, :3]
    assert tasks.is_held_out(swapped, digits=3).all()
