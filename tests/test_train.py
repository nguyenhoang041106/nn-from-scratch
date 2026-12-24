import numpy as np

from scratchnn import data, nn, optim, train


def spiral_model(seed):
    rng = np.random.default_rng(seed)
    return nn.Sequential(nn.Linear(2, 64, rng=rng), nn.ReLU(), nn.Linear(64, 64, rng=rng),
                         nn.ReLU(), nn.Linear(64, 3, rng=rng))


def run(seed, epochs=150):
    x, y = data.spirals(150, rng=np.random.default_rng(1))
    model = spiral_model(seed)
    history = train.fit(model, x, y, optimizer=optim.Adam(model.parameters(), lr=0.01),
                        epochs=epochs, batch_size=64, rng=np.random.default_rng(seed))
    return model, history, train.evaluate(model, x, y)


def test_a_small_network_separates_three_spirals():
    _, history, (loss, accuracy) = run(seed=0)
    assert accuracy > 0.96  # seeds 0 to 4 all gave 0.97 to 0.98
    assert history["loss"][-1] < 0.2 * history["loss"][0]


def test_the_same_seed_gives_the_same_weights():
    a, _, _ = run(seed=3, epochs=3)
    b, _, _ = run(seed=3, epochs=3)
    for p, q in zip(a.parameters(), b.parameters()):
        np.testing.assert_array_equal(p.data, q.data)


def test_evaluate_restores_training_mode():
    model = spiral_model(0)
    train.evaluate(model, np.zeros((4, 2), np.float32), np.zeros(4, dtype=int))
    assert model.training
