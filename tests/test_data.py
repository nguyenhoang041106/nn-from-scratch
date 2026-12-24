import numpy as np
import pytest

from scratchnn import data


def test_batches_cover_every_example_once():
    x, y = np.arange(10), np.arange(10) * 2
    seen = []
    for bx, by in data.batches(x, y, 3, rng=np.random.default_rng(0)):
        assert np.array_equal(by, bx * 2)
        seen.extend(bx.tolist())
    assert sorted(seen) == list(range(10))


def test_images_are_scaled_and_get_a_channel():
    out = data.prepare_images(np.full((2, 28, 28), 255, dtype=np.uint8), mean=0.5, std=0.25)
    assert out.shape == (2, 1, 28, 28) and out.dtype == np.float32
    assert np.all(out == 2.0)


def test_spirals_are_two_interleaved_classes():
    x, y = data.spirals(200, classes=2, noise=0.0, rng=np.random.default_rng(0))
    assert x.shape == (400, 2) and np.bincount(y).tolist() == [200, 200]
    assert np.abs(x).max() <= 1.0 + 1e-9


def test_random_shift_moves_pixels_without_inventing_any():
    images = np.zeros((50, 1, 8, 8), dtype=np.float32)
    images[:, :, 3:5, 3:5] = 1
    out = data.random_shift(images, 2, rng=np.random.default_rng(0))
    assert out.shape == images.shape
    assert np.all(out.sum(axis=(1, 2, 3)) == 4)
    assert len({out[i].tobytes() for i in range(50)}) > 5


def test_missing_data_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch_data"):
        data.load_images("mnist")


@pytest.mark.parametrize("name", ["mnist", "fashion"])
def test_downloaded_sets_have_the_expected_shape(name):
    if not (data.DATA_DIR / f"{name}.npz").exists():
        pytest.skip("run tools/fetch_data.py first")
    sets = data.load_images(name)
    assert sets["train_x"].shape == (60000, 28, 28) and sets["test_x"].shape == (10000, 28, 28)
    assert set(np.unique(sets["train_y"]).tolist()) == set(range(10))
