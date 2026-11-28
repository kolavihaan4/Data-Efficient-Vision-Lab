import numpy as np

from vision_lab.config import Pool
from vision_lab.data import (
    add_label_noise,
    build_pool,
    load_eurosat,
    long_tail_keep,
    make_synthetic,
)


def test_long_tail_hits_the_requested_ratio():
    y = np.repeat(np.arange(5), 400)
    keep = long_tail_keep(y, 0.05, np.random.default_rng(0))
    counts = np.bincount(y[keep], minlength=5)
    assert counts.max() == 400 and counts.min() == 20
    assert len(set(keep.tolist())) == keep.shape[0]


def test_ratio_one_keeps_everything():
    y = np.repeat(np.arange(3), 10)
    assert long_tail_keep(y, 1.0, np.random.default_rng(0)).shape[0] == 30


def test_label_noise_rate_and_never_flips_to_the_same_class():
    y = np.random.default_rng(0).integers(0, 10, size=20_000)
    noisy = add_label_noise(y, 0.2, 10, np.random.default_rng(1))
    assert abs((noisy != y).mean() - 0.2) < 0.01
    assert noisy.min() >= 0 and noisy.max() <= 9
    assert np.array_equal(add_label_noise(y, 0.0, 10, np.random.default_rng(1)), y)


def test_build_pool_is_deterministic_and_keeps_the_test_set_clean():
    x, y, names = make_synthetic(n=400, seed=7)
    cfg = Pool(test_fraction=0.25, split_seed=5, imbalance_ratio=0.2, label_noise=0.3)
    a, b = build_pool(x, y, names, cfg), build_pool(x, y, names, cfg)
    assert np.array_equal(a.x_pool, b.x_pool) and np.array_equal(a.y_pool_oracle, b.y_pool_oracle)
    assert a.x_test.shape[0] == 100  # test set is never thinned
    assert (a.y_pool_oracle != a.y_pool_true).any()  # the annotator is noisy
    clean = build_pool(x, y, names, Pool(test_fraction=0.25, split_seed=5))
    assert np.array_equal(a.y_test, clean.y_test) and np.array_equal(a.x_test, clean.x_test)
    assert a.x_pool.shape[0] < clean.x_pool.shape[0]  # the pool was thinned


def test_pool_and_test_do_not_share_images():
    x, y, names = make_synthetic(n=200, seed=3)
    pool = build_pool(x, y, names, Pool())
    seen = {img.tobytes() for img in pool.x_pool}
    assert not any(img.tobytes() in seen for img in pool.x_test)


def test_eurosat_is_read_from_the_cache_without_downloading(tmp_path):
    x = np.zeros((6, 3, 64, 64), dtype=np.uint8)
    y = np.arange(6) % 2
    np.savez(tmp_path / "eurosat_rgb_64.npz", x=x, y=y, classes=np.asarray(["Forest", "River"]))
    got_x, got_y, names = load_eurosat(tmp_path)
    assert got_x.shape == (6, 3, 64, 64) and got_y.tolist() == y.tolist()
    assert names == ("Forest", "River")


def test_failed_download_gives_a_readable_error(tmp_path, monkeypatch):
    import pytest
    import torchvision.datasets

    def boom(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(torchvision.datasets, "EuroSAT", boom)
    with pytest.raises(RuntimeError, match="Could not download EuroSAT"):
        load_eurosat(tmp_path / "nowhere")
