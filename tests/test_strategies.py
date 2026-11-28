import numpy as np
import pytest

from vision_lab.strategies import STRATEGIES, _min_sq_dist, select


def _probs(rows):
    return np.asarray(rows, dtype=np.float64)


def test_uncertainty_strategies_pick_the_least_certain_image():
    probs = _probs([[0.98, 0.01, 0.01], [0.34, 0.33, 0.33], [0.70, 0.20, 0.10]])
    rng = np.random.default_rng(0)
    for name in ("least_confidence", "margin", "entropy"):
        assert select(name, 1, rng, probs=probs).tolist() == [1], name


def test_margin_and_least_confidence_can_disagree():
    # Image 0 has the lowest top probability; image 1 has the smallest gap between the top two.
    probs = _probs([[0.40, 0.20, 0.20, 0.20], [0.45, 0.44, 0.06, 0.05]])
    rng = np.random.default_rng(0)
    assert select("least_confidence", 1, rng, probs=probs).tolist() == [0]
    assert select("margin", 1, rng, probs=probs).tolist() == [1]


def test_ties_are_broken_at_random_not_by_position():
    probs = np.full((50, 4), 0.25)
    first = {int(select("entropy", 1, np.random.default_rng(s), probs=probs)[0]) for s in range(20)}
    assert len(first) > 1


def test_kcenter_picks_the_point_farthest_from_the_labelled_set():
    labeled = np.array([[0.0, 0.0]])
    pool = np.array([[0.1, 0.0], [5.0, 0.0], [0.0, 0.2], [-9.0, 0.0]])
    rng = np.random.default_rng(0)
    picked = select("kcenter", 2, rng, embeddings=pool, labeled_embeddings=labeled)
    # farthest from the origin first, then farthest from {origin, (-9, 0)}
    assert picked.tolist() == [3, 1]


def test_kcenter_covers_every_cluster_before_repeating_one():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=float)
    pool = np.concatenate([c + rng.normal(0, 1, size=(30, 2)) for c in centers])
    picked = select("kcenter", 4, rng, embeddings=pool, labeled_embeddings=np.zeros((0, 2)))
    assert sorted(picked // 30) == [0, 1, 2, 3]


def test_min_sq_dist_matches_brute_force_across_chunks():
    rng = np.random.default_rng(2)
    points, centers = rng.normal(size=(40, 5)), rng.normal(size=(17, 5))
    brute = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1).min(1)
    assert np.allclose(_min_sq_dist(points, centers, chunk=4), brute)


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_every_strategy_returns_distinct_in_range_positions(name):
    rng = np.random.default_rng(3)
    probs = rng.dirichlet(np.ones(5), size=200)
    emb = rng.normal(size=(200, 8))
    picked = select(name, 50, rng, probs=probs, embeddings=emb, labeled_embeddings=emb[:3])
    assert picked.shape == (50,) and len(set(picked.tolist())) == 50
    assert picked.min() >= 0 and picked.max() < 200


def test_asking_for_more_than_the_pool_is_an_error():
    with pytest.raises(ValueError):
        select("random", 5, np.random.default_rng(0), probs=np.ones((3, 2)) / 2)
