"""Query strategies: given what the model thinks of the unlabelled pool, pick what to label next.

Every strategy is a pure function over NumPy arrays, so it can be tested without a model.
Each returns ``n`` distinct positions into the unlabelled arrays it was given.

    probs               (U, C) class probabilities for the U unlabelled images
    embeddings          (U, D) feature vectors for the same images
    labeled_embeddings  (L, D) feature vectors of the images already labelled
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _top_n(scores: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Positions of the n highest scores; ties are broken at random, not by position."""
    order = rng.permutation(scores.shape[0])
    ranked = order[np.argsort(-scores[order], kind="stable")]
    return ranked[:n]


def random_sampling(n, rng, probs=None, embeddings=None, labeled_embeddings=None):
    """The baseline every other strategy has to beat."""
    size = probs.shape[0] if probs is not None else embeddings.shape[0]
    return rng.choice(size, size=n, replace=False)


def least_confidence(n, rng, probs=None, embeddings=None, labeled_embeddings=None):
    """Pick the images whose most likely class has the lowest probability."""
    return _top_n(1.0 - probs.max(axis=1), n, rng)


def margin(n, rng, probs=None, embeddings=None, labeled_embeddings=None):
    """Pick the images where the top two classes are closest together."""
    top2 = np.partition(probs, -2, axis=1)[:, -2:]
    return _top_n(-(top2[:, 1] - top2[:, 0]), n, rng)


def entropy(n, rng, probs=None, embeddings=None, labeled_embeddings=None):
    """Pick the images with the most spread-out predicted distribution."""
    p = np.clip(probs, 1e-12, 1.0)
    return _top_n(-(p * np.log(p)).sum(axis=1), n, rng)


def _min_sq_dist(points: np.ndarray, centers: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Squared distance from each point to its nearest center, without a full (U, L) matrix."""
    best = np.full(points.shape[0], np.inf, dtype=np.float64)
    p_sq = (points.astype(np.float64) ** 2).sum(axis=1)
    for start in range(0, centers.shape[0], chunk):
        c = centers[start : start + chunk].astype(np.float64)
        d = p_sq[:, None] - 2.0 * points @ c.T + (c**2).sum(axis=1)[None, :]
        best = np.minimum(best, d.min(axis=1))
    return np.maximum(best, 0.0)


def kcenter(n, rng, probs=None, embeddings=None, labeled_embeddings=None):
    """Greedy k-center (core-set): repeatedly pick the image farthest from everything labelled.

    A diversity strategy: it ignores the model's confidence and tries to cover feature space.
    """
    emb = embeddings.astype(np.float64)
    if labeled_embeddings is not None and labeled_embeddings.shape[0] > 0:
        dist = _min_sq_dist(emb, labeled_embeddings)
    else:
        dist = np.full(emb.shape[0], np.inf)
    chosen: list[int] = []
    for _ in range(n):
        if np.isinf(dist).all():
            pick = int(rng.integers(emb.shape[0]))
        else:
            far = np.flatnonzero(dist == dist.max())
            pick = int(rng.choice(far))
        chosen.append(pick)
        d_new = ((emb - emb[pick]) ** 2).sum(axis=1)
        dist = np.minimum(dist, d_new)
        dist[pick] = -1.0  # never pick the same image twice
    return np.asarray(chosen, dtype=np.int64)


Strategy = Callable[..., np.ndarray]

STRATEGIES: dict[str, Strategy] = {
    "random": random_sampling,
    "least_confidence": least_confidence,
    "margin": margin,
    "entropy": entropy,
    "kcenter": kcenter,
}

# Strategies that need a forward pass over the unlabelled pool before they can choose.
NEEDS_MODEL_OUTPUT = frozenset({"least_confidence", "margin", "entropy", "kcenter"})


def select(name: str, n: int, rng: np.random.Generator, **inputs) -> np.ndarray:
    """Run a strategy by name and check that it returned n distinct, in-range positions."""
    candidates = (inputs.get("probs"), inputs.get("embeddings"))
    size = next(v.shape[0] for v in candidates if v is not None)
    if n > size:
        raise ValueError(f"asked for {n} images but only {size} are unlabelled")
    picked = np.asarray(STRATEGIES[name](n, rng, **inputs), dtype=np.int64)
    if picked.shape != (n,) or np.unique(picked).shape[0] != n:
        raise AssertionError(f"strategy {name!r} did not return {n} distinct positions")
    if picked.min() < 0 or picked.max() >= size:
        raise AssertionError(f"strategy {name!r} returned an out-of-range position")
    return picked
