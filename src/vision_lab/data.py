"""Datasets and the labelling pool.

A ``PoolData`` holds everything one experiment needs: the images an annotator could be
asked about (the pool), the label the annotator would give for each, and a held-out test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import Pool


@dataclass(frozen=True)
class PoolData:
    x_pool: np.ndarray  # (N, 3, H, W) uint8
    y_pool_true: np.ndarray  # (N,) the correct class, used only for analysis
    y_pool_oracle: np.ndarray  # (N,) what the annotator answers (may contain noise)
    x_test: np.ndarray  # (M, 3, H, W) uint8
    y_test: np.ndarray  # (M,) always the correct class
    class_names: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def load_eurosat(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """EuroSAT RGB: 27,000 Sentinel-2 satellite tiles, 64x64, 10 land-use classes.

    Downloaded once through torchvision, then cached as one array file so later runs
    start in a second instead of decoding 27,000 JPEGs.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "eurosat_rgb_64.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return z["x"], z["y"], tuple(str(c) for c in z["classes"])

    from torchvision.datasets import EuroSAT

    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        ds = EuroSAT(root=str(data_dir), download=True)
    except Exception as err:  # network errors come in many types
        raise RuntimeError(
            f"Could not download EuroSAT into {data_dir} ({type(err).__name__}: {err}). "
            "Check the internet connection and run the command again; "
            "a finished download is cached and never repeated."
        ) from err
    x = np.empty((len(ds), 3, 64, 64), dtype=np.uint8)
    y = np.empty(len(ds), dtype=np.int64)
    for i in range(len(ds)):
        img, label = ds[i]
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if arr.shape != (64, 64, 3):
            raise ValueError(f"unexpected EuroSAT image shape {arr.shape} at index {i}")
        x[i] = arr.transpose(2, 0, 1)
        y[i] = label
    classes = np.asarray(ds.classes)
    tmp = cache.with_name(cache.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, x=x, y=y, classes=classes)
    tmp.replace(cache)
    return x, y, tuple(str(c) for c in classes)


def make_synthetic(
    n: int = 600, num_classes: int = 4, size: int = 16, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Generated images where each class is a bright centred square in a different colour
    combination, plus noise. The signal survives flips, which the trainer applies.

    Learnable in a few steps on CPU. Exists so tests and CI can run the real pipeline
    without downloading anything. Results on it say nothing about active learning.
    """
    colours = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
    if num_classes > len(colours):
        raise ValueError(f"synthetic data supports at most {len(colours)} classes")
    rng = np.random.default_rng(seed)
    y = rng.integers(0, num_classes, size=n)
    x = rng.normal(90.0, 30.0, size=(n, 3, size, size))
    q = size // 4
    for i, label in enumerate(y):
        for channel in colours[label]:
            x[i, channel, q : size - q, q : size - q] += 90.0
    x = np.clip(x, 0, 255).astype(np.uint8)
    return x, y.astype(np.int64), tuple(f"class_{k}" for k in range(num_classes))


def long_tail_keep(y: np.ndarray, ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Positions to keep so class sizes fall off exponentially down to ``ratio`` of the largest.

    Which class ends up rare is decided by ``rng``, not by class order.
    """
    classes = np.unique(y)
    if ratio >= 1.0 or classes.shape[0] < 2:
        return np.arange(y.shape[0])
    order = rng.permutation(classes)
    head = min(int((y == c).sum()) for c in classes)  # size of the most common class after thinning
    keep: list[np.ndarray] = []
    for rank, c in enumerate(order):
        target = max(1, int(round(head * ratio ** (rank / (classes.shape[0] - 1)))))
        members = np.flatnonzero(y == c)
        keep.append(rng.choice(members, size=min(target, members.shape[0]), replace=False))
    return np.sort(np.concatenate(keep))


def add_label_noise(
    y: np.ndarray, rate: float, num_classes: int, rng: np.random.Generator
) -> np.ndarray:
    """Flip ``rate`` of the labels to a different class chosen uniformly at random."""
    noisy = y.copy()
    if rate <= 0.0:
        return noisy
    flip = rng.random(y.shape[0]) < rate
    shift = rng.integers(1, num_classes, size=int(flip.sum()))
    noisy[flip] = (y[flip] + shift) % num_classes
    return noisy


def build_pool(x: np.ndarray, y: np.ndarray, class_names: tuple[str, ...], pool: Pool) -> PoolData:
    """Split into pool and test, then apply the pool-side conditions (imbalance, noise).

    Everything here depends only on ``pool.split_seed``, so every strategy and every run
    seed faces exactly the same pool, the same annotator and the same test set.
    The test set is never thinned and never noisy.
    """
    idx = np.arange(y.shape[0])
    pool_idx, test_idx = train_test_split(
        idx, test_size=pool.test_fraction, random_state=pool.split_seed, stratify=y
    )
    rng = np.random.default_rng([pool.split_seed, 1])
    pool_idx = pool_idx[long_tail_keep(y[pool_idx], pool.imbalance_ratio, rng)]
    y_true = y[pool_idx]
    y_oracle = add_label_noise(y_true, pool.label_noise, len(class_names), rng)
    return PoolData(
        x_pool=x[pool_idx],
        y_pool_true=y_true,
        y_pool_oracle=y_oracle,
        x_test=x[test_idx],
        y_test=y[test_idx],
        class_names=class_names,
    )


def load_pool(dataset: str, pool: Pool, data_dir: str | Path) -> PoolData:
    if dataset == "eurosat":
        x, y, names = load_eurosat(data_dir)
    elif dataset == "synthetic":
        x, y, names = make_synthetic(seed=pool.split_seed)
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return build_pool(x, y, names, pool)
