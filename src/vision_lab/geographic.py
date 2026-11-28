"""Deterministic geographic holdouts in a metric, Europe-wide projection."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .data import PoolData

CELL_M = 100_000
BUFFER_M = 25_000
N_FOLDS = 5


def cell_fold(east_cell: int, north_cell: int) -> int:
    key = f"eurosat-geo-v1:{east_cell}:{north_cell}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % N_FOLDS


def geographic_partition(
    coordinates: np.ndarray, fold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted pool, held-out and buffer-excluded row indices."""
    if type(fold) is not int or not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold must be an integer from 0 to {N_FOLDS - 1}")
    xy = np.asarray(coordinates, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("coordinates must be a nonempty finite array of projected center pairs")
    grid = np.floor(xy / CELL_M).astype(np.int64)
    cells, row_cell = np.unique(grid, axis=0, return_inverse=True)
    cell_ids = np.fromiter(
        (cell_fold(int(x), int(y)) for x, y in cells), dtype=np.int64, count=len(cells)
    )
    test = np.flatnonzero(cell_ids[row_cell] == fold)
    candidate = np.flatnonzero(cell_ids[row_cell] != fold)
    if not len(test) or not len(candidate):
        raise ValueError("both the geographic test set and the candidate pool must be nonempty")
    distance, _ = cKDTree(xy[test]).query(xy[candidate], k=1)
    outside = distance > BUFFER_M
    if not outside.any():
        raise ValueError("the geographic buffer removed the entire candidate pool")
    return candidate[outside], test, candidate[~outside]


def exclude_rgb_duplicates(
    x: np.ndarray, pool: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude pool rows matching a held-out RGB array, regardless of location."""

    def signature(idx: int) -> bytes:
        return hashlib.sha256(np.ascontiguousarray(x[idx]).tobytes()).digest()

    heldout = {signature(idx) for idx in test}
    overlaps = np.fromiter((signature(idx) in heldout for idx in pool), bool, count=len(pool))
    return pool[~overlaps], pool[overlaps]


def load_geographic_pool(data_dir: Path, fold: int) -> tuple[PoolData, dict]:
    """Load RGB pixels by matched ID and attach coordinate and split provenance."""
    from PIL import Image

    from .data import PoolData

    manifest = (data_dir / "geographic" / "manifest.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(manifest.decode("utf-8")), strict=True)
    if reader.fieldnames != ["sample_id", "label", "x_m", "y_m"]:
        raise ValueError("geographic manifest must have sample_id,label,x_m,y_m fields")
    rows = list(reader)
    images = sorted((data_dir / "eurosat" / "2750").glob("*/*.jpg"))
    ids = [f"{p.parent.name}/{p.stem}" for p in images]
    classes = tuple(sorted({p.parent.name for p in images}))
    if len(ids) != 27_000 or len(classes) != 10 or len(ids) != len(set(ids)):
        raise ValueError("expected 27,000 uniquely named EuroSAT RGB images in ten classes")
    if [row["sample_id"] for row in rows] != ids:
        raise ValueError("manifest IDs do not match sorted local EuroSAT RGB IDs")
    labels = np.array([classes.index(p.parent.name) for p in images], dtype=np.int64)
    if any(int(row["label"]) != label for row, label in zip(rows, labels, strict=True)):
        raise ValueError("manifest class labels do not match the RGB folders")
    xy = np.array([(float(row["x_m"]), float(row["y_m"])) for row in rows], dtype=np.float64)
    pool, test, buffer_excluded = geographic_partition(xy, fold)

    x = np.empty((len(images), 3, 64, 64), dtype=np.uint8)
    for i, path in enumerate(images):
        with Image.open(path) as image:
            if image.size != (64, 64):
                raise ValueError(f"unexpected RGB dimensions: {ids[i]}")
            x[i] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    pool, duplicate_excluded = exclude_rgb_duplicates(x, pool, test)
    pool_counts = np.bincount(labels[pool], minlength=len(classes))
    test_counts = np.bincount(labels[test], minlength=len(classes))
    if not pool_counts.all() or not test_counts.all():
        raise ValueError("geographic split does not contain all classes in both partitions")
    distance, _ = cKDTree(xy[test]).query(xy[pool], k=1)
    minimum = float(distance.min())
    if minimum <= BUFFER_M:
        raise ValueError("geographic split violates the minimum center separation")

    def id_digest(indices: np.ndarray) -> str:
        return hashlib.sha256("".join(f"{ids[i]}\n" for i in indices).encode()).hexdigest()

    data = PoolData(
        x_pool=x[pool],
        y_pool_true=labels[pool],
        y_pool_oracle=labels[pool].copy(),
        x_test=x[test],
        y_test=labels[test],
        class_names=classes,
    )
    audit = {
        "fold": fold,
        "projection": "EPSG:3035",
        "cell_size_m": CELL_M,
        "buffer_m": BUFFER_M,
        "minimum_center_distance_m": round(minimum, 3),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "pool_ids_sha256": id_digest(pool),
        "test_ids_sha256": id_digest(test),
        "buffer_excluded": len(buffer_excluded),
        "duplicate_excluded": len(duplicate_excluded),
        "pool_per_class": pool_counts.tolist(),
        "test_per_class": test_counts.tolist(),
    }
    return data, audit
