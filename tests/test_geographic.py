import numpy as np
import pytest

from vision_lab.geographic import (
    BUFFER_M,
    CELL_M,
    cell_fold,
    exclude_rgb_duplicates,
    geographic_partition,
)


def test_nearby_neighbor_is_buffered_even_across_cell_boundary():
    right = next(x for x in range(1, 20) if cell_fold(x, 0) != cell_fold(x - 1, 0))
    edge = right * CELL_M
    fold = cell_fold(right, 0)
    distant = next(x for x in range(right + 2, right + 20) if cell_fold(x, 0) != fold)
    xy = np.array([[edge, 5], [edge - BUFFER_M, 5], [edge + 1, 5], [distant * CELL_M, 5]])
    pool, test, excluded = geographic_partition(xy, fold)
    assert pool.tolist() == [3]
    assert test.tolist() == [0, 2]
    assert excluded.tolist() == [1]


def test_rejects_empty_fold_and_nonfinite_coordinates():
    with pytest.raises(ValueError, match="nonempty"):
        geographic_partition(np.array([[0, 0]]), cell_fold(0, 0))
    with pytest.raises(ValueError, match="finite"):
        geographic_partition(np.array([[np.nan, 1]]), 0)


def test_duplicate_rgb_excluded_independent_of_coordinates():
    images = np.array([[[1]], [[2]], [[1]], [[3]]], dtype=np.uint8)
    keep, exclude = exclude_rgb_duplicates(images, np.array([1, 2, 3]), np.array([0]))
    assert keep.tolist() == [1, 3]
    assert exclude.tolist() == [2]


def test_prespecified_configs_share_settings_and_have_distinct_folds():
    from pathlib import Path

    from vision_lab.config import load_config

    root = Path(__file__).resolve().parents[1]
    configs = [load_config(root / "experiments" / f"geographic_fold{i}.toml") for i in range(3)]
    assert [c.name for c in configs] == [f"geographic_fold{i}" for i in range(3)]
    assert all(c.strategies == ("random", "margin") and c.seeds == tuple(range(5)) for c in configs)
    assert all(c.label_counts() == [100, 200, 300, 400, 500] for c in configs)
    assert all(c.train == configs[0].train and c.train.min_steps == 300 for c in configs)
