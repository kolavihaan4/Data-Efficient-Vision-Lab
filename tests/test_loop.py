import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from vision_lab.analysis import labels_to_reach, load_runs, report, summarise
from vision_lab.config import Budget, ExperimentConfig, Pool, Train, load_config
from vision_lab.data import load_pool
from vision_lab.loop import run_experiment, run_single
from vision_lab.strategies import STRATEGIES

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def tiny_config(**changes) -> ExperimentConfig:
    cfg = ExperimentConfig(
        name="tiny",
        dataset="synthetic",
        strategies=tuple(sorted(STRATEGIES)),
        seeds=(0,),
        budget=Budget(initial=16, batch=16, final=48),
        pool=Pool(),
        train=Train(epochs=2, min_steps=15, batch_size=16),
    )
    return replace(cfg, **changes)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_budget_is_followed_exactly(strategy):
    cfg = tiny_config()
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    rounds = run_single(pool, strategy, 0, cfg, CPU)
    assert [r["n_labeled"] for r in rounds] == [16, 32, 48]
    assert all(sum(r["labeled_per_class"]) == r["n_labeled"] for r in rounds)
    assert all(0.0 <= r["test_accuracy"] <= 1.0 for r in rounds)


def test_every_strategy_starts_from_the_same_labelled_set():
    cfg = tiny_config()
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    first = {
        s: run_single(pool, s, 3, replace(cfg, budget=Budget(16, 16, 16)), CPU)[0]
        for s in ("random", "entropy", "kcenter")
    }
    assert len({json.dumps(r["labeled_per_class"]) for r in first.values()}) == 1
    # same images + same model seed means the very first measurement is identical too
    assert len({r["test_accuracy"] for r in first.values()}) == 1


def test_same_seed_reproduces_the_same_curve_on_cpu():
    cfg = tiny_config()
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    a = run_single(pool, "margin", 1, cfg, CPU)
    b = run_single(pool, "margin", 1, cfg, CPU)
    assert [r["test_accuracy"] for r in a] == [r["test_accuracy"] for r in b]
    assert [r["labeled_per_class"] for r in a] == [r["labeled_per_class"] for r in b]


def test_the_model_actually_learns_the_synthetic_task():
    cfg = tiny_config(
        train=Train(epochs=20, min_steps=150, batch_size=32),
        budget=Budget(initial=200, batch=1, final=200),
    )
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    rounds = run_single(pool, "random", 0, cfg, CPU)
    assert rounds[-1]["test_accuracy"] > 0.9  # chance is 0.25


def test_noisy_annotator_is_recorded():
    cfg = tiny_config(pool=Pool(label_noise=0.5))
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    rounds = run_single(pool, "random", 0, cfg, CPU)
    assert rounds[-1]["labeled_wrong_fraction"] > 0.2


def test_experiment_writes_results_resumes_and_reports(tmp_path):
    cfg = tiny_config(strategies=("random", "margin"), seeds=(0, 1))
    logs: list[str] = []
    out = run_experiment(cfg, tmp_path, "unused", "cpu", log=logs.append)
    files = sorted(p.relative_to(out).as_posix() for p in out.glob("*/seed*.json"))
    assert files == [
        "margin/seed0.json",
        "margin/seed1.json",
        "random/seed0.json",
        "random/seed1.json",
    ]

    before = {p: p.stat().st_mtime_ns for p in out.glob("*/seed*.json")}
    logs.clear()
    run_experiment(cfg, tmp_path, "unused", "cpu", log=logs.append)
    assert sum("skipping" in line for line in logs) == 4
    assert before == {p: p.stat().st_mtime_ns for p in out.glob("*/seed*.json")}

    summary_path = report(out)
    text = summary_path.read_text()
    assert "| random | 2 |" in text and "| margin | 2 |" in text
    assert (out / "curves.png").stat().st_size > 5_000
    accuracy = (out / "curves.png").read_bytes()
    assert report(out, "test_macro_f1").name == "summary_macro_f1.md"
    assert (out / "curves_macro_f1.png").stat().st_size > 5_000
    assert (out / "curves.png").read_bytes() == accuracy
    assert "Final Δ vs random" in text

    # the table's numbers are the JSON's numbers
    runs = load_runs(out)
    finals = [r["rounds"][-1]["test_accuracy"] for r in runs["random"]]
    assert f"{np.mean(finals):.4f}" in text
    assert summarise(runs, "test_accuracy")["target"] == pytest.approx(np.mean(finals))


def test_labels_to_reach():
    budgets = np.array([100, 200, 300])
    assert labels_to_reach(budgets, np.array([0.5, 0.7, 0.9]), 0.7) == 200
    assert labels_to_reach(budgets, np.array([0.5, 0.6, 0.65]), 0.7) is None


@pytest.mark.parametrize(
    "name",
    [
        "balanced",
        "imbalanced",
        "noisy",
        "smoke",
        "quickcheck",
        "pilot",
        "short_benchmark",
        "compute_sensitivity",
    ],
)
def test_shipped_configs_are_valid(name):
    cfg = load_config(ROOT / "experiments" / f"{name}.toml")
    assert cfg.name == name
    assert "random" in cfg.strategies  # every experiment keeps its baseline


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        tiny_config(strategies=("random", "magic")).validate()
    with pytest.raises(ValueError):
        tiny_config(budget=Budget(initial=50, batch=10, final=20)).validate()
    with pytest.raises(ValueError):
        tiny_config(budget=Budget(initial=1, batch=1, final=5)).validate()


def test_training_on_one_image_fails_fast_instead_of_hanging():
    from vision_lab.trainer import train_model

    x = np.zeros((1, 3, 16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        train_model(x, np.zeros(1, dtype=np.int64), 4, Train(), 0, CPU)


def test_odd_leftover_batch_of_one_is_handled():
    # 33 images with batch size 32 leaves a batch of one, which batch norm cannot train on
    cfg = tiny_config(
        budget=Budget(initial=33, batch=1, final=33),
        train=Train(epochs=2, min_steps=10, batch_size=32),
    )
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    assert run_single(pool, "random", 0, cfg, CPU)[0]["n_labeled"] == 33


def test_run_rejects_changed_protocol_without_overwriting(tmp_path):
    cfg = tiny_config(strategies=("random",), budget=Budget(16, 16, 16))
    out = run_experiment(cfg, tmp_path, "unused", "cpu")
    path = out / "random" / "seed0.json"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Cannot resume"):
        run_experiment(replace(cfg, train=replace(cfg.train, lr=0.01)), tmp_path, "unused", "cpu")
    assert path.read_bytes() == before


def test_incremental_strategies_share_a_protocol(tmp_path):
    cfg = tiny_config(strategies=("random",), budget=Budget(16, 16, 16))
    out = run_experiment(cfg, tmp_path, "unused", "cpu")
    run_experiment(replace(cfg, strategies=("margin",)), tmp_path, "unused", "cpu")
    runs = load_runs(out)
    random, margin = runs["random"][0], runs["margin"][0]
    assert random["protocol"] == margin["protocol"]
    assert (
        random["rounds"][0]["labeled_indices_sha256"]
        == (margin["rounds"][0]["labeled_indices_sha256"])
    )


def test_report_rejects_unpaired_seed_sets(tmp_path):
    cfg = tiny_config(strategies=("random", "margin"), seeds=(0, 1), budget=Budget(16, 16, 16))
    out = run_experiment(cfg, tmp_path, "unused", "cpu")
    (out / "margin" / "seed0.json").unlink()
    with pytest.raises(ValueError, match="unmatched seeds"):
        load_runs(out)


def test_single_image_batches_are_rejected():
    cfg = tiny_config(train=Train(batch_size=1))
    with pytest.raises(ValueError, match="batch_size"):
        cfg.validate()


def test_budget_above_pool_size_fails_instead_of_silently_clipping():
    cfg = tiny_config(budget=Budget(16, 100, 650))
    pool = load_pool(cfg.dataset, cfg.pool, "unused")
    with pytest.raises(ValueError, match="exceeds pool size"):
        run_single(pool, "random", 0, cfg, CPU)


def test_compute_sensitivity_changes_only_training_update_floor():
    short = load_config(ROOT / "experiments" / "short_benchmark.toml")
    sensitivity = load_config(ROOT / "experiments" / "compute_sensitivity.toml")
    assert sensitivity == replace(
        short, name=sensitivity.name, train=replace(short.train, min_steps=300)
    )
