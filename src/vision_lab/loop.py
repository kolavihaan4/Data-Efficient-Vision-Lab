"""The active-learning loop and the experiment runner."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from .config import ExperimentConfig
from .data import PoolData, load_pool
from .strategies import NEEDS_MODEL_OUTPUT, select
from .trainer import pick_device, predict, train_model

PROTOCOL_VERSION = 1


def run_single(
    pool: PoolData, strategy: str, seed: int, cfg: ExperimentConfig, device: torch.device
) -> list[dict]:
    """One strategy, one seed: label, train, measure, choose the next batch, repeat.

    Fairness rules, all enforced here:
      * the first ``budget.initial`` images are the same for every strategy with this seed;
      * the model is re-initialised and trained from scratch every round;
      * the model for round r is seeded the same way for every strategy;
      * the test set is never used to choose images or to stop training.
    """
    n_pool = pool.x_pool.shape[0]
    final = cfg.budget.final
    initial = cfg.budget.initial
    if final > n_pool:
        raise ValueError(f"final label budget {final} exceeds pool size {n_pool}")

    init_rng = np.random.default_rng([seed, 0])  # shared across strategies
    query_rng = np.random.default_rng([seed, 1])
    is_labeled = np.zeros(n_pool, dtype=bool)
    is_labeled[init_rng.choice(n_pool, size=initial, replace=False)] = True

    rounds: list[dict] = []
    round_no = 0
    while True:
        labeled = np.flatnonzero(is_labeled)
        t0 = time.perf_counter()
        model = train_model(
            pool.x_pool[labeled],
            pool.y_pool_oracle[labeled],
            pool.num_classes,
            cfg.train,
            seed=seed * 1000 + round_no,
            device=device,
        )
        train_seconds = time.perf_counter() - t0

        test_probs, _ = predict(model, pool.x_test, device)
        pred = test_probs.argmax(axis=1)
        true_of_labeled = pool.y_pool_true[labeled]
        record = {
            "n_labeled": int(labeled.shape[0]),
            "labeled_indices_sha256": _array_digest(labeled),
            "test_accuracy": float((pred == pool.y_test).mean()),
            "test_macro_f1": float(
                f1_score(
                    pool.y_test,
                    pred,
                    labels=np.arange(pool.num_classes),
                    average="macro",
                    zero_division=0,
                )
            ),
            # What the strategy has collected so far, by true class. Shows whether it
            # found the rare classes (imbalanced) or gathered mislabelled images (noisy).
            "labeled_per_class": np.bincount(true_of_labeled, minlength=pool.num_classes).tolist(),
            "labeled_wrong_fraction": float(
                (pool.y_pool_oracle[labeled] != true_of_labeled).mean()
            ),
            "train_seconds": round(train_seconds, 3),
            "query_seconds": 0.0,
        }

        remaining = final - labeled.shape[0]
        if remaining > 0:
            t1 = time.perf_counter()
            unlabeled = np.flatnonzero(~is_labeled)
            n_query = min(cfg.budget.batch, remaining)
            inputs: dict = {}
            if strategy in NEEDS_MODEL_OUTPUT:
                probs, emb = predict(model, pool.x_pool[unlabeled], device)
                inputs = {"probs": probs, "embeddings": emb}
                if strategy == "kcenter":
                    _, inputs["labeled_embeddings"] = predict(model, pool.x_pool[labeled], device)
            else:
                inputs = {"probs": np.empty((unlabeled.shape[0], 0), dtype=np.float32)}
            picked = select(strategy, n_query, query_rng, **inputs)
            is_labeled[unlabeled[picked]] = True
            record["query_seconds"] = round(time.perf_counter() - t1, 3)

        rounds.append(record)
        del model
        if remaining <= 0:
            return rounds
        round_no += 1


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("w") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as err:
            raise ValueError(f"Another run already wrote {path}; rerun to validate it.") from err
    finally:
        tmp.unlink(missing_ok=True)


def _array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
        digest.update(json.dumps((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _source_digest() -> str:
    digest = hashlib.sha256()
    for name in ("config", "data", "loop", "model", "strategies", "trainer"):
        digest.update(name.encode("ascii"))
        digest.update(Path(__file__).with_name(f"{name}.py").read_bytes())
    return digest.hexdigest()


def _save_run_log(message: str) -> None:
    print(message, flush=True)


def _existing_run_matches(path: Path, manifest: dict, strategy: str, seed: int) -> None:
    try:
        result = json.loads(path.read_text())
        if (
            result["protocol"] != manifest
            or result["strategy"] != strategy
            or result["seed"] != seed
            or result["experiment"] != manifest["config"]["name"]
            or [row["n_labeled"] for row in result["rounds"]] != manifest["label_counts"]
            or any(
                not (0 <= row[metric] <= 1)
                for row in result["rounds"]
                for metric in ("test_accuracy", "test_macro_f1")
            )
        ):
            raise ValueError("protocol, run identity, or metrics differ")
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise ValueError(
            f"Cannot resume from {path}: {err}. Preserve that result and use a new --out directory."
        ) from err


def run_experiment(
    cfg: ExperimentConfig,
    out_root: str | Path = "results",
    data_dir: str | Path = "data",
    device_pref: str = "auto",
    log=_save_run_log,
) -> Path:
    """Run every (strategy, seed) pair in the config. Finished runs are skipped, so an
    interrupted experiment picks up where it stopped."""
    cfg.validate()
    device = pick_device(device_pref)
    out_dir = Path(out_root) / cfg.name
    pool = load_pool(cfg.dataset, cfg.pool, data_dir)
    log(
        f"[{cfg.name}] pool={pool.x_pool.shape[0]} test={pool.x_test.shape[0]} "
        f"classes={pool.num_classes} device={device}"
    )
    if cfg.budget.final > pool.x_pool.shape[0]:
        raise ValueError(
            f"final label budget {cfg.budget.final} exceeds pool size {pool.x_pool.shape[0]}"
        )
    manifest = {
        "version": PROTOCOL_VERSION,
        "source_sha256": _source_digest(),
        "pool_sha256": _array_digest(pool.x_pool, pool.y_pool_true, pool.y_pool_oracle),
        "test_sha256": _array_digest(pool.x_test, pool.y_test),
        "class_names": list(pool.class_names),
        "label_counts": cfg.label_counts(),
        "config": cfg.protocol_config(),
        "backend": {
            "device": str(device),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "torch_num_threads": torch.get_num_threads(),
        },
    }
    for existing in out_dir.glob("*/seed*.json"):
        stem = existing.stem.removeprefix("seed")
        if not stem.isascii() or not stem.isdecimal():
            raise ValueError(f"Unexpected result filename: {existing}")
        _existing_run_matches(existing, manifest, existing.parent.name, int(stem))
    todo = [(s, seed) for s in cfg.strategies for seed in cfg.seeds]
    for i, (strategy, seed) in enumerate(todo, start=1):
        path = out_dir / strategy / f"seed{seed}.json"
        if path.exists():
            log(f"[{cfg.name}] {i}/{len(todo)} {strategy} seed={seed}: already done, skipping")
            continue
        t0 = time.perf_counter()
        rounds = run_single(pool, strategy, seed, cfg, device)
        _write_json_atomic(
            path,
            {
                "experiment": cfg.name,
                "protocol": manifest,
                "strategy": strategy,
                "seed": seed,
                "config": cfg.to_dict(),
                "pool_size": int(pool.x_pool.shape[0]),
                "test_size": int(pool.x_test.shape[0]),
                "pool_per_class": np.bincount(
                    pool.y_pool_true, minlength=pool.num_classes
                ).tolist(),
                "class_names": list(pool.class_names),
                "environment": {
                    "device": str(device),
                    "torch": torch.__version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                },
                "wall_seconds": round(time.perf_counter() - t0, 1),
                "rounds": rounds,
            },
        )
        log(
            f"[{cfg.name}] {i}/{len(todo)} {strategy} seed={seed}: "
            f"final acc {rounds[-1]['test_accuracy']:.4f} at {rounds[-1]['n_labeled']} labels "
            f"({time.perf_counter() - t0:.0f}s)"
        )
    return out_dir
