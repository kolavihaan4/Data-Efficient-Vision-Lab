"""Train one prespecified geographic fold without altering the v1 runner."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from vision_lab import geographic
from vision_lab.config import load_config
from vision_lab.loop import (
    _array_digest,
    _existing_run_matches,
    _source_digest,
    _write_json_atomic,
    run_single,
)
from vision_lab.trainer import pick_device

ROOT = Path(__file__).resolve().parents[1]


def protocol_source_digest() -> str:
    digest = hashlib.sha256(bytes.fromhex(_source_digest()))
    for path in (
        Path(geographic.__file__),
        Path(__file__),
        ROOT / "scripts/build_geographic_manifest.py",
        ROOT / "docs/GEOGRAPHIC_HOLDOUT.md",
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(fold: int, data_dir: Path, out: Path, device_pref: str, split_audits: Path) -> None:
    cfg = load_config(ROOT / "experiments" / f"geographic_fold{fold}.toml")
    pool, audit = geographic.load_geographic_pool(data_dir, fold)
    frozen = json.loads(split_audits.read_text())
    if (
        not isinstance(frozen, list)
        or len(frozen) != 3
        or [a.get("fold") for a in frozen] != [0, 1, 2]
        or frozen[fold] != audit
        or any(a.get("manifest_sha256") != audit["manifest_sha256"] for a in frozen)
    ):
        raise ValueError("recomputed split does not match the three frozen audits")
    device = pick_device(device_pref)
    out_dir = out / cfg.name
    manifest = {
        "version": 1,
        "source_sha256": protocol_source_digest(),
        "pool_sha256": _array_digest(pool.x_pool, pool.y_pool_true, pool.y_pool_oracle),
        "test_sha256": _array_digest(pool.x_test, pool.y_test),
        "geographic": audit,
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
    for strategy in cfg.strategies:
        for seed in cfg.seeds:
            path = out_dir / strategy / f"seed{seed}.json"
            if path.exists():
                _existing_run_matches(path, manifest, strategy, seed)
                print(f"{cfg.name}: {strategy} seed {seed} already verified", flush=True)
                continue
            started = time.perf_counter()
            rounds = run_single(pool, strategy, seed, cfg, device)
            _write_json_atomic(
                path,
                {
                    "experiment": cfg.name,
                    "protocol": manifest,
                    "strategy": strategy,
                    "seed": seed,
                    "config": cfg.to_dict(),
                    "rounds": rounds,
                    "pool_size": len(pool.x_pool),
                    "test_size": len(pool.x_test),
                    "class_names": list(pool.class_names),
                    "pool_per_class": audit["pool_per_class"],
                    "wall_seconds": round(time.perf_counter() - started, 2),
                },
            )
            print(f"{cfg.name}: {strategy} seed {seed} complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path(".check/geographic"))
    parser.add_argument("--split-audits", type=Path, default=Path(".check/geographic_audits.json"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    run(args.fold, args.data_dir, args.out, args.device, args.split_audits)


if __name__ == "__main__":
    main()
