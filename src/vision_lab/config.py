"""Experiment configuration, loaded from a TOML file under ``experiments/``."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .strategies import STRATEGIES


@dataclass(frozen=True)
class Budget:
    initial: int = 100
    batch: int = 100
    final: int = 2000


@dataclass(frozen=True)
class Pool:
    test_fraction: float = 0.2
    split_seed: int = 1234
    imbalance_ratio: float = 1.0
    label_noise: float = 0.0


@dataclass(frozen=True)
class Train:
    epochs: int = 30
    min_steps: int = 300
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-4


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: str = "eurosat"
    strategies: tuple[str, ...] = ("random",)
    seeds: tuple[int, ...] = (0,)
    budget: Budget = field(default_factory=Budget)
    pool: Pool = field(default_factory=Pool)
    train: Train = field(default_factory=Train)

    def to_dict(self) -> dict:
        return asdict(self)

    def protocol_config(self) -> dict:
        """Settings that must agree even when CLI filters select different runs."""
        return {k: v for k, v in self.to_dict().items() if k not in ("strategies", "seeds")}

    def label_counts(self) -> list[int]:
        b = self.budget
        return [*range(b.initial, b.final, b.batch), b.final]

    def validate(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name
        ):
            raise ValueError("name must use ASCII letters, digits, underscores, or hyphens")
        if not self.strategies or any(not isinstance(s, str) for s in self.strategies):
            raise ValueError("strategies must be nonempty names")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be nonempty and unique")
        unknown = [s for s in self.strategies if s not in STRATEGIES]
        if unknown:
            raise ValueError(f"unknown strategies {unknown}; choose from {sorted(STRATEGIES)}")
        if self.dataset not in ("eurosat", "synthetic"):
            raise ValueError(f"unknown dataset {self.dataset!r}")
        b = self.budget
        if not (2 <= b.initial <= b.final) or b.batch <= 0:
            raise ValueError("budget must satisfy 2 <= initial <= final and batch > 0")
        if not 0.0 < self.pool.test_fraction < 1.0:
            raise ValueError("pool.test_fraction must be between 0 and 1")
        if not 0.0 < self.pool.imbalance_ratio <= 1.0:
            raise ValueError("pool.imbalance_ratio must be in (0, 1]")
        if not 0.0 <= self.pool.label_noise < 1.0:
            raise ValueError("pool.label_noise must be in [0, 1)")
        for field_name, value in (
            ("budget.initial", b.initial),
            ("budget.batch", b.batch),
            ("budget.final", b.final),
            ("pool.split_seed", self.pool.split_seed),
            ("train.epochs", self.train.epochs),
            ("train.min_steps", self.train.min_steps),
            ("train.batch_size", self.train.batch_size),
        ):
            if type(value) is not int:
                raise ValueError(f"{field_name} must be an integer")
        if not self.seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in self.seeds):
            raise ValueError("seeds must be nonempty, with integers between 0 and 2**32 - 1")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if not 0 <= self.pool.split_seed < 2**32:
            raise ValueError("pool.split_seed must be between 0 and 2**32 - 1")
        t = self.train
        if t.epochs < 1 or t.min_steps < 2 or t.batch_size < 2:
            raise ValueError("train requires epochs >= 1, min_steps >= 2, and batch_size >= 2")
        if not math.isfinite(t.lr) or t.lr <= 0:
            raise ValueError("train.lr must be finite and positive")
        if not math.isfinite(t.weight_decay) or t.weight_decay < 0:
            raise ValueError("train.weight_decay must be finite and nonnegative")


def load_config(path: str | Path) -> ExperimentConfig:
    raw = tomllib.loads(Path(path).read_text())
    cfg = ExperimentConfig(
        name=raw["name"],
        dataset=raw.get("dataset", "eurosat"),
        strategies=tuple(raw.get("strategies", ["random"])),
        seeds=tuple(raw.get("seeds", [0])),
        budget=Budget(**raw.get("budget", {})),
        pool=Pool(**raw.get("pool", {})),
        train=Train(**raw.get("train", {})),
    )
    cfg.validate()
    return cfg
