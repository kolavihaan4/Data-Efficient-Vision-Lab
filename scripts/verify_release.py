#!/usr/bin/env python3
"""Release verifier for Data-Efficient Vision Lab (standard library only).

Always checked:
  * essential repository files and package modules exist and are non-empty;
  * every code cell of every notebook parses as Python.

Checked when ``--experiment`` names an experiment TOML:
  * a run file exists for exactly the configured strategy/seed pairs;
  * each run records the experiment's configuration, the configured label-budget
    sequence, and accuracy/macro-F1 values that are finite and within [0, 1];
  * all runs share one protocol manifest and one pool/test split;
  * within a seed, every strategy starts from the same labeled set and scores;
  * the runs were produced by the package source as it is on disk;
  * the report files and figures were generated.

The run-file schema is the one written by ``run_experiment`` in ``loop.py``.
Exit status: 0 on success, 1 on any failure, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- Repository layout ----------------------------------------------------------------

PACKAGE_DIR = "src/vision_lab"
# Package modules, in the order loop._source_digest() hashes them.
SOURCE_MODULES = ("config", "data", "loop", "model", "strategies", "trainer")
ESSENTIAL_FILES = ("README.md", "pyproject.toml", "scripts/verify_release.py")
NOTEBOOK_DIR = "notebooks"
EXPERIMENT_DIR = "experiments"  # a bare name such as ``pilot`` means pilot.toml here
RESULTS_DIR = "results"  # runs live in results/<name>/<strategy>/seed<seed>.json
# Written into results/<name>/ by analysis.report() for accuracy and macro-F1.
REPORT_FILES = ("summary.md", "summary_macro_f1.md")
PNG_FILES = ("curves.png", "curves_macro_f1.png")

DATASET = "eurosat"
METRICS = ("test_accuracy", "test_macro_f1")
# Round-0 fields that must agree across strategies sharing a seed.
START_FIELDS = ("n_labeled", "labeled_indices_sha256", *METRICS)
# Run-file fields describing the split; identical across every run of an experiment.
SPLIT_FIELDS = ("pool_size", "test_size", "pool_per_class", "class_names")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_TRAILER = b"\x00\x00\x00\x00IEND\xaeB`\x82"

RunKey = tuple[str, int]


# --- Helpers --------------------------------------------------------------------------


def shown(path: Path, root: Path) -> str:
    """Path as printed in diagnostics: relative to the root when it is inside it."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def experiment_path(root: Path, value: str) -> Path:
    """A bare name maps to EXPERIMENT_DIR; anything else is a root-relative path."""
    path = Path(value)
    if path.name == value and not path.suffix:
        return root / EXPERIMENT_DIR / f"{value}.toml"
    return root / path  # an absolute path replaces the root


def read_file(path: Path) -> bytes:
    """File contents, or ``b""`` when the file is missing or unreadable."""
    try:
        return path.read_bytes()
    except OSError:
        return b""


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token}")


def load_json(path: Path) -> Any:
    """Strict JSON: NaN/Infinity literals are rejected. Raises OSError or ValueError."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def as_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def is_score(value: object) -> bool:
    """A real number in [0, 1]. NaN and infinities fail the comparison."""
    return type(value) in (int, float) and 0 <= value <= 1


def is_sha256(value: object) -> bool:
    """Exactly 64 lowercase hexadecimal characters."""
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def is_unique_list(values: object, kind: type) -> bool:
    """A non-empty list of distinct ``kind`` items (bools never count as ints)."""
    return (
        isinstance(values, list)
        and bool(values)
        and all(type(value) is kind for value in values)
        and len(set(values)) == len(values)
    )


def same_value(want: object, got: object) -> bool:
    """Equality that lets 1 match 1.0 but never lets a bool match a number."""
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    if isinstance(want, list) and isinstance(got, list):
        return len(want) == len(got) and all(map(same_value, want, got))
    return want == got


def config_mismatches(
    expected: dict[str, Any], actual: object, prefix: str
) -> Iterator[str]:
    """Where a recorded config disagrees with the TOML. Extra recorded keys are fine."""
    if not isinstance(actual, dict):
        yield f"{prefix} is not a table"
        return
    for key, want in expected.items():
        if key not in actual:
            yield f"{prefix}.{key} is missing"
        elif isinstance(want, dict):
            yield from config_mismatches(want, actual[key], f"{prefix}.{key}")
        elif not same_value(want, actual[key]):
            yield f"{prefix}.{key} is {actual[key]!r}, experiment has {want!r}"


# --- Repository files and notebooks ---------------------------------------------------


def check_repo(root: Path) -> Iterator[str]:
    modules = (f"{PACKAGE_DIR}/{module}.py" for module in SOURCE_MODULES)
    for name in (*ESSENTIAL_FILES, *modules):
        if not read_file(root / name).strip():
            yield f"{name}: essential file is missing or empty"


def check_notebooks(root: Path) -> Iterator[str]:
    notebooks = sorted((root / NOTEBOOK_DIR).glob("*.ipynb"))
    if not notebooks:
        yield f"{NOTEBOOK_DIR}: no notebooks found"
    for path in notebooks:
        where = f"{NOTEBOOK_DIR}/{path.name}"
        try:
            cells = as_dict(load_json(path)).get("cells")
        except (OSError, ValueError) as err:
            yield f"{where}: not readable as notebook JSON: {err}"
            continue
        if not isinstance(cells, list):
            yield f"{where}: no top-level 'cells' list"
            continue
        for number, cell in enumerate(cells, start=1):
            if as_dict(cell).get("cell_type") != "code":
                continue
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(map(str, source))
            try:
                ast.parse(str(source), filename=where)
            except (SyntaxError, ValueError) as err:
                yield f"{where}: cell {number}: {err}"


# --- Experiment specification ---------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """The parts of an experiment TOML the verifier relies on."""

    name: str
    raw: dict[str, Any]
    strategies: list[str]
    seeds: list[int]
    label_counts: list[int]


def load_spec(path: Path) -> Spec:
    """Read and validate an experiment TOML. Raises OSError or ValueError."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    name, strategies, seeds = raw.get("name"), raw.get("strategies"), raw.get("seeds")
    budget = as_dict(raw.get("budget"))
    initial, batch, final = (budget.get(key) for key in ("initial", "batch", "final"))
    if not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name:
        raise ValueError(f"name {name!r} is not a plain results directory name")
    if raw.get("dataset") != DATASET:
        raise ValueError(f"dataset is {raw.get('dataset')!r}, expected {DATASET!r}")
    if not is_unique_list(strategies, str) or not is_unique_list(seeds, int):
        raise ValueError("strategies and seeds must be non-empty lists without repeats")
    if not (
        all(type(value) is int for value in (initial, batch, final))
        and 0 < initial <= final
        and batch > 0
    ):
        raise ValueError(
            "[budget] needs integers with 0 < initial <= final and batch > 0, got "
            f"initial={initial!r} batch={batch!r} final={final!r}"
        )
    # Grow by ``batch`` per round; the last round is clipped to ``final``.
    counts = [*range(initial, final, batch), final]
    return Spec(name, raw, strategies, seeds, counts)


# --- Run files ------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    where: str
    data: dict[str, Any]

    @property
    def protocol(self) -> dict[str, Any]:
        return as_dict(self.data.get("protocol"))


def run_problems(run: Run, key: RunKey, spec: Spec) -> Iterator[str]:
    """Problems within one run file: identity, config, budgets and metrics."""
    data = run.data
    identity = (data.get("experiment"), data.get("strategy"), data.get("seed"))
    if identity != (spec.name, *key) or type(identity[2]) is not int:
        yield f"experiment/strategy/seed is {identity!r}, expected {(spec.name, *key)!r}"
    yield from config_mismatches(spec.raw, data.get("config"), "config")
    if run.protocol.get("label_counts") != spec.label_counts:
        yield (
            f"protocol.label_counts is {run.protocol.get('label_counts')!r}, "
            f"expected {spec.label_counts}"
        )
    for name in ("pool_sha256", "test_sha256"):
        if not is_sha256(run.protocol.get(name)):
            yield f"protocol.{name} is {run.protocol.get(name)!r}, not a SHA-256 digest"
    for name in ("pool_size", "test_size"):
        if type(data.get(name)) is not int or data[name] <= 0:
            yield f"{name} is {data.get(name)!r}, not a positive integer"

    rounds = data.get("rounds")
    if not isinstance(rounds, list) or not all(isinstance(row, dict) for row in rounds):
        yield "rounds must be a list of objects"
        return
    counts = [row.get("n_labeled") for row in rounds]
    if counts != spec.label_counts:
        yield f"label budget sequence is {counts}, expected {spec.label_counts}"
    for number, row in enumerate(rounds):
        for metric in METRICS:
            if not is_score(row.get(metric)):
                yield (
                    f"round {number} {metric} is {row.get(metric)!r}, "
                    "not a finite number in [0, 1]"
                )
        digest = row.get("labeled_indices_sha256")
        if not is_sha256(digest):
            yield f"round {number} labeled_indices_sha256 is {digest!r}, not a SHA-256 digest"


def shared_problems(runs: list[Run]) -> Iterator[str]:
    """Every run must carry the same protocol manifest and the same split."""
    for run in runs[1:]:
        first = runs[0]
        differing = [
            name for name in SPLIT_FIELDS if run.data.get(name) != first.data.get(name)
        ]
        differing += [
            f"protocol.{name}"
            for name in sorted(first.protocol.keys() | run.protocol.keys())
            if run.protocol.get(name) != first.protocol.get(name)
        ]
        if differing:
            yield f"{run.where}: differs from {first.where} in {', '.join(differing)}"


def start_problems(spec: Spec, runs: dict[RunKey, Run]) -> Iterator[str]:
    """Within a seed, round 0 (labeled set and scores) is the same for all strategies."""
    for seed in spec.seeds:
        starts: list[tuple[str, dict[str, Any]]] = []
        for strategy in spec.strategies:
            run = runs.get((strategy, seed))
            rounds = run.data.get("rounds") if run else None
            if isinstance(rounds, list) and rounds and isinstance(rounds[0], dict):
                starts.append((run.where, rounds[0]))
        for where, start in starts[1:]:
            first_where, first = starts[0]
            for name in START_FIELDS:
                if start.get(name) != first.get(name):
                    yield (
                        f"{where}: seed {seed} round 0 {name} is {start.get(name)!r} "
                        f"but {first_where} has {first.get(name)!r}"
                    )


def source_problems(root: Path, runs: list[Run]) -> Iterator[str]:
    """The runs must record the digest of the package source being released."""
    digest = hashlib.sha256()
    for module in SOURCE_MODULES:  # mirrors loop._source_digest()
        digest.update(module.encode("ascii"))
        digest.update(read_file(root / PACKAGE_DIR / f"{module}.py"))
    current = digest.hexdigest()
    stale = [run.where for run in runs if run.protocol.get("source_sha256") != current]
    if stale:
        yield (
            f"{PACKAGE_DIR}: source digest {current[:12]} is not the one recorded by "
            f"{len(stale)} of {len(runs)} run(s), first {stale[0]}; "
            "the source changed after the runs"
        )


def output_problems(out_dir: Path, where: str) -> Iterator[str]:
    for name in REPORT_FILES:
        if not read_file(out_dir / name).strip():
            yield f"{where}/{name}: report is missing or empty"
    for name in PNG_FILES:
        data = read_file(out_dir / name)
        if not (data.startswith(PNG_SIGNATURE) and data.endswith(PNG_TRAILER)):
            yield f"{where}/{name}: figure is missing or not a complete PNG"


def check_experiment(root: Path, results_dir: Path, toml_path: Path) -> Iterator[str]:
    try:
        spec = load_spec(toml_path)
    except (OSError, ValueError) as err:
        yield f"{shown(toml_path, root)}: cannot use experiment TOML: {err}"
        return
    out_dir = results_dir / spec.name
    expected = {
        out_dir / strategy / f"seed{seed}.json": (strategy, seed)
        for strategy in spec.strategies
        for seed in spec.seeds
    }
    for path in sorted(set(out_dir.glob("*/seed*.json")) - expected.keys()):
        yield f"{shown(path, root)}: not a configured strategy/seed run"

    runs: dict[RunKey, Run] = {}
    for path, key in expected.items():
        where = shown(path, root)
        try:
            data = load_json(path)
        except FileNotFoundError:
            yield f"{where}: configured run is missing"
            continue
        except (OSError, ValueError) as err:
            yield f"{where}: not readable as strict JSON: {err}"
            continue
        if not isinstance(data, dict):
            yield f"{where}: run file is not a JSON object"
            continue
        runs[key] = Run(where, data)
        for problem in run_problems(runs[key], key, spec):
            yield f"{where}: {problem}"

    loaded = list(runs.values())
    yield from shared_problems(loaded)
    yield from start_problems(spec, runs)
    yield from source_problems(root, loaded)
    yield from output_problems(out_dir, shown(out_dir, root))


# --- Command line ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (default: the parent of this script's directory)",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        metavar="NAME_OR_TOML",
        help=f"experiment whose artifacts to verify; repeatable. A bare name such as "
        f"'pilot' means {EXPERIMENT_DIR}/pilot.toml; otherwise a TOML path relative "
        "to the root unless absolute. Without it only repository files and notebooks "
        "are checked.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(RESULTS_DIR),
        help=f"results directory, relative to the root unless absolute "
        f"(default: {RESULTS_DIR})",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"--root {args.root} is not a directory")
    results_dir = root / args.results  # an absolute --results replaces the root

    sections = [
        ("Essential files", check_repo(root)),
        ("Notebooks", check_notebooks(root)),
    ]
    for value in args.experiment:
        problems = check_experiment(root, results_dir, experiment_path(root, value))
        sections.append((f"Experiment {value}", problems))
    failures = 0
    for title, problems in sections:
        found = list(problems)
        failures += len(found)
        print(f"== {title}: {f'{len(found)} problem(s)' if found else 'ok'}")
        for problem in found:
            print(f"  FAIL {problem}")
    if not args.experiment:
        print("== Experiment artifacts: skipped (no --experiment given)")

    print(f"\nFAILED: {failures} problem(s)" if failures else "\nOK: release verified")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
