"""Exercise the public release verifier without downloading data or training."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "scripts" / "verify_release.py"


def _verify(*args: str) -> subprocess.CompletedProcess[str]:
    # Isolate the subprocess from the package and site-installed dependencies.
    return subprocess.run(
        [sys.executable, "-I", "-S", str(VERIFIER), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.fixture
def pilot_copy(tmp_path: Path) -> Path:
    results = tmp_path / "evidence"
    shutil.copytree(ROOT / "results" / "pilot", results / "pilot")
    return results


def test_committed_pilot_and_quickcheck_pass() -> None:
    process = _verify("--experiment", "pilot", "--experiment", "quickcheck")
    assert process.returncode == 0, process.stdout + process.stderr
    assert "pilot" in process.stdout and "quickcheck" in process.stdout


@pytest.mark.parametrize(
    ("mutation", "diagnostic"),
    [
        ("missing", "missing"),
        ("invalid_accuracy", "test_accuracy"),
        ("mismatched_start", "labeled_indices_sha256"),
    ],
)
def test_invalid_release_evidence_fails(pilot_copy: Path, mutation: str, diagnostic: str) -> None:
    run = pilot_copy / "pilot" / "margin" / "seed0.json"
    if mutation == "missing":
        run.unlink()
    else:
        record = json.loads(run.read_text(encoding="utf-8"))
        if mutation == "invalid_accuracy":
            record["rounds"][-1]["test_accuracy"] = 1.01
        else:
            # A valid SHA-256-shaped string that cannot match the other strategies' initial set.
            record["rounds"][0]["labeled_indices_sha256"] = "0" * 64
        run.write_text(json.dumps(record), encoding="utf-8")

    process = _verify("--experiment", "pilot", "--results", str(pilot_copy))
    output = process.stdout + process.stderr
    assert process.returncode == 1, output
    assert "margin/seed0.json" in output, output
    assert diagnostic in output.lower(), output
