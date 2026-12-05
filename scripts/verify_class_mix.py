"""Recompute the fold 3 comparison from saved integer counts (standard library only)."""

import argparse
import json
from fractions import Fraction
from math import isclose
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results" / "geographic"


def verify(result: dict, audits: list, classes: list[str]) -> None:
    split = result["split"]
    if result["classes"] != classes or len(set(classes)) != 10:
        raise ValueError("class order does not match the original geographic runs")
    if (
        split["fold"] != 3
        or split["manifest_sha256"] != audits[0]["manifest_sha256"]
        or split["minimum_center_distance_m"] <= 25_000
    ):
        raise ValueError("invalid follow-up split")
    counts = split["test_per_class"]
    if len(counts) != len(classes) or any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("invalid follow-up test counts")
    rows = result["seeds"]
    if [r["seed"] for r in rows] != list(range(5)):
        raise ValueError("expected five paired seeds in order")

    differences = []
    for row in rows:
        recalls = []
        for m, r, n in zip(row["margin_correct"], row["random_correct"], counts, strict=True):
            if any(type(v) is not int or not 0 <= v <= n for v in (m, r)):
                raise ValueError(f"invalid class-correct count for seed {row['seed']}")
            recalls.append(Fraction(m - r, n))
        gains = []
        for fold in (0, 2):
            if audits[fold]["fold"] != fold:
                raise ValueError(f"incorrect reference audit for fold {fold}")
            weights = audits[fold]["test_per_class"]
            gain = 100 * sum(w * d for w, d in zip(weights, recalls, strict=True)) / sum(weights)
            gains.append(gain)
            if not isclose(row[f"fold{fold}_weighted_gain_pp"], gain, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"weighted gain differs for fold {fold}, seed {row['seed']}")
        difference = gains[0] - gains[1]
        if not isclose(row["difference_pp"], difference, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"difference differs for seed {row['seed']}")
        differences.append(difference)
    delta = mean(differences)
    if not isclose(result["mean_difference_pp"], delta, rel_tol=0, abs_tol=1e-10):
        raise ValueError("mean difference differs from raw counts")
    positive = sum(d > 0 for d in differences)
    print(f"Verified fold 3: {positive}/{len(rows)} positive pairs, mean {float(delta):+.2f} pp.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=RESULTS / "class_mix_fold3.json")
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    audits = json.loads((RESULTS / "split_audits.json").read_text())
    reference = json.loads((RESULTS / "geographic_fold0/random/seed0.json").read_text())
    verify(record, audits, reference["class_names"])
