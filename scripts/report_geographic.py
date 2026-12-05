"""Verify and summarize the completed geographic experiment without refitting models."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

FOLDS = range(3)
SEEDS = range(5)
METHODS = ("random", "margin")
BUDGETS = (100, 200, 300, 400, 500)
METRICS = ("test_accuracy", "test_macro_f1")
TARGET = 0.70


def first_crossing(values: list[float]) -> int | None:
    return next((n for n, v in zip(BUDGETS, values, strict=True) if v >= TARGET), None)


def read_matrix(root: Path, audits_path: Path) -> dict:
    audits = json.loads(audits_path.read_text())
    if not isinstance(audits, list) or [a["fold"] for a in audits] != list(FOLDS):
        raise ValueError("expected the three frozen fold audits")
    for key in ("pool_ids_sha256", "test_ids_sha256"):
        if len({a[key] for a in audits}) != 3:
            raise ValueError(f"expected three distinct values for {key}")
    if len({a["manifest_sha256"] for a in audits}) != 1:
        raise ValueError("manifest hash differs across folds")
    matrix = {}
    protocols = []
    for fold, audit in zip(FOLDS, audits, strict=True):
        if not (
            audit["projection"] == "EPSG:3035"
            and audit["cell_size_m"] == 100_000
            and audit["buffer_m"] == 25_000
            and audit["minimum_center_distance_m"] > 25_000
            and all(n > 0 for n in audit["pool_per_class"] + audit["test_per_class"])
        ):
            raise ValueError(f"invalid split audit for fold {fold}")
        experiment = f"geographic_fold{fold}"
        folder = root / experiment
        expected = {folder / m / f"seed{s}.json" for m in METHODS for s in SEEDS}
        if set(folder.glob("*/seed*.json")) != expected:
            raise ValueError(f"{experiment}: missing or extra run files")
        protocol = None
        for method in METHODS:
            for seed in SEEDS:
                row = json.loads((folder / method / f"seed{seed}.json").read_text())
                key = (fold, method, seed)
                prot = row["protocol"]
                if protocol is not None and protocol != prot:
                    raise ValueError(f"protocol differs within fold {fold}")
                protocol = prot
                if (
                    (row["experiment"], row["strategy"], row["seed"]) != (experiment, method, seed)
                    or [r["n_labeled"] for r in row["rounds"]] != list(BUDGETS)
                    or prot["geographic"] != audit
                    or row["pool_size"] != sum(audit["pool_per_class"])
                    or row["test_size"] != sum(audit["test_per_class"])
                    or set(row["config"]["strategies"]) != set(METHODS)
                    or row["config"]["seeds"] != list(SEEDS)
                ):
                    raise ValueError(f"unexpected run protocol: {key}")
                for round_ in row["rounds"]:
                    for metric in METRICS:
                        value = round_[metric]
                        if not isinstance(value, (float, int)) or not (
                            math.isfinite(value) and 0 <= value <= 1
                        ):
                            raise ValueError(f"invalid {metric}: {key}")
                matrix[key] = row["rounds"]
        protocols.append(protocol)
        for seed in SEEDS:
            r, m = (matrix[fold, method, seed][0] for method in METHODS)
            if r["labeled_indices_sha256"] != m["labeled_indices_sha256"] or any(
                r[metric] != m[metric] for metric in METRICS
            ):
                raise ValueError(f"initial training differs for fold {fold}, seed {seed}")
    if len({p["source_sha256"] for p in protocols}) != 1 or any(
        p["backend"] != protocols[0]["backend"] for p in protocols
    ):
        raise ValueError("runner source or backend differs across folds")
    return matrix


def make_report(matrix: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    summary = [
        "# Geographic holdout results",
        "",
        "Results from all 30 prespecified runs. Accuracy deltas are percentage points.",
        "",
        "| Fold | Random hits | Margin hits | Both hit | Margin labels saved if both hit | "
        "Δ accuracy at 500 | Δ macro F1 at 500 |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    pairs = []
    curve = [
        "",
        "## Learning curves by fold and budget",
        "",
        "| Fold | Labels | Random accuracy | Margin accuracy | Random macro F1 | Margin macro F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fold, ax in zip(FOLDS, axes, strict=True):
        per_method = {}
        for method, color in zip(METHODS, ("#355d8a", "#a34326"), strict=True):
            runs = [matrix[fold, method, seed] for seed in SEEDS]
            per_method[method] = runs
            traces = [[step["test_accuracy"] for step in run] for run in runs]
            for trace in traces:
                ax.plot(BUDGETS, trace, color=color, alpha=0.22, linewidth=1)
            ax.plot(
                BUDGETS,
                [mean(t) for t in zip(*traces, strict=True)],
                color=color,
                marker="o",
                label=method,
            )
        ax.axhline(TARGET, color="#555555", linestyle=":", label="70% target")
        ax.set(xlabel="Labeled images", title=f"Geographic fold {fold}", xticks=BUDGETS)
        local = []
        for seed in SEEDS:
            random, margin = (per_method[method][seed] for method in METHODS)
            r, m = (first_crossing([x["test_accuracy"] for x in run]) for run in (random, margin))
            da, df = (100 * (margin[-1][k] - random[-1][k]) for k in METRICS)
            local.append((r, m, da, df))
            pairs.append((fold, seed, r, m, da, df))
        both = [r - m for r, m, *_ in local if r is not None and m is not None]
        saved = f"{mean(both):+.1f} avg" if both else "n/a"
        dr, dm = (sum(t[i] is not None for t in local) for i in (0, 1))
        summary.append(
            f"| {fold} | {dr}/5 | {dm}/5 | {len(both)}/5 | {saved} | "
            f"{mean(t[2] for t in local):+.2f} | {mean(t[3] for t in local):+.2f} |"
        )
        for i, budget in enumerate(BUDGETS):
            cells = [
                100 * mean(run[i][metric] for run in per_method[method])
                for metric in METRICS
                for method in METHODS
            ]
            curve.append(f"| {fold} | {budget} | " + " | ".join(f"{v:.2f}%" for v in cells) + " |")
    axes[0].set_ylabel("Holdout accuracy")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6.8))
    ax.axis("off")
    ax.set_title("First label budget to reach 70% test accuracy", pad=14, weight="bold")
    rows = [
        [str(fold), str(seed), random or "Not reached", margin or "Not reached"]
        for fold, seed, random, margin, _, _ in pairs
    ]
    table = ax.table(
        cellText=rows, colLabels=["Fold", "Seed", "Random", "Margin"],
        cellLoc="center", bbox=[0, 0.05, 1, 0.94],
    )
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#193b50")
            cell.set_text_props(color="white", weight="bold")
        elif col >= 2 and rows[row - 1][col] != "Not reached":
            cell.set_facecolor("#b6dfcf")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#edf1f4" if (row - 1) // 5 % 2 == 0 else "#f7f8fa")
    ax.text(0, 0, "Not reached = below 70% at every tested budget through 500 labels.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "paired_thresholds.png", dpi=170)
    plt.close(fig)
    summary += curve + [
        "",
        "## Paired runs",
        "",
        "NR = not reached by 500 labels.",
        "",
        "| Fold | Seed | Random first 70% | Margin first 70% | Δ accuracy at 500 | "
        "Δ macro F1 at 500 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary += [
        f"| {f} | {s} | {r or 'NR'} | {m or 'NR'} | {da:+.2f} | {df:+.2f} |"
        for f, s, r, m, da, df in pairs
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path(".check/geographic"))
    p.add_argument("--audits", type=Path, default=Path(".check/geographic_audits.json"))
    p.add_argument("--out", type=Path, default=Path(".check/geographic_report"))
    p.add_argument("--verify-only", action="store_true", help="validate records without plotting")
    args = p.parse_args()
    matrix = read_matrix(args.runs, args.audits)
    if args.verify_only:
        print(f"Verified {len(matrix)} geographic run records across {len(FOLDS)} folds.")
    else:
        make_report(matrix, args.out)


if __name__ == "__main__":
    main()
