"""Turn the raw per-run JSON into a table and a chart. Nothing here invents a number:
every figure in the report is computed from the files under ``results/<experiment>/``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_runs(exp_dir: str | Path) -> dict[str, list[dict]]:
    """Load comparable runs, refusing mismatched protocols or unpaired seeds."""
    runs: dict[str, list[dict]] = {}
    protocol = None
    initial_by_seed: dict[int, str] = {}
    for path in sorted(Path(exp_dir).glob("*/seed*.json")):
        try:
            run = json.loads(path.read_text())
            manifest = run["protocol"]
            strategy, seed = run["strategy"], run["seed"]
            if type(seed) is not int or strategy != path.parent.name or path.stem != f"seed{seed}":
                raise ValueError("run identity does not match its filename")
            if run["experiment"] != manifest["config"]["name"]:
                raise ValueError("experiment does not match the protocol")
            if protocol is None:
                protocol = manifest
            if manifest != protocol:
                raise ValueError("protocol differs from the other runs")
            rows = run["rounds"]
            if not rows or [row["n_labeled"] for row in rows] != protocol["label_counts"]:
                raise ValueError("round budgets do not match the protocol")
            for row in rows:
                for metric in ("test_accuracy", "test_macro_f1"):
                    value = row[metric]
                    if type(value) not in (int, float) or not 0 <= value <= 1:
                        raise ValueError(f"{metric} must be a number between zero and one")
            initial = rows[0]["labeled_indices_sha256"]
            if initial_by_seed.setdefault(seed, initial) != initial:
                raise ValueError(f"strategies start with different labeled sets for seed {seed}")
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"Cannot compare {path}: {err}.") from err
        runs.setdefault(strategy, []).append(run)
    if not runs:
        raise FileNotFoundError(f"no finished runs under {exp_dir}")
    seed_sets = {tuple(sorted(run["seed"] for run in group)) for group in runs.values()}
    if len(seed_sets) > 1:
        raise ValueError("unmatched seeds; finish the missing runs before reporting")
    for group in runs.values():
        group.sort(key=lambda run: run["seed"])
    return runs


def curve(runs: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Label counts and a (seeds, rounds) matrix of one metric."""
    budgets = [r["n_labeled"] for r in runs[0]["rounds"]]
    for run in runs:
        if [r["n_labeled"] for r in run["rounds"]] != budgets:
            raise ValueError("runs of one strategy disagree on the label budgets; rerun them")
    values = np.array([[r[metric] for r in run["rounds"]] for run in runs], dtype=np.float64)
    return np.asarray(budgets), values


def labels_to_reach(budgets: np.ndarray, mean_curve: np.ndarray, target: float) -> int | None:
    """Smallest measured budget at which the mean curve is at or above the target."""
    hit = np.flatnonzero(mean_curve >= target)
    return int(budgets[hit[0]]) if hit.size else None


def summarise(runs: dict[str, list[dict]], metric: str, target: float | None = None) -> dict:
    """Per-strategy statistics. If no target is given, the target is whatever random
    sampling reaches with the full budget, so the table reads as "labels needed to match
    random at the final measured budget"."""
    if target is not None and (not math.isfinite(target) or not 0 <= target <= 1):
        raise ValueError("target must be a finite metric between zero and one")
    stats: dict[str, dict] = {}
    for name, strategy_runs in runs.items():
        budgets, values = curve(strategy_runs, metric)
        mean = values.mean(axis=0)
        stats[name] = {
            "budgets": budgets,
            "mean": mean,
            "std": values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros_like(mean),
            "seeds": values.shape[0],
            "final_mean": float(mean[-1]),
            "final_std": float(values[:, -1].std(ddof=1)) if values.shape[0] > 1 else 0.0,
            "area": float(mean.mean()),  # average over all budgets: rewards being good early
        }
    target_source = "given"
    if target is None:
        if "random" not in stats:
            raise ValueError("no random baseline in these results; pass an explicit target")
        target = stats["random"]["final_mean"]
        target_source = "random at full budget"
    for s in stats.values():
        s["labels_to_target"] = labels_to_reach(s["budgets"], s["mean"], target)
    return {
        "metric": metric,
        "target": float(target),
        "target_source": target_source,
        "stats": stats,
    }


def render_markdown(exp_dir: Path, summary: dict, runs: dict[str, list[dict]]) -> str:
    any_run = next(iter(runs.values()))[0]
    cfg = any_run["config"]
    stats = summary["stats"]
    base = stats.get("random", {}).get("labels_to_target")
    paired_baseline = None
    if "random" in runs:
        _, paired_baseline = curve(runs["random"], summary["metric"])
    expected_strategies = {
        s for group in runs.values() for r in group for s in r["config"]["strategies"]
    }
    expected_seeds = {s for group in runs.values() for r in group for s in r["config"]["seeds"]}
    present_seeds = {r["seed"] for r in next(iter(runs.values()))}
    caveats = []
    if expected_strategies - runs.keys() or expected_seeds - present_seeds:
        caveats.append("> Partial run: not all planned strategies or seeds are present.")
    if cfg["dataset"] == "synthetic":
        caveats.append("> Synthetic smoke test. Its numbers are not EuroSAT evidence.")
    if len(present_seeds) == 1:
        caveats.append("> One seed: exploratory only. No across-seed uncertainty is estimated.")
    if cfg["dataset"] == "eurosat":
        caveats.append("> Random stratified tile split, not a geographic holdout.")
    lines = [
        f"# Results: {any_run['experiment']}",
        "",
        f"Generated by `vision-lab report results/{exp_dir.name}"
        f" --metric {summary['metric']}` "
        "from the JSON files in this folder.",
        "",
        *[line + "\n" for line in caveats],
        f"- Dataset: {cfg['dataset']}, pool {any_run['pool_size']} images, "
        f"test {any_run['test_size']} images",
        f"- Pool conditions: imbalance ratio {cfg['pool']['imbalance_ratio']}, "
        f"label noise {cfg['pool']['label_noise']}",
        f"- Budget: {cfg['budget']['initial']} to {cfg['budget']['final']} labels "
        f"in steps of {cfg['budget']['batch']}",
        f"- Metric: `{summary['metric']}`; target {summary['target']:.4f} "
        f"({summary['target_source']})",
        "- Per-round training: whichever is more updates, "
        f"{cfg['train']['epochs']} epochs or {cfg['train']['min_steps']} updates "
        f"(batch size {cfg['train']['batch_size']})",
        f"- Device: {any_run['environment']['device']}, torch {any_run['environment']['torch']}",
        "",
        "| Strategy | Seeds | Final (mean ± std) | Average over all budgets | "
        "Labels to reach target | Label change vs random | Final Δ vs random |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in sorted(stats, key=lambda k: -stats[k]["area"]):
        s = stats[name]
        need = s["labels_to_target"]
        need_txt = str(need) if need is not None else "not reached"
        if name == "random" or need is None or base is None:
            versus = "–"
        else:
            versus = f"{(need - base) / base:+.0%} labels"
        final = f"{s['final_mean']:.4f}"
        if s["seeds"] > 1:
            final += f" ± {s['final_std']:.4f}"
        delta = "–"
        if paired_baseline is not None and name != "random":
            _, values = curve(runs[name], summary["metric"])
            paired_diff = 100 * (values[:, -1] - paired_baseline[:, -1])
            delta = f"{paired_diff.mean():+.2f} pp"
        lines.append(
            f"| {name} | {s['seeds']} | {final} | {s['area']:.4f} | "
            f"{need_txt} | {versus} | {delta} |"
        )
    lines += [
        "",
        "Bands represent one sample standard deviation across seeds on the same split, "
        "not confidence intervals.",
        "With one seed there is no estimate of across-seed spread.",
        "The target and first crossing are descriptive and use only measured budgets.",
        "Final Δ is the mean of same-seed differences in percentage points.",
        "",
    ]
    return "\n".join(lines)


def plot_curves(summary: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    # Okabe-Ito colours plus distinct markers, so the chart does not rely on colour alone.
    style = {
        "random": ("#000000", "o", "--"),
        "least_confidence": ("#E69F00", "s", "-"),
        "margin": ("#0072B2", "^", "-"),
        "entropy": ("#D55E00", "D", "-"),
        "kcenter": ("#009E73", "v", "-"),
    }
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name, s in summary["stats"].items():
        colour, marker, line = style.get(name, ("#666666", "x", "-"))
        every = max(1, len(s["budgets"]) // 10)
        ax.plot(
            s["budgets"],
            s["mean"],
            line,
            color=colour,
            marker=marker,
            markevery=every,
            markersize=5,
            linewidth=1.6,
            label=f"{name} (n={s['seeds']})",
        )
        if s["seeds"] > 1:
            ax.fill_between(
                s["budgets"],
                np.maximum(s["mean"] - s["std"], 0),
                np.minimum(s["mean"] + s["std"], 1),
                color=colour,
                alpha=0.12,
                linewidth=0,
            )
    ax.axhline(summary["target"], color="#999999", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Labelled images")
    ax.set_ylabel(summary["metric"].replace("_", " "))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(exp_dir: str | Path, metric: str = "test_accuracy", target: float | None = None) -> Path:
    exp_dir = Path(exp_dir)
    runs = load_runs(exp_dir)
    summary = summarise(runs, metric, target)
    name = next(iter(runs.values()))[0]["experiment"]
    suffix = "one seed" if len(next(iter(runs.values()))) == 1 else "mean ± sample std"
    filename_suffix = "" if metric == "test_accuracy" else "_macro_f1"
    plot_curves(
        summary,
        f"{name}: {metric.replace('_', ' ')} vs labels ({suffix})",
        exp_dir / f"curves{filename_suffix}.png",
    )
    out = exp_dir / f"summary{filename_suffix}.md"
    out.write_text(render_markdown(exp_dir, summary, runs))
    return out
