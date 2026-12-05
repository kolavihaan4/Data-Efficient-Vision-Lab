"""Run the frozen V2 class-mix follow-up. See docs/CLASS_MIX_FOLLOWUP.md."""

import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

from vision_lab.geographic import load_geographic_pool


def features(images):
    # Pool in batches to keep the full decoded dataset out of float memory.
    batches = []
    for start in range(0, len(images), 128):
        batch = images[start : start + 128].reshape(-1, 3, 4, 16, 4, 16)
        means = batch.mean(axis=(3, 5))
        deviations = batch.std(axis=(3, 5))
        batches.append(np.concatenate((means, deviations), axis=1).reshape(len(batch), -1))
    return np.concatenate(batches) / 255


def evaluate(method, seed, initial, x, y, test_x, test_y):
    rng = np.random.default_rng(seed)
    selected = initial.copy()
    while True:
        model = LogisticRegression(C=1, max_iter=1000).fit(x[selected], y[selected])
        if len(selected) == 500:
            correct = test_y[model.predict(test_x) == test_y]
            return np.bincount(correct, minlength=10)
        candidates = np.setdiff1d(np.arange(len(x)), selected)
        if method == "random":
            added = rng.choice(candidates, 100, replace=False)
        else:
            scores = np.sort(model.predict_proba(x[candidates]), axis=1)
            added = candidates[np.argsort(scores[:, -1] - scores[:, -2], kind="stable")[:100]]
        selected = np.concatenate((selected, added))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audits = json.loads(Path("results/geographic/split_audits.json").read_text())
    pool, audit = load_geographic_pool(args.data_dir, 3)
    if audit["manifest_sha256"] != audits[0]["manifest_sha256"]:
        raise ValueError("Manifest must match the original V2 study")
    x, test_x = features(pool.x_pool), features(pool.x_test)
    counts = np.asarray(audit["test_per_class"])
    weights = np.asarray([audits[i]["test_per_class"] for i in (0, 2)])
    weights = weights / weights.sum(axis=1, keepdims=True)
    records = []
    for seed in range(5):
        # Separate random streams for the shared starting set and random acquisition.
        initial = np.random.default_rng([seed, 100]).choice(len(x), 100, replace=False)
        random, margin = (
            evaluate(method, seed, initial, x, pool.y_pool_true, test_x, pool.y_test)
            for method in ("random", "margin")
        )
        gaps = 100 * (weights @ ((margin - random) / counts))
        records.append(
            dict(
                seed=seed,
                random_correct=random.tolist(),
                margin_correct=margin.tolist(),
                fold0_weighted_gain_pp=gaps[0],
                fold2_weighted_gain_pp=gaps[1],
                difference_pp=gaps[0] - gaps[1],
            )
        )
    result = dict(
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        split=audit,
        classes=list(pool.class_names),
        seeds=records,
        mean_difference_pp=float(np.mean([row["difference_pp"] for row in records])),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
