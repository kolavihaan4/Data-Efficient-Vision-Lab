# Experiment evidence

The app never uses placeholder metrics. Read the saved run records first and
distinguish generated-image smoke tests, the real-data pilot, and the full benchmark.

| Experiment | Purpose | Evidence bar |
| --- | --- | --- |
| `smoke` | Verify training and reporting on generated images | Software check only |
| `pilot` | Verify the real EuroSAT path cheaply (three strategies, one seed) | Exploratory only |
| `quickcheck` | Verify the original short training schedule | One seed; not a benchmark |
| [`short_benchmark`](short_benchmark/summary.md) | Compare five strategies at 100–300 labels with 60 minimum updates per round | 25 matched runs on one tile split |
| [`compute_sensitivity`](compute_sensitivity/summary.md) | Repeat the short benchmark with 300 minimum updates per round | 25 matched runs; same split, strategies and seeds |
| [`geographic`](geographic/summary.md) | Compare random and margin sampling on geographically separated tiles | 30 runs: 3 folds × 5 paired seeds × 2 methods; 100–500 labels |
| [Class-mix follow-up](geographic/class_mix_fold3.json) | Reweight fixed predictions using two land-cover class mixes | Fold 3, five paired seeds, separate logistic-regression model at 500 labels |
| `balanced` | Compare five strategies at matched budgets | Five matched seeds per strategy |
| `imbalanced` / `noisy` | Stress-test labeling conditions | Evaluate separately from the baseline |

```text
results/<experiment>/<strategy>/seed<k>.json  raw run record
results/<experiment>/summary.md               generated comparison
results/<experiment>/curves.png               generated learning curves
```

Regenerate a V1 report with `vision-lab report results/<experiment>`. For the
geographic CNN report, run the following from the repository root. The command
writes both figures and the paired results table to `.check/geographic_report/`.

```bash
python scripts/report_geographic.py --runs results/geographic --audits results/geographic/split_audits.json
```

Verify the class-mix calculations from the saved per-class counts with
`python scripts/verify_class_mix.py`. Each geographic CNN run records its
runtime under `protocol.backend`. The fold 3 result file records the NumPy and
scikit-learn versions for the logistic-regression follow-up. The separate
[environment record](environment.json) describes the November V1 CPU runs.

Quote results with the experiment, seed count, and label budget. Keep datasets,
weights, environment folders, and local logs out of Git.
