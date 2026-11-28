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
| `balanced` | Compare five strategies at matched budgets | Five matched seeds per strategy |
| `imbalanced` / `noisy` | Stress-test labeling conditions | Evaluate separately from the baseline |

```text
results/<experiment>/<strategy>/seed<k>.json  raw run record
results/<experiment>/summary.md               generated comparison
results/<experiment>/curves.png               generated learning curves
```

Regenerate a report with `vision-lab report results/<experiment>`. Quote any result
with its experiment, number of seeds, and label budget. The [recorded runtime and
archive hashes](environment.json) describe the checked-in runs, not requirements
for every installation. Do not track the dataset,
weights, environment folders, or local logs in Git.
