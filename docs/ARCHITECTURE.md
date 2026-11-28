# Architecture

The experiment runs in one Python process. TOML specifies the dataset, label budgets,
strategies, seeds and training schedule. Every completed strategy/seed pair produces one
JSON file. A separate reporter and browser viewer read those results without training
a model.

```mermaid
flowchart TD
    cfg["Experiment TOML"] --> runner["Experiment loop"]
    images["EuroSAT RGB or synthetic images"] --> split["Stratified tile-level split"]
    split --> pool["Labeling pool"]
    split --> test["Clean held-out test set"]
    runner --> start["Sample the initial label set"]
    pool --> start
    start --> train["Train a fresh CNN on acquired labels"]
    train --> eval["Record held-out accuracy and macro F1"]
    test --> eval
    train --> score["Score unlabeled tiles"]
    pool --> score
    score --> query["Choose next batch"]
    query --> oracle["Reveal labels for that batch"]
    oracle --> train
    eval --> json["Run JSON"]
    json --> report["Markdown summary and PNG curves"]
    json --> viewer["Static browser results viewer"]
```

The loop stops after the final budget. At earlier rounds, random selection skips model
inference on the unlabeled pool. Other strategies use model probabilities or embeddings,
never the true labels of images they haven't queried.

## Boundaries

| Module | Responsibility |
|---|---|
| `config.py` | Parse and validate experiment TOML. |
| `data.py` | Make the pool and a held-out test split. Apply imbalance and simulated labeling noise to the pool only. |
| `model.py` and `trainer.py` | Define the CNN and train or predict with PyTorch. |
| `strategies.py` | Pick indices from the pool using NumPy input arrays and a random generator. |
| `loop.py` | Run the comparison and write evidence. |
| `analysis.py` | Read result JSON and aggregate metrics; no PyTorch dependency at import time. |
| `site/` | Inspect results in a browser; it does not train, call an API, or upload images. |

## Comparisons and reproducibility

- Within each experiment, all strategies see the same pool, simulated annotator and
  clean test tiles. For a given run seed they also get the same starting labels.
- A fresh model starts each round, with its seed derived from the run seed and round.
  All strategies receive the same budget and fixed training schedule.
- The test set is never used for training, early stopping or image selection. Do not
  tune configs after looking at their test curves and then treat the same curves as
  independent validation.
- Run seeds change initial samples and training randomness, not the fixed pool/test
  split. They do not measure performance across datasets or geographic regions.
- A random tile-level split is not a geographic holdout. Nearby or visually similar
  areas may exist on both sides. No evaluation on a separate region is claimed.
- Seeds make the procedure repeatable, not bit-for-bit identical across devices,
  library versions or hardware. Report the run environment with your results.

| Seed | What it controls |
|---|---|
| `pool.split_seed` | Pool/test split and pool-side conditions; fixed for an experiment. |
| Run seed, stream 0 | Initial labeled images; shared across strategies. |
| Run seed, stream 1 | Per-run acquisition randomness and tie behavior. |
| `seed * 1000 + round` | Training randomness for that round; shared across strategies. |

## Evidence and checks

A run writes `results/<experiment>/<strategy>/seed<k>.json` with the config,
strategy/seed, class names, sample counts, environment, and one record per trained
budget: `n_labeled`, `test_accuracy`, `test_macro_f1`, `labeled_per_class`,
`labeled_wrong_fraction`, and elapsed train/query times. Writes are atomic per run;
an interrupted strategy/seed pair must rerun from its first round. Completed runs
can be reused only when their protocol matches. The protocol fingerprints the training
source, pool and test data, resolved configuration, label counts and backend. If an
old or incompatible result blocks resume, keep it as evidence and choose a new
`--out` directory.

A comparison is only complete when all intended strategies and seeds finished on a
common protocol. The reporter checks that each strategy has the same set of seeds.
The synthetic smoke run checks plumbing only; do not present its metrics as EuroSAT
evidence. The EuroSAT pilot and quickcheck each use one seed. They are separate
experiments with different training budgets, not strong evidence of label savings.

GitHub CI installs the project on Linux CPU with Python 3.11 and 3.12, runs lint and tests,
and exercises the installed CLI on generated images. It also runs the independent viewer
logic tests on Node 22. CI does not download EuroSAT or perform a benchmark. On a Mac,
run `scripts/check_mac.command` for a synthetic check or add `--quickcheck` to exercise
real data. The scripts write temporary evidence under `.check/` rather than into results
intended for publication.

### Decisions

1. [Retrain from scratch every round](decisions/0001-retrain-from-scratch-each-round.md)
2. [Use a fixed training budget](decisions/0002-no-validation-set.md)
3. [Use EuroSAT and a small CNN](decisions/0003-eurosat-and-a-small-model.md)
