# Data-Efficient Vision Lab

[![CI](https://github.com/kolavihaan4/Data-Efficient-Vision-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/kolavihaan4/Data-Efficient-Vision-Lab/actions/workflows/ci.yml)

**Can a model reach the same accuracy with fewer labeled satellite images if it chooses which images to label next?**

This lab measures how the choice of training images affects accuracy and macro F1
as the labeling budget grows. V1 compares five selection methods on EuroSAT. V2
tests the two main contenders on geographically separated images.

## Results

### V2: Does margin sampling still help on new locations?

On three geographic folds of EuroSAT, the closest training and test tile centers
were more than **25 km** apart. Five seeds per fold gave **15 matched pairs**
(30 runs) comparing random selection with margin sampling, which picks images
where the model's top two guesses are closest.

| Result | Random | Margin |
| --- | ---: | ---: |
| Reached 70% accuracy by 500 labels | 2/15 | 8/15 |
| Mean test accuracy at 500 labels | 66.71% | 69.06% |
| Mean macro F1 at 500 labels | 63.05% | 66.20% |

Margin beat random on final accuracy in 13 of 15 matched pairs, but the average
gain varied by fold (+3.99, +2.91, and +0.14 percentage points). **This does not
establish label savings:** in the only pair where both methods crossed 70%, both
did so at 400 labels. The folds are from the same dataset, not independent studies.

![V2 accuracy across label budgets on three geographic EuroSAT folds, with individual seeds and a 70 percent target](results/geographic/accuracy.png)

[All 15 paired outcomes](results/geographic/summary.md#paired-runs) ·
[Frozen protocol and reproduction steps](docs/GEOGRAPHIC_HOLDOUT.md) ·
[Research draft (not peer reviewed)](docs/GEOGRAPHIC_PAPER_DRAFT.md)

A follow-up used a separate logistic-regression classifier on a fourth geographic
split. With predictions held fixed, changing the land-cover class weights from
fold 2's mix to fold 0's narrowed random sampling's average lead from **7.02
to 0.32 percentage points**. The 6.70-point swing shows how the same predictions
can yield different comparisons. The cause of the original CNN's smaller gain
on fold 2 remains open. [Follow-up results](docs/GEOGRAPHIC_PAPER_DRAFT.md#v2-follow-up-could-the-mix-of-land-cover-classes-explain-fold-2)

### V1: Five strategies, five seeds, up to 300 labels

The [short EuroSAT benchmark](results/short_benchmark/summary.md) completed 25
matched runs. At **300 labels**, margin sampling averaged **62.22%** accuracy,
compared with **59.47%** for random selection. At **200 labels**, margin's
mean macro F1 was **56.09%**, meeting the random baseline's **55.75%** at 300.
That is an observed threshold crossing at one of the tested budgets, not a
general 33% savings guarantee. Margin needed 300 labels to match random's accuracy.

![Mean EuroSAT accuracy versus labeled images for five strategies; shaded bands are one standard deviation over five seeds](results/short_benchmark/curves.png)

[Macro F1 graph](results/short_benchmark/curves_macro_f1.png) ·
[Accuracy report](results/short_benchmark/summary.md) ·
[Macro F1 report](results/short_benchmark/summary_macro_f1.md)

### Does the result hold with longer training?

We repeated all 25 matched runs, changing only the minimum training updates
per round from 60 to 300. At **300 labels**, margin averaged **74.94%**
accuracy versus **71.83%** for random. Margin scored higher than random on
accuracy and macro F1 at 300 labels in all five matched seeds in both settings.
But in the longer run it did **not** reach either random-baseline target at
200 labels. The apparent macro F1 label saving did not hold when we changed
the training budget.

![EuroSAT accuracy versus labeled images for five strategies with at least 300 training updates per round](results/compute_sensitivity/curves.png)

[Longer-training macro F1 graph](results/compute_sensitivity/curves_macro_f1.png) ·
[Accuracy report](results/compute_sensitivity/summary.md) ·
[Macro F1 report](results/compute_sensitivity/summary_macro_f1.md)

The bands show variability across seeds on the **same** split, not confidence
intervals. The [pilot](results/pilot/summary.md) and
[quickcheck](results/quickcheck/summary.md) each use a single seed and verify
the real-data path. The full 2,000-label study is a separate configuration and has not been run.

See the [results index](results/) for the underlying run records.
Verify the checked-in runs without downloading EuroSAT or retraining:

```bash
python3 scripts/verify_release.py --experiment pilot --experiment quickcheck --experiment short_benchmark --experiment compute_sensitivity
python3 scripts/report_geographic.py --runs results/geographic \
  --audits results/geographic/split_audits.json --verify-only
python scripts/verify_class_mix.py
```

Explore the V1 runs in the browser:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open <http://localhost:8000>. The viewer starts with the verified longer-training results. To compare your own runs, import the CLI's
`seed*.json` result files. Imports stay in the browser.

## Run it yourself

Python 3.12 is recommended. On a Mac, `scripts/check_mac.command` installs dependencies,
runs lint and tests, and checks training and reporting on generated images. Add
`--quickcheck` to exercise the real EuroSAT path, too.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[dev]'
ruff check .
python -m pytest -q

# Synthetic pipeline check; not a EuroSAT result.
vision-lab run experiments/smoke.toml --device cpu --out .check/manual
vision-lab report .check/manual/smoke

# Real EuroSAT, three strategies, one seed, 100–300 labels.
vision-lab run experiments/pilot.toml
vision-lab report results/pilot
```

Without uv, use `python3.12 -m venv .venv`, activate it, and use
`python -m pip install -e '.[dev]'`. The default device is auto-selected. Use
`--device cpu`, `--device cuda`, or `--device mps` where available. EuroSAT downloads
once through torchvision (about 90 MB compressed) and is not included in this repository.

### Full benchmark

```bash
vision-lab run experiments/balanced.toml      # 5 strategies × 5 seeds
vision-lab report results/balanced
```

For a shorter first pass, use `experiments/quickcheck.toml` or supply `--seeds 0`
to run one seed of the full configuration. An experiment saves each completed
strategy/seed pair and can resume from those files. Use a new output directory
when changing the protocol or moving between computers.

### Reproduce V2 geographic holdout

Follow the [V2 protocol](docs/GEOGRAPHIC_HOLDOUT.md#reproduce-the-split-audit) to
build the geographic manifest from the separate EuroSAT-MS archive, audit the
splits, and run folds 0–2. The imagery and tile coordinates are not included in
the repository. To regenerate both V2 CNN figures and the results table from the saved records,
run the geographic verification command above without `--verify-only` after installing
the project. The files appear under `.check/geographic_report/` by default.

### Google Colab (optional CUDA runtime)

The [Colab notebook](notebooks/run_on_colab.ipynb) uses the V1 CLI. From the
repository root, run:

```bash
python3 scripts/make_colab_bundle.py data-efficient-vision-lab-colab.zip
```

Open [Google Colab](https://colab.research.google.com/) in Chrome. Upload the
notebook, choose a GPU under **Runtime → Change runtime type**, and upload the
source ZIP when the notebook prompts for it. The ZIP contains source and experiment
settings only. Free GPUs and runtime duration are [not guaranteed](https://research.google.com/colaboratory/faq.html).
Download completed run records before disconnecting.

## How the V1 comparison works

```mermaid
flowchart LR
    A[EuroSAT RGB] --> B[Stratified pool and test split]
    B --> C[Shared starting labels per seed]
    B --> H[Held-out test tiles]
    C --> D[Train a fresh CNN]
    D --> E[Choose a batch from the remaining pool]
    E --> F[Reveal labels and increase the budget]
    F --> D
    D --> G[Score accuracy and macro F1]
    H --> G
    G --> I[Per-seed JSON, reports, viewer]
```

1. Split EuroSAT into an unlabeled pool and a held-out test set. Each strategy starts
   from the same 100 labeled images within each seed.
2. Train the same small residual CNN from scratch at every budget. The model is
   seeded identically for all strategies in a given round and seed.
3. Choose the next 100 images from the pool, reveal only their labels, and repeat.
   The held-out test set is scored but never used to choose images or tune the run.
4. Compare learning curves over matched budgets and seeds. Macro F1 weights each
   class equally, which makes it useful when some classes are rare.

| Strategy | What it picks |
| --- | --- |
| Random | A random batch. This is the baseline. |
| Least confidence | Images with the lowest top prediction score. |
| Margin | Images whose top two predictions are closest. |
| Entropy | Images with uncertainty spread over multiple classes. |
| K-center | Images far from those already selected, using the model’s features. |

The main `balanced` configuration uses the **unmodified** EuroSAT pool; it
does not equalize class frequencies. Separate `imbalanced` and `noisy` settings
test a long-tailed pool and simulated annotator mistakes. They do not replace the baseline.

## What this does not prove

- V1 holds out random tiles by class; nearby tiles may be correlated. V2 tests
  spatially separated tiles on three EuroSAT folds, but does not establish
  transfer to other datasets or regions outside the study.
- A single seed can confirm the pipeline runs but cannot establish an advantage.
  Variability across seeds is not a confidence interval, and a difference is not
  automatically statistically significant.
- One dataset, a small CNN, and simulated labeling do not capture real annotation cost
  or guarantee the results will carry over to another model or task.
- Device and library differences can affect reproducibility. Compare strategies
  using the same protocol and runtime.

## Repository map

- [Architecture and decisions](docs/ARCHITECTURE.md): pipeline and reproducibility.
- [Related work](docs/RELATED_WORK.md): how comparable projects run and report their experiments.
- [Experiments](experiments/): TOML settings for each experiment.
- [Source](src/vision_lab/), [tests](tests/), and [CI](.github/workflows/): install,
  run, and validate the project.
- [Results](results/) and [viewer](site/): evidence and visualization.

## Sources and license

The RGB edition of [EuroSAT](https://github.com/phelber/EuroSAT) contains 27,000
Sentinel-2 images across 10 classes. See the [EuroSAT paper](https://arxiv.org/abs/1709.00029)
and [torchvision dataset docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html).
The [author archive](https://doi.org/10.5281/zenodo.7711810) lists MIT with
[Copernicus Sentinel terms](https://ewds.climate.copernicus.eu/licences/ec-sentinel)
for the imagery. If using EuroSAT in your research, cite
[Helber et al., 2019](https://doi.org/10.1109/JSTARS.2019.2918242) and
[Helber et al., IGARSS 2018](https://doi.org/10.1109/IGARSS.2018.8519248).
The k-center strategy follows [Sener and Savarese, ICLR 2018](https://arxiv.org/abs/1708.00489).

The project code in current and future versions is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). It permits noncommercial
use, including learning and research, and includes specific permissions for
educational institutions, public research organizations, and other covered
organizations. Commercial use outside those permissions requires a separate
license. This change does not revoke MIT permissions already granted on
earlier versions. EuroSAT retains its separate terms, and dataset imagery
is not redistributed here.
