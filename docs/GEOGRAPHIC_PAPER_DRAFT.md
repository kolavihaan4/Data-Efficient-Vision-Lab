# Does margin sampling still help on geographically held-out EuroSAT images?

*Data-Efficient Vision Lab v2 · Research draft for review · November 2026, revised December 2026*

## Abstract

Image-level splits can place neighboring satellite tiles in both training and
test data. We compared margin-based acquisition and uniform random
acquisition using three buffered geographic partitions of EuroSAT, five
paired seeds per partition, and budgets of 100–500 labels. The primary
endpoint was the first observed budget at which holdout accuracy reached
70%. Margin sampling reached 70% in 8 of 15 runs, versus 2 of 15 for
random sampling. In seven pairs only margin reached the target; in one
only random did. Both methods reached it in just one pair, at the same
budget of 400 labels. These results favor margin on target attainment
within the tested budget, but do not establish how many labels it saves.
In a follow-up with a separate logistic-regression model on a fourth partition,
changing the land-cover class weights while holding predictions fixed narrowed
random sampling’s mean lead from 7.02 to 0.32 percentage points.

## Question and motivation

If a classifier must work in places it did not train on, does labeling the
images it is least certain about save labels? In the project's earlier
image-split benchmark, margin sampling scored 74.94% versus 71.83% for
random at 300 labels under the longer training schedule, but it did not
robustly save labels. Here, the stronger test is to withhold spatial blocks
and check a threshold picked before the new runs. This is a follow-up within
one dataset, not a new claim that active learning on satellite imagery or
spatial validation has never been done.

## Methods

We used the EuroSAT RGB tiles and matched their class and filename stems to
metadata from the checksum-verified authors' multispectral archive. All
27,000 RGB tiles matched one-to-one. Centers were projected to EPSG:3035.
A fixed hash assigned 100 km grid cells to five possible folds; folds 0–2
were selected in advance. Each held-out cell was excluded from acquisition
and training in its own fold. We also excluded candidates within 25 km
(projected center distance) of any test tile and checked for exact decoded
RGB duplicates across the partition. All ten classes remained in both sets.

| Fold | Acquisition pool | Held-out test | Min. projected gap |
| --- | ---: | ---: | ---: |
| 0 | 18,334 | 5,297 | 25.005 km |
| 1 | 18,084 | 5,130 | 25.010 km |
| 2 | 18,325 | 5,228 | 25.007 km |

Both methods began with the same 100 labels within each fold and seed.
Uniform random sampled from the remaining pool. Margin sampling selected
images with the smallest gap between the model's top two predicted class
probabilities. Models were freshly trained at each budget using the same
small CNN and fixed optimizer schedule. Five paired seeds per fold gave 30
runs in total. We evaluated accuracy and macro F1 at 100, 200, 300, 400 and
500 labels. A run below 70% at every evaluated budget counts as not reaching
the target; no interpolation or extrapolation is used.

## Results

At least one method reached 70% in 9 of 15 paired runs. Margin alone reached
it in seven pairs and random alone in one. Both reached the target together
in one pair (400 labels); neither reached it in six. Margin reached the target
in at least two seeds in every fold; random reached it only in fold 2.

At 500 labels, margin's mean accuracy exceeded random's by 3.99, 2.91,
and 0.14 percentage points for folds 0, 1, and 2, respectively. Its
corresponding macro F1 advantages were 4.34, 3.83, and 1.26 points. Margin
had higher final accuracy in 13 of 15 paired runs, but random led in
two seeds in fold 2. The direction of the mean comparison at 500 labels
was the same in all three folds, but the size of the gain varied.

The label-saving question and the accuracy question have different
answers. Margin reached the target more often by 500, and often improved
accuracy at a fixed budget. In the only pair where both crossed, there was
no observed label saving. We did not assign a label count to the runs that
missed; doing so would imply a result the experiment never measured.

![Per-fold accuracy by label budget](../results/geographic/accuracy.png)

*Figure 1. Thin lines show individual seeds; bold lines show the mean of
five seeds for the corresponding method on each fold. The dotted line
marks the prespecified 70% accuracy threshold. The seed lines are not
confidence intervals.*

![First budget reaching 70% accuracy for random and margin sampling in all 15 fold and seed pairs](../results/geographic/paired_thresholds.png)

*Figure 2. Each row compares methods starting from the same labeled images.
Numbers give the first observed crossing. “Not reached” means accuracy stayed
below 70% at all five tested budgets. Exact values are also available in the
[paired results table](../results/geographic/summary.md#paired-runs).*

## V2 follow-up: could the mix of land-cover classes explain fold 2?

One explanation is that margin sampling helps certain classes more, and fold 2
contains fewer of those classes. The saved CNN runs include class counts and
overall accuracy, but do not retain the predictions needed to measure each
class's contribution directly.

We can still check a simple version of this explanation against the original
results. Suppose the five-seed mean gain within each class were the same on
folds 0 and 2 and were zero or positive for every class. Each class's share
on fold 2 is at least 0.4095 times its share on fold 0. Since overall accuracy
is a class-share-weighted average of class recalls, fold 2's gain would then
have to be at least 0.4095 × 3.987 = **1.63 percentage points**. The observed
gain was **0.14 points**. Class mix alone with stable, nonnegative class gains
cannot reproduce these two measured means. Negative gains for some classes,
changes in within-class performance, and run-to-run variation remain possible.
This is an arithmetic check on observed means, not a population-level test.

Before running fold 3, we [recorded a directional prediction](CLASS_MIX_FOLLOWUP.md):
weighting the same predictions to match fold 0's class mix would give a larger
margin-minus-random accuracy gain than matching fold 2's mix. We used a separate
logistic-regression classifier with local RGB means and standard deviations.
Its test set contained 4,365 tiles across all ten classes. The closest training
and test tile centers were more than 25 km apart. We kept each method’s predictions
fixed and calculated accuracy twice from its per-class correct counts.

| Paired seed | Gain with fold 0 weights (pp) | Gain with fold 2 weights (pp) | Difference (pp) |
| --- | ---: | ---: | ---: |
| 0 | -2.47 | -0.90 | -1.58 |
| 1 | +0.51 | -6.17 | +6.67 |
| 2 | -5.20 | -13.90 | +8.69 |
| 3 | +0.71 | -8.47 | +9.18 |
| 4 | +4.85 | -5.66 | +10.51 |
| **Mean** | **-0.32** | **-7.02** | **+6.70** |

Four of five seeds followed the predicted direction. On average the class mix
changed the measured advantage by **6.70 percentage points**. Random sampling
had higher mean accuracy under both weightings. The positive difference means
margin did less poorly under fold 0 weights. It shows that class mix can shift
the comparison even with identical predictions across the two weightings.
The probe uses a different model, so its 6.70-point change cannot be assigned
as the cause of the original CNN's 3.85-point difference. These five paired
seeds describe one geographic test split.

[Per-class counts and run records](../results/geographic/class_mix_fold3.json).
To reproduce after building the original manifest, run
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_class_mix.py --data-dir data --out .check/class_mix_fold3.json`
from the repository root with the package installed.

## Limits and next experiment

The primary CNN comparison uses three partitions of the same dataset. The
fourth partition in the class-mix follow-up also comes from EuroSAT. Training pools can overlap
across folds, and patches may share acquisition conditions or regional
patterns beyond 25 km. The distance is measured in a map projection,
not an exact geodesic. We did not isolate the numeric effect of geography
relative to v1: the split composition and budgets also differ. The capped,
discrete label budgets cannot establish what happens above 500 labels or
between measurement points. The result does not establish annotation-time
savings or transfer outside the sampled European data. Fold 2 showed the
smallest final accuracy gain (+0.14 percentage points).
The follow-up isolates one possible contribution in a separate model.
A future experiment could test a separate dataset or fully held-out country, with a new
protocol specified before evaluation.

## Reproducibility and contributions

See the frozen [protocol and commands](GEOGRAPHIC_HOLDOUT.md) and the
[complete per-fold and paired results](../results/geographic/summary.md).
I directed the original V2 geographic study and did most of the testing and
experiment runs for folds 0–2. I used AI assistance for parts of the code,
some experimental work, and drafting the report. After those runs, I asked
why the results varied across folds. An AI assistant designed, ran, and
verified the separate fold 3 class-mix experiment.

The repository includes code and derived statistics. The original imagery and
tile locations are excluded. This is a draft for my review and has not been
submitted or peer reviewed.

## References

- Helber et al., [EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://arxiv.org/abs/1709.00029), and the [authors' data archive](https://doi.org/10.5281/zenodo.7711810).
- Roberts et al., [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881), 2017.
- [AutoCoast: Active Learning for Satellite Imagery](https://github.com/autocoast/active-learning-satellite-imagery), a related project that includes EuroSAT.
