# V2 follow-up protocol: does test-set class mix explain the smaller gain?

Folds 0–2 and their CNN outcomes are already known. Fold 3 is selected by
index before evaluating the new model. The prediction is directional:
with the same held-out predictions, weighting classes like fold 0 should
yield a larger margin-minus-random accuracy gain than weighting them like
fold 2. The original difference was about 3.85 percentage points.

Use the original EuroSAT manifest, 100 km cell assignment, 25 km buffer
and decoded-image duplicate exclusion. Use fold 3 throughout. Fit a small
CPU probe: multinomial logistic regression (C=1, max_iter=1000) on 4-by-4
grid means and standard deviations of each RGB channel, scaled to [0,1].
Use five paired seeds (0–4), random shared initial sets of 100 labels, and
100-label random or smallest-margin acquisitions until 500. Refitter sees
only the current labels. Hold the seed-specific predictions fixed at 500.
Save both methods' class-correct counts and the denominators. Compute
per-class recall gains, then their weighted sum under the two published
class distributions. Report all seeds and their mean. A positive mean
supports the predicted direction for this probe; zero or negative does
not. Compare magnitude descriptively with the CNN difference. No tuning,
seed replacement, or selection of another fold based on results.

The class-mix intervention isolates the arithmetic effect of weighting
the same predictions. Model and training differences prevent causal
attribution to the original CNN. Fold 3 can overlap earlier training pools
and is not an external dataset.
