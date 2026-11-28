# 1. Retrain from scratch every round

Status: accepted, 2026-11-10

## Context

After each batch of new labels the model could either keep training from its current
weights (warm start) or be re-initialised and trained again on everything labelled so far.

## Decision

Re-initialise and retrain from scratch every round, with a model seed that depends only on
the run seed and the round number.

## Why

- A warm start can make the result depend on the order in which the model saw labels.
  That could mix "which images were chosen" with "in what order the model saw them".
- With the same seed per round for every strategy, two strategies with the same labels use matching
  training seeds. The tests check matching initial rounds. Exact numerical
  reproducibility across hardware is not assumed.

## Cost

Each full-sweep run trains 20 models instead of one. The EuroSAT quickcheck trains
three per strategy. A small model keeps the compute cost manageable.
