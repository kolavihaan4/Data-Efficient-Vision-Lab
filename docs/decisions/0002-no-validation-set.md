# 2. No validation set, fixed training budget

Status: accepted, 2026-11-10

## Context

Standard practice tunes training length on a validation set. Some active-learning studies
do this with a validation set of thousands of labelled images while claiming to study the
100-label regime.

## Decision

No validation set and no early stopping. Every round trains for
`max(min_steps, epochs * batches_per_epoch)` optimizer steps with a one-cycle learning
rate. The hyperparameters are fixed in the experiment file and are the same for every
strategy.

## Why

If you really have 100 labels, you do not have 1,000 more to validate on. A result that
depends on a large hidden validation set overstates what a practitioner would get.

## Cost

The model is probably not at its best possible accuracy at any budget. That is acceptable:
the claim is about the gap between strategies under identical training, not about absolute
accuracy.
