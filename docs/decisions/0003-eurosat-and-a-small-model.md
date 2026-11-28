# 3. EuroSAT and a small CNN

Status: accepted, 2026-11-10

## Context

A full sweep retrains a model 20 times per run, for five strategies, five seeds and
three conditions: 1,500 trainings in all. A smaller quickcheck is provided for
checking the pipeline on one machine before attempting the full sweep.

## Decision

- Dataset: EuroSAT RGB, 27,000 images of 64x64 pixels in 10 classes.
- Model: a 3-block residual CNN with a stride-2 stem, about 0.3M parameters, trained from
  scratch. No pretrained weights.

## Why

- EuroSAT is small enough to hold in memory as one array, real enough that classes are
  confusable (crop types, residential versus industrial).
- No pretrained backbone, because pretrained features change the question. A separate
  experiment can measure whether pretrained features change the relative performance
  of the sampling strategies.

## Cost

Conclusions are limited to this dataset, split, training protocol and small
from-scratch model. A stratified tile-level split is not a geographic holdout.
