# Changelog

## Geographic holdout (V2)

- Added a reproducible, 25 km-buffered geographic holdout on three EuroSAT folds.
- Published all 30 random and margin runs, split audits, learning curves, a chart of all 15 paired threshold outcomes, and the research draft.
- Tested land-cover class weighting on a fourth split with a separate classifier. Published per-class counts and an offline verification command.
- Added a GitHub CI check for the saved geographic results that does not retrain models.

## Unreleased

- Added a real-data pilot and clearer separation between software verification and benchmark claims.
- Added a browser-based result viewer and an optional Google Colab workflow.
- Added repository checks for the experiment pipeline and clarified reproducibility limits.

## 0.1.0 (2026-11-10)

- Initial EuroSAT active-learning pipeline with a small residual CNN, five selection
  strategies, resumable per-seed records, and generated learning curves.
