# Geographic holdout: v2 experiment protocol

**Status:** Protocol committed before any geographic-holdout model runs.
The published v1 used an image-level split. Here we ask whether the observed
margin-sampling advantage survives when a new model is tested on geographically
separated images, and whether it can reach a fixed accuracy with fewer labels.

## Data and split

Use the same EuroSAT RGB inputs and class names as v1. Obtain coordinates from
the matching GeoTIFFs in the [authors' EuroSAT-MS archive](https://doi.org/10.5281/zenodo.7711810),
not from JPEG names or row order. Verify the publisher checksum and require an
exact class-and-filename match across the two RGB/MS editions. Work in EPSG:3035
meters, with one position per tile center. Publish provenance and hashes, not
source imagery. Coordinate metadata remains local while its redistribution terms
and necessity are assessed.

- Place centers into a fixed 100 km square grid anchored at (0, 0) in EPSG:3035.
  Assign each cell to one of five fold IDs using the first eight bytes of SHA-256
  of the ASCII string `eurosat-geo-v1:{east_cell}:{north_cell}`, interpreted as an
  unsigned big-endian integer modulo five.
- Run prespecified folds 0, 1 and 2. Hold out every image in the selected cells.
  Remove all other images whose centers are at most 25 km from any held-out
  center. Use the remainder as the acquisition/training pool.
- Remove pool images with an exact decoded RGB match to any held-out image,
  including distant duplicates. Require all ten classes in both sets after
  filtering; fail rather than silently choose another fold. Record counts,
  minimum center distance, and manifest/pool/test hashes for each fold.
- A held-out cell is never used for training, label acquisition, validation,
  checkpoint selection or tuning in its own fold. Freeze the configuration and
  split audits before running. No selecting settings based on fold outcomes.

## Comparison and outputs

Compare uniform random acquisition with margin sampling at budgets of 100,
200, 300, 400 and 500 labels. Run five paired seeds (0–4) per fold, with the same
initial random labels for both methods per fold and seed. The first 100 labels
count toward the budget. Use the v1 small CNN, fresh at each round, and the
v1 longer-training settings (6 epochs, minimum 300 steps, batch 32, learning rate
0.001, weight decay 0.0005). Do not use pretrained models, class-aware sampling of
initial labels, pool thinning, or label noise.

- **Primary endpoint:** first observed budget at or above **70% accuracy**.
  Pick this target from the scale of existing v1 findings, before v2 outcomes.
  Record a miss as “not reached by 500,” not as a crossing at 500 or an
  extrapolated label count. Report paired crossings and misses, and label
  savings only for pairs in which both methods cross (with that denominator).
- **Secondary:** accuracy and macro F1 at each budget and margin-minus-random
  differences per seed and fold. Show a learning curve and paired results by
  fold; do not treat the 15 fold/seed pairs as 15 independent geographic samples.
  If a method improves accuracy but not the threshold outcome, say so.

The geographic test is not a new external dataset: the original v1 project had
access to EuroSAT, and cells often share a broader region, imagery source, or
collection period. Grid assignment and a center buffer are not a guarantee of
statistical independence or of transfer outside Europe. No claims about
operational labeling cost follow from this benchmark alone.

## Reproduce the split audit

From the repository root, install optional geospatial dependencies with
`python -m pip install -e '.[geographic]'`. Keep both archives and the CSV under
the ignored data directory. The manifest tool verifies the published MS checksum.

```bash
mkdir -p data/geographic
# Download EuroSAT_MS.zip from the authors' archive above into data/geographic.
# The v1 loader downloads and extracts the RGB JPEGs under data/eurosat/2750.
python -c 'from vision_lab.data import load_eurosat; load_eurosat("data")'
python scripts/build_geographic_manifest.py \
  --archive data/geographic/EuroSAT_MS.zip \
  --rgb-root data/eurosat/2750 --output data/geographic/manifest.csv
mkdir -p .check
python scripts/check_geographic_split.py --data-dir data > .check/geographic_audits.json
python scripts/run_geographic.py --fold 0 --out .check/geographic
# Repeat for folds 1 and 2 after all audits pass.
```

The geographic runner writes to a separate results directory. The v1 training
source and published result checks are unchanged.
