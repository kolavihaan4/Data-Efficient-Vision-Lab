# Related work and engineering choices

Vision Lab is a small, reproducible EuroSAT experiment, not the first application
of active learning to satellite imagery. The following references informed
design decisions; no code or experiment results were imported.

| Project | How it works | What we take from it |
| --- | --- | --- |
| [AutoCoast: Active Learning for Sentinel-2 Imagery](https://github.com/autocoast/active-learning-satellite-imagery#reproducing-the-paper) ([paper](https://doi.org/10.1109/JSTARS.2025.3597196)) | Tests EuroSAT classification and Dynamic World segmentation, configures sweeps with Hydra, repeats runs over ten seeds per setting, and publishes per-round data and figure notebooks. It warm-starts across rounds. | Release the full experiment settings and raw round-level evidence. Keep our small CNN, fixed retraining budget, and cold-start design explicit; the results are not a head-to-head comparison. |
| [TorchAL](https://github.com/PrateekMunjal/TorchAL#features-of-torchal) ([CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/html/Munjal_Towards_Robust_and_Reproducible_Active_Learning_Using_Neural_Networks_CVPR_2022_paper.html)) | Publishes labeled, unlabeled, and validation indices; varies starting-set seeds separately from training seeds; supports model checkpoints. | Verify that starting sets match across strategies. A future study can vary selection and optimizer seeds independently to isolate their effects. |
| [CDALBench](https://github.com/wernerth94/A-Cross-Domain-Benchmark-for-Active-Learning) ([NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/hash/72de9826cfe582e175520f404eaad473-Abstract-Datasets_and_Benchmarks_Track.html)) | Defines dataset and training settings in configuration, compares acquisitions across domains, and releases raw and aggregate results over repeated runs. | Keep machine-readable records and matched comparisons. Do not use the test set to select methods or tune the released benchmark. |
| [DAL Toolbox](https://github.com/dhuseljic/dal-toolbox#getting-started) | Separates selection, data, and model code and includes a runnable example that resets the model each round. | Keep each selection rule independently testable. A research toolbox is useful, but this lab does not need to adopt a large framework to reproduce one experiment. |

## Release priorities

1. **Keep evidence with the code.** Every completed strategy/seed pair writes a
   machine-readable record. Match the source and split fingerprints before
   comparing runs. Reports show exactly which budgets and repetitions ran.
2. **Make setup and failures straightforward.** Keep a quick synthetic check,
   a real-data test, a runnable CLI, and a result viewer that can load local JSON.
   Do not make CUDA or a paid service a requirement to check the repository.
3. **Make stronger scientific claims only after stronger tests.** Our stratified
   tile split fixes the test set across seeds. Variability therefore quantifies
   sensitivity to seed on that split, not uncertainty across locations. A
   future geographic holdout should keep regions separate throughout tuning
   and testing. See [Roberts et al. on spatially structured validation](https://doi.org/10.1111/ecog.02881).
4. **Scale only when there is a need.** Add distributed sweep tooling or model
   checkpoints only when timings show a bottleneck. The current unit of resume
   is a finished strategy/seed run, not an individual training step.
