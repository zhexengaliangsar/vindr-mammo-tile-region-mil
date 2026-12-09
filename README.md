# Tile and region bags for breast-level BI-RADS assessment on VinDr-Mammo

Research code for the accompanying VinDr-Mammo study: conversion of the PhysioNet DICOM release, the analysis notebook, the post hoc analysis scripts, and the scripts and aggregate data behind the article figures. The repository contains code and aggregate figure data only; it contains no images, annotation files, identifiers, row-level predictions or model weights.

## Repository structure

| Path | Content |
|---|---|
| `01_download_convert_vindr_mammo.ipynb` | Downloads the PhysioNet archive and converts every DICOM image to an 8-bit PNG at 0.15 mm per pixel |
| `vindr_worker.py` | DICOM-to-PNG conversion functions used by the conversion notebook (VOI LUT, padding mask, MONOCHROME1 inversion, area resampling) |
| `02_train_evaluate_tile_region_mil.ipynb` | Data audit and partitions, feature extraction with the frozen DINOv2 encoder, training, calibration, evaluation, localization and the post hoc sensitivity analyses (Section 12) |
| `scripts/retrain_dedup.py` | Duplicate-aware retraining of all heads from the cached features, with the primary contrast of the locked predictions and the effect of the duplicate purge |
| `scripts/benchmark_compute.py` | End-to-end compute benchmark of T_ABMIL and G_ABMIL (needs a CUDA GPU) |
| `scripts/analyses.py` | Post hoc analyses from saved predictions (calibration of all seeds, Figure 3 intervals, paired localization differences) |
| `scripts/build_fig3_data.py` | Aggregate data for Figure 3 |
| `paper_figures/code/` | Figure scripts: `build_figure_data.py` (data for Figures 2 and 4), `build_figure1.py`, `figure3.py`, `rebuild_public_figures.py` |
| `paper_figures/figure_data/` | Aggregate, identifier-free data for the figures |
| `LICENSE`, `CITATION.cff` | MIT License; citation metadata |
| `paper_figures/figures/` | Figures 1–4 of the article |

## Requirements

Python 3.12, PyTorch and torchvision for your CUDA version (https://pytorch.org), and the packages in `requirements.txt`. A CUDA-capable NVIDIA GPU is needed for the full analysis; CPU mode works but is slow.

## Data

VinDr-Mammo v1.0.0 is available to credentialed users through PhysioNet under its licence and data use agreement: <https://physionet.org/content/vindr-mammo/1.0.0/> (doi:10.13026/br2v-7517). The DICOM archive is about 50.7 GB; reserve at least 60 GB for the archive and the converted PNGs. Do not commit the dataset, credentials, result archives, identifiers, row-level predictions, feature caches or checkpoints.

## Reproducing the analysis

1. Set `PHYSIONET_USER` and `PHYSIONET_PASS` (and optionally `VINDR_WORK_DIR`) and run `01_download_convert_vindr_mammo.ipynb`.
2. Run `02_train_evaluate_tile_region_mil.ipynb` from the repository root. It defaults to `RUN_MODE = "FULL"`, which evaluates the official test split; `RUN_MODE = "PILOT"` uses training studies only. Outputs and caches are written under `outputs/`. The run folder holds the configuration, partitions, checkpoints, calibration, predictions and metrics used by the scripts below.
3. Post hoc scripts (usage and outputs are described at the top of each file):
   - `python scripts/retrain_dedup.py SHARDS_DIR RUN_DIR DUP_STUDY_PAIRS_CSV OUT_DIR`, with the feature shards and the near-identical study pairs written by the notebook (Section 12.6). Run it once with `--check-locked` (scores the locked checkpoints), once with `--reproduce` (original partitions; on the GPU of the locked run this reproduces the locked predictions) and once without options (duplicate-aware partitions; the results also give the change against the locked predictions);
   - `python scripts/benchmark_compute.py PNG_ROOT RUN_DIR HUB_DIR OUT_DIR`;
   - `python scripts/analyses.py RUN_DIR OUT_DIR`;
   - `python scripts/build_fig3_data.py RUN_DIR ANALYSES_OUT_DIR paper_figures/figure_data`.

The operating point stored with the locked run (`TARGET_SENS = 0.90`) is the notebook default. The 95% target reported in the article comes from the operating-point analysis in Section 12.1 of the notebook, which fits thresholds for 90% and 95% sensitivity on the calibration partition.

## Rebuilding the figures

The figures can be rebuilt from the aggregate data in this repository without access to the dataset:

```
python paper_figures/code/rebuild_public_figures.py
```

`paper_figures/code/build_figure_data.py` regenerates the data for Figures 2 and 4 from the predictions of a run (set `VINDR_RESULTS_DIR` to the run folder); the data for Figure 3 come from `scripts/build_fig3_data.py`.

## Citation

Citation metadata are in `CITATION.cff` (GitHub shows them under "Cite this repository"). Cite the associated article when publication details are available, and cite the dataset:

> Nguyen HT, Nguyen HQ, Pham HH, et al. VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. *Scientific Data*. 2023;10:277. doi:10.1038/s41597-023-02100-7.

## Licence

The code and the aggregate figure data are released under the MIT License (`LICENSE`). The licence does not cover the VinDr-Mammo dataset, which is available only from PhysioNet under its own licence and data use agreement.
