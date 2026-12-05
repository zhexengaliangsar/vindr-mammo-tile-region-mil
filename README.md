# Tile and region bags for breast-level BI-RADS assessment on VinDr-Mammo

Research code for the accompanying VinDr-Mammo study.

## Files

- `01_download_convert_vindr_mammo.ipynb`: downloads and converts the PhysioNet DICOM archive.
- `vindr_worker.py`: DICOM-to-PNG conversion functions.
- `02_train_evaluate_tile_region_mil.ipynb`: data audit, model analysis and sensitivity analyses.
- `scripts/`: duplicate-aware retraining, benchmarking and aggregate analysis.
- `paper_figures/`: figure scripts, aggregate data and publication figures.

## Requirements and data

Use Python 3.12, PyTorch/torchvision for your CUDA version, and the packages in `requirements.txt`. A CUDA-capable NVIDIA GPU is required for the full analysis; CPU mode is available but slow.

VinDr-Mammo v1.0.0 is available to credentialed users through PhysioNet under its license and data use agreement: <https://physionet.org/content/vindr-mammo/1.0.0/> (doi:10.13026/br2v-7517). The DICOM archive is about 50.7 GB; reserve at least 60 GB for the archive and converted PNGs. Set `PHYSIONET_USER` and `PHYSIONET_PASS`, run the preprocessing notebook, then run the analysis notebook from the repository root.

The analysis notebook defaults to `RUN_MODE = "FULL"`, which evaluates the locked official test split. Set `RUN_MODE = "PILOT"` for an exploratory run. Outputs and caches are written under `outputs/`.

Do not commit the dataset, credentials, result archives, identifiers, row-level predictions, feature caches, checkpoints or mammogram review sheets. These files are not part of this repository.

## Citation

Cite the associated article when publication details are available and cite the dataset:

> Nguyen HT, Nguyen HQ, Pham HH, et al. VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. *Scientific Data*. 2023;10:277. doi:10.1038/s41597-023-02100-7.

## Code license

No code reuse license has been assigned. Public visibility does not grant permission to reuse or redistribute this code.
