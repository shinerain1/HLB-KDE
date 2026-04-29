# KDE_in_ML

This repository implements hierarchical learnable-bandwidth KDE for anomaly detection and OOD detection, with unified baselines and result export utilities.

## 1. What this project includes

1. Proposed KDE variants
- `single_layer`
- `shared_bandwidth`
- `rule_based`
- `cross_validated`
- `ours_no_reg`
- `ours`

2. Additional baseline methods
- `baseline_dfkde`
- `baseline_padim`
- `baseline_patchcore`

3. Tasks
- OOD detection: CIFAR-10 (ID) vs SVHN and TinyImageNet (OOD)
- Industrial anomaly detection: MVTec AD (image-level)

4. Outputs
- Metric CSV files
- Bandwidth/baseline detail logs
- Experiment setup files (`experiment_setup.json` and `experiment_setup.md`)

## 2. anomalib source

The local folder `anomalib-main` is downloaded from:

`https://github.com/open-edge-platform/anomalib`

Note: this project currently uses lightweight in-repo baseline implementations inspired by anomalib settings, instead of directly calling the full anomalib training engine.

## 3. Environment setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

Main entry:

```powershell
python main.py --config <path_to_config_json>
```

## 4. Core structure

```text
configs/                         # Experiment configs
src/kde_exp/
  data.py                        # Datasets and loaders
  features.py                    # Frozen backbone feature extraction
  projection.py                  # PCA projection
  kde.py                         # Hierarchical learnable-bandwidth KDE
  baselines.py                   # DFKDE/PaDiM/PatchCore-style baselines
  runner.py                      # End-to-end run logic
scripts/export_latex_tables.py   # Export LaTeX tables from CSV
paper/experiment_section_filled_template.tex
outputs/                         # Experiment outputs
```

## 5. How to run

1. OOD experiment

```powershell
python main.py --config configs/ood_cifar10.json
```

2. MVTec AD image-level experiment

Prepare data as:

```text
data/mvtec_ad/
  bottle/
  cable/
  capsule/
  ...
```

Then run:

```powershell
python main.py --config configs/mvtec_ad.json
```

3. Quick smoke run

```powershell
python main.py --config configs/ood_smoke.json --override-device cpu
```

4. One-shot run script

```powershell
scripts/run_all.ps1
```

## 6. Output files

For OOD runs:
- `ood_results.csv`
- `bandwidths_ood.json`
- `experiment_setup.json`
- `experiment_setup.md`

For MVTec runs:
- `mvtec_image_level_results.csv`
- `mvtec_bandwidths.csv`
- `experiment_setup.json`
- `experiment_setup.md`

`ood_results.csv` and `mvtec_image_level_results.csv` include not only metrics (AUROC, AUPR, FPR@95TPR), but also experiment settings (datasets, backbone, layers, seed, sampling limits, method category/description).

## 7. Config tips

Key fields in `configs/*.json`:
- Runtime: `device`, `batch_size`, `num_workers`
- Features: `backbone`, `layers`, `pca_dim`, `image_size`
- Data limits: `max_train_samples`, `max_eval_samples`
- Methods: `methods`
- Bandwidth optimization: `bandwidth.h_min`, `bandwidth.lambda_bw`, `bandwidth.lr`, `bandwidth.epochs`, etc.

## 8. Export LaTeX tables

```powershell
python scripts/export_latex_tables.py `
  --ood_csv outputs/ood_cifar10/ood_results.csv `
  --mvtec_csv outputs/mvtec_ad/mvtec_image_level_results.csv `
  --out_tex paper/experiment_tables_auto.tex
```

Use the generated table file together with `paper/experiment_section_filled_template.tex` for your paper experiment section.

