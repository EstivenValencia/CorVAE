# CorVAE: Efficient Tabular Data Distillation via Coreset Selection on Latent Encodings of Variational Autoencoders

## Overview

CorVAE distills heterogeneous tabular datasets (numerical and categorical columns) into small, class-balanced subsets. A Transformer-based Variational Autoencoder (VAE) is trained on the full training set, coreset selection (K-Means, Agglomerative Clustering, Least Confidence, K-Center Greedy) is applied to the latent encodings, and downstream classifiers are trained on the selected points either in the latent space or after decoding them back to the original feature space.

This repository contains the code, hyperparameter files, run configurations and result files needed to reproduce every table and figure of the paper. Section 5 maps each paper element to the command that produces it.

### Citation

```bibtex
@article{valencia2025corvae,
  title   = {{CorVAE}: Efficient Tabular Data Distillation via Coreset Selection on Latent Encodings of Variational Autoencoders},
  author  = {Valencia-Castrill{\'o}n, Estiven and G{\'o}mez Larrakoetxea, Nerea and Fidalgo Astorquia, Ignacio and Pastor, Iker},
  journal = {TBD},
  volume  = {TBD},
  number  = {TBD},
  pages   = {TBD},
  year    = {TBD},
  doi     = {TBD}
}
```

## 1. Repository structure

```text
.
├── main.py                    # Main pipeline: VAE training, coreset selection, classifier evaluation
├── train_vae.py               # VAE training (Transformer or MLP backbone)
├── models_vae.py              # VAE / encoder / decoder definitions
├── distill.py                 # Coreset selectors (K-Means, AG, LC, K-Center, random, ...)
├── utils.py                   # Preprocessing, classifiers (MODELS), Optuna evaluation, reconstruction
├── statistical_analysis.py    # Welch/Holm ablation heatmap, Friedman-Nemenyi CD diagram, Wilcoxon tests
├── generate_figures.py        # Curves, timing, storage and sensitivity figures
├── evaluate_paysim_metrics.py # PaySim minority-class metrics
├── run_ablation.sh            # MLP-VAE ablation (hyperparameter search + pipeline)
├── run_sensitivity.sh         # CorVAE hyperparameter sensitivity study (Shoppers)
├── jobs/
│   ├── job_latent.sh          # PaySim, latent distillation space
│   ├── job_original.sh        # PaySim, original distillation space
│   ├── ablation_logs/         # Logs of the MLP-VAE runs
│   └── sensitivity_logs/      # Log of the sensitivity study
├── tune_vae/
│   ├── main_vae.py            # Optuna search of the CorVAE hyperparameters (Shoppers)
│   ├── tune_mlp_vae.py        # Optuna search of the MLP-VAE hyperparameters
│   ├── sensitivity_study.py   # One-at-a-time hyperparameter sensitivity
│   ├── best_hyperparams.json  # CorVAE hyperparameters used by the pipeline runs
│   ├── tune_vae_AAC/          # CorVAE search output (tune_shoppers/best_hyperparams.json)
│   ├── tune_mlp_<dataset>/    # MLP-VAE search output (best_hyperparams_mlp.json)
│   └── sensitivity_shoppers/  # sensitivity_results.csv, sensitivity_plots.png
├── results/
│   ├── checkpoint/            # One folder per run configuration (see below)
│   ├── statistics/            # Output of statistical_analysis.py
│   ├── figures_revision/      # Output of generate_figures.py
│   ├── curve_figures/         # Figures produced in Analysis_Results.ipynb
│   ├── efficiency_figures/    # Figures produced in Analysis_Results.ipynb
│   ├── explainability_latent_effect/  # t-SNE and silhouette figures (notebook)
│   └── exploratory_analysis/  # Dataset descriptive figures (Analysis_Datasets.ipynb)
├── TDCOLER_data/              # Data files of the TDColER comparison
├── Analysis_Datasets.ipynb    # Exploratory analysis of the datasets
├── Analysis_Results.ipynb     # Result analysis, t-SNE and silhouette figures
├── environment.yml            # Conda environment
├── requirements.txt           # pip requirements
├── LICENSE
└── NOTICE
```

The `data/` folder is not tracked (see Section 3).

### Result folder naming convention

Each folder `results/checkpoint/checkpoint_<dataset>_<variant>/` holds one `metrics.csv` plus the per-selector subfolders (`k-means/`, `ag/`, `lc/`, `k-center/`, `Full-data/`, `vae/`) with the best classifier hyperparameters per IPC and seed.

| Variant | Meaning |
|---|---|
| `Dlatent_<X>` | CorVAE: coreset selected on the VAE latent encodings. Contains both the latent-space runs (`space = latent`) and the reconstructed-space runs (`space = original`). |
| `Doriginal_<X>` | Coreset Only: coreset selected directly in the original (preprocessed) feature space. |
| `MLP_Dlatent` | MLP-VAE ablation (MLP backbone instead of Transformer), latent and reconstructed. |
| `Dlatent_ft_<X>` | Variants with a fine-tuning stage. Not used in the paper. |
| `*_sin_full` | Runs without the full-data baseline. |

Variant suffixes used in the paper:

| Dataset | CorVAE | Coreset Only | MLP-VAE |
|---|---|---|---|
| Adult | `Dlatent_G` | `Doriginal_G` | `MLP_Dlatent` |
| Online Shoppers | `Dlatent_F` | `Doriginal_F` | `MLP_Dlatent` |
| Default | `Dlatent_G` | `Doriginal_H` | `MLP_Dlatent` |
| PaySim | `Dlatent_I` | `Doriginal_I` | `MLP_Dlatent` |

`metrics.csv` columns: `model` (classifier), `method` (`k-means`, `ag`, `lc`, `k-center`, `Full-data`), `cv_balanced`, `cv_macro_f1`, `cv_weighted_f1`, `cv_accuracy` (and `*_std` of each), `optuna_time`, `train_time`, `test_balanced`, `test_macro_f1`, `test_weighted_f1`, `test_accuracy`, `test_roc_auc`, `inf_time_per_sample`, `space` (`latent` or `original`), `IPC`, `seed`, `vae_pretrain_time`, `vae_fine_tunning_time`, `encoder_inference_time`, `decoder_inference_time`, `destillation_time`. Full-data rows have empty `IPC`, `seed` and VAE time fields.

## 2. Installation

Python 3.12 is used. Create the environment from the conda file:

```bash
conda env create -f environment.yml
conda activate corvae
```

Alternative with pip:

```bash
python -m venv corvae-env
source corvae-env/bin/activate        # Windows: corvae-env\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` does not pin PyTorch; install a build matching your platform (see https://pytorch.org). The conda file pins `torch==2.6.0` with CUDA 12 libraries. A GPU is optional: VAE training and encoding use CUDA when available and fall back to CPU, at a higher run time. Scripts must be run from the repository root unless stated otherwise.

## 3. Data

The raw datasets are not distributed with the repository (`data/` is git-ignored). Download them and place each CSV under `data/<name>/`:

| Dataset | Source | Folder |
|---|---|---|
| Adult | UCI, https://archive.ics.uci.edu/dataset/2/adult | `data/adult/` |
| Online Shoppers Purchasing Intention | UCI, https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset | `data/shoppers/` |
| Default of Credit Card Clients | UCI, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients | `data/default/` |
| PaySim | Kaggle, https://www.kaggle.com/datasets/ealaxi/paysim1 | `data/paysim/` |

Expected layout:

```text
data/
├── adult/      dataset.csv          metadata.json
├── shoppers/   dataset.csv          metadata.json
├── default/    dataset.csv          metadata.json
└── paysim/     paysim_dataset.csv   metadata.json
```

Each CSV must have a single header row. The file name must match the `file` key of the corresponding `metadata.json`; `generate_figures.py` expects `adult/dataset.csv`, `default/dataset.csv`, `shoppers/dataset.csv` and `paysim/paysim_dataset.csv` for the storage figure (if a file is missing it falls back to stored sizes for Adult, Default and Shoppers). The loader (`split_train_test_custom` in `utils.py`) reads the CSV, strips `.` characters from the target column when it is a string (Adult labels `<=50K.`), and performs a stratified 90/10 train/test split with `random_state=0`.

### metadata.json

One file per dataset, read by `utils.py` (`read_json_config`, `preprocessing`, `reconstruct_data`):

| Key | Meaning |
|---|---|
| `name` | Dataset name. |
| `file` | CSV file name inside the dataset folder. |
| `type` | Task type (`classification`). |
| `target_col_name` | Name of the target column. |
| `target_col_idx` | Index of the target column in the CSV. |
| `num_col_idx` | Column indices (in the CSV, target removed) of the numerical features. |
| `cat_col_idx` | Column indices of the categorical features. |
| `num_col_names`, `cat_col_names` | Column names used when rebuilding decoded (reconstructed) data. |
| `normalization` | Numerical scaling: `z-score` or `min-max`. |
| `num_imputation` | Imputation strategy for numerical columns (e.g. `mean`). |
| `cat_imputation` | Imputation strategy for categorical columns (e.g. `most_frequent`). |

PaySim example (`data/paysim/metadata.json`):

```json
{
    "name": "paysim",
    "normalization": "z-score",
    "num_col_idx": [0, 2, 4, 5, 7, 8],
    "cat_col_idx": [1],
    "target_col_idx": [9],
    "type": "classification",
    "num_imputation": "mean",
    "cat_imputation": "most_frequent",
    "file": "paysim_dataset.csv",
    "num_col_names": ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
    "cat_col_names": ["type"],
    "target_col_name": "isFraud"
}
```

The indices refer to the columns of the CSV `step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud`. The `metadata.json` of the other datasets follow the same format with their own column indices; `data/paysim/metadata.json` is the only one present in the working tree of this repository.

## 4. Reproducing the experiments

All commands run from the repository root. Run times are long (3000 VAE epochs, 5 seeds, IPC 10-100, six classifiers tuned with Optuna per configuration); GPU selection is done with `CUDA_VISIBLE_DEVICES`.

Pipeline arguments (`main.py`):

| Argument | Description |
|---|---|
| `--metadata_path` | Path to `metadata.json` (required). |
| `--distillation_space` | `latent` (CorVAE) or `original` (Coreset Only) (required). |
| `--epochs_latent` | VAE pre-training epochs (required). Paper: 3000. |
| `--epochs_fine_tuning_latent` | Fine-tuning epochs. Paper: 0 (disabled). |
| `--batch_size` | Batch size (required). |
| `--checkpoint_path` | Output folder (required). |
| `--kmeans_type` | K-Means selection mode (required). Paper: `centroid`. |
| `--hyperparams_vae` | JSON with `best_params` for the VAE (read when `--distillation_space latent`). |
| `--architecture` | `transformer` (default, CorVAE) or `mlp` (ablation). |
| `--concat_label_vae` | Optional, default off. |

IPC values (10 to 100 in steps of 10), the evaluation seeds (5, 6, 7, 8, 9) and the split seed (0) are set inside `main.py` (`IPC_LIST`, `RANDOM_SEED_EVALUATE`, `STATIC_SEED`).

### (a) VAE hyperparameter search

CorVAE (Shoppers, 30 Optuna trials, 700 epochs, batch 4096, IPC 50, K-Means with ROC-AUC of XGBoost on the reconstructed coreset as objective). The script has no command-line arguments; its settings are defined in the `__main__` block:

```bash
python tune_vae/main_vae.py
```

It writes `tune_vae/tune_shoppers_AAC/best_hyperparams.json`. The hyperparameters used for the reported runs are stored in `tune_vae/best_hyperparams.json` (also `tune_vae/tune_vae_AAC/tune_shoppers/best_hyperparams.json`), and are used for all datasets.

MLP-VAE (per dataset; `--dataset` is one of `adult`, `default`, `magic_telescope`, `paysim`, `shoppers`; defaults: `--n_trials 30 --epochs 700 --batch_size 4096 --ipc 50 --seed 0`):

```bash
cd tune_vae
for d in adult default shoppers paysim; do
  python tune_mlp_vae.py --dataset $d --n_trials 30 --epochs 700 --batch_size 4096
done
cd ..
```

Output: `tune_vae/tune_mlp_<dataset>/best_hyperparams_mlp.json`. These searches are also launched by `run_ablation.sh` when the JSON does not exist.

### (b) Main pipeline (CorVAE and Coreset Only)

The commands below are those of `jobs/job_latent.sh` and `jobs/job_original.sh` (PaySim), shown for every dataset. Replace `<X>` with the suffixes from the Section 1 table.

CorVAE (latent encodings; produces both latent and reconstructed-space results):

```bash
for d in adult shoppers default paysim; do
  python main.py \
    --metadata_path data/$d/metadata.json \
    --distillation_space latent \
    --epochs_latent 3000 \
    --batch_size 4096 \
    --checkpoint_path results/checkpoint/checkpoint_${d}_Dlatent_<X> \
    --kmeans_type centroid \
    --epochs_fine_tuning_latent 0 \
    --hyperparams_vae tune_vae/best_hyperparams.json
done
```

Coreset Only (original space):

```bash
for d in adult shoppers default paysim; do
  python main.py \
    --metadata_path data/$d/metadata.json \
    --distillation_space original \
    --epochs_latent 3000 \
    --batch_size 4096 \
    --checkpoint_path results/checkpoint/checkpoint_${d}_Doriginal_<X> \
    --kmeans_type centroid \
    --epochs_fine_tuning_latent 0 \
    --hyperparams_vae tune_vae/best_hyperparams.json
done
```

For example, `<X>` is `G` for Adult, `F` for Shoppers, `G`/`H` for Default (latent/original) and `I` for PaySim. The shell scripts `jobs/job_latent.sh` and `jobs/job_original.sh` run the PaySim case in the background (`nohup`, GPU 1, logs in `jobs/ablation_logs/`); note that they pass `--batch_size 4069`.

### (c) MLP-VAE ablation

```bash
bash run_ablation.sh
```

The script iterates over the `DATASETS` array (edit it to select datasets; the committed version contains only `paysim`), runs the MLP-VAE search if `tune_vae/tune_mlp_<dataset>/best_hyperparams_mlp.json` is missing, and then runs:

```bash
python main.py \
  --metadata_path data/<dataset>/metadata.json \
  --distillation_space latent \
  --epochs_latent 3000 \
  --epochs_fine_tuning_latent 0 \
  --batch_size 4096 \
  --checkpoint_path results/checkpoint/checkpoint_<dataset>_MLP_Dlatent \
  --kmeans_type centroid \
  --hyperparams_vae tune_vae/tune_mlp_<dataset>/best_hyperparams_mlp.json \
  --architecture mlp
```

### (d) Sensitivity study

One-at-a-time variation of the CorVAE hyperparameters on Shoppers (700 epochs, batch 4096, IPC 50, seed 0):

```bash
bash run_sensitivity.sh
```

Equivalent direct call (arguments: `--dataset`, `--epochs`, `--batch_size`, `--ipc`, `--seed`, `--baseline_json`):

```bash
cd tune_vae
python sensitivity_study.py --dataset shoppers --epochs 700 --batch_size 4096 --ipc 50 --seed 0 \
  --baseline_json tune_vae_AAC/tune_shoppers/best_hyperparams.json
```

Output: `tune_vae/sensitivity_shoppers/sensitivity_results.csv` and `sensitivity_plots.png`.

### (e) Statistical analysis

Requires `metrics.csv` of the CorVAE, MLP-VAE and Coreset Only runs of Adult, Default, Shoppers and PaySim:

```bash
python statistical_analysis.py --results_dir results/checkpoint --output_dir results/statistics
```

Outputs in `results/statistics/`: `ablation_welch_holm.csv`, `ablation_heatmap_holm.png`, `friedman_nemenyi.csv`, `cd_diagram.png`, `pairwise_wilcoxon_holm.csv`.

### (f) PaySim minority-class metrics

Re-evaluates the PaySim runs (CorVAE, MLP-VAE, Coreset Only, full data) with minority-class metrics (balanced accuracy, precision, recall, F1, PR-AUC, ROC-AUC). It needs the PaySim checkpoints from (b) and (c) (`checkpoint_paysim_Dlatent_I`, `checkpoint_paysim_MLP_Dlatent`, `checkpoint_paysim_Doriginal_I`), including the VAE encoder/decoder files, which are git-ignored and must be regenerated.

```bash
python evaluate_paysim_metrics.py \
  --metadata_path data/paysim/metadata.json \
  --checkpoint_root results/checkpoint \
  --output_dir results/paysim_minority_metrics \
  --ipc 10 --seeds 5 6 7 8 9
```

Other options and defaults: `--corvae_hyperparameters tune_vae/best_hyperparams.json`, `--mlp_vae_hyperparameters tune_vae/tune_mlp_paysim/best_hyperparams_mlp.json`, `--full_seed 0`, `--models` (default `logreg mlp naive_bayes rf xgb`), `--methods` (default `CorVAE MLP-VAE "Coreset Only" Full`), `--selectors` (default `k-means ag`). The script is resumable (completed runs are skipped). Outputs: `per_run_metrics.csv`, `aggregated_metrics.csv` and `validation_balanced_accuracy.csv` (consistency check against the stored `metrics.csv`) in the output directory.

### (g) Figures

```bash
python generate_figures.py --results_dir results/checkpoint --output_dir results/figures_revision --data_dir data
```

Produces `shoppers_curves.png`, `paysim_curves.png`, `paysim_deployment_times.png`, `paysim_rf_total_time.png`, `storage_sizes.png` and `sensitivity.png` in `results/figures_revision/`. The sensitivity figure reads `tune_vae/sensitivity_shoppers/sensitivity_results.csv` (run (d) first, or use the committed file).

Notebooks (`jupyter lab`): `Analysis_Results.ipynb` (curves of the other datasets, efficiency figures, t-SNE, silhouette) and `Analysis_Datasets.ipynb` (exploratory figures). Some notebook cells use relative paths such as `checkpoint_<dataset>_MLP_Dlatent/metrics.csv`; adjust them to `results/checkpoint/...` if needed.

## 5. Mapping of paper elements to commands

| Paper element | Command | Output |
|---|---|---|
| Result tables (test balanced accuracy / ROC-AUC per classifier, method and IPC) | Run (b) and (c), then aggregate `metrics.csv` per method (see below) | `results/checkpoint/checkpoint_<dataset>_<variant>/metrics.csv` |
| Ablation heatmap (CorVAE vs MLP-VAE, Welch test with Holm correction) | `python statistical_analysis.py` | `results/statistics/ablation_heatmap_holm.png`, `ablation_welch_holm.csv` |
| Critical-difference diagram (Friedman-Nemenyi) and pairwise Wilcoxon tests | `python statistical_analysis.py` | `results/statistics/cd_diagram.png`, `friedman_nemenyi.csv`, `pairwise_wilcoxon_holm.csv` |
| Performance curves vs IPC (Shoppers, PaySim) | `python generate_figures.py` | `results/figures_revision/shoppers_curves.png`, `paysim_curves.png` |
| Performance curves of Adult and Default; other efficiency figures | `Analysis_Results.ipynb` | `results/curve_figures/`, `results/efficiency_figures/` |
| Efficiency figures (PaySim deployment time, RF total time) | `python generate_figures.py` | `results/figures_revision/paysim_deployment_times.png`, `paysim_rf_total_time.png` |
| Storage figure | `python generate_figures.py` | `results/figures_revision/storage_sizes.png` |
| Hyperparameter sensitivity figure | `bash run_sensitivity.sh`, then `python generate_figures.py` | `tune_vae/sensitivity_shoppers/sensitivity_results.csv`, `results/figures_revision/sensitivity.png` |
| VAE cost table | `metrics.csv` columns `vae_pretrain_time`, `destillation_time` (and `encoder_inference_time`, `decoder_inference_time`) of the `Dlatent_<X>` runs; checkpoint sizes from `results/checkpoint/checkpoint_<dataset>_Dlatent_<X>/vae/` | `metrics.csv`, files of the `vae/` folder |
| PaySim minority-class metrics | `python evaluate_paysim_metrics.py` | `results/paysim_minority_metrics/` |
| t-SNE and silhouette figures | `Analysis_Results.ipynb` (requires the raw Shoppers data in `data/shoppers/` and the Shoppers VAE checkpoint) | `results/explainability_latent_effect/` |

Aggregation of a results table from a `metrics.csv` (mean and standard deviation over the seeds, per classifier, selector, space and IPC):

```python
import pandas as pd
m = pd.read_csv("results/checkpoint/checkpoint_shoppers_Dlatent_F/metrics.csv")
m = m.dropna(subset=["IPC", "seed"])
table = (m.groupby(["model", "method", "space", "IPC"])[["test_balanced", "test_roc_auc"]]
          .agg(["mean", "std"]).round(3))
```

## 6. Notes on reproducibility

- The train/test split is fixed (`random_state=0`, 90/10, stratified). VAE training and coreset selection use the evaluation seeds 5 to 9, set internally in `main.py`; the reported values are means over these five seeds.
- The classifiers' internal randomness is not seeded, and Optuna tuning of the classifiers is run per configuration. Re-running gives small run-to-run differences.
- The KL weight is constant during pre-training and equals `max_beta`. `min_beta` is only used by the optional fine-tuning stage, which is disabled (`--epochs_fine_tuning_latent 0`); `lambda_` is not used. Both appear in the hyperparameter files and in the sensitivity study (marked as inactive).
- Model weights, latent arrays, reconstructed data and TensorBoard runs are git-ignored; the committed result folders keep `metrics.csv` and the per-run best classifier parameters. Regenerate the weights with the commands above (required for (f) and for the notebook figures).
- `magic_telescope` is supported by some scripts but is not part of the paper results.
- Hardware used in the paper: 2x AMD EPYC 7302, NVIDIA Quadro RTX 8000, CUDA 12.1. Reported times in `metrics.csv` depend on this hardware.

## 7. License

The code is released under the Apache License, Version 2.0 (see `LICENSE`). Copyright notice in `NOTICE`: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
