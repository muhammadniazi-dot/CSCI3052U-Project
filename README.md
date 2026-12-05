# Graph Structure as Predictive Signal in Bitcoin Money-Laundering Detection

Team 11 (LiveLaughLoveMachines), CSCI 3052U Machine Learning I, Ontario Tech University, Fall 2026.

## 1. Project Summary

Bitcoin transactions are classified into legal and illegal classes using the Elliptic dataset with a naive majority-class approach as benchmark, decision tree as baseline, random forest, histgradientboosting, gcn, and gat under a single temporal split (training set steps 1 to 34, testing set steps 35 to 49), one tuning budget (20 random search trials for each model), and five different seeds. Key finding: tuned histgradientboosting (illegal F1 score 0.764 +/- 0.020) and random forest (0.760 +/- 0.006) outperform gat (0.518) and gcn (0.428), and deleting all edges does not affect gat’s F1 score.

## 2. Environment Setup

Tested with Python 3.13 on Google Colab (Tesla T4 GPU) and on a local Windows machine (CPU). Linux or macOS also work.

```bash
git clone https://github.com/muhammadniazi-dot/CSCI3052U-Project.git
cd CSCI3052U-Project
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Versions are pinned in `requirements.txt` (scikit-learn 1.6.1, PyTorch 2.14.1, PyTorch Geometric 2.8.1, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3).

## 3. Data Setup

The Elliptic Bitcoin dataset is distributed by Elliptic on Kaggle: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (check the licence terms on that page; the data are not committed to this repo). Download and unzip so these three files sit directly in `data/`:

```
data/elliptic_txs_features.csv
data/elliptic_txs_classes.csv
data/elliptic_txs_edgelist.csv
```

With the Kaggle CLI configured:

```bash
mkdir -p data
kaggle datasets download -d ellipticco/elliptic-data-set -p data --unzip
# if the files land in a subfolder, move them up into data/
```

## 4. Main Result Regeneration

```bash
bash reproduce.sh
```

This runs `notebooks/04_final_evaluation.ipynb`, which refits each model with the saved best configuration (`configs/best_params.json`) on time steps 1-34 and evaluates on steps 35-49 for seeds 0-4. Seeds are fixed in `src/m5_common.py`. The 20-trial random search is not re-run by default (it takes hours); use `bash reproduce.sh tune` for that.

- Expected runtime: about 6 minutes on a Colab T4 GPU. CPU-only will be much slower because of the GCN and GAT fits (not measured, allow 30+ minutes).
- Output files: `results/table2_main.csv`, `results/per_seed_results.csv`, `results/figures/fig1_f1_by_model.png`, and final-run rows in `results/experiment_log.csv`.
- Other outputs: `bash reproduce.sh all` also runs the ablation and robustness notebook (05) and the error analysis notebook (06).

## 5. Expected Output

Test set (steps 35-49), illicit-class F1, mean +/- SD over 5 seeds. Tree models should match closely; GNN scores can differ by a few hundredths across hardware and library versions.

| Model | Illicit F1 | PR-AUC |
| --- | --- | --- |
| Naive (majority class) | 0.000 | 0.065 |
| Decision Tree | 0.493 +/- 0.002 | 0.472 |
| Random Forest | 0.760 +/- 0.006 | 0.789 |
| HistGradientBoosting | 0.764 +/- 0.020 | 0.801 |
| GCN | 0.428 +/- 0.017 | 0.441 |
| GAT | 0.518 +/- 0.025 | 0.532 |

## Repository layout

```
src/m5_common.py     data loading, temporal masks, metrics, GNN, shared fit/predict
notebooks/           03_tuning, 04_final_evaluation, 05_ablation_robustness, 06_error_analysis
configs/             best_params.json, search_space.json
results/             tables, per-seed results, experiment_log.csv, figures/
reproduce.sh         one-command regeneration of the main table and figure
```