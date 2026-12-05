#!/usr/bin/env bash
# Regenerates the main results table and Figure 1 (and optionally more).
#   bash reproduce.sh          main table + Figure 1 (notebook 04, uses configs/best_params.json)
#   bash reproduce.sh all      notebooks 04, 05 (ablation, robustness) and 06 (error analysis)
#   bash reproduce.sh tune     re-run the 20-trial random search (notebook 03, takes hours)
# Seeds are fixed in src/m5_common.py (final seeds 0-4, search seed 42).
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-main}"
OUT="results/executed_notebooks"
mkdir -p "$OUT"

run_nb () {
  echo ">>> Running $1"
  jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=7200 \
    --output-dir "$OUT" "notebooks/$1.ipynb"
}

# Notebook 04 appends final-run rows to results/experiment_log.csv, so drop old ones first
# to avoid duplicates when the script is re-run.
drop_final_rows () {
  python - <<'PY'
import pandas as pd, pathlib
p = pathlib.Path("results/experiment_log.csv")
if p.exists():
    df = pd.read_csv(p)
    df[df["stage"] != "final"].to_csv(p, index=False)
PY
}

case "$MODE" in
  main) drop_final_rows; run_nb 04_final_evaluation ;;
  all)  drop_final_rows; run_nb 04_final_evaluation; run_nb 05_ablation_robustness; run_nb 06_error_analysis ;;
  tune) run_nb 03_tuning ;;
  *) echo "Usage: bash reproduce.sh [main|all|tune]"; exit 1 ;;
esac

echo "Done. Main table: results/table2_main.csv"
echo "      Per-seed:   results/per_seed_results.csv"
echo "      Figure 1:   results/figures/fig1_f1_by_model.png"
