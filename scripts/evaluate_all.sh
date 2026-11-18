#!/usr/bin/env bash
# Every evaluation, figure and report number, from the prediction files in data/predictions/.
#   bash scripts/evaluate_all.sh [bootstrap resamples, default 1000]
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-1000}
BASE="data/predictions/puzzle_only.csv data/predictions/trap_state.csv data/predictions/logreg_graph.csv
      data/predictions/cox_graph.csv data/predictions/gbm_graph.csv data/predictions/gbm_graph_puzzle.csv
      data/predictions/gru_sequence.csv"
LLM=$(ls data/predictions/llm_*.csv 2>/dev/null || true)

for sc in puzzle participant; do   # main comparison; the LLM baseline joins automatically once it exists
  python -m src.evaluation.evaluate --scheme $sc --ref gnn_full --detail gnn_full gbm_graph_puzzle \
    --hint-models gnn_full gbm_graph_puzzle --boot $B --name $sc \
    --preds data/predictions/gnn_full__${sc}_f*.csv $BASE $LLM
done
python -m src.evaluation.evaluate --scheme random --ref gnn_full --models gnn_full --hint-models --boot $B \
  --name random --preds data/predictions/gnn_full__random_f*.csv
python -m src.evaluation.evaluate --scheme puzzle --ref gnn_full --detail --hint-models --exclude-flagged --boot $B \
  --name flagged --preds data/predictions/gnn_full__puzzle_f*.csv $BASE
python -m src.evaluation.evaluate --scheme puzzle --ref gnn_full --detail --hint-models --boot $B --name ablation \
  --preds data/predictions/gnn_full__puzzle_f*.csv data/predictions/gnn_no_*.csv data/predictions/gnn_hybrid*.csv \
          data/predictions/gnn_train_*.csv data/predictions/gnn_full_K*.csv
python -m src.evaluation.robustness                    # cross-coder drops, GraphSurv
python -m src.evaluation.robustness gbm_graph_puzzle   # same for the strongest baseline
python -m src.evaluation.robustness splits             # random split vs puzzle / participant splits
python -m src.evaluation.make_figures
python -m src.evaluation.report_assets
