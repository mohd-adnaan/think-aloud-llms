# ECSE 552 final project, Group 6

**Will They Solve It? Forecasting problem-solving progress from think-aloud search graphs**

This branch (`final-project`) builds on Cher-Start (loader, snapshots, features, folds, baselines). It adds:

- the proposed model;
- the remaining baselines;
- the evaluation that answers the proposal feedback;
- the report and the slides.

## What is where

| Path | What |
| --- | --- |
| `src/dataset/` | Cher's pipeline: loader with the authors' exclusions, step snapshots, features, folds, cache. The pipeline now also has: <br>• `safe_code.py`: coder programs are checked against a whitelist before the authors' `run_code` executes them <br>• `coders.py`: DeepSeek-V3, Llama-4 and human codings lined up with the Claude attempts |
| `src/baselines/` | puzzle only, trap state, logistic / Cox / gradient boosting, sequence GRU (Cher), plus `llm_baseline.py` (Qwen2.5-7B, zero-shot, refuses the coder models) |
| `src/models/graph_survival.py` | the proposed model: GINE graph encoder → GRU over steps → discrete-time hazard head, censored likelihood; all ablations are variants of it |
| `src/models/tune.py` | hyperparameter search on validation folds |
| `src/evaluation/` | <ul><li>metrics: weighted C-index / AUROC / ECE / Brier, tested against lifelines and scikit-learn</li><li>participant bootstrap</li><li>censoring scenarios</li><li>hint simulation</li><li>cross-coder robustness</li><li>figures</li><li>report numbers</li></ul> |
| `scripts/run_experiments.py` | every training run in the report (main model on 3 split schemes, 10 variants, K = 5 / 15), one job per fold; finished jobs are skipped, so it can be restarted |
| `scripts/evaluate_all.sh` | every evaluation, figure, table and report number from the prediction files |
| `scripts/narval_llm.sh` | SLURM job for the LLM baseline |
| `report/` | LaTeX report (`report.tex` → `report.pdf`); numbers and tables are generated, never typed |
| `presentation/` | `build_deck.py` → `ECSE552_Group6_presentation.pptx`: 14 slides built on Cher & Manuel's outline (`template/ecse552_group6_edited_by_cher_manuel.pptx`; their titles, dataset charts and notes are kept), native diagrams via `deck_kit.py`, speaker notes with speaker and timing on every slide (Adnaan 1–3 and 12–14, Cher 4–7, Manuel 8–11); `speaker_script.md` is the rehearsal script. `build_deck_v1.py` is the earlier stand-alone deck |
| `data/predictions/` | every model's test-fold predictions in the shared format |
| `results/` | metrics, paired differences, hint tables, figures |

## Reproduce

Requirements: Python 3.10+, numpy, pandas, scikit-learn, statsmodels, networkx, torch (CPU is enough), matplotlib, python-pptx, and a LaTeX installation for the report.

```bash
pip install pyprojroot seaborn torch statsmodels python-pptx tqdm lifelines
python -m src.dataset.cache                                   # Claude snapshots (13 s)
for c in deepseek-v3-0324 llama4-maverick-instruct-basic human_ben human_ced; do python -m src.dataset.cache $c; done
python -m pytest -q tests                                     # team tests + tests/test_final_project.py
python -m src.models.tune                                     # 8 settings x 5 validation folds
python scripts/run_experiments.py --workers 2 --hp '{"d": 64, "layers": 3, "hidden": 64, "dropout": 0.1, "lr": 0.001}'
bash scripts/evaluate_all.sh                                  # results/ + figures + report numbers
cd report && latexmk -pdf report.tex && cd ..
python presentation/build_deck.py
```

Cost on a 2-core CPU, no GPU: 265 network fits (225 for the results, 40 for tuning), a median of 34 s each on one core,
2.1 core-hours for the results; `evaluate_all.sh` with 1,000 bootstrap resamples takes about 20 minutes.

## Results (unseen puzzles, 95% participant-bootstrap intervals)

| | GraphSurv (ours) | GBM + puzzle (strongest baseline) |
| --- | --- | --- |
| C-index | 0.803 [0.793, 0.813] | 0.802 (difference +0.001 [−0.003, 0.005]: tie) |
| AUROC, solve within 3 steps | 0.831 | 0.828 |
| Brier | **0.132** | 0.136 (difference significant) |
| ECE | 0.009 | 0.013 |

- G1 partly met: beats the other six alternatives by 0.027–0.125 C-index, ties gradient boosting + puzzle.
- G2 met: ECE 0.009 (puzzles), 0.013 (participants).
- G3 met (C-index drop): unseen puzzles 0.004, unseen participants 0.000, DeepSeek-V3 / Llama-4 graphs ≤ 0.003; the human
  subsets (43 and 45 attempts) are inconclusive.
- Censoring: ahead of every baseline if timeouts never solve; gradient boosting ranks better if timeouts would have
  solved 1–10 steps later.
- Hints at p < 0.10: 68% of eventual timeouts reached, a median 6 steps early, 5.8% unneeded hints (fixed rule: 53%).

The report quotes every number through `report/numbers.tex`; rerunning `evaluate_all.sh` updates text, tables and
figures together.

## LLM baseline on Narval

1. Follow the instructions at the top of `scripts/narval_llm.sh`: clone this branch, download the model on a login node, set `--account`, then run `sbatch scripts/narval_llm.sh`.
2. Commit `data/llm/scores_qwen2-5-7b-instruct.csv` and push.
3. Then, here:

```bash
python -m src.baselines.llm_baseline collect --scores data/llm/scores_qwen2-5-7b-instruct.csv
bash scripts/evaluate_all.sh && (cd report && latexmk -pdf report.tex) && python presentation/build_deck.py
```

The new model is then added to the tables, the report and the slides automatically.
