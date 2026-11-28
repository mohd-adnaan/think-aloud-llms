"""All report figures (results/figures/*.pdf|png) and their larger-text slide versions (results/figures/slides).
    python -m src.evaluation.make_figures"""
from pathlib import Path

from src.dataset.load import ROOT
from src.evaluation import figures as F

EXAMPLE = ("02ae7bef-f0fe-452a-b659-0693a22a38ef", 5)   # timed-out attempt on puzzle 6 6 7 10 (used in the slides)


def main():
    llm = sorted(p.stem for p in (ROOT / "data/predictions").glob("llm_*.csv"))
    models = ["gnn_full", "gbm_graph_puzzle", "gbm_graph", "logreg_graph", "cox_graph", "gru_sequence", "trap_state",
              "puzzle_only"] + llm
    for slides in (False, True):
        F.slide_mode(slides, font=1.3)
        F.fig_architecture()
        F.fig_problem()
        F.fig_main(models)
        F.fig_by_step(["gnn_full", "gbm_graph_puzzle", "gru_sequence", "puzzle_only"])
        F.fig_calibration(["gnn_full", "gbm_graph_puzzle", "cox_graph"])
        F.fig_censoring(["gnn_full", "gbm_graph_puzzle"])
        F.fig_hints(["gnn_full", "gbm_graph_puzzle"])
        if (ROOT / "results/ablation/paired.csv").exists():
            F.fig_ablation()
        F.fig_puzzle_difficulty()
        if slides:
            F.fig_by_step(["gnn_full", "gbm_graph_puzzle", "gru_sequence", "puzzle_only"], metrics=("cindex",),
                          stem="by_step_c")
            F.fig_forecast_bars(*EXAMPLE)
            F.fig_example(*EXAMPLE, stem="example_graphs", only="graphs", steps_to_draw=3)
            F.fig_example(*EXAMPLE, stem="example_forecast", only="forecast")
        else:
            F.fig_example(*EXAMPLE, steps_to_draw=3)
    F.slide_mode(False)
    print("figures in", Path(F.FIG))


if __name__ == "__main__":
    main()
