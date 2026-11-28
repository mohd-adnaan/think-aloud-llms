"""Figures for the report and the slides (matplotlib only). Colours follow one fixed assignment per
model so a model looks the same in every figure: ours is teal, the strongest baseline orange, the rest
grey (the teal and orange of the team's dataset-analysis charts); red only marks hints and timeouts.
    python -m src.evaluation.figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.dataset.load import ROOT  # noqa: E402

FIG = ROOT / "results/figures"
SCALE = {"font": 1.0, "dir": FIG}   # slide versions: larger text, saved under results/figures/slides


def fs(x):
    return x * SCALE["font"]


def size(report, slides):
    """Report figures are drawn at their printed size (text stays at 7-9 pt); slide figures keep their own."""
    return slides if SCALE["dir"] != FIG else report


def slide_mode(on=True, font=1.45):
    SCALE["font"] = font if on else 1.0
    SCALE["dir"] = FIG / "slides" if on else FIG
    # slides use Carlito (metrically identical to the deck's Calibri); the report keeps the default sans
    plt.rcParams["font.family"] = ["Carlito", "DejaVu Sans"] if on else ["Inter", "DejaVu Sans"]


INK, INK2, MUTED, GRID, AXIS = "#1f2328", "#4b5259", "#8c96a1", "#e6e8eb", "#c4cad0"
TEAL, TEAL_L, TEAL_M, ORANGE = "#167d9a", "#dcebf0", "#9cc8d6", "#b26c24"
GREY_D, GREY_M, GREY_L, RED, RED_L = "#4b5259", "#7f8994", "#a5afbb", "#d7263d", "#f7d4d8"
BLUE, GREEN = TEAL, INK   # older names still used below
COLOR = {"gnn_full": TEAL, "gbm_graph_puzzle": ORANGE, "gru_sequence": GREY_D, "cox_graph": GREY_D,
         "logreg_graph": GREY_M, "gbm_graph": GREY_M, "trap_state": GREY_M, "puzzle_only": GREY_L,
         "fixed_step": GREY_D}
NAME = {
    "gnn_full": "Graph-sequence survival net (ours)",
    "gbm_graph_puzzle": "Gradient boosting, graph + puzzle features",
    "gbm_graph": "Gradient boosting, graph features",
    "logreg_graph": "Logistic regression, graph features",
    "cox_graph": "Cox regression, graph features",
    "gru_sequence": "GRU on step sequence (no graph)",
    "trap_state": "Trap-state lookup",
    "puzzle_only": "Puzzle difficulty only",
    "fixed_step": "Fixed rule: hint at step k",
}
SHORT = {"gnn_full": "Ours", "gbm_graph_puzzle": "GBM + puzzle", "gbm_graph": "GBM", "logreg_graph": "Logistic",
         "cox_graph": "Cox", "gru_sequence": "GRU sequence", "trap_state": "Trap state", "puzzle_only": "Puzzle only"}


def name(m):
    if m.startswith("llm_"):
        return "LLM, zero-shot (" + m[4:].replace("-", " ").replace("qwen2 5", "Qwen2.5") + ")"
    return NAME.get(m, m)


def color(m):
    return COLOR.get(m, GREY_M)


def style(ax, title=None, xlabel=None, ylabel=None, grid="y"):
    if title:
        ax.set_title(title, loc="left", fontsize=fs(9), fontweight="bold", color=INK, pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs(8), color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs(8), color=INK2)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=fs(7.5), length=0)


def save(fig, stem):
    d = SCALE["dir"]
    d.mkdir(parents=True, exist_ok=True)
    if d == FIG:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(d / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ overview (report figure 1)
def _box(ax, x, y, w, h, title, body, learned=False, tsize=7.6, bsize=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                fc=TEAL_L if learned else "white", ec=TEAL if learned else AXIS, lw=0.9))
    ax.text(x + w / 2, y + h - 0.09, title, ha="center", va="top", fontsize=fs(tsize), fontweight="bold",
            color=TEAL if learned else INK)
    ax.text(x + w / 2, y + 0.07, body, ha="center", va="bottom", fontsize=fs(bsize), color=INK2, linespacing=1.2)


def _arrow(ax, x0, y0, x1, y1, color=GREY_M):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9))


def fig_architecture():
    """Figure 1 of the report: (a) the data pipeline, (b) the model. Same boxes as the slides."""
    W_, H_ = 7.1, 3.0
    fig, ax = plt.subplots(figsize=(W_, H_))
    ax.set_xlim(0, W_)
    ax.set_ylim(0, H_)
    ax.axis("off")
    # (a) data pipeline
    ax.text(0.0, 2.98, "(a) From think-aloud to step snapshots", fontsize=fs(8), fontweight="bold", color=INK, va="top")
    steps = [("Think-aloud", "Whisper transcript\nof each attempt"),
             ("Coder program", "Claude 3.5 Sonnet\nwrites graph calls"),
             ("Whitelist check", "only graph calls\nare executed"),
             ("Replay", "graph copied\nafter each step"),
             ("Cut and label", "stop before the\nsolving step"),
             ("Folds", "5 by puzzle,\n5 by participant")]
    w, h, gap, y = 1.075, 0.7, 0.13, 2.03
    for i, (t, b) in enumerate(steps):
        x = i * (w + gap)
        _box(ax, x, y, w, h, t, b, tsize=7.4, bsize=6.3)
        if i < len(steps) - 1:
            _arrow(ax, x + w + 0.012, y + h / 2, x + w + gap - 0.012, y + h / 2)
    # (b) model
    ax.text(0.0, 1.8, "(b) GraphSurv", fontsize=fs(8), fontweight="bold", color=INK, va="top")
    parts = [("Graph after step t", "states, operations,\nbacktracks, subgoals", False),
             ("GINE x 3", "message passing\nwith edge features", True),
             ("Readout", "sum, mean, current\n+ counters, puzzle", True),
             ("GRU over steps", "reads steps 1..t\nonly (causal)", True),
             ("Hazard head", "a hazard per future step,\nk = 1..10 and later", True)]
    w2, h2, gap2, y2 = 1.31, 1.25, 0.135, 0.28
    for i, (t, b, learned) in enumerate(parts):
        x = i * (w2 + gap2)
        _box(ax, x, y2, w2, h2, t, b, learned=learned, tsize=7.4, bsize=6.3)
        if i < len(parts) - 1:
            _arrow(ax, x + w2 + 0.012, y2 + h2 / 2, x + w2 + gap2 - 0.012, y2 + h2 / 2)
    mid = y2 + 0.68   # mini visuals sit between the title and the body text
    pts = {"s": (0.3, mid), "a": (0.62, mid + 0.17), "b": (0.62, mid - 0.17), "c": (0.98, mid + 0.06)}
    for u, v in (("s", "a"), ("s", "b"), ("a", "c")):
        ax.add_patch(FancyArrowPatch(pts[u], pts[v], arrowstyle="-|>", mutation_scale=4.5, color=GREY_M, lw=0.7,
                                     shrinkA=3, shrinkB=3))
    for k, (px, py) in pts.items():
        ax.plot(px, py, "o", ms=4.6, mfc={"c": TEAL, "b": RED_L}.get(k, "white"),
                mec=TEAL if k == "c" else GREY_M, mew=0.8)
    x1 = w2 + gap2   # GINE layers
    for i in range(3):
        ax.add_patch(FancyBboxPatch((x1 + 0.36 + i * 0.22, mid - 0.17), 0.14, 0.34,
                                    boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=TEAL, lw=0.8))
    x2 = 2 * (w2 + gap2)   # readout vectors
    for i, lab in enumerate(("sum", "mean", "cur")):
        ax.add_patch(plt.Rectangle((x2 + 0.15 + i * 0.35, mid - 0.13), 0.3, 0.26, fc="white", ec=TEAL, lw=0.8))
        ax.text(x2 + 0.3 + i * 0.35, mid, lab, ha="center", va="center", fontsize=fs(5.6), color=INK)
    x3 = 3 * (w2 + gap2)   # GRU chain
    for i in range(4):
        ax.add_patch(plt.Rectangle((x3 + 0.2 + i * 0.25, mid - 0.12), 0.15, 0.24, fc="white", ec=TEAL, lw=0.8))
        if i < 3:
            ax.add_patch(FancyArrowPatch((x3 + 0.35 + i * 0.25, mid), (x3 + 0.45 + i * 0.25, mid),
                                         arrowstyle="-|>", mutation_scale=4, color=TEAL, lw=0.7))
    x4 = 4 * (w2 + gap2)   # hazard bars, the first three (solve within 3 steps) darker
    for i, hh in enumerate([0.32, 0.22, 0.15, 0.1, 0.07, 0.05, 0.04, 0.03, 0.02, 0.02, 0.06]):
        ax.add_patch(plt.Rectangle((x4 + 0.17 + i * 0.09 + (0.05 if i == 10 else 0), mid - 0.18), 0.065, hh * 1.05,
                                   fc=TEAL if i < 3 else TEAL_M, ec="none"))
    ax.text(W_ / 2, 0.05, "Loss: a solved attempt contributes log P(solve exactly tau steps ahead); a timed-out attempt "
            "only log P(no solve in the c steps seen).", fontsize=fs(6.6), color=INK2, ha="center", va="bottom")
    save(fig, "architecture")


# ------------------------------------------------------------------ results
def _load(scheme):
    d = ROOT / "results" / scheme
    return (pd.read_csv(d / "metrics.csv"), pd.read_csv(d / "paired.csv"), pd.read_csv(d / "hints.csv"),
            json.loads((d / "run_info.json").read_text()))


def fig_main(models, schemes=("puzzle", "participant")):
    """Concordance and AUROC with 95% participant-bootstrap CIs, ours highlighted."""
    report = SCALE["dir"] == FIG
    label = lambda m: "LLM (Qwen2.5-7B)" if m.startswith("llm_") else SHORT.get(m, m)  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=size((3.4, 0.215 * len(models) + 0.85), (5.6, 0.52 * len(models) + 0.95)),
                             sharey=True)
    marks = {"puzzle": ("o", "unseen puzzles"), "participant": ("D", "unseen people")}
    titles = ("(a) Concordance", "(b) AUROC, 3 steps") if report else ("(a) C-index", "(b) AUROC, solve within 3 steps")
    for ax, metric, title in zip(axes, ("cindex", "auroc"), titles):
        style(ax, title, grid="x")
        for j, scheme in enumerate(schemes):
            t = _load(scheme)[0]
            t = t[(t.metric == metric) & (t["where"] == "censored")].set_index("model")
            for i, m in enumerate(models):
                if m not in t.index:
                    continue
                r = t.loc[m]
                yy = len(models) - 1 - i + (0.14 if j == 0 else -0.14)
                c = {"gnn_full": TEAL, "gbm_graph_puzzle": ORANGE}.get(m, GREY_D)
                ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, lw=1.2, alpha=0.7)
                ax.plot(r.estimate, yy, marks[scheme][0], ms=4 if report else 4.5, mfc=c if j == 0 else "white", mec=c, mew=1)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([label(m) for m in models[::-1]], fontsize=fs(7.5))
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    h = [plt.Line2D([], [], ls="none", marker=mk, ms=4.5, mfc=INK2 if lab == "puzzle" else "white", mec=INK2)
         for lab, (mk, _) in marks.items()]
    fig.legend(h, [txt for _, txt in marks.values()], frameon=False, fontsize=fs(7), ncol=2, loc="lower center",
               bbox_to_anchor=(0.55, -0.01))
    for tl in axes[0].get_yticklabels():
        if tl.get_text() == label("gnn_full"):
            tl.set_color(BLUE)
            tl.set_fontweight("bold")
    fig.tight_layout(rect=(0, 0.06 if report else 0.05, 1, 1))
    save(fig, "main_comparison")


def fig_by_step(models, scheme="puzzle", metrics=("cindex", "auroc"), stem="by_step"):
    t = _load(scheme)[0]
    buckets = [1, 2, 3, 4, 5, 6]
    one = len(metrics) == 1
    fig, axes = plt.subplots(1, len(metrics), figsize=size((4.75, 2.45), (4.7, 3.2) if one else (6.4, 3.3)))
    axes = np.atleast_1d(axes)
    titles = {"cindex": "C-index by steps seen" if one else "(a) Concordance by steps seen",
              "auroc": "(b) AUROC by steps seen"}
    for ax, metric in zip(axes, metrics):
        style(ax, titles[metric], "Steps seen so far", "C-index (95% CI)" if one else
              ("Estimate (95% CI)" if metric == "cindex" else None))
        for i, m in enumerate(models):
            s = t[(t.model == m) & (t.metric == metric)].set_index("where")
            xs = np.arange(len(buckets)) + (i - (len(models) - 1) / 2) * 0.09
            keys = [f"step{b}" for b in buckets]
            ax.vlines(xs, s.loc[keys, "ci_low"], s.loc[keys, "ci_high"], color=color(m), lw=1.1, alpha=0.6)
            ax.plot(xs, s.loc[keys, "estimate"], color=color(m), lw=2 if m == "gnn_full" else 1.4, marker="o", ms=4,
                    mec="white", mew=0.7, label=SHORT.get(m, m))
        ax.set_xticks(range(len(buckets)), [f"{b}+" if b == buckets[-1] else str(b) for b in buckets])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=fs(7), ncol=len(models) if not one else 2, loc="lower center",
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13 if one else 0.07, 1, 1))
    save(fig, stem)


def fig_calibration(models, scheme="puzzle", bins=10):
    from src.evaluation import metrics as M
    from src.evaluation.evaluate import labels, seed_average
    lab = labels()
    pred = seed_average(pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data/predictions").glob("*.csv"))]))
    t = _load(scheme)[0]
    fig, ax = plt.subplots(figsize=size((2.25, 2.45), (3.4, 3.2)))
    style(ax, "(c) Calibration" if SCALE["dir"] == FIG else "Calibration",
          "Predicted P(solve within 3 steps)", "Observed rate", grid="both")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    for m in models:
        d = pred[(pred.model == m) & (pred.scheme == scheme)].merge(lab, on=["pid", "trial_index", "step"])
        y = M.event_within(d.time_to_event, d.event, 3)
        mp, obs, n = M.reliability(y, d.p_within3, bins)
        k = n >= 30
        ax.plot(mp[k], obs[k], color=color(m), lw=1.8, marker="o", ms=3.5, mec="white", mew=0.6,
                label=SHORT.get(m, m))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=fs(7), loc="upper left", handlelength=1.3, labelspacing=0.3,
              bbox_to_anchor=(-0.03, 1.03))
    fig.tight_layout()
    save(fig, "calibration")


def fig_censoring(models, scheme="puzzle"):
    t, paired, _, info = _load(scheme)
    curve = ["immediate", "plus2", "plus3", "plus5", "plus10", "never"]
    labels_ = ["1", "2", "3", "5", "10", "never"]
    report = SCALE["dir"] == FIG
    fig, axes = plt.subplots(1, 2, figsize=size((4.75, 2.45), (6.0, 3.3)))
    style(axes[0], "(a) Timeouts solve D steps later",
          "D (steps after the timeout)", "Concordance (95% CI)")
    for i, m in enumerate(models):
        s = t[(t.model == m) & (t.metric == "cindex")].set_index("where")
        have = [c for c in curve if c in s.index]
        xs = np.array([curve.index(c) for c in have]) + (i - (len(models) - 1) / 2) * 0.09
        axes[0].vlines(xs, s.loc[have, "ci_low"], s.loc[have, "ci_high"], color=color(m), lw=1.1, alpha=0.6)
        axes[0].plot(xs, s.loc[have, "estimate"], color=color(m), lw=1.8, marker="o", ms=4, mec="white", mew=0.7,
                     label=SHORT.get(m, m))
        axes[0].axhline(s.loc["censored", "estimate"], color=color(m), lw=0.8, ls=(0, (3, 2)))
    axes[0].set_xticks(range(len(curve)), labels_)
    axes[0].legend(frameon=False, fontsize=fs(7), loc="center left")
    style(axes[1], "(b) Ours minus GBM + puzzle",
          "D (steps after the timeout)", "Difference in concordance")
    ref = info["reference"]
    other = [m for m in models if m != ref][0]
    p = paired[(paired.model == other) & (paired.metric == "cindex")].set_index("where")
    have = [c for c in curve if c in p.index]
    xs = np.array([curve.index(c) for c in have])
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[1].vlines(xs, p.loc[have, "ci_low"], p.loc[have, "ci_high"], color=BLUE, lw=1.3)
    axes[1].plot(xs, p.loc[have, "ref_minus_model"], "o", color=BLUE, ms=4.5)
    c = p.loc["censored"]
    axes[1].axhspan(c.ci_low, c.ci_high, color=TEAL_L, alpha=0.9, lw=0)
    axes[1].set_xticks(range(len(curve)), labels_)
    fig.tight_layout()
    save(fig, "censoring_sensitivity")


def fig_hints(models, scheme="puzzle"):
    h = _load(scheme)[2]
    report = SCALE["dir"] == FIG
    fig, ax = plt.subplots(figsize=size((2.25, 2.45), (3.6, 3.3)))
    if report:
        style(ax, "(c) Hint trade-off", "Unneeded hints (% of solved)", "Timeouts hinted (%)", grid="both")
    else:
        style(ax, "Hint trigger trade-off", "Solved attempts given an unneeded hint (%)",
              "Unsolved attempts given a hint (%)", grid="both")
    for m in ["fixed_step"] + list(models):
        g = h[h.policy == m].sort_values("threshold", ascending=(m != "fixed_step"))
        if g.empty:
            continue
        ax.plot(100 * g.unneeded_hints, 100 * g.unsolved_hinted, color=color(m), lw=1.8,
                ls=(0, (4, 2)) if m == "fixed_step" else "-", marker="o", ms=3.5, mec="white", mew=0.6,
                label=("Fixed step k" if report else "Fixed rule: hint at step k") if m == "fixed_step" else SHORT.get(m, m))
        for _, r in g.iterrows():
            xy = (100 * r.unneeded_hints, 100 * r.unsolved_hinted)
            if m == "fixed_step" and int(r.threshold) in (3, 6, 9):
                ax.annotate(f"k={int(r.threshold)}", xy, textcoords="offset points", xytext=(5, -9), fontsize=fs(6.5),
                            color=INK2, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            elif m == "gnn_full" and abs(r.threshold - 0.1) < 1e-9:   # the operating point used in the text
                ax.annotate("ours, p < 0.10", xy, textcoords="offset points", xytext=(14, -26), fontsize=fs(6.5),
                            color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    ax.set_xlim(0, None)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=fs(7), loc="lower right")
    fig.tight_layout()
    save(fig, "hint_tradeoff")


def fig_ablation(scheme="ablation"):
    paired = pd.read_csv(ROOT / "results" / scheme / "paired.csv")
    p = paired[(paired.metric == "cindex") & (paired["where"] == "censored")].copy()
    order = p.sort_values("ref_minus_model", ascending=True)
    labels_ = {"gnn_no_graph": "No graph encoder", "gnn_no_gru": "No GRU",
               "gnn_no_censoring": "Timeouts dropped", "gnn_no_reach": "No solver features",
               "gnn_no_revisits": "No visit / retry counts", "gnn_no_edges": "No edge features",
               "gnn_no_puzzle": "No puzzle difficulty", "gnn_hybrid": "+ 16 hand-crafted features",
               "gnn_train_never": "Timeouts as never solved", "gnn_train_immediate": "Timeouts as next-step solves",
               "gnn_full_K5": "Horizon K = 5", "gnn_full_K15": "Horizon K = 15"}
    fig, ax = plt.subplots(figsize=(5.2, 0.36 * len(order) + 0.9))
    style(ax, "C-index lost without each part (full − variant)", "Difference in C-index (95% CI)", grid="x")
    for i, (_, r) in enumerate(order.iterrows()):
        c = TEAL if r.ci_low > 0 else GREY_L
        ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=1.4)
        ax.plot(r.ref_minus_model, i, "o", color=c, ms=4.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)), [labels_.get(m, m) for m in order.model], fontsize=fs(7.5))
    fig.tight_layout()
    save(fig, "ablation")


if __name__ == "__main__":
    fig_architecture()


# ------------------------------------------------------------------ worked example
def _graph_legend(fig, y, goal=True):
    from matplotlib.patches import Patch
    h = [Patch(fc=TEAL, ec=TEAL, label="current state"), Patch(fc=RED_L, ec=AXIS, label="24 no longer reachable"),
         Patch(fc="white", ec=INK, label="goal (24)"), Patch(fc="white", ec=AXIS, label="other states")]
    if not goal:
        h.pop(2)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=4, frameon=False, fontsize=fs(6.8),
               handlelength=1.1, handleheight=0.9, columnspacing=1.6)

def _fmt_state(st):
    out = []
    for v in st:
        v = float(v)
        out.append(str(int(v)) if abs(v - round(v)) < 1e-9 else f"{v:.2g}")
    return " ".join(out)


def fig_example(pid, trial_index, stem="example_attempt", steps_to_draw=4, threshold=0.10, only=None):
    """One real attempt: the search graph after each step and the forecast after each step."""
    from src.dataset.cache import load_attempts, load_dataset, load_quotes
    from src.dataset.features import EDGE_COLS, NODE_COLS
    snaps, _ = load_dataset()
    s_att = sorted([s for s in snaps if s["pid"] == pid and s["trial_index"] == trial_index], key=lambda s: s["step"])
    quotes = load_quotes()[(pid, trial_index)]
    att = load_attempts().set_index(["pid", "trial_index"]).loc[(pid, trial_index)]
    pred = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data/predictions").glob("gnn_full__puzzle_f*.csv"))])
    pr = pred[(pred.pid == pid) & (pred.trial_index == trial_index)].groupby("step").p_within3.mean()
    n = min(steps_to_draw, len(s_att))
    if only == "graphs":
        fig = plt.figure(figsize=size((7.4, 2.1), (5.7, 2.6)))
        gs = fig.add_gridspec(1, n, wspace=0.08)
    elif only == "forecast":
        fig = plt.figure(figsize=(7.4, 2.2))
        gs = fig.add_gridspec(1, 1)
    else:
        fig = plt.figure(figsize=(7.1, 3.05))
        gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1], hspace=0.42, wspace=0.08)
    N_, E_ = NODE_COLS.index, EDGE_COLS.index
    for j in range(n if only != "forecast" else 0):
        s = s_att[j]
        ax = fig.add_subplot(gs[0, j])
        ax.axis("off")
        x, ei, ea, nodes = s["x"], s["edge_index"], s["edge_attr"], s["nodes"]
        depth = (4 - x[:, N_("n_numbers")]).astype(int)
        touched = set(ei.ravel().tolist())
        # the slide version leaves out the goal node while nothing points to it (it only takes space)
        show = [i for i in range(len(nodes)) if not (only != "forecast" and x[i, N_("is_goal")] == 1 and i not in touched)]
        pos = {}
        for dlev in sorted(set(depth[show])):
            idx = [i for i in show if depth[i] == dlev]
            for r, i in enumerate(idx):
                pos[i] = (dlev * 2.0, -(r - (len(idx) - 1) / 2) * 0.9)
        for k in range(ei.shape[1]):
            u, v = ei[0, k], ei[1, k]
            sub = ea[k, E_("is_subgoal")] == 1
            ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=6, lw=0.8,
                                         color=MUTED if not sub else ORANGE, ls=(0, (2, 1.5)) if sub else "-",
                                         shrinkA=9, shrinkB=9))
        for i, st in enumerate(nodes):
            if i not in pos:
                continue
            cur, goal = x[i, N_("is_current")] == 1, x[i, N_("is_goal")] == 1
            live = x[i, N_("reach24")] == 1
            fc = TEAL if cur else ("white" if live else RED_L)
            ax.text(*pos[i], _fmt_state(st), ha="center", va="center", fontsize=fs(5.3 if only != "graphs" else 6.2),
                    color="white" if cur else INK, bbox=dict(boxstyle="round,pad=0.25", fc=fc,
                                                             ec=GREEN if goal else (BLUE if cur else AXIS), lw=0.8))
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        ax.set_xlim(min(xs) - 0.85, max(xs) + 0.85)
        ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
        import textwrap
        q = quotes[s["n_comments"] - 1].strip().strip('"') if s["n_comments"] else ""
        q = "\n".join(textwrap.wrap(f"\u201c{q}\u201d", 26)[:2])
        ax.set_title(f"after step {s['step']}\n{q}", fontsize=fs(6.5), color=INK2, pad=2, linespacing=1.15)
    if only == "graphs":
        _graph_legend(fig, -0.06, goal=False)
        save(fig, stem)
        return
    if only is None:
        _graph_legend(fig, 0.47, goal=False)
    ax = fig.add_subplot(gs[1, :] if only is None else gs[0, 0])
    style(ax, None, "Step", "P(solve within 3 steps)")
    ax.plot(pr.index, pr.values, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=0.7)
    ax.axhline(threshold, color=RED, lw=0.9, ls=(0, (3, 2)))
    first = pr[(pr < threshold) & (pr.index >= 1)]
    if len(first):
        k = first.index[0]
        ax.annotate(f"hint at step {k}", (k, first.iloc[0]), xytext=(8, 16), textcoords="offset points",
                    fontsize=fs(7), color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    outcome = (f"solved at step {int(att.solve_step)}" if att.correct == 1 else
               f"timed out after {int(att.n_ops)} steps")
    ax.set_title(f"Puzzle {att.puzzle.replace('-', ' ')}: {outcome}; forecast after each step "
                 f"(threshold {threshold:.2f})", loc="left", fontsize=fs(8), color=INK, pad=4)
    ax.set_ylim(0, max(0.6, float(pr.max()) + 0.1))
    ax.set_xticks(list(pr.index))
    save(fig, stem)


def fig_problem():
    """Problem set-up: two attempts on a step axis, the forecast made at step t, and censoring."""
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ax.axis("off")
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-1.55, 3.05)
    t = 3
    rows = [(2.2, "solved", 5, True), (0.95, "timed out", 6, False)]
    for y, lab, n, solved in rows:
        ax.text(0.05, y, lab, ha="left", va="center", fontsize=fs(7.5), color=INK2)
        for k in range(1, n + 1):
            seen = k <= t
            ax.plot(1.9 + k * 0.85, y, "o", ms=7, mfc=BLUE if seen else "white", mec=BLUE if seen else AXIS, mew=1.1)
        xe = 1.9 + (n + 1) * 0.85
        if solved:
            ax.text(xe, y, "24", ha="center", va="center", fontsize=fs(8), color=GREEN, fontweight="bold")
        else:
            ax.text(xe + 0.15, y, "timeout", ha="left", va="center", fontsize=fs(7), color=RED)
            ax.text(xe + 0.15, y - 0.42, "(censored: no solve in\nthe steps that were seen)", ha="left", va="top",
                    fontsize=fs(6.2), color=INK2)
    xt = 1.9 + t * 0.85 + 0.42
    ax.plot([xt, xt], [-0.25, 2.65], color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(1.9 + 0.35, 0.42, "steps 1..t seen", ha="left", va="top", fontsize=fs(7.2), color=BLUE)
    ax.text(xt + 0.15, 2.75, "forecast made after step t", ha="left", va="bottom", fontsize=fs(7.2), color=INK)
    hz = [0.30, 0.22, 0.14, 0.09, 0.06, 0.04]
    for i, h in enumerate(hz):
        ax.add_patch(plt.Rectangle((xt + 0.2 + i * 0.45, -1.45), 0.32, h * 3.0, fc=TEAL if i < 3 else TEAL_M, ec="none"))
    ax.text(xt + 0.25 + 6 * 0.45, -1.1, "P(solve exactly k steps later),\nk = 1..10 + later; dark = within 3",
            ha="left", va="center", fontsize=fs(6.4), color=INK2)
    save(fig, "problem_setup")


# ------------------------------------------------------------------ data and forecast illustrations
def fig_puzzle_difficulty():
    """Share of attempts solved per puzzle (the team's exploratory chart, redrawn at print size)."""
    from src.dataset.load import load_trials
    rate = load_trials().groupby("choices").correct.mean()
    counts, edges = np.histogram(rate, bins=np.linspace(0, 1, 11))
    fig, ax = plt.subplots(figsize=size((3.35, 1.7), (5.2, 3.0)))
    style(ax, None, "Share of attempts that solved the puzzle", "Puzzles")
    ax.bar(edges[:-1] + 0.05, counts, width=0.094, color=TEAL)
    for x, c in zip(edges[:-1] + 0.05, counts):
        ax.text(x, c + 0.6, str(c), ha="center", va="bottom", fontsize=fs(6.8), color=INK2)
    ax.set_xticks(np.linspace(0, 1, 6), [f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    save(fig, "puzzle_difficulty")
    return dict(n_puzzles=int(len(rate)), median=float(rate.median()), below20=int((rate < 0.2).sum()),
                above80=int((rate > 0.8).sum()))


def fig_forecast_bars(pid, trial_index, steps=(1, 3)):
    """The model's forecast distribution for one attempt after two different steps."""
    files = sorted((ROOT / "data/predictions/dist").glob("gnn_full__puzzle_f*.csv.gz"))
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[(d.pid == pid) & (d.trial_index == trial_index)]
    cols = [f"p{k}" for k in range(1, 11)] + ["p_later"]
    stacked = SCALE["dir"] != FIG
    fig, axes = plt.subplots(len(steps) if stacked else 1, 1 if stacked else len(steps),
                             figsize=size((3.4, 1.5), (3.6, 3.3)), sharey=True, sharex=stacked)
    for ax, st in zip(axes, steps):
        p = d[d.step == st][cols].mean().to_numpy()
        style(ax, f"after step {st}", None, None)
        xs = list(range(10)) + [11]
        ax.bar(xs, p, color=[TEAL] * 3 + [TEAL_M] * 8, width=0.72)
        ax.set_xticks(xs, [str(k) for k in range(1, 11)] + ["later"], fontsize=fs(6.5))
        ax.text(0.02, 0.97, f"P(solve within 3) = {p[:3].sum():.2f}", transform=ax.transAxes, ha="left", va="top",
                fontsize=fs(7.2), color=TEAL, fontweight="bold")
        if not stacked or ax is axes[-1]:
            ax.set_xlabel("steps from now", fontsize=fs(7), color=INK2)
        ax.set_ylabel("probability" if (stacked or ax is axes[0]) else "", fontsize=fs(7), color=INK2)
    fig.tight_layout()
    save(fig, "forecast_bars")
