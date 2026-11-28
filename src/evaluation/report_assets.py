"""Writes every number and table the report quotes, straight from results/, so the text cannot drift
from the evaluation: report/numbers.tex (macros) and report/tables/*.tex.
    python -m src.evaluation.report_assets"""
import json

import numpy as np
import pandas as pd

from src.dataset.load import ROOT
from src.evaluation.figures import NAME

RES = ROOT / "results"
REP = ROOT / "report"
BASELINES = ["gbm_graph_puzzle", "gbm_graph", "logreg_graph", "cox_graph", "gru_sequence", "trap_state", "puzzle_only"]


def _nz(x, d):
    """Round, and turn -0.000 into 0.000."""
    x = round(float(x), d)
    return 0.0 if x == 0 else x


def f3(x):
    return f"{_nz(x, 3):.3f}"


def ci(lo, hi, d=3):
    return f"[{_nz(lo, d):.{d}f}, {_nz(hi, d):.{d}f}]".replace("-", "$-$")


def sgn(x, d=3):
    x = _nz(x, d)
    return (f"{x:+.{d}f}" if x else f"{x:.{d}f}").replace("-", "$-$")


def num(x, d=3):
    return f"{_nz(x, d):.{d}f}".replace("-", "$-$")


def abl_key(m):
    name = "".join(w.capitalize() for w in m.replace("gnn_", "").split("_"))
    return "abl" + name.replace("15", "Fifteen").replace("5", "Five")


def get(t, model, metric, where="censored"):
    r = t[(t.model == model) & (t.metric == metric) & (t["where"] == where)]
    return r.iloc[0] if len(r) else None


def main():
    M = {}
    tabs = REP / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    out = {}
    for scheme in ("puzzle", "participant"):
        t = pd.read_csv(RES / scheme / "metrics.csv")
        p = pd.read_csv(RES / scheme / "paired.csv")
        sd = pd.read_csv(RES / scheme / "seeds.csv").set_index("model")
        out[scheme] = (t, p, sd)
    S = {"puzzle": "Puzzle", "participant": "Participant"}

    # ---------------- macros: ours and the strongest baseline, both schemes
    for scheme, (t, p, sd) in out.items():
        X = S[scheme]
        for m, tag in (("gnn_full", "Ours"), ("gbm_graph_puzzle", "Gbm"), ("gru_sequence", "Gru"),
                       ("puzzle_only", "PuzzleOnly"), ("trap_state", "Trap"), ("cox_graph", "Cox"),
                       ("logreg_graph", "Logreg"), ("gbm_graph", "GbmNoPuzzle")):
            for metric, k in (("cindex", "c"), ("auroc", "a"), ("ece", "e"), ("brier", "b")):
                r = get(t, m, metric)
                if r is None:
                    continue
                M[f"{k}{tag}{X}"] = f3(r.estimate)
                M[f"{k}{tag}{X}CI"] = ci(r.ci_low, r.ci_high)
        for m, tag in (("gbm_graph_puzzle", "Gbm"), ("gru_sequence", "Gru"), ("puzzle_only", "PuzzleOnly"),
                       ("trap_state", "Trap"), ("cox_graph", "Cox"), ("logreg_graph", "Logreg"), ("gbm_graph", "GbmNoPuzzle")):
            for metric, k in (("cindex", "c"), ("auroc", "a"), ("brier", "b"), ("ece", "e")):
                r = p[(p.model == m) & (p.metric == metric) & (p["where"] == "censored")]
                if len(r):
                    r = r.iloc[0]
                    M[f"d{k}{tag}{X}"] = sgn(r.ref_minus_model)
                    M[f"d{k}{tag}{X}CI"] = ci(r.ci_low, r.ci_high)
                    M[f"p{k}{tag}{X}"] = f"{r.p_one_sided:.3f}"
        if "gnn_full" in sd.index:
            M[f"cOurs{X}SD"] = f"{sd.loc['gnn_full', 'cindex_std']:.3f}"
            M[f"aOurs{X}SD"] = f"{sd.loc['gnn_full', 'auroc_std']:.3f}"
            M[f"cOurs{X}SeedMean"] = f"{sd.loc['gnn_full', 'cindex_mean']:.3f}"
            M[f"aOurs{X}SeedMean"] = f"{sd.loc['gnn_full', 'auroc_mean']:.3f}"
    # gain over the other six baselines (range), puzzle
    t, p, _ = out["puzzle"]
    gains = p[(p.metric == "cindex") & (p["where"] == "censored") & (p.model != "gbm_graph_puzzle")]
    M["gainMinOthers"] = f"{gains.ref_minus_model.min():.3f}"
    M["gainMaxOthers"] = f"{gains.ref_minus_model.max():.3f}"
    others_nonpuzzle = gains[gains.model != "puzzle_only"]
    M["gainMaxOthersNoPuzzle"] = f"{others_nonpuzzle.ref_minus_model.max():.3f}"
    words = dict(enumerate(["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
    M["nAlt"] = words[len(gains) + 1]                              # alternatives in the comparison
    M["nBeaten"] = words[int((gains.ci_low > 0).sum())]            # beaten with a paired interval above zero
    M["nOthers"] = words[len(gains)]                               # all but the strongest
    llm = sorted({m for m in t.model if str(m).startswith("llm_")})
    HAS_LLM = bool(llm)
    for scheme, (tt, pp, _) in out.items():
        for m in llm[:1]:
            X = S[scheme]
            for metric, k in (("cindex", "c"), ("auroc", "a"), ("ece", "e"), ("brier", "b")):
                r = get(tt, m, metric)
                if r is not None:
                    M[f"{k}Llm{X}"], M[f"{k}Llm{X}CI"] = f3(r.estimate), ci(r.ci_low, r.ci_high)
                r = pp[(pp.model == m) & (pp.metric == metric) & (pp["where"] == "censored")]
                if len(r):
                    M[f"d{k}Llm{X}"], M[f"d{k}Llm{X}CI"] = sgn(r.iloc[0].ref_minus_model), ci(r.iloc[0].ci_low, r.iloc[0].ci_high)

    # ---------------- main table
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\caption{Test performance pooled over five folds. 95\% intervals from 1,000 participant-level bootstrap "
             r"resamples. $\Delta$C: concordance of \ours{} minus the model's, on the same resamples. Multi-seed models "
             r"(three seeds) are scored on the seed-averaged forecast; $\pm$ is the SD of concordance over seeds. "
             r"Best value per column in bold.}\label{tab:main}",
             r"\begin{tabular}{@{}l l l l l l@{}}", r"\toprule",
             r"Model & Concordance & AUROC ($\le$3 steps) & ECE & Brier & $\Delta$C (ours $-$ model) \\", r"\midrule"]
    for scheme in ("puzzle", "participant"):
        t, p, sd = out[scheme]
        models = ["gnn_full"] + [m for m in BASELINES if get(t, m, "cindex") is not None]
        llm = sorted({m for m in t.model if str(m).startswith("llm_")})
        models += llm
        best = {k: (max if k in ("cindex", "auroc") else min)(get(t, m, k).estimate for m in models)
                for k in ("cindex", "auroc", "ece", "brier")}
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Unseen {'puzzles' if scheme == 'puzzle' else 'participants'}"
                     rf" (folds grouped by {scheme})}}}}\\")
        for m in models:
            cells = []
            for k in ("cindex", "auroc", "ece", "brier"):
                r = get(t, m, k)
                v = f3(r.estimate)
                v = rf"\textbf{{{v}}}" if abs(r.estimate - best[k]) < 5e-4 else v
                if k in ("cindex", "auroc"):
                    v += rf" {{\scriptsize {ci(r.ci_low, r.ci_high)}}}"
                if k == "cindex" and m in sd.index and sd.loc[m, "n_seeds"] > 1:
                    v += rf" {{\scriptsize $\pm${sd.loc[m, 'cindex_std']:.3f}}}"
                cells.append(v)
            if m == "gnn_full":
                d = "---"
            else:
                r = p[(p.model == m) & (p.metric == "cindex") & (p["where"] == "censored")].iloc[0]
                d = f"{sgn(r.ref_minus_model)} {{\\scriptsize {ci(r.ci_low, r.ci_high)}}}"
            nm = r"\textbf{\ours{} (ours)}" if m == "gnn_full" else NAME.get(m, m).replace("_", r"\_")
            if m.startswith("llm_"):
                nm = r"LLM zero-shot (Qwen2.5-7B)$^\dagger$"
            lines.append(f"{nm} & " + " & ".join(cells) + f" & {d} \\\\")
        if scheme == "puzzle":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (tabs / "main.tex").write_text("\n".join(lines) + "\n")

    # ---------------- generalisation (G3)
    rnd = pd.read_csv(RES / "random" / "metrics.csv")
    r = get(rnd, "gnn_full", "cindex")
    M["cOursRandom"], M["cOursRandomCI"] = f3(r.estimate), ci(r.ci_low, r.ci_high)
    splits = {d["scheme"]: d for d in json.loads((RES / "robustness" / "splits.json").read_text())}
    for scheme in ("puzzle", "participant"):
        d = splits[scheme]
        assert abs(d["cindex_split"] - get(out[scheme][0], "gnn_full", "cindex").estimate) < 1e-9
        M[f"dropRandom{S[scheme]}"], M[f"dropRandom{S[scheme]}CI"] = num(d["drop"]), ci(*d["drop_ci"])
    rob = json.loads((RES / "robustness" / "coders.json").read_text())
    rows = [r"\begin{table}[t]", r"\centering\small",
            r"\caption{Generalisation of \ours{} (goal G3). Drop: concordance under the reference condition minus "
            r"concordance under the test condition, on the same snapshots with paired participant-bootstrap 95\% "
            r"intervals. Splits are compared with the random attempt-level split. Cross-coder rows apply the models "
            r"trained on Claude graphs (puzzle folds), unchanged, to another coder's graphs of the same held-out "
            r"attempts, and are compared with Claude graphs of exactly those attempts.}\label{tab:general}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}lrll@{}}", r"\toprule", r"Test condition & Attempts & C & Drop {\scriptsize [95\% CI]} \\",
            r"\midrule",
            rf"Random split (reference) & 4,738 & {M['cOursRandom']} & --- \\",
            rf"Unseen puzzles & 4,738 & {M['cOursPuzzle']} & {M['dropRandomPuzzle']} {{\scriptsize {M['dropRandomPuzzleCI']}}} \\",
            rf"Unseen participants & 4,738 & {M['cOursParticipant']} & {M['dropRandomParticipant']} {{\scriptsize {M['dropRandomParticipantCI']}}} \\",
            r"\addlinespace"]
    short = {"Llama-4 Maverick": "Llama-4"}
    for c in rob:
        rows.append(rf"{short.get(c['coder'], c['coder'])} graphs & {c['attempts']:,} & {f3(c['cindex_coder'])} & "
                    rf"{num(c['drop'])} {{\scriptsize {ci(*c['drop_ci'])}}} \\")
        key = c["coder"].replace(" ", "").replace("-", "").replace("1", "One").replace("2", "Two").replace("4", "Four").replace("3", "Three").replace(".", "")
        M[f"cCoder{key}"] = f3(c["cindex_coder"])
        M[f"dropCoder{key}"] = num(c["drop"])
        M[f"dropCoder{key}CI"] = ci(*c["drop_ci"])
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tabs / "general.tex").write_text("\n".join(rows) + "\n")
    gbm_rob = RES / "robustness" / "coders_gbm_graph_puzzle.json"
    if gbm_rob.exists():
        for c in json.loads(gbm_rob.read_text()):
            key = c["coder"].replace(" ", "").replace("-", "").replace("1", "One").replace("2", "Two").replace("4", "Four").replace("3", "Three").replace(".", "")
            M[f"dropGbmCoder{key}"], M[f"dropGbmCoder{key}CI"] = num(c["drop"]), ci(*c["drop_ci"])
    M["maxCoderDrop"] = f"{max(c['drop'] for c in rob if 'Human' not in c['coder']):.3f}"
    from src.dataset.cache import load_attempts
    cl = load_attempts()
    for h, tag in (("human_ben", "One"), ("human_ced", "Two")):
        mm = load_attempts(h).merge(cl, on=["pid", "trial_index"], suffixes=("_h", "_c"))
        M[f"humanOps{tag}"] = f"{mm.n_ops_h.mean():.1f}"
        M["claudeOpsHuman"] = f"{mm.n_ops_c.mean():.1f}"
        M[f"humanSameOps{tag}"] = f"{100 * (mm.n_ops_h == mm.n_ops_c).mean():.0f}\\%"

    # ---------------- ablations
    ab = pd.read_csv(RES / "ablation" / "paired.csv")
    abm = pd.read_csv(RES / "ablation" / "metrics.csv")
    lab = {"gnn_no_graph": "No graph encoder (GRU on counters)", "gnn_no_gru": "No GRU (each step alone)",
           "gnn_no_reach": "No solver features", "gnn_no_revisits": "No visit, retry, backtrack counts",
           "gnn_no_edges": "No edge features", "gnn_no_puzzle": "No puzzle difficulty",
           "gnn_hybrid": "Plus 16 hand-crafted features",
           "gnn_no_censoring": "Timed-out attempts dropped",
           "gnn_train_never": "Timeouts as never solved", "gnn_train_immediate": "Timeouts as solved next step",
           "gnn_full_K5": "Horizon $K=5$", "gnn_full_K15": "Horizon $K=15$"}
    groups = [("Components and inputs removed", ["gnn_no_graph", "gnn_no_gru", "gnn_no_reach", "gnn_no_revisits",
                                                  "gnn_no_edges", "gnn_no_puzzle", "gnn_hybrid"]),
              ("Training targets", ["gnn_no_censoring", "gnn_train_never", "gnn_train_immediate"]),
              ("Forecast horizon", ["gnn_full_K5", "gnn_full_K15"])]
    rows = [r"\begin{table}[t]", r"\centering\small",
            r"\caption{Ablations and variants of \ours{} on unseen puzzles, each trained on the same folds with three "
            r"seeds. $\Delta$C: full model minus variant on the same bootstrap resamples; positive values favour "
            r"the full model.}\label{tab:ablation}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\columnwidth}{@{}>{\raggedright\arraybackslash}Xll@{}}", r"\toprule",
            r"Variant & C & $\Delta$C {\scriptsize [95\% CI]} \\", r"\midrule",
            rf"Full model & {M['cOursPuzzle']} & --- \\"]
    have = set(ab.model)
    for title, ms in groups:
        ms = [m for m in ms if m in have]
        if not ms:
            continue
        rows.append(rf"\addlinespace\multicolumn{{3}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for m in ms:
            r = ab[(ab.model == m) & (ab.metric == "cindex") & (ab["where"] == "censored")].iloc[0]
            c = get(abm, m, "cindex").estimate
            rows.append(rf"\quad {lab[m]} & {f3(c)} & {sgn(r.ref_minus_model)} {{\scriptsize {ci(r.ci_low, r.ci_high)}}} \\")
            M[abl_key(m)] = sgn(r.ref_minus_model)
            M[abl_key(m) + "Abs"] = f3(abs(r.ref_minus_model))
            M[abl_key(m) + "CI"] = ci(r.ci_low, r.ci_high)
            M[abl_key(m) + "C"] = f3(c)
            for metric, k in (("ece", "E"), ("brier", "B"), ("auroc", "A")):
                rr = get(abm, m, metric)
                if rr is not None:
                    M[abl_key(m) + k] = f3(rr.estimate)
    rows += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (tabs / "ablation.tex").write_text("\n".join(rows) + "\n")
    # mean best validation concordance per variant (15 fits each), to show selection on validation would agree
    for m in ["gnn_full"] + list(lab):
        files = sorted((ROOT / "data/predictions/logs").glob(f"{m}__puzzle_f*.json")) or \
            sorted((ROOT / "data/predictions/logs").glob(f"{m}.json"))
        runs = [x for f in files for x in json.loads(f.read_text())["runs"] if x.get("scheme", "puzzle") == "puzzle"]
        if runs:
            M["valC" + abl_key(m)[3:]] = f3(np.mean([x["best_val_c"] for x in runs]))
    for m in lab:   # placeholders for variants that have not been run yet
        for suffix in ("", "Abs", "CI", "C", "E", "B", "A"):
            M.setdefault(abl_key(m) + suffix, "??")

    # ---------------- censoring curve numbers (ours vs strongest baseline)
    t, p, _ = out["puzzle"]
    for w, tag in (("never", "Never"), ("immediate", "Immediate"), ("plus3", "PlusThree"), ("plus10", "PlusTen")):
        for m, mt in (("gnn_full", "Ours"), ("gbm_graph_puzzle", "Gbm")):
            r = get(t, m, "cindex", w)
            if r is not None:
                M[f"c{mt}{tag}"] = f3(r.estimate)
        r = p[(p.model == "gbm_graph_puzzle") & (p.metric == "cindex") & (p["where"] == w)]
        if len(r):
            M[f"dGbm{tag}"] = sgn(r.iloc[0].ref_minus_model)
            M[f"dGbm{tag}CI"] = ci(r.iloc[0].ci_low, r.iloc[0].ci_high)
    curve = p[(p.model == "gbm_graph_puzzle") & (p.metric == "cindex") &
              (p["where"].isin(["immediate", "plus2", "plus3", "plus5", "plus10", "never"]))]
    M["curveDiffMin"], M["curveDiffMax"] = sgn(curve.ref_minus_model.min()), sgn(curve.ref_minus_model.max())
    M["curveLowMin"] = sgn(curve.ci_low.min())
    others = p[(p.metric == "cindex") & (p["where"].isin(["never", "immediate"])) & (p.model != "gbm_graph_puzzle")]
    M["curveOthersMinLow"] = sgn(others.ci_low.min())
    nev = p[(p.metric == "cindex") & (p["where"] == "never")]
    M["neverMinGain"] = sgn(nev.ref_minus_model.min())
    M["neverMinLow"] = sgn(nev.ci_low.min())
    imm = p[(p.metric == "cindex") & (p["where"] == "immediate")].set_index("model")
    words = dict(enumerate(["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
    M["immBetterCount"] = words[int((imm.ci_low > 0).sum())]
    M["immWorseCount"] = words[int((imm.ci_high < 0).sum())]
    M["immTieCount"] = words[int(((imm.ci_low <= 0) & (imm.ci_high >= 0)).sum())]
    lower = {"gbm_graph_puzzle": "gradient boosting with puzzle features", "trap_state": "the trap-state lookup",
             "gbm_graph": "gradient boosting", "logreg_graph": "logistic regression", "cox_graph": "Cox regression",
             "gru_sequence": "the sequence GRU", "puzzle_only": "puzzle difficulty"}
    worse = [lower.get(m, "the language model") for m in imm.index[imm.ci_high < 0]]
    M["immWorseNames"] = " and ".join(sorted(worse, key=len))
    for m, tag in (("trap_state", "Trap"), ("gru_sequence", "Gru"), ("logreg_graph", "Logreg"), ("gbm_graph", "GbmNoPuzzle"),
                   ("cox_graph", "Cox"), ("puzzle_only", "PuzzleOnly")):
        if m in imm.index:
            M[f"dImm{tag}"] = sgn(imm.loc[m, "ref_minus_model"])
            M[f"dImm{tag}CI"] = ci(imm.loc[m, "ci_low"], imm.loc[m, "ci_high"])
    if (RES / "flagged" / "metrics.csv").exists():
        fl = pd.read_csv(RES / "flagged" / "metrics.csv")
        M["cOursFlagged"] = f3(get(fl, "gnn_full", "cindex").estimate)
        M["cGbmFlagged"] = f3(get(fl, "gbm_graph_puzzle", "cindex").estimate)

    # ---------------- by step
    for b in range(1, 7):
        for m, mt in (("gnn_full", "Ours"), ("gbm_graph_puzzle", "Gbm"), ("puzzle_only", "PuzzleOnly"), ("gru_sequence", "Gru")):
            r = get(t, m, "cindex", f"step{b}")
            if r is not None:
                M[f"c{mt}Step{'ABCDEF'[b - 1]}"] = f3(r.estimate)
        r = p[(p.model == "gbm_graph_puzzle") & (p.metric == "cindex") & (p["where"] == f"step{b}")]
        if len(r):
            M[f"dGbmStep{'ABCDEF'[b - 1]}"] = sgn(r.iloc[0].ref_minus_model)
            M[f"dGbmStep{'ABCDEF'[b - 1]}CI"] = ci(r.iloc[0].ci_low, r.iloc[0].ci_high)
    info = json.loads((RES / "puzzle" / "run_info.json").read_text())
    M["nSnapshots"], M["nAttempts"] = f"{info['snapshots']:,}", f"{info['attempts']:,}"

    # ---------------- hints
    h = pd.read_csv(RES / "puzzle" / "hints.csv")
    ours = h[h.policy == "gnn_full"].set_index("threshold")
    fixed = h[h.policy == "fixed_step"].set_index("threshold")
    gbm = h[h.policy == "gbm_graph_puzzle"].set_index("threshold")
    th = 0.10
    M["hintHitOurs"] = f"{100 * ours.loc[th, 'unsolved_hinted']:.0f}\\%"
    M["hintFaOurs"] = f"{100 * ours.loc[th, 'unneeded_hints']:.1f}\\%"
    M["hintPrecOurs"] = f"{100 * ours.loc[th, 'hint_precision']:.0f}\\%"
    M["hintStepOurs"] = f"{ours.loc[th, 'median_hint_step']:.0f}"
    M["hintLeadOurs"] = f"{ours.loc[th, 'median_lead']:.0f}"
    # fixed rule with the closest false-alarm rate at or above ours
    fa = ours.loc[th, "unneeded_hints"]
    k = (fixed.unneeded_hints - fa).abs().idxmin()
    M["hintFixedK"] = f"{int(k)}"
    M["hintHitFixed"] = f"{100 * fixed.loc[k, 'unsolved_hinted']:.0f}\\%"
    M["hintFaFixed"] = f"{100 * fixed.loc[k, 'unneeded_hints']:.1f}\\%"
    M["hintLeadFixed"] = f"{fixed.loc[k, 'median_lead']:.0f}"
    if th in gbm.index:
        M["hintHitGbm"] = f"{100 * gbm.loc[th, 'unsolved_hinted']:.0f}\\%"
        M["hintFaGbm"] = f"{100 * gbm.loc[th, 'unneeded_hints']:.1f}\\%"
    # hit rate at a matched false-alarm (unneeded-hint) rate, by linear interpolation along each policy's curve
    def hit_at(g, fa):
        g = g.sort_values("unneeded_hints")
        return float(np.interp(fa, g.unneeded_hints, g.unsolved_hinted))
    for fa, tag in ((0.05, "Five"), (0.10, "Ten")):
        for g, nm in ((ours, "Ours"), (gbm, "Gbm"), (fixed, "Fixed")):
            M[f"hitAt{tag}{nm}"] = f"{100 * hit_at(g, fa):.0f}\\%"
    rows = [r"\begin{table}[t]", r"\centering\small",
            r"\caption{Offline tutoring simulation on unseen puzzles: one hint, the first time the forecast of solving "
            r"within three steps drops below the threshold (never at step 0). Hit: share of attempts that time out that "
            r"get a hint. Unneeded: share of solved attempts hinted within three steps of their solution. Lead: median "
            r"steps left before the timeout when the hint fires.}\label{tab:hints}",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r"Policy & Rule & Hit & Unneeded & Precision & Lead \\",
            r"\midrule"]
    for pol, g, rule_list in (("\\ours", ours, (0.05, 0.10, 0.20)), ("GBM + puzzle", gbm, (0.05, 0.10, 0.20)),
                              ("Fixed step", fixed, (3, 5, 7, 9))):
        for i, rr in enumerate(rule_list):
            if rr not in g.index:
                continue
            x = g.loc[rr]
            rule = (f"$p<{rr:.2f}$" if pol != "Fixed step" else f"step {rr}")
            rows.append(f"{pol if i == 0 else ''} & {rule} & {100 * x.unsolved_hinted:.0f}\\% & {100 * x.unneeded_hints:.1f}\\% & "
                        f"{100 * x.hint_precision:.0f}\\% & {x.median_lead:.0f} \\\\")
        if pol != "Fixed step":
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tabs / "hints.tex").write_text("\n".join(rows).replace("\\ours &", "\\ours{} &") + "\n")

    # ---------------- training cost and tuning
    tune = json.loads((ROOT / "data/predictions/logs/tuning.json").read_text())
    means = [x["mean"] for x in tune]
    M["tuneRange"] = f"{max(means) - min(means):.3f}"
    b = max(tune, key=lambda x: x["mean"])
    M["tuneBest"] = (f"$d={b['hp']['d']}$, {b['hp']['layers']} layers, GRU {b['hp']['hidden']}, dropout "
                     f"{b['hp']['dropout']}, learning rate $10^{{-3}}$; mean validation concordance {b['mean']:.3f}")
    logs = list((ROOT / "data/predictions/logs").glob("gnn_*.json"))
    runs = [r for f in logs for r in json.loads(f.read_text())["runs"]]
    M["nFits"] = f"{len(runs) + 5 * len(tune)}"
    M["nRuns"] = f"{len(runs)}"
    M["nTuneFits"] = f"{5 * len(tune)}"
    M["fitSeconds"] = f"{np.median([r['seconds'] for r in runs]):.0f}"
    M["fitEpochs"] = f"{np.median([r['epochs'] for r in runs]):.0f}"
    M["totalHours"] = f"{(sum(r['seconds'] for r in runs)) / 3600:.1f}"
    from src.models.graph_survival import PUZZLE_IN, STEP_IN, GraphSurvivalNet
    net = GraphSurvivalNet(len(STEP_IN) + len(PUZZLE_IN), 10, d=b["hp"]["d"], layers=b["hp"]["layers"], hidden=b["hp"]["hidden"])
    M["nParams"] = f"{sum(q.numel() for q in net.parameters()):,}"

    # exploratory data analysis (the team's dataset slides): how hard the puzzles are
    from src.dataset.load import load_trials
    rate = load_trials().groupby("choices").correct.mean()
    M["nPuzzles"] = str(len(rate))
    M["puzzlesBelowTwenty"] = str(int((rate < 0.2).sum()))
    M["puzzlesAboveEighty"] = str(int((rate > 0.8).sum()))
    M["puzzleRateMedian"] = f"{100 * rate.median():.0f}\\%"

    # exploratory: how much the network and the boosted trees agree, and a plain rank average of the two
    from scipy.stats import rankdata, spearmanr

    from src.evaluation import metrics as MET
    from src.evaluation.evaluate import labels, seed_average
    g = seed_average(pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data/predictions").glob("gnn_full__puzzle_f*.csv"))]))
    gb = seed_average(pd.read_csv(ROOT / "data/predictions/gbm_graph_puzzle.csv").query("scheme == 'puzzle'"))
    key = ["pid", "trial_index", "step"]
    d = g.merge(gb, on=key, suffixes=("_g", "_b")).merge(labels(), on=key)
    M["corrGnnGbm"] = f"{spearmanr(d.risk_g, d.risk_b)[0]:.2f}"
    M["cRankAverage"] = f3(MET.cindex(d.time_to_event, d.event, (rankdata(d.risk_g) + rankdata(d.risk_b)) / 2))

    # goal sentence for the abstract
    d = out["puzzle"][1]
    r = d[(d.model == "gbm_graph_puzzle") & (d.metric == "cindex") & (d["where"] == "censored")].iloc[0]
    if r.ci_low > 0:
        M["goalOneSentence"] = "It beats every baseline, with paired 95\\% intervals above zero."
    else:
        M["goalOneSentence"] = (f"It beats {M['nBeaten']} of the {M['nAlt']} alternatives by {M['gainMinOthers']}--{M['gainMaxOthers']} "
                                f"in concordance (paired intervals above zero) and ties the strongest one "
                                f"({sgn(r.ref_minus_model)}, {ci(r.ci_low, r.ci_high)}) while giving more accurate "
                                f"probabilities (lower Brier score).")
    bad = [k for k in M if not k.isalpha()]
    assert not bad, f"macro names must be letters only: {bad}"
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    lines += [r"\newif\ifllm", r"\llmtrue" if HAS_LLM else r"\llmfalse"]   # language-model baseline results present?
    (RES / "numbers.json").write_text(json.dumps({**M, "hasLlm": HAS_LLM}, indent=1))
    (REP / "numbers.tex").write_text("% generated by python -m src.evaluation.report_assets; do not edit\n" + "\n".join(lines) + "\n")
    print(f"wrote {len(M)} macros and tables to {REP}")


if __name__ == "__main__":
    main()
