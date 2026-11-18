"""
Final evaluation of every model in the shared prediction format (src/dataset/predictions.py).

Covers the proposal feedback:
  1. censoring sensitivity: metrics recomputed with timeouts filled in (solve next step ... never)
  2. participant-level bootstrap: 1,000 resamples of people; paired differences on the same resamples
  4. performance by step position (steps seen 1, 2, ..., 6+)
  5. offline hint analysis: when a tutor would hint at each forecast threshold, vs a fixed-step rule
(3, the LLM-baseline rule, is enforced in src/baselines/llm_baseline.py.)

Metrics are pooled over the 5 test folds. Models trained with several seeds are scored on their
seed-averaged forecast (bootstrap, paired tests) and per seed (mean and SD over seeds).

  python -m src.evaluation.evaluate --scheme puzzle --ref gnn_full
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.dataset.cache import load_dataset
from src.dataset.load import DEFAULT_CODER, ROOT
from src.evaluation import hints as H
from src.evaluation import metrics as M

RESULTS = ROOT / "results"
W = 3
BUCKETS = (1, 2, 3, 4, 5, 6)                 # the last bucket is "6 or more steps seen"
CURVE = ["immediate", "plus2", "plus3", "plus5", "plus10", "never"]
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
FIXED_STEPS = tuple(range(1, 11))
HIGHER_IS_BETTER = {"cindex": True, "auroc": True, "ece": False, "brier": False}


def labels(coder=DEFAULT_CODER):
    snaps, _ = load_dataset(coder)
    return pd.DataFrame([{k: s[k] for k in ("pid", "trial_index", "step", "event", "time_to_event")} for s in snaps])


def load_predictions(paths):
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def seed_average(pred):
    keys = ["model", "scheme", "pid", "trial_index", "step"]
    return pred.groupby(keys, as_index=False).agg(test_fold=("test_fold", "first"), risk=("risk", "mean"),
                                                  p_within3=("p_within3", "mean"), n_seeds=("seed", "nunique"))


class Prepared:
    """Everything about one model's forecasts that stays fixed across bootstrap resamples."""

    def __init__(self, d, detail):
        self.time, self.event = d.time_to_event.to_numpy(float), d.event.to_numpy(int)
        self.risk, self.p = d.risk.to_numpy(float), d.p_within3.to_numpy(float)
        self.rk, self.nr = M.ranks(self.risk)
        self.rp, self.np_ = M.ranks(self.p)
        self.scen = ["censored", "never", "immediate"] + (["plus2", "plus3", "plus5", "plus10"] if detail else [])
        self.times = {s: M.scenario_times(self.time, self.event, s) for s in self.scen}
        self.y = {s: M.event_within(self.time, self.event, W, s) for s in self.scen}
        step = d.step.to_numpy()
        self.buckets = {b: np.flatnonzero(step >= b if b == BUCKETS[-1] else step == b) for b in BUCKETS}
        self.branks = {b: (M.ranks(self.risk[ix]), M.ranks(self.p[ix])) for b, ix in self.buckets.items()}

    def stats(self, w):
        out = {}
        for s in self.scen:
            tt, ee = self.times[s]
            out[f"cindex|{s}"] = M.cindex_ranked(tt, ee, self.rk, self.nr, w)
            out[f"auroc|{s}"] = M.auroc_ranked(self.y[s], self.rp, self.np_, w)
            if s in ("censored", "never", "immediate"):
                out[f"ece|{s}"] = M.ece(self.y[s], self.p, w)
                out[f"brier|{s}"] = M.brier(self.y[s], self.p, w)
        y = self.y["censored"]
        for b, ix in self.buckets.items():
            (rr, nr), (rp, npp) = self.branks[b]
            out[f"cindex|step{b}"] = M.cindex_ranked(self.time[ix], self.event[ix], rr, nr, w[ix])
            out[f"auroc|step{b}"] = M.auroc_ranked(y[ix], rp, npp, w[ix])
            out[f"ece|step{b}"] = M.ece(y[ix], self.p[ix], w[ix])
        return out


def _ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size else (np.nan, np.nan)


def evaluate(lab, pred, ref=None, detail=(), n_boot=1000, seed=552, hint_models=()):
    """lab: labels table; pred: seed-averaged predictions of one scheme (several models).
    Returns metrics, paired differences vs ref, hint table and the merged data."""
    models = list(dict.fromkeys(pred.model))
    data = {}
    for m in models:
        d = pred[pred.model == m].merge(lab, on=["pid", "trial_index", "step"], how="inner", validate="one_to_one")
        data[m] = d.sort_values(["pid", "trial_index", "step"]).reset_index(drop=True)
    keys = data[models[0]][["pid", "trial_index", "step"]]
    for m in models[1:]:
        if not keys.equals(data[m][["pid", "trial_index", "step"]]):
            raise ValueError(f"{m} does not cover the same snapshots as {models[0]}")
    d0 = data[models[0]]
    pid_code, pids = pd.factorize(d0.pid)
    G = len(pids)
    prep = {m: Prepared(data[m], m in detail) for m in models}

    def frame(d):
        return pd.DataFrame({"attempt_id": d.pid + ":" + d.trial_index.astype(str), "pid": d.pid, "t": d.step,
                             "time": d.time_to_event, "event": d.event})

    policies = {m: H.outcomes(frame(data[m]), data[m].p_within3.to_numpy(), THRESHOLDS)[1] for m in hint_models}
    att, policies["fixed_step"] = H.fixed_step_policy(frame(d0), FIXED_STEPS)
    att_code = pd.Index(pids).get_indexer(att.pid)

    point = {m: prep[m].stats(np.ones(len(d0))) for m in models}
    hint_point = {p: H.summary(att, o, W) for p, o in policies.items()}
    rng = np.random.default_rng(seed)
    boots = {m: [] for m in models}
    hint_boot = {p: [] for p in policies}
    for _ in range(n_boot):
        draws = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        w = draws[pid_code]
        for m in models:
            boots[m].append(prep[m].stats(w))
        for p, o in policies.items():
            hint_boot[p].append(H.summary(att, o, W, draws[att_code]))
    boots = {m: pd.DataFrame(v) for m, v in boots.items()}

    rows = []
    for m in models:
        for key, val in point[m].items():
            metric, where = key.split("|")
            lo, hi = _ci(boots[m][key])
            rows.append(dict(model=m, metric=metric, where=where, estimate=val, ci_low=lo, ci_high=hi))
    table = pd.DataFrame(rows)

    paired = []
    if ref in models:
        for m in models:
            if m == ref:
                continue
            for key in point[m]:
                if key not in point[ref]:
                    continue
                metric, where = key.split("|")
                diff = (boots[ref][key] - boots[m][key]).dropna()   # reference minus model
                lo, hi = _ci(diff)
                worse = (diff <= 0) if HIGHER_IS_BETTER[metric] else (diff >= 0)
                paired.append(dict(ref=ref, model=m, metric=metric, where=where,
                                   ref_minus_model=point[ref][key] - point[m][key], ci_low=lo, ci_high=hi,
                                   p_one_sided=float(worse.mean()) if diff.size else np.nan))

    hints = []
    for p, pts in hint_point.items():
        med = H.medians(att, policies[p]).set_index("threshold")
        for i, r in enumerate(pts):
            row = dict(policy=p, threshold=r["threshold"])
            for k in ("unsolved_hinted", "unneeded_hints", "hint_precision", "attempts_hinted"):
                lo, hi = _ci([b[i][k] for b in hint_boot[p]])
                row.update({k: r[k], f"{k}_lo": lo, f"{k}_hi": hi})
            row.update(med.loc[r["threshold"]].to_dict())
            hints.append(row)
    return table, pd.DataFrame(paired), pd.DataFrame(hints), data


def per_seed(lab, pred_all):
    """Pooled C-index / AUROC / ECE per seed, then mean and SD over seeds."""
    rows = []
    for (m, sc, sd), g in pred_all.groupby(["model", "scheme", "seed"]):
        d = g.merge(lab, on=["pid", "trial_index", "step"], how="inner")
        y = M.event_within(d.time_to_event, d.event, W)
        rows.append(dict(model=m, scheme=sc, seed=sd, cindex=M.cindex(d.time_to_event, d.event, d.risk),
                         auroc=M.auroc(y, d.p_within3), ece=M.ece(y, d.p_within3), brier=M.brier(y, d.p_within3)))
    per = pd.DataFrame(rows)
    agg = per.groupby(["model", "scheme"]).agg(n_seeds=("seed", "nunique"),
                                               **{f"{k}_{s}": (k, s) for k in ("cindex", "auroc", "ece", "brier")
                                                  for s in ("mean", "std")}).reset_index()
    return per, agg


def per_fold(lab, pred_all):
    """Team convention (src/dataset/quick_eval.py): metric per test fold, averaged over folds."""
    rows = []
    for (m, sc, f, sd), g in pred_all.groupby(["model", "scheme", "test_fold", "seed"]):
        d = g.merge(lab, on=["pid", "trial_index", "step"], how="inner")
        y = M.event_within(d.time_to_event, d.event, W)
        rows.append(dict(model=m, scheme=sc, fold=f, seed=sd, cindex=M.cindex(d.time_to_event, d.event, d.risk),
                         auroc=M.auroc(y, d.p_within3)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="puzzle")
    ap.add_argument("--preds", nargs="+", default=None, help="prediction CSVs (default: data/predictions/*.csv)")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--ref", default="gnn_full")
    ap.add_argument("--detail", nargs="*", default=None, help="models that get the full censoring curve")
    ap.add_argument("--hint-models", nargs="*", default=None)
    ap.add_argument("--coder", default=DEFAULT_CODER)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--name", default=None)
    ap.add_argument("--exclude-flagged", action="store_true",
                    help="sensitivity: drop attempts whose coded graph reaches 24 without a recorded solve, "
                         "or whose solve was never said aloud")
    a = ap.parse_args()

    paths = a.preds or sorted((ROOT / "data/predictions").glob("*.csv"))
    pred_all = load_predictions(paths)
    pred_all = pred_all[pred_all.scheme == a.scheme]
    if a.models:
        pred_all = pred_all[pred_all.model.isin(a.models)]
    lab = labels(a.coder)
    if a.exclude_flagged:
        from src.dataset.cache import load_attempts
        att = load_attempts(a.coder)
        bad = att[att["flags"].fillna("").astype(str) != ""]
        bad = set(zip(bad.pid, bad.trial_index))
        lab = lab[[k not in bad for k in zip(lab.pid, lab.trial_index)]]
    pred = seed_average(pred_all)
    order = a.models or sorted(pred.model.unique(), key=lambda m: (m != a.ref, m))
    pred = pd.concat([pred[pred.model == m] for m in order], ignore_index=True)
    common = set.intersection(*[set(zip(g.pid, g.trial_index, g.step)) for _, g in pred.groupby("model")])
    key = list(zip(pred.pid, pred.trial_index, pred.step))
    pred = pred[[k in common for k in key]]

    detail = a.detail if a.detail is not None else [a.ref]
    hint_models = a.hint_models if a.hint_models is not None else [a.ref]
    table, paired, hints, data = evaluate(lab, pred, a.ref, detail, a.boot, hint_models=hint_models)
    seeds, seed_agg = per_seed(lab, pred_all[pred_all.model.isin(order)])
    folds = per_fold(lab, pred_all[pred_all.model.isin(order)])

    out = RESULTS / (a.name or a.scheme)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    hints.to_csv(out / "hints.csv", index=False)
    seed_agg.to_csv(out / "seeds.csv", index=False)
    folds.to_csv(out / "per_fold.csv", index=False)
    d0 = data[order[0]]
    (out / "run_info.json").write_text(json.dumps(dict(
        scheme=a.scheme, coder=a.coder, models=order, reference=a.ref, n_boot=a.boot,
        snapshots=int(len(d0)), attempts=int(d0.groupby(["pid", "trial_index"]).ngroups),
        participants=int(d0.pid.nunique()), events=int(d0.event.sum())), indent=1))
    show = table[(table["where"] == "censored")].pivot(index="model", columns="metric", values="estimate").loc[order]
    print(show.round(4).to_string())
    if not paired.empty:
        print(paired[paired["where"] == "censored"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
