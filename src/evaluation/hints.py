"""Offline hint-timing analysis (feedback item 5: when would hints trigger at different thresholds).

A simulated tutor reads the forecast after every step and gives one hint, the first time the
predicted chance of solving within the next W steps drops below a threshold (never before step
min_step). Per threshold we report:
  unsolved_hinted   share of attempts that ended unsolved that got a hint (hit rate)
  unneeded_hints    share of solved attempts that got a hint and then solved within W steps anyway
  hint_precision    share of hints that were needed (no solve within W steps of the hint)
  median_hint_step  when hints fire
  median_lead       for unsolved attempts: steps left before the timeout when the hint fired
A fixed rule ("hint at step k") is computed the same way as the no-model comparison.
"""
import numpy as np
import pandas as pd


def outcomes(df, score, thresholds, min_step=1):
    """df: rows (attempt, t) sorted by attempt_id then t, with pid, t, time, event.
    score: array aligned with df (lower = more stuck). Returns the attempt table and, per
    threshold, the step and remaining time at the first hint (NaN = no hint)."""
    att = df.groupby("attempt_id", sort=False).agg(pid=("pid", "first"), event=("event", "first"))
    eligible = df["t"].to_numpy() >= min_step
    out = {}
    for tau in thresholds:
        fired = df[eligible & (np.asarray(score) < tau)]
        first = fired.groupby("attempt_id", sort=False)[["t", "time"]].first()
        o = att[[]].join(first, how="left")
        out[tau] = (o["t"].to_numpy(float), o["time"].to_numpy(float))
    return att, out


def _wmean(x, w):
    s = w.sum()
    return np.nan if s == 0 else float((w * x).sum() / s)


def summary(att, outs, W, aw=None):
    """Weighted rates per threshold (aw = attempt weights for the bootstrap; None = all 1)."""
    ev = att["event"].to_numpy()
    aw = np.ones(len(att)) if aw is None else aw
    rows = []
    for tau, (step, left) in outs.items():
        hinted = ~np.isnan(step)
        needed = hinted & ((ev == 0) | (np.nan_to_num(left, nan=0) > W))
        rows.append({"threshold": tau,
                     "unsolved_hinted": _wmean(hinted, aw * (ev == 0)),
                     "unneeded_hints": _wmean(hinted & ~needed, aw * (ev == 1)),
                     "hint_precision": _wmean(needed, aw * hinted),
                     "attempts_hinted": _wmean(hinted, aw)})
    return rows


def medians(att, outs):
    ev = att["event"].to_numpy()
    rows = []
    for tau, (step, left) in outs.items():
        hinted = ~np.isnan(step)
        u = hinted & (ev == 0)
        rows.append({"threshold": tau,
                     "median_hint_step": float(np.median(step[hinted])) if hinted.any() else np.nan,
                     "median_lead": float(np.median(left[u])) if u.any() else np.nan})
    return pd.DataFrame(rows)


def fixed_step_policy(df, steps, min_step=1):
    """The no-model rule 'hint at step k', expressed as a threshold policy on score = -t."""
    att, outs = outcomes(df, -df["t"].to_numpy(float), [-k + 0.5 for k in steps], min_step)
    return att, {k: outs[-k + 0.5] for k in steps}
