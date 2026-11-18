"""Metrics, numpy only. Every metric takes optional frequency weights w, so the participant
bootstrap can reweight rows instead of copying them (same numbers, much faster).

Censoring scenarios implement the sensitivity analysis from the feedback. Survival models assume
censoring is unrelated to the outcome, but a timeout probably means the person was struggling.
So every metric is also computed with the timeouts filled in under an explicit assumption:
  "immediate" - a timed-out attempt would have solved on the very next step
  "plusD"     - it would have solved D steps after the last step we saw (D = 2, 3, 5, 10)
  "never"     - it would never have solved
"immediate" and "never" are the two extremes; the plusD series shows where (if anywhere) a
conclusion flips as the assumption moves between them (a tipping-point analysis).
"""
import numpy as np

SCENARIOS = ("censored", "never", "immediate")      # reported for every metric
DELAYS = (1, 2, 3, 5, 10)                           # tipping-point curve (1 = "immediate")
_BIG = 10 ** 6


def _delay(scenario):
    if scenario == "never":
        return np.inf
    if scenario == "immediate":
        return 1
    if scenario.startswith("plus") and scenario[4:].isdigit():
        return int(scenario[4:])
    raise ValueError(scenario)


def scenario_times(time, event, scenario):
    time, event = np.asarray(time, float), np.asarray(event, int)
    if scenario == "censored":
        return time, event
    d = _delay(scenario)
    t = time.copy()
    t[event == 0] = _BIG if np.isinf(d) else time[event == 0] + d
    return t, np.ones_like(event)


def event_within(time, event, w, scenario="censored"):
    """1 = solves within the next w steps, 0 = does not, NaN = unknown (censored before w)."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    y = np.full(time.shape, np.nan)
    ev = event == 1
    y[ev] = (time[ev] <= w).astype(float)
    c = ~ev
    if scenario == "censored":
        y[c & (time >= w)] = 0.0
    else:
        y[c] = (time[c] + _delay(scenario) <= w).astype(float)
    return y


def ranks(x):
    """Dense ranks 0..U-1 (ties share a rank) and U. Compute once, reuse across resamples."""
    _, inv = np.unique(np.asarray(x, float), return_inverse=True)
    return inv.ravel(), int(inv.max()) + 1 if inv.size else 0


def _w(w, n):
    return np.ones(n) if w is None else np.asarray(w, float)


def cindex_ranked(time, event, rk, n_ranks, w=None):
    """Harrell's C on precomputed risk ranks. A pair (i, j) is comparable when i solved at time
    t_i and j is known to need longer: t_j > t_i, or j timed out at t_i (a timeout c steps ahead
    means no solve in those c steps). Concordant when i has the higher risk; risk ties count 1/2;
    pairs that solve at the same step are skipped.
    Implementation: walk the distinct solve times from last to first, growing a weighted histogram
    of risk ranks for the rows still comparable; elementwise sums, not @ (threaded BLAS is slow
    for many tiny dot products)."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    w = _w(w, time.size)
    ev_times = np.unique(time[(event == 1) & (w > 0)])
    T = ev_times.size
    if T == 0:
        return np.nan
    k = np.searchsorted(ev_times, time, "left")
    at = (k < T) & (ev_times[np.minimum(k, T - 1)] == time)
    m = k + (at & (event == 0))           # a row is comparable with every solve time index < m
    A = np.bincount(m * n_ranks + rk, weights=w, minlength=(T + 1) * n_ranks).reshape(T + 1, n_ranks)
    e = (event == 1) & at
    E = np.bincount(k[e] * n_ranks + rk[e], weights=w[e], minlength=T * n_ranks).reshape(T, n_ranks)
    later = A[T].copy()
    conc = ties = comp = 0.0
    for j in range(T - 1, -1, -1):
        conc += (E[j] * (np.cumsum(later) - later)).sum()
        ties += (E[j] * later).sum()
        comp += E[j].sum() * later.sum()
        later += A[j]
    return np.nan if comp == 0 else (conc + 0.5 * ties) / comp


def cindex(time, event, risk, w=None):
    rk, n = ranks(risk)
    return cindex_ranked(time, event, rk, n, w)


def auroc_ranked(y, rk, n_ranks, w=None):
    """Mann-Whitney AUROC on precomputed score ranks; NaN labels are ignored; ties count 1/2."""
    y = np.asarray(y, float)
    w = _w(w, y.size)
    pos, neg = y == 1, y == 0
    P = np.bincount(rk[pos], weights=w[pos], minlength=n_ranks)
    N = np.bincount(rk[neg], weights=w[neg], minlength=n_ranks)
    denom = P.sum() * N.sum()
    return np.nan if denom == 0 else ((P * (np.cumsum(N) - N)).sum() + 0.5 * (P * N).sum()) / denom


def auroc(y, score, w=None):
    rk, n = ranks(score)
    return auroc_ranked(y, rk, n, w)


def ece(y, p, w=None, bins=10):
    """Expected calibration error with equal-width bins: sum over bins of |sum w (p - y)| / sum w."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = _w(w, y.size)
    m = ~np.isnan(y) & (w > 0)
    if not m.any():
        return np.nan
    b = np.minimum((p[m] * bins).astype(int), bins - 1)
    gap = np.bincount(b, weights=w[m] * (p[m] - y[m]), minlength=bins)
    return float(np.abs(gap).sum() / w[m].sum())


def brier(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = _w(w, y.size)
    m = ~np.isnan(y) & (w > 0)
    return np.nan if not m.any() else float(np.sum(w[m] * (p[m] - y[m]) ** 2) / w[m].sum())


def reliability(y, p, bins=10):
    """Per-bin mean prediction, observed rate and count (for the calibration plot)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(b, weights=p, minlength=bins) / n, np.bincount(b, weights=y, minlength=bins) / n, n)
