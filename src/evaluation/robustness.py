"""
Cross-coder robustness (goal G3): the model trained on Claude graphs is applied, unchanged, to the
DeepSeek-V3, Llama-4 and human codings of its held-out attempts. For each coder we compare it with the
same model on the Claude graphs of exactly the same attempts. Both are scored with the participant
bootstrap on shared resamples, so the drop has a paired interval.
    python -m src.evaluation.robustness
"""
import json

import numpy as np
import pandas as pd

from src.dataset.load import DEFAULT_CODER, ROOT
from src.evaluation import metrics as M
from src.evaluation.evaluate import RESULTS, W, labels, seed_average

CODERS = {"deepseek-v3-0324": "DeepSeek-V3", "llama4-maverick-instruct-basic": "Llama-4 Maverick",
          "human_ben": "Human coder 1", "human_ced": "Human coder 2"}


def _arrays(d):
    y = M.event_within(d.time_to_event, d.event, W)
    return d.time_to_event.to_numpy(float), d.event.to_numpy(int), d.risk.to_numpy(float), y, d.p_within3.to_numpy(float)


def _stats(a, w):
    t, e, r, y, p = a
    return M.cindex(t, e, r, w), M.auroc(y, p, w)


def main(model="gnn_full", scheme="puzzle", n_boot=1000, seed=552):
    files = sorted((ROOT / "data/predictions").glob(f"{model}__{scheme}_f*.csv")) or [ROOT / "data/predictions" / f"{model}.csv"]
    base = pd.concat([pd.read_csv(p) for p in files])
    base = seed_average(base[base.scheme == scheme])
    base = base.merge(labels(DEFAULT_CODER), on=["pid", "trial_index", "step"])
    rows = []
    for coder, label in CODERS.items():
        files = (sorted((ROOT / "data/predictions/robustness").glob(f"{model}__{scheme}_f*_on_{coder}.csv"))
                 or sorted((ROOT / "data/predictions/robustness").glob(f"{model}_on_{coder}.csv")))
        if not files:
            continue
        other = seed_average(pd.concat([pd.read_csv(p) for p in files])).merge(labels(coder), on=["pid", "trial_index", "step"])
        att = set(zip(other.pid, other.trial_index)) & set(zip(base.pid, base.trial_index))
        keep = lambda d: d[[k in att for k in zip(d.pid, d.trial_index)]].reset_index(drop=True)  # noqa: E731
        o, b = keep(other), keep(base)
        pids = pd.Index(sorted(set(o.pid) | set(b.pid)))
        po, pb = pids.get_indexer(o.pid), pids.get_indexer(b.pid)
        ao, ab = _arrays(o), _arrays(b)
        point_o, point_b = _stats(ao, np.ones(len(o))), _stats(ab, np.ones(len(b)))
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_boot):
            draws = np.bincount(rng.integers(0, len(pids), len(pids)), minlength=len(pids)).astype(float)
            so, sb = _stats(ao, draws[po]), _stats(ab, draws[pb])
            boot.append((*so, *sb))
        boot = np.array(boot)
        ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))  # noqa: E731
        rows.append(dict(coder=label, attempts=len(att), snapshots_coder=len(o), snapshots_claude=len(b),
                         cindex_coder=point_o[0], cindex_coder_ci=ci(boot[:, 0]),
                         cindex_claude=point_b[0], cindex_claude_ci=ci(boot[:, 2]),
                         drop=point_b[0] - point_o[0], drop_ci=ci(boot[:, 2] - boot[:, 0]),
                         auroc_coder=point_o[1], auroc_coder_ci=ci(boot[:, 1]),
                         auroc_claude=point_b[1], auroc_claude_ci=ci(boot[:, 3])))
        print(f"{label:18s} attempts {len(att):5d}  C coder {point_o[0]:.4f}  C claude {point_b[0]:.4f}  "
              f"drop {point_b[0] - point_o[0]:+.4f} {ci(boot[:, 2] - boot[:, 0])}")
    out = RESULTS / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if model == "gnn_full" else f"_{model}"
    pd.DataFrame(rows).to_csv(out / f"coders{suffix}.csv", index=False)
    (out / f"coders{suffix}.json").write_text(json.dumps(rows, indent=1))
    return rows


def split_drops(model="gnn_full", n_boot=1000, seed=552):
    """Paired drop in concordance from the random attempt split to the puzzle and participant splits.
    All three splits forecast every snapshot once, so the two forecasts are compared on identical rows."""
    def load(scheme):
        files = sorted((ROOT / "data/predictions").glob(f"{model}__{scheme}_f*.csv"))
        d = seed_average(pd.concat([pd.read_csv(p) for p in files]))
        return d.merge(labels(DEFAULT_CODER), on=["pid", "trial_index", "step"])
    key = ["pid", "trial_index", "step"]
    ref = load("random").sort_values(key).reset_index(drop=True)
    rows = []
    for scheme in ("puzzle", "participant"):
        o = load(scheme).sort_values(key).reset_index(drop=True)
        assert len(o) == len(ref) and (o[key].to_numpy() == ref[key].to_numpy()).all()
        pids = pd.Index(sorted(set(ref.pid)))
        pi = pids.get_indexer(ref.pid)
        ar, ao = _arrays(ref), _arrays(o)
        point = (_stats(ar, np.ones(len(ref)))[0], _stats(ao, np.ones(len(o)))[0])
        rng = np.random.default_rng(seed)
        diff = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(pids), len(pids)), minlength=len(pids)).astype(float)[pi]
            diff.append(M.cindex(ar[0], ar[1], ar[2], w) - M.cindex(ao[0], ao[1], ao[2], w))
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        rows.append(dict(scheme=scheme, cindex_random=point[0], cindex_split=point[1], drop=point[0] - point[1],
                         drop_ci=(float(lo), float(hi))))
        print(f"{scheme:12s} drop {point[0] - point[1]:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    out = RESULTS / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["splits"]:
        split_drops()
    else:
        main(*(sys.argv[1:2] or ["gnn_full"]))
