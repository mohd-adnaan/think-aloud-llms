# cross-coder test for the strongest baseline (gradient boosting on hand-crafted graph + puzzle features)
# same protocol as the network: train on Claude graphs (puzzle folds, tuned on the validation fold),
# predict other coders' graphs of the held-out attempts, unchanged
#   python -m src.baselines.gbm_cross_coder
import numpy as np
import pandas as pd

from src.baselines.handcrafted import _tune_gbm, snapshot_features
from src.baselines.puzzle_only import puzzle_features
from src.dataset.cache import load_dataset
from src.dataset.folds import N_FOLDS, split_masks
from src.dataset.load import ROOT
from src.dataset.predictions import save_predictions, within_k_labels

CODERS = ["deepseek-v3-0324", "llama4-maverick-instruct-basic", "human_ben", "human_ced"]
OUT = ROOT / "data/predictions/robustness"


def table(coder=None):
    snaps, _ = load_dataset(coder) if coder else load_dataset()
    meta = pd.DataFrame([{k: s[k] for k in ("pid", "trial_index", "puzzle", "step", "event", "time_to_event",
                                              "puzzle_fold", "participant_fold")} for s in snaps])
    feats = pd.DataFrame([snapshot_features(s) for s in snaps])
    pz = pd.DataFrame({p: puzzle_features(p) for p in meta.puzzle.unique()}).T.loc[meta.puzzle].reset_index(drop=True)
    return meta, np.hstack([feats.to_numpy(float), pz.to_numpy(float)])


def main():
    meta, X = table()
    usable, y = within_k_labels(meta.event, meta.time_to_event)
    others = {c: table(c) for c in CODERS}
    parts = {c: [] for c in CODERS}
    for f in range(N_FOLDS):
        train, val, test = (m.to_numpy() for m in split_masks(meta, "puzzle", f))
        model, _ = _tune_gbm(X[train & usable], y[train & usable], X[val & usable], y[val & usable])
        test_att = set(zip(meta.pid[test], meta.trial_index[test]))
        for c, (om, OX) in others.items():
            keep = np.array([k in test_att for k in zip(om.pid, om.trial_index)])
            if not keep.any():
                continue
            p = model.predict_proba(OX[keep])[:, 1]
            part = om.loc[keep, ["pid", "trial_index", "step"]].copy()
            part.insert(0, "model", f"gbm_graph_puzzle_on_{c}")
            part.insert(1, "scheme", "puzzle")
            part.insert(2, "test_fold", f)
            part.insert(3, "seed", 0)
            part["risk"], part["p_within3"] = p, p
            parts[c].append(part)
        print("fold", f, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for c, ps in parts.items():
        save_predictions(pd.concat(ps, ignore_index=True), OUT / f"gbm_graph_puzzle_on_{c}.csv")


if __name__ == "__main__":
    main()
