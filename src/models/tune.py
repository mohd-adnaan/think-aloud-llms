# small hyperparameter search for the graph-sequence survival network
# validation folds only: outer test fold f, model trained on the 3 training folds, scored on fold (f+1) % 5
# the test folds are never looked at here; the chosen setting is then used for every test fold and seed
#   python -m src.models.tune
import json

import numpy as np

from src.dataset.folds import N_FOLDS
from src.dataset.load import ROOT
from src.models.graph_survival import Store, fit

OUT = ROOT / "data/predictions/logs/tuning.json"
GRID = [
    dict(d=64, layers=3, hidden=64, dropout=0.1, lr=2e-3),
    dict(d=32, layers=2, hidden=32, dropout=0.1, lr=2e-3),
    dict(d=64, layers=2, hidden=64, dropout=0.1, lr=2e-3),
    dict(d=64, layers=4, hidden=64, dropout=0.1, lr=2e-3),
    dict(d=64, layers=3, hidden=64, dropout=0.3, lr=2e-3),
    dict(d=64, layers=3, hidden=64, dropout=0.1, lr=1e-3),
    dict(d=128, layers=3, hidden=128, dropout=0.2, lr=1e-3),
    dict(d=64, layers=3, hidden=128, dropout=0.1, lr=2e-3, wd=1e-3),
]


def main(scheme="puzzle", seed=0):
    st = Store()
    af = st.att_fold[scheme]
    results = []
    for i, hp in enumerate(GRID):
        lr = hp.get("lr", 2e-3)
        cfg = {k: v for k, v in hp.items() if k != "lr"}
        vals = []
        for f in range(N_FOLDS):
            v = (f + 1) % N_FOLDS
            train = np.flatnonzero((af != f) & (af != v))
            net, hc, info = fit(st, train, np.flatnonzero(af == v), cfg, seed, 10, lr=lr)
            vals.append(info["best_val_c"])
            print(f"config {i} {hp} fold {f}: val C {info['best_val_c']:.4f} ({info['epochs']} epochs)", flush=True)
        results.append(dict(config=i, hp=hp, val_c=vals, mean=float(np.mean(vals)), sd=float(np.std(vals))))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1))
    best = max(results, key=lambda r: r["mean"])
    print("best:", best)
    return results


if __name__ == "__main__":
    main()
