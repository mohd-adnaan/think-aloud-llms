"""Reproducible GINE/GAT depth comparison using the final-project protocol.

Run with the project virtualenv: python scripts/run_encoder_depth.py --device cuda --workers 1
Fits use the existing trainer, folds, seeds and early stopping.
All configurations are trained here; the original results remain untouched.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/predictions/encoder_depth"
RESULTS = ROOT / "results/encoder_depth"
SEEDS = [0, 1, 2]
SCHEMES = ["puzzle", "participant"]
TRAIN_DEVICE = "cuda"


def config(encoder, depth):
    return dict(d=64, layers=depth, hidden=64, dropout=.1, lr=.001,
                encoder=encoder, heads=4)


def paths(encoder, depth, scheme, fold):
    base = OUT
    tag = f"{encoder}_l{depth}__{scheme}_f{fold}"
    return base / f"{tag}.csv", base / "logs" / f"{tag}.json", base / "dist" / f"{tag}.csv.gz"


def complete(encoder, depth, scheme, fold):
    import pandas as pd
    p, log, dist = paths(encoder, depth, scheme, fold)
    if not all(x.exists() for x in (p, log, dist)):
        return False
    try:
        meta = json.loads(log.read_text())
        cfg = config(encoder, depth)
        if meta["K"] != 10 or any(meta["cfg"].get(k) != cfg[k]
                                     for k in ("d", "layers", "hidden", "dropout", "lr")):
            return False
        if meta["cfg"].get("encoder", "gine") != encoder:
            return False
        if encoder == "gat" and meta["cfg"].get("heads") != 4:
            return False
        runs = meta["runs"]
        if sorted((r["scheme"], r["fold"], r["seed"]) for r in runs) != [(scheme, fold, s) for s in SEEDS]:
            return False
        data = pd.read_csv(p)
        if set(data.seed) != set(SEEDS) or set(data.scheme) != {scheme} or set(data.test_fold) != {fold}:
            return False
        if data.duplicated(["pid", "trial_index", "step", "seed"]).any():
            return False
        if not data[["risk", "p_within3"]].apply(lambda x: x.between(0, 1).all()).all():
            return False
        counts = data.groupby("seed").size()
        return counts.nunique() == 1
    except (ValueError, KeyError, OSError):
        return False


def train_job(job):
    encoder, depth, scheme, fold = job
    if complete(*job):
        return f"reused {encoder} L{depth} {scheme} fold {fold}"
    tag = f"{encoder}_l{depth}__{scheme}_f{fold}"
    cmd = [sys.executable, "-m", "src.models.graph_survival", "--schemes", scheme,
           "--folds", str(fold), "--seeds", *map(str, SEEDS), "--threads", "1",
           "--hp", json.dumps(config(encoder, depth)), "--tag", f"{encoder}_l{depth}",
           "--out-tag", tag, "--output-dir", str(OUT)]
    cmd += ["--device", TRAIN_DEVICE]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONUTF8="1")
    t0 = time.time()
    with (OUT / "console" / f"{tag}.log").open("w", encoding="utf8") as fh:
        code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if code or not complete(*job):
        raise RuntimeError(f"Failed {tag}; see {OUT / 'console' / (tag + '.log')}")
    return f"finished {encoder} L{depth} {scheme} fold {fold} ({time.time()-t0:.0f}s)"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--workers", type=int, default=None, help="default: one worker for GPU, eight for CPU")
    ap.add_argument("--device", default="cuda", help="cuda/cuda:N for NVIDIA or AMD ROCm; cpu must be explicit")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--depths", nargs="+", type=int, default=list(range(1,7)))
    ap.add_argument("--training-only", action="store_true", help="Save forecasts for the requested depths without re-evaluating")
    a = ap.parse_args()
    a.depths = sorted(set(a.depths))
    if min(a.depths) < 1 or (not a.training_only and 3 not in a.depths):
        ap.error("Depths must be positive; evaluation requires depth 3 as the paired reference")
    if a.evaluate_only and a.training_only:
        ap.error("Choose evaluation-only or training-only, not both")
    global TRAIN_DEVICE
    from src.models.graph_survival import resolve_device
    selected = resolve_device(a.device) if not a.evaluate_only else None
    TRAIN_DEVICE = str(selected) if selected is not None else a.device
    if a.workers is None:
        a.workers = 1 if selected is not None and selected.type == "cuda" else 8
    if selected is not None and selected.type == "cuda" and a.workers != 1:
        ap.error("Use one worker per GPU to avoid competing training processes on the same device")
    if a.workers < 1 or a.boot < 1:
        ap.error("workers and boot must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "console").mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    from src.dataset.cache import dataset_path, build
    if not dataset_path().exists():
        print("Building final-project dataset cache", flush=True)
        print(build(), flush=True)
    if not (OUT / "store_v1.pkl").exists():
        import pickle
        from src.models.graph_survival import Store
        print("Caching deterministic graph features once for all fits", flush=True)
        store = Store()
        with (OUT / "store_v1.pkl").open("wb") as fh:
            pickle.dump(dict(dataset_sha256=sha(dataset_path()), store=store), fh, protocol=4)
        del store
    jobs = [(e, d, s, f) for e in ("gine", "gat") for d in a.depths for s in SCHEMES for f in range(5)]
    manifest = dict(seeds=SEEDS, schemes=SCHEMES, folds=list(range(5)), depths=a.depths,
                    encoders=["gine", "gat"], K=10, horizon=3, bootstrap=a.boot,
                    bootstrap_unit="participant", bootstrap_seed=552,
                    hyperparameters=config("gat", 3),
                    requested_device=a.device, workers=a.workers,
                    backend_note="Resumed CPU results are retained; new fits record actual device and PyTorch version in run logs.",
                    reuse=f"{len(jobs)*len(SEEDS)} fits total; completed new jobs resume after validation",
                    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                                   [ROOT / "src/models/graph_survival.py", ROOT / "src/evaluation/metrics.py",
                                    ROOT / "scripts/run_encoder_depth.py", dataset_path()]})
    protocol = RESULTS / (f"protocol_depths_{'_'.join(map(str,a.depths))}.json" if a.training_only else "protocol.json")
    history_path = RESULTS / "protocol_history.json"
    if protocol.exists():
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        history.append(json.loads(protocol.read_text()))
        history_path.write_text(json.dumps(history, indent=2))
    protocol.write_text(json.dumps(manifest, indent=2))
    if not a.evaluate_only:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = {pool.submit(train_job, j): j for j in jobs}
            for future in as_completed(futures):
                print(future.result(), flush=True)
    missing = [j for j in jobs if not complete(*j)]
    if missing:
        raise RuntimeError(f"Cannot evaluate incomplete comparison: {missing}")
    if a.training_only:
        print(f"Completed {len(jobs)*len(SEEDS)} fits for depths {a.depths}", flush=True)
        return
    from src.evaluation.encoder_depth import evaluate_all, make_report
    evaluate_all(a.boot, depths=a.depths)
    make_report()
    print(f"Completed comparison: {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
