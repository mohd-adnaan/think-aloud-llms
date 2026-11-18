"""Every training run behind the report, as a queue of independent jobs run N at a time.
    python scripts/run_experiments.py --workers 2 --hp '{"d": 64, "layers": 3}'
Each job writes its own data/predictions/<model>.csv (+ dist/, logs/, robustness/)."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODERS = ["deepseek-v3-0324", "llama4-maverick-instruct-basic", "human_ben", "human_ced"]


def jobs(hp):
    base = [sys.executable, "-m", "src.models.graph_survival", "--threads", "1", "--hp", hp]
    out = []
    # main model: both grouped schemes (3 seeds) + random split reference; cross-coder tests ride on the puzzle runs
    for f in range(5):
        out.append((f"full_puzzle_f{f}", base + ["--variant", "full", "--schemes", "puzzle", "--folds", str(f),
                                                  "--out-tag", f"gnn_full__puzzle_f{f}", "--other-coders", *CODERS]))
    for scheme in ("participant", "random"):
        for f in range(5):
            out.append((f"full_{scheme}_f{f}", base + ["--variant", "full", "--schemes", scheme, "--folds", str(f),
                                                         "--out-tag", f"gnn_full__{scheme}_f{f}"]))
    # variants: one job per fold, so an interrupted run loses at most one fold
    for v in ("no_graph", "no_gru", "no_censoring", "no_reach", "no_revisits", "no_edges", "no_puzzle", "hybrid",
              "train_never", "train_immediate"):
        for f in range(5):
            out.append((f"{v}_f{f}", base + ["--variant", v, "--schemes", "puzzle", "--folds", str(f),
                                              "--out-tag", f"gnn_{v}__puzzle_f{f}"]))
    for k in (5, 15):
        for f in range(5):
            out.append((f"K{k}_f{f}", base + ["--variant", "full", "--schemes", "puzzle", "--K", str(k), "--folds", str(f),
                                               "--out-tag", f"gnn_full_K{k}__puzzle_f{f}"]))
    return out


def done(cmd):
    """A job is done when its prediction file exists (or, for variants run before the split, the whole-model file)."""
    tag = cmd[cmd.index("--out-tag") + 1]
    pred = ROOT / "data/predictions"
    whole = tag.split("__")[0]
    return (pred / f"{tag}.csv").exists() or (whole != "gnn_full" and (pred / f"{whole}.csv").exists())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--hp", default="{}")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    queue = [j for j in jobs(a.hp) if (a.only is None or any(j[0].startswith(o) for o in a.only)) and not done(j[1])]
    print(len(queue), "jobs to run", flush=True)
    logs = ROOT / "data/predictions/logs"
    logs.mkdir(parents=True, exist_ok=True)
    running = []
    while queue or running:
        while queue and len(running) < a.workers:
            name, cmd = queue.pop(0)
            fh = open(logs / f"run_{name}.log", "w")
            running.append((name, subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT), fh, time.time()))
            print("start", name, flush=True)
        for r in list(running):
            name, proc, fh, t0 = r
            if proc.poll() is not None:
                fh.close()
                running.remove(r)
                print(f"done  {name} (exit {proc.returncode}, {time.time() - t0:.0f}s)", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
