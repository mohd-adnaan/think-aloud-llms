"""Run the extra 10-layer experiment after the existing runner exits.

The queue is a persistent local process, independent of the chat turn. It checks
the predecessor's PID and creation time, then validates all 360 base forecasts.
A file lock prevents duplicate queue workers. State and subprocess logs live in
results/encoder_depth/. GPU training is always requested explicitly.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RESULTS = ROOT / "results/encoder_depth"
STATE = RESULTS / "depth10_queue.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def predecessor_running(pid, created):
    if not pid:
        return False
    try:
        p = psutil.Process(pid)
        return abs(p.create_time()-created) < .01 and p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def acquire_lock(fh):
    fh.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(fh,fcntl.LOCK_EX | fcntl.LOCK_NB)


def base_complete():
    from scripts.run_encoder_depth import complete
    return all(complete(e,d,s,f) for e in ("gine","gat") for d in range(1,7)
               for s in ("puzzle","participant") for f in range(5))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--after-pid", type=int, required=True)
    ap.add_argument("--after-created", type=float, required=True)
    a = ap.parse_args()
    RESULTS.mkdir(parents=True,exist_ok=True)
    # Keep the lock open for the entire queue lifetime; OS releases it on exit.
    lock = (RESULTS / "depth10_queue.lock").open("a+b")
    try:
        acquire_lock(lock)
    except OSError:
        raise SystemExit("A 10-layer queue worker is already running")
    state = dict(phase="waiting", pid=os.getpid(), created=psutil.Process().create_time(),
                 queued_at=utc(), predecessor_pid=a.after_pid, predecessor_created=a.after_created,
                 additional_runs=60, encoders=["gine","gat"], depths=[10], seeds=[0,1,2],
                 schemes=["puzzle","participant"], folds=list(range(5)), device="cuda")

    def update(**kwargs):
        state.update(kwargs,updated_at=utc())
        temp = STATE.with_suffix(".tmp")
        temp.write_text(json.dumps(state,indent=2),encoding="utf8")
        os.replace(temp,STATE)

    def run(args, logname):
        cmd = [sys.executable,"scripts/run_encoder_depth.py",*args]
        update(command=cmd,log=str(RESULTS/logname))
        with (RESULTS/logname).open("w",encoding="utf8") as output:
            subprocess.run(cmd,cwd=ROOT,check=True,stdout=output,stderr=subprocess.STDOUT)

    try:
        update()
        print(f"Queued 60 additional GPU fits after process {a.after_pid}; state: {STATE}",flush=True)
        while predecessor_running(a.after_pid,a.after_created):
            time.sleep(15)
        update(phase="checking_base",predecessor_finished_at=utc())
        if not base_complete():
            raise RuntimeError("The base 1–6 layer sweep ended with incomplete outputs; queue will not start")
        update(phase="training",started_at=utc())
        run(["--depths","10","--training-only","--device","cuda","--workers","1"],"depth10_training.log")
        update(phase="evaluating")
        run(["--depths","1","2","3","4","5","6","10","--evaluate-only","--boot","1000"],"depth10_evaluation.log")
        update(phase="complete",finished_at=utc(),report=str(RESULTS/"report.html"))
        print("Completed 10-layer experiment and combined report",flush=True)
    except Exception as error:
        update(phase="failed",error=str(error),failed_at=utc())
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
