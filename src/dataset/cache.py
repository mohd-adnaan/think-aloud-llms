import pickle
import pandas as pd
from src.dataset.coders import aligned_trials
from src.dataset.features import EDGE_COLS, NODE_COLS, featurize
from src.dataset.folds import load_folds
from src.dataset.load import DEFAULT_CODER, ROOT, load_trials
from src.dataset.snapshots import snapshots_for_attempt

CACHE_DIR = ROOT / "data/cache"
DATASET_PATH = CACHE_DIR / "dataset_v1.pkl"
ATTEMPTS_PATH = CACHE_DIR / "attempts_v1.csv"

def _suffix(coder: str) -> str:
    return "" if coder == DEFAULT_CODER else f"_{coder}"


def dataset_path(coder: str = DEFAULT_CODER):
    return CACHE_DIR / f"dataset_v1{_suffix(coder)}.pkl"


def attempts_path(coder: str = DEFAULT_CODER):
    return CACHE_DIR / f"attempts_v1{_suffix(coder)}.csv"

def build(coder: str = DEFAULT_CODER):
    # other coders are lined up with the Claude trials (same keys, labels and folds)
    trials = load_trials(coder) if coder == DEFAULT_CODER else aligned_trials(coder)
    folds = load_folds().set_index(["pid", "trial_index"])
    snapshots, attempts, quotes = [], [], {}

    for r in trials.itertuples():
        a = snapshots_for_attempt(r.lm_code_translation, r.correct)
        try: # a coder can write states the featurizer can't read (e.g. None); treat like code that didn't run
            feats = [featurize(s.graph, s.current_state) for s in a.snapshots] if a is not None else None
        except (ValueError, TypeError, ZeroDivisionError):
            feats = None
        if feats is None: # if didn't run, leave out
            attempts.append(dict(pid=r.pid, trial_index=r.trial_index, ran=False))
            continue

        fo = folds.loc[(r.pid, r.trial_index)]
        for s, f in zip(a.snapshots, feats): # snapshots w/ features, labels, fold column
            snapshots.append(dict(
                pid=r.pid, trial_index=r.trial_index, puzzle=fo["puzzle"],
                puzzle_fold=int(fo["puzzle_fold"]), participant_fold=int(fo["participant_fold"]),
                step=s.step, event=s.event, time_to_event=s.time_to_event,
                n_backtracks=s.n_backtracks, n_subgoals=s.n_subgoals,
                x=f["x"], edge_index=f["edge_index"], edge_attr=f["edge_attr"],
                nodes=f["nodes"], current_state=s.current_state, n_comments=s.n_comments,
            ))

        quotes[(r.pid, r.trial_index)] = a.comments
        # attempts for further analysis
        attempts.append(dict(
            pid=r.pid, trial_index=r.trial_index, ran=True, puzzle=fo["puzzle"],
            correct=r.correct, rt_s=r.rt_s, # rt_s for analysis only, never model input
            n_ops=a.n_ops, solve_step=a.solve_step, n_snapshots=len(a.snapshots),
            flags=";".join(a.flags),
        ))

    meta = dict(coder=coder, n_attempts=len(trials), n_snapshots=len(snapshots),
                node_cols=NODE_COLS, edge_cols=EDGE_COLS)
    
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(dataset_path(coder), "wb") as fh:
        pickle.dump(dict(meta=meta, snapshots=snapshots, quotes=quotes), fh, protocol=4)
    pd.DataFrame(attempts).to_csv(attempts_path(coder), index=False)

    return meta

def _load(coder):
    with open(dataset_path(coder), "rb") as fh:
        return pickle.load(fh)

def load_dataset(coder: str = DEFAULT_CODER):
    # (snapshots, meta), snapshot = dict
    # with open(DATASET_PATH, "rb") as fh:
    #     d = pickle.load(fh)
    d = _load(coder)
    return d["snapshots"], d["meta"]

def load_quotes(coder: str = DEFAULT_CODER) -> dict:
    # {(pid, trial_index): [quote, ...]} in the order spoken. For snapshot s, the text heard so far is quotes[(s['pid'], s['trial_index'])][:s['n_comments']]
    return _load(coder)["quotes"]

def load_attempts(coder: str = DEFAULT_CODER) -> pd.DataFrame:
    return pd.read_csv(attempts_path(coder))


if __name__ == "__main__":
    import sys
    print(build(*sys.argv[1:2])) # can be rebuilt b/c data deterministic; optional coder name
    # cached dataset = one record per snapshot, vs attempts = one row per attempt
    # python -m src.dataset.cache