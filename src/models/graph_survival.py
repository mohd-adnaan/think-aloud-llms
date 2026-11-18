"""
Graph-sequence survival network (the proposed model).

  step t:  search graph after t operations --GINE x L--> node vectors --pool--> graph vector g_t
  steps:   [g_t, step counters, puzzle difficulty] --GRU--> h_t   (causal: h_t only sees steps 1..t)
  head:    h_t --linear--> K logits --sigmoid--> hazards h_t(k) = P(solve at step t+k | not yet)

Loss: discrete-time survival likelihood (Gensheimer & Narasimhan 2019). A solved attempt contributes
log P(solve exactly tau steps ahead); a timed-out attempt only contributes log P(no solve in the
c steps we saw), so censored attempts are used, not dropped.

Outputs (shared prediction format): p_within3 = 1 - S(3), risk = 1 - S(K) (higher = sooner).
The full distribution p1..pK, p_later is saved next to it for the censoring / hint analyses.

  python -m src.models.graph_survival --variant full --schemes puzzle participant --seeds 0 1 2
"""
import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.baselines.handcrafted import snapshot_features
from src.baselines.puzzle_only import count_paths, puzzle_features
from src.dataset.cache import load_dataset
from src.dataset.features import EDGE_COLS, NODE_COLS
from src.dataset.folds import N_FOLDS
from src.dataset.load import DEFAULT_CODER, ROOT
from src.dataset.predictions import save_predictions
from src.evaluation.metrics import cindex

OUT_DIR = ROOT / "data/predictions"
N, E = NODE_COLS.index, EDGE_COLS.index

# ablations / variants: which inputs and parts the network gets
VARIANTS = {
    "full":         dict(),
    "hybrid":       dict(handcrafted=True),              # + the 16 hand-crafted snapshot features
    "no_graph":     dict(use_graph=False),               # sequence of step counters + puzzle only
    "no_gru":       dict(use_gru=False),                 # each step scored on its own graph
    "no_censoring": dict(censoring="drop"),              # timed-out attempts dropped from training
    "no_reach":     dict(drop=("reach",)),               # no solver features (reach24, ways left)
    "no_revisits":  dict(drop=("revisit",)),             # no visit counts, retries or backtracks
    "no_edges":     dict(drop=("edges",)),               # no operation / edge features
    "no_puzzle":    dict(puzzle=False),                  # no puzzle-difficulty input
    "train_never":  dict(censoring="never"),             # censoring sensitivity: timeouts never solve
    "train_immediate": dict(censoring="immediate"),      # ... or solve on the next step
}


# ------------------------------------------------------------------ inputs
def _frac(x):
    return Fraction(x) if isinstance(x, int) else Fraction(str(x)).limit_denominator(1000)


_PATHS = {}


def log_paths(state) -> float:
    # log(1 + number of operation sequences from this state that end at 24), 0 for odd states
    if state not in _PATHS:
        try:
            st = tuple(sorted(_frac(v) for v in state))
            _PATHS[state] = float(np.log1p(count_paths(st))) if 1 <= len(st) <= 5 else 0.0
        except (ValueError, TypeError, ZeroDivisionError):
            _PATHS[state] = 0.0
    return _PATHS[state]


NODE_IN = ["log_visits", "depth", "has_depth", "n_numbers", "reach24", "log_paths",
           "is_start", "is_current", "is_goal", "is_subgoal_node"]
EDGE_IN = ["op_add", "op_sub", "op_mul", "op_div", "op_other", "is_subgoal", "log_tries", "is_correct", "reverse"]
STEP_IN = ["log_step", "log_backtracks", "log_subgoals", "new_backtrack", "new_subgoal"]
PUZZLE_IN = ["puzzle_log_paths", "puzzle_good_first"]


class Store:
    """All snapshots of one coder as flat arrays, ordered by attempt then step."""

    def __init__(self, coder=DEFAULT_CODER):
        snaps, _ = load_dataset(coder)
        order = sorted(range(len(snaps)), key=lambda i: (snaps[i]["pid"], snaps[i]["trial_index"], snaps[i]["step"]))
        snaps = [snaps[i] for i in order]
        self.snaps = snaps
        S = len(snaps)
        self.keys = pd.DataFrame({"pid": [s["pid"] for s in snaps], "trial_index": [s["trial_index"] for s in snaps],
                                  "step": [s["step"] for s in snaps]})
        self.event = np.array([s["event"] for s in snaps], dtype=np.int64)
        self.time = np.array([s["time_to_event"] for s in snaps], dtype=np.int64)
        self.fold = {sc: np.array([s[f"{sc}_fold"] for s in snaps]) for sc in ("puzzle", "participant")}

        n_cnt = np.array([s["x"].shape[0] for s in snaps])
        e_cnt = np.array([s["edge_index"].shape[1] for s in snaps])
        self.n_ptr, self.n_cnt = np.cumsum(n_cnt) - n_cnt, n_cnt
        self.e_ptr, self.e_cnt = np.cumsum(e_cnt) - e_cnt, e_cnt

        X = np.concatenate([s["x"] for s in snaps]).astype(np.float32)
        paths = np.array([log_paths(tuple(nd)) for s in snaps for nd in s["nodes"]], dtype=np.float32)
        self.X = np.column_stack([
            np.log1p(X[:, N("visit_count")]), X[:, N("depth")] / 3, X[:, N("has_depth")], X[:, N("n_numbers")] / 4,
            X[:, N("reach24")], paths / 4, X[:, N("is_start")], X[:, N("is_current")], X[:, N("is_goal")],
            X[:, N("is_subgoal_node")]]).astype(np.float32)
        cur = [np.where(s["x"][:, N("is_current")] == 1)[0] for s in snaps]
        self.cur_local = np.array([c[0] if len(c) else -1 for c in cur])

        ei = [s["edge_index"] for s in snaps]
        self.src = np.concatenate([e[0] for e in ei]).astype(np.int64)
        self.dst = np.concatenate([e[1] for e in ei]).astype(np.int64)
        EA = np.concatenate([s["edge_attr"] for s in snaps if s["edge_attr"].shape[0]]).astype(np.float32)
        EA[:, E("n_tries")] = np.log1p(EA[:, E("n_tries")])
        self.EA = EA

        pid_tr = list(zip(self.keys.pid, self.keys.trial_index))
        new_att = np.r_[True, [pid_tr[i] != pid_tr[i - 1] for i in range(1, S)]]
        nb = np.array([s["n_backtracks"] for s in snaps], dtype=np.float32)
        ns = np.array([s["n_subgoals"] for s in snaps], dtype=np.float32)
        prev_b, prev_s = np.r_[0, nb[:-1]], np.r_[0, ns[:-1]]
        prev_b[new_att], prev_s[new_att] = 0, 0
        self.step_feats = np.column_stack([np.log1p(self.keys.step.to_numpy()) / 3, np.log1p(nb), np.log1p(ns),
                                           np.minimum(nb - prev_b, 3), np.minimum(ns - prev_s, 3)]).astype(np.float32)
        pz = {p: puzzle_features(p) for p in {s["puzzle"] for s in snaps}}
        self.puzzle = np.array([[pz[s["puzzle"]]["log_paths"] / 5, pz[s["puzzle"]]["good_first"]] for s in snaps],
                               dtype=np.float32)
        self.handcrafted = pd.DataFrame([snapshot_features(s) for s in snaps]).to_numpy(np.float32)

        starts = np.flatnonzero(new_att)
        self.att_start = starts
        self.att_len = np.diff(np.r_[starts, S])
        self.att_fold = {sc: f[starts] for sc, f in self.fold.items()}
        # random attempt-level split: the reference for "generalisation to unseen puzzles / people"
        perm = np.random.default_rng(0).permutation(len(starts))
        self.att_fold["random"] = np.empty(len(starts), dtype=np.int64)
        self.att_fold["random"][perm] = np.arange(len(starts)) % N_FOLDS

    def snapshot_ids(self, atts):
        return _ranges(self.att_start[atts], self.att_len[atts])


def _ranges(starts, counts):
    """Concatenation of arange(s, s + c) for each pair, vectorised."""
    counts = np.asarray(counts)
    total = int(counts.sum())
    return np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(starts, counts)


# ------------------------------------------------------------------ batches
class Batch:
    def __init__(self, st, atts, cfg, hc_mu=None, hc_sd=None):
        sid = st.snapshot_ids(atts)
        nc, ec = st.n_cnt[sid], st.e_cnt[sid]
        nodes = _ranges(st.n_ptr[sid], nc)
        edges = _ranges(st.e_ptr[sid], ec)
        off = np.cumsum(nc) - nc
        x = st.X[nodes].copy()
        ea = st.EA[edges].copy() if len(edges) else np.zeros((0, len(EDGE_COLS)), np.float32)
        src = st.src[edges] + np.repeat(off, ec)
        dst = st.dst[edges] + np.repeat(off, ec)
        steps = st.step_feats[sid].copy()
        drop = cfg.get("drop", ())
        if "reach" in drop:
            x[:, NODE_IN.index("reach24")] = 0
            x[:, NODE_IN.index("log_paths")] = 0
        if "revisit" in drop:
            x[:, NODE_IN.index("log_visits")] = 0
            ea[:, E("n_tries")] = 0
            steps[:, 1:] = 0
        if "edges" in drop:
            ea[:] = 0
        # both directions, with a flag, so information flows to and from each state
        self.x = torch.from_numpy(x)
        self.src = torch.from_numpy(np.r_[src, dst])
        self.dst = torch.from_numpy(np.r_[dst, src])
        ea2 = np.vstack([np.column_stack([ea, np.zeros(len(ea), np.float32)]),
                         np.column_stack([ea, np.ones(len(ea), np.float32)])])
        self.ea = torch.from_numpy(ea2)
        self.graph_id = torch.from_numpy(np.repeat(np.arange(len(sid)), nc))
        self.n_graphs = len(sid)
        self.n_nodes = torch.from_numpy(nc.astype(np.float32))
        cl = st.cur_local[sid]
        self.cur = torch.from_numpy(np.where(cl >= 0, off + cl, -1))
        extra = [steps]
        if cfg.get("puzzle", True):
            extra.append(st.puzzle[sid])
        if cfg.get("handcrafted", False):
            extra.append((st.handcrafted[sid] - hc_mu) / hc_sd)
        self.steps = torch.from_numpy(np.hstack(extra).astype(np.float32))
        lens = st.att_len[atts]
        self.b = torch.from_numpy(np.repeat(np.arange(len(atts)), lens))
        self.pos = torch.from_numpy(np.arange(len(sid)) - np.repeat(np.cumsum(lens) - lens, lens))
        self.B, self.L = len(atts), int(lens.max())
        self.sid = sid


# ------------------------------------------------------------------ network
class GINE(nn.Module):
    """GIN layer with edge features (Xu et al. 2019; Hu et al. 2020): h_v <- MLP((1+eps) h_v + sum_u ReLU(h_u + W e_uv))."""

    def __init__(self, d, edge_dim, dropout):
        super().__init__()
        self.edge = nn.Linear(edge_dim, d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, ea):
        msg = F.relu(h[src] + self.edge(ea))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.norm(h + self.drop(self.mlp((1 + self.eps) * h + agg)))


class GraphSurvivalNet(nn.Module):
    def __init__(self, step_dim, K, d=64, layers=3, hidden=64, dropout=0.1, use_graph=True, use_gru=True):
        super().__init__()
        self.use_graph, self.use_gru, self.d = use_graph, use_gru, d
        if use_graph:
            self.inp = nn.Linear(len(NODE_IN), d)
            self.convs = nn.ModuleList([GINE(d, len(EDGE_IN), dropout) for _ in range(layers)])
        seq_in = (3 * d if use_graph else 0) + step_dim
        if use_gru:
            self.rnn = nn.GRU(seq_in, hidden, batch_first=True)
        else:
            self.rnn = nn.Sequential(nn.Linear(seq_in, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, K))

    def embed(self, bt):
        h = F.relu(self.inp(bt.x))
        for conv in self.convs:
            h = conv(h, bt.src, bt.dst, bt.ea)
        tot = torch.zeros(bt.n_graphs, self.d).index_add_(0, bt.graph_id, h)
        mean = tot / bt.n_nodes.clamp(min=1)[:, None]
        cur = torch.zeros(bt.n_graphs, self.d)
        ok = bt.cur >= 0
        cur[ok] = h[bt.cur[ok]]
        return torch.cat([tot / 10, mean, cur], 1)

    def forward(self, bt):
        z = torch.cat([self.embed(bt), bt.steps], 1) if self.use_graph else bt.steps
        if self.use_gru:
            Z = torch.zeros(bt.B, bt.L, z.shape[1])
            Z[bt.b, bt.pos] = z
            out = self.rnn(Z)[0][bt.b, bt.pos]
        else:
            out = self.rnn(z)
        return self.head(out)


# ------------------------------------------------------------------ likelihood
def train_labels(time, event, censoring):
    """Label transform for the censoring variants (training only; evaluation always uses the truth)."""
    time, event = time.copy(), event.copy()
    c = event == 0
    if censoring == "never":           # timeouts never solve: survive the whole horizon
        time[c] = 10 ** 6
    elif censoring == "immediate":     # timeouts solve on the next step
        time[c] = time[c] + 1
        event[c] = 1
    return time, event


def survival_nll(logits, time, event):
    """Mean negative log-likelihood of a discrete-time hazard model with right censoring."""
    K = logits.shape[1]
    k = torch.arange(1, K + 1)
    log_h, log_1mh = F.logsigmoid(logits), F.logsigmoid(-logits)
    ev = event.bool()
    survived = torch.where(ev[:, None], k[None, :] < time[:, None], k[None, :] <= time[:, None])
    ll = (log_1mh * survived).sum(1)
    hit = ev & (time <= K)
    ll = ll + torch.where(hit, log_h.gather(1, (time.clamp(1, K) - 1)[:, None]).squeeze(1), torch.zeros(()))
    return -ll.mean()


def distribution(logits):
    h = torch.sigmoid(logits)
    surv = torch.cumprod(1 - h, 1)
    prev = torch.cat([torch.ones(len(h), 1), surv[:, :-1]], 1)
    return (prev * h).numpy(), surv[:, -1].numpy(), surv.numpy()


# ------------------------------------------------------------------ training
def predict(net, st, atts, cfg, hc, batch=256):
    net.eval()
    sids, logits = [], []
    with torch.no_grad():
        for b in range(0, len(atts), batch):
            bt = Batch(st, atts[b:b + batch], cfg, *hc)
            logits.append(net(bt))
            sids.append(bt.sid)
    return np.concatenate(sids), torch.cat(logits)


def fit(st, train_atts, val_atts, cfg, seed, K, max_epochs=60, patience=8, batch=64, lr=2e-3, verbose=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hc_rows = st.snapshot_ids(train_atts)
    hc = (st.handcrafted[hc_rows].mean(0), st.handcrafted[hc_rows].std(0) + 1e-6)
    step_dim = len(STEP_IN) + (len(PUZZLE_IN) if cfg.get("puzzle", True) else 0) + \
        (st.handcrafted.shape[1] if cfg.get("handcrafted") else 0)
    net = GraphSurvivalNet(step_dim, K, d=cfg.get("d", 64), layers=cfg.get("layers", 3), hidden=cfg.get("hidden", 64),
                           dropout=cfg.get("dropout", 0.1), use_graph=cfg.get("use_graph", True),
                           use_gru=cfg.get("use_gru", True))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg.get("wd", 1e-4))
    t_all, e_all = train_labels(st.time, st.event, cfg.get("censoring", "censored"))
    if cfg.get("censoring") == "drop":   # ablation: no censored attempts in training
        keep = np.array([st.event[st.att_start[a]] == 1 for a in train_atts])
        train_atts = train_atts[keep]
    val_rows = st.snapshot_ids(val_atts)
    vmask = st.time[val_rows] > 0
    best, best_state, bad, hist = -1.0, None, 0, []
    for epoch in range(max_epochs):
        net.train()
        order = rng.permutation(train_atts)
        for b in range(0, len(order), batch):
            bt = Batch(st, order[b:b + batch], cfg, *hc)
            logits = net(bt)
            loss = survival_nll(logits, torch.from_numpy(t_all[bt.sid]), torch.from_numpy(e_all[bt.sid]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sid, lg = predict(net, st, val_atts, cfg, hc)
        risk = 1 - torch.cumprod(1 - torch.sigmoid(lg), 1)[:, -1].numpy()
        m = st.time[sid] > 0
        c = cindex(st.time[sid][m], st.event[sid][m], risk[m])
        hist.append(round(float(c), 4))
        if verbose:
            print(f"    epoch {epoch:2d} loss {loss.item():.3f} val C {c:.4f}", flush=True)
        if c > best + 1e-4:
            best, bad = c, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, hc, dict(best_val_c=float(best), epochs=len(hist), history=hist)


def run(variant="full", schemes=("puzzle", "participant"), folds=range(N_FOLDS), seeds=(0, 1, 2), K=10,
        hp=None, tag=None, other_coders=(), verbose=False, out_tag=None):
    cfg = {**VARIANTS[variant], **(hp or {})}
    name = tag or (f"gnn_{variant}" + ("" if K == 10 else f"_K{K}"))
    file_tag = out_tag or name
    st = Store()
    others = {c: Store(c) for c in other_coders}
    rows, dists, logs, robust = [], [], [], {c: [] for c in other_coders}
    for scheme in schemes:
        for f in folds:
            af = st.att_fold[scheme]
            test, val = np.flatnonzero(af == f), np.flatnonzero(af == (f + 1) % N_FOLDS)
            train = np.flatnonzero((af != f) & (af != (f + 1) % N_FOLDS))
            for seed in seeds:
                t0 = time.time()
                net, hc, info = fit(st, train, val, cfg, seed, K, lr=cfg.get("lr", 2e-3), verbose=verbose)
                sid, lg = predict(net, st, test, cfg, hc)
                p, p_later, surv = distribution(lg)
                part = st.keys.iloc[sid].reset_index(drop=True)
                part.insert(0, "model", name)
                part.insert(1, "scheme", scheme)
                part.insert(2, "test_fold", f)
                part.insert(3, "seed", seed)
                part["risk"] = 1 - surv[:, -1]
                part["p_within3"] = 1 - surv[:, 2]
                rows.append(part)
                d = part[["model", "scheme", "test_fold", "seed", "pid", "trial_index", "step"]].copy()
                for k in range(K):
                    d[f"p{k + 1}"] = p[:, k]
                d["p_later"] = p_later
                dists.append(d)
                for c, ost in others.items():   # same held-out attempts, graphs from another coder
                    keys = set(zip(st.keys.pid.values[sid], st.keys.trial_index.values[sid]))
                    okeys = zip(ost.keys.pid.values[ost.att_start], ost.keys.trial_index.values[ost.att_start])
                    oa = np.array([a for a, k in enumerate(okeys) if k in keys], dtype=np.int64)
                    if len(oa) == 0:
                        continue
                    osid, olg = predict(net, ost, oa, cfg, hc)
                    _, _, osurv = distribution(olg)
                    op = ost.keys.iloc[osid].reset_index(drop=True)
                    op.insert(0, "model", f"{name}_on_{c}")
                    op.insert(1, "scheme", scheme)
                    op.insert(2, "test_fold", f)
                    op.insert(3, "seed", seed)
                    op["risk"], op["p_within3"] = 1 - osurv[:, -1], 1 - osurv[:, 2]
                    robust[c].append(op)
                logs.append(dict(model=name, scheme=scheme, fold=f, seed=seed, seconds=round(time.time() - t0, 1), **info))
                print(f"{name} {scheme} fold {f} seed {seed}: val C {info['best_val_c']:.4f} "
                      f"({info['epochs']} epochs, {time.time() - t0:.0f}s)", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dist").mkdir(exist_ok=True)
    (OUT_DIR / "logs").mkdir(exist_ok=True)
    save_predictions(pd.concat(rows, ignore_index=True), OUT_DIR / f"{file_tag}.csv")
    pd.concat(dists, ignore_index=True).to_csv(OUT_DIR / "dist" / f"{file_tag}.csv.gz", index=False)
    (OUT_DIR / "logs" / f"{file_tag}.json").write_text(json.dumps(dict(cfg={k: list(v) if isinstance(v, tuple) else v
                                                                       for k, v in cfg.items()}, K=K, runs=logs), indent=1))
    for c, parts in robust.items():
        if parts:
            (OUT_DIR / "robustness").mkdir(exist_ok=True)
            save_predictions(pd.concat(parts, ignore_index=True), OUT_DIR / "robustness" / f"{file_tag}_on_{c}.csv")
    return logs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--schemes", nargs="+", default=["puzzle", "participant"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--hp", default="{}", help='JSON overrides, e.g. {"d": 32, "layers": 2}')
    ap.add_argument("--tag", default=None, help="model name in the prediction file")
    ap.add_argument("--out-tag", default=None, help="file name (default: the model name)")
    ap.add_argument("--other-coders", nargs="*", default=[])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    run(a.variant, a.schemes, a.folds, a.seeds, a.K, json.loads(a.hp), a.tag, a.other_coders, a.verbose, a.out_tag)
