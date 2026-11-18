"""Tests behind the claims in the final report: the metrics, the bootstrap weighting, the code whitelist,
and the step snapshots (no leakage of the solving step).
    python -m pytest -q tests/test_final_project.py"""
from collections import defaultdict

import numpy as np
import pytest

from src.dataset.safe_code import is_safe_program
from src.evaluation import metrics as M


# ------------------------------------------------------------------ metrics
def brute_cindex(t, e, r, w):
    """Harrell's C by enumerating pairs: i solved first (or j timed out at i's solve time); risk ties count 1/2."""
    num = den = 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        for j in range(len(t)):
            if i != j and (t[i] < t[j] or (t[i] == t[j] and not e[j])):
                den += w[i] * w[j]
                num += w[i] * w[j] * (1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0)
    return num / den


def survival_data(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 8, n).astype(float)          # step times with many ties, as in the data
    e = rng.integers(0, 2, n)
    e[t == 0] = 0                                     # a solve is at least one step ahead
    r = np.round(rng.random(n), 1)                    # risk ties
    return t, e, r


@pytest.mark.parametrize("seed", range(5))
def test_cindex_matches_pairwise_definition(seed):
    t, e, r = survival_data(120, seed)
    w = np.random.default_rng(seed + 100).integers(0, 4, len(t)).astype(float)
    assert M.cindex(t, e, r) == pytest.approx(brute_cindex(t, e, r, np.ones(len(t))))
    assert M.cindex(t, e, r, w) == pytest.approx(brute_cindex(t, e, r, w))


def test_cindex_matches_lifelines():
    lifelines = pytest.importorskip("lifelines")
    t, e, r = survival_data(400, 7)
    # lifelines scores survival (higher = solves later); ours scores risk (higher = solves sooner)
    assert M.cindex(t, e, r) == pytest.approx(lifelines.utils.concordance_index(t, -r, e))


def test_auroc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300).astype(float)
    p = np.round(rng.random(300), 2)
    w = rng.integers(1, 5, 300).astype(float)
    assert M.auroc(y, p, w) == pytest.approx(sk.roc_auc_score(y, p, sample_weight=w))
    y_nan = y.copy()
    y_nan[:50] = np.nan                               # unknown labels are ignored
    assert M.auroc(y_nan, p) == pytest.approx(sk.roc_auc_score(y[50:], p[50:]))


def test_bootstrap_weights_equal_copied_rows():
    """Multinomial weights on participants give exactly the metrics of the resample with copied rows."""
    rng = np.random.default_rng(11)
    t, e, r = survival_data(200, 11)
    pid = rng.integers(0, 40, len(t))
    draws = np.bincount(rng.integers(0, 40, 40), minlength=40)
    w = draws[pid].astype(float)
    rows = np.repeat(np.arange(len(t)), w.astype(int))
    y = M.event_within(t, e, 3)
    p = rng.random(len(t))
    assert M.cindex(t, e, r, w) == pytest.approx(M.cindex(t[rows], e[rows], r[rows]))
    assert M.auroc(y, p, w) == pytest.approx(M.auroc(y[rows], p[rows]))
    assert M.ece(y, p, w) == pytest.approx(M.ece(y[rows], p[rows]))
    assert M.brier(y, p, w) == pytest.approx(M.brier(y[rows], p[rows]))


def test_event_within_and_scenarios():
    t = np.array([1, 3, 4, 1, 5])
    e = np.array([1, 1, 1, 0, 0])
    np.testing.assert_array_equal(M.event_within(t, e, 3), [1, 1, 0, np.nan, 0])
    np.testing.assert_array_equal(M.event_within(t, e, 3, "never"), [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(M.event_within(t, e, 3, "immediate"), [1, 1, 0, 1, 0])


def test_calibration_and_brier_basics():
    y = np.array([0, 1, 0, 1], float)
    assert M.ece(y, np.full(4, 0.5)) == pytest.approx(0.0)
    assert M.brier(y, y) == 0.0
    assert M.brier(y, 1 - y) == 1.0


# ------------------------------------------------------------------ untrusted coder programs
GOOD = """graph = GraphBuilder(4, 6, 8, 9)
graph.explore_operation((4, 6, 8, 9), (6, 8, 13), "4+9=13", comment="4 plus 9 is 13")
graph.move_to_node((4, 6, 8, 9))
graph.set_subgoal((4, 6, 8, 9), (6, 4), "I need a 6 and a 4")
"""

BAD = [
    "import os\ngraph = GraphBuilder(1, 2, 3, 4)",
    "graph = GraphBuilder(1, 2, 3, 4)\n__import__('os').system('ls')",
    "graph = GraphBuilder(1, 2, 3, 4)\nopen('x', 'w')",
    "graph = GraphBuilder(1, 2, 3, 4)\nfor i in range(3):\n    graph.move_to_node((1, 2, 3, 4))",
    "graph = GraphBuilder(1, 2, 3, 4)\ngraph.__class__",
    "graph = GraphBuilder(1, 2, 3, 4)\nexec('1')",
    "graph = GraphBuilder(1, 2, 3, 4)\nf = lambda: 0",
    "graph = GraphBuilder(1, 2, 3, 4)\ngraph.explore_operation((1, 2), (getattr(graph, 'G'),), 'x')",
    "x = ().__class__.__bases__",
    "this is not python",
]


def test_whitelist_accepts_graph_programs():
    assert is_safe_program(GOOD)


@pytest.mark.parametrize("code", BAD)
def test_whitelist_refuses_everything_else(code):
    assert not is_safe_program(code)


# ------------------------------------------------------------------ snapshots (needs the dataset cache)
@pytest.fixture(scope="module")
def data():
    cache = pytest.importorskip("src.dataset.cache")
    if not cache.dataset_path().exists():
        pytest.skip("dataset cache not built (python -m src.dataset.cache)")
    snaps, meta = cache.load_dataset()
    by = defaultdict(list)
    for s in snaps:
        by[(s["pid"], s["trial_index"])].append(s)
    return {k: sorted(v, key=lambda s: s["step"]) for k, v in by.items()}, meta, cache.load_quotes()


def test_no_operation_edge_reaches_24(data):
    """The answer is never an input: the only edges that touch 24 are subgoals the person stated
    ("I need a 6 and a 4" hangs below 24), never an operation that produced it."""
    by, meta, _ = data
    sub = meta["edge_cols"].index("is_subgoal")
    for ss in by.values():
        for s in ss:
            if (24,) in s["nodes"]:
                g = s["nodes"].index((24,))
                E = s["edge_index"]
                assert all(s["edge_attr"][j, sub] == 1 for j in np.flatnonzero((E[0] == g) | (E[1] == g)))


def test_graphs_only_grow_and_labels_count_down(data):
    by, _, _ = data
    for ss in by.values():
        for a, b in zip(ss, ss[1:]):
            assert b["step"] == a["step"] + 1
            assert set(a["nodes"]) <= set(b["nodes"])
            assert b["edge_index"].shape[1] >= a["edge_index"].shape[1]
            assert b["n_comments"] >= a["n_comments"]
            assert b["time_to_event"] == a["time_to_event"] - 1 and b["event"] == a["event"]
        if ss[-1]["event"] == 1:
            assert ss[-1]["time_to_event"] >= 1       # sequences stop before the solving step


def test_quotes_stop_with_the_graph(data):
    """Stored quotes end at the last snapshot, so the words that announce the solution are never available."""
    by, _, quotes = data
    for k, ss in by.items():
        assert len(quotes[k]) == ss[-1]["n_comments"]
        for s in ss:
            assert s["n_comments"] <= s["step"] + s["n_backtracks"] + s["n_subgoals"]
