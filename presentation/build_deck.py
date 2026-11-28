"""Builds the final 14-slide deck on top of Cher & Manuel's edited outline
(presentation/template/ecse552_group6_edited_by_cher_manuel.pptx): their sections, titles, charts and notes are kept;
their to-dos are filled in with diagrams and the results. Every number comes from results/numbers.json.
    python presentation/build_deck.py
Speakers: Adnaan (1-3, 12-14), Cher (4-7), Manuel (8-11)."""
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_kit import (BOTTOM, CENTER, GREY_L, INK, INK2, LINE, MIDDLE, MONO, MUTED, ORANGE, ORANGE_L,  # noqa: E402
                      PANEL, RED, RED_L, RIGHT, TEAL, TEAL_L, TEAL_M, WHITE, arrow, badge, box, copy_slide_number,
                      line, notes, picture, remove, set_title, shape, style_title, table, text)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "presentation/template/ecse552_group6_edited_by_cher_manuel.pptx"
OUT = ROOT / "presentation/ECSE552_Group6_presentation.pptx"
FIG = ROOT / "results/figures/slides"
ASSET = ROOT / "presentation/assets"
N = json.loads((ROOT / "results/numbers.json").read_text())
X0, W0 = 0.45, 9.1           # content margins (slide is 10 x 7.5 in)


def t(k):
    """numbers.json holds LaTeX-ready strings; make them plain text."""
    return N[k].replace("\\%", "%").replace("$-$", "−").replace("$", "")


def lead(slide, runs, y=1.0, size=18):
    text(slide, X0, y, W0, 0.42, [runs if isinstance(runs, list) else [(runs, {})]], size=size, bold=True, color=INK)


def cite(slide, s):
    text(slide, X0, 6.8, W0, 0.25, [s], size=10, color=MUTED, align=RIGHT)


def clear_body(slide):
    """Remove everything but the title and the slide number (their draft bullets, images, stray footers)."""
    for sh in list(slide.shapes):
        if sh.is_placeholder and sh.placeholder_format.type in (1, 3, 13):   # TITLE, CENTER_TITLE, SLIDE_NUMBER
            continue
        remove(sh)


# ------------------------------------------------------------------ slides
def s_title(s):
    sub = s.placeholders[1].text_frame
    names = sub.paragraphs[0].runs[0].text if sub.paragraphs[0].runs else "Adnaan, Cher & Manuel"
    sub.clear()
    p = sub.paragraphs[0]
    r = p.add_run()
    r.text = "Forecasting problem-solving progress from think-aloud search graphs"
    r.font.size, r.font.color.rgb = Pt(20), INK2
    p2 = sub.add_paragraph()
    r2 = p2.add_run()
    r2.text = names
    r2.font.size, r2.font.color.rgb = Pt(18), MUTED
    for sh in s.placeholders:
        if sh.placeholder_format.idx == 13 and sh.has_text_frame and sh.text_frame.paragraphs[0].runs:
            sh.text_frame.paragraphs[0].runs[0].text = "ECSE 552 Final Project · Group 6 · Fall 2026"
    notes(s, "Adnaan", "20 s", """Hi everyone, we are Group 6: Adnaan, Cher and Manuel. Our project asks a question
every tutor faces while someone works on a problem: will this person get there on their own, and how soon? We answer
it from the way people search, step by step.""")


def s_intro(s):
    set_title(s, "Introduction & Motivation")
    clear_body(s)
    lead(s, "A tutor must choose when to step in")
    y = 1.55
    for x, w, head, body, hot in ((0.45, 2.85, "Too early", "cuts learning short", False),
                                  (3.42, 3.16, "When progress stalls", "the moment a forecast should find", True),
                                  (6.70, 2.85, "Too late", "leaves the learner stuck (wheel-spinning)", False)):
        box(s, x, y, w, 0.95, [[(head, {"bold": True, "size": 17, "color": WHITE if hot else INK})],
                               [(body, {"size": 13, "color": WHITE if hot else INK2})]],
            fill=TEAL if hot else PANEL, spacing=2)
    arrow(s, 0.45, 2.66, 9.55, 2.66, color=LINE, w=1.25)
    text(s, 6.6, 2.72, 2.95, 0.25, ["time in the attempt  [1, 2]"], size=11, color=MUTED, align=RIGHT)
    # left: the testbed
    text(s, X0, 3.1, 4.2, 0.35, [[("Test problem: the Game of 24", {"bold": True})]], size=16)
    for i, n in enumerate(("6", "6", "7", "10")):
        box(s, 0.45 + i * 0.92, 3.6, 0.74, 0.74, [[(n, {"bold": True})]], fill=WHITE, line=TEAL, lw=1.75,
            radius=0.14, size=26, color=INK, margin=0)
    text(s, X0, 4.5, 4.2, 0.3, ["Use each number once with +, −, ×, ÷ to make 24"], size=14, color=INK2)
    text(s, X0, 4.88, 4.2, 0.4, [[("6 × (10 − 7) + 6 = 24", {"bold": True, "color": TEAL})]], size=19)
    text(s, X0, 5.45, 4.2, 0.8, ["People think aloud while they solve, so every step they try is recorded [3]"],
         size=14, color=INK2)
    # right: the gap
    shape(s, 4.95, 3.1, 4.6, 3.15, fill=PANEL)
    text(s, 5.2, 3.25, 4.15, 0.35, [[("Motivation", {"bold": True})]], size=16)
    text(s, 5.2, 3.7, 4.15, 1.1, [[("Think-aloud graphs exist, but nobody has used them to ", {}),
                                   ("forecast outcomes during the attempt", {"bold": True, "color": TEAL})]], size=17)
    text(s, 5.2, 4.95, 4.15, 1.5, ["Knowledge tracing predicts the next exercise, not progress within one attempt [4]",
                                   "Trap-state analyses find where learners got stuck, after the fact [5]"],
         size=13.5, color=INK2, bullets=True, spacing=6)
    cite(s, "[1] Koedinger & Aleven 2007   [2] Beck & Gong 2013   [3] Wurgaft et al. 2025   [4] Piech et al. 2015   "
            "[5] Supianto et al. 2016")
    notes(s, "Adnaan", "1 min 10 s", """A tutor must choose when to step in. Research on cognitive tutors calls this the
assistance dilemma: a hint that comes too early cuts the learning short, and one that comes too late leaves the learner
stuck, a pattern called wheel-spinning that predicts disengagement. The moment we want is the one in the middle, when
progress stalls. Our test problem is the Game of 24: four numbers, here 6, 6, 7 and 10, combined with plus, minus,
times and divide to make 24. In a recent study by Wurgaft and colleagues, people solved these puzzles while thinking
aloud, and each attempt was turned into a search graph. Those graphs exist, but as far as we know nobody has used them
to forecast the outcome while the attempt is still going. Knowledge tracing predicts the next exercise, not progress
within one attempt, and trap-state analyses find where people got stuck only after the fact.""")


def s_problem(s):
    clear_body(s)
    lead(s, [("Goal: after each step, predict ", {}), ("whether and how soon", {"color": TEAL}),
             (" the person solves it", {})])
    picture(s, FIG / "example_graphs.png", 0.3, 1.42, w=5.4)
    text(s, X0, 4.93, 5.2, 0.3, ["A real attempt on 6 6 7 10 · nodes: states · edges: operations tried"],
         size=12, color=MUTED)
    picture(s, FIG / "forecast_bars.png", 5.95, 1.45, w=3.55)
    text(s, 5.95, 4.93, 3.6, 0.3, ["Hazard: P(solve at step k | not solved before)"], size=12, color=MUTED)
    rows = [["Step", "one operation the person tried; backtracks and subgoals change the graph, not the step count"],
            ["Snapshot", "the search graph built from steps 1..t, the model's only input"],
            ["Label", "solved τ steps later, or censored: timed out, so we only know there was no solve in the "
                      "c steps we saw"],
            ["Target", "P(solve within 3 steps), the number a tutor thresholds; 3 is the median solved length"]]
    table(s, X0, 5.35, [1.2, 7.9], rows, row_h=0.38, size=12.5, header=False, bold_cols=(0,),
          colors={(i, 0): TEAL for i in range(4)})
    notes(s, "Adnaan", "1 min 10 s", """Our goal: after each step, predict whether and how soon the person solves it. On
the left is one real attempt on 6 6 7 10. Each node is a state, the numbers left; each edge is an operation they tried.
After step 1 they reached 3, 6, 6, which can still make 24; then they tried 6 divided by 6 and 6 minus 6, dead ends
shown in red. On the right is what our model outputs after each step: the probability of solving at each of the next
ten steps, or later. That is a survival model, and the hazard at step k is the chance of solving then, given not solved
yet. The number a tutor reads is the probability of solving within three steps, the median length of a solved attempt.
For this person it is 0.55 after step 1 and falls to 0.09 after the two dead ends. When someone times out, the label is
censored: we only know they did not solve in the steps we saw. Cher will take it from here.""")


def s_constraints(s):
    clear_body(s)
    lead(s, "Five design constraints from the proposal, and how the design meets each")
    rows = [["", "Constraint", "Why it matters", "How the design meets it"],
            ["1", "Causal input, no leakage", "the model may only see the graph built from steps 1 to t; coded "
                                              "graphs contain the answer",
             "sequences stop before the solving step; reached_goal never used; a test checks no operation reaches 24"],
            ["2", "Censored outcomes", "46.5% of attempts time out; dropping them would bias the model",
             "treated as censored: we only know there was no solve by their last step"],
            ["3", "Variable, unordered graphs", "1 to 28 states, no natural node order",
             "permutation-invariant sum aggregation (GINE)"],
            ["4", "Calibration", "a tutor acts on a threshold", "survival likelihood; checked with calibration error"],
            ["5", "Generalisation", "unseen puzzles, people and coders",
             "folds grouped by puzzle and by person; graphs from other coders"]]
    table(s, X0, 1.5, [0.4, 2.2, 3.05, 3.45], rows, row_h=0.72, size=13, bold_cols=(0, 1),
          colors={**{(i, 0): TEAL for i in range(1, 6)}})
    y = 5.95
    for i, (g, body) in enumerate((("G1", "Beat every baseline: paired 95% interval of the C-index difference above 0"),
                                   ("G2", "Expected calibration error below 0.05"),
                                   ("G3", "At most 0.05 C-index lost on new puzzles, people or coders"))):
        x = X0 + i * 3.075
        shape(s, x, y, 2.95, 0.85, fill=TEAL_L)
        text(s, x + 0.15, y + 0.12, 0.6, 0.6, [[(g, {"bold": True, "color": TEAL})]], size=20)
        text(s, x + 0.75, y + 0.1, 2.1, 0.68, [body], size=12, color=INK, anchor=MIDDLE)
    notes(s, "Cher", "1 min", """Our design has five constraints, from the proposal. First, causal input with no leakage:
the model may only see the graph built from steps 1 to t. The coded graphs contain the answer, so every sequence stops
before the solving step, we never use the reached-goal flag, and a test checks that no operation reaches 24. Second,
censored outcomes: 46.5 percent of attempts time out; dropping them would bias the model, so we treat them as censored.
Third, the graphs are unordered and vary in size, so the model must be permutation-invariant. Fourth, calibration,
because a tutor acts on a threshold. Fifth, generalisation to unseen puzzles, people and coders. We turned these into
three measurable goals, G1 to G3, which we check in the results.""")


def s_resources(s, background):
    set_title(s, "Methodology: Resources & Dataset")
    clear_body(s)
    lead(s, "Data from the original paper [3]: think-aloud attempts coded as graph programs")
    steps = (("6,400 trials", "640 people × 10 puzzles, solved out loud"),
             ("5,143 coded trials", "593 people; coder: Claude 3.5 Sonnet"),
             ("4,947 attempts", "541 people · 199 puzzles · 46.5% time out"),
             ("27,136 snapshots", "the graph after every step, cut before the solve"))
    filters = ("only transcripts with task-relevant reasoning were coded",
               "authors' exclusions: repeated practice puzzle, 99 people with ≤ 50% relevant trials",
               "replay each program, copy the graph after every step")
    y = 1.6
    for i, (num, desc) in enumerate(steps):
        last = i == len(steps) - 1
        shape(s, X0, y, 4.2, 0.78, fill=TEAL_L if last else PANEL)
        text(s, X0 + 0.18, y + 0.08, 3.9, 0.35, [[(num, {"bold": True, "color": TEAL})]], size=19)
        text(s, X0 + 0.18, y + 0.45, 3.9, 0.28, [desc], size=12, color=INK2)
        if not last:
            arrow(s, X0 + 0.4, y + 0.8, X0 + 0.4, y + 1.24, color=MUTED, w=1.25)
            text(s, X0 + 0.65, y + 0.84, 3.6, 0.38, [filters[i]], size=11, color=MUTED, italic=True, anchor=MIDDLE)
        y += 1.26
    # right: what the dataset actually stores
    text(s, 5.0, 1.6, 4.55, 0.35, [[("No stored graphs, only the code that builds them", {"bold": True})]], size=15)
    text(s, 5.0, 2.0, 4.55, 0.62, ["“10 minus 7 will get me 3 … 6 divided by 6 would get me 1 … 6 minus 6 will get "
                                   "me 0 …”"], size=12.5, color=INK2, italic=True)
    arrow(s, 5.25, 2.66, 5.25, 2.98, color=MUTED, w=1.25)
    text(s, 5.45, 2.68, 4.1, 0.3, ["the coder writes GraphBuilder calls"], size=11, color=MUTED, italic=True,
         anchor=MIDDLE)
    code = ['graph = GraphBuilder((6, 6, 7, 10))', '# "10 minus 7 will get me 3"',
            'graph.explore_operation(curr_state,', '    operation="10-7=3",', '    resulting_state=(3, 6, 6))',
            '# "6 divided by 6 would get me 1"', 'graph.explore_operation(curr_state,', '    operation="6/6=1",',
            '    resulting_state=(1, 7, 10))']
    shape(s, 5.0, 3.02, 4.55, 2.05, fill=PANEL, line=LINE)
    text(s, 5.15, 3.12, 4.3, 2.15, [[(c, {"font": MONO, "color": MUTED if c.startswith("#") else INK})]
                                    for c in code], size=10.5, spacing=0)
    text(s, 5.0, 5.3, 4.55, 1.2, ["Run under a whitelist: only graph calls with literal arguments are executed",
                                  "Same attempts also coded by DeepSeek-V3, Llama-4 and two humans (50 attempts)"],
         size=12.5, color=INK2, bullets=True, spacing=5)
    cite(s, f"Compute: CPU only, about {t('fitSeconds')} s per fit on one core; a GPU (Narval) only for the LLM "
            "baseline     [3] Wurgaft et al. 2025")
    notes(s, "Cher", "1 min 10 s", """Our data come from the original paper. 640 people each solved 10 puzzles out loud,
6,400 trials. Only trials whose transcripts contained task-relevant reasoning were coded, 5,143. We replicated the
authors' exclusions: we drop the repeated practice puzzle and the 99 people with at most half of their trials relevant,
which leaves 4,947 attempts from 541 people on 199 puzzles. The dataset has no stored graphs, only the code that builds
them: Claude 3.5 Sonnet translated each transcript into GraphBuilder calls like the ones on the right. We run that code
under a whitelist and copy the graph after every operation, which gives 27,136 step snapshots. The same attempts were
also coded by DeepSeek-V3, Llama-4 and two humans, which we use to test robustness. Everything runs on a CPU; only the
language-model baseline needs a GPU, on Narval.""", background)


def s_analysis_data(s):
    clear_body(s)
    text(s, X0, 0.98, W0, 0.32, [[("Puzzle difficulty: ", {"bold": True, "color": TEAL}),
                                   ("completion rates span the whole range, so the puzzle alone is a strong baseline", {})]],
         size=14)
    picture(s, ASSET / "dataset_completion_rates.png", 0.85, 1.34, w=8.3)
    text(s, X0, 4.04, W0, 0.32, [[("A pattern to learn: ", {"bold": True, "color": TEAL}),
                                   ("unsuccessful attempts rarely reach a winning state, and often leave it when they do",
                                    {})]], size=14)
    picture(s, ASSET / "dataset_winning_moves.png", 0.85, 4.4, w=8.3)
    notes(s, "Cher", "1 min", """Before modelling, we checked the data. Top: the distribution of puzzle completion rates,
to verify the puzzles were not all too easy or too difficult. They span the whole range, from puzzles almost nobody
solves to puzzles almost everybody solves, with a mild bimodal shape: some puzzles were considerably difficult. So
puzzle difficulty alone carries a lot of signal, and it is our simplest baseline. Bottom: what implicit information
might the data contain? About a third of successful attempts reach a state one operation away from 24, but only around
5 percent of unsuccessful ones do, and unsuccessful people who reach one often leave it without taking the winning
move. Whether someone continues pursuing a winning path is exactly the kind of pattern a network can learn from the
graph.""", """Slide 8 (completion rates): verify the puzzles weren't too easy or too difficult; puzzles with medium
difficulty provide more insight into the subjects' puzzle-solving strategies; a mild bimodal distribution indicates
that some puzzles were considerably difficult to solve.
Slide 9 (winning moves): what implicit information might the data contain? One possible pattern that the deep network
could learn is whether someone continues pursuing a winning path.""")


def s_solution(s, background):
    clear_body(s)
    lead(s, "Every model sees the same snapshots, features and frozen folds")
    parts = (("Snapshots", "27,136 graphs, one per step, cut before the solve"),
             ("Features", "node 10 · edge 9 · step 5 · puzzle 2"),
             ("Folds", "5 by puzzle, 5 by person; frozen and shared"),
             ("Models", f"ours + {N['nAlt']} alternatives, one prediction format"))
    w, gap = 2.0, 0.367
    for i, (head, body) in enumerate(parts):
        x = X0 + i * (w + gap)
        box(s, x, 1.5, w, 1.05, [[(head, {"bold": True, "color": TEAL, "size": 15})], [(body, {"size": 12})]],
            fill=WHITE, line=LINE, color=INK2, spacing=3)
        if i < len(parts) - 1:
            arrow(s, x + w + 0.04, 2.02, x + w + gap - 0.04, 2.02)
    # fold rotation
    text(s, X0, 2.95, 4.2, 0.32, [[("Grouped 5-fold cross-validation", {"bold": True})]], size=15)
    cw, ch, g, gx, gy = 0.5, 0.34, 0.06, 1.35, 3.62
    for f in range(5):
        text(s, gx + f * (cw + g), gy - 0.3, cw, 0.25, [f"fold {f + 1}"], size=10, color=MUTED, align=CENTER)
        text(s, X0, gy + f * (ch + g) + 0.04, 0.85, 0.28, [f"round {f + 1}"], size=10, color=MUTED)
        for k in range(5):
            role = "test" if k == f else ("val" if k == (f + 1) % 5 else "train")
            shape(s, gx + k * (cw + g), gy + f * (ch + g), cw, ch,
                  fill={"test": TEAL, "val": ORANGE, "train": GREY_L}[role])
    ly = gy + 5 * (ch + g) + 0.08
    for i, (lab, col) in enumerate((("test", TEAL), ("validation", ORANGE), ("train", GREY_L))):
        shape(s, gx + i * 1.0, ly + 0.05, 0.18, 0.18, fill=col)
        text(s, gx + i * 1.0 + 0.24, ly, 0.8, 0.28, [lab], size=11, color=INK2)
    text(s, X0, ly + 0.38, 4.2, 0.7, ["Test puzzles (or people) never appear in training; tuning and early stopping "
                                      "use the validation fold only"], size=12, color=INK2)
    # alternatives
    text(s, 4.85, 2.95, 4.7, 0.32, [[("Alternatives, same folds", {"bold": True})]], size=15)
    llm = "words said so far; Qwen2.5-7B" + ("" if N.get("hasLlm") else " (Narval run pending)")
    rows = [["Puzzle difficulty only", "the 4 numbers"],
            ["Trap-state lookup [5]", "the current state"],
            ["Logistic, Cox [9]", "16 hand-crafted graph features"],
            ["Gradient boosting [10]", "16 features, with or without puzzle"],
            ["Sequence-only GRU [4]", "per-step counts, no graph"],
            ["LLM reader", llm]]
    table(s, 4.85, 3.35, [2.15, 2.55], rows, row_h=0.5, size=12.5, header=False, bold_cols=(0,))
    cite(s, "[4] Piech et al. 2015   [5] Supianto et al. 2016   [9] Cox 1972   [10] Friedman 2001")
    notes(s, "Cher", "1 min 10 s", f"""Here is the pipeline every model shares. Each attempt becomes a sequence of
snapshots, and each snapshot gets node, edge, step and puzzle features: for nodes, the visit count, depth, how many
numbers are left, and from an exact solver whether 24 is still reachable. The splits are frozen once and shared by
every model: five folds grouped by puzzle, so test puzzles are never seen in training, and separately five folds
grouped by person. In each round one fold is the test set, the next one is validation for tuning and early stopping,
and the other three are for training. We compare against {N['nAlt']} alternatives on exactly these folds: puzzle
difficulty only, a trap-state lookup, logistic regression, Cox regression and gradient boosting on 16 hand-crafted
graph features, and a sequence-only GRU. A language-model reader that is not the graph coder runs on Narval. Manuel will
now present our model.""", background)


def _mini_visuals(s, xs, y):
    """Small drawings inside the architecture boxes (graph, layers, pooled vectors, GRU cells, hazards)."""
    gx = xs[0] + 0.33
    pts = {"s": (gx, y + 0.22), "a": (gx + 0.42, y + 0.02), "b": (gx + 0.42, y + 0.42), "c": (gx + 0.92, y + 0.12)}
    for u, v in (("s", "a"), ("s", "b"), ("a", "c")):
        arrow(s, pts[u][0] + 0.07, pts[u][1] + 0.07, pts[v][0] + 0.02, pts[v][1] + 0.07, color=MUTED, w=0.75)
    for k, (px, py) in pts.items():
        shape(s, px, py, 0.15, 0.15, fill={"c": TEAL, "b": RED_L}.get(k, WHITE), line=TEAL if k == "c" else MUTED,
              lw=0.75, kind=MSO_SHAPE.OVAL)
    for i in range(3):                                            # GINE layers
        shape(s, xs[1] + 0.42 + i * 0.3, y - 0.02, 0.2, 0.5, fill=WHITE, line=TEAL, lw=1, radius=0.25)
    for i, lab in enumerate(("sum", "mean", "cur")):              # readout
        box(s, xs[2] + 0.12 + i * 0.48, y + 0.05, 0.44, 0.36, [lab], fill=WHITE, line=TEAL, lw=0.75, size=10,
            color=INK, margin=0)
    for i in range(4):                                            # GRU cells
        shape(s, xs[3] + 0.2 + i * 0.34, y + 0.08, 0.2, 0.3, fill=WHITE, line=TEAL, lw=0.75)
        if i < 3:
            arrow(s, xs[3] + 0.41 + i * 0.34, y + 0.23, xs[3] + 0.53 + i * 0.34, y + 0.23, color=TEAL, w=0.75)
    for i, hh in enumerate((0.42, 0.3, 0.2, 0.13, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03, 0.08)):   # hazards
        shape(s, xs[4] + 0.18 + i * 0.115 + (0.06 if i == 10 else 0), y + 0.46 - hh, 0.08, hh,
              fill=TEAL if i < 3 else TEAL_M)


def s_architecture(s):
    clear_body(s)
    lead(s, "GraphSurv: graph encoder → GRU over steps → discrete-time hazard head [6–8]")
    parts = (("Graph after step t", "states, operations, backtracks, subgoals", False),
             ("GINE × 3", "message passing with edge features", True),
             ("Readout", "+ step counters and puzzle difficulty", True),
             ("GRU over steps", "reads steps 1..t only", True),
             ("Hazard head", "P(solve at t+k | not yet), k = 1..10, later", True))
    w, gap, y = 1.66, 0.2, 1.5
    xs = [X0 + i * (w + gap) for i in range(5)]
    for i, (head, body, learned) in enumerate(parts):
        shape(s, xs[i], y, w, 1.62, fill=TEAL_L if learned else WHITE, line=TEAL if learned else LINE, lw=1)
        text(s, xs[i] + 0.06, y + 0.1, w - 0.12, 0.3, [[(head, {"bold": True, "color": TEAL if learned else INK})]],
             size=13, align=CENTER)
        text(s, xs[i] + 0.08, y + 1.06, w - 0.16, 0.5, [body], size=11, color=INK2, align=CENTER)
        if i < 4:
            arrow(s, xs[i] + w + 0.02, y + 0.81, xs[i] + w + gap - 0.02, y + 0.81)
    _mini_visuals(s, xs, y + 0.5)
    why = ("node inputs include an exact solver: can 24 still be reached?", "unordered graphs of any size: "
           "sum aggregation", "pooling ignores node order", "order of the search; sees the past only",
           "timeouts enter the likelihood as censored")
    for i, wtxt in enumerate(why):
        text(s, xs[i], 3.2, w, 0.62, [wtxt], size=11, color=INK2, align=CENTER)
    cost = (f"−{t('ablNoReachAbs')} without solver features", f"−{t('ablNoGraphAbs')} without it", None,
            f"−{t('ablNoGruAbs')} without it", f"−{t('ablNoCensoringAbs')} if timeouts dropped")
    for i, c in enumerate(cost):
        if c:
            box(s, xs[i] + 0.05, 3.9, w - 0.1, 0.42, [[(c, {"bold": True})]], fill=ORANGE_L, radius=0.5, size=11,
                color=ORANGE, margin=0.04)
    text(s, xs[2], 3.96, w, 0.32, ["C-index lost if removed"], size=10.5, color=MUTED, align=CENTER, italic=True)
    # loss and set-up
    shape(s, X0, 4.62, 4.45, 2.1, fill=PANEL)
    text(s, X0 + 0.18, 4.72, 4.1, 0.32, [[("Training on censored outcomes [8]", {"bold": True})]], size=14)
    for j, (who, what, col) in enumerate((("Solved τ steps later:", "maximise P(solve exactly at τ)", TEAL),
                                          ("Timed out after c steps:", "maximise P(no solve in those c steps)", RED))):
        yy = 5.17 + j * 0.5
        shape(s, X0 + 0.2, yy + 0.08, 0.14, 0.14, fill=col, kind=MSO_SHAPE.OVAL)
        text(s, X0 + 0.45, yy, 3.85, 0.45, [[(who + " ", {"bold": True}), (what, {})]], size=12.5)
    text(s, X0 + 0.18, 6.18, 4.1, 0.45, ["timeouts teach the model without being called failures"], size=12,
         color=INK2, italic=True)
    text(s, 5.15, 4.72, 4.4, 0.32, [[("Set-up", {"bold": True})]], size=14)
    text(s, 5.15, 5.12, 4.4, 1.6, [f"d = 64, 3 GINE layers, GRU 64: {t('nParams')} parameters",
                                   "AdamW, early stopping on validation C-index",
                                   f"8 settings tuned on validation folds only (spread {t('tuneRange')})",
                                   f"3 seeds; about {t('fitSeconds')} s per fit on one CPU core"],
         size=12.5, color=INK, bullets=True, spacing=4)
    cite(s, "[6] Xu et al. 2019   [7] Hu et al. 2020   [8] Gensheimer & Narasimhan 2019")
    notes(s, "Manuel", "1 min 20 s", f"""Our model, GraphSurv, has three learned parts, each tied to a constraint. After
every step, three GINE layers, a graph isomorphism network that also reads edge features, embed the graph; sum
aggregation makes it permutation-invariant and handles any size. We pool with the sum, the mean and the state the
person is in now. A GRU runs across steps, so it captures the order of the search and only ever sees the past. The
hazard head outputs ten hazards, and the censored likelihood is how timeouts are used: a solved attempt contributes the
probability of solving exactly when it did, a timed-out one only the probability of not solving in the steps we saw.
The orange numbers come from retraining without each part: the graph encoder is worth {t('ablNoGraphAbs')} C-index, the
solver features {t('ablNoReachAbs')}, learning from timeouts {t('ablNoCensoringAbs')}, and the GRU {t('ablNoGruAbs')}.
The model has about 80 thousand parameters, eight settings were tuned on validation folds only, and a fit takes about
{t('fitSeconds')} seconds on one CPU core.""")


def s_metrics(s):
    clear_body(s)
    lead(s, "How every model is scored, pooled over the five test folds")
    tiles = (("C-index [11]", "Does the model rank who solves sooner? It uses the censored attempts too.", "G1"),
             ("AUROC, solve within 3 steps", "Does it separate who solves in the next three steps: the tutor's "
                                             "decision?", "tutor"),
             ("Expected calibration error [12]", "Does a predicted 30% really mean 30%? Ten equal-width bins.", "G2"),
             ("Brier score", "How accurate are the probabilities overall? Lower is better.", "probabilities"))
    for i, (name, q, tag) in enumerate(tiles):
        x, y = X0 + (i % 2) * 4.62, 1.5 + (i // 2) * 1.58
        shape(s, x, y, 4.48, 1.44, fill=PANEL)
        text(s, x + 0.2, y + 0.15, 3.0, 0.36, [[(name, {"bold": True, "color": TEAL})]], size=16)
        box(s, x + 3.3, y + 0.17, 1.0, 0.32, [[(tag, {"bold": True})]], fill=WHITE, line=TEAL, radius=0.5, size=10.5,
            color=TEAL, margin=0)
        text(s, x + 0.2, y + 0.62, 4.1, 0.75, [q], size=13, color=INK)
    text(s, X0, 4.75, W0, 0.32, [[("Uncertainty, as the feedback asked", {"bold": True})]], size=14)
    flow = ("541 participants", "resample whole people, 1,000 times [13]", "recompute every metric",
            "95% intervals; paired model differences")
    w, gap = 2.05, 0.3
    for i, f in enumerate(flow):
        x = X0 + i * (w + gap)
        box(s, x, 5.15, w, 0.8, [f], fill=TEAL_L if i == 3 else WHITE, line=LINE if i < 3 else None, size=12.5,
            color=INK)
        if i < 3:
            arrow(s, x + w + 0.03, 5.55, x + w + gap - 0.03, 5.55)
    text(s, X0, 6.12, W0, 0.5, ["Also reported: mean ± SD over three seeds, every metric by step position, and "
                                "ablations"], size=13, color=INK2)
    cite(s, "[11] Harrell et al. 1996   [12] Guo et al. 2017   [13] Field & Welsh 2007")
    notes(s, "Manuel", "50 s", """Every model is scored the same way, pooled over the five test folds. The C-index asks
whether the model ranks who solves sooner, and it uses the censored attempts; it is our main metric for G1. AUROC
measures the tutor's actual decision: will they solve within three steps. Expected calibration error checks that a
predicted 30 percent means 30 percent, goal G2, and the Brier score measures the overall accuracy of the probabilities.
Steps from the same person are not independent, so, as the feedback asked, every interval comes from resampling whole
participants a thousand times, and model differences are paired on the same resamples. We also report the spread over
three seeds and the metrics by step position.""")


def s_results(s):
    clear_body(s)
    tie = not N["goalOneSentence"].startswith("It beats every")
    lead(s, f"Ties the strongest baseline, beats the other {N['nOthers']}" if tie else
         "Beats every alternative on unseen puzzles")
    picture(s, FIG / "main_comparison.png", 0.35, 1.38, w=5.3)
    text(s, X0, 6.42, 5.4, 0.45, [f"AUROC: puzzle only {t('aPuzzleOnlyPuzzle')}, graph features "
                                 f"{t('aGbmNoPuzzlePuzzle')}, + puzzle {t('aGbmPuzzle')}; the GRU ({t('aGruPuzzle')}) "
                                 f"ties the hand-crafted features"], size=12, color=MUTED)
    stats = (("C-index, unseen puzzles", t("cOursPuzzle"), t("cGbmPuzzle"), ""),
             ("AUROC, solve within 3 steps", t("aOursPuzzle"), t("aGbmPuzzle"), ""),
             ("Brier score (lower is better)", t("bOursPuzzle"), t("bGbmPuzzle"), "  · significant"))
    for i, (lab, ours, gbm, extra) in enumerate(stats):
        y = 1.5 + i * 1.3
        text(s, 6.15, y, 3.4, 0.28, [lab], size=12, color=MUTED)
        text(s, 6.15, y + 0.27, 3.4, 0.6, [[(ours, {"bold": True, "color": TEAL})]], size=34)
        text(s, 6.15, y + 0.88, 3.4, 0.3, [[("vs ", {}), (gbm, {"bold": True, "color": ORANGE}),
                                            (" gradient boosting + puzzle" + extra, {})]], size=12, color=INK2)
    shape(s, 6.15, 5.5, 3.4, 1.2, fill=TEAL_L)
    text(s, 6.3, 5.6, 3.1, 1.0, [[("C-index difference ", {}), (t("dcGbmPuzzle"), {"bold": True}),
                                  (f" {t('dcGbmPuzzleCI')}: a tie. ", {}),
                                  (f"Gain over the other {N['nOthers']}: +{t('gainMinOthers')} to "
                                   f"+{t('gainMaxOthers')}, all intervals above 0.", {})]], size=12.5, anchor=MIDDLE)
    llm = (f" The zero-shot language model reaches {t('cLlmPuzzle')}." if N.get("hasLlm") else "")
    notes(s, "Manuel", "1 min 10 s", f"""Here are the results on unseen puzzles, filled markers, and unseen people, open
markers, with 95 percent intervals. Our model reaches a C-index of {t('cOursPuzzle')} and an AUROC of
{t('aOursPuzzle')}. Against {N['nBeaten']} of the {N['nAlt']} alternatives the gain is clear, between
{t('gainMinOthers')} and {t('gainMaxOthers')}, and every paired interval excludes zero.{llm} In AUROC, puzzle
difficulty alone gives about {t('aPuzzleOnlyPuzzle')}, the hand-crafted graph features about
{t('aGbmNoPuzzlePuzzle')}, adding the puzzle about {t('aGbmPuzzle')}, and the GRU ties the hand-crafted features. The
exception is gradient boosting on the hand-crafted features plus puzzle difficulty: against it we tie, the difference is
{t('dcGbmPuzzle')} with an interval from {t('dcGbmPuzzleCI')[1:-1].replace(', ', ' to ')}. Our probabilities are
slightly better: the Brier score is {t('bOursPuzzle')} against {t('bGbmPuzzle')}, and that difference is significant.
So G1 is only partly met.""")


def s_analysis1(s):
    set_title(s, "Results: Analysis – early, calibrated, general")
    clear_body(s)
    picture(s, FIG / "by_step_c.png", 0.3, 1.02, w=4.75)
    picture(s, FIG / "calibration.png", 5.45, 1.02, w=3.55)
    text(s, X0, 4.42, 4.6, 0.55, [[("After one step: ", {"bold": True}),
                                   (f"{t('cOursStepA')} vs {t('cPuzzleOnlyStepA')} for puzzle difficulty; level with "
                                    f"GBM + puzzle at every step", {})]], size=12.5, color=INK2)
    text(s, 5.45, 4.42, 4.1, 0.55, [[("Calibration error ", {"bold": True}),
                                     (f"{t('eOursPuzzle')} (puzzles), {t('eOursParticipant')} (people): G2 met", {})]],
         size=12.5, color=INK2)
    text(s, X0, 5.05, W0, 0.3, [[("Generalisation (G3): ", {"bold": True}),
                                  ("C-index on new data, and the drop from a random split", {})]], size=13.5)
    tiles = (("Random split", t("cOursRandom"), "reference"),
             ("Unseen puzzles", t("cOursPuzzle"), f"drop {t('dropRandomPuzzle')}"),
             ("Unseen people", t("cOursParticipant"), f"drop {t('dropRandomParticipant')}"),
             ("DeepSeek-V3 graphs", t("cCoderDeepSeekVThree"), f"drop {t('dropCoderDeepSeekVThree')}"),
             ("Llama-4 graphs", t("cCoderLlamaFourMaverick"), f"drop {t('dropCoderLlamaFourMaverick')}"))
    for i, (lab, c, d) in enumerate(tiles):
        x = X0 + i * 1.845
        shape(s, x, 5.42, 1.72, 1.12, fill=PANEL if i == 0 else TEAL_L)
        text(s, x + 0.1, 5.49, 1.52, 0.26, [lab], size=11, color=INK2, align=CENTER)
        text(s, x + 0.1, 5.74, 1.52, 0.42, [[(c, {"bold": True, "color": INK if i == 0 else TEAL})]], size=21,
             align=CENTER)
        text(s, x + 0.1, 6.18, 1.52, 0.26, [d], size=11, color=MUTED, align=CENTER)
    text(s, X0, 6.6, W0, 0.3, [f"Human-coded graphs (43 and 45 attempts): drops {t('dropCoderHumancoderOne')} and "
                               f"{t('dropCoderHumancoderTwo')} with intervals about 0.15 wide, too few to decide"],
         size=11, color=MUTED)
    notes(s, "Manuel", "1 min", f"""Three more checks. On the left, performance by step position, which the feedback asked
for: after only one step the model reaches {t('cOursStepA')}, against {t('cPuzzleOnlyStepA')} for puzzle difficulty
and {t('cGruStepA')} for the GRU without graphs, and it stays level with gradient boosting at every position. On the
right, calibration: predicted and observed rates match across the range, with an expected calibration error of
{t('eOursPuzzle')}, so G2 is met. At the bottom, generalisation: unseen puzzles cost {t('dropRandomPuzzle')} C-index and
unseen people nothing. Applied without retraining to graphs written by DeepSeek or Llama-4, the drop is at most
{max(float(t('dropCoderDeepSeekVThree').replace('−', '-')), float(t('dropCoderLlamaFourMaverick').replace('−', '-'))):.3f},
well within the 0.05 budget, so G3 is met. The human-coded sets are too small to decide. Adnaan will cover censoring and
tutoring.""")


def s_analysis2(s):
    set_title(s, "Results: Analysis – censoring and tutoring")
    copy_slide_number(s)
    picture(s, FIG / "censoring_sensitivity.png", 0.3, 1.02, w=5.35)
    text(s, X0, 3.98, 5.15, 0.8, [[("If timeouts never solve: ", {"bold": True}),
                                   (f"ours beats every alternative ({t('dGbmNever')} over GBM). ", {}),
                                   ("If they solve 1–10 steps later: ", {"bold": True}),
                                   (f"GBM ranks better ({t('curveDiffMin')} to {t('dGbmPlusTen')}) [14]", {})]],
         size=12.5, color=INK2)
    picture(s, FIG / "hint_tradeoff.png", 5.85, 1.02, w=3.7)
    text(s, 5.85, 4.45, 3.7, 0.3, ["one hint, the first time P(solve within 3) < threshold"], size=11, color=MUTED)
    text(s, X0, 4.92, W0, 0.3, [[("Tutoring simulation at p < 0.10 ", {"bold": True}),
                                  ("(offline, unseen puzzles)", {"color": MUTED})]], size=13.5)
    tiles = ((t("hintHitOurs"), "of people who will time out get a hint", TEAL),
             (f"{t('hintLeadOurs')} steps", "median warning before the timeout", TEAL),
             (t("hintFaOurs"), "of people who go on to solve get an unneeded hint", TEAL),
             (t("hintHitFixed"), f"for a fixed 'hint at step k' rule at a similar false-alarm rate "
                                 f"({t('hintFaFixed')})", ORANGE))
    for i, (num, lab, col) in enumerate(tiles):
        x = X0 + i * 2.3125
        shape(s, x, 5.3, 2.2, 1.42, fill=PANEL if col == ORANGE else TEAL_L)
        text(s, x + 0.15, 5.38, 1.95, 0.5, [[(num, {"bold": True, "color": col})]], size=26)
        text(s, x + 0.15, 5.9, 1.95, 0.78, [lab], size=11.5, color=INK2)
    cite(s, "[14] Jackson et al. 2014")
    notes(s, "Adnaan", "1 min 15 s", f"""The feedback asked how much our conclusions depend on treating timeouts as
censored. On the left we replace that assumption: timed-out people would have solved D steps after the clock ran out,
or never. The C-index moves a lot, so the assumption matters, but the ranking is more stable: if timeouts never solve,
we beat every alternative, by {t('dGbmNever')} over boosting; if they would have solved a few steps later, boosting
ranks better, because a finite D says a stuck attempt was close to a solution. On the right is an offline tutoring
simulation: one hint the first time the forecast of solving within three steps drops below a threshold. At 0.10 it
reaches {t('hintHitOurs')} of people who will time out, a median of {t('hintLeadOurs')} steps before the end, and only
{t('hintFaOurs')} of people who go on to solve get a hint they did not need. A fixed 'hint at step k' rule at a similar
false-alarm rate reaches {t('hintHitFixed')}.""")


def s_conclusion(s):
    clear_body(s)
    maxdrop = max(float(t("dropCoderDeepSeekVThree").replace("−", "-")),
                  float(t("dropCoderLlamaFourMaverick").replace("−", "-")), float(t("dropRandomPuzzle")))
    rows = [["Goal / constraint", "Status", "Evidence"],
            ["Causal, censored, any graph size", "met", "by construction; leakage tests"],
            ["G1: beat every baseline", "partly", f"+{t('gainMinOthers')} to +{t('gainMaxOthers')} over "
                                                  f"{N['nBeaten']}; tie with GBM + puzzle"],
            ["G2: ECE below 0.05", "met", f"{t('eOursPuzzle')} (puzzles), {t('eOursParticipant')} (people)"],
            ["G3: drop at most 0.05", "met", f"≤ {maxdrop:.3f} on puzzles, people, LLM coders; humans inconclusive"]]
    colors = {(i, 1): (ORANGE if rows[i][1] == "partly" else TEAL) for i in range(1, 5)}
    table(s, X0, 1.1, [1.75, 0.85, 2.3], rows, row_h=0.78, size=12.5, bold_cols=(0, 1), colors=colors)
    text(s, 5.6, 1.1, 3.95, 0.32, [[("Pros", {"bold": True, "color": TEAL})]], size=16)
    text(s, 5.6, 1.5, 3.95, 1.9, ["One calibrated forecast after every step, for any horizon up to 10",
                                  "Uses every attempt, including the 46.5% that time out",
                                  "Learns its own graph features: no feature design for a new task"],
         size=13, bullets=True, spacing=5)
    text(s, 5.6, 3.45, 3.95, 0.32, [[("Cons", {"bold": True, "color": ORANGE})]], size=16)
    text(s, 5.6, 3.85, 3.95, 2.0, ["Only ties gradient boosting on features we designed",
                                   "Counts steps, not seconds",
                                   "Ranking against boosting depends on the censoring assumption",
                                   "Tutoring result is offline only"], size=13, bullets=True, spacing=5)
    shape(s, X0, 5.95, W0, 0.78, fill=TEAL_L)
    text(s, X0 + 0.2, 6.0, W0 - 0.4, 0.68, [[("Next: ", {"bold": True, "color": TEAL}),
                                             ("model the timeout as its own outcome · add the spoken words · stack with "
                                              f"boosting (a plain rank average already reaches {t('cRankAverage')}) · "
                                              "a live study of forecast-triggered hints", {})]], size=13, anchor=MIDDLE)
    notes(s, "Adnaan", "50 s", f"""To conclude. The design meets its structural constraints by construction, and the
calibration and generalisation goals are met. Beating every baseline is only partly met, because we tie a well-tuned
gradient boosting model on features we designed for this task. On the plus side, one model gives a calibrated
forecast after every step, uses all attempts including timeouts, and learns its own graph features. On the minus side,
it only ties boosting, it counts steps rather than seconds, its ranking depends on the censoring assumption, and the
tutoring result is offline. Next we would model the timeout as its own outcome, add the spoken words, stack the two
models, since a simple rank average already reaches {t('cRankAverage')}, and test forecast-triggered hints live.""")


REFS = ["[1] Koedinger & Aleven (2007). Exploring the assistance dilemma in experiments with cognitive tutors. "
        "Educ. Psychol. Rev.",
        "[2] Beck & Gong (2013). Wheel-spinning: students who fail to master a skill. AIED.",
        "[3] Wurgaft, Prystawski, Gandhi, Zhang, Tenenbaum & Goodman (2025). Scaling up the think-aloud method. CogSci.",
        "[4] Piech et al. (2015). Deep knowledge tracing. NeurIPS.",
        "[5] Supianto, Hayashi & Hirashima (2016). Visualizations of problem-posing activity sequences. RPTEL.",
        "[6] Xu, Hu, Leskovec & Jegelka (2019). How powerful are graph neural networks? ICLR.",
        "[7] Hu et al. (2020). Strategies for pre-training graph neural networks. ICLR.",
        "[8] Gensheimer & Narasimhan (2019). A scalable discrete-time survival model for neural networks. PeerJ.",
        "[9] Cox (1972). Regression models and life-tables. JRSS B.",
        "[10] Friedman (2001). Greedy function approximation: a gradient boosting machine. Ann. Stat.",
        "[11] Harrell, Lee & Mark (1996). Multivariable prognostic models. Stat. Med.",
        "[12] Guo, Pleiss, Sun & Weinberger (2017). On calibration of modern neural networks. ICML.",
        "[13] Field & Welsh (2007). Bootstrapping clustered data. JRSS B.",
        "[14] Jackson et al. (2014). Relaxing the independent censoring assumption in the Cox model. Stat. Med."]


def s_references(s):
    clear_body(s)
    text(s, X0, 1.0, 4.45, 4.7, REFS[:7], size=11, color=INK2, spacing=7)
    text(s, 5.1, 1.0, 4.45, 4.7, REFS[7:], size=11, color=INK2, spacing=7)
    line(s, X0, 5.75, 9.55, 5.75, color=LINE)
    text(s, X0, 5.9, W0, 0.55, [[("Thank you — questions?", {"bold": True})]], size=28, align=CENTER)
    text(s, X0, 6.5, W0, 0.3, ["Code, folds and predictions: github.com/mohd-adnaan/think-aloud-llms (branch "
                               "final-project)"], size=12, color=MUTED, align=CENTER)
    notes(s, "Adnaan", "10 s", "Thank you, we are happy to take questions.")


# ------------------------------------------------------------------ assembly
def build():
    prs = Presentation(BASE)
    S = {i + 1: sl for i, sl in enumerate(prs.slides)}
    old_notes = {i: (sl.notes_slide.notes_text_frame.text if sl.has_notes_slide else "") for i, sl in S.items()}
    ids = prs.slides._sldIdLst
    id_of = {i: el for i, el in zip(S, list(ids))}
    # add the new slide first, while every old part name still exists (avoids a clashing slideN.xml)
    new = prs.slides.add_slide(prs.slide_layouts[4])           # Title Only, for the second analysis slide
    el = ids[-1]
    ids.remove(el)
    ids.insert(list(ids).index(id_of[15]) + 1, el)
    for i in (3, 7, 9, 10, 18):     # merged into the slide before them, or empty (10)
        prs.part.drop_rel(id_of[i].rId)
        ids.remove(id_of[i])

    s_title(S[1])
    s_intro(S[2])
    s_problem(S[4])
    s_constraints(S[5])
    s_resources(S[6], old_notes[6])
    s_analysis_data(S[8])
    s_solution(S[11], old_notes[11])
    s_architecture(S[12])
    s_metrics(S[13])
    s_results(S[14])
    s_analysis1(S[15])
    s_analysis2(new)
    s_conclusion(S[16])
    s_references(S[17])
    for sl in list(prs.slides)[1:]:
        style_title(sl)
    prs.save(OUT)
    print("wrote", OUT, len(prs.slides), "slides")
    write_script(prs)


def write_script(prs, wpm=140):
    """Speaker notes as one rehearsal script, with a time check per speaker at about 140 words a minute."""
    import re
    lines, per = ["# ECSE 552 Group 6: speaker script", ""], {}
    for i, sl in enumerate(prs.slides, 1):
        txt = sl.notes_slide.notes_text_frame.text.strip()
        head, _, body = txt.partition("\n")
        body = body.split("\n\nBackground notes")[0]
        m = re.match(r"\[(\w+), about (.+)\]", head)
        who = m.group(1) if m else "?"
        words = len(body.split())
        per[who] = per.get(who, 0) + words
        title_ = sl.shapes.title.text_frame.text if sl.shapes.title is not None else ""
        lines += [f"## {i}. {title_.strip()}", f"*{head.strip('[]')}; {words} words, about {60 * words / wpm:.0f} s spoken*",
                  "", " ".join(body.split()), ""]
    total = sum(per.values())
    lines[1:1] = ["Spoken time at %d words a minute: " % wpm + ", ".join(f"{k} {v / wpm:.1f} min" for k, v in per.items())
                  + f"; total {total / wpm:.1f} min of the 15.", ""]
    (OUT.parent / "speaker_script.md").write_text("\n".join(lines))
    print(f"speaker script: {total} words, {total / wpm:.1f} min at {wpm} wpm")


if __name__ == "__main__":
    sys.exit(build())
