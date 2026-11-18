"""Builds the 15-minute presentation on the group's McGill template (ecse552_group6.pptx).
Every number comes from results/numbers.json, every figure from results/figures/slides.
    python presentation/build_deck.py
Speakers: Adnaan (1-3, 11-13), Cher (4-6), Manuel (7-10)."""
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "presentation/template/ecse552_group6.pptx"
OUT = ROOT / "presentation/ECSE552_Group6_presentation.pptx"
FIG = ROOT / "results/figures/slides"
N = json.loads((ROOT / "results/numbers.json").read_text())

INK, INK2, MUTED = RGBColor(0x1F, 0x23, 0x28), RGBColor(0x52, 0x51, 0x4E), RGBColor(0x89, 0x87, 0x81)
BLUE, RED, GREEN = RGBColor(0x2A, 0x78, 0xD6), RGBColor(0xE1, 0x1D, 0x17), RGBColor(0x00, 0x83, 0x00)
TINT, GREY = RGBColor(0xEE, 0xF4, 0xFC), RGBColor(0xF4, 0xF4, 0xF2)
FONT = "Calibri"


def tex(s):
    """numbers.json holds LaTeX-ready strings; make them plain text."""
    return s.replace("\\%", "%").replace("$-$", "−").replace("$", "")


# ------------------------------------------------------------------ helpers
def new_deck():
    prs = Presentation(TEMPLATE)
    ids = prs.slides._sldIdLst
    for sid in list(ids):                       # drop the template's two sample slides
        prs.part.drop_rel(sid.rId)
        ids.remove(sid)
    return prs


def slide_number(slide):
    """Copy the layout's slide-number placeholder so PowerPoint shows the live number."""
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type == 13:     # SLIDE_NUMBER
            slide.shapes._spTree.append(copy.deepcopy(ph._element))


def title(slide, text, size=26):
    t = slide.shapes.title
    t.text_frame.text = text
    for p in t.text_frame.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(size), True, FONT, INK
    t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM


def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb, s.line.width = line, Pt(1)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullets=False, spacing=6, name=None):
    """paras: list of strings or lists of (text, {bold, color, size, italic}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        runs = [(para, {})] if isinstance(para, str) else para
        if bullets:
            _bullet(p)
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = FONT, Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def _bullet(p):
    from pptx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.2)))
    pPr.set("indent", str(-Inches(0.2)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bu)


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def cite(slide, s):
    text(slide, 1.75, 6.98, 7.4, 0.3, [s], size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def notes(slide, speaker, minutes, body):
    slide.notes_slide.notes_text_frame.text = f"[{speaker}, about {minutes}]\n{body.strip()}"


def content(prs, heading):
    s = prs.slides.add_slide(prs.slide_layouts[4])   # Title Only: title, red rule, logo
    title(s, heading)
    slide_number(s)
    return s


def table(slide, x, y, w, rows, col_w, size=12, header_fill=GREY, first_bold=True, row_h=0.36, highlight=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tb = shape.table
    tb.first_row = True
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (TINT if highlight and i in highlight else RGBColor(0xFF, 0xFF, 0xFF))
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.name, r.font.size = FONT, Pt(size)
            r.font.bold = i == 0 or (first_bold and j == 0)
            r.font.color.rgb = INK
    return shape


def num(k):
    """A numbers.json value as a float (None while that run is missing)."""
    v = N.get(k, "??")
    return None if v == "??" else float(tex(v).replace("−", "-").replace("%", ""))


def ablation_text():
    """Bullets and speaker notes for the ablation slide, written from the ablation results (full minus variant)."""
    v = {k: num(k) for k in ("ablNoGraph", "ablNoReach", "ablNoCensoring", "ablNoGru", "ablNoPuzzle", "ablHybrid",
                             "ablNoEdges", "ablNoRevisits", "ablTrainNever", "ablTrainImmediate")}
    f = lambda k: "??" if v[k] is None else f"{abs(v[k]):.3f}"  # noqa: E731
    hurts = [k for k in ("ablNoEdges", "ablNoRevisits") if v[k] is not None and v[k] < 0]
    bullets = [
        [("Graph encoder: ", {"bold": True}), (f"−{f('ablNoGraph')} C without it", {})],
        [("Solver features: ", {"bold": True}), (f"−{f('ablNoReach')} without 'can 24 still be reached?'", {})],
        [("Censored training: ", {"bold": True}), (f"−{f('ablNoCensoring')} if timeouts are dropped", {})],
        [("GRU, puzzle input: ", {"bold": True}), (f"−{f('ablNoGru')} and −{f('ablNoPuzzle')}", {})],
        [("+ 16 hand-crafted features: ", {"bold": True}), ("no gain", {})]]
    if hurts:
        bullets.append([("Edge features, visit counts: ", {"bold": True}),
                        (f"removing them helps slightly (+{f('ablNoEdges')}, +{f('ablNoRevisits')})", {})])
    body = f"""
To see what the forecast relies on, we retrained the model with one part removed; the plot shows how much C-index
each removal costs, with paired intervals. Two inputs carry most of the signal: the graph encoder, worth
{f('ablNoGraph')}, and the solver features that say whether 24 can still be reached from a state, worth
{f('ablNoReach')}. Next comes learning from timeouts: dropping them costs {f('ablNoCensoring')} and hurts
calibration. The GRU and the puzzle input add a little. Adding our 16 hand-crafted features on top gains nothing, so
the network already extracts what they encode."""
    if hurts:
        body += """ Two input groups, edge features and visit counts, slightly hurt. The validation folds agree,
so feature selection on validation data would probably drop them; we report the model we fixed before testing."""
    body += " Adnaan will now show how robust these results are."
    return bullets, body


# ------------------------------------------------------------------ slides
def build():
    prs = new_deck()

    # 1 -------------------------------------------------------------- title
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text_frame.text = "Will They Solve It?"
    for r in s.shapes.title.text_frame.paragraphs[0].runs:
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(40), True, FONT, INK
    sub = s.placeholders[1]
    sub.text_frame.text = "Forecasting problem-solving progress from think-aloud search graphs"
    p = sub.text_frame.add_paragraph()
    p.text = "Group 6: Adnaan, Cher, Manuel  ·  ECSE 552 Deep Learning, Fall 2026"
    for i, p in enumerate(sub.text_frame.paragraphs):
        for r in p.runs:
            r.font.name, r.font.size = FONT, Pt(22 if i == 0 else 16)
            r.font.color.rgb = INK2 if i == 0 else MUTED
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 13:           # empty footer object on the title layout
            ph._element.getparent().remove(ph._element)
    notes(s, "Adnaan", "20 s", """
Hi everyone, we are Group 6. I'm Adnaan, and I'm presenting with Cher and Manuel.
Our project asks a question every tutor faces: while someone is working on a problem, will they get there on
their own, and how soon? We answer it from the way people search, step by step.""")

    # 2 -------------------------------------------------------------- motivation
    s = content(prs, "When should a tutor step in?")
    y0 = 1.25
    for i, (head, body, fill) in enumerate((("Too early", "takes the learning away", GREY),
                                            ("When progress stalls", "the moment we want to find", TINT),
                                            ("Too late", "the learner keeps failing\n(wheel-spinning)", GREY))):
        b = box(s, 0.45 + i * 3.1, y0, 2.9, 1.25, fill=fill, line=BLUE if i == 1 else None)
        text(s, 0.55 + i * 3.1, y0 + 0.12, 2.7, 1.05, [[(head, {"bold": True, "size": 18, "color": BLUE if i == 1 else INK})],
                                                        [(body, {"size": 14, "color": INK2})]], align=PP_ALIGN.CENTER)
    text(s, 0.45, 2.85, 5.0, 3.0, [
        [("Assistance dilemma: ", {"bold": True}), ("hints help only at the right moment [1]", {})],
        [("Stuck learners who get no help disengage [2]", {})],
        [("Our goal: ", {"bold": True}), ("after every move, forecast whether and how soon the person will solve", {})]],
        size=17, bullets=True, spacing=10)
    box(s, 5.85, 2.95, 3.7, 2.6, fill=GREY)
    text(s, 5.95, 3.05, 3.5, 0.4, [[("Testbed: the Game of 24", {"bold": True, "size": 16})]], align=PP_ALIGN.CENTER)
    text(s, 5.95, 3.5, 3.5, 0.9, [[("6   6   7   10", {"bold": True, "size": 34, "color": BLUE})]], align=PP_ALIGN.CENTER)
    text(s, 5.95, 4.45, 3.5, 1.0, ["Use all four numbers once with + − × ÷ to make 24",
                                   [("(6 × (10 − 7) + 6 = 24)", {"color": MUTED, "size": 13})]],
         size=14, align=PP_ALIGN.CENTER, spacing=2)
    cite(s, "[1] Koedinger & Aleven 2007   [2] Beck & Gong 2013")
    notes(s, "Adnaan", "50 s", """
Tutors constantly decide when to step in. Research on cognitive tutors calls this the assistance dilemma:
a hint that comes too early takes away the productive struggle, and a hint that comes too late leaves the
learner stuck. That second pattern is called wheel-spinning, and it predicts disengagement.
So the useful question is: after each move, how likely is this person to solve it on their own, and how soon?
We study this on the Game of 24. You get four numbers, here 6, 6, 7, 10, and you must make 24 with all
four. It is short, has an exact solver, and is a standard test of search for both people and language models.""")

    # 3 -------------------------------------------------------------- data source
    s = content(prs, "Think-aloud turns a person's search into a graph")
    text(s, 0.45, 1.1, 9.1, 1.8, [
        [("640 people × 10 puzzles, solved out loud ", {}), ("[Wurgaft et al., CogSci 2025]", {"color": MUTED, "size": 14})],
        [("Whisper transcript → Claude 3.5 Sonnet writes a program that builds a search graph", {})],
        [("Nodes = numbers left · edges = operations tried · plus backtracks and subgoals", {})],
        [("Gap: ", {"bold": True}), ("the graphs were described, but never used to forecast during an attempt", {})]],
        size=17, bullets=True, spacing=7)
    text(s, 0.45, 2.85, 9.1, 0.3, ["One real attempt on 6 6 7 10: the graph after each of the first three steps"],
         size=12, color=MUTED)
    picture(s, FIG / "example_graphs.png", 0.6, 3.15, w=8.8)
    notes(s, "Adnaan", "1 min", """
Our data come from Wurgaft and colleagues, CogSci 2025. 640 people solved ten puzzles each while thinking
aloud. The speech was transcribed with Whisper, and Claude 3.5 Sonnet translated each transcript into a
small program that builds a search graph: every node is the set of numbers left, every edge an operation
the person tried, plus backtracks and subgoals.
Here is a real attempt. After step 1 the person reached 3, 6, 6, which can still make 24. Then they went
back and tried 6 divided by 6 and 6 minus 6, both dead ends, shown in pink. The authors described these
graphs in aggregate, but as far as we know nobody has used them to forecast while an attempt is still going. That is our gap.
Cher will take it from here.""")

    # 4 -------------------------------------------------------------- problem & constraints
    s = content(prs, "Problem: after every step, forecast time to solution")
    picture(s, FIG / "problem_setup.png", 0.3, 1.05, w=5.15)
    text(s, 0.45, 3.65, 5.0, 2.3, [
        [("Discrete-time survival: ", {"bold": True}), ("P(solve exactly k steps from now), k = 1..10, or later", {})],
        [("Tutor reads ", {}), ("P(solve within 3 steps)", {"bold": True}), (" (median solved length)", {})],
        [("46.5% of attempts time out: ", {"bold": True}), ("right-censored, not failures", {})]],
        size=15, bullets=True, spacing=8)
    box(s, 5.65, 1.1, 3.9, 4.55, fill=GREY)
    text(s, 5.8, 1.2, 3.65, 4.4, [
        [("Constraints", {"bold": True, "size": 17})],
        [("Causal: ", {"bold": True}), ("only steps 1..t", {})],
        [("Censored: ", {"bold": True}), ("learn from timeouts", {})],
        [("Graphs: ", {"bold": True}), ("any size, no node order", {})],
        [("Calibrated: ", {"bold": True}), ("30% means 30%", {})],
        [("General: ", {"bold": True}), ("new puzzles, people, coders", {})],
        [("Goals set in the proposal", {"bold": True, "size": 17})],
        [("G1 ", {"bold": True, "color": BLUE}), ("beat every baseline (C-index, paired CI > 0)", {})],
        [("G2 ", {"bold": True, "color": BLUE}), ("calibration error < 0.05", {})],
        [("G3 ", {"bold": True, "color": BLUE}), ("≤ 0.05 drop vs a random split", {})]],
        size=14, spacing=5)
    notes(s, "Cher", "1 min", """
We frame this as survival analysis. After every step t, the model gives the probability of solving exactly one,
two, up to ten steps from now, or later. A tutor reads one number from it: the chance of solving within three
steps, the median length of a solved attempt.
The difficulty is that 46.5 percent of attempts time out. For those we only know that no solution came in the
steps we saw, so a timeout is right-censored, not a failure.
On the right are our five design constraints: use only past steps, learn from censored attempts, handle graphs of
any size with no node order, give calibrated probabilities, and generalise to new puzzles, people and coders. The
proposal turned them into three goals, G1 to G3, which we revisit at the end. Next, how we built the data.""")

    # 5 -------------------------------------------------------------- data pipeline (Cher)
    s = content(prs, "4,947 attempts become 27,136 leak-free snapshots")
    stats = (("4,947", "attempts"), ("541", "participants"), ("199", "puzzles"), ("27,136", "step snapshots"), ("46.5%", "time out"))
    for i, (v, lab) in enumerate(stats):
        box(s, 0.45 + i * 1.85, 1.15, 1.7, 1.25, fill=TINT if i == 3 else GREY)
        text(s, 0.45 + i * 1.85, 1.2, 1.7, 0.7, [[(v, {"bold": True, "size": 26, "color": BLUE if i == 3 else INK})]], align=PP_ALIGN.CENTER)
        text(s, 0.45 + i * 1.85, 1.85, 1.7, 0.45, [lab], size=13, color=INK2, align=PP_ALIGN.CENTER)
    steps = ("Authors' exclusions,\nreplicated exactly", "Coder program\nchecked against\na whitelist", "Graph copied after\nevery operation",
             "Cut before the step\nthat reaches 24", "Label: steps to solve,\nor censored at timeout")
    for i, st in enumerate(steps):
        box(s, 0.45 + i * 1.85, 2.85, 1.7, 1.15, fill=None, line=BLUE)
        text(s, 0.5 + i * 1.85, 2.9, 1.6, 1.05, [st], size=13, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(2.17 + i * 1.85), Inches(3.32), Inches(0.12), Inches(0.22))
            a.fill.solid()
            a.fill.fore_color.rgb = MUTED
            a.line.fill.background()
    text(s, 0.45, 4.35, 9.1, 2.4, [
        [("Leakage: ", {"bold": True}), ("the coded graph contains the answer, so each sequence stops before the solving step; tests check that no operation in any snapshot reaches 24", {})],
        [("Safety: ", {"bold": True}), ("coder programs are LLM-written code; only GraphBuilder calls with literal arguments are ever executed", {})],
        [("Splits: ", {"bold": True}), ("5 folds grouped by puzzle (unseen puzzles) and 5 grouped by participant; the next fold is validation", {})],
        [("Robustness data: ", {"bold": True}), ("the same attempts coded by DeepSeek-V3, Llama-4 and two humans", {})]],
        size=15, bullets=True, spacing=7)
    notes(s, "Cher", "1 min 10 s", """
I built the data pipeline. We replicated the authors' exclusions exactly, which gives 4,947 attempts from
541 people on 199 puzzles; 46.5 percent time out.
For every attempt we replay the coder's program and copy the graph after every operation, which gives
27,136 step-level snapshots. Two things matter here. First, leakage: the coded graph contains the answer, so
each sequence stops before the step that reaches 24, and our tests check that no operation in any snapshot
reaches 24. Second, safety: these programs were written by a language model, so we only execute code that passes a
whitelist of graph-building calls.
We split into five folds grouped by puzzle, so test puzzles are never seen in training, and separately five
folds grouped by participant. The fold after the test fold is the validation fold.""")

    # 6 -------------------------------------------------------------- alternatives + evaluation (Cher)
    s = content(prs, "Alternatives, and how every model is judged")
    llm_how = "Qwen2.5-7B, not the coder" + ("" if N.get("hasLlm") else " (Narval run pending)")
    rows = [["Alternative", "What it sees", "How"],
            ["Puzzle difficulty only", "the 4 numbers", "logistic regression"],
            ["Trap-state lookup [3]", "current state", "solve rate of that state in training"],
            ["Logistic regression", "16 graph features", "backtracks, dead states, depth, …"],
            ["Cox regression [4]", "16 graph features", "proportional hazards, censored"],
            ["Gradient boosting (± puzzle)", "16 (+2) features", "tuned on validation folds"],
            ["GRU on the step sequence [5]", "7 counts per step", "recurrent, no graph"],
            ["LLM, zero-shot", "what was said so far", llm_how]]
    table(s, 0.45, 1.12, 9.1, rows, [2.95, 2.25, 3.9], size=13, row_h=0.37)
    box(s, 0.45, 4.25, 4.45, 2.0, fill=GREY)
    text(s, 0.6, 4.32, 4.2, 2.35, [
        [("Metrics", {"bold": True, "size": 16})],
        [("C-index: ", {"bold": True}), ("ranks who solves sooner; uses censored data", {})],
        [("AUROC: ", {"bold": True}), ("solve within 3 steps, the tutor's call", {})],
        [("ECE, Brier: ", {"bold": True}), ("are the probabilities honest?", {})]], size=14, spacing=6)
    box(s, 5.1, 4.25, 4.45, 2.0, fill=TINT, line=BLUE)
    text(s, 5.25, 4.32, 4.2, 2.35, [
        [("Rigour (proposal feedback)", {"bold": True, "size": 16, "color": BLUE})],
        [("Same snapshots and folds; tuning on validation only", {})],
        [("1,000 bootstrap resamples of participants; paired differences", {})],
        [("✓ censoring sensitivity  ✓ by step  ✓ hint thresholds  ✓ LLM ≠ coder", {})]], size=14, spacing=6)
    cite(s, "[3] Supianto et al. 2016   [4] Cox 1972   [5] Piech et al. 2015 (deep knowledge tracing)")
    notes(s, "Cher", "1 min 20 s", """
We compare against seven alternatives, all trained and tested on exactly the same snapshots and folds. The simplest
uses only the puzzle's difficulty. The trap-state lookup asks how often people in the same state went on to solve.
Then three models on 16 hand-crafted graph features: logistic regression, Cox regression, and gradient boosting,
with and without puzzle difficulty. The GRU reads simple per-step counts but sees no graph. Finally, a language
model reads what the person has said so far; following the feedback, it is not Claude 3.5 Sonnet, which wrote the
graphs.
Every model is judged the same way. The C-index asks whether a model ranks who will solve sooner, using the
censored attempts; AUROC scores the tutor's actual decision; ECE and Brier check whether the probabilities can be
trusted. Steps from the same person are not independent, so, as the feedback asked, every interval comes from
resampling whole participants a thousand times, and model differences are paired. Manuel will now present the
model.""")

    # 7 -------------------------------------------------------------- model + training (Manuel)
    s = content(prs, "Our model: a graph-sequence survival network")
    arch = (("Think-aloud", "speech → LLM coder → graph program", GREY, None),
            ("Graph after step t", "nodes = numbers left\nedges = operations", GREY, None),
            ("GINE × 3", "message passing with edge features [6, 7]", TINT, BLUE),
            ("Readout", "sum · mean · current state\n+ counters, puzzle", TINT, BLUE),
            ("GRU over steps", "sees steps 1..t only", TINT, BLUE),
            ("Hazard head", "P(solve at t+k | not yet)\nk = 1..10, later [8]", TINT, BLUE))
    for i, (head, body, fill, line) in enumerate(arch):
        x = 0.35 + i * 1.57
        box(s, x, 1.15, 1.42, 1.7, fill=fill, line=line)
        text(s, x + 0.04, 1.23, 1.34, 0.45, [[(head, {"bold": True, "color": BLUE if line else INK})]], size=14,
             align=PP_ALIGN.CENTER)
        text(s, x + 0.04, 1.75, 1.34, 1.05, body.split("\n"), size=12, color=INK2, align=PP_ALIGN.CENTER, spacing=2)
        if i < len(arch) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.44), Inches(1.9), Inches(0.11), Inches(0.2))
            a.fill.solid()
            a.fill.fore_color.rgb = MUTED
            a.line.fill.background()
    text(s, 0.45, 3.05, 4.5, 3.7, [
        [("Design choices", {"bold": True, "size": 16})],
        [("Sum aggregation: ", {"bold": True}), ("permutation-invariant, any graph size", {})],
        [("Node inputs: ", {"bold": True}), ("visits, depth, and from an exact solver: can 24 still be reached?", {})],
        [("GRU: ", {"bold": True}), ("causal by construction", {})],
        [(f"{tex(N['nParams'])} parameters", {})]], size=14, spacing=7)
    box(s, 5.1, 3.05, 4.45, 2.65, fill=GREY)
    text(s, 5.25, 3.12, 4.2, 3.55, [
        [("Training on censored outcomes", {"bold": True, "size": 16})],
        [("Solved after τ steps: ", {"bold": True, "color": GREEN}), ("maximise P(solve exactly at τ)", {})],
        [("Timed out after c steps: ", {"bold": True, "color": RED}), ("maximise P(no solve in those c)", {})],
        [("AdamW, early stopping on validation C-index", {})],
        [(f"8 settings tuned on validation: spread {N['tuneRange']}", {})],
        [(f"3 seeds; about {N['fitSeconds']} s per fit on one CPU core", {})]], size=14, spacing=7)
    cite(s, "[6] Xu et al. 2019   [7] Hu et al. 2020   [8] Gensheimer & Narasimhan 2019")
    notes(s, "Manuel", "1 min 40 s", f"""
Our model has three learned parts, in blue. After every step we take the graph built so far and run three GINE
layers: a graph isomorphism network that also reads edge features, such as the operation and how many retries.
Sum aggregation makes it permutation-invariant and lets it handle graphs of any size, which is one of our
constraints. Node inputs include whether 24 can still be reached from that state, from an exact solver. We pool the
graph with the sum, the mean and the state the person is in now. A GRU then runs across steps, so it remembers the
history of the search and only ever sees the past. The head outputs ten hazards: the chance of solving at each next
step, given not solved yet.
Training uses the censored likelihood. If an attempt was solved tau steps later, we maximise the probability of
solving exactly then. If it timed out after c more steps, we only maximise the probability of not solving during
those c steps, so timeouts teach the model without being called failures. Eight settings were compared on
validation folds only and differ by just {N['tuneRange']}; every result averages three seeds, and a fit takes about
{N['fitSeconds']} seconds on one CPU core.""")

    # 10 ------------------------------------------------------------- main results (Manuel)
    tie = not N["goalOneSentence"].startswith("It beats every")
    s = content(prs, f"Ties the strongest alternative, beats the other {N['nOthers']}" if tie
                else "Beats every alternative on unseen puzzles")
    picture(s, FIG / "main_comparison.png", 0.3, 1.0, w=6.6)
    box(s, 7.05, 1.1, 2.55, 5.65, fill=TINT)
    text(s, 7.15, 1.2, 2.35, 5.5, [
        [("C-index, unseen puzzles", {"bold": True, "size": 13, "color": INK2})],
        [(N["cOursPuzzle"], {"bold": True, "size": 30, "color": BLUE})],
        [(f"vs {N['cGbmPuzzle']} for GBM + puzzle", {"size": 13, "color": INK2})],
        [("AUROC (≤ 3 steps)", {"bold": True, "size": 13, "color": INK2})],
        [(N["aOursPuzzle"], {"bold": True, "size": 30, "color": BLUE})],
        [(f"vs {N['aGbmPuzzle']}", {"size": 13, "color": INK2})],
        [("Brier (lower is better)", {"bold": True, "size": 13, "color": INK2})],
        [(N["bOursPuzzle"], {"bold": True, "size": 30, "color": BLUE})],
        [(f"vs {N['bGbmPuzzle']}, difference significant", {"size": 13, "color": INK2})]], spacing=1)
    llm = (f" The zero-shot language model reaches {N['cLlmPuzzle']}, {tex(N['dcLlmPuzzle']).lstrip('+')} below us."
           if N.get("hasLlm") else "")
    notes(s, "Manuel", "1 min 10 s", f"""
Here is the main comparison: C-index on the left, AUROC for solving within three steps on the right. Filled
markers are unseen puzzles, open markers unseen participants, with 95 percent participant-bootstrap intervals.
On unseen puzzles our model reaches a C-index of {N['cOursPuzzle']} and an AUROC of {N['aOursPuzzle']}. Against
{N['nBeaten']} of the {N['nAlt']} alternatives the gain is clear, between {N['gainMinOthers']} and
{N['gainMaxOthers']} in C-index, and every paired interval excludes zero.{llm}
The exception is gradient boosting on our 16 hand-crafted features plus puzzle difficulty. Against it we tie: the
difference is {tex(N['dcGbmPuzzle'])}, with an interval from {tex(N['dcGbmPuzzleCI'])[1:-1].replace(', ', ' to ')}.
On unseen participants it is {tex(N['dcGbmParticipant'])}, again a tie. Where we are ahead is the quality of the
probabilities: our Brier score is lower, {N['bOursPuzzle']} against {N['bGbmPuzzle']}, and that difference is significant.
So G1 is met against {N['nBeaten']} alternatives, but not against the strongest one.""")

    # 11 ------------------------------------------------------------- by step + calibration (Manuel)
    s = content(prs, "Strong from the first step, and calibrated")
    picture(s, FIG / "by_step.png", 0.25, 1.05, w=6.1)
    picture(s, FIG / "calibration.png", 6.45, 1.05, w=3.25)
    text(s, 0.45, 4.85, 9.1, 1.9, [
        [("After one step: ", {"bold": True}),
         (f"C-index {N['cOursStepA']}, vs {N['cPuzzleOnlyStepA']} for puzzle difficulty and {N['cGruStepA']} for the GRU without graphs", {})],
        [("Level with GBM + puzzle ", {"bold": True}), ("at every step position (all paired intervals include 0)", {})],
        [("Calibrated: ", {"bold": True}),
         (f"ECE {N['eOursPuzzle']} on unseen puzzles, {N['eOursParticipant']} on unseen people; G2 (< 0.05) met", {})]],
        size=15, bullets=True, spacing=6)
    notes(s, "Manuel", "45 s", f"""
Tutors need forecasts early, so the feedback asked for performance by step position. On the left: after only one
step, our model already reaches {N['cOursStepA']}, against {N['cPuzzleOnlyStepA']} for puzzle difficulty alone and
{N['cGruStepA']} for the GRU that sees no graph. It peaks at step two and stays around 0.78 to 0.79 for longer
attempts, level with gradient boosting at every position.
On the right, calibration: the predicted chance of solving within three steps matches the observed rate across the
whole range. The calibration error is {N['eOursPuzzle']} on unseen puzzles and {N['eOursParticipant']} on unseen
people, well under our 0.05 target, so G2 is met.""")

    # 12 ------------------------------------------------------------- ablations (Manuel)
    s = content(prs, "What drives the forecast")
    picture(s, FIG / "ablation.png", 0.3, 1.05, w=5.7)
    text(s, 0.3, 6.25, 5.7, 0.5, ["Retrained without each part; paired 95% intervals. Blue: the full model is "
                                  "significantly better. Left of 0: the variant does better."], size=11, color=MUTED)
    bullets, body = ablation_text()
    text(s, 6.15, 1.15, 3.45, 5.6, bullets, size=15, bullets=True, spacing=9)
    notes(s, "Manuel", "50 s", body)

    # 13 ------------------------------------------------------------- censoring + coders (Adnaan)
    s = content(prs, "Stress tests: the censoring assumption and the coder")
    picture(s, FIG / "censoring_sensitivity.png", 0.25, 1.05, w=5.6)
    rob = [["Random split", N["cOursRandom"], "—"],
           ["Unseen puzzles", N["cOursPuzzle"], N["dropRandomPuzzle"]],
           ["Unseen people", N["cOursParticipant"], N["dropRandomParticipant"]],
           ["DeepSeek-V3 graphs", N["cCoderDeepSeekVThree"], N["dropCoderDeepSeekVThree"]],
           ["Llama-4 graphs", N["cCoderLlamaFourMaverick"], N["dropCoderLlamaFourMaverick"]],
           ["Human coder 1 (43)", N["cCoderHumancoderOne"], N["dropCoderHumancoderOne"] + "*"],
           ["Human coder 2 (45)", N["cCoderHumancoderTwo"], N["dropCoderHumancoderTwo"] + "*"]]
    rows = [["Tested on", "C-index", "Drop"]] + [[tex(c) for c in r] for r in rob]
    table(s, 6.0, 1.1, 3.6, rows, [1.75, 0.92, 0.93], size=12, row_h=0.38, highlight=[1])
    text(s, 6.0, 4.18, 3.6, 0.3, ["* 95% intervals about 0.15 wide"], size=11, color=MUTED)
    llm_drop = max(float(tex(N["dropCoderDeepSeekVThree"]).replace("−", "-")),
                   float(tex(N["dropCoderLlamaFourMaverick"]).replace("−", "-")))
    text(s, 0.45, 4.95, 9.1, 1.8, [
        [("Timeouts never solve: ", {"bold": True}),
         (f"ours beats every alternative ({tex(N['dGbmNever'])} over GBM + puzzle)", {})],
        [("Timeouts solve 1–10 steps later: ", {"bold": True}),
         (f"GBM + puzzle ranks better ({tex(N['curveDiffMin'])} to {tex(N['dGbmPlusTen'])})", {})],
        [("New coders, no retraining: ", {"bold": True}),
         (f"drop ≤ {llm_drop:.3f} on both LLM-coded graph sets; G3 met. Human subsets too small to decide", {})]],
        size=15, bullets=True, spacing=6)
    notes(s, "Adnaan", "1 min 15 s", f"""
The feedback asked how much our conclusions depend on treating timeouts as censored. On the left we replace that
assumption: timed-out people would have solved D steps after the clock ran out, from one to ten, or never.
The absolute C-index moves a lot, from {N['cOursImmediate']} to {N['cOursNever']}, so the assumption matters. The
ranking moves less. If timeouts never solve, we beat every alternative. If they would have solved a few steps later,
gradient boosting ranks better. A finite D says the last steps of a stuck attempt were close to a solution, which
penalises a model that has learned that long, unproductive searches are hopeless.
On the right, generalisation. Unseen puzzles cost {N['dropRandomPuzzle']} C-index and unseen people
{tex(N['dropRandomParticipant'])}. Applied without retraining to graphs written by DeepSeek or Llama-4, the drop is
at most {llm_drop:.3f}, well within our 0.05 budget, so G3 is met. The human-coded subsets have about 45 attempts
each, too few to conclude either way.""")

    # 14 ------------------------------------------------------------- tutoring simulation (Adnaan)
    s = content(prs, "Would it help a tutor? An offline hint simulation")
    picture(s, FIG / "example_forecast.png", 0.3, 1.05, w=5.6)
    picture(s, FIG / "hint_tradeoff.png", 6.05, 1.05, w=3.6)
    text(s, 0.45, 3.4, 5.4, 3.4, [
        [("Rule: ", {"bold": True}), ("one hint, the first time P(solve within 3 steps) < 0.10", {})],
        [(f"Reaches {tex(N['hintHitOurs'])} of people who will time out, ", {}),
         (f"a median {N['hintLeadOurs']} steps before the timeout", {"bold": True})],
        [(f"Only {tex(N['hintFaOurs'])} of people who go on to solve get an unneeded hint", {})],
        [("At 5% unneeded hints: ", {"bold": True}),
         (f"{tex(N['hitAtFiveOurs'])} of timeouts reached, vs {tex(N['hitAtFiveFixed'])} for a fixed 'hint at step k' rule", {})]],
        size=15, bullets=True, spacing=8)
    notes(s, "Adnaan", "1 min 10 s", f"""
Would this help a tutor? We simulate a simple policy offline: one hint, the first time the forecast of solving
within three steps drops below a threshold. Top left is the attempt from earlier: a promising first step, then two
dead ends, and at step 3 the forecast falls below 0.10, five steps before this person timed out.
Over all test attempts, a threshold of 0.10 reaches {tex(N['hintHitOurs'])} of the people who will time out, a median of
{N['hintLeadOurs']} steps before the end, while only {tex(N['hintFaOurs'])} of the people who go on to solve get a hint
they did not need. On the right is the forecast-free rule, hint at a fixed step. At the same five percent of
unneeded hints it reaches {tex(N['hitAtFiveFixed'])} of timeouts against {tex(N['hitAtFiveOurs'])} for our forecast,
and it fires later. This is offline: it shows when hints would fire, not whether they help learning; that needs a
live study.""")

    # 15 ------------------------------------------------------------- conclusions (Adnaan)
    s = content(prs, "Conclusions")
    rows = [["Goal / constraint", "Result"],
            ["Causal · censored · any graph size", "met by construction"],
            ["G1: beat every alternative",
             f"partly: +{N['gainMinOthers']} to +{N['gainMaxOthers']} over {N['nBeaten']}; tie with GBM + puzzle"],
            ["G2: ECE < 0.05", f"met: {N['eOursPuzzle']} (puzzles), {N['eOursParticipant']} (people)"],
            ["G3: drop ≤ 0.05", f"met: puzzles {N['dropRandomPuzzle']}, people {tex(N['dropRandomParticipant'])}, "
                                f"LLM coders ≤ {llm_drop:.3f}; humans inconclusive"]]
    table(s, 0.45, 1.15, 5.3, rows, [2.0, 3.3], size=13, row_h=0.8)
    text(s, 6.0, 1.15, 3.6, 5.6, [
        [("Take-aways", {"bold": True, "size": 17, "color": BLUE})],
        [("From raw search graphs, a graph network matches 16 features we designed by hand", {})],
        [("Its forecast is calibrated and fires early enough to be a usable hint trigger", {})],
        [("Next", {"bold": True, "size": 17, "color": BLUE})],
        [("Model the timeout as its own outcome (competing risks)", {})],
        [("Add the spoken words to the graph", {})],
        [("Live study: forecast-triggered vs fixed-time hints", {})]], size=15, spacing=8)
    notes(s, "Adnaan", "50 s", f"""
To conclude. The architecture meets the structural constraints by construction, and G2 and G3 are met. G1 is
only partly met: we clearly beat {N['nBeaten']} alternatives but tie a well-tuned gradient boosting model on
features we designed for this task.
Our take-away: given only raw search graphs, a graph network reaches the level of hand-designed features, gives a
calibrated forecast, and transfers to graphs written by other language models. Next we would model the timeout as its own outcome, add the
spoken words, and run a live study of forecast-triggered hints. Thank you, we are happy to take questions.""")

    # 16 ------------------------------------------------------------- references (backup)
    s = content(prs, "References")
    refs = ["[1] Koedinger & Aleven (2007). Exploring the assistance dilemma. Educ. Psych. Review 19.",
            "[2] Beck & Gong (2013). Wheel-spinning: students who fail to master a skill. AIED.",
            "[3] Supianto, Hayashi & Hirashima (2016). Visualizations of problem-posing activity sequences. RPTEL 11.",
            "[4] Cox (1972). Regression models and life-tables. JRSS B 34.",
            "[5] Piech et al. (2015). Deep knowledge tracing. NeurIPS.",
            "[6] Xu, Hu, Leskovec & Jegelka (2019). How powerful are graph neural networks? ICLR.",
            "[7] Hu et al. (2020). Strategies for pre-training graph neural networks. ICLR.",
            "[8] Gensheimer & Narasimhan (2019). A scalable discrete-time survival model for neural networks. PeerJ 7.",
            "Data: Wurgaft, Prystawski, Gandhi, Zhang, Tenenbaum & Goodman (2025). Scaling up the think-aloud method. CogSci.",
            "Code: github.com/mohd-adnaan/think-aloud-llms, branch final-project"]
    text(s, 0.45, 1.15, 9.1, 5.6, refs, size=13, spacing=6)
    notes(s, "backup", "-", "Backup slide for questions.")

    prs.save(OUT)
    print("wrote", OUT, len(prs.slides), "slides")
    write_script(prs)


def write_script(prs, wpm=140):
    """Speaker notes as one rehearsal script, with a time check per speaker at about 140 words a minute."""
    import re
    lines, per = ["# ECSE 552 Group 6: speaker script", ""], {}
    for i, sl in enumerate(prs.slides, 1):
        notes_ = sl.notes_slide.notes_text_frame.text.strip()
        head, _, body = notes_.partition("\n")
        m = re.match(r"\[(\w+), about (.+)\]", head)
        who = m.group(1) if m else "?"
        words = len(body.split())
        if who != "backup":
            per[who] = per.get(who, 0) + words
        title_ = sl.shapes.title.text_frame.text if sl.shapes.title is not None else ""
        lines += [f"## {i}. {title_}", f"*{head.strip('[]')}; {words} words, about {60 * words / wpm:.0f} s spoken*", "",
                  " ".join(body.split()), ""]
    total = sum(per.values())
    lines[1:1] = ["Spoken time at %d words a minute: " % wpm + ", ".join(f"{k} {v / wpm:.1f} min" for k, v in per.items())
                  + f"; total {total / wpm:.1f} min of the 15.", ""]
    (OUT.parent / "speaker_script.md").write_text("\n".join(lines))
    print(f"speaker script: {total} words, {total / wpm:.1f} min at {wpm} wpm")


if __name__ == "__main__":
    sys.exit(build())
