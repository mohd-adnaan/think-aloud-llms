"""
Baseline 5: a language model reads what the person has said so far and estimates P(solve within 3 steps).

Proposal feedback: the LLM baseline must not be Claude 3.5 Sonnet, which coded the graphs, so it does
not get an unfair advantage. check_model() refuses every model family that coded graphs used here
(Claude 3.5 Sonnet, DeepSeek-V3, Llama-4). Default: Qwen2.5-7B-Instruct (open weights, not a coder).

The model sees exactly the information the other models see at step t: the puzzle and the quotes the
coder attached to steps 1..t (src/dataset/cache.load_quotes), nothing after. Zero-shot: the score is
P("Yes") vs P("No") for the first answer token (one forward pass, no sampling, deterministic).
Because a zero-shot probability is not calibrated, `collect` fits a one-feature logistic (Platt)
recalibration on each scheme's training folds and applies it to the test fold; ranking metrics
(concordance, AUROC) are unchanged by this.

Three steps (only `score` needs a GPU and the model weights; see scripts/narval_llm.sh):
  python -m src.baselines.llm_baseline prompts                       # -> data/llm/prompts.jsonl.gz
  python -m src.baselines.llm_baseline score --model <dir or hub id>  # -> data/llm/scores_<name>.csv
  python -m src.baselines.llm_baseline collect --scores data/llm/scores_<name>.csv
"""
import argparse
import gzip
import json
import re

import numpy as np
import pandas as pd

from src.dataset.load import ROOT

LLM_DIR = ROOT / "data/llm"
CODER_FAMILIES = ("claude", "deepseek", "llama-4", "llama4")
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM = "You are an expert in the Game of 24 and in how people solve it."
USER = ("A person is playing the Game of 24 with the numbers {numbers}. They must combine all four numbers, "
        "each exactly once, with +, -, x and / to make exactly 24. They are thinking aloud. These are the things "
        "they have said so far, one line per step they tried:\n\n{quotes}\n\n"
        "They have tried {step} step(s) so far. Will they find a correct solution within their next 3 steps? "
        "Answer Yes or No.")


def check_model(name: str) -> None:
    n = name.lower()
    for fam in CODER_FAMILIES:
        if fam in n:
            raise SystemExit(f"'{name}' is from a model family that coded our graphs ({fam}); "
                             "pick another model for the LLM baseline (proposal feedback).")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().split("/")[-1]).strip("-")


# ------------------------------------------------------------------ 1. prompts
def make_prompts():
    from src.dataset.cache import load_dataset, load_quotes
    snaps, _ = load_dataset()
    quotes = load_quotes()
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    path = LLM_DIR / "prompts.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for s in snaps:
            q = quotes[(s["pid"], s["trial_index"])][: s["n_comments"]]
            text = "\n".join(f"- {x.strip()}" for x in q if x and x.strip()) or "- (nothing yet)"
            nums = ", ".join(s["puzzle"].split("-"))
            f.write(json.dumps(dict(pid=s["pid"], trial_index=int(s["trial_index"]), step=int(s["step"]),
                                    user=USER.format(numbers=nums, quotes=text, step=s["step"]))) + "\n")
    print("wrote", path, len(snaps), "prompts")


# ------------------------------------------------------------------ 2. score (GPU)
def score(model_name, prompts_path, out_path, batch, limit=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_model(model_name)
    rows = [json.loads(line) for line in gzip.open(prompts_path, "rt")]
    if limit:
        rows = rows[:limit]
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(dev).eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No")]
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["user"]}],
                                     tokenize=False, add_generation_prompt=True) for r in rows]
    out = []
    with torch.no_grad():
        for b in range(0, len(texts), batch):
            enc = tok(texts[b:b + batch], return_tensors="pt", padding=True).to(dev)
            logits = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, -1)
            ly = torch.logsumexp(lp[:, yes], -1)
            ln = torch.logsumexp(lp[:, no], -1)
            p = torch.sigmoid(ly - ln).cpu().numpy()          # P(Yes | Yes or No)
            out.extend(p.tolist())
            if b // batch % 50 == 0:
                print(f"{b + len(p)}/{len(texts)}", flush=True)
    df = pd.DataFrame({"pid": [r["pid"] for r in rows], "trial_index": [r["trial_index"] for r in rows],
                       "step": [r["step"] for r in rows], "p_yes": out})
    df["model_name"] = model_name
    df.to_csv(out_path, index=False)
    print("wrote", out_path)


# ------------------------------------------------------------------ 3. collect -> shared format
def collect(scores_path, name=None):
    from sklearn.linear_model import LogisticRegression

    from src.dataset.cache import load_dataset
    from src.dataset.folds import N_FOLDS, split_masks
    from src.dataset.predictions import save_predictions, within_k_labels

    sc = pd.read_csv(scores_path)
    check_model(str(sc.model_name.iloc[0]))
    name = name or f"llm_{slug(str(sc.model_name.iloc[0]))}"
    snaps, _ = load_dataset()
    meta = pd.DataFrame([{k: s[k] for k in ("pid", "trial_index", "step", "event", "time_to_event",
                                              "puzzle_fold", "participant_fold")} for s in snaps])
    m = meta.merge(sc[["pid", "trial_index", "step", "p_yes"]], on=["pid", "trial_index", "step"], how="inner")
    usable, y = within_k_labels(m.event, m.time_to_event)
    z = np.log(np.clip(m.p_yes.to_numpy(), 1e-6, 1 - 1e-6) / np.clip(1 - m.p_yes.to_numpy(), 1e-6, 1))[:, None]
    parts = []
    for scheme in ("puzzle", "participant"):
        for f in range(N_FOLDS):
            train, _, test = (x.to_numpy() for x in split_masks(m, scheme, f))
            tr = train & usable
            lr = LogisticRegression().fit(z[tr], y[tr])          # Platt scaling on training folds only
            p = lr.predict_proba(z[test])[:, 1]
            part = m.loc[test, ["pid", "trial_index", "step"]].copy()
            part.insert(0, "model", name)
            part.insert(1, "scheme", scheme)
            part.insert(2, "test_fold", f)
            part.insert(3, "seed", 0)
            part["risk"], part["p_within3"] = p, p
            parts.append(part)
    out = ROOT / "data/predictions" / f"{name}.csv"
    save_predictions(pd.concat(parts, ignore_index=True), out)
    print("wrote", out, "covering", len(m), "of", len(meta), "snapshots")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prompts", "score", "collect"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompts", default=str(LLM_DIR / "prompts.jsonl.gz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.action == "prompts":
        make_prompts()
    elif a.action == "score":
        LLM_DIR.mkdir(parents=True, exist_ok=True)
        score(a.model, a.prompts, a.out or LLM_DIR / f"scores_{slug(a.model)}.csv", a.batch, a.limit)
    else:
        collect(a.scores)
