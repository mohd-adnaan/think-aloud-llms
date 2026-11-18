# other graph coders for the robustness tests: DeepSeek-V3, Llama-4 and the two human coders
# every coder is lined up with the Claude trials by (pid, raw trial index), so the outcome labels,
# exclusions, folds and keys stay exactly the same and only the coded graph changes
import pandas as pd

from src.dataset.load import DEFAULT_CODER, EXPERIMENT, ROOT, load_trials

MACHINE = {"deepseek": "deepseek-v3-0324", "llama4": "llama4-maverick-instruct-basic"}
HUMAN = {
    "human_ben": ("data/manual-coded/full-experiment/full-experiment-trials-annotated-ben.csv", "ben_annotation"),
    "human_ced": ("data/manual-coded/full-experiment/full-experiment-trials-annotated-ced.csv", "annotation"),
}
NAMES = {"claude": DEFAULT_CODER, **MACHINE, **{h: h for h in HUMAN}}


def aligned_trials(coder: str) -> pd.DataFrame:
    # trials table in load_trials() format whose code column comes from another coder
    base = load_trials()
    if coder == DEFAULT_CODER:
        return base
    if coder in MACHINE.values():
        raw = pd.read_csv(ROOT / f"data/coded/{EXPERIMENT}/{EXPERIMENT}_model-{coder}.csv")
        col = "lm_code_translation"
    elif coder in HUMAN:
        path, col = HUMAN[coder]
        raw = pd.read_csv(ROOT / path)
    else:
        raise ValueError(f"unknown coder {coder}")
    raw = (raw.rename(columns={"trial_index": "orig_trial_index", col: "other_code"})
           [["pid", "orig_trial_index", "other_code"]]
           .drop_duplicates(["pid", "orig_trial_index"]))
    out = base.merge(raw, on=["pid", "orig_trial_index"], how="inner")
    return out.assign(lm_code_translation=out["other_code"]).drop(columns="other_code")
