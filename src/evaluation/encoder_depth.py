"""Depth experiment: same metrics/labels as final-project; participant bootstrap.

Primary scores use seed-averaged forecasts, pooled across all five test folds.
Seed mean/SD score each seed separately and pool its five folds. All depths use
identical rows. Within-three-step classification omits unknown censored labels.
No test score is used for checkpoint selection (the existing validation C is).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.dataset.load import ROOT
from src.evaluation import metrics as M
from src.evaluation.evaluate import labels, seed_average

RESULTS = ROOT / "results/encoder_depth"
METRICS = ["cindex", "auroc", "ece", "brier"]


class Scores:
    def __init__(self, d):
        self.time = d.time_to_event.to_numpy()
        self.event = d.event.to_numpy()
        self.p = d.p_within3.to_numpy()
        self.y = M.event_within(self.time, self.event, 3)
        self.rr, self.nr = M.ranks(d.risk)
        self.rp, self.np = M.ranks(self.p)

    def stats(self, w=None):
        return np.array([M.cindex_ranked(self.time, self.event, self.rr, self.nr, w),
                         M.auroc_ranked(self.y, self.rp, self.np, w),
                         M.ece(self.y, self.p, w), M.brier(self.y, self.p, w)])


def load_model(encoder, depth, scheme):
    from scripts.run_encoder_depth import paths, complete
    parts, logs = [], []
    for fold in range(5):
        assert complete(encoder, depth, scheme, fold), (encoder, depth, scheme, fold)
        p, log, _ = paths(encoder, depth, scheme, fold)
        d = pd.read_csv(p)
        d["model"] = f"{encoder}_l{depth}"
        parts.append(d)
        logs += json.loads(log.read_text())["runs"]
    return pd.concat(parts, ignore_index=True), logs


def evaluate_all(n_boot=1000, depths=tuple(range(1,7))):
    import torch
    from src.models.graph_survival import GraphSurvivalNet
    lab = labels()
    key = ["pid", "trial_index", "step"]
    rows, differences, runs, positions, horizons = [], [], [], [], []
    for scheme in ("puzzle", "participant"):
        prep, points, seed_scores, data, params = {}, {}, {}, {}, {}
        reference_keys = None
        for encoder in ("gine", "gat"):
            for depth in depths:
                name = f"{encoder}_l{depth}"
                raw, logs = load_model(encoder, depth, scheme)
                for r in logs:
                    # Older fits in this new experiment predate explicit device logging and were CPU runs.
                    r.setdefault("device", "cpu")
                    r.setdefault("device_name", "CPU")
                    r.setdefault("torch_version", "2.7.1+cpu")
                    runs.append(dict(r, model=name, encoder=encoder, layers=depth))
                # Every seed must cover exactly the complete cache identities, not merely equal row counts.
                for seed, s in raw.groupby("seed"):
                    identity = s[key].sort_values(key).reset_index(drop=True)
                    expected = lab[key].sort_values(key).reset_index(drop=True)
                    if not identity.equals(expected):
                        raise ValueError(f"{name} {scheme} seed {seed} has missing/extra snapshots")
                avg = seed_average(raw)
                d = avg.merge(lab, on=key, validate="one_to_one").sort_values(key).reset_index(drop=True)
                if not (d.n_seeds == 3).all():
                    raise ValueError("Each forecast must have three seeds")
                if reference_keys is None:
                    reference_keys = d[key]
                elif not reference_keys.equals(d[key]):
                    raise ValueError("Unequal model coverage")
                data[name] = d
                prep[name] = Scores(d)
                points[name] = prep[name].stats()
                ss = []
                for seed in (0, 1, 2):
                    sd = raw[raw.seed == seed].merge(lab, on=key, validate="one_to_one")
                    ss.append(Scores(sd).stats())
                seed_scores[name] = np.array(ss)
                net = GraphSurvivalNet(7, 10, layers=depth, encoder=encoder)
                params[name] = sum(p.numel() for p in net.parameters())
                for b in (1, 2, 3, 4, 5, 6):
                    sub = d[d.step >= b] if b == 6 else d[d.step == b]
                    if len(sub):
                        for metric, value in zip(METRICS, Scores(sub).stats()):
                            positions.append(dict(scheme=scheme, model=name, encoder=encoder, layers=depth,
                                                  step_bucket="6+" if b == 6 else str(b), metric=metric,
                                                  estimate=value, n_snapshots=len(sub)))
                # The same saved hazard distribution also gives horizon 4/5/6/8 forecasts; no refitting.
                from scripts.run_encoder_depth import paths
                dist = pd.concat([pd.read_csv(paths(encoder, depth, scheme, f)[2]) for f in range(5)])
                probability_cols = [f"p{k}" for k in range(1,11)] + ["p_later"]
                if not np.allclose(dist[probability_cols].sum(axis=1), 1, atol=1e-5):
                    raise ValueError(f"Invalid survival distribution for {name} {scheme}")
                if dist.duplicated(key + ["seed"]).any() or not (dist.groupby(key).seed.nunique() == 3).all():
                    raise ValueError("Missing/duplicated distribution seeds")
                for h in (3, 4, 5, 6, 8):
                    if h == 3:
                        hdata = d.rename(columns={"p_within3": "forecast"})
                    else:
                        dist["forecast"] = dist[[f"p{k}" for k in range(1, h+1)]].sum(axis=1).clip(0,1)
                        hdata = dist.groupby(key, as_index=False).forecast.mean().merge(lab, on=key, validate="one_to_one")
                    if len(hdata) != len(lab):
                        raise ValueError("Incomplete horizon coverage")
                    y = M.event_within(hdata.time_to_event, hdata.event, h)
                    horizons.append(dict(scheme=scheme, model=name, encoder=encoder, layers=depth, horizon=h,
                                         auroc=M.auroc(y, hdata.forecast), brier=M.brier(y, hdata.forecast),
                                         ece=M.ece(y, hdata.forecast), n_known=int(np.isfinite(y).sum())))
        pid_code, pids = pd.factorize(data["gine_l3"].pid)
        G = len(pids)
        rng = np.random.default_rng(552)
        boots = {name: np.empty((n_boot, 4)) for name in prep}
        for b in range(n_boot):
            counts = np.bincount(rng.integers(0, G, G), minlength=G)
            w = counts[pid_code]
            for name, s in prep.items():
                boots[name][b] = s.stats(w)
            if (b+1) % 100 == 0:
                print(f"{scheme}: participant bootstrap {b+1}/{n_boot}", flush=True)
        for name in prep:
            encoder, dep = name.split("_l")
            d = data[name]
            for j, metric in enumerate(METRICS):
                lo, hi = np.nanpercentile(boots[name][:, j], [2.5, 97.5])
                rows.append(dict(scheme=scheme, model=name, encoder=encoder, layers=int(dep), metric=metric,
                                 estimate=points[name][j], ci_low=lo, ci_high=hi,
                                 seed_mean=seed_scores[name][:, j].mean(), seed_sd=seed_scores[name][:, j].std(ddof=1),
                                 parameters=params[name], n_snapshots=len(d), n_participants=G,
                                 n_known_horizon=int(np.isfinite(prep[name].y).sum())))
                delta = boots[name][:, j] - boots["gine_l3"][:, j]
                lo, hi = np.nanpercentile(delta, [2.5, 97.5])
                differences.append(dict(scheme=scheme, model=name, reference="gine_l3", metric=metric,
                                        model_minus_reference=points[name][j]-points["gine_l3"][j],
                                        ci_low=lo, ci_high=hi))
        # Persist each completed scheme, allowing inspection during the second bootstrap.
        for name, obj in [("metrics", rows), ("paired_differences", differences), ("runs", runs),
                          ("by_step", positions), ("horizons", horizons)]:
            pd.DataFrame(obj).to_csv(RESULTS / f"{name}.csv", index=False)


def make_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nbformat as nbf
    from nbclient import NotebookClient

    metrics = pd.read_csv(RESULTS / "metrics.csv")
    depths = sorted(metrics.layers.unique())
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), sharex=True)
    for col, scheme in enumerate(("puzzle", "participant")):
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for encoder, color in (("gine", "#1565c0"), ("gat", "#d45500")):
                d = metrics[(metrics.scheme == scheme) & (metrics.metric == metric) & (metrics.encoder == encoder)].sort_values("layers")
                ax.plot(d.layers, d.estimate, "o-", label=encoder.upper(), color=color)
                ax.fill_between(d.layers, d.ci_low, d.ci_high, alpha=.12, color=color)
            ax.set(ylabel=metric.upper(), title=f"{scheme.capitalize()} holdout" if row == 0 else None)
            ax.set_xticks(depths)
            ax.grid(alpha=.2)
            if row == 0:
                ax.legend()
            if row == 3:
                ax.set_xlabel("Message-passing layers")
    fig.suptitle("GINE/GRU and GAT/GRU: 5 folds, 3 seeds\nSeed-averaged forecasts; shaded 95% participant bootstrap intervals")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(RESULTS / "depth_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    horizons = pd.read_csv(RESULTS / "horizons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, scheme in zip(axes, ("puzzle", "participant")):
        for encoder, style in (("gine", "-"), ("gat", "--")):
            for depth in depths:
                d = horizons[(horizons.scheme == scheme) & (horizons.encoder == encoder) & (horizons.layers == depth)]
                ax.plot(d.horizon, d.auroc, style, marker="o", color=plt.get_cmap("viridis")(depths.index(depth)/max(1,len(depths)-1)),
                        label=f"{encoder.upper()} L{depth}")
        ax.set(xlabel="Future operations", ylabel="AUROC", title=f"{scheme.capitalize()} holdout", xticks=[3,4,5,6,8])
        ax.grid(alpha=.2)
    axes[-1].legend(bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "horizon_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    desc = """# GINE/GRU versus GAT/GRU: one through six message-passing layers

This experiment extends the **final-project** code and dataset. It does not import scores from the earlier pipeline.
The source sample has 4,947 trials from 541 participants. The branch's existing snapshot rules provide 27,136
prediction prefixes from 4,738 trials; 209 trials have no eligible pre-solution prefix and cannot contribute a step forecast.
Both holdouts use five test folds, the next fold for validation, and the other three for training. Each fit uses seeds 0, 1, 2,
width 64, GRU width 64, dropout 0.1, learning rate 0.001, K=10 and the original validation-C early stopping.
GAT has four heads (16 channels each), edge-aware attention, self loops, residual connections, ELU and LayerNorm.
GINE retains its existing implementation. The encoders differ in aggregation and nonlinearities; parameter counts are reported,
so this is an architecture comparison rather than an isolated test of attention. No GAT-specific hyperparameter search was run.

All configurations, including three-layer GINE, use this branch's pipeline. Device/software provenance is reported below. Original saved predictions remain untouched.
Primary scores average the three forecasts **before** scoring; separate seed mean ± sample SD scores each seed over all five folds.
Confidence intervals and paired differences use 1,000 shared participant resamples, preserving all attempts and steps belonging to each person.
These intervals condition on fitted models/folds and do not include retraining uncertainty. They do not adjust for comparing many configurations.

C-index uses the branch's Harrell concordance definition. AUROC, ECE (10 equal-width bins) and Brier use solution within three future
recorded binary operations. Censored rows with an unknown horizon outcome are omitted from classification metrics, not labeled failures.
Scores are snapshot weighted, as in the original branch. Steps are recorded/expanded operations, not seconds or direct measurements of thought.
The longer-horizon table sums the same fitted hazard distribution; it does not retrain models for each horizon.
Observable outcome counts change with the horizon (`n_known` in the table), so cross-horizon scores also reflect a changing evaluation subset.
By-step results and longer-horizon results are descriptive point estimates. Existing censoring sensitivity analyses remain in the main report;
they have not been repeated across every depth. Test curves describe this comparison and should not be used as unbiased estimates for a
depth selected using these same test scores. No tutoring intervention benefit can be inferred from these offline metrics.
"""
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    desc = desc.replace("one through six message-passing layers", "message-passing depths " + ", ".join(map(str,depths)))
    if 10 in depths:
        desc += "\nThe 10-layer models were added after the 1–6 layer experiment was underway. Depths 7, 8 and 9 were not tested. This extension is exploratory.\n"
    runs_table = pd.read_csv(RESULTS / "runs.csv")
    auc = metrics[metrics.metric == "auroc"].pivot(index="layers",columns=["scheme","encoder"],values="estimate")
    auc.columns = [f"{scheme.capitalize()} / {encoder.upper()}" for scheme,encoder in auc.columns]
    paired = pd.read_csv(RESULTS / "paired_differences.csv")
    findings = (f"Completed **{len(runs_table)} fits**, covering both encoders at depths " +
                ", ".join(map(str,depths)) + ". Each encoder/depth uses 30 fits: five folds, two holdouts, three seeds.\n\n"
                "Adding layers produced little consistent improvement.\n\n")
    if 10 in depths:
        findings += "The 10-layer configurations did not establish a large advantage over shallower configurations.\n\n"
        for scheme in ("puzzle","participant"):
            row = paired[(paired.scheme == scheme) & (paired.model == "gat_l10") & (paired.metric == "auroc")].iloc[0]
            findings += (f"- {scheme.capitalize()} holdout: 10-layer GAT versus 3-layer GINE has AUROC difference "
                         f"{row.model_minus_reference:+.5f}, with paired 95% participant-bootstrap interval "
                         f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}].\n")
        findings += ("\nThe small puzzle-holdout gain has an interval excluding zero; the participant-holdout interval includes zero. "
                     "These are unadjusted exploratory comparisons across multiple configurations. "
                     "The comparison also includes the CPU/GPU software change described below.\n")
    if runs_table.device.nunique() > 1 or runs_table.torch_version.nunique() > 1:
        desc += ("\nCompleted CPU fits were retained when training resumed on GPU with a different PyTorch build. "
                 "The runs.csv table records the backend/version per fit. This is a mixed-backend exploratory comparison; "
                 "small differences may also reflect numerical/backend/version changes. A uniform-backend comparison requires "
                 "retraining all configurations on the same software/device.\n")
    desc = desc.replace("1,000 shared", f"{protocol['bootstrap']:,} shared")
    pivot = metrics.pivot(index=["scheme", "encoder", "layers", "parameters"], columns="metric", values="estimate").reset_index()
    html = "<html><head><meta charset='utf-8'><title>Encoder depth comparison</title><style>body{font:16px system-ui;max-width:1150px;margin:40px auto}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}pre{white-space:pre-wrap}</style></head><body>"
    import html as html_module
    html += "<h1>Updated results</h1><pre>" + html_module.escape(findings) + "</pre>"
    html += "<h2>AUROC: solution within three steps</h2>" + auc.to_html(float_format=lambda x: f"{x:.4f}")
    html += "<pre>" + html_module.escape(desc) + "</pre><img src='depth_comparison.png'>"
    html += pivot.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    html += "<h2>Confidence intervals and seed variation</h2>" + metrics.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    html += "<h2>Model minus original three-layer GINE</h2><p>Positive differences favor the model for C/AUROC; negative differences favor it for ECE/Brier. Intervals spanning zero do not establish a difference.</p>"
    html += paired.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    html += "<h2>Future-step horizons</h2><img src='horizon_comparison.png'></body></html>"
    (RESULTS / "report.html").write_text(html, encoding="utf8")

    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = dict(display_name="Project .venv", language="python", name="python3")
    nb.cells = [nbf.v4.new_markdown_cell("# Updated results\n\n" + findings),
        nbf.v4.new_markdown_cell(desc), nbf.v4.new_code_cell(
        "from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n"
        "pd.set_option('display.max_rows', 200)\npd.set_option('display.max_columns', 20)\n"
        "ROOT = Path.cwd()\nif not (ROOT / 'results/encoder_depth').exists(): ROOT = ROOT.parent\n"
        "R = ROOT / 'results/encoder_depth'\nmetrics = pd.read_csv(R / 'metrics.csv')\n"
        "display(Image(filename=str(R / 'depth_comparison.png')))"),
        nbf.v4.new_markdown_cell("## Side-by-side point estimates\nHigher C-index and AUROC are better; lower ECE and Brier are better. Small point-score differences should be read with the paired confidence intervals below."),
        nbf.v4.new_code_cell("for scheme in ['puzzle','participant']:\n"
                            "    print(scheme + ' holdout')\n"
                            "    display(metrics[metrics.scheme == scheme].pivot(index='layers', columns=['encoder','metric'], values='estimate').round(4))"),
        nbf.v4.new_markdown_cell("## Primary scores and participant bootstrap intervals"),
        nbf.v4.new_code_cell("display(metrics.round(5))"),
        nbf.v4.new_markdown_cell("## Mean and SD across seeds\nThese describe three individually scored seeds; the primary score above describes the ensemble forecast."),
        nbf.v4.new_code_cell("display(metrics[['scheme','model','metric','seed_mean','seed_sd']].round(5))"),
        nbf.v4.new_markdown_cell("## Paired differences against the original three-layer GINE\nDifferences are model minus reference; intervals spanning zero do not establish a difference."),
        nbf.v4.new_code_cell("display(pd.read_csv(R / 'paired_differences.csv').round(5))"),
        nbf.v4.new_markdown_cell("## Forecast horizon comparison"),
        nbf.v4.new_code_cell("display(Image(filename=str(R / 'horizon_comparison.png')))\ndisplay(pd.read_csv(R / 'horizons.csv').round(5))"),
        nbf.v4.new_markdown_cell("## Performance by step position\nThe last bucket includes all prefixes at step 6 or later. These are point estimates, with no per-bucket confidence intervals."),
        nbf.v4.new_code_cell("by_step = pd.read_csv(R / 'by_step.csv')\n"
                            "for metric in ['cindex','auroc','ece']:\n"
                            "    print(metric)\n"
                            "    display(by_step[by_step.metric == metric].pivot(index=['scheme','encoder','layers'], columns='step_bucket', values='estimate').round(4))"),
        nbf.v4.new_markdown_cell("## Training, parameter counts and reproducibility\nSee protocol.json for hashes and the frozen protocol, and runs.csv for the device/software used for each fit."),
        nbf.v4.new_code_cell("import json\ndisplay(json.loads((R / 'protocol.json').read_text()))\nruns = pd.read_csv(R / 'runs.csv')\ndisplay(runs.groupby(['scheme','encoder','layers'])[['epochs','best_val_c','seconds']].agg(['mean','std']).round(4))")]
    path = ROOT / "notebooks/Message_Passing_Depth_and_GAT.ipynb"
    path.parent.mkdir(exist_ok=True)
    import sys
    from jupyter_client import KernelManager
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(nb, timeout=300, km=km, resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    nbf.write(nb, path)
