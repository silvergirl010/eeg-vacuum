"""Cross-session motor-imagery benchmark (Session 1 train -> Session 2 test).

Evaluates broadband Riemannian, Filter-Bank Riemannian, and Filter-Bank Riemannian +
unsupervised Euclidean Alignment, reporting window accuracy, Cohen's kappa, and
false-command rate under the live CommandGate.

Usage:
  # Public BCI Competition IV-2a dataset (requires `pip install moabb`):
  python benchmark.py --subjects 1 2 3 4 5 6 7 8 9 --out-md docs/benchmark_bci2a.md

  # Fast offline synthetic cross-session benchmark with spatial headset shift:
  python benchmark.py --synthetic --subjects 1 2 3 --out-md docs/benchmark_synth.md
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score

import config
from controller import CommandGate
from decoder import MIDecoder, make_windows
from robot import Cmd

FS = 250
PIPELINES = [
    ("riemann", {"mode": "riemann", "align": False}),
    ("fb-riemann", {"mode": "fb-riemann", "align": False}),
    ("fb-riemann+ea", {"mode": "fb-riemann", "align": True}),
]


def _synthetic_session(rng, n_trials_per_class=20, fs=FS, secs=4.0, spatial_mix=None):
    ch_names = config.CHANNEL_NAMES
    idx = {n: i for i, n in enumerate(ch_names)}
    erd = {
        "left_hand": ["C4", "FC4", "CP4"],
        "right_hand": ["C3", "FC3", "CP3"],
        "feet": ["Cz"],
        "rest": [],
    }
    t = np.arange(int(fs * secs)) / fs
    E, y = [], []
    for cls, chans in erd.items():
        for _ in range(n_trials_per_class):
            x = rng.normal(0, 4.0, (len(ch_names), t.size))
            for c in range(len(ch_names)):
                ph = rng.uniform(0, 2 * np.pi, 2)
                x[c] += 6.0 * np.sin(2 * np.pi * 10.0 * t + ph[0]) + 3.0 * np.sin(2 * np.pi * 21.0 * t + ph[1])
            for name in chans:
                i = idx[name]
                x[i] = rng.normal(0, 4.0, t.size) + 0.22 * x[i]
            if spatial_mix is not None:
                x = spatial_mix @ x
            E.append(x)
            y.append(cls)
    return np.asarray(E), np.asarray(y)


def _evaluate_split(Xtr, ytr, Xte, yte, fs, mapping, *, prefiltered, pipeline_cfg):
    Wtr, wy_tr, _ = make_windows(Xtr, ytr, fs, step_s=0.5, prefiltered=prefiltered)
    Wte, wy_te, g_te = make_windows(Xte, yte, fs, step_s=config.STEP_S, prefiltered=prefiltered)

    dec = MIDecoder(
        mode=pipeline_cfg["mode"],
        fs=fs if pipeline_cfg["mode"] == "fb-riemann" else None,
        align=pipeline_cfg["align"],
    ).fit(Wtr, wy_tr)
    if pipeline_cfg["align"]:
        dec.adapt_alignment(Wte)

    probs = [dec.proba(w) for w in Wte]
    preds = [max(p, key=p.get) for p in probs]
    acc = float(accuracy_score(wy_te, preds))
    kappa = float(cohen_kappa_score(wy_te, preds))

    gate = CommandGate(mapping)
    false_moves = 0
    prev_g = None
    for p, true_cls, g_id in zip(probs, wy_te, g_te):
        if g_id != prev_g:
            gate.reset()
            prev_g = g_id
        cmd = gate.update(p)
        expected = Cmd(mapping.get(str(true_cls), "STOP"))
        if cmd != Cmd.STOP and cmd != expected:
            false_moves += 1
    fcr = false_moves / float(max(1, len(probs)))
    return {"acc": acc, "kappa": kappa, "false_cmd_rate": fcr}


def format_markdown_table(summary_rows, title="Cross-Session Benchmark Summary"):
    lines = [
        f"# {title}",
        "",
        "| pipeline | subjects | mean window acc | mean kappa | gated false-cmd rate | chance |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['pipeline']}` | {r['n_subjects']} | {r['mean_acc']:.1%} | "
            f"{r['mean_kappa']:.2f} | {r['false_cmd_rate']:.1%} | 25.0% |"
        )
    lines.append("")
    return "\n".join(lines)


def _aggregate(per_pipeline, out_md=None, title="Cross-Session Benchmark Summary", log=print):
    summary = []
    for name, subj_metrics in per_pipeline.items():
        summary.append(
            {
                "pipeline": name,
                "n_subjects": len(subj_metrics),
                "mean_acc": float(np.mean([m["acc"] for m in subj_metrics])),
                "mean_kappa": float(np.mean([m["kappa"] for m in subj_metrics])),
                "false_cmd_rate": float(np.mean([m["false_cmd_rate"] for m in subj_metrics])),
                "per_subject": subj_metrics,
            }
        )
    md = format_markdown_table(summary, title=title)
    log("\n" + md)
    if out_md is not None:
        out_path = Path(out_md)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        log(f"wrote benchmark report -> {out_path}")
    return summary


def run_synthetic_benchmark(n_subjects=3, n_trials_per_class=20, seed=0, out_md=None, log=print):
    """Offline cross-session benchmark with realistic day-2 electrode impedance/gain shift."""
    per_pipeline = {name: [] for name, _ in PIPELINES}
    for s in range(1, n_subjects + 1):
        rng = np.random.default_rng(seed + s * 101)
        Xtr, ytr = _synthetic_session(rng, n_trials_per_class=n_trials_per_class)
        # Day-2 shift: mild spatial coupling + electrode impedance scaling
        n_ch = len(config.CHANNEL_NAMES)
        shift = np.diag(rng.uniform(0.7, 1.4, size=n_ch)) + 0.08 * rng.normal(size=(n_ch, n_ch))
        Xte, yte = _synthetic_session(rng, n_trials_per_class=n_trials_per_class, spatial_mix=shift)
        for name, cfg in PIPELINES:
            m = _evaluate_split(Xtr, ytr, Xte, yte, FS, config.MAP_OWN, prefiltered=False, pipeline_cfg=cfg)
            m["subject"] = s
            per_pipeline[name].append(m)
            log(f"[synth S{s}] {name:14s}: acc={m['acc']:.1%}  kappa={m['kappa']:.2f}  fcr={m['false_cmd_rate']:.1%}")
    return _aggregate(per_pipeline, out_md=out_md, title="Synthetic Cross-Session Benchmark", log=log)


def run_bci2a_benchmark(subjects, out_md=None, log=print):
    """Real EEG cross-session benchmark on BCI Competition IV-2a (Session 1 -> Session 2)."""
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    lo, hi = config.BAND
    paradigm = MotorImagery(n_classes=4, fmin=lo, fmax=hi)
    dataset = BNCI2014_001()
    per_pipeline = {name: [] for name, _ in PIPELINES}

    for subj in subjects:
        X, y, meta = paradigm.get_data(dataset=dataset, subjects=[int(subj)])
        sess = sorted(meta.session.unique())
        tr = (meta.session == sess[0]).to_numpy()
        te = (meta.session == sess[1]).to_numpy()
        Xtr, ytr, Xte, yte = X[tr], np.asarray(y)[tr], X[te], np.asarray(y)[te]
        for name, cfg in PIPELINES:
            m = _evaluate_split(
                Xtr, ytr, Xte, yte, FS, config.MAP_BNCI2014_001, prefiltered=True, pipeline_cfg=cfg
            )
            m["subject"] = int(subj)
            per_pipeline[name].append(m)
            log(f"[BCI2a S{subj}] {name:14s}: acc={m['acc']:.1%}  kappa={m['kappa']:.2f}  fcr={m['false_cmd_rate']:.1%}")

    return _aggregate(per_pipeline, out_md=out_md, title="BCI Competition IV-2a (Day 1 -> Day 2)", log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3],
                    help="Subject IDs (1..9 for BCI IV-2a, or count in --synthetic)")
    ap.add_argument("--synthetic", action="store_true",
                    help="Run fast offline synthetic cross-session benchmark (no downloads)")
    ap.add_argument("--trials", type=int, default=20, help="Trials/class for --synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-md", default="", help="Optional path to save Markdown summary table")
    a = ap.parse_args()

    out_md = a.out_md or None
    if a.synthetic:
        run_synthetic_benchmark(n_subjects=len(a.subjects), n_trials_per_class=a.trials, seed=a.seed, out_md=out_md)
    else:
        run_bci2a_benchmark(a.subjects, out_md=out_md)


if __name__ == "__main__":
    main()
