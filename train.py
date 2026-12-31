"""Train and honestly evaluate a motor-imagery decoder from calibrate.py recordings.

  python train.py data/calib_*.npz --out model.joblib
  python train.py data/calib_*.npz --decoder fb-riemann --align --exclude-artifacts --out model.joblib

Cross-validation keeps every trial entirely in train OR test (StratifiedGroupKFold,
zero leakage) and also estimates false-command rate under the live safety gate.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

import config
from controller import CommandGate
from decoder import MIDecoder, check_signal_quality, make_windows
from robot import Cmd


def load_calibration_files(patterns):
    """Expand glob patterns, validate matching fs & channels, and concatenate trials."""
    files = []
    for p in patterns:
        matched = sorted(glob.glob(p))
        if matched:
            files.extend(matched)
        elif Path(p).is_file():
            files.append(p)
    files = list(dict.fromkeys(files))
    if not files:
        raise ValueError(f"No calibration files matched: {patterns}")

    Xs, ys, oks = [], [], []
    ref_fs = None
    ref_channels = None
    ref_n_ch = None

    for f in files:
        d = np.load(f, allow_pickle=True)
        if "X" not in d or "y" not in d or "fs" not in d:
            raise ValueError(f"Calibration file {f} is missing required keys ('X', 'y', 'fs')")
        X_i = np.asarray(d["X"], dtype=float)
        y_i = np.asarray(d["y"])
        fs_i = int(d["fs"])
        if X_i.ndim != 3 or X_i.shape[0] == 0:
            raise ValueError(f"Calibration file {f} has invalid X shape {X_i.shape}")
        if X_i.shape[0] != len(y_i):
            raise ValueError(f"Calibration file {f}: len(X)={X_i.shape[0]} != len(y)={len(y_i)}")

        ch_i = [str(c) for c in d["channels"].tolist()] if "channels" in d else [
            f"CH{k + 1}" for k in range(X_i.shape[1])
        ]
        ok_i = np.asarray(d["quality_ok"], dtype=bool) if "quality_ok" in d else np.ones(len(X_i), dtype=bool)

        if ref_fs is None:
            ref_fs, ref_channels, ref_n_ch = fs_i, ch_i, X_i.shape[1]
        else:
            if fs_i != ref_fs:
                raise ValueError(f"Mismatched sampling rate in {f}: {fs_i} Hz != {ref_fs} Hz")
            if X_i.shape[1] != ref_n_ch or ch_i != ref_channels:
                raise ValueError(
                    f"Mismatched channel layout in {f}: {ch_i} ({X_i.shape[1]}ch) != "
                    f"{ref_channels} ({ref_n_ch}ch)"
                )

        Xs.append(X_i)
        ys.append(y_i)
        oks.append(ok_i)

    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(oks, axis=0), ref_fs, ref_channels


def estimate_gated_false_command_rate(W, wy, groups, dec, mapping, n_splits=5):
    """Estimate false non-STOP command rate during 'rest' / wrong-class windows under CommandGate."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict

    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        return 0.0
    try:
        cv = StratifiedGroupKFold(n_splits=k)
        classes = set(wy)
        for tr, _ in cv.split(W, wy, groups):
            if set(np.asarray(wy)[tr]) != classes:
                raise ValueError("fold missing class")
    except ValueError:
        cv = GroupKFold(n_splits=k)

    probs = cross_val_predict(dec.pipe, W, wy, groups=groups, cv=cv, method="predict_proba")
    class_order = sorted(set(wy))
    gate = CommandGate(mapping)
    false_moves = 0
    total = 0
    prev_g = None
    for p_row, true_cls, g_id in zip(probs, wy, groups):
        if g_id != prev_g:
            gate.reset()
            prev_g = g_id
        p_dict = {c: float(v) for c, v in zip(class_order, p_row)}
        cmd = gate.update(p_dict)
        expected = Cmd(mapping.get(str(true_cls), "STOP"))
        if cmd != Cmd.STOP and cmd != expected:
            false_moves += 1
        total += 1
    return false_moves / float(max(1, total))


def train_model(
    patterns,
    out_path="model.joblib",
    *,
    decoder_mode="fb-riemann",
    clf="auto",
    C=1.0,
    align=False,
    notch_hz=config.NOTCH_HZ,
    car=config.USE_CAR,
    band=config.BAND,
    window_s=config.WINDOW_S,
    step_s=0.5,
    exclude_artifacts=False,
    mapping=None,
    log=print,
):
    """Load recordings, run grouped CV, fit final decoder, and save model + full metadata."""
    X, y, quality_ok, fs, channels = load_calibration_files(patterns)
    n_total = len(X)

    if exclude_artifacts:
        rechecked = np.array([check_signal_quality(ep, fs, notch_hz=notch_hz).ok for ep in X], dtype=bool)
        keep = quality_ok & rechecked
        n_dropped = int(np.sum(~keep))
        if n_dropped:
            log(f"Excluded {n_dropped}/{n_total} artifact-flagged trial(s).")
        X, y = X[keep], y[keep]
        if len(X) < 4:
            raise ValueError(f"Too few clean trials left after artifact exclusion ({len(X)}/{n_total})")

    W, wy, g = make_windows(
        X, y, fs, win_s=window_s, step_s=step_s, prefiltered=False, band=band, notch_hz=notch_hz, car=car
    )
    dec = MIDecoder(C=C, mode=decoder_mode, fs=fs, align=align, clf=clf)
    pred = dec.cv_predict(W, wy, g)
    classes = sorted(set(wy.tolist()))
    acc = float(accuracy_score(wy, pred))
    kappa = float(cohen_kappa_score(wy, pred))
    used_mapping = dict(mapping if mapping is not None else config.MAP_OWN)
    fcr = estimate_gated_false_command_rate(W, wy, g, dec, used_mapping)

    log(f"{len(X)} trials, {len(W)} windows, fs={fs} Hz, {len(channels)}ch {channels}, classes={classes}")
    log(f"Decoder={dec.mode} ({dec.clf_name}, align={dec.align}, notch={notch_hz}Hz, car={car})")
    log(f"CV accuracy {acc:.1%}  (chance {1 / len(classes):.0%})  kappa {kappa:.2f}  gated false-cmd {fcr:.1%}")
    log("confusion (rows=true):\n" + str(confusion_matrix(wy, pred, labels=classes)))
    log(classification_report(wy, pred, labels=classes, digits=3, zero_division=0))
    if acc < 0.60:
        log(
            "\n!! Accuracy is low. Do NOT connect a real robot. Re-check electrode contact, "
            "record more trials, or use fewer classes."
        )

    dec.fit(W, wy)
    meta = {
        "fs": int(fs),
        "n_channels": int(X.shape[1]),
        "channels": list(channels),
        "band": [float(band[0]), float(band[1])],
        "notch_hz": float(notch_hz),
        "car": bool(car),
        "window_s": float(window_s),
        "classes": classes,
        "mapping": used_mapping,
        "cv_acc": acc,
        "cv_kappa": kappa,
        "gated_false_cmd_rate": fcr,
        "n_trials": int(len(X)),
        "n_windows": int(len(W)),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    dec.save(out_path, meta)
    log(f"model -> {out_path}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="Calibration .npz file(s) or glob patterns")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--decoder", choices=["fb-riemann", "riemann"], default="fb-riemann")
    ap.add_argument("--clf", choices=["auto", "lda", "lr"], default="auto")
    ap.add_argument("--C", type=float, default=1.0, help="LogisticRegression C (when clf=lr)")
    ap.add_argument("--align", action="store_true", help="Enable Euclidean Alignment for cross-session transfer")
    ap.add_argument("--notch", type=float, default=config.NOTCH_HZ, help="Mains notch Hz (50, 60, or 0 to disable)")
    ap.add_argument("--car", action="store_true", default=config.USE_CAR, help="Enable Common Average Reference")
    ap.add_argument("--step-s", type=float, default=0.5, help="Sliding window step during training (s)")
    ap.add_argument("--exclude-artifacts", action="store_true", help="Drop artifact-flagged trials before training")
    a = ap.parse_args()

    try:
        train_model(
            a.files,
            out_path=a.out,
            decoder_mode=a.decoder,
            clf=a.clf,
            C=a.C,
            align=a.align,
            notch_hz=a.notch,
            car=a.car,
            step_s=a.step_s,
            exclude_artifacts=a.exclude_artifacts,
        )
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
