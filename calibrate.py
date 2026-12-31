"""Record your own labelled motor-imagery trials (cue-based).

  python calibrate.py --board synthetic                       # test run, no hardware
  python calibrate.py --board cyton --port COM3 --trials 40   # OpenBCI Cyton dongle port

Per trial: 'ready' 2 s -> cue + imagery 4 s -> rest 2-3 s.
Imagine the KINAESTHETIC feeling of the movement (squeezing a ball / pressing a pedal),
do not move, keep jaw and eyes relaxed.  ~40 trials/class = ~25 minutes.

The BrainFlow buffer is drained after every trial so long sessions never lose early
trials to ring-buffer wrap-around, and pressing Ctrl+C saves all completed trials.
"""
import argparse
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from streams import BrainFlowStream

CLASSES = ["left_hand", "right_hand", "feet", "rest"]
TEXT = {
    "left_hand": "<<< LEFT HAND",
    "right_hand": "RIGHT HAND >>>",
    "feet": "BOTH FEET  vvv",
    "rest": "REST  (relax, think of nothing)",
}
IMAGERY_S, EPOCH = 4.0, (0.5, 4.0)       # epoch kept = 0.5 s .. 4.0 s after the cue


def _default_quality_check(epoch, fs):
    """Best-effort quality check; uses decoder.check_signal_quality when available."""
    try:
        from decoder import check_signal_quality
    except ImportError:
        return True, ()
    res = check_signal_quality(epoch, fs)
    return res.ok, res.reasons


def record_trials(
    stream,
    order,
    *,
    ready_s=2.0,
    imagery_s=IMAGERY_S,
    rest_range=(2.0, 3.0),
    epoch=EPOCH,
    classes=CLASSES,
    warmup_s=2.0,
    quality_fn=_default_quality_check,
    sleep_fn=time.sleep,
    log=print,
):
    """Record cue-based trials while draining BrainFlow after every trial.

    Returns (X, y, quality_ok) for all completed trials, including partial progress
    if interrupted by KeyboardInterrupt.
    """
    a0, a1 = int(round(epoch[0] * stream.fs)), int(round(epoch[1] * stream.fs))
    expected_len = a1 - a0
    if expected_len <= 0:
        raise ValueError(f"Invalid epoch window {epoch}")

    X, y, quality_ok = [], [], []
    try:
        if warmup_s > 0:
            sleep_fn(warmup_s)
        stream.pop_all()  # discard warm-up samples so each trial starts clean

        log(f"fs={stream.fs} Hz, {len(stream.eeg)} channels {stream.channel_names}")
        for i, cls in enumerate(order, 1):
            log(f"\n[{i}/{len(order)}] get ready...")
            sleep_fn(ready_s)
            cue = TEXT.get(cls, cls.upper())
            log(f"\a>>> {cue}")
            code = classes.index(cls) + 1
            stream.marker(code)
            sleep_fn(imagery_s)
            log("   relax")
            rest_lo, rest_hi = rest_range
            sleep_fn(random.uniform(rest_lo, rest_hi) if rest_hi > rest_lo else rest_lo)

            # Drain right after every trial to avoid ring-buffer overflow
            chunk = stream.pop_all()
            marks = np.flatnonzero(chunk[stream.marker_ch] > 0)
            if marks.size == 0:
                log("   [WARN] marker missing in trial buffer; skipping trial")
                continue
            m = int(marks[-1])
            if m + a1 > chunk.shape[1]:
                log(f"   [WARN] trial buffer short ({chunk.shape[1] - m} < {a1} samples); skipping")
                continue
            ep = chunk[stream.eeg, m + a0:m + a1]
            if ep.shape[1] != expected_len:
                log("   [WARN] unexpected epoch length; skipping")
                continue

            ok, reasons = quality_fn(ep, stream.fs) if quality_fn is not None else (True, ())
            status = "OK" if ok else f"WARN ({', '.join(reasons)})"
            log(f"   captured {cls} [{status}]")
            X.append(ep)
            y.append(cls)
            quality_ok.append(bool(ok))
    except KeyboardInterrupt:
        log(f"\nInterrupted: keeping {len(X)} completed trial(s).")

    if X:
        return np.asarray(X), np.asarray(y), np.asarray(quality_ok, dtype=bool)
    return (
        np.empty((0, len(stream.eeg), expected_len), dtype=float),
        np.asarray([], dtype=str),
        np.asarray([], dtype=bool),
    )


def save_calibration(out_dir, X, y, *, fs, channels, quality_ok=None, board="", epoch=EPOCH):
    """Save recorded trials and metadata to a timestamped .npz file."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    filepath = out_path / f"calib_{datetime.now():%Y%m%d_%H%M%S}.npz"
    if quality_ok is None:
        quality_ok = np.ones(len(X), dtype=bool)
    np.savez(
        filepath,
        X=np.asarray(X),
        y=np.asarray(y),
        quality_ok=np.asarray(quality_ok, dtype=bool),
        fs=int(fs),
        channels=np.asarray(list(channels)),
        board=str(board),
        epoch_s=np.asarray(epoch, dtype=float),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    return filepath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="synthetic")
    ap.add_argument("--port", default="")
    ap.add_argument("--mac", default="", help="BLE MAC address (Ganglion/Muse)")
    ap.add_argument("--trials", type=int, default=30, help="trials per class")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    if a.trials <= 0:
        raise SystemExit("--trials must be a positive integer")
    if a.seed is not None:
        random.seed(a.seed)

    order = [c for c in CLASSES for _ in range(a.trials)]
    random.shuffle(order)

    with BrainFlowStream(a.board, a.port, mac_address=a.mac) as stream:
        X, y, quality_ok = record_trials(stream, order)
        fs, channels = stream.fs, stream.channel_names

    if len(X) == 0:
        print("No completed trials recorded; nothing saved.")
        return

    filepath = save_calibration(
        a.out, X, y, fs=fs, channels=channels, quality_ok=quality_ok, board=a.board
    )
    n_ok = int(np.sum(quality_ok))
    print(f"saved {len(X)} trials ({n_ok} clean / {len(X) - n_ok} flagged) -> {filepath}")


if __name__ == "__main__":
    main()
