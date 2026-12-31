"""No hardware: replay real EEG of the public BCI Competition IV-2a data set.

  python demo_offline.py --subject 1 --mode drive
  python demo_offline.py --subject 3 --mode goto --decoder fb-riemann --align

Trains on session 1 (calibration day) and replays session 2 (another day) window by
window, matching the live decoding pipeline. Needs: pip install moabb
(first run downloads ~40 MB per subject). 2a has 4 classes: left_hand, right_hand,
feet, tongue (22 channels, 250 Hz).
"""
import argparse
import random

import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

import config
import house_map as hm
from controller import ControlLoop, EStop
from decoder import MIDecoder, make_windows
from robot import SimRobot
from view import SimView

FS = 250


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--mode", choices=["drive", "goto"], default="drive")
    ap.add_argument("--decoder", choices=["fb-riemann", "riemann"], default="fb-riemann")
    ap.add_argument("--align", action="store_true", help="Unsupervised Euclidean Alignment on session 2")
    ap.add_argument("--map", default="", help="Optional custom .json/.yaml house map")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    lo, hi = config.BAND
    X, y, meta = MotorImagery(n_classes=4, fmin=lo, fmax=hi).get_data(
        dataset=BNCI2014_001(), subjects=[a.subject]
    )
    sess = sorted(meta.session.unique())
    tr, te = (meta.session == sess[0]).to_numpy(), (meta.session == sess[1]).to_numpy()
    Xtr, ytr, Xte, yte = X[tr], np.asarray(y)[tr], X[te], np.asarray(y)[te]

    W, wy, _ = make_windows(Xtr, ytr, FS, prefiltered=True)
    dec = MIDecoder(mode=a.decoder, fs=FS, align=a.align).fit(W, wy)
    Wt, wty, _ = make_windows(Xte, yte, FS, step_s=config.STEP_S, prefiltered=True)
    if a.align:
        dec.adapt_alignment(Wt)

    probs = [dec.proba(w) for w in Wt]
    acc = float(np.mean([max(p, key=p.get) == t for p, t in zip(probs, wty)]))
    print(
        f"subject {a.subject} ({a.decoder}, align={a.align}): "
        f"window accuracy on session 2 = {acc:.1%} (chance 25%)"
    )

    house = hm.HouseMap.from_file(a.map) if a.map else hm.DEFAULT_MAP
    robot, estop = SimRobot(house_map=house), EStop()
    loop = ControlLoop(robot, config.MAP_BNCI2014_001, mode=a.mode, estop=estop, house_map=house)
    view = SimView(robot, estop, enabled=not a.no_gui, loop=loop, house_map=house)

    script = (
        ["feet"] * 3 + ["right_hand"] + ["feet"] * 3 + ["left_hand"] + ["feet"] * 2
        if a.mode == "drive"
        else ["right_hand"] * 2 + ["feet"] * 3
    )
    for intent in script:
        if view.closed:
            break
        idx = random.choice(np.flatnonzero(yte == intent))
        ep = Xte[idx]
        n = int(round(config.WINDOW_S * FS))
        print(f"\nuser imagines: {intent}")
        for s in range(0, ep.shape[1] - n + 1, int(round(config.STEP_S * FS))):
            if view.closed:
                break
            p = dec.proba(ep[:, s:s + n])
            cmd = loop.step(p)
            top = max(p, key=p.get)
            print(f"  decoded {top:10s} p={p[top]:.2f} -> {cmd.value}")
            view.update(f"{cmd.value:9s} {loop.state}", proba=p)

    if a.mode == "goto" and not view.closed:
        for _ in range(400):
            loop.step({"left_hand": 0.25, "right_hand": 0.25, "feet": 0.25, "tongue": 0.25})
            view.update(f"{loop.state}")
            if loop.state == "MENU" or view.closed:
                break

    print("\nfinal pose (x, y, theta):", tuple(round(v, 2) for v in robot.pose))
    if view.enabled and not view.closed:
        input("press Enter to close")
        view.close()


if __name__ == "__main__":
    main()
