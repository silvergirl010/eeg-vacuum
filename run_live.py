"""Closed loop: EEG -> signal quality -> decoder -> safety gate -> robot.

  # no hardware at all (random synthetic EEG -> mostly STOP, shows the safety behaviour)
  python run_live.py --board synthetic --model model.joblib --robot sim
  # OpenBCI + simulator with custom map
  python run_live.py --board cyton --port COM3 --model model.joblib --robot sim --mode goto --map maps/apartment_example.json
  # OpenBCI + your own vacuum board (ESP32 over USB-serial with bidirectional safety ACK)
  python run_live.py --board cyton --port COM3 --model model.joblib --robot serial --robot-port COM5 --serial-ack
  # OpenBCI + Roomba Open Interface (with cliff polling)
  python run_live.py --board cyton --port COM3 --model model.joblib --robot roomba --robot-port COM6 --roomba-cliffs

Terminal e-stop: type  s  + Enter  (r + Enter resets).  In the simulator: SPACE.
ALWAYS keep a PHYSICAL stop within reach; this software is not a safety system.
"""
import argparse
import signal
import time

import config
import house_map as hm
from controller import ControlLoop, EStop
from decoder import MIDecoder, check_signal_quality, preprocess
from robot import Cmd, RoombaOIRobot, SerialASCIIRobot, SimRobot
from streams import BrainFlowStream, is_stale_age
from view import SimView


def validate_cli_args(args):
    """Fail fast on incompatible CLI options BEFORE opening any hardware serial ports."""
    if args.robot in ("serial", "roomba") and not str(args.robot_port).strip():
        raise ValueError(f"--robot-port is required when --robot {args.robot} is selected")
    if args.mode == "goto" and args.robot in ("serial", "roomba"):
        raise ValueError(
            "goto mode needs a robot that reports its pose (simulator, or a SLAM robot). "
            f"A bare {args.robot} robot has no pose localisation."
        )


def validate_stream_model(stream, meta, mapping):
    """Verify sampling rate, channel count/order, and class mapping match the trained model."""
    model_fs = meta.get("fs")
    if model_fs is not None and int(stream.fs) != int(model_fs):
        raise ValueError(f"sampling rate {stream.fs} Hz != model {model_fs} Hz: re-calibrate")

    model_n_ch = meta.get("n_channels")
    if model_n_ch is None and "channels" in meta:
        model_n_ch = len(meta["channels"])
    if model_n_ch is not None and len(stream.eeg) != int(model_n_ch):
        raise ValueError(
            f"stream channel count ({len(stream.eeg)}) != model channel count ({model_n_ch})"
        )

    model_channels = meta.get("channels")
    stream_channels = getattr(stream, "channel_names", None)
    if model_channels and stream_channels and list(model_channels) != list(stream_channels):
        print(
            f"WARN: channel names differ from model ({stream_channels} != {model_channels}); "
            "verify your electrode montage."
        )

    model_classes = set(meta.get("classes", ()))
    if model_classes and not (model_classes & set(mapping.keys())):
        raise ValueError(
            f"none of model classes {sorted(model_classes)} appear in command mapping {sorted(mapping)}"
        )


def safe_shutdown(robot=None, stream=None, view=None):
    """Stop and close every resource in isolated blocks so one I/O failure never leaks others."""
    if robot is not None:
        try:
            robot.send(Cmd.STOP)
        except Exception:
            pass
        try:
            robot.close()
        except Exception:
            pass
    if stream is not None:
        try:
            stream.stop()
        except Exception:
            pass
    if view is not None:
        try:
            view.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="synthetic")
    ap.add_argument("--port", default="")
    ap.add_argument("--mac", default="", help="BLE MAC address (Ganglion/Muse)")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--robot", choices=["sim", "serial", "roomba"], default="sim")
    ap.add_argument("--robot-port", default="")
    ap.add_argument("--robot-baud", type=int, default=115200,
                    help="Serial/Roomba baud: 115200 (ESP32, Roomba 600+/Create 2) or 57600 (500 series)")
    ap.add_argument("--serial-ack", action="store_true",
                    help="Enable bidirectional ACK + bumper/cliff/e-stop telemetry for firmware_esp32.ino")
    ap.add_argument("--roomba-cliffs", action="store_true",
                    help="Also poll Roomba cliff sensor packets (9-12) on every move")
    ap.add_argument("--mode", choices=["drive", "goto"], default="drive")
    ap.add_argument("--map", default="", help="Optional custom .json/.yaml house map for simulator")
    ap.add_argument("--notch", type=float, default=None, help="Override mains notch Hz (default: model meta)")
    ap.add_argument("--no-artifact-reject", action="store_true",
                    help="Disable real-time EOG/EMG/flatline artifact rejection (NOT recommended)")
    ap.add_argument("--max-age", type=float, default=config.MAX_DATA_AGE_S,
                    help="Stale EEG data timeout in seconds")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()

    try:
        validate_cli_args(a)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    dec, meta = MIDecoder.load(a.model)
    mapping = dict(meta.get("mapping", config.MAP_OWN))
    n_channels = meta.get("n_channels") or (len(meta["channels"]) if "channels" in meta else None)
    channel_names = meta.get("channels") or config.CHANNEL_NAMES
    band = tuple(meta.get("band", config.BAND))
    notch_hz = float(a.notch) if a.notch is not None else float(meta.get("notch_hz", config.NOTCH_HZ))
    car = bool(meta.get("car", config.USE_CAR))
    window_s = float(meta.get("window_s", config.WINDOW_S))

    house = hm.HouseMap.from_file(a.map) if a.map else hm.DEFAULT_MAP
    stream = BrainFlowStream(
        a.board, a.port, n_channels=n_channels, mac_address=a.mac, channel_names=channel_names
    )
    try:
        validate_stream_model(stream, meta, mapping)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    def _term(*_):                      # `kill` / closing the terminal must also stop the robot
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _term)

    robot = None
    view = None
    try:
        if a.robot == "sim":
            robot = SimRobot(house_map=house)
        elif a.robot == "serial":
            robot = SerialASCIIRobot(a.robot_port, baud=a.robot_baud, ack=a.serial_ack)
        else:
            robot = RoombaOIRobot(a.robot_port, baud=a.robot_baud, check_cliffs=a.roomba_cliffs)

        estop = EStop()
        estop.listen_stdin()
        loop = ControlLoop(robot, mapping, mode=a.mode, estop=estop, house_map=house)
        view = SimView(
            robot, estop, enabled=(a.robot == "sim" and not a.no_gui), loop=loop, house_map=house
        )

        n = int(round(window_s * stream.fs))
        last_status = None
        stream.start()
        time.sleep(window_s + 0.5)
        t_next = time.monotonic()

        while not view.closed:
            t_next = max(t_next + config.STEP_S, time.monotonic())
            w, age = stream.window_and_age(n)
            if w.shape[1] < n or is_stale_age(age, max_age=a.max_age):
                cmd = loop.step_halt("stale")
                if last_status != "stale":
                    print(f"{time.strftime('%H:%M:%S')}  -> STOP (EEG data stale or missing)")
                    last_status = "stale"
                view.update(f"{cmd.value:9s} STALE")
            else:
                qual = (
                    None
                    if a.no_artifact_reject
                    else check_signal_quality(w, stream.fs, notch_hz=notch_hz)
                )
                if qual is not None and not qual.ok:
                    reason = "artifact:" + ",".join(qual.reasons)
                    cmd = loop.step_halt("artifact")
                    if last_status != reason:
                        print(f"{time.strftime('%H:%M:%S')}  -> STOP ({reason})")
                        last_status = reason
                    view.update(f"{cmd.value:9s} {reason}")
                else:
                    filtered = preprocess(w, stream.fs, band=band, notch_hz=notch_hz, car=car)
                    cmd = loop.step(dec.proba(filtered))
                    status = f"{cmd.value}:{loop.state}"
                    if status != last_status:
                        print(f"{time.strftime('%H:%M:%S')}  -> {cmd.value} ({loop.state})")
                        last_status = status
                    view.update(f"{cmd.value:9s} {loop.state}")

            sleep_s = t_next - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        safe_shutdown(robot=robot, stream=stream, view=view)


if __name__ == "__main__":
    main()
