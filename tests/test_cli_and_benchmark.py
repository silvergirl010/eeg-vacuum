"""Tests for train.py validation, run_live.py safety/compatibility, SimView, and benchmark.py."""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

import calibrate
import config
from controller import ControlLoop, EStop
from decoder import MIDecoder
from robot import SimRobot
from tests.test_decoder import _make_erd_dataset
from view import SimView


def test_train_validates_files_fs_channels_and_saves_full_metadata(tmp_path):
    import train

    # Empty glob must fail cleanly
    with pytest.raises(ValueError, match="No calibration files"):
        train.load_calibration_files([str(tmp_path / "does_not_exist_*.npz")])

    E1, y1 = _make_erd_dataset(n_trials_per_class=6, fs=250, seed=10)
    E2, y2 = _make_erd_dataset(n_trials_per_class=6, fs=250, seed=11)
    f1 = calibrate.save_calibration(tmp_path / "s1", E1, y1, fs=250, channels=config.CHANNEL_NAMES)
    f2 = calibrate.save_calibration(tmp_path / "s2", E2, y2, fs=250, channels=config.CHANNEL_NAMES)
    f_bad_fs = calibrate.save_calibration(tmp_path / "s3", E1, y1, fs=125, channels=config.CHANNEL_NAMES)
    f_bad_ch = calibrate.save_calibration(tmp_path / "s4", E1[:, :4, :], y1, fs=250, channels=config.CHANNEL_NAMES[:4])

    # Mismatched fs or channels must raise ValueError
    with pytest.raises(ValueError, match="sampling rate"):
        train.load_calibration_files([str(f1), str(f_bad_fs)])
    with pytest.raises(ValueError, match="channel"):
        train.load_calibration_files([str(f1), str(f_bad_ch)])

    # Valid training pipeline saves complete metadata
    out_model = tmp_path / "model.joblib"
    report = train.train_model(
        [str(f1), str(f2)],
        out_path=out_model,
        decoder_mode="fb-riemann",
        log=lambda *_: None,
    )
    assert out_model.exists()
    assert report["cv_acc"] > 0.70
    dec, meta = MIDecoder.load(out_model)
    assert meta["fs"] == 250
    assert meta["n_channels"] == 8
    assert meta["channels"] == config.CHANNEL_NAMES
    assert meta["decoder_mode"] == "fb-riemann"
    assert "notch_hz" in meta and "window_s" in meta and "cv_kappa" in meta
    assert len(dec.classes) == 4


def test_run_live_validates_args_compatibility_and_isolated_cleanup():
    import run_live

    # Missing --robot-port for hardware robots
    with pytest.raises(ValueError, match="--robot-port"):
        run_live.validate_cli_args(SimpleNamespace(robot="serial", robot_port="", mode="drive"))
    with pytest.raises(ValueError, match="--robot-port"):
        run_live.validate_cli_args(SimpleNamespace(robot="roomba", robot_port="", mode="drive"))
    # goto on Roomba rejected before opening hardware
    with pytest.raises(ValueError, match="goto"):
        run_live.validate_cli_args(SimpleNamespace(robot="roomba", robot_port="COM6", mode="goto"))

    # Stream vs model compatibility checks
    fake_stream = SimpleNamespace(fs=250, eeg=list(range(8)), channel_names=config.CHANNEL_NAMES)
    with pytest.raises(ValueError, match="sampling rate"):
        run_live.validate_stream_model(fake_stream, {"fs": 125, "n_channels": 8, "classes": ["feet", "rest"]}, config.MAP_OWN)
    with pytest.raises(ValueError, match="channel"):
        run_live.validate_stream_model(fake_stream, {"fs": 250, "n_channels": 4, "classes": ["feet", "rest"]}, config.MAP_OWN)
    with pytest.raises(ValueError, match="mapping"):
        run_live.validate_stream_model(fake_stream, {"fs": 250, "n_channels": 8, "classes": ["foo", "bar"]}, config.MAP_OWN)

    # Isolated cleanup must still close robot and stop stream even when stop() raises
    events = []

    class BrokenRobot:
        def send(self, cmd):
            events.append("robot.send")
            raise OSError("cable pulled")

        def close(self):
            events.append("robot.close")

    class TrackedStream:
        def stop(self):
            events.append("stream.stop")

    run_live.safe_shutdown(BrokenRobot(), TrackedStream())
    assert events == ["robot.send", "robot.close", "stream.stop"]


def test_sim_view_headless_disabled_and_snapshot_render(tmp_path):
    r = SimRobot()
    es = EStop()
    loop = ControlLoop(r, config.MAP_OWN, mode="goto", estop=es, log=lambda *_: None)

    # Disabled view never crashes and stays inert
    v_off = SimView(r, es, enabled=False, loop=loop)
    v_off.update("STOP")
    assert not v_off.enabled

    # Enabled view shows waiting/stale/estop states before and during alerts
    v_on = SimView(r, es, enabled=True, loop=loop)
    v_on._render_frame(text="INIT")
    assert v_on.empty_txt.get_visible()
    assert "Waiting for EEG" in v_on.empty_txt.get_text()

    loop.step_halt("stale")
    v_on._render_frame(text="STOP STALE")
    assert v_on.empty_txt.get_visible()
    assert "stale" in v_on.empty_txt.get_text().lower()

    # Active probabilities hide the empty state and render the bar chart
    loop.nav.plan(r.pose[:2], "kitchen")
    loop.state, loop.goal = "NAV", "kitchen"
    loop.step({"left_hand": 0.1, "right_hand": 0.1, "feet": 0.7, "rest": 0.1})
    snap = tmp_path / "hud.png"
    v_on.save_snapshot(snap, text="NAV -> kitchen")
    assert not v_on.empty_txt.get_visible()
    v_on.close()
    assert snap.exists() and snap.stat().st_size > 5000
    assert v_on.closed


def test_benchmark_synthetic_cross_session_pipeline(tmp_path):
    import benchmark

    out_md = tmp_path / "bench.md"
    results = benchmark.run_synthetic_benchmark(
        n_subjects=2,
        n_trials_per_class=12,
        seed=0,
        out_md=out_md,
        log=lambda *_: None,
    )
    assert len(results) >= 2
    for row in results:
        assert "pipeline" in row and "mean_acc" in row and "mean_kappa" in row and "false_cmd_rate" in row
        assert 0.0 <= row["mean_acc"] <= 1.0
        assert 0.0 <= row["false_cmd_rate"] <= 1.0
    assert out_md.exists()
    md = out_md.read_text(encoding="utf-8")
    assert "fb-riemann" in md and "riemann" in md
