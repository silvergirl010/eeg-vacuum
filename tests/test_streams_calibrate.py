"""Tests for BrainFlow stream wrapper and continuous-drain calibration."""
import time
from pathlib import Path

import numpy as np
import pytest

import calibrate
import config
import streams


class FakeBoardShim:
    """In-memory ring-buffered stand-in for BrainFlow's BoardShim."""

    def __init__(self, fs=250, n_eeg=8, max_ring=2000):
        self.fs = fs
        self.n_eeg = n_eeg
        self.max_ring = max_ring
        self.n_rows = n_eeg + 2  # eeg rows, ts row, marker row
        self.ts_row = n_eeg
        self.marker_row = n_eeg + 1
        self.prepared = False
        self.streaming = False
        self.released = False
        self.buf = np.zeros((self.n_rows, 0), dtype=float)
        self.rng = np.random.default_rng(42)
        self.t = time.time()
        self.pop_calls = 0

    def prepare_session(self):
        self.prepared = True

    def start_stream(self, num_samples=45000):
        self.streaming = True
        self.ring_limit = min(self.max_ring, num_samples)

    def push_seconds(self, secs, amplitude=10.0):
        n = int(round(secs * self.fs))
        if n <= 0:
            return
        chunk = np.zeros((self.n_rows, n), dtype=float)
        t = np.arange(n) / self.fs
        for ch in range(self.n_eeg):
            chunk[ch] = amplitude * np.sin(2 * np.pi * 10 * t + ch) + self.rng.normal(0, 1.5, n)
        chunk[self.ts_row] = self.t + t
        self.t += secs
        self.buf = np.concatenate([self.buf, chunk], axis=1)
        if self.buf.shape[1] > self.ring_limit:
            self.buf = self.buf[:, -self.ring_limit:]

    def insert_marker(self, code):
        if self.buf.shape[1] == 0:
            self.push_seconds(0.02)
        self.buf[self.marker_row, -1] = float(code)

    def get_current_board_data(self, n_samples):
        return self.buf[:, -n_samples:].copy()

    def get_board_data(self):
        self.pop_calls += 1
        out = self.buf.copy()
        self.buf = np.zeros((self.n_rows, 0), dtype=float)
        return out

    def stop_stream(self):
        if not self.streaming:
            raise RuntimeError("not streaming")
        self.streaming = False

    def release_session(self):
        if not self.prepared:
            raise RuntimeError("not prepared")
        self.prepared = False
        self.released = True


def _make_stream(fake_board, n_channels=8):
    return streams.BrainFlowStream(
        board="synthetic",
        n_channels=n_channels,
        board_shim=fake_board,
        fs=fake_board.fs,
        eeg_channels=list(range(fake_board.n_eeg)),
        marker_channel=fake_board.marker_row,
        timestamp_channel=fake_board.ts_row,
    )


def test_board_id_supports_muse_crown_and_rejects_unknown():
    assert streams.board_id("synthetic") == streams.BOARDS["synthetic"]
    assert streams.board_id("MUSE_2") == streams.BOARDS["muse_2"]
    assert streams.board_id("crown") == streams.BOARDS["crown"]
    assert streams.board_id("12") == 12
    with pytest.raises(ValueError, match="Unknown board"):
        streams.board_id("nonexistent_headset")


def test_stream_stop_is_safe_when_never_started_and_releases_on_stop_error():
    fb = FakeBoardShim()
    s = _make_stream(fb)
    # Must not raise even if stop() is called before start()
    s.stop()
    assert not fb.released

    s.start()
    fb.streaming = False  # force stop_stream() to raise
    s.stop()
    assert fb.released


def test_stream_context_manager_and_stale_detection():
    fb = FakeBoardShim()
    with _make_stream(fb) as s:
        assert fb.streaming
        w, age = s.window_and_age(100)
        assert w.shape == (8, 0)
        assert np.isinf(age)
        assert streams.is_stale_age(age)

        fb.push_seconds(1.0)
        w, age = s.window_and_age(100)
        assert w.shape == (8, 100)
        assert not streams.is_stale_age(age)
        # Future clock skew must also be treated as stale/invalid
        assert streams.is_stale_age(-5.0)
    assert fb.released


def test_calibrate_drains_ring_buffer_every_trial_without_losing_early_trials():
    """Ring buffer holds only 2000 samples (8 s at 250 Hz), while 6 trials span ~42 s.
    Without per-trial draining, early trials would be overwritten and lost."""
    fb = FakeBoardShim(fs=250, n_eeg=8, max_ring=2000)
    s = _make_stream(fb)
    order = ["left_hand", "right_hand", "feet", "rest", "left_hand", "feet"]

    def fake_sleep(dt):
        fb.push_seconds(dt)

    s.start()
    try:
        X, y, quality_ok = calibrate.record_trials(
            s,
            order,
            ready_s=1.0,
            imagery_s=4.0,
            rest_range=(1.0, 1.0),
            epoch=(0.5, 4.0),
            sleep_fn=fake_sleep,
            log=lambda *_: None,
        )
    finally:
        s.stop()

    assert fb.pop_calls >= len(order)
    assert len(X) == len(order)
    assert list(y) == order
    assert X.shape == (len(order), 8, int(3.5 * 250))
    assert len(quality_ok) == len(order)


def test_calibrate_saves_partial_trials_on_keyboard_interrupt(tmp_path):
    fb = FakeBoardShim(fs=250, n_eeg=8, max_ring=4000)
    s = _make_stream(fb)
    order = ["left_hand", "right_hand", "feet", "rest"]
    completed = {"sleeps": 0}

    def interrupting_sleep(dt):
        completed["sleeps"] += 1
        # Interrupt during trial 3 (after 2 full trials of 3 sleeps each + initial warmup)
        if completed["sleeps"] > 7:
            raise KeyboardInterrupt
        fb.push_seconds(dt)

    s.start()
    try:
        X, y, quality_ok = calibrate.record_trials(
            s,
            order,
            ready_s=1.0,
            imagery_s=4.0,
            rest_range=(1.0, 1.0),
            epoch=(0.5, 4.0),
            sleep_fn=interrupting_sleep,
            log=lambda *_: None,
        )
    finally:
        s.stop()

    assert len(X) == 2
    assert list(y) == ["left_hand", "right_hand"]

    out_dir = tmp_path / "nested" / "sub1"
    saved = calibrate.save_calibration(
        out_dir, X, y, fs=250, channels=config.CHANNEL_NAMES, quality_ok=quality_ok, board="synthetic"
    )
    assert Path(saved).exists()
    data = np.load(saved, allow_pickle=True)
    assert data["X"].shape == (2, 8, int(3.5 * 250))
    assert list(data["y"]) == ["left_hand", "right_hand"]
    assert list(data["quality_ok"]) == list(quality_ok)
    assert int(data["fs"]) == 250
