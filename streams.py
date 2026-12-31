"""EEG acquisition through BrainFlow (OpenBCI Cyton/Ganglion, Muse, Crown, Unicorn, ...
or the built-in synthetic board for testing without hardware)."""
import math
import time
import warnings

from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams, LogLevels

import config

BOARDS = {
    "synthetic": BoardIds.SYNTHETIC_BOARD.value,
    "cyton": BoardIds.CYTON_BOARD.value,
    "cyton_daisy": BoardIds.CYTON_DAISY_BOARD.value,
    "cyton_wifi": BoardIds.CYTON_WIFI_BOARD.value,
    "cyton_daisy_wifi": BoardIds.CYTON_DAISY_WIFI_BOARD.value,
    "ganglion": BoardIds.GANGLION_BOARD.value,
    "ganglion_wifi": BoardIds.GANGLION_WIFI_BOARD.value,
    "ganglion_native": BoardIds.GANGLION_NATIVE_BOARD.value,
    "muse_2": BoardIds.MUSE_2_BOARD.value,
    "muse_2_bled": BoardIds.MUSE_2_BLED_BOARD.value,
    "muse_s": BoardIds.MUSE_S_BOARD.value,
    "muse_s_bled": BoardIds.MUSE_S_BLED_BOARD.value,
    "crown": BoardIds.CROWN_BOARD.value,
    "unicorn": BoardIds.UNICORN_BOARD.value,
}


def board_id(name):
    """Resolve a friendly board name (case-insensitive) or raw integer BrainFlow ID."""
    if isinstance(name, int):
        return name
    key = str(name).strip().lower()
    if key in BOARDS:
        return BOARDS[key]
    try:
        return int(key)
    except ValueError as exc:
        known = ", ".join(sorted(BOARDS))
        raise ValueError(f"Unknown board {name!r}. Known boards: {known} (or pass raw integer id)") from exc


def is_stale_age(age, max_age=config.MAX_DATA_AGE_S, max_future_skew=config.MAX_FUTURE_SKEW_S):
    """Return True if timestamp age indicates a stalled stream, empty buffer, or bad clock."""
    return (not math.isfinite(age)) or age > max_age or age < -max_future_skew


class BrainFlowStream:
    """Safe wrapper around BrainFlow's BoardShim with context-manager lifecycle."""

    def __init__(
        self,
        board="synthetic",
        serial_port="",
        n_channels=None,
        *,
        mac_address="",
        ip_address="",
        ip_port=0,
        channel_names=None,
        board_shim=None,
        fs=None,
        eeg_channels=None,
        marker_channel=None,
        timestamp_channel=None,
    ):
        self.board_name = str(board)
        self.board_id = board_id(board)
        if board_shim is not None:
            self.board = board_shim
            self.fs = int(fs if fs is not None else BoardShim.get_sampling_rate(self.board_id))
            all_eeg = list(eeg_channels if eeg_channels is not None else BoardShim.get_eeg_channels(self.board_id))
            self.marker_ch = int(
                marker_channel if marker_channel is not None else BoardShim.get_marker_channel(self.board_id)
            )
            self.ts_ch = int(
                timestamp_channel if timestamp_channel is not None else BoardShim.get_timestamp_channel(self.board_id)
            )
        else:
            BoardShim.set_log_level(LogLevels.LEVEL_WARN.value)
            params = BrainFlowInputParams()
            params.serial_port = serial_port
            if mac_address:
                params.mac_address = mac_address
            if ip_address:
                params.ip_address = ip_address
            if ip_port:
                params.ip_port = int(ip_port)
            self.board = BoardShim(self.board_id, params)
            self.fs = int(BoardShim.get_sampling_rate(self.board_id))
            all_eeg = list(BoardShim.get_eeg_channels(self.board_id))
            self.marker_ch = int(BoardShim.get_marker_channel(self.board_id))
            self.ts_ch = int(BoardShim.get_timestamp_channel(self.board_id))

        names = list(channel_names if channel_names is not None else config.CHANNEL_NAMES)
        requested = len(names) if n_channels is None else int(n_channels)
        if requested <= 0:
            raise ValueError(f"n_channels must be positive, got {requested}")
        if requested > len(all_eeg):
            warnings.warn(
                f"Board {self.board_name!r} exposes {len(all_eeg)} EEG channels, fewer than "
                f"requested {requested}. Verify your electrode montage in config.CHANNEL_NAMES.",
                RuntimeWarning,
                stacklevel=2,
            )
            requested = len(all_eeg)
        self.eeg = all_eeg[:requested]
        self.channel_names = (
            names[:requested]
            if len(names) >= requested
            else names + [f"CH{i + 1}" for i in range(len(names), requested)]
        )
        self._prepared = False
        self._started = False

    def start(self, buffer_size=None):
        """Prepare session and start streaming with a generous ring buffer (>=5 min)."""
        ring = int(buffer_size) if buffer_size is not None else max(45000, int(self.fs * 300))
        self.board.prepare_session()
        self._prepared = True
        try:
            self.board.start_stream(ring)
            self._started = True
        except Exception:
            self.stop()
            raise

    def window(self, n_samples):
        """Newest n samples, shape (n_channels, <=n_samples), microvolts."""
        return self.board.get_current_board_data(n_samples)[self.eeg, :]

    def window_and_age(self, n_samples):
        """Return (window, seconds since newest sample arrived).

        A large positive age means the headset stalled/disconnected; a large negative
        age indicates clock skew. Use `is_stale_age(age)` to evaluate health.
        """
        d = self.board.get_current_board_data(n_samples)
        age = time.time() - float(d[self.ts_ch, -1]) if d.shape[1] else float("inf")
        return d[self.eeg, :], age

    def marker(self, code):
        self.board.insert_marker(float(code))

    def pop_all(self):
        return self.board.get_board_data()      # whole buffer, rows = board channels

    def stop(self):
        """Idempotently stop stream and release session without masking errors."""
        try:
            if self._started:
                try:
                    self.board.stop_stream()
                except Exception:
                    pass
                finally:
                    self._started = False
        finally:
            if self._prepared:
                try:
                    self.board.release_session()
                except Exception:
                    pass
                finally:
                    self._prepared = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
