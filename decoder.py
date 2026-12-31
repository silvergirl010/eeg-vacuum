"""Pre-processing, real-time artifact rejection, and motor-imagery decoding
(Riemannian tangent space / Filter-Bank Riemannian + optional Euclidean Alignment)."""
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

import config

MODEL_FORMAT_VERSION = 2


@lru_cache(maxsize=64)
def _bandpass_sos(low_hz: float, high_hz: float, fs: float, order: int = 4):
    nyq = 0.5 * fs
    if fs <= 0 or not (0.0 < low_hz < high_hz < nyq):
        raise ValueError(f"Invalid bandpass ({low_hz}, {high_hz}) Hz for fs={fs} Hz (Nyquist={nyq} Hz)")
    return butter(order, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos")


@lru_cache(maxsize=32)
def _notch_ba(notch_hz: float, fs: float, q: float = config.NOTCH_Q):
    if not notch_hz or notch_hz <= 0.0 or notch_hz >= 0.5 * fs:
        return None
    return iirnotch(notch_hz, q, fs)


@dataclass(frozen=True)
class ArtifactResult:
    """Signal-quality decision for a single EEG window."""
    ok: bool
    reasons: tuple[str, ...]
    bad_channels: tuple[int, ...]
    metrics: dict


def check_signal_quality(
    window,
    fs,
    *,
    max_ptp_uv=config.ARTIFACT_MAX_PTP_UV,
    min_std_uv=config.ARTIFACT_MIN_STD_UV,
    emg_ratio=config.ARTIFACT_EMG_RATIO,
    notch_hz=config.NOTCH_HZ,
):
    """Detect non-finite values, flatline/disconnected electrodes, EOG/movement spikes,
    and high-frequency EMG jaw/neck bursts BEFORE band-pass filtering hides them."""
    w = np.asarray(window, dtype=float)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return ArtifactResult(False, ("invalid_shape",), (), {})

    if not np.all(np.isfinite(w)):
        bad = tuple(int(i) for i in range(w.shape[0]) if not np.all(np.isfinite(w[i])))
        return ArtifactResult(False, ("non_finite",), bad, {})

    xc = w - w.mean(axis=1, keepdims=True)
    stds = xc.std(axis=1)
    ptps = np.ptp(xc, axis=1)

    reasons = []
    bad_set = set()

    flat_ch = np.flatnonzero(stds < min_std_uv)
    if flat_ch.size:
        reasons.append("flatline")
        bad_set.update(int(i) for i in flat_ch)

    amp_ch = np.flatnonzero(ptps > max_ptp_uv)
    if amp_ch.size:
        reasons.append("amplitude")
        bad_set.update(int(i) for i in amp_ch)

    max_emg = 0.0
    if fs >= 180.0 and xc.shape[1] >= 64 and emg_ratio is not None and emg_ratio > 0:
        freqs = np.fft.rfftfreq(xc.shape[1], d=1.0 / float(fs))
        psd = np.abs(np.fft.rfft(xc, axis=1)) ** 2
        motor_mask = (freqs >= 8.0) & (freqs <= 30.0)
        emg_hi = min(80.0, 0.5 * float(fs) - 2.0)
        emg_mask = (freqs >= 35.0) & (freqs <= emg_hi)
        if notch_hz and notch_hz > 0:
            emg_mask = emg_mask & (np.abs(freqs - notch_hz) > 2.5)
        if np.any(motor_mask) and np.any(emg_mask):
            motor_rms = np.sqrt(psd[:, motor_mask].mean(axis=1) + 1e-12)
            emg_rms = np.sqrt(psd[:, emg_mask].mean(axis=1) + 1e-12)
            ratios = emg_rms / motor_rms
            max_emg = float(np.max(ratios))
            emg_ch = np.flatnonzero(ratios > emg_ratio)
            if emg_ch.size:
                reasons.append("emg")
                bad_set.update(int(i) for i in emg_ch)

    metrics = {
        "min_std_uv": float(np.min(stds)),
        "max_ptp_uv": float(np.max(ptps)),
        "max_emg_ratio": max_emg,
    }
    return ArtifactResult(
        ok=(len(reasons) == 0),
        reasons=tuple(reasons),
        bad_channels=tuple(sorted(bad_set)),
        metrics=metrics,
    )


def preprocess(window, fs, band=config.BAND, notch_hz=config.NOTCH_HZ, car=config.USE_CAR):
    """window: (n_channels, n_samples) in microvolts.

    Applies DC removal, optional mains notch filter, 4th-order zero-phase band-pass,
    and optional Common Average Reference (off by default to keep small-montage
    covariances full-rank and avoid smearing localized C3/Cz/C4 ERD).
    """
    w = np.asarray(window, dtype=float)
    if w.ndim != 2 or w.shape[0] == 0:
        raise ValueError(f"Expected 2D array (n_channels, n_samples), got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("EEG window contains non-finite (NaN/Inf) values")

    sos = _bandpass_sos(float(band[0]), float(band[1]), float(fs), order=4)
    min_samples = max(32, 3 * (2 * sos.shape[0] + 1) + 1)
    if w.shape[1] < min_samples:
        raise ValueError(f"EEG window too short ({w.shape[1]} samples; need >= {min_samples})")

    x = w - w.mean(axis=1, keepdims=True)
    notch = _notch_ba(float(notch_hz) if notch_hz else 0.0, float(fs))
    if notch is not None:
        b, a = notch
        x = filtfilt(b, a, x, axis=1)
    x = sosfiltfilt(sos, x, axis=1)
    if car and x.shape[0] > 1:
        x = x - x.mean(axis=0, keepdims=True)
    return x


def make_windows(
    epochs,
    labels,
    fs,
    win_s=config.WINDOW_S,
    step_s=0.5,
    prefiltered=False,
    tmin_s=0.0,
    band=config.BAND,
    notch_hz=config.NOTCH_HZ,
    car=config.USE_CAR,
):
    """Cut sliding windows from every trial. Returns X, y, trial_id (for grouped CV)."""
    n, step = int(round(win_s * fs)), int(round(step_s * fs))
    if n <= 0 or step <= 0:
        raise ValueError(f"win_s={win_s} and step_s={step_s} must yield >= 1 sample at fs={fs}")
    start_idx = int(round(tmin_s * fs))
    X, y, g = [], [], []
    for t, (ep, lab) in enumerate(zip(epochs, labels)):
        for s in range(start_idx, ep.shape[1] - n + 1, step):
            w = ep[:, s:s + n]
            X.append(w if prefiltered else preprocess(w, fs, band=band, notch_hz=notch_hz, car=car))
            y.append(lab)
            g.append(t)
    if not X:
        raise ValueError("No sliding windows could be extracted (check epoch length vs win_s)")
    return np.asarray(X), np.asarray(y), np.asarray(g)


class EuclideanAlignment(BaseEstimator, TransformerMixin):
    """Unsupervised Euclidean Alignment (He & Wu 2019) for cross-session EEG transfer.

    Whitens trials by R^{-1/2} where R is the arithmetic mean trial covariance.
    """

    def __init__(self, reg=1e-6):
        self.reg = reg

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 3 or X_arr.shape[0] == 0:
            raise ValueError(f"Expected 3D array (n_trials, n_ch, n_samples), got {X_arr.shape}")
        n_ch = X_arr.shape[1]
        covs = np.einsum("nct,ndt->ncd", X_arr, X_arr) / float(X_arr.shape[2])
        R = covs.mean(axis=0) + self.reg * np.eye(n_ch)
        eigvals, eigvecs = np.linalg.eigh(R)
        eigvals = np.maximum(eigvals, self.reg)
        self.inv_sqrt_ = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.einsum("ij,njt->nit", self.inv_sqrt_, X_arr)


class FilterBankTangentSpace(BaseEstimator, TransformerMixin):
    """Multi-subband Riemannian tangent-space feature extractor."""

    def __init__(self, fs=250.0, subbands=config.FILTER_BANK, estimator="oas", metric="riemann"):
        self.fs = fs
        self.subbands = subbands
        self.estimator = estimator
        self.metric = metric

    def _valid_bands(self):
        nyq = 0.5 * float(self.fs)
        valid = [(float(lo), float(hi)) for lo, hi in self.subbands if 0.0 < lo < hi < nyq]
        if not valid:
            raise ValueError(f"No valid subbands in {self.subbands} for fs={self.fs}")
        return valid

    def _filter_band(self, X, band):
        sos = _bandpass_sos(band[0], band[1], float(self.fs), order=4)
        return sosfiltfilt(sos, X, axis=2)

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.bands_ = self._valid_bands()
        self.cov_est_ = []
        self.ts_ = []
        for band in self.bands_:
            xb = self._filter_band(X_arr, band)
            cov = Covariances(estimator=self.estimator)
            ts = TangentSpace(metric=self.metric)
            ts.fit(cov.fit_transform(xb))
            self.cov_est_.append(cov)
            self.ts_.append(ts)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        feats = []
        for band, cov, ts in zip(self.bands_, self.cov_est_, self.ts_):
            xb = self._filter_band(X_arr, band)
            feats.append(ts.transform(cov.transform(xb)))
        return np.concatenate(feats, axis=1)


class MIDecoder:
    """Motor-imagery classifier supporting broadband Riemannian and Filter-Bank Riemannian."""

    def __init__(self, C=1.0, mode="auto", fs=None, subbands=config.FILTER_BANK, align=False, clf="auto"):
        if mode == "auto":
            resolved = "fb-riemann" if fs is not None else "riemann"
        else:
            resolved = mode
        if resolved not in ("riemann", "fb-riemann"):
            raise ValueError(f"Unknown decoder mode {mode!r}; expected 'riemann' or 'fb-riemann'")
        if resolved == "fb-riemann" and fs is None:
            raise ValueError("fs is required for mode='fb-riemann'")

        resolved_clf = ("lda" if resolved == "fb-riemann" else "lr") if clf == "auto" else clf
        if resolved_clf not in ("lda", "lr"):
            raise ValueError(f"Unknown classifier {clf!r}; expected 'auto', 'lda', or 'lr'")

        self.C = C
        self.mode = resolved
        self.clf_name = resolved_clf
        self.fs = fs
        self.subbands = tuple(subbands) if subbands is not None else config.FILTER_BANK
        self.align = bool(align)

        steps = []
        if self.align:
            steps.append(("align", EuclideanAlignment()))
        if self.mode == "fb-riemann":
            steps.append(("fb_ts", FilterBankTangentSpace(fs=float(fs), subbands=self.subbands)))
        else:
            steps.append(("cov", Covariances(estimator="oas")))
            steps.append(("ts", TangentSpace(metric="riemann")))
        if self.clf_name == "lda":
            steps.append(("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")))
        else:
            steps.append(("clf", LogisticRegression(C=C, max_iter=3000)))
        self.pipe = Pipeline(steps)

    @property
    def classes(self):
        return list(self.pipe.classes_)

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def adapt_alignment(self, X_unlabeled):
        """Unsupervised cross-session recentering on unlabeled target-session windows."""
        if "align" in self.pipe.named_steps:
            self.pipe.named_steps["align"].fit(X_unlabeled)
        return self

    def proba(self, window):
        """window: pre-processed (n_ch, n_samples) -> {class: probability}."""
        w = np.asarray(window, dtype=float)
        if w.ndim != 2 or not np.all(np.isfinite(w)):
            raise ValueError("window must be a finite 2D array (n_channels, n_samples)")
        p = self.pipe.predict_proba(w[None])[0]
        return {cls: float(prob) for cls, prob in zip(self.classes, p)}

    def cv_predict(self, X, y, groups, n_splits=5):
        """Cross-validated predictions; whole trials stay together (no trial leakage).

        Uses StratifiedGroupKFold when feasible to preserve class balance across folds.
        """
        n_groups = len(np.unique(groups))
        k = min(n_splits, n_groups)
        if k < 2:
            raise ValueError(f"Need at least 2 distinct trials/groups for CV, got {n_groups}")
        try:
            cv = StratifiedGroupKFold(n_splits=k)
            classes = set(y)
            for tr, _ in cv.split(X, y, groups):
                if set(np.asarray(y)[tr]) != classes:
                    raise ValueError("fold missing class")
        except ValueError:
            cv = GroupKFold(n_splits=k)
        return cross_val_predict(self.pipe, X, y, groups=groups, cv=cv)

    def save(self, path, meta):
        full_meta = dict(meta)
        full_meta.setdefault("version", MODEL_FORMAT_VERSION)
        full_meta.setdefault("decoder_mode", self.mode)
        full_meta.setdefault("classifier", self.clf_name)
        full_meta.setdefault("align", self.align)
        if self.mode == "fb-riemann":
            full_meta.setdefault("subbands", [list(b) for b in self.subbands])
        joblib.dump({"pipe": self.pipe, "meta": full_meta}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        meta = dict(d.get("meta", {}))
        mode = meta.get("decoder_mode", "riemann")
        fs = meta.get("fs")
        subbands = tuple(tuple(b) for b in meta["subbands"]) if "subbands" in meta else config.FILTER_BANK
        obj = cls(
            mode=mode if (mode == "riemann" or fs is not None) else "riemann",
            fs=fs,
            subbands=subbands,
            align=bool(meta.get("align", False)),
            clf=meta.get("classifier", "auto"),
        )
        obj.pipe = d["pipe"]
        return obj, meta
