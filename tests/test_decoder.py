"""Tests for EEG preprocessing, artifact rejection, alignment, and Filter-Bank Riemannian decoder."""
import numpy as np
import pytest

import config
import decoder


def _make_clean_eeg(fs=250, secs=2.0, n_ch=8, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * secs)) / fs
    x = rng.normal(0, 3.0, (n_ch, t.size))
    for ch in range(n_ch):
        ph = rng.uniform(0, 2 * np.pi, 2)
        x[ch] += 6.0 * np.sin(2 * np.pi * 10.0 * t + ph[0]) + 3.0 * np.sin(2 * np.pi * 21.0 * t + ph[1])
    return x


def _make_erd_dataset(n_trials_per_class=16, fs=250, secs=4.0, seed=0, spatial_mix=None):
    rng = np.random.default_rng(seed)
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
                x[i] = rng.normal(0, 4.0, t.size) + 0.2 * x[i]
            if spatial_mix is not None:
                x = spatial_mix @ x
            E.append(x)
            y.append(cls)
    return np.asarray(E), np.asarray(y)


def test_preprocess_notch_attenuates_mains_and_preserves_full_rank():
    fs = 250
    t = np.arange(fs * 2) / fs
    raw = _make_clean_eeg(fs=fs, secs=2.0)
    # Inject strong 50 Hz mains interference + DC offset
    raw_noisy = raw + 120.0 * np.sin(2 * np.pi * 50.0 * t)[None, :] + 500.0

    # Bandpass up to 60 Hz so we explicitly test the 50 Hz notch itself
    cleaned = decoder.preprocess(raw_noisy, fs, band=(8.0, 60.0), notch_hz=50.0, car=False)
    freqs = np.fft.rfftfreq(cleaned.shape[1], d=1.0 / fs)
    spec_in = np.abs(np.fft.rfft(raw_noisy[0] - raw_noisy[0].mean()))
    spec_out = np.abs(np.fft.rfft(cleaned[0]))
    f50 = int(np.argmin(np.abs(freqs - 50.0)))
    f10 = int(np.argmin(np.abs(freqs - 10.0)))

    assert spec_out[f50] < spec_in[f50] * 0.05  # > 26 dB notch attenuation
    assert spec_out[f10] > spec_in[f10] * 0.70  # mu rhythm preserved

    # Default CAR=False must NOT produce rank-deficient covariance
    cov = np.cov(cleaned)
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    assert min_eig > 1e-3


def test_preprocess_rejects_non_finite_and_too_short():
    bad = _make_clean_eeg()
    bad[0, 10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        decoder.preprocess(bad, 250)

    short = np.zeros((8, 10))
    with pytest.raises(ValueError, match="short"):
        decoder.preprocess(short, 250)


def test_signal_quality_detects_clean_flatline_blink_emg_and_nan():
    fs = 250
    clean = _make_clean_eeg(fs=fs, secs=2.0)
    res_clean = decoder.check_signal_quality(clean, fs)
    assert res_clean.ok
    assert res_clean.reasons == ()

    nan_w = clean.copy()
    nan_w[2, 5] = np.nan
    res_nan = decoder.check_signal_quality(nan_w, fs)
    assert not res_nan.ok and "non_finite" in res_nan.reasons

    flat_w = clean.copy()
    flat_w[3, :] = 12.0
    res_flat = decoder.check_signal_quality(flat_w, fs)
    assert not res_flat.ok and "flatline" in res_flat.reasons and 3 in res_flat.bad_channels

    blink_w = clean.copy()
    blink_w[0, 100:130] += 260.0
    res_blink = decoder.check_signal_quality(blink_w, fs)
    assert not res_blink.ok and "amplitude" in res_blink.reasons and 0 in res_blink.bad_channels

    t = np.arange(clean.shape[1]) / fs
    emg_w = clean.copy()
    emg_w[1] += 35.0 * np.sin(2 * np.pi * 62.0 * t) + 30.0 * np.sin(2 * np.pi * 71.0 * t)
    res_emg = decoder.check_signal_quality(emg_w, fs)
    assert not res_emg.ok and "emg" in res_emg.reasons and 1 in res_emg.bad_channels


def test_euclidean_alignment_centers_session_covariance():
    rng = np.random.default_rng(7)
    X = np.stack([_make_clean_eeg(seed=i) for i in range(20)])
    # Apply invertible spatial rotation + impedance gain shift (day-2 headset shift)
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    gains = rng.uniform(0.6, 1.8, size=8)
    A = Q @ np.diag(gains)
    X_shifted = np.einsum("ij,njt->nit", A, X)

    ea = decoder.EuclideanAlignment().fit(X_shifted)
    X_aligned = ea.transform(X_shifted)
    mean_cov = np.mean([w @ w.T / w.shape[1] for w in X_aligned], axis=0)
    assert np.allclose(mean_cov, np.eye(8), atol=1e-2)


def test_filter_bank_riemannian_decoder_accuracy_and_roundtrip(tmp_path):
    E, y = _make_erd_dataset(n_trials_per_class=16, seed=1)
    W, wy, g = decoder.make_windows(E, y, fs=250)
    dec = decoder.MIDecoder(mode="fb-riemann", fs=250)
    cv_pred = dec.cv_predict(W, wy, g, n_splits=5)
    acc = float(np.mean(cv_pred == wy))
    assert acc > 0.80

    dec.fit(W, wy)
    p1 = dec.proba(W[0])
    assert set(p1.keys()) == set(dec.classes)
    assert pytest.approx(sum(p1.values()), abs=1e-6) == 1.0

    bad_w = W[0].copy()
    bad_w[0, 0] = np.inf
    with pytest.raises(ValueError):
        dec.proba(bad_w)

    out = tmp_path / "model.joblib"
    dec.save(out, {"fs": 250, "channels": config.CHANNEL_NAMES, "n_channels": 8})
    loaded, meta = decoder.MIDecoder.load(out)
    assert meta["fs"] == 250
    assert meta["decoder_mode"] == "fb-riemann"
    p2 = loaded.proba(W[0])
    for k in p1:
        assert pytest.approx(p1[k], abs=1e-6) == p2[k]
