"""Tests of the final pre-processing (synthetic data, no dataset needed)."""
import numpy as np

from real_data_validation.ccepcoreg.preprocessing import N_SAMPLES, preprocess


def _epochs():
    rng = np.random.default_rng(0)
    return 50 * rng.standard_normal((6, 185, 1001))


def test_shape_and_scaling():
    epochs = _epochs()
    x, t = preprocess(epochs)
    assert x.shape == (185, N_SAMPLES) and t.shape == (N_SAMPLES,)
    assert np.isclose(np.abs(x).max(), 1.0)
    assert t[0] == -100 and t[-1] == 399


def test_shift_moves_recording_later_in_model_time():
    epochs = _epochs()
    x0, t0 = preprocess(epochs)
    x20, t20 = preprocess(epochs, shift_ms=20)
    assert np.allclose(t20, t0)                                           # the model-time axis is unchanged
    # data sample i of the unshifted input appears at model sample i + 20 of the shifted input (same values up to the global scaling)
    a, b = x0[:, :-20], x20[:, 20:]
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


def test_zero_signal_does_not_divide_by_zero():
    x, _ = preprocess(np.zeros((2, 185, 1001)))
    assert np.all(x == 0)


def test_band_pass_removes_dc_and_high_frequency():
    n = np.arange(1001)
    dc = np.full((1, 185, 1001), 100.0)
    hf = np.tile(np.sin(2 * np.pi * 100 * n / 1000.0), (1, 185, 1))          # 100 Hz
    sig = np.tile(np.sin(2 * np.pi * 8 * n / 1000.0), (1, 185, 1))           # 8 Hz, inside the band
    x_dc, _ = preprocess(sig + dc)                                       # an offset must not change the filtered signal
    assert np.corrcoef(preprocess(sig)[0].ravel(), x_dc.ravel())[0, 1] > 0.99
    x_sig, _ = preprocess(sig)
    x_mix, _ = preprocess(sig + hf)
    assert np.corrcoef(x_sig.ravel(), x_mix.ravel())[0, 1] > 0.99
