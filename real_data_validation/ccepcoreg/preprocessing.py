"""Final pre-processing of a ccepcoreg run for the 185-electrode models.

Input : released epochs of one run, shape (trials, 185, 1001), microvolts, 1 kHz, -300 ... +700 ms (stimulus at index 300).
Steps : 1. average of all trials
        2. zero-phase 4th-order Butterworth band-pass 1-20 Hz (filtered forward and backward)
        3. crop -100 ... +399 ms (500 samples at 1 kHz, the length and rate of the training data)
        4. scaling so that the largest absolute value is 1
No baseline correction and no re-referencing: the training data have no baseline correction, and after the
filter the pre-stimulus period is not a clean baseline.

The score window of the validation is 36-60 ms after the stimulus (see run_validation.py).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .tools import T_MS

FS_HZ = 1000.0
BAND_HZ = (1.0, 20.0)
ORDER = 4
CROP_START = 200                       # index of -100 ms in the released epoch
N_SAMPLES = 500                        # -100 ... +399 ms
T_MODEL_MS = T_MS[CROP_START:CROP_START + N_SAMPLES].astype(float)


def _sos(band=BAND_HZ):
    return butter(ORDER, band, btype="bandpass", fs=FS_HZ, output="sos")


def preprocess(epochs_uV: np.ndarray, shift_ms: int = 0, band=BAND_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Epochs (trials, channels, 1001) -> (model input (channels, 500), time axis (500,) in ms).

    shift_ms moves the recording later inside the model input (shift experiment): the crop starts
    `shift_ms` earlier and the returned time axis is the model time (data time + shift_ms). 0 = normal use.
    """
    if epochs_uV.ndim != 3:
        raise ValueError("epochs must have shape (trials, channels, samples)")
    evoked = sosfiltfilt(_sos(band), epochs_uV.mean(axis=0), axis=1)
    start = CROP_START - int(shift_ms)
    x = evoked[:, start:start + N_SAMPLES]
    peak = float(np.abs(x).max())
    if peak > 0:
        x = x / peak
    return x, T_MS[start:start + N_SAMPLES].astype(float) + shift_ms
