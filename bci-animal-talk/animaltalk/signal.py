"""Filtering for raw Cyton EEG (microvolts, channels x samples)."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def bandpass(data: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    b, a = butter(order, [low / (fs / 2), high / (fs / 2)], btype="band")
    return filtfilt(b, a, data, axis=-1)


def notch(data: np.ndarray, fs: float, freq: float, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq / (fs / 2), q)
    return filtfilt(b, a, data, axis=-1)


def preprocess(data: np.ndarray, fs: float, band=(5.0, 40.0), notch_hz: float | None = 60.0) -> np.ndarray:
    """Detrend, notch mains noise and band-pass each channel."""
    x = np.asarray(data, dtype=float)
    x = x - x.mean(axis=-1, keepdims=True)
    if notch_hz:
        x = notch(x, fs, notch_hz)
    return bandpass(x, fs, *band)
