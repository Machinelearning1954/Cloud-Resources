"""Animal -> English: describe activity picked up by a mic, hydrophone or geophone.

This detects how much sound/vibration energy is in the species' band and
says it in plain English. It reports activity, not meaning.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .species import Species


def band_events(audio: np.ndarray, rate: int, band: tuple, frame_ms: int = 50, ratio: float = 3.0):
    """Return (event_fraction, frame_energies). The noise floor is the 10th
    percentile of frame energy (the quietest moments); an event frame is at
    least `ratio` times louder than that (about +10 dB for ratio 3)."""
    x = np.asarray(audio, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    high = min(band[1], rate / 2 * 0.95)
    sos = butter(4, [band[0] / (rate / 2), high / (rate / 2)], btype="band", output="sos")
    y = sosfiltfilt(sos, x)
    n = max(1, int(rate * frame_ms / 1000))
    frames = y[: len(y) // n * n].reshape(-1, n)
    energy = np.sqrt((frames ** 2).mean(axis=1))
    floor = np.percentile(energy, 10) + 1e-12
    events = energy > ratio * floor
    return float(events.mean()), energy


def activity_level(audio: np.ndarray, rate: int, species: Species) -> str:
    """'none', 'low' or 'high'."""
    frac, _ = band_events(audio, rate, species.sense_band_hz)
    return "none" if frac < 0.02 else "low" if frac < 0.15 else "high"


def describe(audio: np.ndarray, rate: int, species: Species) -> str:
    return species.heard[activity_level(audio, rate, species)]
