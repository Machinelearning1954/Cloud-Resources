"""Electrode signal check for the Cyton, reported in plain English."""

import numpy as np

from .config import SSVEP_MONTAGE
from .signal import bandpass

# Cyton at gain 24 saturates ("rails") at about +/-187,500 uV.
RAIL_UV = 187_500.0


def check_channels(eeg: np.ndarray, fs: float, montage=SSVEP_MONTAGE) -> list:
    """Return one (channel_name, status, advice) tuple per channel.
    status is 'ok', 'flat', 'railed' or 'noisy'."""
    results = []
    for i, ch in enumerate(np.asarray(eeg, dtype=float)):
        name = montage[i] if i < len(montage) else f"ch{i + 1}"
        if np.mean(np.abs(ch) > 0.95 * RAIL_UV) > 0.05:
            results.append((name, "railed", "the signal is maxed out. Press the electrode firmly against the scalp and check the earlobe clips."))
            continue
        filtered = bandpass(ch - ch.mean(), fs, 1.0, 40.0)
        sd = filtered.std()
        if sd < 0.5:
            results.append((name, "flat", "no signal. Check the wire is plugged into the Cyton and the electrode touches the scalp."))
        elif sd > 100.0:
            results.append((name, "noisy", "very noisy. Move hair aside under the electrode, sit still and relax your jaw."))
        else:
            results.append((name, "ok", "good."))
    return results


def report(results) -> str:
    lines = [f"  Channel {i + 1} ({name}): {advice}" for i, (name, _, advice) in enumerate(results)]
    bad = sum(status != "ok" for _, status, _ in results)
    head = "All 8 electrodes look good." if bad == 0 else f"{bad} electrode(s) need attention:"
    return "\n".join([head] + lines)
