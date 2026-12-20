"""Render a species cue to a waveform / WAV file for a speaker or vibration exciter."""

import numpy as np
from scipy.io import wavfile

from .species import Cue

AUDIO_RATE = 44100


def render_cue(cue: Cue, rate: int = AUDIO_RATE, amplitude: float = 0.5) -> np.ndarray:
    pulse_n = int(rate * cue.pulse_ms / 1000)
    gap_n = int(rate * cue.gap_ms / 1000)
    t = np.arange(pulse_n) / rate
    tone = amplitude * np.sin(2 * np.pi * cue.tone_hz * t)
    # 10 ms fade in/out so pulses don't click (sharp clicks can startle animals).
    ramp = min(int(0.01 * rate), pulse_n // 2)
    if ramp:
        env = np.ones(pulse_n)
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
        tone *= env
    parts = []
    for i in range(cue.pulses):
        parts.append(tone)
        if i < cue.pulses - 1:
            parts.append(np.zeros(gap_n))
    return np.concatenate(parts).astype(np.float32)


def write_wav(path: str, wave: np.ndarray, rate: int = AUDIO_RATE) -> None:
    wavfile.write(path, rate, wave)
