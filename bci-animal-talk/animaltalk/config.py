"""Hardware and decoding settings for the Ultracortex Mark IV + Cyton (8 channels)."""

from dataclasses import dataclass, field

CYTON_SAMPLING_RATE = 250  # Hz, fixed by the Cyton board
CYTON_EEG_CHANNELS = 8

# Default Ultracortex Mark IV 8-channel layout from OpenBCI.
DEFAULT_MONTAGE = ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"]

# SSVEP responses are strongest over visual cortex. Move the Ultracortex
# electrode nodes to these positions for best decoding.
SSVEP_MONTAGE = ["PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"]

# Flicker frequencies that divide a 60 Hz monitor refresh evenly
# (60/8, 60/7, 60/6, 60/5). None is a harmonic of another up to the 3rd
# harmonic, which keeps CCA from confusing them (6 and 12 Hz would collide).
SSVEP_FREQS = [7.5, round(60 / 7, 2), 10.0, 12.0]


@dataclass
class DecoderConfig:
    sampling_rate: int = CYTON_SAMPLING_RATE
    freqs: list = field(default_factory=lambda: list(SSVEP_FREQS))
    harmonics: int = 3
    window_s: float = 3.0
    band: tuple = (5.0, 40.0)
    notch_hz: float = 60.0  # use 50.0 in 50 Hz mains regions
    # A command is accepted only when the best target beats the runner-up by
    # this much canonical correlation, and passes min_corr. Otherwise the
    # decoder returns None, so nothing is sent to the animal.
    min_corr: float = 0.35
    min_margin: float = 0.08
