"""SSVEP command decoding with canonical correlation analysis (CCA).

The person looks at one of several flickering targets on a screen. Visual
cortex follows the flicker frequency, and CCA finds which reference frequency
the 8 EEG channels match best. Each target is mapped to one command.
"""

from dataclasses import dataclass

import numpy as np

from .config import DecoderConfig
from .signal import preprocess


def reference_signals(freq: float, n_samples: int, fs: float, harmonics: int) -> np.ndarray:
    t = np.arange(n_samples) / fs
    refs = []
    for h in range(1, harmonics + 1):
        refs.append(np.sin(2 * np.pi * h * freq * t))
        refs.append(np.cos(2 * np.pi * h * freq * t))
    return np.stack(refs, axis=1)  # samples x 2*harmonics


def max_canonical_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Largest canonical correlation between x (n x p) and y (n x q)."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    qx, _ = np.linalg.qr(x)
    qy, _ = np.linalg.qr(y)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0))


@dataclass
class Decision:
    index: int | None  # chosen target, or None when not confident
    freq: float | None
    scores: list
    margin: float


class SSVEPDecoder:
    def __init__(self, config: DecoderConfig | None = None):
        self.cfg = config or DecoderConfig()

    def scores(self, eeg: np.ndarray) -> list:
        """eeg: channels x samples, raw microvolts."""
        fs = self.cfg.sampling_rate
        x = preprocess(eeg, fs, self.cfg.band, self.cfg.notch_hz).T
        return [
            max_canonical_corr(x, reference_signals(f, x.shape[0], fs, self.cfg.harmonics))
            for f in self.cfg.freqs
        ]

    def decide(self, eeg: np.ndarray) -> Decision:
        s = self.scores(eeg)
        order = np.argsort(s)[::-1]
        best, second = order[0], order[1]
        margin = s[best] - s[second]
        if s[best] < self.cfg.min_corr or margin < self.cfg.min_margin:
            return Decision(None, None, s, margin)
        return Decision(int(best), self.cfg.freqs[best], s, margin)
