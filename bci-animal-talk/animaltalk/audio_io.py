"""Play cues to the speaker/exciter and record the animal's reaction.

Uses the optional `sounddevice` package. Without it (or without a sound
device), cues are only saved as WAV files.
"""

import numpy as np

# Hard volume cap (fraction of full scale). Loud sound or vibration stresses
# turtles and can set off alarm behaviour in ant colonies.
MAX_AMPLITUDE = 0.3


def _sd():
    try:
        import sounddevice as sd  # noqa: WPS433
        sd.query_devices()
        return sd
    except Exception:
        return None


def available() -> bool:
    return _sd() is not None


def limit(wave: np.ndarray, max_amplitude: float = MAX_AMPLITUDE) -> np.ndarray:
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
    if peak > max_amplitude:
        wave = wave * (max_amplitude / peak)
    return wave.astype(np.float32)


def play(wave: np.ndarray, rate: int, max_amplitude: float = MAX_AMPLITUDE) -> bool:
    sd = _sd()
    if sd is None:
        return False
    sd.play(limit(wave, max_amplitude), rate, blocking=True)
    return True


def record(seconds: float, rate: int) -> np.ndarray | None:
    sd = _sd()
    if sd is None:
        return None
    audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, blocking=True)
    return audio[:, 0]


class SimulatedAnimal:
    """Stand-in for a real animal + microphone, for testing the two-way loop.

    Responds to each phrase index with its own probability, which you can
    raise over time to mimic an animal that is learning."""

    def __init__(self, species, respond_prob=(0.8, 0.5, 0.2, 0.0), rate: int = 8000, seed=None):
        self.species = species
        self.respond_prob = respond_prob
        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.last_phrase = None

    def heard(self, phrase_index: int | None) -> None:
        self.last_phrase = phrase_index

    def record(self, seconds: float) -> np.ndarray:
        n = int(seconds * self.rate)
        audio = self.rng.normal(0, 0.01, n)
        p = 0.0 if self.last_phrase is None else self.respond_prob[self.last_phrase]
        if self.rng.random() < p:
            lo, hi = self.species.sense_band_hz
            f = (lo + min(hi, self.rate / 2 * 0.9)) / 2
            t = np.arange(n) / self.rate
            bursts = np.sin(2 * np.pi * 2 * t) > 0.3
            audio += bursts * 0.4 * np.sin(2 * np.pi * f * t)
        return audio
