"""Meta's Universal Brain Model, as an optional helper for reading a person's brain.

What it is: a foundation model from Meta FAIR, trained on about 113,000 hours of human
brain recordings (EEG, MEG, intracranial EEG, fMRI and fNIRS). Its code is MIT licensed,
but its weights are CC BY-NC 4.0, which allows non-commercial use only. You install it
separately, and it downloads its weights from Hugging Face on first use.

What it is not:
- It was trained on human brains only. It cannot read an animal.
- It is not used by the default decoder. The default decoder (SSVEP with CCA) is
  simpler and needs only the 20 windows your calibration records.
- Its 8-second windows, and the 33-second band-pass filter its preprocessing uses,
  mean that a decision would take well over 8 seconds. That is too slow for live
  conversation as it stands.

This module turns the 8 Cyton channels into the model's inputs, the same way the
model's own pipeline does, so the model can be tried. Nothing here has been checked
against real recordings from this headset.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

PACKAGE = "universal-brain"
MIN_PYTHON = (3, 12)
MODEL_RATE = 200.0          # Hz the model reads
WINDOW_S = 8.0              # seconds per window the model was trained on
NOTCH_HZ = (50.0, 60.0)     # mains hum and its harmonics, both removed
BAND_HZ = (0.1, 75.0)       # band-pass before resampling
CLAMP = 20.0                # values are clipped to +/- this after scaling
SIZES = ("xtiny", "tiny", "small", "base")

# The electrode names of the recommended layout in the README (PO7 ... O2), and the
# default Ultracortex layout (Fp1 ... O2). Positions are in metres, in the MNI space
# the model uses: MNE's standard 10-05 montage, moved with the same transform as the
# model's own code (neuralset's fsaverage_head_to_mni).
CYTON_LAYOUT = ("PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2")
ULTRACORTEX_DEFAULT = ("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2")
MNI_POSITIONS = {
    "PO7": (-0.0548, -0.0975, 0.0028), "PO3": (-0.0365, -0.1009, 0.0372),
    "POz": (0.0002, -0.1022, 0.0506), "PO4": (0.0368, -0.1008, 0.0364),
    "PO8": (0.0557, -0.0976, 0.0027), "O1": (-0.0294, -0.1124, 0.0088),
    "Oz": (0.0001, -0.1149, 0.0147), "O2": (0.0298, -0.1122, 0.0088),
    "Fp1": (-0.0294, 0.0839, -0.0070), "Fp2": (0.0299, 0.0849, -0.0071),
    "C3": (-0.0654, -0.0116, 0.0644), "C4": (0.0671, -0.0109, 0.0636),
    "P7": (-0.0724, -0.0735, -0.0025), "P8": (0.0731, -0.0731, -0.0025),
}


class BrainModelError(RuntimeError):
    """A problem a person can fix, with the fix in the message."""


def available() -> bool:
    return importlib.util.find_spec("universal_brain") is not None


def installed_version() -> str | None:
    from importlib import metadata

    try:
        return metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        return None


def install_hint() -> str:
    return (f"Install it with:  pip install \"{PACKAGE}==0.1.1\"  "
            "(needs Python 3.12 or newer and a few GB of space, because it includes PyTorch).")


def _require_package() -> None:
    import sys

    if sys.version_info < MIN_PYTHON:
        raise BrainModelError(f"The Universal Brain Model needs Python 3.12 or newer; this is Python "
                              f"{sys.version_info.major}.{sys.version_info.minor}.")
    if not available():
        raise BrainModelError("The Universal Brain Model is not installed. " + install_hint())


def weights_on_this_computer(size: str) -> bool:
    """True if the weights for this size are already in the Hugging Face cache."""
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return (cache / f"models--facebook--universal-brain-{size}").is_dir()


def check_report() -> str:
    """A plain-English report on whether the model can be used on this computer."""
    import sys

    lines = ["Meta's Universal Brain Model (optional)"]
    py_ok = sys.version_info >= MIN_PYTHON
    lines.append(f"  Python {sys.version_info.major}.{sys.version_info.minor}: "
                 + ("fine (3.12 or newer)." if py_ok else "too old, it needs 3.12 or newer."))
    version = installed_version()
    lines.append("  Package installed: " + (f"yes, version {version}." if version else "no."))
    if version:
        for size in SIZES:
            present = weights_on_this_computer(size)
            lines.append(f"  Weights '{size}' downloaded: " + ("yes." if present else "no (downloaded on first use)."))
    else:
        lines.append("  " + install_hint())
    lines += [
        "  Reminder: it reads human brains only. Its weights are for non-commercial use (CC BY-NC 4.0).",
    ]
    return "\n".join(lines)


def check_names(names) -> tuple:
    names = tuple(names)
    unknown = [n for n in names if n not in MNI_POSITIONS]
    if unknown:
        raise BrainModelError(f"No electrode position for: {', '.join(unknown)}. Known names: "
                              f"{', '.join(MNI_POSITIONS)}.")
    if len(set(names)) != len(names):
        raise BrainModelError("Each electrode name can appear only once.")
    return names


def filter_context_s(fs: float) -> float:
    """Seconds the band-pass filter needs. A recording shorter than this cannot be filtered."""
    from mne.filter import create_filter

    taps = create_filter(None, fs, BAND_HZ[0], BAND_HZ[1], filter_length="auto", method="fir",
                         verbose=False)
    return len(taps) / fs


def preprocess(eeg, fs: float, names) -> tuple[np.ndarray, np.ndarray]:
    """Clean a continuous recording the way the model's pipeline does.

    eeg: (channels, samples) in microvolts, as read from the Cyton.
    Returns (data at 200 Hz, positions in metres), where data is (channels, samples) and
    positions is (channels, 3). Steps, in the model's order: remove 50 and 60 Hz hum and
    their harmonics; band-pass 0.1 to 75 Hz; resample to 200 Hz; scale each channel with
    a robust scaler (median and interquartile range); clip at +/- 20.
    """
    _require_package()
    import mne

    names = check_names(names)
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 2 or eeg.shape[0] != len(names):
        raise BrainModelError(f"Expected data shaped (channels, samples) with {len(names)} channels, "
                              f"got {eeg.shape}.")
    need = filter_context_s(fs)
    if eeg.shape[1] / fs < need:
        raise BrainModelError(f"The model's filter needs at least {need:.0f} seconds of recording; "
                              f"this has {eeg.shape[1] / fs:.1f} seconds.")
    info = mne.create_info(list(names), fs, ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(eeg * 1e-6, info, verbose=False)
    nyquist = fs / 2
    freqs = []
    for f in NOTCH_HZ:
        freqs += [h for h in np.arange(f, min(nyquist, 301), f).tolist() if h * 1.0025 + 0.5 < nyquist]
    if freqs:
        raw.notch_filter(freqs, picks="all", phase="zero", filter_length="auto", verbose=False)
    raw.filter(BAND_HZ[0], BAND_HZ[1], picks="all", verbose=False)
    if fs != MODEL_RATE:
        raw.resample(MODEL_RATE, verbose=False)
    data = raw.get_data()
    median = np.median(data, axis=1, keepdims=True)
    q25, q75 = np.percentile(data, [25, 75], axis=1, keepdims=True)
    scale = q75 - q25
    scale[scale == 0] = 1.0
    data = np.clip((data - median) / scale, -CLAMP, CLAMP)
    data = data.astype(np.float16).astype(np.float32)  # the model's pipeline stores float16
    positions = np.array([MNI_POSITIONS[n] for n in names], dtype=np.float32)
    return data, positions


def windows(data200: np.ndarray, starts_s, duration: float = WINDOW_S) -> np.ndarray:
    """Cut 8-second windows from preprocessed data: shape (windows, channels, samples)."""
    out = []
    for s in starts_s:
        a = int(round(s * MODEL_RATE))
        b = a + int(round(duration * MODEL_RATE))
        if a < 0 or b > data200.shape[1]:
            raise BrainModelError(f"The window from {s} s to {s + duration} s is outside the recording.")
        out.append(data200[:, a:b])
    return np.stack(out)


def load_encoder(size: str = "base"):
    """The released encoder for EEG. The first call downloads its weights (a few hundred MB
    for base)."""
    _require_package()
    if size not in SIZES:
        raise BrainModelError(f"Size must be one of {', '.join(SIZES)}; got {size!r}.")
    import universal_brain

    return universal_brain.load_encoder(size, device="eeg", progress=False)


def embed(encoder, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """One vector per window: the encoder's tokens, averaged (as in the model's own example)."""
    import torch

    x = np.asarray(x, dtype=np.float32)
    pos = np.broadcast_to(np.asarray(positions, dtype=np.float32), (x.shape[0], *positions.shape))
    with torch.no_grad():
        tokens = encoder(x=torch.from_numpy(np.ascontiguousarray(x)),
                         channel_positions=torch.from_numpy(np.ascontiguousarray(pos)))
    return tokens.mean(dim=1).cpu().numpy()


def selftest_report(seed: int = 0) -> str:
    """Builds a RANDOM-weight small encoder (no download) and runs one window through it, to check
    that the package works on this computer. It says nothing about brain decoding."""
    _require_package()
    import time

    import torch
    from neuraltrain.pretrain import encoder as enc
    from neuraltrain.pretrain.model import PretrainedModel
    from neuraltrain.pretrain.utils import FeatureSpec
    from universal_brain.launch import build_config

    cfg = build_config(["eeg"], size="xtiny")
    brain = cfg["brain_model_config"]
    brain["tokenizers"] = {"neuro": brain["tokenizers"]["eeg"]}
    brain["tied_modalities"] = []
    cfg["brain_model_config"] = brain
    torch.manual_seed(seed)
    model_config = PretrainedModel(**brain)
    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(8, int(WINDOW_S * MODEL_RATE)),
                       static=False, frequency=MODEL_RATE)
    model = model_config.build(feature_specs={"neuro": spec}, tokenizers=dict(model_config.tokenizers))
    model = enc.wrap_encoder(model, device="cpu").eval()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, 8, int(WINDOW_S * MODEL_RATE))).astype(np.float32)
    pos = np.broadcast_to(np.array([MNI_POSITIONS[n] for n in CYTON_LAYOUT], np.float32), (2, 8, 3))
    t0 = time.time()
    tokens = embed(model, x, pos[0])
    seconds = time.time() - t0
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return "\n".join([
        f"Self-test passed: a small random-weight encoder ({params:.1f} million parameters) read "
        f"{x.shape[0]} windows of {WINDOW_S:g} seconds from 8 electrodes.",
        f"  Output: {tokens.shape[0]} windows, one vector of {tokens.shape[1]} numbers each, in {seconds:.2f} s.",
        "  This only checks that the package runs here. Its weights were not used, so it says",
        "  nothing about how well it reads a brain.",
    ])
