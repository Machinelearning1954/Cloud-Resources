"""Per-person calibration: tune the decoder's confidence thresholds to your brain.

You look at each box for a few readings, then at the blank centre of the screen
(no box) for a few readings. The thresholds are set halfway between how strong
your real responses are and how strong the "not looking at anything" noise is.
"""

import json
from dataclasses import asdict

import numpy as np

from .config import DecoderConfig
from .ssvep import SSVEPDecoder


def calibrate(stream, cfg: DecoderConfig, windows_per_target: int = 5, rest_windows: int = 5,
              prompt=print) -> dict:
    dec = SSVEPDecoder(cfg)
    hit_best, hit_margin, correct = [], [], 0
    per_target = []
    for idx, f in enumerate(cfg.freqs):
        prompt(f"Look at box {idx + 1} ({f} Hz) until told to stop...")
        if hasattr(stream, "target_freq"):  # simulator: pretend the user looks at this box
            stream.target_freq = f
        ok = 0
        for _ in range(windows_per_target):
            s = np.array(dec.scores(stream.read(cfg.window_s)))
            order = np.argsort(s)[::-1]
            if order[0] == idx:
                ok += 1
                hit_best.append(s[idx])
                hit_margin.append(s[idx] - s[order[1]])
        per_target.append(ok / windows_per_target)
        correct += ok

    prompt("Now look at the middle of the screen, away from every box...")
    if hasattr(stream, "target_freq"):
        stream.target_freq = None
    rest_best, rest_margin = [], []
    for _ in range(rest_windows):
        s = np.sort(dec.scores(stream.read(cfg.window_s)))[::-1]
        rest_best.append(s[0])
        rest_margin.append(s[0] - s[1])

    if hit_best:
        min_corr = float((np.percentile(hit_best, 10) + np.percentile(rest_best, 90)) / 2)
        min_margin = float((np.percentile(hit_margin, 10) + np.percentile(rest_margin, 90)) / 2)
    else:  # nothing decoded: keep defaults and warn
        min_corr, min_margin = cfg.min_corr, cfg.min_margin
    return {
        "accuracy": correct / (windows_per_target * len(cfg.freqs)),
        "per_target_accuracy": per_target,
        "min_corr": round(min_corr, 3),
        "min_margin": round(max(min_margin, 0.02), 3),
    }


def save(path: str, result: dict) -> None:
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def apply(path: str, cfg: DecoderConfig) -> DecoderConfig:
    with open(path) as f:
        data = json.load(f)
    return DecoderConfig(**{**asdict(cfg), "min_corr": data["min_corr"], "min_margin": data["min_margin"]})
