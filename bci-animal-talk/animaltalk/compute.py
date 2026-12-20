"""Compute backends: CPU (NumPy), GPU / TPU (JAX), for decoding many EEG windows at once.

One live session needs almost no compute: a single 3-second window decodes in
about a millisecond on a laptop CPU. Acceleration matters for bulk work:
re-decoding hours of recorded sessions, tuning settings across many people,
or running on a cluster. The same code runs on all of them:

  - NumPy: any CPU, no extra install.
  - JAX:   picks up an NVIDIA GPU or a Google TPU automatically when one is
           present (for example the free GPU/TPU runtimes on Google Colab or
           Kaggle, or a supercomputer node), and otherwise uses the CPU.
"""

import time

import numpy as np

from .config import DecoderConfig
from .signal import preprocess


def available_backends() -> dict:
    """Backend name -> human-readable device description."""
    found = {"numpy": "CPU"}
    try:
        import jax

        found["jax"] = ", ".join(sorted({d.platform.upper() for d in jax.devices()}))
    except Exception:
        pass
    return found


def get_xp(backend: str = "auto"):
    """Return (array module, backend name). 'auto' prefers JAX only when it has an accelerator."""
    backends = available_backends()
    if backend == "auto":
        backend = "jax" if backends.get("jax", "CPU") != "CPU" else "numpy"
    if backend == "jax":
        if "jax" not in backends:
            raise RuntimeError("JAX is not installed. Run: pip install jax")
        import jax.numpy as jnp

        return jnp, "jax"
    return np, "numpy"


def reference_bases(cfg: DecoderConfig, n_samples: int) -> np.ndarray:
    """Orthonormal sine/cosine reference basis per target: (targets, samples, 2*harmonics)."""
    t = np.arange(n_samples) / cfg.sampling_rate
    bases = []
    for f in cfg.freqs:
        refs = np.stack(
            [fn(2 * np.pi * h * f * t) for h in range(1, cfg.harmonics + 1) for fn in (np.sin, np.cos)], axis=1)
        refs -= refs.mean(axis=0)
        bases.append(np.linalg.qr(refs)[0])
    return np.stack(bases)


def batch_scores(windows: np.ndarray, cfg: DecoderConfig | None = None, backend: str = "auto") -> np.ndarray:
    """CCA score of every window against every target frequency.

    windows: (batch, channels, samples) raw microvolts. Returns (batch, targets)."""
    cfg = cfg or DecoderConfig()
    xp, _ = get_xp(backend)
    x = preprocess(np.asarray(windows, dtype=float), cfg.sampling_rate, cfg.band, cfg.notch_hz)
    x = np.swapaxes(x, 1, 2)                       # batch, samples, channels
    x = x - x.mean(axis=1, keepdims=True)
    qy = xp.asarray(reference_bases(cfg, x.shape[1]))  # targets, samples, k
    qx = xp.linalg.qr(xp.asarray(x))[0]            # batch, samples, channels
    # Canonical correlations are the singular values of Qx^T Qy.
    m = xp.einsum("bsc,tsk->btck", qx, qy)
    s = xp.linalg.svd(m, compute_uv=False)[..., 0]
    return np.clip(np.asarray(s), 0.0, 1.0)


def benchmark(n_windows: int = 512, backend: str = "auto", seed: int = 0) -> dict:
    cfg = DecoderConfig()
    rng = np.random.default_rng(seed)
    windows = rng.normal(0, 10, (n_windows, 8, int(cfg.window_s * cfg.sampling_rate)))
    _, name = get_xp(backend)
    batch_scores(windows[:8], cfg, name)           # warm-up (JAX compiles on first call)
    t0 = time.perf_counter()
    batch_scores(windows, cfg, name)
    dt = time.perf_counter() - t0
    return {"backend": name, "device": available_backends()[name], "windows": n_windows,
            "seconds": dt, "windows_per_second": n_windows / dt,
            "realtime_factor": n_windows * cfg.window_s / dt}
