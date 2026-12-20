"""Learn to tell an animal's behaviors apart from recordings (classical or quantum kernel).

The basic `listen` command only says how active an animal is. With labelled
recordings (for example folders named feeding/, alarm/, resting/), this module
trains a small classifier so replies can read "The turtle sounds like: feeding."

Two interchangeable kernels:

  classical: a standard RBF kernel. Fast, and the sensible default.
  quantum:   a quantum "fidelity" kernel. Each recording's 4 features are
             loaded into a 4-qubit circuit, and the similarity of two
             recordings is how much their quantum states overlap. It runs
             for free on a simulator, or on a real IBM quantum computer using
             IBM's free Open Plan (10 minutes of quantum time per 28 days).

Honest expectation: on data this small, nobody has shown a quantum kernel
beating a classical one. `learn --kernel both` reports both accuracies so you
can see for yourself.
"""

import json

import numpy as np
from scipy.signal import welch

N_BANDS = 8
N_FEATURES = 4  # also the number of qubits


# ---------------------------------------------------------------- features

def clip_features(audio: np.ndarray, rate: int, band: tuple) -> np.ndarray:
    """Spectrum shape in the species' band (log energy in 8 log-spaced bands) plus burstiness."""
    x = np.asarray(audio, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    lo, hi = max(band[0], 1.0), min(band[1], rate / 2 * 0.95)
    f, p = welch(x, rate, nperseg=min(len(x), 2048))
    edges = np.geomspace(lo, hi, N_BANDS + 1)
    e = np.array([p[(f >= a) & (f < b)].sum() + 1e-18 for a, b in zip(edges[:-1], edges[1:])])
    shape = np.log(e / e.sum())
    n = max(1, rate // 20)
    frames = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-12
    burst = np.log(rms.max() / np.median(rms))
    return np.concatenate([shape, [np.log(e.sum()), burst]])


class Reducer:
    """Standardize, then PCA down to 4 numbers scaled to 0..pi (rotation angles for the qubits)."""

    def fit(self, x: np.ndarray):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-9
        z = (x - self.mean) / self.std
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        self.components = vt[:N_FEATURES]
        y = z @ self.components.T
        self.lo, self.hi = y.min(axis=0), y.max(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        y = ((np.atleast_2d(x) - self.mean) / self.std) @ self.components.T
        return np.clip((y - self.lo) / (self.hi - self.lo + 1e-12), 0, 1) * np.pi

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("mean", "std", "components", "lo", "hi")}

    @classmethod
    def from_dict(cls, d):
        r = cls()
        for k, v in d.items():
            setattr(r, k, np.array(v))
        return r


# ----------------------------------------------------------------- kernels

def classical_kernel(a: np.ndarray, b: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-gamma * d2)


def _feature_map():
    from qiskit.circuit.library import zz_feature_map

    return zz_feature_map(N_FEATURES, reps=2)


def quantum_kernel(a: np.ndarray, b: np.ndarray, sampler=None, shots: int = 1024, backend=None) -> np.ndarray:
    """Fidelity kernel K[i, j] = |<phi(a_i)|phi(b_j)>|^2.

    sampler=None: exact simulation on this computer (free, no account).
    sampler=<Qiskit SamplerV2>: estimate each overlap by running the
    "compute-uncompute" circuit and counting how often every qubit reads 0.
    Pass the real device as `backend` so circuits are translated for it."""
    fm = _feature_map()
    if sampler is None:
        from qiskit.quantum_info import Statevector

        sa = np.array([Statevector(fm.assign_parameters(x)).data for x in a])
        sb = sa if b is a else np.array([Statevector(fm.assign_parameters(x)).data for x in b])
        return np.abs(sa.conj() @ sb.T) ** 2

    circuits = []
    for x in a:
        for y in b:
            qc = fm.assign_parameters(x).compose(fm.assign_parameters(y).inverse())
            qc.measure_all()
            circuits.append(qc)
    if backend is not None:
        from qiskit.transpiler import generate_preset_pass_manager

        circuits = generate_preset_pass_manager(optimization_level=1, backend=backend).run(circuits)
    result = sampler.run(circuits, shots=shots).result()
    zeros = "0" * N_FEATURES
    k = [r.data.meas.get_counts().get(zeros, 0) / shots for r in result]
    return np.array(k).reshape(len(a), len(b))


def ibm_quantum_sampler():
    """Sampler for a real IBM quantum computer on the free Open Plan.

    One-time setup, in your own terminal (never put the key in code or chat):
        pip install qiskit-ibm-runtime
        python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(token='YOUR_KEY')"
    Returns (sampler, backend). Not tested in this project's CI, since it needs an account."""
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    backend = QiskitRuntimeService().least_busy(operational=True, simulator=False)
    return SamplerV2(mode=backend), backend


def circuits_needed(n_train: int, n_test: int = 0) -> int:
    return n_train * n_train + n_test * n_train


# -------------------------------------------------------------- classifier

class BehaviorModel:
    """Kernel ridge classifier over reduced clip features."""

    def __init__(self, kernel: str = "classical", ridge: float = 1e-2, sampler=None, backend=None):
        self.kernel, self.ridge, self.sampler, self.backend = kernel, ridge, sampler, backend

    def _k(self, a, b):
        if self.kernel == "quantum":
            return quantum_kernel(a, b, self.sampler, backend=self.backend)
        return classical_kernel(a, b)

    def fit(self, feats: np.ndarray, labels: list):
        self.labels = sorted(set(labels))
        self.reducer = Reducer().fit(feats)
        self.x = self.reducer.transform(feats)
        y = np.array([[1.0 if l == c else -1.0 for c in self.labels] for l in labels])
        k = self._k(self.x, self.x)
        self.alpha = np.linalg.solve(k + self.ridge * np.eye(len(k)), y)
        return self

    def predict(self, feats: np.ndarray) -> list:
        scores = self._k(self.reducer.transform(feats), self.x) @ self.alpha
        return [self.labels[i] for i in scores.argmax(axis=1)]

    def save(self, path: str, species_key: str) -> None:
        with open(path, "w") as f:
            json.dump({"species": species_key, "kernel": self.kernel, "ridge": self.ridge,
                       "labels": self.labels, "reducer": self.reducer.to_dict(),
                       "x": self.x.tolist(), "alpha": self.alpha.tolist()}, f)

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            d = json.load(f)
        m = cls(d["kernel"], d["ridge"])
        m.labels, m.species = d["labels"], d["species"]
        m.reducer = Reducer.from_dict(d["reducer"])
        m.x, m.alpha = np.array(d["x"]), np.array(d["alpha"])
        return m


def cross_validate(feats: np.ndarray, labels: list, kernel: str, folds: int = 4, seed: int = 0) -> float:
    idx = np.random.default_rng(seed).permutation(len(labels))
    correct = 0
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        m = BehaviorModel(kernel).fit(feats[train], [labels[i] for i in train])
        correct += sum(p == labels[i] for p, i in zip(m.predict(feats[test]), test))
    return correct / len(labels)


# --------------------------------------------------------------- demo data

def demo_clips(band: tuple, per_class: int = 12, rate: int = 8000, seconds: float = 2.0, seed: int = 0):
    """Synthetic 'resting / feeding / alarm' clips so the pipeline can be tried with no recordings."""
    rng = np.random.default_rng(seed)
    lo, hi = max(band[0], 20.0), min(band[1], rate / 2 * 0.9)
    n = int(rate * seconds)
    t = np.arange(n) / rate
    clips, labels = [], []
    for label in ("resting", "feeding", "alarm"):
        for _ in range(per_class):
            x = rng.normal(0, 0.01, n)
            if label == "feeding":   # slow, low-pitched bursts
                f = lo * (hi / lo) ** rng.uniform(0.15, 0.35)
                x += (np.sin(2 * np.pi * rng.uniform(1, 2) * t) > 0.5) * 0.2 * np.sin(2 * np.pi * f * t)
            elif label == "alarm":   # fast, high-pitched bursts
                f = lo * (hi / lo) ** rng.uniform(0.65, 0.85)
                x += (np.sin(2 * np.pi * rng.uniform(6, 9) * t) > 0) * 0.3 * np.sin(2 * np.pi * f * t)
            clips.append(x)
            labels.append(label)
    return clips, labels, rate
