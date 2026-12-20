import numpy as np
import pytest

from animaltalk import behavior, compute
from animaltalk.acquisition import SimulatedStream
from animaltalk.cli import main
from animaltalk.config import SSVEP_FREQS
from animaltalk.species import SPECIES

BAND = SPECIES["snapping_turtle"].sense_band_hz


def _windows():
    return np.stack([SimulatedStream(f, seed=i).read(3.0) for i, f in enumerate(SSVEP_FREQS)])


def test_batch_decoding_picks_each_target():
    scores = compute.batch_scores(_windows(), backend="numpy")
    assert list(scores.argmax(axis=1)) == [0, 1, 2, 3]


def test_jax_backend_matches_numpy():
    pytest.importorskip("jax")
    w = _windows()
    assert np.allclose(compute.batch_scores(w, backend="numpy"), compute.batch_scores(w, backend="jax"), atol=1e-4)


def _demo_features():
    clips, labels, rate = behavior.demo_clips(BAND, per_class=8)
    return np.array([behavior.clip_features(c, rate, BAND) for c in clips]), labels


def test_classical_kernel_learns_demo_behaviors():
    feats, labels = _demo_features()
    assert behavior.cross_validate(feats, labels, "classical") >= 0.85


def test_quantum_kernel_is_valid_and_learns():
    pytest.importorskip("qiskit")
    feats, labels = _demo_features()
    x = behavior.Reducer().fit(feats).transform(feats)
    k = behavior.quantum_kernel(x, x)
    assert np.allclose(np.diag(k), 1.0) and np.allclose(k, k.T) and k.min() >= -1e-9
    assert behavior.cross_validate(feats, labels, "quantum") >= 0.7


def test_quantum_hardware_code_path_agrees_with_exact_simulation():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler

    feats, _ = _demo_features()
    x = behavior.Reducer().fit(feats).transform(feats)[:3]
    sampled = behavior.quantum_kernel(x, x, StatevectorSampler(seed=7), shots=4096)
    assert np.abs(sampled - behavior.quantum_kernel(x, x)).max() < 0.05


def test_model_save_load_round_trip(tmp_path):
    feats, labels = _demo_features()
    m = behavior.BehaviorModel("classical").fit(feats, labels)
    m.save(tmp_path / "m.json", "snapping_turtle")
    assert behavior.BehaviorModel.load(tmp_path / "m.json").predict(feats) == m.predict(feats)


def test_learn_and_compute_commands(tmp_path, capsys):
    main(["learn", "--demo", "--kernel", "classical", "--out", str(tmp_path / "m.json")])
    main(["compute", "--windows", "32"])
    out = capsys.readouterr().out
    assert "correct on recordings it had not seen" in out and "faster than real time" in out
