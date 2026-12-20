"""Meta's Universal Brain Model (optional). Tests that need the package are skipped when it is not installed."""

import importlib.util
import warnings

import numpy as np
import pytest

from animaltalk import brain_model as bm
from animaltalk import cli

HAS_PACKAGE = importlib.util.find_spec("universal_brain") is not None
HAS_MNE = importlib.util.find_spec("mne") is not None
needs_package = pytest.mark.skipif(not (HAS_PACKAGE and HAS_MNE),
                                   reason="needs the optional universal-brain package")


def test_every_headset_position_is_known_and_plausible():
    for name in bm.CYTON_LAYOUT + bm.ULTRACORTEX_DEFAULT:
        x, y, z = bm.MNI_POSITIONS[name]
        assert 0.05 < np.linalg.norm([x, y, z]) < 0.13, name  # a head is about 10 cm from its centre
    left, right = bm.MNI_POSITIONS["PO7"][0], bm.MNI_POSITIONS["PO8"][0]
    assert left < 0 < right  # mirror images, to within a millimetre
    assert abs(bm.MNI_POSITIONS["PO7"][1] - bm.MNI_POSITIONS["PO8"][1]) < 0.001
    assert bm.MNI_POSITIONS["Oz"][1] < bm.MNI_POSITIONS["Fp1"][1]  # back of the head, front of the head


def test_unknown_or_repeated_electrode_names_are_refused_in_plain_english():
    with pytest.raises(bm.BrainModelError, match="No electrode position for: Q9"):
        bm.check_names(["O1", "Q9"])
    with pytest.raises(bm.BrainModelError, match="only once"):
        bm.check_names(["O1", "O1"])


def test_windows_are_cut_at_the_model_rate_and_must_fit_the_recording():
    data = np.arange(8 * 200 * 20, dtype=np.float32).reshape(8, -1)  # 20 s at 200 Hz
    x = bm.windows(data, [0.0, 5.5])
    assert x.shape == (2, 8, 1600)
    assert np.array_equal(x[1], data[:, 1100:2700])
    with pytest.raises(bm.BrainModelError, match="outside the recording"):
        bm.windows(data, [15.0])


def test_missing_package_gives_the_install_command_not_a_traceback(monkeypatch):
    monkeypatch.setattr(bm, "available", lambda: False)
    with pytest.raises(bm.BrainModelError, match="pip install"):
        bm.preprocess(np.zeros((8, 2000)), 250.0, bm.CYTON_LAYOUT)
    with pytest.raises(bm.BrainModelError, match="not installed"):
        bm.load_encoder("base")


def test_check_report_is_plain_and_states_the_license_limit(monkeypatch, capsys):
    monkeypatch.setattr(bm, "installed_version", lambda: None)
    cli.main(["brainmodel"])
    out = capsys.readouterr().out
    assert "Package installed: no." in out and "pip install" in out
    assert "human brains only" in out and "non-commercial" in out


def test_unknown_size_is_refused(monkeypatch):
    monkeypatch.setattr(bm, "available", lambda: True)
    with pytest.raises(bm.BrainModelError, match="Size must be one of"):
        bm.load_encoder("huge")


@needs_package
def test_our_preprocessing_matches_metas_own_processor_on_the_same_recording(tmp_path):
    import mne
    from universal_brain.launch import build_config
    from universal_brain.processor import Processor

    warnings.filterwarnings("ignore")
    fs, n = 250.0, 250 * 60
    rng = np.random.default_rng(1)
    t = np.arange(n) / fs
    eeg = (np.cumsum(rng.standard_normal((8, n)), axis=1) * 0.02
           + 8 * np.sin(2 * np.pi * 10 * t)[None] + 20 * np.sin(2 * np.pi * 60 * t)[None]
           + 3 * rng.standard_normal((8, n)))
    info = mne.create_info(list(bm.CYTON_LAYOUT), fs, ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(eeg * 1e-6, info, verbose=False)
    raw.set_montage("standard_1005", on_missing="ignore", verbose=False)
    path = tmp_path / "synthetic_raw.fif"
    raw.save(path, verbose=False)
    tokenizer = build_config(["eeg"], size="xtiny")["brain_model_config"]["tokenizers"]["eeg"]
    official = Processor.from_tokenizer(tokenizer)(str(path), starts=[20.0, 35.0], duration=8.0)

    data200, positions = bm.preprocess(eeg, fs, bm.CYTON_LAYOUT)
    ours = bm.windows(data200, [20.0, 35.0])
    ref = official["x"].numpy()
    assert ref.shape == ours.shape == (2, 8, 1600)
    corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(ref.reshape(-1, 1600), ours.reshape(-1, 1600))]
    assert min(corr) > 0.999
    assert np.max(np.abs(ref - ours)) < 0.005  # float16 rounding only
    assert np.max(np.abs(official["channel_positions"].numpy()[0] - positions)) < 1e-3


@needs_package
def test_a_recording_shorter_than_the_filter_is_refused_clearly():
    fs = 250.0
    with pytest.raises(bm.BrainModelError, match="needs at least 33 seconds"):
        bm.preprocess(np.zeros((8, int(10 * fs))), fs, bm.CYTON_LAYOUT)


@needs_package
def test_selftest_runs_a_random_small_encoder_offline():
    text = bm.selftest_report()
    assert text.startswith("Self-test passed") and "nothing about how well it reads a brain" in text


@needs_package
def test_embedding_has_one_vector_per_window():
    import torch
    from neuraltrain.pretrain import encoder as enc
    from neuraltrain.pretrain.model import PretrainedModel
    from neuraltrain.pretrain.utils import FeatureSpec
    from universal_brain.launch import build_config

    cfg = build_config(["eeg"], size="xtiny")
    brain = cfg["brain_model_config"]
    brain["tokenizers"] = {"neuro": brain["tokenizers"]["eeg"]}
    brain["tied_modalities"] = []
    model_config = PretrainedModel(**brain)
    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(8, 1600), static=False, frequency=200.0)
    model = enc.wrap_encoder(model_config.build(feature_specs={"neuro": spec},
                                                tokenizers=dict(model_config.tokenizers)),
                             device="cpu").eval()
    x = np.random.default_rng(0).standard_normal((3, 8, 1600)).astype(np.float32)
    positions = np.array([bm.MNI_POSITIONS[n] for n in bm.CYTON_LAYOUT], np.float32)
    vectors = bm.embed(model, x, positions)
    assert vectors.shape == (3, 128)  # xtiny: 128 numbers per window
    assert torch.isfinite(torch.from_numpy(vectors)).all()
