import json

import numpy as np

from animaltalk import audio_io, calibration, quality, training
from animaltalk.acquisition import SimulatedStream
from animaltalk.cli import main
from animaltalk.config import DecoderConfig


def test_quality_flags_flat_noisy_and_railed_channels():
    eeg = SimulatedStream(10.0, seed=0).read(2.0)
    eeg[0] = 0.0                      # unplugged
    eeg[1] = quality.RAIL_UV          # saturated
    eeg[2] += np.random.default_rng(1).normal(0, 400, eeg.shape[1])  # bad contact
    status = [s for _, s, _ in quality.check_channels(eeg, 250)]
    assert status[:3] == ["flat", "railed", "noisy"]
    assert all(s == "ok" for s in status[3:])


def test_calibration_is_accurate_on_simulated_user():
    stream = SimulatedStream(None, seed=3)
    result = calibration.calibrate(stream, DecoderConfig(), 4, 4, prompt=lambda m: None)
    assert result["accuracy"] >= 0.8
    assert 0 < result["min_corr"] < 1 and result["min_margin"] > 0


def test_limiter_caps_volume():
    assert np.abs(audio_io.limit(np.ones(10))).max() <= audio_io.MAX_AMPLITUDE + 1e-6


def test_training_report_detects_learning():
    rows = ([{"said": "Food is here.", "response": "high"}] * 8 + [{"said": "Food is here.", "response": "none"}] * 2
            + [{"said": "Stop. (Send nothing.)", "response": "none"}] * 9 + [{"said": "Stop. (Send nothing.)", "response": "low"}])
    text = training.report(rows, "Turtle")
    assert "reacted 8 of 10 times (80%)" in text and "clearly reacting" in text


def test_full_simulated_session_logs_replies(tmp_path, capsys):
    out = tmp_path / "s"
    main(["talk", "--board", "sim", "--sim-target", "0", "--rounds", "6", "--seed", "2",
          "--listen-after", "2", "--out", str(out), "--calibration", str(tmp_path / "none.json")])
    rows = [json.loads(line) for line in open(out / "session.jsonl")]
    assert rows and all(r["said"] == "Food is here." and "response" in r for r in rows)
    assert "Reply:" in capsys.readouterr().out
