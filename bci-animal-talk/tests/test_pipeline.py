import numpy as np
import pytest

from animaltalk.acquisition import SimulatedStream
from animaltalk.config import SSVEP_FREQS, DecoderConfig
from animaltalk.listen import describe
from animaltalk.output import render_cue
from animaltalk.species import SPECIES
from animaltalk.ssvep import SSVEPDecoder


@pytest.mark.parametrize("target", range(len(SSVEP_FREQS)))
def test_decoder_finds_the_looked_at_target(target):
    dec = SSVEPDecoder(DecoderConfig())
    stream = SimulatedStream(SSVEP_FREQS[target], seed=target)
    hits = sum(dec.decide(stream.read(3.0)).index == target for _ in range(5))
    assert hits >= 4


def test_decoder_sends_nothing_without_an_ssvep():
    dec = SSVEPDecoder(DecoderConfig())
    stream = SimulatedStream(None, seed=42)
    sent = [dec.decide(stream.read(3.0)).index for _ in range(10)]
    assert sum(i is not None for i in sent) <= 1


@pytest.mark.parametrize("key", list(SPECIES))
def test_every_species_has_one_phrase_per_target(key):
    sp = SPECIES[key]
    assert len(sp.phrases) == len(SSVEP_FREQS)
    assert sp.phrases[-1].cue is None  # last box is always "send nothing"


def test_cue_length_matches_spec():
    cue = SPECIES["snapping_turtle"].phrases[0].cue
    wave = render_cue(cue, rate=1000)
    expected = cue.pulses * cue.pulse_ms + (cue.pulses - 1) * cue.gap_ms
    assert len(wave) == expected
    assert np.abs(wave).max() <= 0.5 + 1e-6


def test_listen_reports_quiet_and_active():
    sp = SPECIES["snapping_turtle"]
    rate = 8000
    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.01, rate * 5)
    assert describe(quiet, rate, sp) == sp.heard["none"]
    active = quiet.copy()
    t = np.arange(rate * 5) / rate
    bursts = (np.sin(2 * np.pi * 2 * t) > 0.3)  # on ~40% of the time
    active += bursts * 0.5 * np.sin(2 * np.pi * 200 * t)
    assert describe(active, rate, sp) == sp.heard["high"]
