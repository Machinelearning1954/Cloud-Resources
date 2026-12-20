import pytest

from animaltalk.output import render_cue
from animaltalk.species import SPEAKER_MAX_HZ, SPECIES, load_catalog, search


def test_catalog_has_many_animals_each_with_a_source():
    cat = load_catalog()
    assert len(cat) >= 50
    assert len({e["key"] for e in cat}) == len(cat)
    assert all(e["sources"] and e["low_hz"] < e["high_hz"] for e in cat)


@pytest.mark.parametrize("key", sorted(SPECIES))
def test_every_animal_gets_playable_cues_inside_its_hearing(key):
    sp = SPECIES[key]
    lo, hi = sp.sense_band_hz
    assert len(sp.phrases) == 4 and sp.phrases[-1].cue is None
    for p in sp.phrases[:-1]:
        assert lo <= p.cue.tone_hz <= min(hi, SPEAKER_MAX_HZ)
        assert len(render_cue(p.cue)) > 0
    assert sp.sources


def test_ultrasonic_animals_get_a_caveat():
    assert "ultrasound" in SPECIES["bat"].caveat
    assert SPECIES["goldfish"].caveat == ""


def test_search():
    owls = {s.key for s in search("owl")}
    assert {"tawny_owl", "eagle_owl", "owl"} <= owls
    assert all(s.group == "fish" for s in search(group="fish"))


def test_group_estimates_and_unsupported():
    from animaltalk.species import UNSUPPORTED

    for key in ("any_mammal", "any_bird", "any_fish", "any_reptile", "any_amphibian"):
        assert "group estimate" in SPECIES[key].caveat
    assert "any_insect" not in SPECIES  # too varied for one estimate
    assert "greater_wax_moth" in UNSUPPORTED and "greater_wax_moth" not in SPECIES
