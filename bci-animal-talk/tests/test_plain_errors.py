"""Plain-English refusals and messages: bad timing, bad offers, missing headset, missing files, wrong names."""

import numpy as np
import pytest

from animaltalk import channels, cli, conversation, menu
from animaltalk.acquisition import CytonStream, HeadsetError
from animaltalk.species import SPECIES


class _SilentBoard:
    """A headset whose buffer never fills: it has stopped sending data."""

    def get_board_data(self):
        return np.zeros((0, 0))

    def get_board_data_count(self):
        return 0


def test_headset_that_stops_sending_data_gives_up_with_a_plain_message():
    stream = CytonStream.__new__(CytonStream)  # no real board needed
    stream.board, stream.eeg_channels, stream.fs = _SilentBoard(), list(range(8)), 250
    with pytest.raises(HeadsetError) as stop:
        stream.read(0.1, timeout=0.2)
    assert "headset stopped sending data" in str(stop.value)


def test_missing_headset_port_gives_a_plain_message():
    pytest.importorskip("brainflow")
    with pytest.raises(HeadsetError) as stop:
        with CytonStream("/dev/animaltalk_no_such_port"):
            pass
    assert "Could not open the headset on /dev/animaltalk_no_such_port" in str(stop.value)


def test_an_answer_after_the_window_closes_does_not_count():
    # The animal always answers this offer, but its answer comes 1.5 s or later: too late for a 0.5 s window.
    def sim_board():
        animal = channels.SimAnimal(understands=1.0, wants={"food": 1.0}, initiates=0.0, wanders=0.0, seed=1)
        return channels.SimBoard(("food", "play"), animal)

    offer = {"type": "offer", "word": "food"}
    assert sim_board().wait(0.5, offer) is None
    assert sim_board().wait(5.0, offer) is not None      # control: the same animal's answer does count in time


@pytest.mark.parametrize("extra, message", [
    (["--wait", "-5"], "--wait is how many seconds"),
    (["--wait", "0"], "--wait is how many seconds"),
    (["--confirm", "0"], "--confirm is how many matching readings"),
    (["--rounds", "-1"], "--rounds is how many readings"),
    (["--offer", "hello"], "You can only offer things that can be given"),
])
def test_bad_timing_and_offers_are_refused_in_plain_english(extra, message, tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main(["converse", "--species", "dog", "--board", "sim", "--out", str(tmp_path)] + extra)
    assert message in str(stop.value)


def test_a_voices_folder_that_does_not_exist_is_reported(tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main(["converse", "--board", "sim", "--voices", str(tmp_path / "nowhere"), "--out", str(tmp_path / "o")])
    assert "does not exist" in str(stop.value)


def test_a_missing_log_file_is_named_in_plain_english(tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main(["evidence", str(tmp_path / "nothere.jsonl")])
    assert "Could not find" in str(stop.value) and "nothere.jsonl" in str(stop.value)


def test_a_missing_model_file_is_named_in_plain_english(tmp_path):
    from scipy.io import wavfile

    wav = tmp_path / "tank.wav"
    wavfile.write(str(wav), 8000, np.zeros(800, dtype=np.float32))
    with pytest.raises(SystemExit) as stop:
        cli.main(["listen", "--species", "dog", "--wav", str(wav), "--model", str(tmp_path / "no_model.json")])
    assert "Could not find" in str(stop.value) and "no_model.json" in str(stop.value)


def test_a_missing_recording_for_listen_is_named_in_plain_english(tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main(["listen", "--species", "dog", "--wav", str(tmp_path / "tank.wav")])
    assert "Could not find" in str(stop.value)


def test_a_wrong_animal_name_gets_a_short_hint_not_the_full_list(capsys):
    with pytest.raises(SystemExit):
        cli.main(["animals", "--key", "not_an_animal"])
    err = capsys.readouterr().err
    assert "not in the animal list" in err
    assert "snapping_turtle" not in err  # the 170-name list is not printed


def test_an_ultrasonic_moth_says_why_it_cannot_be_reached(capsys):
    with pytest.raises(SystemExit):
        cli.main(["animals", "--key", "greater_wax_moth"])
    assert "ultrasound" in capsys.readouterr().err


def test_animals_key_shows_measured_hearing_apart_from_the_cue_band(capsys):
    cli.main(["animals", "--key", "big_brown_bat"])
    out = capsys.readouterr().out
    assert "Hearing (measured): 850 Hz to 120 kHz" in out
    assert "Cues and listening use 850 Hz to 18 kHz" in out
    assert "Listens between" not in out


def test_animal_count_leaves_out_the_group_estimates(capsys):
    cli.main(["animals"])
    out = capsys.readouterr().out
    real = len([s for s in SPECIES.values() if not s.key.startswith("any_")])
    estimates = len([s for s in SPECIES.values() if s.key.startswith("any_")])
    assert f"{real} animal(s) in the list" in out
    assert f"Plus {estimates} group estimates" in out


def test_transcript_title_names_the_animal_and_its_kind_once():
    turtle = SPECIES["snapping_turtle"]
    assert conversation.title_line("Shelly", turtle) == "Shelly (Common snapping turtle)"
    assert conversation.title_line("Common snapping turtle", turtle) == "Common snapping turtle"
    assert "(Chelydra" not in conversation.title_line("Shelly", turtle)


def test_converse_header_uses_the_plain_title(tmp_path, capsys):
    cli.main(["converse", "--board", "sim", "--species", "snapping_turtle", "--name", "Shelly",
              "--rounds", "1", "--out", str(tmp_path)])
    assert capsys.readouterr().out.splitlines()[0] == "Conversation with Shelly (Common snapping turtle)"


def test_watch_menu_says_whose_left_and_right():
    judge = menu.judge_menu("Sheldon")
    assert [i.label for i in judge.items][:2] == ["Went to your LEFT", "Went to your RIGHT"]
    assert "your own left and right" in judge.title
