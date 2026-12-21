"""Conversation mode: shared words, headset menus, answer channels, the turn-taking engine,
the web server, and the checks that decide whether an exchange is real."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from animaltalk import channels, cli, conversation, evidence, menu, words
from animaltalk.acquisition import SimulatedStream
from animaltalk.audio_io import MAX_AMPLITUDE, limit
from animaltalk.config import DecoderConfig
from animaltalk.species import SPECIES
from animaltalk.ssvep import SSVEPDecoder

DOG, TURTLE = SPECIES["dog"], SPECIES["snapping_turtle"]


# ------------------------------------------------------------------ words

def test_every_word_has_its_own_sound_for_every_animal():
    for species in (DOG, TURTLE, SPECIES["ant_colony"], SPECIES["goldfish"], SPECIES["budgerigar"]):
        seen = set()
        for w in words.WORDS:
            cue = words.word_cue(species, w.key)
            lo, hi = species.sense_band_hz
            assert lo <= cue.tone_hz <= hi, (species.key, w.key)
            pattern = (cue.tone_hz, cue.pulse_ms, cue.gap_ms, cue.pulses)
            assert pattern not in seen, f"{species.key}: {w.key} sounds the same as another word"
            seen.add(pattern)


def test_first_words_keep_the_cues_the_talk_command_uses():
    for i, key in enumerate(("food", "hello", "calm")):
        assert words.word_cue(TURTLE, key) == TURTLE.phrases[i].cue


def test_own_voice_recording_replaces_the_generated_sound(tmp_path):
    from scipy.io import wavfile

    wavfile.write(tmp_path / "food.wav", 8000, (np.ones(800) * 16000).astype(np.int16))
    wave, rate = words.word_sound(DOG, "food", str(tmp_path))
    assert rate == 8000 and len(wave) == 800 and abs(wave[0] - 16000 / 32767) < 1e-3
    wave, rate = words.word_sound(DOG, "play", str(tmp_path))  # no recording: falls back to the pattern
    assert rate == 44100


def test_to_side_and_parse_words():
    stereo = words.to_side(np.ones(10), "left")
    assert stereo.shape == (10, 2) and stereo[:, 0].all() and not stereo[:, 1].any()
    assert words.to_side(np.ones(4), "both").all()
    assert words.parse_words("Food, play", ()) == ("food", "play")
    assert words.parse_words(None, ("food",)) == ("food",)
    with pytest.raises(ValueError):
        words.parse_words("food,treat", ())
    with pytest.raises(ValueError):
        words.parse_words("food,food", ())


# ------------------------------------------------------------------ menus

def _all_menus(m, seen=None):
    seen = seen if seen is not None else []
    seen.append(m)
    for item in m.items:
        if item.submenu is not None:
            _all_menus(item.submenu, seen)
    return seen


def test_every_menu_has_four_boxes_and_a_way_out():
    root = menu.build_root(("food", "play"), ("play", "outside"), "Rex")
    extra = [menu.reply_menu("food", ("play", "outside"), "Rex"), menu.reply_menu("hello", ("food", "calm"), "Rex", "food"),
             menu.followup_menu("food", "Rex"), menu.judge_menu("Rex"),
             menu.build_root(("food",), ("food", "calm"), "Shelly", watch=True)]
    for m in _all_menus(root) + extra:
        assert len(m.items) == menu.N_BOXES
    for sub in (i.submenu for i in root.items if i.submenu):
        assert sub.items[-1].back
    with pytest.raises(ValueError):
        menu.Menu("too few", [menu.Item("a")])


def test_navigator_reaches_actions_in_two_looks_and_back_goes_home():
    nav = menu.Navigator(menu.build_root(("food", "play"), ("play", "outside"), "Rex"))
    assert nav.select(1) is None and not nav.at_root()       # Ask
    assert nav.select(3) is None and nav.at_root()            # Back
    assert nav.select(1) is None
    assert nav.select(2) == ("choice", "play", "outside") and nav.at_root()
    assert menu.find_path(nav.root, ("offer", "play")) == [1, 1]
    assert menu.find_path(nav.root, ("say", "hello")) == [0, 0]
    assert menu.find_path(nav.root, ("offer", "water")) is None


def test_reply_menu_fits_the_word():
    givable = menu.reply_menu("food", ("play", "outside"), "Rex")
    assert [i.action[0] for i in givable.items] == ["grant", "deny", "choice", "ignore"]
    social = menu.reply_menu("hello", ("food", "calm"), "Shelly", "food")
    assert [i.action for i in social.items][:3] == [("say", "hello"), ("offer", "food"), ("choice", "food", "calm")]


# --------------------------------------------------------------- evidence

def _log(n_offers=0, yes=0, controls=0, control_hits=0, choices=(), followups=(), initiated=0, init_took=0):
    """Build a conversation log by hand. choices: [(picked word, side picked, word on the left)]."""
    rows, n = [{"type": "session", "simulated": False}], 0

    def nid():
        nonlocal n
        n += 1
        return f"s:{n}"

    for i in range(n_offers):
        q = nid()
        rows.append({"type": "offer", "id": q, "word": "food", "window_s": 20})
        rows.append({"type": "answer", "q": q, "word": "yes"} if i < yes else {"type": "no_answer", "q": q})
    for i in range(controls):
        q = nid()
        rows.append({"type": "say", "id": q, "word": "hello", "window_s": 20})
        if i < control_hits:
            rows.append({"type": "reply", "id": nid(), "q": q, "word": "food"})
    for picked, side, left in choices:
        q = nid()
        right = "outside" if left == "play" else "play"
        rows.append({"type": "choice", "id": q, "options": ["play", "outside"], "sides": {"left": left, "right": right},
                     "window_s": 20})
        rows.append({"type": "answer", "q": q, "word": picked, "side": side})
    for took in followups:
        rows.append({"type": "followup", "ref": nid(), "word": "play", "took": took})
    for i in range(initiated):
        q = nid()
        rows.append({"type": "initiated", "id": q, "word": "play"})
        rows.append({"type": "followup", "ref": q, "word": "play", "took": i < init_took})
    return rows


def _follows_word(n=16, prefer="play"):
    """The animal picks `prefer` wherever it is, and it is on each side half the time."""
    return [(prefer, "left" if i % 2 else "right", prefer if i % 2 else ("outside" if prefer == "play" else "play"))
            for i in range(n)]


def test_an_animal_that_understands_passes_signs_one_and_two_but_not_three_or_four_yet():
    # Signs 3 and 4 cannot reach yes until the program records food given without being asked
    # (a baseline). Taking food every time is not evidence of meaning on its own.
    rows = _log(n_offers=20, yes=17, controls=20, control_hits=2, choices=_follows_word(),
                followups=[True] * 9, initiated=12, init_took=12)
    a = evidence.analyse(rows)
    assert {k: v["state"] for k, v in a["signs"].items()} == {
        "reacts": "yes", "chooses": "yes", "means_it": "more", "initiates": "more"}
    assert a["score"] == 2
    text = evidence.report(rows, "Rex")
    assert "cannot be ticked yet" in text and "All four" not in text


def test_an_animal_that_reacts_to_any_sound_does_not_pass_sign_one():
    # It "says yes" to most offers, but it does just as much after a plain greeting.
    rows = _log(n_offers=20, yes=17, controls=20, control_hits=19)
    assert evidence.analyse(rows)["signs"]["reacts"]["state"] == "no"
    assert "any sound" in evidence.report(rows, "Rex")


def test_sign_one_waits_for_enough_offers_and_enough_plain_greetings():
    assert evidence.analyse(_log(n_offers=9, yes=9, controls=20))["signs"]["reacts"]["state"] == "more"
    assert evidence.analyse(_log(n_offers=20, yes=20, controls=3))["signs"]["reacts"]["state"] == "more"
    assert "plain greetings" in evidence.report(_log(n_offers=20, yes=20, controls=3), "Rex")


def test_always_going_left_is_called_a_habit_not_an_answer():
    # The options swap sides; the animal always takes the left one, so it "chooses" each word half the time.
    choices = [("play" if i % 2 else "outside", "left", "play" if i % 2 else "outside") for i in range(20)]
    a = evidence.analyse(_log(choices=choices))
    assert a["signs"]["chooses"]["pairs"][0]["verdict"] == "side_habit"
    assert a["signs"]["chooses"]["state"] == "no"
    assert "habit" in evidence.report(_log(choices=choices), "Rex")


def test_a_favourite_that_never_changed_place_proves_nothing():
    # Always picks PLAY, but PLAY was always on the left: word and place cannot be told apart.
    choices = [("play", "left", "play")] * 20
    a = evidence.analyse(_log(choices=choices))
    assert a["signs"]["chooses"]["pairs"][0]["verdict"] == "not_swapped"
    assert a["signs"]["chooses"]["state"] == "more"
    assert "same place" in evidence.report(_log(choices=choices), "Rex")


def test_too_few_choices_or_no_pattern():
    assert evidence.analyse(_log(choices=_follows_word(6)))["signs"]["chooses"]["state"] == "more"
    mixed = [("play" if i % 2 else "outside", "left" if i % 4 < 2 else "right", "play" if i % 4 in (1, 2) else "outside")
             for i in range(24)]
    assert evidence.analyse(_log(choices=mixed))["signs"]["chooses"]["pairs"][0]["verdict"] == "no_pattern"
    # not significant yet is "not yet enough", never a clear "no"
    assert evidence.analyse(_log(choices=mixed))["signs"]["chooses"]["state"] == "more"
    text = evidence.report(_log(choices=mixed), "Rex")
    assert "Not yet enough to tell" in text and "No pattern" not in text


def test_means_it_needs_follow_through():
    assert evidence.analyse(_log(followups=[True] * 5))["signs"]["means_it"]["state"] == "more"
    # 9 of 10 is over the bar, but food taken whenever it is given cannot tick sign 3 without a baseline
    assert evidence.analyse(_log(followups=[True] * 9 + [False]))["signs"]["means_it"]["state"] == "more"
    assert evidence.analyse(_log(followups=[True] * 5 + [False] * 5))["signs"]["means_it"]["state"] == "no"
    # a little under the bar with few tries could be bad luck: not a yes, but not a no either
    assert evidence.analyse(_log(followups=[True] * 7 + [False] * 2))["signs"]["means_it"]["state"] == "more"
    assert "close to 80%" in evidence.report(_log(followups=[True] * 7 + [False] * 2), "Rex")
    # "could not give it" is not counted either way
    assert evidence.analyse(_log(followups=[None] * 20))["signs"]["means_it"]["n"] == 0


def test_close_to_the_bar_is_said_only_when_it_is_close():
    text = evidence.report(_log(followups=[True] * 4 + [False] * 4), "Rex")
    assert "close to" not in text and "under 80%" in text and "(4 of 8)" in text
    assert "clearly under" in evidence.report(_log(followups=[True] * 2 + [False] * 8), "Rex")


def test_starting_conversations_needs_ten_requests_and_cannot_tick_without_a_baseline():
    assert evidence.MIN_INITIATED == 10
    assert evidence.analyse(_log(initiated=3, init_took=3))["signs"]["initiates"]["state"] == "more"
    assert evidence.analyse(_log(initiated=5, init_took=4))["signs"]["initiates"]["state"] == "more"
    assert evidence.analyse(_log(initiated=12, init_took=12))["signs"]["initiates"]["state"] == "more"
    assert evidence.analyse(_log(initiated=12, init_took=4))["signs"]["initiates"]["state"] == "no"


def test_refusals_are_shown_beside_the_take_rate_and_left_out_of_it():
    rows = [{"type": "session"}]
    for i in range(7):  # granted: taken
        rows += [{"type": "initiated", "id": f"g{i}", "word": "play"},
                 {"type": "say", "id": f"y{i}", "word": "yes", "thread": f"g{i}"},
                 {"type": "followup", "ref": f"g{i}", "thread": f"g{i}", "word": "play", "took": True}]
    for i in range(2):  # turned down: "No. Not now."
        rows += [{"type": "initiated", "id": f"r{i}", "word": "food"},
                 {"type": "say", "id": f"n{i}", "word": "no", "thread": f"r{i}"}]
    a = evidence.analyse(rows)["signs"]["initiates"]
    assert (a["followed"], a["took"], a["refused"]) == (7, 7, 2)
    assert "You turned down 2 of its requests" in evidence.report(rows, "Rex")


def test_a_follow_up_counts_for_the_exchange_the_animal_started():
    rows = [{"type": "session"}]
    for i in range(6):
        rows += [{"type": "initiated", "id": f"i{i}", "word": "hello"},
                 {"type": "choice", "id": f"c{i}", "options": ["food", "calm"], "sides": {"left": "food", "right": "calm"},
                  "window_s": 20, "thread": f"i{i}"},
                 {"type": "answer", "q": f"c{i}", "word": "food", "side": "left"},
                 {"type": "followup", "ref": f"c{i}", "thread": f"i{i}", "word": "food", "took": True}]
    got = evidence.analyse(rows)["signs"]["initiates"]
    assert (got["followed"], got["took"]) == (6, 6)   # the chosen follow-ups belong to the animal's exchanges
    assert got["state"] == "more"                     # and still cannot tick yes without a baseline


def test_an_answer_to_an_offer_is_not_counted_as_the_animal_starting_a_conversation():
    # Taking food that was offered is sign 3's business. Sign 4 counts only follow-ups to exchanges the animal
    # started itself. An animal that starts nothing shows no sign-4 follow-ups, however often it takes food.
    takes = evidence.analyse(_log(followups=[True] * 12))["signs"]["initiates"]
    assert (takes["n"], takes["followed"], takes["took"]) == (0, 0, 0)
    assert takes["state"] == "more"
    refuses = evidence.analyse(_log(followups=[False] * 12))["signs"]["initiates"]
    assert refuses["followed"] == 0 and refuses["state"] == "more"   # not "no": it never started anything


def test_rounds_that_did_not_count_are_left_out():
    rows = _log(n_offers=12, yes=12, controls=12)
    q = "void-1"
    rows += [{"type": "offer", "id": q, "word": "food", "window_s": 20}, {"type": "void", "q": q}]
    assert evidence.analyse(rows)["signs"]["reacts"]["asked"] == 12


def test_report_is_plain_and_honest_when_empty_or_simulated():
    assert "No conversation has been logged" in evidence.report([], "Rex")
    text = evidence.report([{"type": "session", "simulated": True}], "Rex")
    assert "SIMULATED" in text and "0 of 4" in text
    assert "Nothing is shown yet" in text


def test_only_a_yes_tile_counts_as_yes_on_a_board():
    # An animal that presses the offered word's own tile (an echo) does not answer "yes".
    echo = _log(n_offers=20, yes=20, controls=20, control_hits=0)
    for r in echo:
        if r["type"] == "answer":
            r.update(word="food", pressed="food")
    assert evidence.analyse(echo)["signs"]["reacts"]["accepted"] == 0
    assert evidence.analyse(echo)["signs"]["reacts"]["state"] != "yes"
    said_yes = _log(n_offers=20, yes=20, controls=20, control_hits=0)
    for r in said_yes:
        if r["type"] == "answer":
            r["pressed"] = "yes"
    assert evidence.analyse(said_yes)["signs"]["reacts"]["state"] == "yes"


def test_a_board_without_a_yes_tile_says_sign_one_cannot_be_shown():
    rows = [{"type": "session", "answer": "board", "words": ["food", "play", "outside", "touch"]}]
    rows += _log(n_offers=20, yes=20, controls=20, control_hits=0)[1:]
    for r in rows:
        if r["type"] == "answer":
            r.update(word="food", pressed="food")
    sign = evidence.analyse(rows)["signs"]["reacts"]
    assert sign["no_yes_tile"] and sign["state"] == "more"
    assert "no YES tile" in evidence.report(rows, "Rex")


def test_a_cut_off_line_is_skipped_with_a_warning(tmp_path, capsys):
    good = json.dumps({"type": "session", "simulated": False})
    path = tmp_path / "conversation.jsonl"
    path.write_text(good + "\n" + '{"type": "answer", "q": "x"' + "\n" + good + "\n")
    rows = evidence.load([str(path)])
    assert len(rows) == 2
    err = capsys.readouterr().err
    assert "skipped 1 line" in err and "could not be read" in err
    assert "Conversation evidence for Rex" in evidence.report(rows, "Rex")


# --------------------------------------------------------------- channels

def test_board_accepts_only_its_own_words_and_merges_repeat_presses():
    board = channels.BoardChannel(("food", "play"))
    assert board.press("food") and board.press("food") and board.press("play")
    assert not board.press("treat") and not board.press("yes")
    found = board.poll(3.0)
    assert [a.word for a in found] == ["food", "play"]  # the doubled press is one word
    assert board.take_idle() == (3.0, 2) and board.take_idle() == (0.0, 0)
    assert board.poll(1.0) == []


def test_board_wait_returns_a_press_or_gives_up():
    board = channels.BoardChannel(("food", "yes"))
    threading.Timer(0.05, board.press, args=("yes",)).start()
    answer = board.wait(2.0, {"type": "offer", "word": "food"})
    assert answer.word == "yes" and answer.latency < 1.5
    assert board.wait(0.05, {"type": "offer", "word": "food"}) is None


def test_a_repeat_tap_on_the_same_tile_is_one_press_even_when_the_first_was_an_answer():
    now = [1.0]
    board = channels.BoardChannel(("food", "play"), clock=lambda: now[0])
    board.press("food")
    answer = board.wait(5.0, {"type": "offer", "word": "food"})
    assert answer.word == "food" and answer.latency == 0.0
    now[0] = 1.1
    board.press("food")                       # the same tile again 0.1 s later, still queued
    assert board.poll(0.0) == []              # not a new word the animal chose
    now[0] = 4.0
    board.press("food")                       # a deliberate press 3 s later counts again
    assert [a.word for a in board.poll(0.0)] == ["food"]


def test_a_press_made_while_the_question_is_still_being_asked_is_too_early_not_an_answer():
    now = [0.0]
    board = channels.BoardChannel(("food", "play"), clock=lambda: now[0])
    board.press("play")                       # pressed while the word was still being said
    now[0] = 2.0                              # the question's window opens after the word
    assert board.wait(0.5, {"type": "offer", "word": "food"}) is None
    assert board.take_early() == ["play"] and board.take_early() == []
    board.press("food")
    assert board.wait(0.5, {"type": "offer", "word": "food"}).word == "food"


def test_a_stereo_input_that_delivers_no_sound_is_reported_not_crashed():
    class Dead:
        def next(self, seconds):
            return np.zeros((0, 2), dtype=np.float32)

        def flush(self):
            pass

    ch = channels.StationChannel(Dead(), 8000, (50.0, 1000.0))
    ch.floor = np.array([0.01, 0.01])
    assert ch.wait(4.0, {}) is None
    assert "not delivering sound" in ch.take_problem() and ch.take_problem() is None
    assert channels.band_rms(np.zeros((0, 2)), 8000, (50.0, 1000.0)).shape == (2,)


class _Recorder:
    """Stands in for the stereo input: `recent` gives the last seconds of a stored recording."""

    def __init__(self, audio, rate):
        self.audio, self.rate, self.flushed = audio, rate, False

    def recent(self, seconds):
        n = int(round(seconds * self.rate))
        return self.audio[max(len(self.audio) - n, 0):]

    def next(self, seconds):
        raise AssertionError("calibration must not read the oldest sound in the buffer")

    def flush(self):
        self.flushed = True


def test_calibration_measures_the_seconds_just_before_enter_and_refuses_silence():
    rate = 8000
    t = np.arange(5 * rate) / rate
    loud = np.stack([0.3 * np.sin(2 * np.pi * 300 * t), np.zeros_like(t)], axis=1)   # left station busy
    quiet = np.random.default_rng(0).normal(0, 0.01, (5 * rate, 2))
    source = _Recorder(np.concatenate([loud, quiet]), rate)
    ch = channels.StationChannel(source, rate, (50.0, 1000.0))
    ch.calibrate(5.0)
    assert ch.floor[0] < 0.02 and ch.floor[1] < 0.02 and source.flushed
    silent = channels.StationChannel(_Recorder(np.zeros((5 * rate, 2)), rate), rate, (50.0, 1000.0))
    with pytest.raises(channels.CalibrationError, match="silent"):
        silent.calibrate(5.0)
    short = channels.StationChannel(_Recorder(np.zeros((rate, 2)), rate), rate, (50.0, 1000.0))
    with pytest.raises(channels.CalibrationError, match="Not enough sound"):
        short.calibrate(5.0)


def test_the_live_input_keeps_the_latest_sound_without_using_it_up():
    live = channels.LiveStationSource.__new__(channels.LiveStationSource)  # bypass the sound card
    live.rate, live._lock = 100, threading.Condition()
    live._chunks, live._have = [np.zeros((300, 2)), np.ones((200, 2))], 500
    assert live.recent(2.0).shape == (200, 2) and live.recent(2.0).min() == 1.0
    assert live.recent(10.0).shape == (500, 2) and live._have == 500


def _stations(seed=0):
    source = channels.SimStationSource(8000, (50.0, 1000.0), seed=seed)
    ch = channels.StationChannel(source, 8000, (50.0, 1000.0))
    ch.calibrate(3.0)
    return ch, source


def test_stations_tell_left_from_right_and_ignore_quiet():
    ch, source = _stations()
    assert ch.wait(6.0, {}) is None
    source.schedule("right", 1.0, 4.0)
    answer = ch.wait(10.0, {})
    assert answer.side == "right" and 2.0 <= answer.latency <= 5.0
    ch2, source2 = _stations(1)
    source2.schedule("left", 0.0, 4.0)
    assert ch2.wait(10.0, {}).side == "left"


def test_stations_need_a_sustained_visit_and_do_not_count_noise_on_both_sides():
    ch, source = _stations(2)
    source.schedule("left", 1.2, 0.5)       # a brief knock, not a visit
    assert ch.wait(6.0, {}) is None
    source.schedule("left", 0.0, 4.0)       # the same thing at both stations: room noise, not a choice
    source.schedule("right", 0.0, 4.0)
    assert ch.wait(6.0, {}) is None


def test_one_visit_counts_once_until_the_animal_leaves():
    ch, source = _stations(3)
    source.schedule("left", 0.0, 8.0)
    assert ch.wait(6.0, {}).side == "left"   # picked up after 2 s; it stays 6 s more
    assert ch.poll(4.0) == []                # still sitting there: not a new visit
    assert ch.poll(6.0) == []                # leaves after 2 s; quiet again
    source.schedule("left", 0.0, 4.0)
    assert [a.side for a in ch.poll(5.0)] == ["left"]
    seconds, events = ch.take_idle()
    assert seconds == 15.0 and events == 1


def test_stations_must_be_calibrated_first():
    source = channels.SimStationSource(8000, (50.0, 1000.0), seed=0)
    with pytest.raises(RuntimeError):
        channels.StationChannel(source, 8000, (50.0, 1000.0)).wait(1.0, {})


def test_band_rms_is_per_channel_and_band_limited():
    t = np.arange(8000) / 8000
    audio = np.stack([np.sin(2 * np.pi * 300 * t), 0.01 * np.sin(2 * np.pi * 300 * t)], axis=1)
    left, right = channels.band_rms(audio, 8000, (50.0, 1000.0))
    assert left > 50 * right
    hiss = np.stack([np.sin(2 * np.pi * 3000 * t)] * 2, axis=1)  # outside the band
    assert channels.band_rms(hiss, 8000, (50.0, 1000.0)).max() < 0.05


# ----------------------------------------------------------------- engine

def _sim(species=DOG, answer="board", animal="smart", rounds=900, seed=1, swap=False, out=None,
         pilot=conversation.SimPilot):
    board = answer == "board"
    tiles = words.BOARD_STARTER if board else words.STATION_STARTER
    offers = ("food", "play") if board else ("food",)
    choice = ("play", "outside") if board else ("food", "calm")
    pet = cli.sim_animal(animal, offers, choice, tiles, seed)
    channel = (channels.SimBoard(tiles, pet) if board else channels.SimWatch(pet) if answer == "watch"
               else channels.SimStations(pet, species.sense_band_hz, seed=seed))
    plan = [("offer", w) for w in offers] + [("choice",) + choice, ("say", "hello"), ("rest",)]
    picker = conversation.HeadsetPicker(SimulatedStream(None, seed=seed), SSVEPDecoder(DecoderConfig()), 2,
                                        pilot(plan, seed=seed))
    lines = []
    settings = conversation.Settings(name="Rex", words=tiles, offers=offers, choice=choice, swap_tiles=swap)
    convo = conversation.Conversation(species, picker, channel, settings, out_dir=out,
                                      clock=conversation.VirtualClock(), seed=seed, simulated=True, echo=lines.append)
    convo.run(rounds)
    return convo, lines


def _states(convo):
    return {k: v["state"] for k, v in evidence.analyse(convo.rows)["signs"].items()}


def test_smart_animal_on_a_touch_screen_passes_the_two_checks_it_can_pass():
    # Signs 3 and 4 stay "more" until a baseline exists (food given without being asked), so even a smart
    # animal's food-taking cannot tick them.
    convo, lines = _sim(swap=True, rounds=2500)
    assert _states(convo) == {"reacts": "yes", "chooses": "yes", "means_it": "more", "initiates": "more"}
    assert any(line.endswith("You: Do you want food?") for line in lines)
    assert any("Rex: " in line and "pressed the tile on its own" in line for line in lines)


def test_fixed_tiles_cannot_prove_a_choice():
    convo, _ = _sim(swap=False)
    assert _states(convo)["chooses"] == "more"


@pytest.mark.parametrize("animal", ["side-habit", "random", "silent"])
@pytest.mark.parametrize("answer", ["board", "watch"])
def test_an_animal_that_understands_nothing_shows_no_signs(animal, answer):
    convo, _ = _sim(TURTLE if answer == "watch" else DOG, answer, animal, swap=True)
    assert "yes" not in _states(convo).values(), _states(convo)


@pytest.mark.parametrize("answer", ["board", "watch"])
def test_an_animal_that_understands_nothing_rarely_ticks_sign_two_across_seeds(answer):
    # Several seeds, not one. Sign 2 is a 5% test, so a coin-flip animal can tick it now and then (in 360
    # simulated runs, 3 kinds of animal x 3 channels x 40 seeds, 3 ticked, all sign 2). Signs 1, 3 and 4 must
    # never tick for it.
    ticks = []
    for animal in ("side-habit", "random"):
        for seed in range(5):
            convo, _ = _sim(TURTLE if answer == "watch" else DOG, answer, animal, swap=True, seed=seed)
            states = _states(convo)
            assert not any(states[k] == "yes" for k in ("reacts", "means_it", "initiates")), (animal, seed, states)
            ticks += [(animal, seed)] if states["chooses"] == "yes" else []
    assert len(ticks) <= 1, ticks


def test_smart_turtle_in_watch_mode_passes_the_two_checks_it_can_pass():
    convo, _ = _sim(TURTLE, "watch", rounds=1200)
    assert _states(convo) == {"reacts": "yes", "chooses": "yes", "means_it": "more", "initiates": "more"}


def test_watch_mode_never_shows_the_layout_before_the_person_reports():
    convo, lines = _sim(TURTLE, "watch", rounds=400)
    asked = [line for line in lines if "You: Which one" in line or "You: Do you want" in line]
    assert asked and not any("left" in line or "right" in line for line in asked)
    # After the person reports, the transcript must not say where the word was...
    assert not any(" on the left" in line or " on the right" in line or "the word was" in line for line in lines)
    # ...but the side is still kept in the log, which the evidence checks read.
    assert any(r.get("side") for r in convo.rows if r["type"] == "answer")


def test_watch_mode_reports_do_not_name_the_word_for_each_side():
    # The reply after a choice says where the animal went, not which word was there.
    convo, lines = _sim(TURTLE, "watch", rounds=200)
    replies = [line for line in lines if "Rex: went to the" in line]
    assert replies, "expected some reports"
    assert not any(" food" in line or " calm" in line or " yes" in line for line in replies)


class _NotSurePilot(conversation.SimPilot):
    """A simulated person who presses "Not sure (skip this one)" at every watch-mode question."""

    def look(self, convo):
        actions = [i.action for i in convo.nav.current.items]
        if ("judge", "void") in actions:
            return actions.index(("judge", "void"))
        return super().look(convo)


def test_not_sure_in_watch_mode_skips_the_round_and_is_never_logged_as_an_answer():
    # If "Not sure" were read as an answer, the program would record a side the animal never went to.
    convo, _ = _sim(TURTLE, "watch", rounds=300, pilot=_NotSurePilot)
    kinds = [r["type"] for r in convo.rows]
    assert kinds.count("void") >= 5, kinds          # several rounds were skipped
    assert "answer" not in kinds, kinds             # and none of them counted as the animal's answer
    assert evidence.analyse(convo.rows)["signs"]["reacts"]["asked"] == 0


def test_stations_with_a_smart_and_a_side_habit_animal():
    smart, _ = _sim(TURTLE, "stations", rounds=700)
    states = _states(smart)
    assert states["reacts"] == "yes" and states["chooses"] == "yes"
    habit, _ = _sim(TURTLE, "stations", "side-habit", rounds=500)
    assert "yes" not in _states(habit).values()


def test_sides_are_used_equally_and_the_log_has_the_expected_shape(tmp_path):
    convo, _ = _sim(TURTLE, "watch", rounds=700, out=str(tmp_path))
    choices = [r for r in convo.rows if r["type"] == "choice"]
    food_left = sum(r["sides"]["left"] == "food" for r in choices)
    assert len(choices) >= 12 and abs(food_left - len(choices) / 2) <= 2
    offers = [r for r in convo.rows if r["type"] == "offer"]
    assert abs(sum(r["side"] == "left" for r in offers) - len(offers) / 2) <= 2
    ids = [r["id"] for r in convo.rows if "id" in r]
    assert len(ids) == len(set(ids))
    known = {r["id"] for r in convo.rows if "id" in r}
    assert all(r["q"] in known for r in convo.rows if "q" in r)
    assert convo.rows[0]["type"] == "session" and convo.rows[0]["simulated"] and convo.rows[-1]["type"] == "end"
    saved = evidence.load([str(tmp_path / "conversation.jsonl")])
    assert saved == json.loads(json.dumps(convo.rows))
    text = (tmp_path / "conversation.txt").read_text()
    assert text.startswith("--- Conversation with Rex") and text.rstrip().endswith("--- End of conversation ---")


def test_greetings_are_placed_on_a_side_like_offers_in_watch_and_stations_modes():
    watch, _ = _sim(TURTLE, "watch", rounds=500)
    greetings = [r for r in watch.rows if r["type"] == "say" and r.get("window_s")]
    assert len(greetings) >= 4
    assert all(r["side"] in ("left", "right") for r in greetings)
    assert abs(sum(r["side"] == "left" for r in greetings) - len(greetings) / 2) <= 2
    board, _ = _sim(DOG, "board", rounds=300)
    assert all(r["side"] is None for r in board.rows if r["type"] == "say" and r.get("window_s"))


def test_nothing_is_sent_unless_the_person_holds_their_gaze():
    cfg = DecoderConfig()
    stream = SimulatedStream(None, seed=4)
    picker = conversation.HeadsetPicker(stream, SSVEPDecoder(cfg), confirm=2)
    assert picker.pick(None) == (None, cfg.window_s)             # looking at nothing
    stream.target_freq = cfg.freqs[1]
    assert picker.pick(None)[0] is None and "Keep looking" in picker.hint   # first reading only
    stream.target_freq = cfg.freqs[2]
    assert picker.pick(None)[0] is None                           # glanced elsewhere: starts again
    assert picker.pick(None)[0] == 2                              # held for two readings


def test_click_picker_for_practice_mode():
    picker = conversation.ClickPicker(tick_s=0.05)
    assert picker.click(2) and not picker.click(4) and not picker.click(-1)
    assert picker.pick(None)[0] == 2
    assert picker.pick(None)[0] is None


def test_the_animal_can_start_and_the_person_can_grant_it():
    board = channels.BoardChannel(words.BOARD_STARTER)
    picker = conversation.ClickPicker(tick_s=0.01)
    speaker = conversation.NullSpeaker()
    lines = []
    convo = conversation.Conversation(DOG, picker, board, conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                      ("play", "outside"), window_s=0.05), speaker, echo=lines.append)
    board.press("play")
    convo.step()
    assert convo.mode == "reply" and convo.nav.current.title == "Rex said PLAY. Your reply?"
    picker.click(0)                                   # "Yes. OK."
    convo.step()
    assert speaker.played == [("yes", "both")] and convo.mode == "followup"
    board.press("food")                               # asks for something else before the follow-up is recorded
    convo.step()
    assert convo.mode == "followup"                   # the follow-up question stays on screen
    picker.click(0)                                   # the animal took it
    convo.step()
    assert convo.mode == "reply" and "FOOD" in convo.nav.current.title   # now the waiting request is answered
    kinds = [r["type"] for r in convo.rows]
    assert kinds == ["session", "initiated", "say", "initiated", "followup"]
    follow = convo.rows[-1]
    assert follow["took"] is True and follow["ref"] == convo.rows[1]["id"] == follow["thread"]
    convo.close()


def test_a_press_just_before_a_question_is_not_taken_as_its_answer():
    board = channels.BoardChannel(words.BOARD_STARTER)
    picker = conversation.ClickPicker(tick_s=0.01)
    convo = conversation.Conversation(DOG, picker, board, conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                      ("play", "outside"), window_s=0.05), echo=None)
    board.press("yes")
    convo._offer("food")
    kinds = [r["type"] for r in convo.rows]
    assert kinds == ["session", "initiated", "offer", "no_answer"]


class _PressDuringSpeech(conversation.NullSpeaker):
    """A speaker whose animal presses a tile while the word is still being said."""

    def __init__(self, board, word, times=1):
        super().__init__()
        self.board, self.word, self.times = board, word, times

    def play(self, word, side):
        for _ in range(self.times):
            self.board.press(self.word)
        return super().play(word, side)


def test_a_press_while_the_question_is_being_asked_is_logged_as_too_early():
    ticks = iter(range(1, 1000))
    board = channels.BoardChannel(words.BOARD_STARTER, clock=lambda: float(next(ticks)))
    convo = conversation.Conversation(DOG, conversation.ClickPicker(tick_s=0.01), board,
                                      conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                                            ("play", "outside"), window_s=0.05),
                                      _PressDuringSpeech(board, "play"), echo=None)
    convo._offer("food")
    assert [r["type"] for r in convo.rows] == ["session", "offer", "early", "no_answer"]
    assert convo.rows[2]["word"] == "play" and convo.rows[2]["q"] == convo.rows[1]["id"]


def test_a_repeat_tap_right_after_the_answer_is_not_logged_as_a_word_the_animal_chose():
    now = [5.0]
    board = channels.BoardChannel(words.BOARD_STARTER, clock=lambda: now[0])
    convo = conversation.Conversation(DOG, conversation.ClickPicker(tick_s=0.01), board,
                                      conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                                            ("play", "outside"), window_s=0.05),
                                      _PressDuringSpeech(board, "food", times=2), echo=None)
    convo._offer("food")                                  # the first tap is the answer to the offer
    assert [r["type"] for r in convo.rows] == ["session", "offer", "answer"]
    now[0] = 5.1
    convo.step()                                          # the second tap is still queued: a repeat, not a word
    assert [r["type"] for r in convo.rows] == ["session", "offer", "answer"]
    convo.close()


def test_each_thing_the_animal_says_during_a_follow_up_gets_its_own_reply_menu():
    board = channels.BoardChannel(words.BOARD_STARTER)
    picker = conversation.ClickPicker(tick_s=0.01)
    convo = conversation.Conversation(DOG, picker, board,
                                      conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                                            ("play", "outside"), window_s=0.05),
                                      conversation.NullSpeaker(), echo=None)
    board.press("play")
    convo.step()
    picker.click(0)                                     # "Yes. OK." -> did it take it?
    convo.step()
    assert convo.mode == "followup"
    board.press("touch")
    board.press("outside")                              # two more things, while the follow-up is on screen
    convo.step()
    assert convo.mode == "followup" and len(convo.waiting) == 2
    picker.click(0)                                     # it took the play
    convo.step()
    assert convo.nav.current.title == "Rex said PET ME. Your reply?"
    picker.click(1)                                     # "No. Not now."
    convo.step()
    assert convo.nav.current.title == "Rex said OUTSIDE. Your reply?"
    assert [r["type"] for r in convo.rows].count("initiated") == 3
    convo.close()


def test_a_box_press_is_not_dropped_silently_when_the_animal_speaks_at_the_same_moment():
    board = channels.BoardChannel(words.BOARD_STARTER)
    picker = conversation.ClickPicker(tick_s=0.01)
    lines = []
    convo = conversation.Conversation(DOG, picker, board,
                                      conversation.Settings("Rex", words.BOARD_STARTER, ("food",),
                                                            ("play", "outside"), window_s=0.05),
                                      conversation.NullSpeaker(), echo=lines.append)
    board.press("play")
    picker.click(0)
    convo.step()                                        # the animal's tap is heard in the same step as the press
    assert any("was not sent" in line for line in lines)
    assert convo.mode == "reply"


# ------------------------------------------------------- visits and the logs

def test_a_watch_animal_that_only_wanders_is_logged_as_visits_not_words():
    convo, _ = _sim(TURTLE, "watch", animal="random", rounds=900)
    kinds = {r["type"] for r in convo.rows}
    assert "came" in kinds and "initiated" not in kinds
    text = evidence.report(convo.rows, "Rex")
    assert "came over on its own" in text and "Used a word" not in text and "HELLO" not in text


def test_visits_in_old_logs_are_read_as_visits_and_never_as_words():
    old = [{"type": "session", "answer": "watch", "simulated": False}]
    old += [{"type": "initiated", "id": f"v{i}", "word": "hello", "side": None} for i in range(3)]
    a = evidence.analyse(old)["signs"]["initiates"]
    assert a["n"] == 0 and a["visits"] == 3
    text = evidence.report(old, "Rex")
    assert "came over on its own 3 times" in text and "HELLO" not in text and "has not used a word" in text
    board = [{"type": "session", "answer": "board", "simulated": False},
             {"type": "initiated", "id": "b", "word": "hello"}]
    assert evidence.analyse(board)["signs"]["initiates"]["n"] == 1   # a HELLO tile on a board is a word


def test_a_follow_up_after_a_visit_does_not_count_as_the_animal_asking():
    rows = [{"type": "session", "answer": "stations", "simulated": False},
            {"type": "came", "id": "c1", "side": "left"}]
    rows += [{"type": "offer", "id": "o1", "word": "food", "side": "left", "window_s": 20, "thread": "c1"},
             {"type": "answer", "q": "o1", "word": "yes", "side": "left", "latency_s": 1.0},
             {"type": "followup", "ref": "o1", "thread": "c1", "word": "food", "took": True}]
    a = evidence.analyse(rows)["signs"]["initiates"]
    assert a["followed"] == 0 and a["visits"] == 1


def test_a_log_that_mixes_demo_and_real_sessions_is_not_scored():
    rows = [{"type": "session", "simulated": True, "answer": "board"}, {"type": "end"},
            {"type": "session", "simulated": False, "answer": "board"}, {"type": "end"}]
    text = evidence.report(rows, "Rex")
    assert text.startswith("This log mixes") and "Signs of real" not in text


def test_a_demo_writes_its_own_log_and_demo_and_real_sessions_are_never_mixed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["converse", "--species", "dog", "--name", "Rex", "--board", "sim", "--seed", "3",
              "--rounds", "60", "--quiet"])
    assert (tmp_path / "conversation_demo" / "conversation.jsonl").exists()
    assert not (tmp_path / "conversation").exists()
    with pytest.raises(SystemExit, match="simulated"):
        cli._refuse_mixing(str(tmp_path / "conversation_demo"), simulated=False)
    real = tmp_path / "real"
    real.mkdir()
    (real / "conversation.jsonl").write_text(json.dumps({"type": "session", "simulated": False}) + "\n")
    with pytest.raises(SystemExit, match="real session"):
        cli._refuse_mixing(str(real), simulated=True)
    cli._refuse_mixing(str(tmp_path / "nothing_yet"), simulated=False)   # no log yet: nothing to refuse


def test_sides_come_in_equal_blocks_of_four_in_a_random_order():
    convo = conversation.Conversation(DOG, conversation.ClickPicker(), channels.BoardChannel(("food",)),
                                      conversation.Settings("Rex", ("food",), ("food",), ("food", "play")),
                                      seed=7, echo=None)
    sides = [convo._balanced_side(("offer", "food")) for _ in range(40)]
    blocks = [tuple(sides[i:i + 4]) for i in range(0, 40, 4)]
    assert all(sorted(b) == ["left", "left", "right", "right"] for b in blocks)
    assert len(set(blocks)) > 1   # not the same order in every block


# ----------------------------------------------------------------- server

@pytest.fixture
def served():
    from animaltalk.server import Hub, Server

    sounds = {w: (limit(words.word_sound(DOG, w)[0]), 44100) for w in ("food", "play")}
    hub = Hub("Rex", ("food", "play"), [7.5, 8.57, 10.0, 12.0], sounds, clickable=True)
    board = channels.BoardChannel(("food", "play"))
    picker = conversation.ClickPicker()
    hub.on_press, hub.on_click = board.press, picker.click
    server = Server(hub, "127.0.0.1", 0).start()
    yield hub, board, picker, f"http://127.0.0.1:{server.port}"
    server.stop()


def _open(url, data=None, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def test_pages_state_and_sounds_are_served(served):
    hub, _, _, base = served
    for path, marker in (("/", b"This screen flickers"), ("/animal", b"The animal's board")):
        status, kind, body = _open(base + path)
        assert status == 200 and kind.startswith("text/html") and marker in body
    hub.update(title="Hello", labels=["a", "b", "c", "d"])
    hub.line("You: Hello")
    hub.sound("food", "left")
    state = json.loads(_open(base + "/state")[2])
    assert state["title"] == "Hello" and state["labels"] == ["a", "b", "c", "d"]
    # Your screen gets no sound list: the order of the sounds would show which word was on which side.
    assert state["transcript"] == ["You: Hello"] and state["sounds"] == []
    animal = json.loads(_open(base + "/animal-state")[2])
    assert animal["transcript"] == ["You: Hello"] and animal["sounds"] == [{"n": 1, "word": "food", "side": "left"}]
    assert state["tiles"] == ["food", "play"] and state["words"]["food"]["label"] == "FOOD"
    status, kind, body = _open(base + "/sound/food.wav")
    assert status == 200 and kind == "audio/wav" and body[:4] == b"RIFF"
    pcm = np.frombuffer(body[44:], dtype=np.int16)
    assert np.abs(pcm).max() / 32767 <= MAX_AMPLITUDE + 1e-3     # the volume cap holds for the animal's speaker too


def test_the_layout_is_only_on_the_animals_data_address(served):
    hub, _, _, base = served
    hub.update(question={"sides": {"left": "food", "right": None}})
    hub.sound("food", "left")
    hub.sound("play", "right")
    body = _open(base + "/state")[2]
    yours = json.loads(body)
    assert yours["question"] is None and yours["sounds"] == []
    assert b'"side"' not in body and b'"sides"' not in body      # no layout anywhere on your screen's data
    animal = json.loads(_open(base + "/animal-state")[2])
    assert animal["question"] == {"sides": {"left": "food", "right": None}}
    assert [s["side"] for s in animal["sounds"]] == ["left", "right"]


def test_only_a_board_takes_touches():
    from animaltalk.server import Hub, Server

    board_hub = Hub("Rex", ("food", "play"), [7.5, 8.57], {})
    board_hub.on_press = lambda word: True
    watch_hub = Hub("Rex", (), [7.5, 8.57], {})           # watch mode: no board, so no touches
    for hub, touchable in ((board_hub, True), (watch_hub, False)):
        server = Server(hub, "127.0.0.1", 0).start()
        try:
            assert json.loads(_open(f"http://127.0.0.1:{server.port}/animal-state")[2])["touchable"] is touchable
        finally:
            server.stop()


def test_a_port_already_in_use_stops_with_one_plain_sentence(served):
    from animaltalk.server import Hub, Server

    hub, _, _, base = served
    port = int(base.rsplit(":", 1)[1])
    second = Server(hub, "127.0.0.1", port)            # building it does not take the port yet
    with pytest.raises(SystemExit) as err:
        second.start()
    message = str(err.value.code)
    assert "already in use" in message and "--http-port" in message and "\n" not in message
    second.stop()                                       # never started, so nothing to stop
    assert _open(base + "/state")[0] == 200            # the first conversation's pages are still up


def test_presses_and_clicks_are_checked(served):
    _, board, picker, base = served
    as_json = {"Content-Type": "application/json"}
    assert _open(base + "/press", b'{"word": "food"}', as_json)[0] == 200
    assert [a.word for a in board.poll(0)] == ["food"]
    assert _open(base + "/click", b'{"index": 3}', as_json)[0] == 200
    assert picker.pick(None)[0] == 3
    bad = [
        ("/press", b'{"word": "treat"}', as_json),                      # not a word on the board
        ("/press", b'{"word": 5}', as_json),
        ("/press", b'["food"]', as_json),
        ("/press", b"{nope", as_json),
        ("/press", b'{"word": "' + b"a" * 400 + b'"}', as_json),        # far too long
        ("/click", b'{"index": 9}', as_json),
        ("/click", b'{"index": true}', as_json),
        ("/elsewhere", b"{}", as_json),
    ]
    for path, body, headers in bad:
        assert _open(base + path, body, headers)[0] in (400, 404), (path, body[:30])
    assert board.poll(0) == []


def test_requests_from_other_websites_are_refused(served):
    _, board, _, base = served
    assert _open(base + "/press", b"word=food", {"Content-Type": "application/x-www-form-urlencoded"})[0] == 403
    assert _open(base + "/press", b'{"word": "food"}',
                 {"Content-Type": "application/json", "Origin": "http://evil.example"})[0] == 403
    assert _open(base + "/state", headers={"Host": "evil.example"})[0] == 403
    assert _open(base + "/sound/..%2f..%2fetc%2fpasswd.wav")[0] == 404
    assert _open(base + "/sound/water.wav")[0] == 404                   # a real word, but not in this session
    assert board.poll(0) == []


# ---------------------------------------------------------- headset reader

def test_each_headset_reading_is_fresh_data():
    """Two readings in a row must not share samples, or "hold your gaze twice" would mean nothing.
    Uses BrainFlow's built-in fake board, so no hardware is needed."""
    from brainflow.board_shim import BoardIds, BoardShim

    from animaltalk.acquisition import CytonStream

    BoardShim.disable_board_logger()
    with CytonStream("", board_id=BoardIds.SYNTHETIC_BOARD.value) as stream:
        import time

        start = time.monotonic()
        first = stream.read(0.4)
        second = stream.read(0.4)
        took = time.monotonic() - start
    n = int(0.4 * stream.fs)
    assert first.shape == second.shape == (len(stream.eeg_channels), n)
    assert took >= 0.75                                  # really waited for two separate stretches
    assert not np.array_equal(first, second)


class _FillingBoard:
    """Stands in for the BrainFlow board. Its buffer keeps filling while the stream runs, and every sample is
    numbered, so a test can tell old samples from new ones. Like BrainFlow, get_board_data(n) hands out and
    removes the oldest n samples."""

    def __init__(self, rows: int, fs: float):
        self.rows, self.fs, self.sent, self.buffer = rows, fs, 0, []

    def run_for(self, seconds: float) -> None:
        n = int(round(seconds * self.fs))
        self.buffer.extend(range(self.sent, self.sent + n))
        self.sent += n

    def get_board_data_count(self) -> int:
        self.run_for(0.1)                                # time passes while the reader waits for data
        return len(self.buffer)

    def get_board_data(self, num_samples=None) -> np.ndarray:
        take = len(self.buffer) if num_samples is None else min(num_samples, len(self.buffer))
        taken, self.buffer = self.buffer[:take], self.buffer[take:]
        return np.tile(np.array(taken, dtype=float), (self.rows, 1))


def test_a_reading_uses_only_samples_recorded_after_it_was_asked_for():
    # Without the flush at the start of read(), the reading would start with signal that was already waiting
    # in the buffer, up to seconds old. A reading must show what the person is doing now.
    from brainflow.board_shim import BoardIds, BoardShim

    from animaltalk.acquisition import CytonStream

    BoardShim.disable_board_logger()
    stream = CytonStream("", board_id=BoardIds.SYNTHETIC_BOARD.value)
    board = _FillingBoard(rows=max(stream.eeg_channels) + 1, fs=stream.fs)
    stream.board = board
    board.run_for(1.5)                                   # the headset has been running for 1.5 s already
    asked_at = board.sent
    reading = stream.read(0.4)
    assert reading.shape == (len(stream.eeg_channels), int(0.4 * stream.fs))
    assert reading[0].min() >= asked_at                  # every sample came after the call, none from the 1.5 s before


# -------------------------------------------------------------------- cli

def test_converse_and_evidence_commands(tmp_path, capsys):
    out = str(tmp_path / "talk")
    cli.main(["converse", "--species", "dog", "--name", "Rex", "--board", "sim", "--seed", "3", "--rounds", "300",
              "--quiet", "--out", out])
    printed = capsys.readouterr().out
    assert "SIMULATION" in printed and "Conversation evidence for Rex" in printed
    assert "pressing word tiles" in printed
    cli.main(["evidence", out + "/conversation.jsonl"])
    again = capsys.readouterr().out
    assert "Conversation evidence for Rex" in again and "SIMULATED" in again


def test_every_reptile_can_hold_a_conversation():
    reptiles = [s for s in SPECIES.values() if s.group == "reptile"]
    assert len(reptiles) >= 9 and any(s.key == "any_reptile" for s in reptiles)
    for species in reptiles:
        assert cli.default_answer(species) == "watch"
        convo, lines = _sim(species, "watch", rounds=120, seed=5)
        kinds = {r["type"] for r in convo.rows}
        assert {"offer", "choice", "answer"} <= kinds, species.key
        assert any(line.endswith("You: Which one: food or all clear?") for line in lines), species.key


def test_food_and_all_clear_pictures_differ_clearly_in_brightness():
    def brightness(hex_color):
        r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    food, calm = words.WORD_BY_KEY["food"], words.WORD_BY_KEY["calm"]
    assert brightness(food.color) > 3 * brightness(calm.color) and food.symbol != calm.symbol
    assert len({w.symbol for w in words.WORDS}) == len(words.WORDS) == len({w.color for w in words.WORDS})


def test_converse_picks_a_sensible_way_to_answer_for_each_animal():
    assert cli.default_answer(DOG) == "board" and cli.default_answer(SPECIES["budgerigar"]) == "board"
    assert cli.default_answer(TURTLE) == "watch" and cli.default_answer(SPECIES["ant_colony"]) == "watch"
    assert cli.default_answer(SPECIES["goldfish"]) == "watch"


@pytest.mark.parametrize("extra, message", [
    (["--choice", "play"], "exactly two words"),
    (["--offer", "food,play,water"], "one or two words"),
    (["--words", "food,treat"], "Unknown word"),
    (["--words", "food,play", "--choice", "play,outside"], "no tile for"),
])
def test_converse_explains_bad_settings_in_plain_english(extra, message, tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main(["converse", "--species", "dog", "--board", "sim", "--out", str(tmp_path)] + extra)
    assert message in str(stop.value)
