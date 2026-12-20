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


def test_all_four_signs_for_an_animal_that_understands():
    rows = _log(n_offers=20, yes=17, controls=20, control_hits=2, choices=_follows_word(),
                followups=[True] * 9, initiated=6, init_took=6)
    a = evidence.analyse(rows)
    assert {k: v["state"] for k, v in a["signs"].items()} == {
        "reacts": "yes", "chooses": "yes", "means_it": "yes", "initiates": "yes"}
    assert a["score"] == 4
    assert "All four signs are present" in evidence.report(rows, "Rex")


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


def test_means_it_needs_follow_through():
    assert evidence.analyse(_log(followups=[True] * 5))["signs"]["means_it"]["state"] == "more"
    assert evidence.analyse(_log(followups=[True] * 9 + [False]))["signs"]["means_it"]["state"] == "yes"
    assert evidence.analyse(_log(followups=[True] * 5 + [False] * 5))["signs"]["means_it"]["state"] == "no"
    # a little under the bar with few tries could be bad luck: not a yes, but not a no either
    assert evidence.analyse(_log(followups=[True] * 7 + [False] * 2))["signs"]["means_it"]["state"] == "more"
    assert "close to the bar" in evidence.report(_log(followups=[True] * 7 + [False] * 2), "Rex")
    # "could not give it" is not counted either way
    assert evidence.analyse(_log(followups=[None] * 20))["signs"]["means_it"]["n"] == 0


def test_starting_conversations_counts_only_when_it_takes_what_it_asked_for():
    assert evidence.analyse(_log(initiated=3, init_took=3))["signs"]["initiates"]["state"] == "more"
    assert evidence.analyse(_log(initiated=8, init_took=8))["signs"]["initiates"]["state"] == "yes"
    assert evidence.analyse(_log(initiated=12, init_took=4))["signs"]["initiates"]["state"] == "no"


def test_a_follow_up_counts_for_the_exchange_the_animal_started():
    rows = [{"type": "session"}]
    for i in range(6):
        rows += [{"type": "initiated", "id": f"i{i}", "word": "hello"},
                 {"type": "choice", "id": f"c{i}", "options": ["food", "calm"], "sides": {"left": "food", "right": "calm"},
                  "window_s": 20, "thread": f"i{i}"},
                 {"type": "answer", "q": f"c{i}", "word": "food", "side": "left"},
                 {"type": "followup", "ref": f"c{i}", "thread": f"i{i}", "word": "food", "took": True}]
    assert evidence.analyse(rows)["signs"]["initiates"]["state"] == "yes"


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

def _sim(species=DOG, answer="board", animal="smart", rounds=900, seed=1, swap=False, out=None):
    board = answer == "board"
    tiles = words.BOARD_STARTER if board else words.STATION_STARTER
    offers = ("food", "play") if board else ("food",)
    choice = ("play", "outside") if board else ("food", "calm")
    pet = cli.sim_animal(animal, offers, choice, tiles, seed)
    channel = (channels.SimBoard(tiles, pet) if board else channels.SimWatch(pet) if answer == "watch"
               else channels.SimStations(pet, species.sense_band_hz, seed=seed))
    plan = [("offer", w) for w in offers] + [("choice",) + choice, ("say", "hello"), ("rest",)]
    picker = conversation.HeadsetPicker(SimulatedStream(None, seed=seed), SSVEPDecoder(DecoderConfig()), 2,
                                        conversation.SimPilot(plan, seed=seed))
    lines = []
    settings = conversation.Settings(name="Rex", words=tiles, offers=offers, choice=choice, swap_tiles=swap)
    convo = conversation.Conversation(species, picker, channel, settings, out_dir=out,
                                      clock=conversation.VirtualClock(), seed=seed, simulated=True, echo=lines.append)
    convo.run(rounds)
    return convo, lines


def _states(convo):
    return {k: v["state"] for k, v in evidence.analyse(convo.rows)["signs"].items()}


def test_smart_animal_on_a_touch_screen_shows_all_four_signs():
    convo, lines = _sim(swap=True, rounds=2500)  # a short session honestly says "more needed" on sign 4
    assert _states(convo) == {"reacts": "yes", "chooses": "yes", "means_it": "yes", "initiates": "yes"}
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


def test_smart_turtle_in_watch_mode_shows_all_four_signs():
    convo, _ = _sim(TURTLE, "watch", rounds=1200)
    assert _states(convo) == {"reacts": "yes", "chooses": "yes", "means_it": "yes", "initiates": "yes"}


def test_watch_mode_never_shows_the_layout_before_the_person_reports():
    convo, lines = _sim(TURTLE, "watch", rounds=400)
    asked = [line for line in lines if "You: Which one" in line or "You: Do you want" in line]
    assert asked and not any("left" in line or "right" in line for line in asked)
    assert any("food on the" in line for line in lines if "Rex:" in line)  # revealed with the answer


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
    assert state["transcript"] == ["You: Hello"] and state["sounds"] == [{"n": 1, "word": "food", "side": "left"}]
    assert state["tiles"] == ["food", "play"] and state["words"]["food"]["label"] == "FOOD"
    status, kind, body = _open(base + "/sound/food.wav")
    assert status == 200 and kind == "audio/wav" and body[:4] == b"RIFF"
    pcm = np.frombuffer(body[44:], dtype=np.int16)
    assert np.abs(pcm).max() / 32767 <= MAX_AMPLITUDE + 1e-3     # the volume cap holds for the animal's speaker too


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
