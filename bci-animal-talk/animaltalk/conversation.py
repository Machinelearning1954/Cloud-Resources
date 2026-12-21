"""Conversation mode: you and the animal take turns, in a small set of shared words.

    You (headset)  --menus-->  a word's sound  -->  the animal hears it
    The animal     --board or stations-->  a word  -->  you read it in English

Either side can start. Everything is written to a transcript you can read
and to a log that the `evidence` command checks for signs that the exchange
is real and not just noise.
"""

import json
import os
import queue
import time
from dataclasses import dataclass

import numpy as np

from . import menu
from .words import GIVABLE, SAY_TEXT, WORD_BY_KEY, ask_text, gave_text


@dataclass
class Settings:
    name: str = "the animal"
    words: tuple = ()            # the animal's vocabulary (its tiles or station words)
    offers: tuple = ("food",)    # up to two things you can offer
    choice: tuple = ("food", "play")  # the two options in "which one?"
    window_s: float = 20.0       # how long to wait for an answer
    swap_tiles: bool = False     # touch-screen board: place the two options at random for "which one?"


# After these it is the animal's turn: the program waits to see whether it answers.
LISTEN_AFTER = ("hello", "food", "calm")


def label(word: str) -> str:
    return WORD_BY_KEY[word].label


def title_line(name: str, species) -> str:
    """The animal's name and its kind, once each: "Rex (Dog)", or just "Dog" when the name is the kind."""
    kind = species.name.split(" (")[0].strip()
    if name.strip().lower() == kind.lower():
        return kind
    return f"{name.strip()} ({kind})"


# ----------------------------------------------------------------- clocks

class RealClock:
    def now(self) -> float:
        return time.time()

    def advance(self, seconds: float) -> None:
        pass


class VirtualClock:
    """Pretend time for simulations, so an hour of conversation runs in seconds."""

    def __init__(self, start: float = 0.0):
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


# --------------------------------------------------------------- speakers

class NullSpeaker:
    """Plays nothing, remembers what would have been played (simulations and tests)."""

    def __init__(self):
        self.played = []

    def play(self, word: str, side: str) -> float:
        self.played.append((word, side))
        return 0.0


class LocalSpeaker:
    """Plays through this computer's sound card. Left and right outputs go to the two stations."""

    def __init__(self, sounds: dict, max_volume: float):
        self.sounds, self.max_volume = sounds, max_volume

    def play(self, word: str, side: str) -> float:
        from . import audio_io
        from .words import to_side

        wave, rate = self.sounds[word]
        audio_io.play(to_side(wave, side), rate, self.max_volume)
        return 0.0  # already waited: playback blocks until the sound ends


class PageSpeaker:
    """Asks the animal's web page (the tablet by the animal) to play the sound."""

    def __init__(self, hub, sounds: dict):
        self.hub, self.sounds = hub, sounds

    def play(self, word: str, side: str) -> float:
        wave, rate = self.sounds[word]
        self.hub.sound(word, side)
        seconds = len(wave) / rate + 0.6  # the page checks for new sounds a few times a second
        time.sleep(seconds)
        return 0.0


# ---------------------------------------------------------------- pickers

class HeadsetPicker:
    """Reads one stretch of brain signal and says which box you are looking at.

    A box only counts once the same answer comes up `confirm` readings in a
    row, so a stray glance never sends a word to the animal."""

    def __init__(self, stream, decoder, confirm: int = 2, pilot=None):
        self.stream, self.decoder, self.confirm, self.pilot = stream, decoder, confirm, pilot
        self.last, self.streak = None, 0
        self.hint = ""

    def reset(self) -> None:
        self.last, self.streak = None, 0

    def pick(self, convo) -> tuple:
        cfg = self.decoder.cfg
        if self.pilot is not None:
            want = self.pilot.look(convo)
            self.stream.target_freq = None if want is None else cfg.freqs[want]
        d = self.decoder.decide(self.stream.read(cfg.window_s))
        if d.index is None:
            self.reset()
            self.hint = "Look steadily at one box."
            return None, cfg.window_s
        self.streak = self.streak + 1 if d.index == self.last else 1
        self.last = d.index
        if self.streak < self.confirm:
            self.hint = f"Box {d.index + 1}? Keep looking to confirm."
            return None, cfg.window_s
        self.reset()
        self.hint = ""
        return d.index, cfg.window_s


class ClickPicker:
    """Practice mode: click or tap the boxes instead of wearing the headset."""

    def __init__(self, tick_s: float = 1.0):
        self.clicks = queue.Queue()
        self.tick_s = tick_s
        self.hint = "Practice mode: click a box (no headset)."

    def reset(self) -> None:
        while not self.clicks.empty():
            self.clicks.get_nowait()

    def click(self, index: int) -> bool:
        if index not in range(menu.N_BOXES):
            return False
        self.clicks.put(index)
        return True

    def pick(self, convo) -> tuple:
        start = time.monotonic()
        try:
            index = self.clicks.get(timeout=self.tick_s)
        except queue.Empty:
            index = None
        return index, time.monotonic() - start


class SimPilot:
    """A pretend person for demos and tests. It works through a list of things
    to do, replies when the animal speaks first, and reports honestly whether
    the (simulated) animal took what it asked for."""

    def __init__(self, plan: list, rest_windows: int = 6, grant: float = 0.85, seed=None):
        self.plan, self.i = list(plan), 0
        self.rest_windows, self.resting = rest_windows, 0
        self.grant = grant
        self.rng = np.random.default_rng(seed)
        self._reply_choice = self._took = None

    def look(self, convo) -> int | None:
        current = convo.nav.current
        actions = [i.action for i in current.items]
        if any(a and a[0] == "followup" for a in actions):
            if self._took is None:  # decide once, then hold the gaze until it is confirmed
                self._took = ("followup", convo.last_meant_took())
            return actions.index(self._took)
        self._took = None
        if any(a and a[0] == "judge" for a in actions):  # watch mode: report what the animal did
            return actions.index(("judge", convo.channel.seen))
        if getattr(convo.channel, "came", 0) and convo.mode == "menu":
            path = menu.find_path(convo.nav.root, ("came",))
            if path and len(convo.nav.stack) <= len(path):
                return path[len(convo.nav.stack) - 1]
        if any(a and a[0] in ("grant", "deny") for a in actions):
            if self._reply_choice is None:
                self._reply_choice = 0 if self.rng.random() < self.grant else 1
            return self._reply_choice
        self._reply_choice = None
        if convo.mode == "reply":  # the animal said hello or came over: ask it which one
            return next(i for i, a in enumerate(actions) if a and a[0] == "choice")
        goal = self.plan[self.i % len(self.plan)]
        if goal == ("rest",):
            self.resting += 1
            if self.resting >= self.rest_windows:
                self.resting, self.i = 0, self.i + 1
            return None
        path = menu.find_path(convo.nav.root, goal)
        depth = len(convo.nav.stack) - 1
        if path is None or depth >= len(path):
            self.i += 1
            return None
        return path[depth]

    def acted(self, action: tuple) -> None:
        if self.plan and action == self.plan[self.i % len(self.plan)]:
            self.i += 1


# ----------------------------------------------------------------- engine

VOID = object()  # watch mode: the person could not tell what the animal did, so the round does not count


class Conversation:
    def __init__(self, species, picker, channel, settings: Settings, speaker=None, out_dir: str | None = None,
                 hub=None, clock=None, seed=None, simulated: bool = False, echo=print):
        self.species, self.picker, self.channel, self.s = species, picker, channel, settings
        self.speaker = speaker or NullSpeaker()
        self.hub, self.clock = hub, clock or RealClock()
        self.rng = np.random.default_rng(seed)
        self.echo = echo
        self.simulated = simulated
        self.watch = channel.kind == "watch"
        self.sided = channel.kind in ("watch", "stations")  # words are placed on the left or the right
        self.place = "station" if channel.kind == "stations" else "side"
        self.root = menu.build_root(settings.offers, settings.choice, settings.name, watch=self.watch)
        self.nav = menu.Navigator(self.root)
        self.mode = "menu"       # "menu", "reply" (answering the animal), "followup" or "judge"
        self.context = None      # the animal's word we are replying to
        self.pending = None      # {"ref", "word", "thread"} waiting for "did it take it?"
        self.waiting = []        # unprompted words that arrived while a follow-up was pending
        self.rows = []           # everything logged this session
        self._n = 0
        self._blocks = {}
        self._last_meant = True
        self._log = self._text = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            self._log = open(os.path.join(out_dir, "conversation.jsonl"), "a")
            self._text = open(os.path.join(out_dir, "conversation.txt"), "a")
        self.session_id = f"{int(self.clock.now() * 1000):x}-{int(self.rng.integers(1 << 30)):x}"
        self._write({"type": "session", "answer": channel.kind, "words": list(settings.words),
                     "simulated": simulated, "window_s": settings.window_s})
        self._line(f"--- Conversation with {title_line(settings.name, species)} ---", stamp=False)
        self._show()

    # ---- bookkeeping

    def _id(self) -> str:
        self._n += 1
        return f"{self.session_id}:{self._n}"

    def _write(self, row: dict) -> dict:
        row = {"time": round(self.clock.now(), 3), "species": self.species.key, "name": self.s.name, **row}
        self.rows.append(row)
        if self._log:
            self._log.write(json.dumps(row) + "\n")
            self._log.flush()
        return row

    def _line(self, text: str, stamp: bool = True) -> None:
        if stamp:
            t = self.clock.now()
            when = time.strftime("%H:%M:%S", time.localtime(t) if isinstance(self.clock, RealClock) else time.gmtime(t))
            text = f"[{when}] {text}"
        if self.echo:
            self.echo(text)
        if self._text:
            self._text.write(text + "\n")
            self._text.flush()
        if self.hub:
            self.hub.line(text)

    def _show(self, waiting: str = "", question: dict | None = None) -> None:
        if self.hub:
            self.hub.update(title=self.nav.current.title, labels=self.nav.labels(),
                            hint=getattr(self.picker, "hint", ""), waiting=waiting, question=question)

    def _balanced_side(self, key) -> str:
        """Left or right: equal numbers of each in every block of four, in random order within the block.

        This keeps the two sides equally used. It does NOT make the order unpredictable: within a block the
        last side is fixed by the first three, and the transcript shows which side each question used."""
        block = self._blocks.setdefault(key, [])
        if not block:
            block.extend(["left", "right", "left", "right"])
            self.rng.shuffle(block)
        return block.pop()

    def _flush_idle(self, force: bool = False) -> None:
        if not force and self.channel.idle_seconds < 60:
            return
        seconds, events = self.channel.take_idle()
        if seconds > 0:
            self._write({"type": "idle", "seconds": round(seconds, 2), "events": events})

    def last_meant_took(self) -> bool | None:
        """Simulation only: did the pretend animal take the thing? (A real person answers this themselves.)"""
        animal = getattr(self.channel, "animal", None)
        return None if animal is None else animal.took(self._last_meant)

    def _play(self, word: str, side: str = "both") -> None:
        self.speaker.play(word, side)
        self.channel.after_sound()

    # ---- one step of the loop

    def step(self) -> None:
        index, elapsed = self.picker.pick(self)
        self.clock.advance(elapsed)

        heard = self.channel.poll(elapsed)
        self._flush_idle()
        self._mic_check()
        if heard:
            if index is not None:  # the box was for the menu that has just changed: say so, do not drop it silently
                self._line("(Your box press was not sent, because the animal spoke at the same moment. "
                           "Look at the box again.)")
            for ans in heard:
                self._animal_spoke(ans)
            self.picker.reset()
            self._show()
            return  # whatever you were looking at was for the old menu

        if index is None:
            self._show()
            return
        action = self.nav.select(index)
        if action is None:
            self._show()
            return
        self._do(action)
        pilot = getattr(self.picker, "pilot", None)
        if pilot is not None:
            pilot.acted(action)
        if self.mode == "menu" and self.waiting:  # one reply at a time, in the order the animal spoke
            self._reply_to(self.waiting.pop(0))
        self._show()

    def run(self, rounds: int = 0) -> None:
        """rounds = 0 means keep going until Ctrl+C."""
        n = 0
        try:
            while rounds <= 0 or n < rounds:
                self.step()
                n += 1
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        if self._log is None and self._text is None and self.rows and self.rows[-1].get("type") == "end":
            return
        self._flush_idle(force=True)
        self._write({"type": "end"})
        self._line("--- End of conversation ---", stamp=False)
        for f in (self._log, self._text):
            if f:
                f.close()
        self._log = self._text = None

    # ---- the animal speaks first

    def _said(self, word) -> str:
        """How a transcript line names what the animal did: its word, or 'came over' for a visit."""
        return "came over" if word is None else label(word)

    def _log_unprompted(self, ans) -> dict:
        """Log something the animal did on its own. A word is logged as a word. A visit (watch or stations,
        where the animal cannot press anything) has no word, so it is logged as a visit and never as a word."""
        if ans.word is None:
            row = self._write({"type": "came", "id": self._id(), "side": ans.side})
            self._line(f"{self.s.name}: {ans.how}")   # e.g. "came over on its own; you reported it"
        else:
            row = self._write({"type": "initiated", "id": self._id(), "word": ans.word, "side": ans.side})
            self._line(f"{self.s.name}: {label(ans.word)}  ({ans.how})")
        return row

    def _animal_spoke(self, ans) -> None:
        row = self._log_unprompted(ans)
        self._last_meant = ans.meant
        if self.mode == "followup":
            self.waiting.append(row)  # finish recording the follow-up first; this one gets its reply after
        else:
            self._reply_to(row)

    def _reply_to(self, row: dict) -> None:
        self.context = row
        self.mode = "reply"
        offer = self.s.offers[0] if self.s.offers else None
        self.nav.show(menu.reply_menu(row.get("word"), self.s.choice, self.s.name, offer))  # no word: a visit

    # ---- you speak

    def _do(self, action: tuple) -> None:
        kind = action[0]
        thread = self.context["id"] if self.mode == "reply" and self.context else None
        was_followup = self.mode == "followup"
        self.mode = "menu"
        if kind == "say":
            self._say(action[1], thread, listen=action[1] in LISTEN_AFTER)
        elif kind == "offer":
            self._offer(action[1], thread)
        elif kind == "choice":
            self._choice(action[1], action[2], thread)
        elif kind == "grant":
            self._say("yes", thread)
            self._ask_followup(thread, action[1], thread)
        elif kind == "deny":
            self._say("no", thread)
        elif kind == "came":
            from .channels import Answer

            self._animal_spoke(Answer(how="came over on its own; you reported it", meant=self.channel.take_came()))
        elif kind == "followup" and was_followup and self.pending:
            took, p = action[1], self.pending
            self._write({"type": "followup", "ref": p["ref"], "thread": p["thread"], "word": p["word"], "took": took})
            did, yes, no = gave_text(p["word"], self.s.name)
            self._line(f"({did} " + {True: f"{self.s.name} {yes}.)", False: f"{self.s.name} {no}.)",
                                      None: "Not recorded.)"}[took])
            self.pending = None
        elif kind == "ignore":
            self._line("(You sent nothing.)")
        if self.mode != "followup":
            self.pending = None

    def _ask_followup(self, ref: str, word: str, thread) -> None:
        if word not in GIVABLE:
            return
        self.pending = {"ref": ref, "word": word, "thread": thread}
        self.mode = "followup"
        self.nav.show(menu.followup_menu(word, self.s.name))

    def _drain(self) -> None:
        """Words the animal used just before a question are logged, not mistaken for the answer."""
        for ans in self.channel.poll(0.0):
            self._log_unprompted(ans)

    def _judge(self, question: dict, shown: dict | None):
        """Watch mode: the person reports where the animal went, with the headset.

        They are not told which word is on which side until they have reported."""
        from .channels import Answer

        self.channel.observe(question)
        self.nav.show(menu.judge_menu(self.s.name))
        self.mode = "judge"
        self.picker.reset()
        # Slow animals (a tortoise, a basking lizard) need time, so there is no hurry to report.
        waited, limit = 0.0, max(10 * self.s.window_s, 600.0)
        action = None
        while waited < limit:
            self._show(question=shown)
            index, elapsed = self.picker.pick(self)
            self.clock.advance(elapsed)
            waited += elapsed
            if index is not None:
                action = self.nav.current.items[index].action
                break
        self.nav.home()
        self.mode = "menu"
        if action is None or action[1] == "void":
            return VOID
        if action[1] is None:
            return None
        return Answer(side=action[1], latency=waited, how=f"went to the {action[1]} side",
                      meant=getattr(self.channel, "seen_meant", True))

    def _shown(self, question: dict) -> dict | None:
        """What the animal's screen shows for this question: the words, each in its place."""
        if question.get("sides") and (self.watch or self.s.swap_tiles):
            return {"sides": question["sides"]}
        if question.get("side") and self.watch:
            other = "right" if question["side"] == "left" else "left"
            return {"sides": {question["side"]: question["word"], other: None}}
        return None

    def _ask(self, question: dict, text: str, sounds: list):
        """Show the words, say them, then give the animal its turn."""
        turn = "" if self.watch else f"{self.s.name}'s turn (up to {self.s.window_s:g} s). You said: {text}"
        self._show(waiting=turn, question=self._shown(question))  # the animal sees the words as they are said
        for word, side in sounds:
            self._play(word, side)
        return self._wait(question, text)

    def _wait(self, question: dict, text: str):
        """Give the animal its turn. Returns an Answer, None (no answer) or VOID (does not count)."""
        shown = self._shown(question)
        if self.watch:
            ans = self._judge(question, shown)
        else:
            self._show(waiting=f"{self.s.name}'s turn (up to {self.s.window_s:g} s). You said: {text}", question=shown)
            ans = self.channel.wait(self.s.window_s, question)
            self.clock.advance(ans.latency if ans else self.s.window_s)
        self._log_early(question)
        self._mic_check()
        self.picker.reset()
        return ans

    def _log_early(self, question: dict) -> None:
        """A press made while the question was still being asked is too early: logged, never an answer."""
        for word in self.channel.take_early():
            self._write({"type": "early", "q": question.get("id"), "word": word})
            self._line(f"(Pressed {label(word)} while the question was still being asked. "
                       "Too early, so it does not count.)")

    def _mic_check(self) -> None:
        problem = self.channel.take_problem()
        if problem:
            self._line(f"({problem})")

    def _nothing(self, qid: str, ans, kind: str = "no_answer") -> bool:
        """Log 'no answer' or 'does not count'. True if there was no usable answer."""
        if ans is VOID:
            self._write({"type": "void", "q": qid})
            self._line("(You could not tell what happened, so this one does not count.)")
            return True
        if ans is None:
            self._write({"type": kind, "q": qid})
            if kind == "no_answer":
                self._line(f"{self.s.name}: ...  (no answer)")
            return True
        return False

    def _after(self, ans) -> str:
        return ans.how if self.watch else f"{ans.how} after {ans.latency:.0f} s"

    def _say(self, word: str, thread=None, listen: bool = False) -> None:
        text = SAY_TEXT.get(word, label(word).capitalize() + ".")
        sid = self._id()
        if listen:
            self._flush_idle(force=True)
            self._drain()
        self._line(f"You: {text}")
        row = {"type": "say", "id": sid, "word": word, "thread": thread}
        if not listen:
            self._play(word)
            self._write(row)
            return
        # You said something that is not a question. It is now the animal's turn. What it does
        # here also shows how often it does something after ANY sound, which is what its
        # answers to real questions are compared against. In watch and stations modes an offer is played
        # on one side only, so the greeting is played on one side too (balanced), and the two are comparable.
        side = self._balanced_side(("say", word)) if self.sided else None
        self._write({**row, "window_s": self.s.window_s, "side": side})
        ans = self._ask({"type": "say", "id": sid, "word": word, "side": side}, text, [(word, side or "both")])
        if self._nothing(sid, ans, "no_reply"):
            return
        self._last_meant = ans.meant
        reply = self._write({"type": "reply", "id": self._id(), "q": sid, "word": ans.word,
                             "side": ans.side, "latency_s": round(ans.latency, 2)})
        self._line(f"{self.s.name}: {self._said(reply['word'])}  ({self._after(ans)})")
        self._reply_to(reply)

    def _offer(self, word: str, thread=None) -> None:
        self._flush_idle(force=True)
        self._drain()
        side = self._balanced_side(("offer", word)) if self.sided else None
        qid = self._id()
        text = ask_text(word)
        # In watch mode the side is never printed, so the transcript cannot tell you where the word was.
        self._line(f"You: {text}" + (f"  (played at the {side} {self.place})" if side and not self.watch else ""))
        self._write({"type": "offer", "id": qid, "word": word, "side": side, "window_s": self.s.window_s,
                     "thread": thread})
        ans = self._ask({"type": "offer", "id": qid, "word": word, "side": side}, text, [(word, side or "both")])
        if self._nothing(qid, ans):
            return
        if self.sided:
            said = "yes" if ans.side == side else None
        else:
            said = "yes" if ans.word in ("yes", word) else ans.word
        self._last_meant = ans.meant
        # On a board, pressing the offered word itself still moves on to "did it take it?", but the log keeps
        # the raw press ("pressed"), because the evidence checks count only a YES tile as a yes.
        self._write({"type": "answer", "q": qid, "word": said, "side": ans.side, "pressed": ans.word,
                     "latency_s": round(ans.latency, 2)})
        if self.watch:
            # The watcher is not told where the word was: that would teach them the sides during the session.
            # The side stays in the log (the answer row), which the evidence checks read.
            self._line(f"{self.s.name}: {'took it' if said == 'yes' else 'did not take it'}  ({self._after(ans)})")
        elif said is None:
            self._line(f"{self.s.name} went to the other {self.place}: the word was on the {side}.  ({self._after(ans)})")
        elif self.sided:
            self._line(f"{self.s.name}: YES  ({self._after(ans)}, where the word was)")
        else:
            self._line(f"{self.s.name}: {label(ans.word)}  ({self._after(ans)})")
        if said == "yes":
            self._ask_followup(qid, word, thread)

    def _choice(self, a: str, b: str, thread=None) -> None:
        self._flush_idle(force=True)
        self._drain()
        placed = self.sided or self.s.swap_tiles
        if placed:
            left = a if self._balanced_side(("choice",) + tuple(sorted((a, b)))) == "left" else b
        else:  # tiles stay where they are: note which is further left, so a habit for a spot can be told apart
            order = list(self.s.words)
            left = a if order.index(a) < order.index(b) else b
        sides = {"left": left, "right": b if left == a else a}
        qid = self._id()
        text = f"Which one: {label(a).lower()} or {label(b).lower()}?"
        layout = f"{label(sides['left']).lower()} on the left, {label(sides['right']).lower()} on the right"
        self._line(f"You: {text}" + (f"  ({layout})" if placed and not self.watch else ""))
        self._write({"type": "choice", "id": qid, "options": [a, b], "sides": sides, "window_s": self.s.window_s,
                     "placed": placed, "thread": thread})
        ans = self._ask({"type": "choice", "id": qid, "options": (a, b), "sides": sides}, text,
                        [(sides[side], side if self.sided else "both") for side in ("left", "right")])
        if self._nothing(qid, ans):
            return
        word = sides[ans.side] if self.sided else ans.word
        side = ans.side or next((s for s, w in sides.items() if w == word), None)
        self._last_meant = ans.meant
        self._write({"type": "answer", "q": qid, "word": word, "side": side, "latency_s": round(ans.latency, 2)})
        if self.watch:  # say only where the animal went; the word and its side stay in the log, not on screen
            self._line(f"{self.s.name}: {self._after(ans)}")
        else:
            self._line(f"{self.s.name}: {label(word)}  ({self._after(ans)})")
        if word in (a, b):
            self._ask_followup(qid, word, thread)
