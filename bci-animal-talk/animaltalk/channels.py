"""How the animal talks back: answer channels.

An animal needs something it can do on purpose that can be read reliably.
Three real channels are supported, plus simulated animals for trying things out:

  board     Buttons or a touch screen. Each tile is a word. Suits animals that
            can press things: dogs, cats, pigs, parrots, horses, primates, and
            tortoises that have learned to touch a screen.
  watch     A screen by the animal shows a word's picture on the left or the
            right (and plays its sound on that side). The animal answers by
            going to a side, and YOU report which side with the headset,
            without being told which word was where. Suits animals that
            cannot press: turtles, fish, frogs, lizards, an ant colony.
  stations  Experimental. Like `watch`, but two microphones (or vibration
            sensors) on a stereo sound card detect which side the animal went
            to, so nobody has to watch.

Every channel does two jobs:
  wait(seconds, question)  after a question, wait for the animal's answer
  poll(elapsed)            between questions, notice the animal speaking first
"""

import queue
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt

SIDES = ("left", "right")


@dataclass
class Answer:
    word: str | None = None    # board: the word on the tile that was pressed
    side: str | None = None    # stations: which station the animal went to
    latency: float = 0.0       # seconds after the question (0 for unprompted)
    how: str = ""              # plain-English description for the transcript
    meant: bool = True         # simulated animals only: whether it did this on purpose


class AnswerChannel:
    kind = "none"

    def __init__(self):
        self.idle_seconds = 0.0
        self.idle_events = 0

    def wait(self, seconds: float, question: dict) -> Answer | None:
        raise NotImplementedError

    def poll(self, elapsed: float) -> list:
        raise NotImplementedError

    def after_sound(self) -> None:
        """Called after the computer plays a sound, so the channel can ignore its own echo."""

    def take_idle(self) -> tuple:
        """(seconds listened, events heard) since the last call: the 'turns up anyway' baseline."""
        out = (self.idle_seconds, self.idle_events)
        self.idle_seconds, self.idle_events = 0.0, 0
        return out


# ------------------------------------------------------------------ board

class BoardChannel(AnswerChannel):
    """Presses arrive from the animal board web page (touch) or wired buttons (keys)."""

    kind = "board"

    def __init__(self, words: tuple, clock=time.monotonic):
        super().__init__()
        self.order = tuple(words)   # left-to-right order of the tiles
        self.words = set(words)
        self._presses = queue.Queue()
        self._clock = clock

    def press(self, word: str) -> bool:
        """Called by the web server thread. Returns False for a word that is not on the board."""
        if word not in self.words:
            return False
        self._presses.put((word, self._clock()))
        return True

    def wait(self, seconds: float, question: dict) -> Answer | None:
        start = self._clock()
        try:
            word, at = self._presses.get(timeout=max(seconds, 0.0))
        except queue.Empty:
            return None
        return Answer(word=word, latency=max(at - start, 0.0), how="pressed the tile")

    def poll(self, elapsed: float) -> list:
        found = []
        while True:
            try:
                word, _ = self._presses.get_nowait()
            except queue.Empty:
                break
            if found and found[-1].word == word:
                continue  # the same tile hit again straight away is one word, not two
            found.append(Answer(word=word, how="pressed the tile on its own"))
        self.idle_seconds += elapsed
        self.idle_events += len(found)
        return found


# ------------------------------------------------------------------ watch

class WatchChannel(AnswerChannel):
    """The person watches the animal and reports where it went, using the headset.

    The program never tells the person which word is on which side until after
    they have reported, so they cannot steer the answer, even by accident."""

    kind = "watch"

    def observe(self, question: dict) -> None:
        """A real animal needs nothing here. Simulated animals act when this is called."""

    def wait(self, seconds: float, question: dict) -> Answer | None:
        raise RuntimeError("In watch mode the person reports the answer; the conversation engine asks them.")

    def poll(self, elapsed: float) -> list:
        return []

    def take_came(self) -> bool:
        return True


# --------------------------------------------------------------- stations

@lru_cache(maxsize=8)
def _band_filter(rate: int, lo: float, hi: float):
    lo = max(lo, 1.0)
    hi = min(hi, rate / 2 * 0.95)
    return butter(4, [lo / (rate / 2), hi / (rate / 2)], btype="band", output="sos")


def band_rms(audio: np.ndarray, rate: int, band: tuple) -> np.ndarray:
    """Loudness inside the species' band, one number per channel."""
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if x.shape[0] < x.shape[1]:
        x = x.T
    if len(x) < 32:
        return np.zeros(x.shape[1])
    y = sosfilt(_band_filter(int(rate), float(band[0]), float(band[1])), x, axis=0)
    skip = min(len(y) // 4, rate // 20)  # drop the filter's start-up transient
    return np.sqrt((y[skip:] ** 2).mean(axis=0))


class StationChannel(AnswerChannel):
    """Two stations on a stereo input: left channel = left station, right = right."""

    kind = "stations"

    def __init__(self, source, rate: int, band: tuple, ratio: float = 3.0, chunk_s: float = 1.0,
                 sustain: int = 2):
        super().__init__()
        self.source, self.rate, self.band = source, rate, band
        self.ratio, self.chunk_s, self.sustain = ratio, chunk_s, sustain
        self.floor = None
        self._armed = True  # False while the animal is still at a station from its last visit

    def calibrate(self, seconds: float = 5.0) -> None:
        """Measure the background level at each station. Do this while the animal is away from both."""
        self.floor = band_rms(self.source.next(seconds), self.rate, self.band) + 1e-9

    def after_sound(self) -> None:
        self.source.flush()

    def _side(self, chunk: np.ndarray) -> tuple:
        """(which station has clear activity in this chunk, if exactly one stands out; is everything quiet)."""
        if self.floor is None:
            raise RuntimeError("Call calibrate() before using the stations.")
        level = band_rms(chunk, self.rate, self.band) / self.floor
        best = int(np.argmax(level))
        other = 1 - best
        quiet = bool(level[best] < self.ratio)
        if not quiet and level[best] >= 1.5 * level[other]:
            return SIDES[best], quiet
        return None, quiet

    def _scan(self, seconds: float) -> tuple:
        """Listen for up to `seconds`. Returns (side or None, seconds listened).

        One visit counts once: after a visit is picked up, both stations must
        go quiet before another can count. So an animal that stays where it is
        does not "answer" the next question just by sitting there."""
        run_side, run, heard = None, 0, 0.0
        while heard < seconds - 1e-9:
            step = min(self.chunk_s, seconds - heard)
            side, quiet = self._side(self.source.next(step))
            heard += step
            if not self._armed:
                self._armed = quiet
                continue
            run = run + 1 if (side is not None and side == run_side) else (1 if side else 0)
            run_side = side
            if side and run >= self.sustain:
                self._armed = False
                return side, heard
        return None, heard

    def wait(self, seconds: float, question: dict) -> Answer | None:
        side, heard = self._scan(seconds)
        if side is None:
            return None
        return Answer(side=side, latency=heard, how=f"came to the {side} station")

    def poll(self, elapsed: float) -> list:
        side, _ = self._scan(elapsed)
        self.idle_seconds += elapsed
        if side is None:
            return []
        self.idle_events += 1
        return [Answer(side=side, how=f"came to the {side} station on its own")]


class LiveStationSource:
    """The real station microphones: a stereo input kept running in the background.

    Needs the optional `sounddevice` package and a sound card with a stereo
    (two-channel) input. NOT tested on real hardware yet."""

    def __init__(self, rate: int = 44100, keep_s: float = 60.0, device=None):
        import threading

        import sounddevice as sd

        self.rate = rate
        self._keep = int(keep_s * rate)
        self._chunks, self._have = [], 0
        self._lock = threading.Condition()
        self._stream = sd.InputStream(samplerate=rate, channels=2, dtype="float32", device=device,
                                      callback=self._on_audio)
        self._stream.start()

    def _on_audio(self, indata, frames, when, status) -> None:
        with self._lock:
            self._chunks.append(indata.copy())
            self._have += len(indata)
            while self._have - len(self._chunks[0]) >= self._keep:  # never grow without limit
                self._have -= len(self._chunks.pop(0))
            self._lock.notify_all()

    def next(self, seconds: float) -> np.ndarray:
        """The next `seconds` of sound that has not been looked at yet (waits for it if needed)."""
        n = int(round(seconds * self.rate))
        with self._lock:
            self._lock.wait_for(lambda: self._have >= n, timeout=seconds + 5.0)
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros((0, 2), dtype=np.float32)
            out, rest = audio[:n], audio[n:]
            self._chunks, self._have = ([rest] if len(rest) else []), len(rest)
        return out

    def flush(self) -> None:
        with self._lock:
            self._chunks, self._have = [], 0

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class SimStationSource:
    """Fake stereo station microphones with scheduled bursts of animal activity (for tests and demos)."""

    def __init__(self, rate: int = 8000, band: tuple = (50.0, 1000.0), seed=None):
        self.rate, self.band = rate, band
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.bursts = []  # (side index, start time, end time)

    def schedule(self, side: str, starts_in: float, duration: float) -> None:
        self.bursts.append((SIDES.index(side), self.t + starts_in, self.t + starts_in + duration))

    def next(self, seconds: float) -> np.ndarray:
        n = int(round(seconds * self.rate))
        t = self.t + np.arange(n) / self.rate
        audio = self.rng.normal(0, 0.01, (n, 2))
        tone = float(np.sqrt(max(self.band[0], 20.0) * min(self.band[1], self.rate / 2 * 0.9)))
        for side, start, end in self.bursts:
            on = (t >= start) & (t < end)
            audio[on, side] += 0.3 * np.sin(2 * np.pi * tone * t[on])
        self.t += seconds
        self.bursts = [b for b in self.bursts if b[2] > self.t]
        return audio

    def flush(self) -> None:
        pass


# ------------------------------------------------------- simulated animals

class SimAnimal:
    """A pretend animal with adjustable understanding, for demos and for testing the evidence checks.

    understands   chance that it really answers a question (otherwise it does what `habit` says)
    chatty        chance that it answers a plain greeting with a request of its own
    prefers       {(a, b): (favourite, probability)} for "which one?" questions
    wants         {word: probability it says yes when offered}
    habit         what it does when it does not understand: "left", "right", "random" or "nothing"
    initiates     unprompted requests per minute, drawn from `asks_for`
    takes         chance it takes what it asked for or chose
    wanders       unprompted, meaningless visits or presses per minute
    """

    def __init__(self, understands=0.9, prefers=None, wants=None, habit="nothing", initiates=0.3,
                 asks_for=("food",), takes=0.9, wanders=0.1, chatty=0.1, seed=None):
        self.understands, self.habit, self.chatty = understands, habit, chatty
        self.prefers = {tuple(sorted(k)): v for k, v in (prefers or {}).items()}
        self.wants = wants or {"food": 0.9}
        self.initiates, self.asks_for, self.takes, self.wanders = initiates, tuple(asks_for), takes, wanders
        self.rng = np.random.default_rng(seed)

    def respond(self, question: dict) -> dict | None:
        """Decide what to do after a question. Returns {'word'} or {'side'} or None (no answer)."""
        rng = self.rng
        if rng.random() < self.understands:
            if question["type"] == "say":  # a greeting is not a question; now and then it asks for something
                if self.asks_for and rng.random() < self.chatty:
                    return {"word": str(rng.choice(self.asks_for))}
                return None
            if question["type"] == "offer":
                return {"word": "yes"} if rng.random() < self.wants.get(question["word"], 0.3) else None
            a, b = question["options"]
            fav, p = self.prefers.get(tuple(sorted((a, b))), (a, 0.5))
            other = b if fav == a else a
            return {"word": fav if rng.random() < p else other}
        if self.habit == "nothing":
            return None
        side = self.habit if self.habit in SIDES else SIDES[int(rng.integers(2))]
        return {"side": side}

    def unprompted(self, elapsed: float) -> list:
        """Things it does on its own during `elapsed` seconds: [('request', word) | ('wander', None)]."""
        out = [("request", str(self.rng.choice(self.asks_for)))
               for _ in range(self.rng.poisson(self.initiates * elapsed / 60))] if self.asks_for else []
        out += [("wander", None) for _ in range(self.rng.poisson(self.wanders * elapsed / 60))]
        return out

    def took(self, meant_it: bool) -> bool:
        return bool(self.rng.random() < (self.takes if meant_it else 0.5))


class SimBoard(BoardChannel):
    """A simulated animal using a button board. No real time passes."""

    kind = "board"

    def __init__(self, words: tuple, animal: SimAnimal):
        super().__init__(words)
        self.animal = animal

    def wait(self, seconds: float, question: dict) -> Answer | None:
        act = self.animal.respond(question)
        latency = float(self.animal.rng.uniform(1.5, max(min(seconds, 8.0), 1.6)))
        if act is None:
            return None
        if "word" in act:
            word = act["word"]
            if word == "yes" and "yes" not in self.words:
                word = question["word"]  # no YES tile: it presses the offered word itself
            if word not in self.words:
                return None
        elif question.get("sides"):  # a habit, and the two tiles were placed for this question
            word = question["sides"][act["side"]]
        else:  # a habit: it presses whichever tile sits at that end of the board
            tiles = [w for w in self.order if w in question.get("options", self.order)]
            word = tiles[0] if act["side"] == "left" else tiles[-1]
        return Answer(word=word, latency=latency, how="pressed the tile", meant="word" in act)

    def poll(self, elapsed: float) -> list:
        found = []
        for kind, word in self.animal.unprompted(elapsed):
            if kind == "wander":
                word = str(self.animal.rng.choice(sorted(self.words)))
            if word in self.words:
                found.append(Answer(word=word, how="pressed the tile on its own", meant=kind == "request"))
        self.idle_seconds += elapsed
        self.idle_events += len(found)
        return found


class SimWatch(WatchChannel):
    """A simulated animal in watch mode. `seen` is what an honest observer would report."""

    def __init__(self, animal: SimAnimal):
        super().__init__()
        self.animal = animal
        self.seen, self.seen_meant = None, False
        self.came, self._came_meant = 0, False

    def observe(self, question: dict) -> None:
        act = self.animal.respond(question)
        self.seen_meant = act is not None and "word" in act
        if act is None:
            self.seen = None
        elif "side" in act:
            self.seen = act["side"]
        elif question["type"] == "say":
            self.seen = SIDES[int(self.animal.rng.integers(2))]
        elif question["type"] == "offer":
            self.seen = question["side"]
        else:
            self.seen = next(s for s, w in question["sides"].items() if w == act["word"])

    def poll(self, elapsed: float) -> list:
        for kind, _ in self.animal.unprompted(elapsed):
            self.came += 1
            self._came_meant = self._came_meant or kind == "request"
        return []

    def take_came(self) -> bool:
        meant, self.came, self._came_meant = self._came_meant, 0, False
        return meant


class SimStations(StationChannel):
    """A simulated animal at two stations. Its movements are turned into fake microphone
    signals and then detected by the real station code, so the detection is exercised too."""

    def __init__(self, animal: SimAnimal, band: tuple, seed=None):
        rate = 8000
        super().__init__(SimStationSource(rate, band, seed), rate, band)
        self.animal = animal
        self.calibrate(3.0)

    def wait(self, seconds: float, question: dict) -> Answer | None:
        act = self.animal.respond(question)
        if act is not None:
            if "side" in act:
                side = act["side"]
            elif question["type"] == "say":
                side = SIDES[int(self.animal.rng.integers(2))]
            elif question["type"] == "offer":
                side = question["side"]
            else:
                side = next(s for s, w in question["sides"].items() if w == act["word"])
            start = float(self.animal.rng.uniform(1.0, max(min(seconds - 4.0, 8.0), 1.1)))
            self.source.schedule(side, start, 4.0)
        found = super().wait(seconds, question)
        if found is not None:
            found.meant = act is not None and "word" in act
        return found

    def poll(self, elapsed: float) -> list:
        meant = False
        for kind, _ in self.animal.unprompted(elapsed):
            meant = meant or kind == "request"
            side = SIDES[int(self.animal.rng.integers(2))]
            self.source.schedule(side, 0.0, min(elapsed, 3.0))
        found = super().poll(elapsed)
        for f in found:
            f.meant = meant
        return found
