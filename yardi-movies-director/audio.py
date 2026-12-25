"""Audio for Yardi Movies Director: WAV writing, voiceovers and placeholder sound.

Voiceovers use Kokoro, a small open-weights text-to-speech model that runs on
an ordinary CPU. When Kokoro is not installed, a clearly flagged placeholder
tone track is written instead so the rest of the studio still works.
"""
from __future__ import annotations

import importlib.util
import math
import os
import random
import wave
from array import array
from typing import Callable

PLACEHOLDER_RATE = 22050
VOICE_RATE = 24000        # Kokoro's output sample rate
_voice_pipelines: dict = {}


def write_wav(path: str, pcm: bytes, rate: int, channels: int = 1) -> None:
    """Write 16-bit little-endian PCM to a WAV file."""
    with wave.open(path, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)


def write_tensor(path: str, samples, rate: int) -> None:
    """Write a float tensor/array shaped (channels, samples) or (samples,) in [-1, 1]."""
    import numpy as np

    data = samples.detach().float().cpu().numpy() if hasattr(samples, "detach") else np.asarray(samples, dtype="float32")
    if data.ndim == 1:
        data = data[None, :]
    pcm = (np.clip(data, -1.0, 1.0) * 32767).astype("<i2")
    write_wav(path, pcm.T.tobytes(), rate, channels=pcm.shape[0])   # .T interleaves the channels


def _tone(out: array, freq: float, seconds: float, volume: float, rate: int = PLACEHOLDER_RATE) -> None:
    n = int(seconds * rate)
    fade = max(1, int(0.02 * rate))
    for i in range(n):
        envelope = min(1.0, i / fade, (n - i) / fade) * math.exp(-2.5 * i / max(n, 1))
        out.append(int(32767 * volume * envelope * math.sin(2 * math.pi * freq * i / rate)))


def placeholder_music(path: str, seconds: float, seed: int) -> None:
    """A seeded pentatonic arpeggio. Stands in for a music model; it is not model output."""
    rng = random.Random(seed)
    root = 220.0 * 2 ** (rng.randrange(0, 7) / 12)
    scale = [0, 3, 5, 7, 10, 12, 15]
    beat = rng.choice([0.25, 0.3, 0.375])
    out = array("h")
    while len(out) < int(seconds * PLACEHOLDER_RATE):
        _tone(out, root * 2 ** (rng.choice(scale) / 12), beat, 0.35)
    del out[int(seconds * PLACEHOLDER_RATE):]
    write_wav(path, out.tobytes(), PLACEHOLDER_RATE)


def placeholder_voice(path: str, text: str, speed: float) -> list[dict]:
    """One short blip per word at roughly speaking pace. Not speech; a timing stand-in.

    Returns the words with the times their blips start and end, in seconds: [{"text", "start", "end"}].
    The take keeps them, so captions can be made from a voiceover's own words. A placeholder knows
    its times exactly, which lets that whole path be tried and tested with no voice model.
    """
    out, words = array("h"), []
    for word in text.split()[:400]:
        length = min(0.45, 0.12 + 0.035 * len(word)) / speed
        start = len(out) / PLACEHOLDER_RATE
        _tone(out, 150.0 + (sum(map(ord, word)) % 60), length, 0.4)
        words.append({"text": word, "start": round(start, 3), "end": round(len(out) / PLACEHOLDER_RATE, 3)})
        out.extend([0] * int(0.06 * PLACEHOLDER_RATE / speed))
    write_wav(path, out.tobytes(), PLACEHOLDER_RATE)
    return words


def voice_ready() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("kokoro", "torch", "numpy"))


def spoken_words(tokens, offset: float) -> list[dict] | None:
    """The words in one piece of Kokoro's output, with their times counted from the start of the take.

    Kokoro times each piece from zero, so `offset` is how much sound came before this piece. Its
    tokens include punctuation. A mark that follows a word with no space is joined to that word,
    so a caption can still end with its sentence, and any other mark is left out.
    Returns None when the tokens are missing or a word has no usable time: a take then has no word
    times at all, which is better than captions with words missing.

    This follows the token fields of kokoro's pipeline (text, whitespace, start_ts, end_ts) as
    read from its source. It could not be run against Kokoro here, because the model and its
    weights are not installed, so every field is read with getattr and checked before it is used.
    The tests run it on stand-in tokens.
    """
    if tokens is None:
        return None
    words, spaced = [], True                  # spaced: whether a space came before this token
    for token in tokens:
        text = str(getattr(token, "text", "") or "").strip()
        follows, spaced = not spaced, bool(getattr(token, "whitespace", " "))
        if not text:
            continue
        if not any(ch.isalnum() for ch in text):
            if words and follows:
                words[-1]["text"] += text
            continue
        start, end = getattr(token, "start_ts", None), getattr(token, "end_ts", None)
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            return None
        start, end = offset + float(start), offset + float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or end < start or (words and start < words[-1]["start"]):
            return None
        words.append({"text": text, "start": round(start, 3), "end": round(end, 3)})
    return words


def speak(path: str, text: str, voice: str, speed: float, progress: Callable[[float], None]) -> list[dict]:
    """Synthesize `text` with Kokoro. The first letter of a voice id is its language code.

    Returns the spoken words with their times, as placeholder_voice() does, or [] when this
    version of Kokoro does not give them. That part has not been run here: see spoken_words().
    """
    import numpy as np
    from kokoro import KPipeline

    lang = voice[0]
    pipeline = _voice_pipelines.get(lang)
    if pipeline is None:
        pipeline = _voice_pipelines[lang] = KPipeline(lang_code=lang)
    chunks, words, timed = [], [], True
    spoken = 0                                # samples written so far: where the next piece starts
    paragraphs = max(1, text.count("\n") + 1)
    for i, result in enumerate(pipeline(text, voice=voice, speed=speed)):
        if result.audio is not None:
            samples = result.audio.detach().float().cpu().numpy()
            found = spoken_words(getattr(result, "tokens", None), spoken / VOICE_RATE) if timed else None
            timed = found is not None
            words += found or []
            chunks.append(samples)
            spoken += samples.shape[-1]
        progress(min(0.95, (i + 1) / (paragraphs + 1)))
    if not chunks:
        raise RuntimeError("The voice model produced no audio for this script.")
    write_tensor(path, np.concatenate(chunks), VOICE_RATE)
    return words if timed else []


def voiceover(req: dict, out_dir: str, stem: str, progress: Callable[[float], None]) -> dict:
    """A voice take. It carries "words", each word's time in the take, when the voice gave them."""
    name = stem + ".wav"
    path = os.path.join(out_dir, name)
    if voice_ready():
        words = speak(path, req["prompt"], req["voice"], req["speed"], progress)
        made = {"file": name, "media": "audio", "placeholder": False}
    else:
        words = placeholder_voice(path, req["prompt"], req["speed"])
        made = {"file": name, "media": "audio", "placeholder": True}
    if words:
        made["words"] = words
    return made


def wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as f:
        return f.getnframes() / float(f.getframerate())


# ---------- Beat maker ----------
# A sixteen-step drum and bass sequencer, synthesised here. The output is the real result of
# this tool, not a stand-in for a model, so takes it makes are not flagged as placeholders.
# Each style: name, default tempo, swing (how late the off-beat sixteenths land, 0 to 0.3),
# then one sixteen-step row per voice ("x" = hit, "X" = accented hit) and the bass steps.
BEAT_STYLES = {
    "boom-bap":  ("Boom bap", 90, 0.18, "x.....x...x.....", "....X.......X...", "x.x.x.x.x.x.x.x.", "x.....x...x....."),
    "trap":      ("Trap", 140, 0.0,     "x.....x...x.....", "........X.......", "x.x.xxx.x.x.xxxx", "x.....x...x....."),
    "one-drop":  ("Reggae one-drop", 75, 0.12, "........X.......", "........X.......", "..x...x...x...x.", "x..x....x..x...."),
    "dancehall": ("Dancehall", 96, 0.0, "x...x...x...x...", "...x..X....x..X.", "x.x.x.x.x.x.x.x.", "x..x..x.x..x..x."),
    "house":     ("House", 124, 0.0,    "X...X...X...X...", "....X.......X...", "..x...x...x...x.", "x.x...x.x.x...x."),
    # Smooth, melodic hip hop: a bell melody over long 808 bass, a clap on the third beat and rolling hats.
    # The last row is the melody. Only this style has one.
    "smooth-melodic": ("Smooth melodic", 84, 0.08, "x......x..x.....", "........X.......", "x.x.x.xxx.x.x.xx", "x.........x.....",
                       "x..x..x...x.x..."),
    # More well-known production sounds, each by its general traits. After the melody row comes how
    # long each bass note rings, in sixteenths (7.5 is a long 808; under 2 is a short plucked bass).
    "dark-trap":  ("Dark trap", 140, 0.0, "x.........x..x..", "........X.......", "x.xxx.x.x.xxxxx.", "x.........x..x..",
                   "x.....x...x.....", 7.5),
    "drill":      ("Drill", 142, 0.0,     "x.....x....x....", "........X.....x.", "x..x..x.x..x..x.", "x.....x....x..x.",
                   "x...x.....x.x...", 5.0),
    "g-funk":     ("G-funk", 92, 0.1,     "x..x......x.x...", "....X.......X...", "x.x.x.x.x.x.x.x.", "x..x..x...x.x.x.",
                   "x.......x.x.....", 1.6),
    "bounce":     ("Bounce", 100, 0.0,    "x..x...x..x.....", "....X..x....X...", "x.xx.x.xx.xx.x.x", "x..x...x..x...x.",
                   "................", 1.4),
    "afrobeats":  ("Afrobeats", 104, 0.06, "x.....x...x.....", "...x..X...x...X.", "x.xx.xx.x.xx.xx.", "x..x....x.x..x..",
                   "x..x..x.....x.x.", 1.8),
    "lo-fi":      ("Lo-fi", 78, 0.22,     "x.....x.x.......", "....X.......X...", "x.x.x.x.x.x.x.x.", "x.......x.....x.",
                   "x...x.x.....x...", 3.0),
}
BEAT_RATE = 22050


def _hit(mix: list, at: int, samples: list) -> None:
    for i, value in enumerate(samples[: max(0, len(mix) - at)]):
        mix[at + i] += value


def _kick(level: float) -> list:
    out, phase = [], 0.0
    for i in range(int(0.28 * BEAT_RATE)):
        t = i / BEAT_RATE
        phase += 2 * math.pi * (45 + 110 * math.exp(-t * 28)) / BEAT_RATE     # pitch drops from 155 to 45 Hz
        out.append(level * math.exp(-t * 11) * math.sin(phase))
    return out


def _snare(level: float, rng: random.Random) -> list:
    return [level * (0.75 * math.exp(-i / BEAT_RATE * 22) * rng.uniform(-1, 1)
                     + 0.35 * math.exp(-i / BEAT_RATE * 30) * math.sin(2 * math.pi * 190 * i / BEAT_RATE))
            for i in range(int(0.2 * BEAT_RATE))]


def _hat(level: float, rng: random.Random) -> list:
    out, last = [], 0.0
    for i in range(int(0.05 * BEAT_RATE)):
        noise = rng.uniform(-1, 1)
        out.append(level * math.exp(-i / BEAT_RATE * 90) * (noise - last))      # the difference keeps only the highs
        last = noise
    return out


def _bass(level: float, freq: float, seconds: float) -> list:
    n = int(seconds * BEAT_RATE)
    return [level * min(1.0, i / 80, (n - i) / 400) * math.sin(2 * math.pi * freq * i / BEAT_RATE) for i in range(n)]


def _bell(level: float, freq: float, seconds: float) -> list:
    """A soft bell: the note, plus quieter overtones that die away faster."""
    out = []
    for i in range(int(seconds * BEAT_RATE)):
        t = i / BEAT_RATE
        tone = math.sin(2 * math.pi * freq * t) + 0.4 * math.exp(-t * 6) * math.sin(2 * math.pi * freq * 2.01 * t) \
            + 0.2 * math.exp(-t * 10) * math.sin(2 * math.pi * freq * 3.99 * t)
        out.append(level * min(1.0, i / 40) * math.exp(-t * 3.5) * tone)
    return out


def _clap(level: float, rng: random.Random) -> list:
    """Three quick bursts of noise and a short tail, the way several hands land slightly apart."""
    out = [0.0] * int(0.18 * BEAT_RATE)
    for start in (0.0, 0.011, 0.022):
        first = int(start * BEAT_RATE)
        for i in range(first, len(out)):
            out[i] += level * 0.5 * math.exp(-(i - first) / BEAT_RATE * 45) * rng.uniform(-1, 1)
    return out


def _open_hat(level: float, rng: random.Random) -> list:
    out, last = [], 0.0
    for i in range(int(0.3 * BEAT_RATE)):
        noise = rng.uniform(-1, 1)
        out.append(level * math.exp(-i / BEAT_RATE * 12) * (noise - last))       # a hi-hat left to ring
        last = noise
    return out


BEAT_VOICES = ("kick", "snare", "clap", "hat", "open", "bass", "melody")


def style_rows(style: str) -> dict:
    """A style's pattern as one sixteen-step row per voice. Clap and open hat start empty."""
    _, _, _, kick, snare, hat, bass, *extra = BEAT_STYLES[style]
    empty = "." * 16
    return {"kick": kick, "snare": snare, "clap": empty, "hat": hat, "open": empty, "bass": bass,
            "melody": extra[0] if extra else empty}


def read_pattern(pattern) -> dict | None:
    """A pattern sent by the grid: sixteen steps of "x", "X" or "." for each known voice. None if malformed."""
    if not isinstance(pattern, dict):
        return None
    rows = {}
    for voice in BEAT_VOICES:
        row = pattern.get(voice, "." * 16)
        if not (isinstance(row, str) and len(row) == 16 and set(row) <= set("xX.")):
            return None
        rows[voice] = row
    return rows


def make_beat(path: str, style: str, bpm: float, bars: int, seed: int, rows: dict | None = None) -> float:
    """Write a beat in one of BEAT_STYLES, or with the given rows on that style's feel. Returns its length."""
    _, _, swing, *_rest = BEAT_STYLES[style]
    extra = BEAT_STYLES[style][7:]
    rows = rows or style_rows(style)
    kick_row, snare_row, hat_row, bass_row, melody_row = (rows[v] for v in ("kick", "snare", "hat", "bass", "melody"))
    rng = random.Random(seed)
    step = 60.0 / bpm / 4                                   # one sixteenth note
    total = int(bars * 16 * step * BEAT_RATE)
    mix = [0.0] * total
    root = 41.2 * 2 ** (rng.randrange(0, 8) / 12)           # a low E up to B
    riff = [0, 0, 3, 0, 5, 0, 7, 3]                          # minor-key bass movement, one note per bass hit
    played = 0
    # The melody: a two-bar phrase from the minor pentatonic scale, chosen by the seed and then repeated,
    # so it sounds like a tune and not like random notes.
    scale = [0, 3, 5, 7, 10, 12, 15]
    phrase = [rng.choice(scale) for _ in range(2 * max(1, sum(c != "." for c in melody_row)))]
    sung = 0
    bass_steps = extra[1] if len(extra) > 1 else (7.5 if extra else 1.8)   # a long 808, or a short plucked bass
    for bar in range(bars):
        for i in range(16):
            late = swing * step if i % 2 else 0.0           # swing pushes the off-beat sixteenths back
            at = int(((bar * 16 + i) * step + late) * BEAT_RATE)
            if kick_row[i] != ".":
                _hit(mix, at, _kick(0.95 if kick_row[i] == "X" else 0.85))
            if snare_row[i] != ".":
                _hit(mix, at, _snare(0.7 if snare_row[i] == "X" else 0.5, rng))
            if rows["clap"][i] != ".":
                _hit(mix, at, _clap(0.7 if rows["clap"][i] == "X" else 0.55, rng))
            if rows["open"][i] != ".":
                _hit(mix, at, _open_hat(0.22, rng))
            if hat_row[i] != ".":
                _hit(mix, at, _hat(0.28 if i % 4 == 0 else 0.2, rng))
            if bass_row[i] != ".":
                _hit(mix, at, _bass(0.45, root * 2 ** (riff[played % len(riff)] / 12), step * bass_steps))
                played += 1
            if melody_row[i] != ".":
                _hit(mix, at, _bell(0.22, root * 8 * 2 ** (phrase[sung % len(phrase)] / 12), step * 6))
                sung += 1
    peak = max(1.0, max(abs(v) for v in mix))
    out = array("h", (int(32000 * v / peak) for v in mix))
    write_wav(path, out.tobytes(), BEAT_RATE)
    return total / BEAT_RATE
