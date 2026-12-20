"""The shared vocabulary for conversation mode.

A conversation needs words that both sides can use. Each word here has one
sound (or vibration pattern) that always goes with it:

  - the human "says" the word by choosing it with the headset, which plays
    the word's sound to the animal;
  - the animal "says" the word by pressing that word's button or tile, which
    plays the very same sound, or by going to the station where it plays.

Because one sound stands for the word in both directions, the vocabulary is
shared. The animal still has to learn each word by experience, the way pets
learn talking buttons: the word is used, and then the thing happens.
"""

import os
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile

from .output import AUDIO_RATE, render_cue
from .species import SPEAKER_MAX_HZ, Cue, Species


@dataclass(frozen=True)
class Word:
    key: str       # short id, also the button / tile id
    label: str     # what is printed on the animal's tile and in the transcript
    symbol: str    # simple shape shown on the tile, so tiles differ by more than colour
    color: str     # tile colour; FOOD and ALL CLEAR (the usual pair for turtles, fish and
                   # lizards) also differ strongly in brightness, the cue lizards learned best
    teach: str     # how the animal comes to learn the word


# Order matters: a word's position decides its sound, so never reorder, only append.
WORDS = (
    Word("food", "FOOD", "●", "#f2c200", "Use the word, then give food straight away."),
    Word("hello", "HELLO", "◆", "#ffffff", "Use it at the start of every visit."),
    Word("calm", "ALL CLEAR", "▬", "#12318a", "Use it only in calm, undisturbed moments."),
    Word("yes", "YES", "▲", "#39d353", "Use it just before giving what was asked for."),
    Word("no", "NO", "✖", "#ff5a4f", "Use it when the answer is no, and then do not give the thing."),
    Word("play", "PLAY", "★", "#c77dff", "Use the word, then start a game straight away."),
    Word("outside", "OUTSIDE", "■", "#ff9f1c", "Use the word, then open the door or move to the other space."),
    Word("touch", "PET ME", "♥", "#ff7ab6", "Use the word, then stroke or scratch the animal."),
    Word("water", "WATER", "▼", "#3a86ff", "Use the word, then give fresh water."),
    Word("done", "ALL DONE", "◐", "#9aa0a6", "Use it when an activity ends."),
)
WORD_BY_KEY = {w.key: w for w in WORDS}

# Words that stand for something the person can actually give. Only these get
# a "did it take it?" follow-up, which is how we check a word means something.
GIVABLE = frozenset({"food", "play", "outside", "touch", "water"})

# Natural English for the things you can give: the question, what you did, and how the animal
# accepted it or did not. Other words fall back to "Do you want <word>?".
_ASK = {"food": "Do you want food?", "play": "Do you want to play?", "outside": "Do you want to go outside?",
        "touch": "Do you want to be petted?", "water": "Do you want water?"}
_GAVE = {
    "food": ("You gave food.", "took it", "ignored it"),
    "play": ("You started a game.", "joined in", "did not join in"),
    "outside": ("You opened the way outside.", "went out", "stayed in"),
    "touch": ("You petted {name}.", "stayed for it", "moved away"),
    "water": ("You gave water.", "drank", "did not drink"),
}


def ask_text(key: str) -> str:
    """The English question for offering a word, e.g. "Do you want to play?"."""
    return _ASK.get(key, f"Do you want {WORD_BY_KEY[key].label.lower()}?")


def gave_text(key: str, name: str) -> tuple:
    """(what you did, how the animal accepted, how it declined), in plain English."""
    did, yes, no = _GAVE.get(key, (f"You gave {WORD_BY_KEY[key].label.lower()}.", "took it", "ignored it"))
    return did.format(name=name), yes, no


# What the person's side of the transcript says for each word.
SAY_TEXT = {
    "food": "Food is here.", "hello": "Hello, I'm here.", "calm": "All clear, you're safe.",
    "yes": "Yes. OK.", "no": "No. Not now.", "done": "All done.",
}

# Starter sets. Small on purpose: animals learn a few words well before many.
BOARD_STARTER = ("food", "play", "outside", "touch", "yes", "no")
STATION_STARTER = ("food", "calm")

# Each word gets its own rhythm, so words differ even for animals that tell
# pitch apart poorly. (pulse ms, gap ms, pulses)
_RHYTHMS = (
    (300, 300, 3),   # food      (same as the `talk` command, so earlier training carries over)
    (600, 0, 1),     # hello
    (150, 150, 5),   # all clear
    (120, 120, 2),   # yes: two quick pulses
    (900, 0, 1),     # no: one long pulse
    (80, 80, 8),     # play: fast trill
    (400, 200, 2),   # outside: two slow pulses
    (200, 400, 3),   # pet me: three spaced pulses
    (100, 300, 4),   # water: four short, spaced pulses
    (500, 150, 3),   # all done: three long pulses
)


def word_cue(species: Species, key: str) -> Cue:
    """The sound or vibration pattern that stands for `key` for this species."""
    index = [w.key for w in WORDS].index(key)
    base = [p.cue for p in species.phrases if p.cue is not None]
    if index < len(base):
        return base[index]  # food / hello / all clear keep the cues `talk` already uses
    tones = sorted({c.tone_hz for c in base})
    lo, hi = species.sense_band_hz
    tone = tones[index % len(tones)]
    tone = float(min(max(tone, lo), min(hi, SPEAKER_MAX_HZ)))
    pulse, gap, pulses = _RHYTHMS[index]
    return Cue(tone, pulse, gap, pulses, WORD_BY_KEY[key].teach)


def word_sound(species: Species, key: str, voices_dir: str | None = None) -> tuple:
    """(mono waveform, sample rate) for a word.

    If `voices_dir/<key>.wav` exists it is used instead of the generated
    pattern. That is how talking-button boards work: the person records the
    word in their own voice, which suits animals that already know speech
    sounds, such as dogs, cats and parrots."""
    if voices_dir:
        path = os.path.join(voices_dir, f"{key}.wav")
        if os.path.exists(path):
            rate, audio = wavfile.read(path)
            audio = np.asarray(audio)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if np.issubdtype(audio.dtype, np.integer):
                audio = audio / np.iinfo(audio.dtype).max
            return audio.astype(np.float32), int(rate)
    return render_cue(word_cue(species, key)), AUDIO_RATE


def to_side(wave: np.ndarray, side: str) -> np.ndarray:
    """Put a mono sound on one stereo channel only ('left', 'right') or both ('both')."""
    wave = np.asarray(wave, dtype=np.float32)
    out = np.zeros((len(wave), 2), dtype=np.float32)
    if side in ("left", "both"):
        out[:, 0] = wave
    if side in ("right", "both"):
        out[:, 1] = wave
    return out


def parse_words(text: str | None, default: tuple) -> tuple:
    if not text:
        return default
    keys = tuple(k.strip().lower() for k in text.split(",") if k.strip())
    unknown = [k for k in keys if k not in WORD_BY_KEY]
    if unknown:
        raise ValueError(f"Unknown word(s): {', '.join(unknown)}. Choose from: {', '.join(WORD_BY_KEY)}")
    if len(set(keys)) != len(keys):
        raise ValueError("Each word can only be listed once.")
    return keys
