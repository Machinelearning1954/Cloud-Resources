"""Per-species vocabularies: English phrases <-> physical cues.

Animals don't understand English. Each English phrase the person chooses
with the BCI is sent as a physical cue the species can sense (low-frequency
sound or vibration). An animal learns what a cue means the way a dog learns
a whistle: by repeated pairing with an outcome (for example, the "food" cue
always comes before food appears). The listening side does the reverse: it
turns sounds or vibrations it detects into a plain-English description.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Cue:
    tone_hz: float      # carrier frequency of the sound or vibration
    pulse_ms: int       # length of each pulse
    gap_ms: int         # silence between pulses
    pulses: int         # how many pulses
    note: str           # what pairing the animal must be trained on


@dataclass(frozen=True)
class Phrase:
    english: str
    cue: Cue | None     # None = send nothing (the "stop" choice)


@dataclass(frozen=True)
class Species:
    key: str
    name: str
    medium: str
    sense_band_hz: tuple  # band to listen to for this species' activity
    phrases: tuple        # one Phrase per SSVEP target, same order as the targets
    heard: dict           # detected activity level -> English sentence
    group: str = ""
    sources: tuple = ()
    caveat: str = ""      # limits of this setup for this animal, if any


SNAPPING_TURTLE = Species(
    key="snapping_turtle",
    name="Common snapping turtle (Chelydra serpentina)",
    medium="underwater speaker or a vibration exciter on the tank wall",
    # Turtles hear mainly low frequencies, under about 1 kHz.
    sense_band_hz=(50.0, 1000.0),
    phrases=(
        Phrase("Food is here.", Cue(200.0, 300, 300, 3, "Always follow with food at the feeding spot.")),
        Phrase("Hello, I'm here.", Cue(120.0, 600, 0, 1, "Play before every visit to the tank.")),
        Phrase("All clear, you're safe.", Cue(300.0, 150, 150, 5, "Play only during calm, undisturbed periods.")),
        Phrase("Stop. (Send nothing.)", None),
    ),
    heard={
        "none": "The turtle is quiet and still.",
        "low": "The turtle is moving a little.",
        "high": "The turtle is very active, making sounds or moving a lot.",
    },
    group="reptile",
    sources=("No measured range for snapping turtles was found. The cues use 50-1000 Hz, which is "
             "wider than the closest measured relative, the red-eared slider turtle (68-840 Hz): Heffner & Heffner (2007), "
             "https://www.academia.edu/36358094/Hearing_Ranges_of_Laboratory_Animals",),
)

ANT_COLONY = Species(
    key="ant_colony",
    name="Ant colony (stridulating species, e.g. harvester or leaf-cutter ants)",
    medium="small vibration exciter touching the nest or foraging surface",
    # Ant stridulation, and the range their leg vibration sensors respond to: 250-4000 Hz.
    sense_band_hz=(250.0, 4000.0),
    phrases=(
        Phrase("Food is here.", Cue(1000.0, 100, 100, 4, "Always follow with sugar water at the feeder.")),
        Phrase("Hello, I'm here.", Cue(700.0, 400, 0, 1, "Play before you open or tend the nest.")),
        Phrase("All clear, you're safe.", Cue(1500.0, 50, 200, 3, "Play only when the nest is undisturbed.")),
        Phrase("Stop. (Send nothing.)", None),
    ),
    heard={
        "none": "The colony is quiet.",
        "low": "Some ants are signaling (light stridulation).",
        "high": "The colony is signaling strongly. They may be alarmed or recruiting.",
    },
    group="insect",
    sources=("Masoni et al. (2021) Ants modulate stridulatory signals depending on the behavioural context "
             "(Crematogaster scutellaris; signals at 250-4000 Hz, matching the sensitivity of the ants' "
             "subgenual organ): https://pmc.ncbi.nlm.nih.gov/articles/PMC7970987/",),
)

# ---------------------------------------------------------------------------
# Every other animal is built automatically from the researched catalog in
# data/animals.json (measured hearing or vibration ranges, each with a source).
# ---------------------------------------------------------------------------

CATALOG_PATH = Path(__file__).parent / "data" / "animals.json"

# What ordinary audio hardware can produce at a 44.1 kHz sample rate.
SPEAKER_MIN_HZ = 20.0
EXCITER_MIN_HZ = 10.0
SPEAKER_MAX_HZ = 18000.0

MEDIUM_DEVICE = {
    "air": "a speaker placed near the animal",
    "water": "an underwater speaker",
    "substrate": "a vibration exciter touching the surface the animal stands on",
}

TRAINING = (
    "Always follow with food.",
    "Play at the start of every visit.",
    "Play only during calm, undisturbed periods.",
)


def usable_band(low: float, high: float, medium: str) -> tuple:
    floor = EXCITER_MIN_HZ if medium == "substrate" else SPEAKER_MIN_HZ
    return max(low, floor), min(high, SPEAKER_MAX_HZ)


def from_catalog_entry(e: dict) -> Species:
    lo, hi = usable_band(e["low_hz"], e["high_hz"], e["medium"])
    if lo >= hi:
        raise ValueError(f"{e['name']} can't hear anything ordinary audio hardware can play")
    if e.get("best_hz"):
        center = math.sqrt(e["best_hz"][0] * e["best_hz"][1])
    else:
        center = math.sqrt(lo * hi)
    clip = lambda f: float(round(min(max(f, lo), hi), 1))
    center = clip(center)
    tones = (center, clip(center / 1.5), clip(center * 1.5))
    patterns = ((300, 300, 3), (600, 0, 1), (150, 150, 5))  # food / hello / all clear rhythms
    phrases = tuple(
        Phrase(english, Cue(tone, *pat, note))
        for english, tone, pat, note in zip(
            ("Food is here.", "Hello, I'm here.", "All clear, you're safe."), tones, patterns, TRAINING)
    ) + (Phrase("Stop. (Send nothing.)", None),)

    caveats = []
    best_hi = e["best_hz"][1] if e.get("best_hz") else None
    if (best_hi and best_hi > SPEAKER_MAX_HZ) or e["low_hz"] > 1000:
        caveats.append("This animal hears best in ultrasound. Ordinary speakers only reach the bottom of its "
                       "range, so an ultrasonic speaker and a 192 kHz sound card would work much better.")
    if e["high_hz"] > SPEAKER_MAX_HZ and not caveats:
        caveats.append("This animal also hears ultrasound that ordinary speakers can't play.")
    name = e["name"]
    short = name.split(" (")[0].lower()
    return Species(
        key=e["key"], name=name, medium=MEDIUM_DEVICE[e["medium"]],
        sense_band_hz=(max(lo, 10.0), hi), phrases=phrases,
        heard={
            "none": f"The {short} is quiet.",
            "low": f"The {short} is making a little sound or movement.",
            "high": f"The {short} is very active, making lots of sound or movement.",
        },
        group=e["group"], sources=tuple(e["sources"]), caveat=" ".join(caveats),
    )


def load_catalog(path=CATALOG_PATH) -> list:
    with open(path) as f:
        return json.load(f)["animals"]


SPECIES = {s.key: s for s in (SNAPPING_TURTLE, ANT_COLONY)}
# Animals with a measured range that ordinary audio hardware cannot reach at all.
UNSUPPORTED = {}
for _entry in load_catalog():
    try:
        SPECIES.setdefault(_entry["key"], from_catalog_entry(_entry))
    except ValueError:
        UNSUPPORTED[_entry["key"]] = (
            f"{_entry['name']}: hears only {_entry['low_hz'] / 1000:g}-{_entry['high_hz'] / 1000:g} kHz "
            "(ultrasound). Needs an ultrasonic speaker and a 192 kHz or faster sound card.")


def _group_estimates(min_members: int = 4) -> dict:
    """A fallback for any animal not in the catalog: the typical range of its group.

    Uses the geometric middle (median in log frequency) of the measured species
    in that group, so it is an educated guess, clearly labelled as one."""
    by_group = {}
    for e in load_catalog():
        if e["key"] in SPECIES:
            by_group.setdefault(e["group"], []).append(e)
    out = {}
    for group, members in by_group.items():
        if len(members) < min_members or group in ("insect", "arachnid"):
            continue  # too few, or too varied (air vs. vibration) for one estimate to mean anything
        med = lambda vals: math.exp(sorted(math.log(max(v, 1.0)) for v in vals)[len(vals) // 2])
        media = [m["medium"] for m in members]
        entry = {
            "key": "any_" + group.replace(" ", "_"), "name": f"Any {group} (group estimate)", "group": group,
            "medium": max(set(media), key=media.count),
            "low_hz": med([m["low_hz"] for m in members]), "high_hz": med([m["high_hz"] for m in members]),
            "best_hz": None,
            "sources": [f"Estimate: middle of the measured ranges of the {len(members)} {group} species in this catalog."],
        }
        sp = from_catalog_entry(entry)
        out[sp.key] = Species(**{**sp.__dict__, "caveat": (
            f"This is a group estimate from {len(members)} measured species, for animals with no measurement "
            "of their own. Individual species can differ a lot. " + sp.caveat).strip()})
    return out


SPECIES.update(_group_estimates())


def search(text: str = "", group: str = "") -> list:
    text, group = text.lower(), group.lower()
    return [s for s in SPECIES.values()
            if (not text or text in s.name.lower() or text in s.key) and (not group or group in s.group)]
