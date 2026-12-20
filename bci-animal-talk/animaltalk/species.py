"""Per-species vocabularies: English phrases <-> physical cues.

Animals don't understand English. Each English phrase the person chooses
with the BCI is sent as a physical cue the species can sense (low-frequency
sound or vibration). An animal learns what a cue means the way a dog learns
a whistle: by repeated pairing with an outcome (for example, the "food" cue
always comes before food appears). The listening side does the reverse: it
turns sounds or vibrations it detects into a plain-English description.
"""

from dataclasses import dataclass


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
)

ANT_COLONY = Species(
    key="ant_colony",
    name="Ant colony (stridulating species, e.g. harvester or leaf-cutter ants)",
    medium="small vibration exciter touching the nest or foraging surface",
    # Ant stridulation shows up as substrate vibration, roughly 0.5-5 kHz.
    sense_band_hz=(500.0, 5000.0),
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
)

SPECIES = {s.key: s for s in (SNAPPING_TURTLE, ANT_COLONY)}
