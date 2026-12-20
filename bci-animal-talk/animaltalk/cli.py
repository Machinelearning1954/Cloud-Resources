"""Command line entry points.

  python -m animaltalk talk   --species snapping_turtle --board cyton --port /dev/ttyUSB0
  python -m animaltalk talk   --species ant_colony --board sim --sim-target 0
  python -m animaltalk listen --species snapping_turtle --wav tank.wav
  python -m animaltalk cues   --species ant_colony --out cues/
"""

import argparse
import json
import os
import time

from scipy.io import wavfile

from .acquisition import CytonStream, SimulatedStream
from .config import SSVEP_FREQS, DecoderConfig
from .listen import describe
from .output import render_cue, write_wav
from .species import SPECIES
from .ssvep import SSVEPDecoder


def cmd_talk(args) -> None:
    species = SPECIES[args.species]
    cfg = DecoderConfig(notch_hz=args.mains)
    decoder = SSVEPDecoder(cfg)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "session.jsonl")

    print(f"Talking to: {species.name}")
    print(f"Output device: {species.medium}")
    print("Look at the flickering box with the phrase you want to say:")
    for f, p in zip(cfg.freqs, species.phrases):
        print(f"  {f:>5.1f} Hz  ->  \"{p.english}\"")

    if args.board == "cyton":
        stream = CytonStream(args.port)
    else:
        target = SSVEP_FREQS[args.sim_target] if args.sim_target is not None else None
        stream = SimulatedStream(target, seed=args.seed)

    last, streak = None, 0
    with stream, open(log_path, "a") as log:
        for _ in range(args.rounds):
            d = decoder.decide(stream.read(cfg.window_s))
            streak = streak + 1 if (d.index is not None and d.index == last) else (1 if d.index is not None else 0)
            last = d.index
            if d.index is None:
                print("... not sure what you're looking at yet, keep looking")
                continue
            phrase = species.phrases[d.index]
            if streak < args.confirm:
                print(f"... you seem to be choosing \"{phrase.english}\" (hold your gaze to confirm)")
                continue
            streak = 0
            record = {"time": time.time(), "species": species.key, "said": phrase.english,
                      "freq": d.freq, "scores": [round(s, 3) for s in d.scores]}
            if phrase.cue is None:
                print(f"You said: \"{phrase.english}\" Nothing was sent.")
            else:
                path = os.path.join(args.out, f"cue_{int(record['time'] * 1000)}.wav")
                write_wav(path, render_cue(phrase.cue))
                record["cue_wav"] = path
                print(f"You said: \"{phrase.english}\" Cue saved for playback: {path}")
            log.write(json.dumps(record) + "\n")


def cmd_listen(args) -> None:
    species = SPECIES[args.species]
    rate, audio = wavfile.read(args.wav)
    print(f"{species.name}: {describe(audio, rate, species)}")


def cmd_cues(args) -> None:
    species = SPECIES[args.species]
    os.makedirs(args.out, exist_ok=True)
    for i, p in enumerate(species.phrases):
        if p.cue is None:
            continue
        path = os.path.join(args.out, f"{species.key}_{i}.wav")
        write_wav(path, render_cue(p.cue))
        print(f"\"{p.english}\" -> {path}  (training: {p.cue.note})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="animaltalk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("talk", help="choose English phrases with your brain and send them as cues")
    t.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    t.add_argument("--board", choices=["cyton", "sim"], default="sim")
    t.add_argument("--port", default="/dev/ttyUSB0", help="Cyton USB dongle serial port")
    t.add_argument("--sim-target", type=int, choices=range(len(SSVEP_FREQS)), default=None,
                   help="simulator only: which box the fake user looks at")
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--rounds", type=int, default=10)
    t.add_argument("--confirm", type=int, default=2, help="matching windows needed before sending")
    t.add_argument("--mains", type=float, default=60.0, help="mains frequency to notch out (50 or 60)")
    t.add_argument("--out", default="session")
    t.set_defaults(func=cmd_talk)

    li = sub.add_parser("listen", help="describe a recording of the animal in English")
    li.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    li.add_argument("--wav", required=True)
    li.set_defaults(func=cmd_listen)

    c = sub.add_parser("cues", help="export every phrase's cue as a WAV file")
    c.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    c.add_argument("--out", default="cues")
    c.set_defaults(func=cmd_cues)

    args = ap.parse_args(argv)
    args.func(args)
