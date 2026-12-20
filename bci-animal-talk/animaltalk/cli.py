"""Command line entry points.

  python -m animaltalk check     --board cyton --port /dev/ttyUSB0
  python -m animaltalk calibrate --board cyton --port /dev/ttyUSB0
  python -m animaltalk talk      --species snapping_turtle --board cyton --port /dev/ttyUSB0 --play --listen-after 10
  python -m animaltalk talk      --species ant_colony --board sim --sim-target 0
  python -m animaltalk listen    --species snapping_turtle --wav tank.wav
  python -m animaltalk cues      --species ant_colony --out cues/
  python -m animaltalk report    --species snapping_turtle session/session.jsonl
  python -m animaltalk animals   --group bird
  python -m animaltalk learn     --species snapping_turtle --data recordings/ --kernel both
  python -m animaltalk compute
"""

import argparse
import json
import os
import time

from scipy.io import wavfile

import glob

import numpy as np

from . import audio_io, behavior, calibration, compute, quality, training
from .acquisition import CytonStream, SimulatedStream
from .config import SSVEP_FREQS, DecoderConfig
from .listen import activity_level, describe
from .output import AUDIO_RATE, render_cue, write_wav
from .species import SPECIES, UNSUPPORTED, search
from .ssvep import SSVEPDecoder

DEFAULT_CALIBRATION = "calibration.json"


def open_stream(args):
    if args.board == "cyton":
        return CytonStream(args.port)
    target = SSVEP_FREQS[args.sim_target] if getattr(args, "sim_target", None) is not None else None
    return SimulatedStream(target, seed=args.seed)


def signal_ok(stream, verbose=True) -> bool:
    results = quality.check_channels(stream.read(2.0), stream.fs)
    if verbose:
        print(quality.report(results))
    return sum(s != "ok" for _, s, _ in results) <= 2  # SSVEP still works with a couple of bad channels


def cmd_check(args) -> None:
    with open_stream(args) as stream:
        ok = signal_ok(stream)
    print("Ready to go." if ok else "Fix the electrodes above before starting. Too many are bad.")


def cmd_calibrate(args) -> None:
    cfg = DecoderConfig(notch_hz=args.mains)
    with open_stream(args) as stream:
        signal_ok(stream)
        prompt = print if args.board == "sim" else (lambda m: input(m + " (press Enter to start)"))
        result = calibration.calibrate(stream, cfg, args.windows, args.windows, prompt=prompt)
    calibration.save(args.out, result)
    print(f"Accuracy: {result['accuracy']:.0%} "
          f"(per box: {', '.join(f'{a:.0%}' for a in result['per_target_accuracy'])})")
    if result["accuracy"] < 0.7:
        print("That's low. Check the electrodes are over the back of the head, dim the room, and try again.")
    print(f"Saved your settings to {args.out}. `talk` uses them automatically.")


def cmd_talk(args) -> None:
    species = SPECIES[args.species]
    cfg = DecoderConfig(notch_hz=args.mains)
    if os.path.exists(args.calibration):
        cfg = calibration.apply(args.calibration, cfg)
        print(f"Using your calibration from {args.calibration}.")
    else:
        print("No calibration found. Using default settings (run `calibrate` for better accuracy).")
    decoder = SSVEPDecoder(cfg)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "session.jsonl")

    live = args.play and args.board == "cyton" and audio_io.available()
    if args.play and not live and args.board == "cyton":
        print("No sound device found (pip install sounddevice). Cues will be saved as WAV files only.")
    animal = audio_io.SimulatedAnimal(species, seed=args.seed) if args.board == "sim" else None
    model = behavior.BehaviorModel.load(args.model) if args.model else None

    print(f"\nTalking to: {species.name}")
    print(f"Output device: {species.medium}")
    if species.caveat:
        print(f"Note: {species.caveat}")
    print("Look at the flickering box with the phrase you want to say:")
    for f, p in zip(cfg.freqs, species.phrases):
        print(f"  {f:>5.2f} Hz  ->  \"{p.english}\"")

    last, streak = None, 0
    with open_stream(args) as stream, open(log_path, "a") as log:
        if not signal_ok(stream, verbose=False):
            print("Warning: several electrodes have a poor signal. Run `check` for details.")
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
            streak, last = 0, None
            record = {"time": time.time(), "species": species.key, "said": phrase.english,
                      "freq": d.freq, "scores": [round(s, 3) for s in d.scores]}
            if phrase.cue is None:
                print(f"You said: \"{phrase.english}\" Nothing was sent.")
            else:
                wave = audio_io.limit(render_cue(phrase.cue), args.max_volume)
                path = os.path.join(args.out, f"cue_{int(record['time'] * 1000)}.wav")
                write_wav(path, wave)
                record["cue_wav"] = path
                if live and audio_io.play(wave, AUDIO_RATE, args.max_volume):
                    print(f"You said: \"{phrase.english}\" Played to the {species.key.replace('_', ' ')}.")
                else:
                    print(f"You said: \"{phrase.english}\" Cue saved for playback: {path}")

            if args.listen_after > 0:
                if animal is not None:
                    animal.heard(d.index)
                    audio, rate = animal.record(args.listen_after), animal.rate
                else:
                    audio, rate = audio_io.record(args.listen_after, AUDIO_RATE), AUDIO_RATE
                if audio is None:
                    print("  (No microphone found, so the animal's reaction wasn't recorded.)")
                else:
                    record["response"] = activity_level(audio, rate, species)
                    print(f"  Reply: {species.heard[record['response']]}")
                    if model is not None and record["response"] != "none":
                        feats = behavior.clip_features(audio, rate, species.sense_band_hz)
                        record["behavior"] = model.predict(feats[None])[0]
                        print(f"  It sounds like: {record['behavior']}.")
            log.write(json.dumps(record) + "\n")


def cmd_listen(args) -> None:
    species = SPECIES[args.species]
    rate, audio = wavfile.read(args.wav)
    print(f"{species.name}: {describe(audio, rate, species)}")
    if args.model:
        model = behavior.BehaviorModel.load(args.model)
        guess = model.predict(behavior.clip_features(audio, rate, species.sense_band_hz)[None])[0]
        print(f"It sounds like: {guess}. (A guess from your {model.kernel} model.)")


def cmd_cues(args) -> None:
    species = SPECIES[args.species]
    os.makedirs(args.out, exist_ok=True)
    for i, p in enumerate(species.phrases):
        if p.cue is None:
            continue
        path = os.path.join(args.out, f"{species.key}_{i}.wav")
        write_wav(path, audio_io.limit(render_cue(p.cue)))
        print(f"\"{p.english}\" -> {path}  (training: {p.cue.note})")


def cmd_report(args) -> None:
    rows = [r for r in training.load(args.logs) if r.get("species") == args.species]
    print(training.report(rows, SPECIES[args.species].name))


def cmd_learn(args) -> None:
    species = SPECIES[args.species]
    band = species.sense_band_hz
    if args.demo:
        clips, labels, rate = behavior.demo_clips(band)
        feats = np.array([behavior.clip_features(c, rate, band) for c in clips])
        print("Using built-in demo sounds (resting, feeding, alarm). These are synthetic, not real animals.")
    else:
        feats, labels = [], []
        for folder in sorted(glob.glob(os.path.join(args.data, "*", ""))):
            for wav in sorted(glob.glob(os.path.join(folder, "*.wav"))):
                rate, audio = wavfile.read(wav)
                feats.append(behavior.clip_features(audio, rate, band))
                labels.append(os.path.basename(os.path.dirname(folder)))
        if len(set(labels)) < 2 or len(labels) < 8:
            raise SystemExit(f"Need at least 2 labelled folders and 8 recordings in {args.data} "
                             "(for example recordings/feeding/*.wav and recordings/resting/*.wav).")
        feats = np.array(feats)
    print(f"{len(labels)} recordings, behaviors: {', '.join(sorted(set(labels)))}")

    kernels = ["classical", "quantum"] if args.kernel == "both" else [args.kernel]
    acc = {}
    for k in kernels:
        acc[k] = behavior.cross_validate(feats, labels, k)
        where = " (simulated on this computer)" if k == "quantum" else ""
        print(f"  {k} kernel{where}: {acc[k]:.0%} correct on recordings it had not seen")
    best = max(kernels, key=lambda k: (acc[k], k == "classical"))

    sampler = backend = None
    if args.quantum_device == "ibm" and "quantum" in kernels:
        best = "quantum"
        n = behavior.circuits_needed(len(labels))
        print(f"Training the saved model on a real IBM quantum computer: {n} circuits. "
              "This uses some of your free 10 minutes per 28 days.")
        sampler, backend = behavior.ibm_quantum_sampler()
        print(f"  Using {backend.name}.")
    model = behavior.BehaviorModel(best, sampler=sampler, backend=backend).fit(feats, labels)
    model.save(args.out, species.key)
    print(f"Saved the {best} model to {args.out}. Use it with: listen --model {args.out}  or  talk --model {args.out}")


def cmd_compute(args) -> None:
    backends = compute.available_backends()
    print("Compute available on this machine:")
    for name, device in backends.items():
        print(f"  {name}: {device}")
    try:
        import qiskit  # noqa: F401
        print("  quantum: Qiskit simulator (free, local). Real IBM hardware via `learn --quantum-device ibm`.")
    except ImportError:
        print("  quantum: not installed (pip install qiskit)")
    for name in backends:
        b = compute.benchmark(args.windows, name)
        print(f"Decoding {b['windows']} brain readings on {name} ({b['device']}): {b['seconds']:.2f} s, "
              f"{b['realtime_factor']:,.0f}x faster than real time")
    if all(d == "CPU" for d in backends.values()):
        print("No GPU or TPU here. That's fine for live use: the CPU is already far faster than real time.")


def cmd_animals(args) -> None:
    found = search(args.search, args.group)
    if args.key:
        s = SPECIES[args.key]
        print(s.name)
        print(f"  Group: {s.group}   Output device: {s.medium}")
        print(f"  Listens between {s.sense_band_hz[0]:g} and {s.sense_band_hz[1]:g} Hz")
        for p in s.phrases:
            print(f"  \"{p.english}\" -> " + (f"{p.cue.tone_hz:g} Hz, {p.cue.pulses} pulse(s)" if p.cue else "nothing"))
        if s.caveat:
            print(f"  Note: {s.caveat}")
        for src in s.sources:
            print(f"  Source: {src}")
        return
    groups = {}
    for s in found:
        groups.setdefault(s.group or "other", []).append(s)
    for g in sorted(groups):
        print(f"{g.title()}:")
        for s in sorted(groups[g], key=lambda x: x.name):
            print(f"  {s.key:<20} {s.name}")
    print(f"\n{len(found)} animal(s). Use `animals --key <key>` for details and sources.")
    if not args.search and not args.group:
        print("Not in the list? Use a group estimate, e.g. --species any_bird or any_fish.")
        for reason in UNSUPPORTED.values():
            print(f"Can't be reached with ordinary speakers: {reason}")


def add_board_args(p) -> None:
    p.add_argument("--board", choices=["cyton", "sim"], default="sim")
    p.add_argument("--port", default="/dev/ttyUSB0", help="Cyton USB dongle serial port (Windows: COM3 etc.)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--mains", type=float, default=60.0, help="mains frequency to notch out (50 or 60)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="animaltalk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ch = sub.add_parser("check", help="check every electrode has a good signal")
    add_board_args(ch)
    ch.set_defaults(func=cmd_check)

    ca = sub.add_parser("calibrate", help="tune the decoder to your brain (about 2 minutes)")
    add_board_args(ca)
    ca.add_argument("--windows", type=int, default=5, help="readings per box")
    ca.add_argument("--out", default=DEFAULT_CALIBRATION)
    ca.set_defaults(func=cmd_calibrate)

    t = sub.add_parser("talk", help="choose English phrases with your brain and send them as cues")
    add_board_args(t)
    t.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    t.add_argument("--sim-target", type=int, choices=range(len(SSVEP_FREQS)), default=None,
                   help="simulator only: which box the fake user looks at")
    t.add_argument("--rounds", type=int, default=10)
    t.add_argument("--confirm", type=int, default=2, help="matching readings needed before sending")
    t.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    t.add_argument("--play", action="store_true", help="play cues live through the speaker/exciter")
    t.add_argument("--max-volume", type=float, default=audio_io.MAX_AMPLITUDE,
                   help="volume cap, 0-1 of full scale (default 0.3)")
    t.add_argument("--listen-after", type=float, default=0.0,
                   help="seconds to record the animal's reaction after each phrase (0 = off)")
    t.add_argument("--model", default=None, help="behavior model from `learn`, to name the animal's reply")
    t.add_argument("--out", default="session")
    t.set_defaults(func=cmd_talk)

    li = sub.add_parser("listen", help="describe a recording of the animal in English")
    li.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    li.add_argument("--wav", required=True)
    li.add_argument("--model", default=None, help="behavior model from `learn`")
    li.set_defaults(func=cmd_listen)

    c = sub.add_parser("cues", help="export every phrase's cue as a WAV file")
    c.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    c.add_argument("--out", default="cues")
    c.set_defaults(func=cmd_cues)

    r = sub.add_parser("report", help="show whether the animal is learning your signals")
    r.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    r.add_argument("logs", nargs="+", help="session.jsonl file(s)")
    r.set_defaults(func=cmd_report)

    le = sub.add_parser("learn", help="teach it to tell the animal's behaviors apart from labelled recordings")
    le.add_argument("--species", choices=SPECIES, default="snapping_turtle")
    le.add_argument("--data", default="recordings", help="folder with one subfolder of .wav files per behavior")
    le.add_argument("--demo", action="store_true", help="use built-in synthetic sounds instead of recordings")
    le.add_argument("--kernel", choices=["classical", "quantum", "both"], default="both")
    le.add_argument("--quantum-device", choices=["simulator", "ibm"], default="simulator",
                    help="'ibm' trains on a real IBM quantum computer (free Open Plan account needed)")
    le.add_argument("--out", default="behavior_model.json")
    le.set_defaults(func=cmd_learn)

    co = sub.add_parser("compute", help="show CPU / GPU / TPU / quantum options and a speed test")
    co.add_argument("--windows", type=int, default=512)
    co.set_defaults(func=cmd_compute)

    an = sub.add_parser("animals", help="list every animal you can talk to, with sources")
    an.add_argument("--search", default="", help="filter by name, e.g. owl")
    an.add_argument("--group", default="", help="filter by group: mammal, bird, fish, reptile, insect...")
    an.add_argument("--key", choices=SPECIES, default=None, help="show details for one animal")
    an.set_defaults(func=cmd_animals)

    args = ap.parse_args(argv)
    args.func(args)
