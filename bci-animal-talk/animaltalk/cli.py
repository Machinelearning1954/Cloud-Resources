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
  python -m animaltalk converse  --species dog --name Rex --board cyton --port /dev/ttyUSB0
  python -m animaltalk converse  --species dog --name Rex --board sim
  python -m animaltalk evidence  conversation/conversation.jsonl
"""

import argparse
import json
import os
import re
import time

from scipy.io import wavfile

import glob

import numpy as np

from . import audio_io, behavior, calibration, channels, compute, conversation, evidence, quality, training
from . import words as vocab
from .acquisition import CytonStream, HeadsetError, SimulatedStream
from .config import SSVEP_FREQS, DecoderConfig
from .listen import activity_level, describe
from .output import AUDIO_RATE, render_cue, write_wav
from .species import SPEAKER_MAX_HZ, SPECIES, UNSUPPORTED, load_catalog, search
from .ssvep import SSVEPDecoder

DEFAULT_CALIBRATION = "calibration.json"
MAX_WAIT_S = 3600  # the longest wait for an answer that the command line accepts (one hour)


class PlainParser(argparse.ArgumentParser):
    """Command-line mistakes in plain English. A wrong animal name gets a short hint, not a list of 170 names."""

    def error(self, message: str) -> None:
        m = re.search(r"argument (--species|--key): invalid choice: '([^']*)'", message)
        if m:
            key = m.group(2)
            if key in UNSUPPORTED:
                self.exit(2, UNSUPPORTED[key] + "\n")
            self.exit(2, f"'{key}' is not in the animal list. Find the right name with:\n"
                         "  python -m animaltalk animals --search <word>\n")
        super().error(message)


def _need_files(paths, hint: str) -> None:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Could not find: {', '.join(missing)}. Check the spelling and the folder. {hint}")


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
    if args.model:
        _need_files([args.model], "Make the model with `learn` first, or check the spelling.")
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
    _need_files([args.wav], "Check the spelling and the folder of the recording.")
    rate, audio = wavfile.read(args.wav)
    print(f"{species.name}: {describe(audio, rate, species)}")
    if args.model:
        _need_files([args.model], "Make the model with `learn` first, or check the spelling.")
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
    _need_files(args.logs, "A session log is usually session/session.jsonl.")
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


def cmd_brainmodel(args) -> None:
    from . import brain_model

    try:
        if args.action == "selftest":
            print(brain_model.selftest_report())
        else:
            print(brain_model.check_report())
    except brain_model.BrainModelError as e:
        raise SystemExit(str(e))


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


def _hz(f: float) -> str:
    return f"{f / 1000:g} kHz" if f >= 1000 else f"{f:g} Hz"


def cmd_animals(args) -> None:
    found = search(args.search, args.group)
    if args.key:
        s = SPECIES[args.key]
        print(s.name)
        print(f"  Group: {s.group}   Output device: {s.medium}")
        entry = next((e for e in load_catalog() if e["key"] == s.key), None)
        if s.key.startswith("any_"):
            print("  Hearing: a group estimate, not measured for this animal")
        elif entry is None:
            print("  Hearing: not measured for this species (see the sources below)")
        else:
            print(f"  Hearing (measured): {_hz(entry['low_hz'])} to {_hz(entry['high_hz'])}")
        lo, hi = s.sense_band_hz
        print(f"  Cues and listening use {_hz(lo)} to {_hz(hi)}")
        if entry is not None and entry["high_hz"] > hi:
            print(f"  The animal hears higher than that, but ordinary speakers cannot play it "
                  f"(they reach up to {_hz(SPEAKER_MAX_HZ)}).")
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
    real = [s for s in found if not s.key.startswith("any_")]
    estimates = [s for s in found if s.key.startswith("any_")]
    print(f"\n{len(real)} animal(s) in the list. Use `animals --key <key>` for details and sources.")
    if estimates:
        print(f"Plus {len(estimates)} group estimates, for animals not in the list: "
              f"{', '.join(s.key for s in estimates)}.")
    if not args.search and not args.group:
        print("Not in the list? Use a group estimate, e.g. --species any_bird or any_fish.")
        for reason in UNSUPPORTED.values():
            print(f"Can't be reached with ordinary speakers: {reason}")


BOARD_GROUPS = ("mammal", "marine mammal", "bird")  # animals that can press or peck a tile


def default_answer(species) -> str:
    return "board" if species.group in BOARD_GROUPS else "watch"


def sim_animal(kind: str, offers: tuple, choice: tuple, tiles: tuple, seed) -> channels.SimAnimal:
    asks = tuple(w for w in tiles if w in vocab.GIVABLE) or ("food",)
    if kind == "smart":       # understands most questions and has real preferences
        return channels.SimAnimal(understands=0.9, prefers={choice: (choice[0], 0.85)},
                                  wants={w: 0.9 for w in offers}, initiates=0.6, asks_for=asks,
                                  takes=0.95, wanders=0.03, seed=seed)
    if kind == "side-habit":  # understands nothing; always goes left
        return channels.SimAnimal(understands=0.0, habit="left", initiates=0.0, asks_for=asks, wanders=0.6, seed=seed)
    if kind == "random":      # understands nothing; picks a side at random
        return channels.SimAnimal(understands=0.0, habit="random", initiates=0.0, asks_for=asks, wanders=0.6, seed=seed)
    return channels.SimAnimal(understands=0.0, habit="nothing", initiates=0.0, asks_for=(), wanders=0.05, seed=seed)


def default_name(species) -> str:
    """What to call the animal when no --name is given: "Dog", "Common snapping turtle", "Reptile"."""
    name = species.group if species.key.startswith("any_") else species.name.split(" (")[0]
    return name[:1].upper() + name[1:]


def _refuse_mixing(out_dir: str, simulated: bool) -> None:
    """A log folder holds one kind of session. A demo (simulated) session and a real one in the same log
    would let the demo rows count toward a real animal's score, so the second kind is refused."""
    path = os.path.join(out_dir, "conversation.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("type") == "session" and bool(row.get("simulated")) != simulated:
                if simulated:
                    raise SystemExit(f"The folder {out_dir} already holds a real session. A demo needs its own "
                                     "folder: use --out with a different folder name.")
                raise SystemExit(f"The folder {out_dir} already holds a simulated (demo) session. A real session "
                                 "needs its own folder: use --out with a different folder name.")


def cmd_converse(args) -> None:
    species = SPECIES[args.species]
    if not 0 < args.wait <= MAX_WAIT_S:  # also refuses NaN
        raise SystemExit(f"--wait is how many seconds to wait for an answer. Use more than 0 and at most "
                         f"{MAX_WAIT_S}. The default is 20; 120 suits a slow animal.")
    if args.confirm < 1:
        raise SystemExit("--confirm is how many matching readings are needed before a box counts. "
                         "Use 1 or more. The default is 2.")
    if args.rounds < 0:
        raise SystemExit("--rounds is how many readings to run. Use 0 to run until you press Ctrl+C.")
    args.name = args.name or default_name(species)
    args.out = args.out or ("conversation_demo" if args.board == "sim" else "conversation")
    answer = args.answer or default_answer(species)
    board = answer == "board"
    try:
        tiles = vocab.parse_words(args.words, vocab.BOARD_STARTER if board else vocab.STATION_STARTER)
        offers = vocab.parse_words(args.offer, ("food", "play") if board else ("food",))
        choice = vocab.parse_words(args.choice, ("play", "outside") if board else ("food", "calm"))
    except ValueError as e:
        raise SystemExit(str(e))
    if len(choice) != 2:
        raise SystemExit("--choice needs exactly two words, for example --choice play,outside")
    if not 1 <= len(offers) <= 2:
        raise SystemExit("--offer takes one or two words, for example --offer food,play")
    not_giveable = [w for w in offers if w not in vocab.GIVABLE]
    if not_giveable:
        raise SystemExit(f"You can only offer things that can be given: {', '.join(sorted(vocab.GIVABLE))}. "
                         f"Not: {', '.join(not_giveable)}. For example: --offer food,play")
    if args.voices and not os.path.isdir(args.voices):
        raise SystemExit(f"The voices folder {args.voices} does not exist. Check the spelling, or leave out "
                         "--voices to use the built-in sounds.")
    if board:
        missing = [w for w in choice if w not in tiles]
        missing += [w for w in offers if w not in tiles and "yes" not in tiles]
        if missing:
            raise SystemExit(f"The animal's board has no tile for: {', '.join(sorted(set(missing)))}. "
                             f"Add it with --words (now: {', '.join(tiles)}).")

    _refuse_mixing(args.out, simulated=args.board == "sim")
    settings = conversation.Settings(name=args.name, words=tiles, offers=offers, choice=choice,
                                     window_s=args.wait, swap_tiles=args.swap_tiles)
    cfg = DecoderConfig(notch_hz=args.mains)
    if args.board == "cyton" and os.path.exists(args.calibration):
        cfg = calibration.apply(args.calibration, cfg)
        print(f"Using your calibration from {args.calibration}.")
    all_words = tuple(dict.fromkeys(tiles + offers + choice + ("hello", "food", "calm", "yes", "no", "done")))
    sounds = {}
    for w in all_words:
        wave, rate = vocab.word_sound(species, w, args.voices)
        sounds[w] = (audio_io.limit(wave, args.max_volume), rate)
    if args.voices:
        no_recording = [w for w in all_words if not os.path.exists(os.path.join(args.voices, f"{w}.wav"))]
        if no_recording:
            print(f"No recording in {args.voices} for: {', '.join(no_recording)}. Those words use the built-in sound.")

    print(f"Conversation with {conversation.title_line(args.name, species)}")
    print("How it answers: " + {
        "board": "pressing word tiles",
        "watch": "going to the left or right side, which you report",
        "stations": "going to one of two stations, picked up by microphones"}[answer])
    if species.caveat:
        print(f"Note: {species.caveat}")

    # ---- everything simulated: a pretend person and a pretend animal, in fast-forward
    if args.board == "sim":
        animal = sim_animal(args.sim_animal, offers, choice, tiles, args.seed)
        channel = (channels.SimBoard(tiles, animal) if board
                   else channels.SimWatch(animal) if answer == "watch"
                   else channels.SimStations(animal, species.sense_band_hz, seed=args.seed))
        plan = [("offer", w) for w in offers] + [("choice",) + choice, ("say", "hello"), ("rest",)]
        pilot = conversation.SimPilot(plan, seed=args.seed)
        stream = SimulatedStream(None, seed=args.seed)
        picker = conversation.HeadsetPicker(stream, SSVEPDecoder(cfg), args.confirm, pilot)
        print(f"SIMULATION: a pretend person and a pretend '{args.sim_animal}' animal. No real time passes.\n")
        convo = conversation.Conversation(species, picker, channel, settings, out_dir=args.out,
                                          clock=conversation.VirtualClock(), seed=args.seed, simulated=True,
                                          echo=None if args.quiet else print)
        convo.run(args.rounds or 600)
        print()
        print(evidence.report(convo.rows, args.name))
        return

    # ---- a real animal
    from .server import Hub, Server

    live_audio = audio_io.available()
    stations = answer == "stations"
    if stations and not live_audio:
        raise SystemExit("Stations need a sound card with stereo in and out, and the sounddevice package "
                         "(pip install sounddevice). Or use --answer watch.")
    use_local = live_audio and (args.play or stations)
    hub = Hub(args.name, tiles if board else (), cfg.freqs, sounds, page_audio=not use_local,
              clickable=args.board == "mouse")
    if board:
        channel = channels.BoardChannel(tiles)
        hub.on_press = channel.press
    elif answer == "watch":
        channel = channels.WatchChannel()
    else:
        band = (species.sense_band_hz[0], min(species.sense_band_hz[1], AUDIO_RATE / 2 * 0.9))
        channel = channels.StationChannel(channels.LiveStationSource(AUDIO_RATE), AUDIO_RATE, band)
        input(f"Measuring the background at both stations. Keep {args.name} away from them, then press Enter.")
        try:
            channel.calibrate(5.0)  # the 5 seconds just before Enter
        except channels.CalibrationError as e:
            raise SystemExit(str(e))
    speaker = conversation.LocalSpeaker(sounds, args.max_volume) if use_local else conversation.PageSpeaker(hub, sounds)

    server = Server(hub, args.host, args.http_port).start()
    shown = "127.0.0.1" if args.host in ("127.0.0.1", "localhost") else "<this computer's address>"
    print(f"\nYour screen:        http://127.0.0.1:{server.port}/")
    if not stations:
        print(f"{args.name}'s screen: http://{shown}:{server.port}/animal")
        if shown == "127.0.0.1":
            print("  (To use a tablet as the animal's screen, start again with --host 0.0.0.0 on a home network you trust.)")
    if answer == "watch":
        print(f"Put {args.name}'s screen where {args.name} can see it and you cannot. You will report which side "
              f"{args.name} goes to without knowing which word was there.")
    print(f"Transcript and log: {args.out}/   Stop with Ctrl+C.\n")

    def start(picker) -> None:
        if args.board == "mouse":
            hub.on_click = picker.click
        convo = conversation.Conversation(species, picker, channel, settings, speaker, args.out, hub, seed=args.seed)
        try:
            convo.run(args.rounds)
        finally:
            server.stop()
            if hasattr(channel, "source") and hasattr(channel.source, "close"):
                channel.source.close()
        print(f"\nSee what the log shows so far:  python -m animaltalk evidence {args.out}/conversation.jsonl")

    if args.board == "mouse":
        print("Practice mode: click the boxes on your screen. No headset is used.")
        start(conversation.ClickPicker())
    else:
        with CytonStream(args.port) as stream:
            if not signal_ok(stream, verbose=False):
                print("Warning: several electrodes have a poor signal. Run `check` for details.")
            start(conversation.HeadsetPicker(stream, SSVEPDecoder(cfg), args.confirm))


def cmd_evidence(args) -> None:
    _need_files(args.logs, "A conversation log is usually conversation/conversation.jsonl.")
    rows = evidence.load(args.logs)
    name = args.name or next((r["name"] for r in rows if r.get("name")), "the animal")
    print(evidence.report(rows, name))


def add_board_args(p) -> None:
    p.add_argument("--board", choices=["cyton", "sim"], default="sim")
    p.add_argument("--port", default="/dev/ttyUSB0", help="Cyton USB dongle serial port (Windows: COM3 etc.)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--mains", type=float, default=60.0, help="mains frequency to notch out (50 or 60)")


def main(argv=None) -> None:
    ap = PlainParser(prog="animaltalk", description=__doc__,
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

    bm = sub.add_parser("brainmodel", help="optional: check or test Meta's Universal Brain Model")
    bm.add_argument("action", nargs="?", choices=["check", "selftest"], default="check",
                    help="check = is it installed and usable here (default); selftest = run it with random "
                         "weights to confirm the software works (no download)")
    bm.set_defaults(func=cmd_brainmodel)

    co = sub.add_parser("compute", help="show CPU / GPU / TPU / quantum options and a speed test")
    co.add_argument("--windows", type=int, default=512)
    co.set_defaults(func=cmd_compute)

    an = sub.add_parser("animals", help="list every animal you can talk to, with sources")
    an.add_argument("--search", default="", help="filter by name, e.g. owl")
    an.add_argument("--group", default="", help="filter by group: mammal, bird, fish, reptile, insect...")
    an.add_argument("--key", choices=SPECIES, default=None, help="show details for one animal")
    an.set_defaults(func=cmd_animals)

    cv = sub.add_parser("converse", help="take turns with an animal in a small set of shared words")
    cv.add_argument("--board", choices=["cyton", "sim", "mouse"], default="sim",
                    help="cyton = the headset; mouse = practice by clicking; sim = pretend person and animal")
    cv.add_argument("--port", default="/dev/ttyUSB0", help="Cyton USB dongle serial port (Windows: COM3 etc.)")
    cv.add_argument("--seed", type=int, default=None)
    cv.add_argument("--mains", type=float, default=60.0, help="mains frequency to notch out (50 or 60)")
    cv.add_argument("--species", choices=SPECIES, default="dog")
    cv.add_argument("--name", default=None, help="the animal's name, used in the transcript")
    cv.add_argument("--answer", choices=["board", "watch", "stations"], default=None,
                    help="how the animal answers: board = it presses word tiles; watch = it goes left or right and "
                         "you report it; stations = microphones detect the side (experimental). "
                         "Default: board for mammals and birds, watch for the rest")
    cv.add_argument("--words", default=None, help=f"the animal's tiles, e.g. food,play,yes,no (from: {', '.join(vocab.WORD_BY_KEY)})")
    cv.add_argument("--offer", default=None, help="one or two things you can offer, e.g. food,play")
    cv.add_argument("--choice", default=None, help="the two options for 'which one?', e.g. play,outside")
    cv.add_argument("--wait", type=float, default=20.0, help="seconds to wait for the animal's answer")
    cv.add_argument("--confirm", type=int, default=2, help="matching readings needed before a box counts")
    cv.add_argument("--rounds", type=int, default=0, help="stop after this many readings (0 = until Ctrl+C)")
    cv.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    cv.add_argument("--voices", default=None, help="folder of your own recordings, one per word (food.wav, play.wav...)")
    cv.add_argument("--swap-tiles", action="store_true",
                    help="touch-screen board: show the two options of a 'which one?' question in random left/right order")
    cv.add_argument("--play", action="store_true", help="play words from this computer instead of the animal's tablet")
    cv.add_argument("--max-volume", type=float, default=audio_io.MAX_AMPLITUDE, help="volume cap, 0-1 (default 0.3)")
    cv.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets a tablet on your home network show the board")
    cv.add_argument("--http-port", type=int, default=8765)
    cv.add_argument("--sim-animal", choices=["smart", "side-habit", "random", "silent"], default="smart",
                    help="simulation only: what kind of pretend animal to talk to")
    cv.add_argument("--quiet", action="store_true", help="simulation only: print just the evidence summary")
    cv.add_argument("--out", default=None,
                    help="folder for the transcript and log (default: conversation/ for real sessions, "
                         "conversation_demo/ for --board sim)")
    cv.set_defaults(func=cmd_converse)

    ev = sub.add_parser("evidence", help="check a conversation log for signs the exchange is real")
    ev.add_argument("logs", nargs="+", help="conversation.jsonl file(s)")
    ev.add_argument("--name", default=None)
    ev.set_defaults(func=cmd_evidence)

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except HeadsetError as e:  # already written in plain English by acquisition.py
        raise SystemExit(str(e))
