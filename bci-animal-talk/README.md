# Animal Talk: a brain-computer interface for talking to animals

Uses an **OpenBCI Ultracortex Mark IV headset with the 8-channel Cyton board** to let a person "say" English phrases to an animal with their brain, and to hear the animal's activity back in English.

Supports **166 animals**: mammals, marine mammals, birds, reptiles, amphibians, fish, insects and spiders. Each one's cues are built from its measured hearing or vibration range, gathered by web research, with a source for every entry. For any animal not listed, there are group estimates (`any_mammal`, `any_bird`, `any_fish`, `any_reptile`, `any_amphibian`, `any_marine_mammal`). Snapping turtles and ant colonies have hand-tuned cue sets.

## How it works, in plain English

1. **You choose a phrase with your eyes and brain.** A screen shows four boxes, each flickering at its own speed:
   "Food is here.", "Hello, I'm here.", "All clear, you're safe." and "Stop. (Send nothing.)"
   When you stare at one box, the back of your brain (visual cortex) starts pulsing at that box's speed. This is called SSVEP, and it is one of the most reliable signals an 8-channel EEG can pick up.
2. **The Cyton reads your brain.** Eight electrodes on the Ultracortex send EEG to the computer at 250 samples per second.
3. **The software works out which box you're looking at.** It uses a method called CCA. If it isn't sure, it sends nothing. You also have to keep looking for two readings in a row before anything is sent.
4. **Your phrase becomes a signal the animal can sense.** Animals don't understand English, so each phrase is turned into a sound or vibration pattern made for that species:
   - **Snapping turtle:** low tones (120 to 300 Hz) through an underwater speaker or a vibration exciter on the tank. Turtles hear mainly low frequencies.
   - **Ants:** short vibration pulses (700 to 1500 Hz) through a small exciter touching the nest surface. Many ants sense vibration through their legs, and some species communicate by "stridulating" (making squeaks you can feel).
5. **The animal learns what each signal means.** This is the honest key point: an animal learns a signal the way a dog learns a whistle. You always play "Food is here." right before food appears, and over time the animal connects the two. Each phrase lists the training it needs (see `species.py`, or run the `cues` command).
6. **The animal "talks back" in English.** A microphone, hydrophone or vibration sensor records the animal, and the software describes the activity in English, such as "The turtle is moving a little." or "The colony is signaling strongly. They may be alarmed or recruiting."

## What this can and can't do

- **It can:** let you send a small set of signals hands-free, using only your brain, and turn the animal's sounds and movement into simple English descriptions. With training, the animal can learn to respond to your signals.
- **It can't:** read your thoughts or words, or translate an animal's "language". EEG from 8 electrodes can only reliably pick out a few choices like these four boxes. The listening side measures how active the animal is, not what it means.

## Which animals?

```bash
python -m animaltalk animals                 # all of them, grouped
python -m animaltalk animals --group bird    # just birds
python -m animaltalk animals --search owl    # by name
python -m animaltalk animals --key dog       # cue details and sources for one animal
```

For each animal, the three phrases become tones inside its measured hearing range, centered on its most sensitive frequencies where those are known. Each phrase also has its own rhythm, so the animal can tell them apart by pattern as well as pitch. The ranges live in `animaltalk/data/animals.json`. To add an animal, add one entry with its range and a source.

**Why not every animal on Earth?** About 1.5 million animal species have been described, and hearing has been measured for only a few hundred. The catalog includes an animal only when a published range was found, and the research results were curated by hand: entries that described sounds an animal makes (not senses), or that contradicted themselves, were dropped. Some limits:
- **Animals not in the catalog:** use the group estimate (for example `--species any_bird`). It takes the middle of the measured species in that group and says clearly that it's an estimate. There is no estimate for insects and spiders, because they vary too much.
- **Ultrasonic hearers** (bats, mice, dolphins, bush-crickets): ordinary speakers only reach the bottom of their hearing. The tool warns you and suggests an ultrasonic speaker. Two moths hear *only* ultrasound and are listed as out of reach.
- **Snapping turtles:** no measurement was found, so they use the closest measured relative, the red-eared slider.
- **Ants:** the range (250 to 4000 Hz) comes from one studied species, *Crematogaster scutellaris*.
- **Fish ranges** are mostly the frequencies tested in each study, so real hearing may reach a little further.
- **Animals that don't use sound or vibration much** (many insects, octopuses): this approach would need light or scent cues instead.

## Hardware

| Part | Notes |
|---|---|
| OpenBCI Ultracortex Mark IV | 8 electrodes |
| OpenBCI Cyton board + USB dongle | 8 channels, 250 Hz |
| Monitor at 60 Hz | Shows the flickering boxes |
| Turtle: underwater speaker or a tactile exciter on the tank | Keep the volume low |
| Ants: small tactile/vibration exciter (bass shaker) touching the nest or foraging surface | Very low amplitude |
| Optional: hydrophone, contact mic or geophone | For the "listen" side |

**Electrode placement:** the default Ultracortex layout is Fp1, Fp2, C3, C4, P7, P8, O1, O2. For best results, move the electrode nodes toward the back of the head: PO7, PO3, POz, PO4, PO8, O1, Oz, O2. Put the reference and ground clips on the earlobes.

## Setup

```bash
cd bci-animal-talk
pip install -r requirements.txt
pip install sounddevice     # optional: plays cues live and records the animal
python -m pytest            # check everything works
```

## Use, step by step

Every command works without the headset too: leave out `--board cyton` and it uses a simulated brain (and a simulated animal).
On Windows, the port is something like `COM3`. In 50 Hz power regions (Europe, most of Asia and Africa), add `--mains 50`.

**1. Check the electrodes.** It tells you in plain English if any electrode isn't touching properly.

```bash
python -m animaltalk check --board cyton --port /dev/ttyUSB0
```

**2. Calibrate to your brain (once per person, about 2 minutes).** Open `stimulus/index.html` full screen on the 60 Hz monitor, then follow the prompts: look at each box in turn, then at the middle of the screen. Your settings are saved to `calibration.json` and used automatically after that.

```bash
python -m animaltalk calibrate --board cyton --port /dev/ttyUSB0
```

**3. Talk.** `--play` sends each phrase straight to the speaker or vibration exciter, with a volume cap (`--max-volume`, default 0.3). `--listen-after 10` records the animal for 10 seconds after each phrase and tells you its reply in English.

```bash
python -m animaltalk talk --species snapping_turtle --board cyton --port /dev/ttyUSB0 --play --listen-after 10
python -m animaltalk talk --species ant_colony     --board cyton --port /dev/ttyUSB0 --play --listen-after 10
```

Everything is logged to `session/session.jsonl` as a training record.

**4. Check whether the animal is learning.** This compares how often the animal reacts after each phrase with how often it reacts when you send nothing (choose "Stop." sometimes to measure that).

```bash
python -m animaltalk report --species snapping_turtle session/session.jsonl
```

**Extra:** export every cue to practice training without the headset, or describe any recording of the animal:

```bash
python -m animaltalk cues   --species snapping_turtle --out cues/
python -m animaltalk listen --species snapping_turtle --wav tank_recording.wav
```

## Extra computing power: GPUs, TPUs, supercomputers and quantum computers

```bash
python -m animaltalk compute      # shows what this machine has, with a speed test
```

**The honest starting point:** reading your brain signals live needs very little computing. A normal laptop decodes thousands of times faster than real time, so the headset, not the computer, is the limit. Bigger computers help with two other jobs:

**1. Bulk decoding (GPU, TPU, supercomputer).** Re-processing hours of recorded sessions, or tuning settings across many people. `animaltalk/compute.py` decodes many readings in one batch. Install JAX (`pip install jax`) and the same code runs on an NVIDIA GPU or a Google TPU when one is present, and on the CPU otherwise. Free places to get a GPU or TPU include Google Colab and Kaggle notebooks. Researchers can also apply for free supercomputer time through programs such as ACCESS in the US. Check each service for its current limits.

**2. Teaching it what the animal's sounds mean (quantum computer).** The basic `listen` only says how active the animal is. `learn` goes further: give it folders of labelled recordings and it learns to tell behaviors apart.

```
recordings/
  feeding/   clip1.wav, clip2.wav ...
  resting/   ...
  alarm/     ...
```

```bash
python -m animaltalk learn --demo                                   # try it with built-in synthetic sounds
python -m animaltalk learn --species snapping_turtle --data recordings/ --kernel both
python -m animaltalk talk  --species snapping_turtle --listen-after 10 --model behavior_model.json
```

`--kernel both` trains two versions and tells you how each scored on recordings it had not seen:
- **classical:** a standard method on an ordinary computer.
- **quantum:** each recording is loaded into a 4-qubit quantum circuit, and two recordings count as similar when their quantum states overlap. By default this runs on a free quantum simulator on your own computer (Qiskit).

To run on a **real quantum computer for free**, IBM's Open Plan gives 10 minutes of quantum computer time every 28 days. Create an account at quantum.ibm.com, then in your own terminal:

```bash
pip install qiskit-ibm-runtime
python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(token='YOUR_KEY')"
python -m animaltalk learn --data recordings/ --kernel quantum --quantum-device ibm
```

Keep your key out of code and chat. The real-hardware path uses the same circuit code that is tested against the simulator, but it has not been run on IBM hardware from this project, so treat the first run as a trial. Keep the training set small (about 20 recordings is 400 circuits) to stay inside the free minutes.

**What to expect from quantum:** today's quantum computers do not beat ordinary ones on small problems like this. On the built-in demo sounds the classical version scores 100% and the simulated quantum version 92%. It's included as a working experiment you can measure, not as a speed-up.

## Animal welfare

- Start quiet and stay quiet. Loud or sudden sounds and vibrations stress turtles and can trigger alarm behavior in ant colonies.
- Only use each signal for what it promises. If "Food is here." isn't followed by food, the animal unlearns it.
- Don't repeatedly trigger alarm-like vibration in an ant nest.
- Snapping turtles bite hard. Keep hands clear of the tank while working.

## Code map

| File | What it does |
|---|---|
| `animaltalk/acquisition.py` | Reads the Cyton through BrainFlow, or simulates EEG |
| `animaltalk/quality.py` | Checks each electrode (unplugged, maxed out, noisy) |
| `animaltalk/calibration.py` | Tunes the decoder to each person |
| `animaltalk/audio_io.py` | Live playback with a volume cap, recording, and a simulated animal |
| `animaltalk/training.py` | Training report: is the animal learning each signal? |
| `animaltalk/compute.py` | Batch decoding on CPU, GPU or TPU |
| `animaltalk/behavior.py` | Learns the animal's behaviors from recordings (classical or quantum kernel) |
| `animaltalk/data/animals.json` | The researched catalog of hearing ranges, with sources |
| `animaltalk/signal.py` | Cleans the EEG (removes mains hum, keeps 5 to 40 Hz) |
| `animaltalk/ssvep.py` | Works out which box you're looking at (CCA) |
| `animaltalk/species.py` | English phrases, the cue for each species, and the English descriptions |
| `animaltalk/output.py` | Turns a cue into a sound/vibration `.wav` |
| `animaltalk/listen.py` | Turns animal recordings into an English description |
| `stimulus/index.html` | The flickering phrase boxes |

## Next steps

- Add more phrases (6 to 8 boxes is possible with 8 channels, at lower accuracy).
- Collect real labelled recordings for `learn`. The demo sounds are synthetic.
- Ultrasonic output (192 kHz sound card) for bats, rodents, dolphins and moths.
- Add light-flash cues for animals that see better than they hear.
