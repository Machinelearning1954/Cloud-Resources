# Animal Talk: a brain-computer interface for talking to animals

Uses an **OpenBCI Ultracortex Mark IV headset with the 8-channel Cyton board** to let a person "say" English phrases to an animal with their brain, and to hear the animal's activity back in English.

It has two modes:
- **Conversation mode** (new): you and the animal share a small set of words. You say them with your brain. The animal answers, and can start the conversation itself, by pressing or going to a word. Everything is written down as an English transcript. See [Have a conversation](#have-a-conversation).
- **Basic mode:** you send a phrase, and the program describes how active the animal is afterwards.

Supports **165 animals**: mammals, marine mammals, birds, reptiles, amphibians, fish, insects and spiders. Each one's cues are built from its measured hearing or vibration range, gathered by web research, with a source for every entry. For any animal not listed, there are group estimates (`any_mammal`, `any_bird`, `any_fish`, `any_reptile`, `any_amphibian`, `any_marine_mammal`). Snapping turtles and ant colonies have hand-tuned cue sets.

## How it works, in plain English

1. **You choose a phrase with your eyes and brain.** A screen shows four boxes, each flickering at its own speed:
   "Food is here.", "Hello, I'm here.", "All clear, you're safe." and "Stop. (Send nothing.)"
   When you stare at one box, the back of your brain (visual cortex) starts pulsing at that box's speed. This is called SSVEP.
2. **The Cyton reads your brain.** Eight electrodes on the Ultracortex send EEG to the computer at 250 samples per second.
3. **The software works out which box you're looking at.** It uses a method called CCA. If it isn't sure, it sends nothing. You also have to keep looking for two readings in a row before anything is sent.
4. **Your phrase becomes a signal the animal can sense.** Animals don't understand English, so each phrase is turned into a sound or vibration pattern made for that species:
   - **Snapping turtle:** low tones (120 to 300 Hz) through an underwater speaker or a vibration exciter on the tank. Turtles hear mainly low frequencies.
   - **Ants:** short vibration pulses (700 to 1500 Hz) through a small exciter touching the nest surface. Many ants sense vibration through their legs, and some species communicate by "stridulating" (making squeaks you can feel).
5. **The animal learns what each signal means.** This is the honest key point: an animal learns a signal the way a dog learns a whistle. You always play "Food is here." right before food appears, and over time the animal connects the two. Each phrase lists the training it needs (see `species.py`, or run the `cues` command).
6. **The animal "talks back" in English.** A microphone, hydrophone or vibration sensor records the animal, and the software describes the activity in English, such as "The turtle is moving a little." or "The colony is signaling strongly. They may be alarmed or recruiting."

## Have a conversation

This is an attempt at a small two-way conversation: you and the animal share a few words. It has not yet been tried with a real animal (see [The honest limits](#the-honest-limits)). Each word has its own sound and its own picture. You say a word with your brain. The animal says a word by touching it or going to it. Either of you can start.

**The words:** FOOD, HELLO, ALL CLEAR, YES, NO, PLAY, OUTSIDE, PET ME, WATER and ALL DONE. Start with two to six. A word only keeps its meaning if what it promises always follows, so "FOOD" must always be followed by food.

**How you speak.** Your screen shows four flickering boxes, for example "Do you want food?", "Which one: play or outside?", "Say something" and "Rest". Look at a box and the headset picks it. The word's sound plays and its picture appears on the animal's screen.

**How the animal speaks.** There are three ways. The program picks the usual one for the species, and you can change it with `--answer`.

| Way | Usual for | How it works |
|---|---|---|
| `board` | Dogs, cats, horses, parrots and other mammals and birds | A tablet or touch screen shows a tile for each word. The animal presses one with its nose, paw or beak. It can press at any time, which is how it starts a conversation. |
| `watch` | Reptiles, amphibians, fish, insects | The animal's screen shows a word picture on the left or the right. The animal goes to a side. You report which side with the headset, without being shown which word was on which side. This hides the word, but it does not fully stop steering (see [The honest limits](#the-honest-limits)). |
| `stations` | Experimental | Two microphones or vibration sensors work out which side the animal went to. This has never been tried on real equipment. |

**What a conversation looks like** (this one is from the built-in simulation):

```
[00:00:12] You: Do you want food?
[00:00:14] Rex: YES  (pressed the tile after 3 s)
[00:00:20] (You gave food. Rex took it.)
[00:00:23] Rex: PLAY  (pressed the tile on its own)
[00:00:29] You: Yes. OK.
[00:00:35] (You started a game. Rex joined in.)
[00:00:47] You: Which one: play or outside?
[00:00:52] Rex: OUTSIDE  (pressed the tile after 4 s)
```

### Try it

```bash
# 1. Watch a pretend conversation (no headset, no animal, takes a few seconds; its log goes to conversation_demo/)
python -m animaltalk converse

# 2. Practice with the real screens by clicking the boxes with a mouse (no headset)
python -m animaltalk converse --board mouse --species dog --name Rex

# 3. The real thing, with the headset
python -m animaltalk converse --board cyton --port /dev/ttyUSB0 --species dog --name Rex --swap-tiles

# 4. See what the conversations so far actually show
python -m animaltalk evidence conversation/conversation.jsonl
```

Steps 2 and 3 print two web addresses. Open the first one full screen in front of you: it shows your flickering boxes and the transcript. Open the second one on the animal's screen, and tap **Start** on it once before the session. That lets the page make sound. Until then no word sounds play, and every offer will look as if the animal ignored it.

- **A tablet as the animal's screen:** add `--host 0.0.0.0`, then open `http://<your computer's address>:8765/animal` on the tablet. Only do this on a home network you trust.
- **Your own voice:** record one file per word (`food.wav`, `play.wav` and so on) and add `--voices my_words/`. Animals such as dogs know your voice better than a tone.
- **A slow animal:** add `--wait 120` to give it two minutes to answer instead of 20 seconds.
- **Watch mode, left and right:** in `watch` mode, LEFT and RIGHT are your own left and right as you face the tank. The program cannot check how the animal's screen is placed. Before a real session, decide which side of the tank is your LEFT, place the animal's screen so that its LEFT is on your LEFT, and check the setup with an animal whose answer you already know. If the two lefts are mirror images, every answer is reversed, and the results will look like the animal never learns.
- **`--swap-tiles`:** for a touch screen. It shows the two options of a "which one?" question in a random left or right order: equal numbers on each side in every block of four, in random order within the block. Within a block the last side can be worked out from the first three, so it is not unpredictable. Without it the program can't tell a real choice from a habit of pressing one side.

### Is it a real conversation? The four signs

Animals are very good at looking as if they understand (a horse called Clever Hans famously "did sums" by reading his owner's face). So the program keeps score, and only ticks a sign when the numbers back it up.

| Sign | What it means | How it is checked |
|---|---|---|
| 1. Answers your questions | It says yes to your questions more often than it reacts to a plain greeting | It says YES to offers much more often than it does after a plain "Hello" (the greeting is played on a side too in `watch` and `stations`). On a touch screen only the YES tile counts. |
| 2. Chooses on purpose | It picks the thing, not the side | It keeps picking the same option when the two options swap sides. Until there are enough answers to tell, it says "not yet enough". |
| 3. Means what it says | It takes what it asks for | Cannot be ticked yet (see below). The report shows where its take rate sits against 80%. |
| 4. Starts conversations | It speaks without being asked | It uses words on its own and takes what it asks for. Cannot be ticked yet (see below). Requests you turn down are shown next to the count. |

**Signs 3 and 4 cannot be ticked yet.** Many animals take food whenever it is offered, so taking food is not proof that an animal means it. To tell the two apart, the program would need to know how often the animal takes food that was given without being asked for. It does not record that yet. So for now the most a session can score is 2 of 4. Sign 4 also needs at least 10 unprompted requests with follow-ups before it is judged.

**Sign 2 needs the options to swap sides.** It is only ticked when the favourite option has been on both sides. A fixed touch screen (without `--swap-tiles`) can show at most 1 of 4 for an animal that understands.

**Sign 1 needs a YES tile.** On a touch screen the animal says yes by pressing a YES tile. Without one, the program cannot test this sign. Pressing the offered word's own tile is not counted as a yes, because an animal can simply repeat the word it hears. Even with a YES tile, sign 1 does not yet rule out an animal that reacts to the sound of the offered word itself.

Expect real conversation to take weeks of short daily sessions. In the simulation, a pretend animal that understands passes signs 1 and 2 in all 12 runs checked on each channel (with `--swap-tiles`). A pretend animal that understands nothing (one that picks a side at random, one that always goes to the same side, or a silent one) ticked a sign by chance in a small number of runs (2 of 80 in one check and 3 of 360 in another, always sign 2), so a tick by chance is rare but possible. The silent one never ticked.

### Reptiles

Conversation mode works with every reptile in the list, and each one uses the `watch` way of answering unless you choose another:

`snapping_turtle`, `red_eared_turtle`, `sea_turtle`, `hermann_tortoise`, `tokay_gecko`, `green_anole_lizard`, `royal_python`, `stokes_sea_snake`, `american_alligator`, and `any_reptile` for any other reptile (bearded dragon, box turtle, iguana and so on).

Hermann's tortoise's hearing range (10 to 182 Hz) comes from one small behavioural test (Gagno 2013), so it is weak evidence.

```bash
python -m animaltalk converse --species hermann_tortoise --name Sheldon                 # pretend run
python -m animaltalk converse --board cyton --port /dev/ttyUSB0 --species snapping_turtle --name Shelly --wait 120
```

What research says, and how the program uses it. **None of the claims in this section has been checked against its source, and the repository has no citations for them.** Each one is marked as not yet checked. Treat them as leads to verify, not as settled facts.

- **Turtles and tortoises may be able to do this kind of task (not yet checked).** Reports describe pond turtles and tortoises learning to pick one of two pictures for food. The starting pair for reptiles is two pictures, FOOD and ALL CLEAR, as a design choice.
- **Use the pictures, not the sounds (design choice; not yet checked).** Reports suggest turtles learn sound cues much more slowly than pictures. The sound still plays, but treat the picture as the real word.
- **Make the pictures very different (design choice; not yet checked).** A lizard study is reported to have found light against dark easier to learn than patterns. FOOD is a bright yellow circle and ALL CLEAR is a dark blue bar, so they differ in brightness, colour and shape.
- **Reptiles may get side habits (not yet checked).** Many turtles are said to prefer one side. That is why the program swaps the sides, and why sign 2 only counts when the favourite word has been on both sides.
- **A tortoise may be able to use a touch screen (not yet checked).** Red-footed tortoises are reported to have learned one. To try it: `--answer board --words food,calm,yes --offer food --choice food,calm --swap-tiles`. Keep the `yes` tile: without it, sign 1 cannot be tested.
- **Go slowly.** Reptiles move slowly and eat little, so plan on a handful of questions a day. Work when the animal is warm and active. In `watch` mode the program waits for your report for ten times the `--wait` setting, and at least 10 minutes. If you have not reported by then, the round is logged as "could not tell" and does not count.

What is not known:

- **Snapping turtles:** no learning study and no hearing measurement was found for the common snapping turtle. The program listens and plays cues between 50 and 1000 Hz. That is wider than the red-eared slider's measured range of 68 to 840 Hz (Heffner and Heffner 2007, the source the catalog cites for it; not re-checked here), so the top end has no measurement behind it.
- **Snakes:** no study of this kind was found for snakes. They also eat rarely, so food is a poor reward. Treat snakes as an open experiment.
- **Alligators and sea turtles** are in the list because their hearing has been measured. Working with them is a job for trained keepers.

Safety: keep the screen outside the tank or enclosure, keep your hands away from a snapping turtle's head, and wash your hands after touching a reptile or its water.

### The honest limits

- **It is a shared set of signals, not language.** Studies of dogs trained with word buttons have been reported. They have not been checked for this README, so no result is claimed here. Even where a dog responds to a single word, that is a signal, not a sentence or a conversation. No device translates animal sounds into sentences.
- **It has not been tried with a real animal or a real headset.** Everything here was tested with simulated brain signals, pretend animals and a web browser.
- **You are the judge.** "Took it" and "ignored it" are your reports, and in `watch` mode so is the side. In `watch` mode the watcher is not shown which word is on which side, before or after reporting, so the transcript does not say it. The side of each round is kept in the session log (`conversation.jsonl`), and the evidence checks read it there. That is not a full blind. The word's sound comes from the left or right speaker of the animal's tablet, so anyone who can hear it can tell the side. Sides also come in shuffled blocks of four, so a watcher who has heard the earlier sides can work out the later ones. Keep the tablet out of earshot, and keep the log out of sight until the session is over.
- **The layout is one web address away.** The animal's page reads the word positions from `/animal-state`. By default only this computer can reach it. With `--host 0.0.0.0`, anyone on the same network who types that address can read where the words are, so do not use that option for `watch` mode.
- **The headset is slow and imperfect.** With dry electrodes, expect each pick to take six seconds or more, and expect mistakes. That is why a box needs two matching readings before it counts.
- **Ant colonies:** no study was found showing ants learn that a vibration means food. Conversation mode runs for `ant_colony`, but it is a pure experiment.

## What this can and can't do

- **It can:** let you say a small set of words hands-free, using only your brain; let the animal answer or start with its own words; keep an honest score of whether the animal really understands; and turn the animal's sounds and movement into simple English descriptions.
- **It can't:** read your thoughts or words, or translate an animal's "language". EEG from 8 electrodes can only reliably pick out a few choices like these four boxes. The animal can only say the words it has been taught.

## Which animals?

```bash
python -m animaltalk animals                 # all of them, grouped
python -m animaltalk animals --group bird    # just birds
python -m animaltalk animals --search owl    # by name
python -m animaltalk animals --key dog       # cue details and sources for one animal
```

For each animal, the three phrases become tones inside the part of its measured hearing range that ordinary speakers can play (up to 18 kHz), centred on its most sensitive frequencies where those are known. `animals --key` shows the measured hearing range and, separately, the range the cues use. Each phrase also has its own rhythm, so the animal can tell them apart by pattern as well as pitch. The ranges live in `animaltalk/data/animals.json`. To add an animal, add one entry with its range and a source.

**How accurate is the list?** The recheck log (`animaltalk/data/recheck_log.json`) covers 124 of the 165 entries. Of those, 25 were matched to their cited source by one reader and have not been second-checked. For 13 a correction is proposed but not confirmed, because their sources could not be reached, so the proposed changes are not applied. The other 86 have not been checked. The remaining 41 entries are not in that log, so this README makes no claim about how accurate they are. The full status of each entry is in `animaltalk/data/recheck_log.json`. Run `animals --key <name>` to see the source for any entry.

**Why not every animal on Earth?** About 1.5 million animal species have been described, and hearing has been measured for only a few hundred. The catalog includes an animal only when a published range was found, and the research results were curated by hand: entries that described sounds an animal makes (not senses), or that contradicted themselves, were dropped. Some limits:
- **Animals not in the catalog:** use the group estimate (for example `--species any_bird`). It takes the middle of the measured species in that group and says clearly that it's an estimate. There is no estimate for insects and spiders, because they vary too much.
- **Ultrasonic hearers** (bats, mice, dolphins, bush-crickets): ordinary speakers only reach the bottom of their hearing. The tool warns you and suggests an ultrasonic speaker. Two moths hear *only* ultrasound and are listed as out of reach.
- **Snapping turtles:** no measurement was found. Their cues use 50 to 1000 Hz, which is wider than the red-eared slider they are based on (68 to 840 Hz), so the upper end has no measurement behind it.
- **Ants:** the range (250 to 4000 Hz) comes from one studied species, *Crematogaster scutellaris*.
- **Fish ranges** are mostly the frequencies tested in each study, so real hearing may reach a little further.
- **Animals that don't use sound or vibration much** (many insects, octopuses): this approach would need light or scent cues instead.

## Hardware

| Part | Notes |
|---|---|
| OpenBCI Ultracortex Mark IV | 8 electrodes |
| OpenBCI Cyton board + USB dongle | 8 channels, 250 Hz |
| Monitor at 60 Hz | Shows the flickering boxes |
| Conversation mode: a tablet or second screen for the animal | Shows the word pictures or tiles. Protect it from water, claws and beaks |
| Turtle: underwater speaker or a tactile exciter on the tank | Keep the volume low |
| Ants: small tactile/vibration exciter (bass shaker) touching the nest or foraging surface | Very low amplitude |
| Optional: hydrophone, contact mic or geophone | For the "listen" side |

**Electrode placement:** the default Ultracortex layout is Fp1, Fp2, C3, C4, P7, P8, O1, O2. For best results, move the electrode nodes toward the back of the head: PO7, PO3, POz, PO4, PO8, O1, Oz, O2. Put the reference and ground clips on the earlobes.

**Your own safety and comfort:**
- **Flickering light can trigger seizures in people with photosensitive epilepsy.** Don't use this if that applies to you or to anyone who can see the screen.
- Dry electrodes start to hurt after a while. Keep sessions under about 30 minutes.
- Calibrate again each time you put the headset on. Moving the headset changes the signal.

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

## Meta's Universal Brain Model (optional: reads human brains only)

Meta's FAIR lab released a large "foundation model" for brain recordings, described in its repository (`facebookresearch/universal-brain`). Meta's description says it was trained on about 113,000 hours of human recordings (EEG, MEG, intracranial EEG, fMRI and fNIRS), and that it ranks first on every kind of recording in its NeuralBench benchmark (74 tasks). Neither figure has been checked against the source, so treat both as not yet checked.

**Read this before you use it:**
- **It cannot read an animal.** It was trained only on human brains.
- **It is not used by the default decoder.** The decoder in this project (SSVEP with CCA) needs only the 20 windows that calibration records. A model like this would need many labelled recordings to learn from, which calibration does not give it.
- **The percentages in the social-media posts about it are not accuracy.** Meta's chart shows each model's score as a share of the best model's score on each task. It does not show how often the model is right.
- **It is too slow for live conversation as it stands.** It reads 8-second windows, and its filter needs about 33 seconds of recording around each window.
- **Licence:** the code is MIT, but the weights are CC BY-NC 4.0, which allows non-commercial use only.

**Setup** (needs Python 3.12 or newer and several GB, because it includes PyTorch):

```bash
pip install "universal-brain==0.1.1"
python -m animaltalk brainmodel          # check it: is it installed, and what is downloaded?
python -m animaltalk brainmodel selftest # run it with random weights: confirms the software works, no download
```

The weights (sizes `xtiny`, `tiny`, `small`, `base`) download from Hugging Face the first time they are used.

**What this project adds:** `animaltalk/brain_model.py` turns the Cyton's 8 channels into the model's inputs: the same cleaning steps, the same 200 Hz rate, and electrode positions for the recommended layout. On a synthetic recording it matches Meta's own processor (correlation 1.0; the largest difference is float16 rounding). The test suite checks this whenever the package is installed.

**What has not been done:** the weights could not be downloaded in the environment this was built in, so the real model has not been run on any real brain recording. Nothing here measures whether it decodes your box choices better than the CCA decoder. Testing that properly would need the weights, several minutes of labelled SSVEP recordings from your headset, and a comparison on windows held back from training.

## Animal welfare

- Keep sessions short, and stop if the animal walks away, hides or seems stressed. "No answer" is an answer.
- Never hold back food or water to make an animal "talk". Use part of its normal meal as the reward.
- Start quiet and stay quiet. Loud or sudden sounds and vibrations stress turtles and can trigger alarm behavior in ant colonies.
- Only use each signal for what it promises. If "Food is here." isn't followed by food, the animal unlearns it.
- Don't repeatedly trigger alarm-like vibration in an ant nest.
- Snapping turtles bite hard. Keep hands clear of the tank while working.

## Code map

| File | What it does |
|---|---|
| `animaltalk/conversation.py` | Runs the conversation: whose turn it is, what was said, the transcript |
| `animaltalk/words.py` | The shared words, each with a sound and a picture |
| `animaltalk/menu.py` | The four-box menus you choose from |
| `animaltalk/channels.py` | The three ways an animal can answer, and the pretend animals |
| `animaltalk/evidence.py` | The four signs: is it a real conversation? |
| `animaltalk/server.py`, `animaltalk/web/` | Your screen and the animal's screen |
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
| `animaltalk/brain_model.py` | Optional: prepares the headset's data for Meta's Universal Brain Model (human brains only) |
| `animaltalk/output.py` | Turns a cue into a sound/vibration `.wav` |
| `animaltalk/listen.py` | Turns animal recordings into an English description |
| `stimulus/index.html` | The flickering phrase boxes |

## Next steps

- Try conversation mode with a real headset and a real animal, starting with two words.
- Re-check the 99 catalog entries not yet confirmed (13 proposed corrections and 86 unchecked; see `animaltalk/data/recheck_log.json`), and add more reptiles.
- Add more phrases (6 to 8 boxes is possible with 8 channels, at lower accuracy).
- Collect real labelled recordings for `learn`. The demo sounds are synthetic.
- Ultrasonic output (192 kHz sound card) for bats, rodents, dolphins and moths.
- Add light-flash cues for animals that see better than they hear.
