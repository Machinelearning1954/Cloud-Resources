# 🎬 Yardi Movies Director

A free, self-hosted AI studio for movies, videos, pictures, music and
voiceovers. Describe a scene, a song or a script, call "Action!", collect your
takes on the reel, then cut them into one finished movie.

**No credits are needed for anything.** There are no accounts, no
subscriptions, no paywalled models and no credit meter anywhere in the code,
and the app never calls a paid service. Everything runs on **your own
hardware** with open-weights models, so the only limits are your machine and
your electricity.

## What you can do

- **Text to image** and **text to video** with any of the picture and video models below.
- **Music**: describe a style and get a track of up to 2 minutes, with
  optional sung lyrics, from ACE-Step.
- **Voiceovers**: type a script, pick one of six voices and a pace, and Kokoro
  narrates it. This one needs no GPU.
- **Movies**: press "Add to movie" on stills and clips, choose a voiceover and
  a soundtrack, set the music volume and press "Cut movie". You get one MP4
  with the takes in order and the sound mixed in. Stills hold for 3 seconds.
  Each clip can be moved earlier or later. A still can be held 1 to 15 seconds, and
  a video can be trimmed with a start and a length. Tick "Open with a title card"
  to put the title on screen first, and add end credits to close the film.
- **Finish the sound**: the movie cut has a "Sound finish" section. "Duck music
  under the voice" turns the soundtrack down while the voiceover is heard and
  brings it back afterwards, and a slider sets how far. "Fade music in" and
  "Fade music out" take 0 to 5 seconds, so a looped track no longer stops dead on
  the last frame. The voiceover waits for the title card to end unless you type
  a start time. "Mute the clips' own sound" leaves only the voiceover and the
  soundtrack. "Level the film" brings the finished mix to -16 LUFS for a film
  with speech or -14 LUFS for a music video, and the film's card shows the
  loudness and true peak measured on the finished file.
  See [Sound finish](#sound-finish).
- **Finish the picture**: the movie cut has a "Picture finish" section. "Between
  clips" joins the clips with a crossfade, a dip to black or white, a dissolve, a
  wipe, a slide, a circle or a pixelize, lasting 0.2 to 2 seconds. "Fade film in"
  and "Fade film out" take the whole film from black and back to black, with its
  sound. "Look" gives every clip one grade: vintage, strong contrast, warm, cool,
  rich, muted or black and white. You can add a `.cube` colour file of your own,
  and a small picture shows the first clip with the look on it before you cut.
  See [Picture finish](#picture-finish).
- **Bring your own song and footage**: press "Add your own" above the reel and
  choose one or more files from this computer. A song joins the reel as a music
  take, footage as a video take and a picture as an image take. From there they
  work like any other take: "Use as soundtrack", "Master", "Add to movie",
  "Continue" and "Cut to the beat" all apply. Tick "Sound I add is a voiceover"
  first when the sound is speech, and it joins as a voice take instead.
  See [Your own files](#your-own-files) for the formats and limits.
- **Animate a picture**: press "Animate" on any image take, or upload your own
  picture, and Wan 2.2, LTX-2 or LTX-Video uses it as the first frame of the clip.
- **Arena battles**: tick "Arena battle" in Video or Image mode and two of your
  models, picked at random, make the same scene with the same seed. Their
  names stay hidden until you vote A, B or tie, and your votes build your own
  leaderboard. See [Arena](#arena).
- **Direct the shot**: camera-direction chips and a "Look" preset are added to
  your scene description.
- **Context box**: type, speak, or both in the same box, extra notes (mood, setting, who is in it, style).
  They are added after the scene for pictures, video and music, and the take card
  shows them. Voiceovers speak the scene only, so the box is hidden there.
  See [Context and speech](#context-and-speech).
- **Beat maker**: on the Music tab, pick one of twelve styles (boom bap, trap, dark trap, drill, G-funk, bounce,
  smooth melodic, lo-fi, reggae one-drop, dancehall, afrobeats or house; seven of them carry a bell melody), a tempo and a length, and press "Make beat". Drums and bass
  are synthesised on the spot, with no model and nothing to install. A beat can be
  mastered and used as a movie soundtrack like any other track.
  Open "Edit the pattern" to write your own: a grid of seven sounds (kick, snare,
  clap, hat, open hat, bass, melody) by sixteen steps. Press a square to turn that
  sound on at that step. Your pattern plays with the chosen style's tempo and swing.
- **Cut to the beat**: add a soundtrack to a movie and tick "Cut to the beat". The
  studio finds the tempo of the track and makes every clip run for a whole number
  of beats, so the picture changes on the beat. The film's card shows the tempo it
  found. A track with no steady beat keeps the clips' own lengths and says so.
  Beats from the beat maker use the tempo they were made at. For other tracks the
  tempo is detected, which is reliable on a plain steady pulse and can fail on
  swung or syncopated rhythms.
- **Master your sound**: press "Master vocal" on a voice take or "Master" on a music
  take. Voices get the usual studio chain (rumble cut, compressor, de-esser,
  presence lift) at -16 LUFS. Music gets a streaming master at -14 LUFS, the level
  Spotify and YouTube normalise to. Both keep true peak under -1 dBTP, and the card
  shows the measured loudness. It runs in ffmpeg, so there is nothing to install.
- **Continue a shot**: press "Continue" on a finished video take. Its last frame
  becomes a picture and the start frame of your next shot.
- **Work the reel**: filter by video or image, open stills full size, download,
  reuse a take (scene, look, direction chips, length, aspect, negative prompt,
  seed and context all come back), cancel queued takes, delete finished ones.
  A deleted take can be brought back with Undo for 30 seconds.
- Ctrl + Enter in the scene box calls "Action!".

## Models

| Use   | Model            | Licence (as listed) | Default weights                    |
|-------|------------------|---------------------|------------------------------------|
| Image | Z-Image Turbo    | Apache 2.0          | `Tongyi-MAI/Z-Image-Turbo`         |
| Image | Qwen-Image-2512  | Apache 2.0          | `Qwen/Qwen-Image-2512`             |
| Image | FLUX.2 klein 4B  | Apache 2.0          | `black-forest-labs/FLUX.2-klein-4B`|
| Video | Wan 2.2          | Apache 2.0          | `Wan-AI/Wan2.2-TI2V-5B-Diffusers`  |
| Video | LTX-2 (with audio)| LTX-2 Community License | `Lightricks/LTX-2`            |
| Video | LTX-Video (v0.9.x)| Code Apache 2.0; weights licensed separately | `Lightricks/LTX-Video` |
| Music | ACE-Step 1.5      | Open weights; see model card | `ACE-Step/acestep-v15-xl-turbo-diffusers` |
| Voice | Kokoro            | Apache 2.0          | `hexgrad/Kokoro-82M`               |

> **Check each licence on the model card before commercial use.** The Apache
> 2.0 entries are the ones this project was specified with and were not
> re-verified against the model cards. The two Lightricks entries follow the
> [LTX-Video README](https://github.com/Lightricks/LTX-Video#license): the
> repository's code is Apache 2.0, the model weights are licensed separately,
> and LTX-2's weights are under the LTX-2 Community License. The app itself
> charges nothing for any of them.

### About LTX-Video

[LTX-Video](https://github.com/Lightricks/LTX-Video) is Lightricks' original
v0.9.x model. Its maker has retired it in favour of LTX-2.5 and no longer
develops the repository, but it remains a light, fast option. It is integrated
the way its README recommends, through the diffusers `LTXPipeline` (text to
video) and `LTXImageToVideoPipeline` (start frame to video), at 24 fps, up to
10 seconds, at 1024x576, 704x704 or 576x1024. It produces no audio.

Any repo id can be swapped for a local path or mirror with an environment
variable, e.g. `YARDI_REPO_LTX_2=/models/ltx-2`
(`YARDI_REPO_Z_IMAGE_TURBO`, `YARDI_REPO_QWEN_IMAGE_2512`,
`YARDI_REPO_FLUX2_KLEIN_4B`, `YARDI_REPO_WAN_2_2`, `YARDI_REPO_LTX_VIDEO`,
`YARDI_REPO_ACE_STEP`).
Point `YARDI_REPO_LTX_VIDEO` at a newer diffusers-format LTX-Video checkpoint
to use that instead of the default.

## Context and speech

The context box takes extra description: mood, setting, who is in it, style.
It is added after your scene and any look or direction chips, so the scene stays
first. Each take keeps its context, the reel shows it, and Reuse fills the box
again. The limit is 1,000 characters.

Speak turns your voice into text with the browser's built-in speech recogniser.
Nothing to install and no model to download. Chrome and Edge send the audio to
their speech service to be recognised; check your browser's documentation for
others. Firefox has no built-in recogniser, so Speak is disabled there and you
type instead. Browsers often block the microphone on plain `http` addresses from
other computers, so use `localhost` or an `https` address. A recogniser that runs
entirely on this machine would be a separate install, and this studio does not
include one yet.

The states, copy, error messages and accessibility notes are in
[docs/context-and-speech.md](docs/context-and-speech.md).

## Your own files

"Add your own" reads WAV, MP3, FLAC, OGG, M4A, MP4, MOV, MKV and WebM, plus the
picture formats the start frame already took. It needs ffmpeg for sound and
video. The studio decides what a file is by looking inside it, not by its name
or extension: a file with a picture becomes a video take, a file with only sound
becomes a sound take, and cover art in a song is not treated as footage.

The studio keeps its own copy and never the file as you sent it:

- Sound becomes 48 kHz stereo WAV at the level it came in at. A mono file plays
  on both sides.
- Footage becomes H.264 video with AAC sound in an MP4, at 24 frames a second and
  no larger than 1280 pixels on its longer side. A 4K clip is therefore stored
  smaller than it arrived. Footage filmed with the phone turned is stored upright.
- Tags such as the title and the location are not copied.

Limits, which protect the machine and are not usage caps: sound up to 15 minutes,
footage up to 5 minutes, 500 MB for a sound or video file and 25 MB for a
picture. A file over a limit is refused with a message that names the limit.

Your own files are real media, so they are never marked as placeholders. A film
cut only from them is not marked either; a film that also uses a placeholder take
still is.

Not covered yet: AIFF, AVI and raw AAC files are refused. HDR footage has not
been tried, and nothing here tone-maps it.

## Sound finish

The "Sound finish" section of the movie cut works on the mix, after the takes
are joined. Each row shows only when it applies: ducking needs a voiceover and a
soundtrack, the fades need a soundtrack, and the start time needs a voiceover.
It all runs in ffmpeg, so there is nothing to install.

- **Duck music under the voice.** The soundtrack is compressed with the voice as
  its key, so it drops within a tenth of a second of the voice coming in and is
  back within about half a second of it stopping. The studio measures the voice
  first and sets the threshold from that, so a quiet recording moves the music
  as far as a loud one. Measured on steady test tones, the music drops about
  7 dB at the low end of the slider, 13 dB in the middle and 19 dB at the top.
- **Fade music in and out.** Each takes 0 to 5 seconds. The page starts with a
  1.5 second fade out. On a film too short for both fades, they share it.
- **Voiceover starts at.** Left blank, the voice starts when the title card ends,
  or at the first frame when there is no title card. The music is ducked from
  the moment the voice starts, not before. A film whose voice would start after
  its last frame says so on its card.
- **Mute the clips' own sound.** Footage and LTX-2 clips carry sound. This leaves
  it out of the mix.
- **Level the film.** The mix is measured, and the whole film is then turned up
  or down by one amount towards its target: -16 LUFS for a film with speech,
  -14 LUFS for a music video. "Automatic" picks -16 when there is a voiceover
  and -14 when there is not. Because it is one amount, nothing is re-balanced:
  music is as loud after a voiceover as it was before. A limiter holds the
  peaks, and the finished file is kept under -1 dBTP. The file is measured
  again after encoding, and those are the numbers on the card.
  Turning up has three limits. It stops at the target. It stops where the
  loudest moment would be pushed more than 6 dB into the limiter, so a film
  with sharp drum hits can end a little under its target. And it never passes
  20 dB, so a clip whose only sound is faint room noise is not turned into
  hiss. In the last two cases the card says so. A silent film is left as it is.

The page turns ducking, the 1.5 second fade out and automatic levelling on. A
request to `/api/movie` that leaves these settings out gets the plain mix: no
ducking, no fades, clip sound kept, no levelling. The one default that changed
is the start of the voice, which now waits for the title card; send
`voice_start: 0` for the old timing.

Not covered yet: the ducking was measured with test tones and the placeholder
voice, not with recorded speech. Nobody has listened to what the limiter does
to drums when it holds them by several dB; it was measured, not heard. Loudness
readings on a film of only a few seconds are less reliable than on a longer one. The fades work on the
soundtrack only, and the clips' own sound can be muted but not turned down.

## Picture finish

The "Picture finish" section of the movie cut works on the picture after the
takes are chosen.

- **Transitions.** A transition overlaps two clips, so the film is shorter by its
  length at each join. A transition takes at most half of the clip on either
  side. If you ask for more, it is shortened, or left as a cut when under a sixth
  of a second would be left, and the film's card says so. With "Cut to the beat"
  on, each clip runs on a little under the transition, so the film keeps its
  length and the middle of every transition lands on the beat. Every cut is
  put on the frame nearest its beat, counted from the start of the film, so the
  cuts do not slide at tempos where a beat is not a whole number of frames.
- **Film fades.** These fade the picture to and from black and the whole mix to
  and from silence. They are separate from "Fade music in" and "Fade music out",
  which work on the soundtrack alone.
- **Looks.** A look is applied to each clip, before any fade. The title card and
  the credits keep their own colours. The built-in looks are made from ffmpeg's
  own colour filters; no downloaded colour tables are bundled. The small preview
  goes through the same steps as the film, so it shows what the film will show.
- **Colour.** Every film, and the studio's copy of any footage, is written as
  BT.709 and says so in the file, so a browser, a phone and an editor read the
  same colours. Footage that names its own colour matrix is converted from it.
  Footage that names none is read the way a browser reads it: as BT.709 when it
  is 720 lines high or more, and as BT.601 below that. A look that should change
  nothing, such as a colour table that maps every colour to itself, changes
  nothing.
- **Your own colour file.** "Add a .cube colour file" takes a plain 3D table of
  up to 65 points a side, in the usual 0 to 1 range. The studio reads the numbers
  and writes its own copy, so nothing else from the file is kept. A 1D table or
  a file with other keywords is refused. Up to 50 are kept. A film that is being
  cut works from its own copy of the table, so removing a look does not break it.

A request to `/api/movie` that leaves these settings out gets plain cuts, no
fades and no look.

Sound and picture are joined separately. The picture of plain cuts is copied,
which loses nothing. Each clip's sound is decoded, made exactly as long as its
picture, and joined as one track. Joined by copying, the sound slipped about a
fortieth of a second later at every cut, and a clip whose sound ended before its
picture left a hole in the soundtrack.

A film of many transitions is blended eight clips at a time. ffmpeg holds the
frames of every join in one run, and twenty clips with two-second transitions
took 3.4 GB at 1280x720.

Not covered yet: the page sets one transition for the whole film. A clip can
choose its own join only through the API (`transition` and
`transition_seconds` on a clip). Transitions and looks were measured on flat
colours and test tones, not judged by eye on real footage.

## Arena

The arena is a blind test between the models installed on your machine, in the
style of public model arenas such as [Video Arena](https://arena.ai/video). It
is built into this app and does not connect to that service, which needs a
login, limits free generations per day and offers no free public API. Here
there is no limit on battles.

- Both takes use the same prompt, seed, frame and length (the shorter of the
  two models' limits), so the comparison is like for like.
- Model names are withheld by the server, not just hidden on the page, until
  the battle is voted or discarded.
- Ratings are Elo (start 1000, K = 32), replayed from your stored votes in
  `battles.json`. One vote per battle.
- Votes on placeholder takes are practice rounds and never reach the
  leaderboard, since placeholders say nothing about the models.

## Run it

**Try the interface (any machine, no GPU):**

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

Without a GPU stack the app starts its **preview engine**: pictures, video and
music takes are clearly labelled placeholders, not model output. It exists so
the studio can be explored and tested anywhere. Cutting movies is real in
every mode, since it only needs ffmpeg (a copy is installed with
`requirements.txt` if your machine has none).

**Real voiceovers (any machine, no GPU):**

```bash
pip install -r requirements-voice.txt
python app.py
```

Until this is installed, voice takes are placeholder tones that mark timing
only. The offered voices are English; the voice weights (a few hundred MB)
download from Hugging Face on first use.

**Generate for real (NVIDIA GPU):**

```bash
# install the torch build for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements-gpu.txt
python app.py
```

Weights download from Hugging Face on first use of each model (tens of GB in
total). One model is held in memory at a time and swapped on demand. Rough
VRAM guide: the image models and Wan 2.2 5B are aimed at 12-24 GB cards with
CPU offload on; LTX-2 wants more.

**Docker (preview mode):** `docker build -t yardi . && docker run -p 7860:7860 -v yardi-data:/data yardi`

## Settings

| Variable            | Default       | Meaning                                              |
|---------------------|---------------|------------------------------------------------------|
| `YARDI_ENGINE`      | `auto`        | `auto`, `diffusers` or `preview`                     |
| `YARDI_HOST`        | `127.0.0.1`   | Bind address                                         |
| `YARDI_PORT`        | `7860`        | Port                                                 |
| `YARDI_OUTPUT_DIR`  | `./outputs`   | Where takes and `library.json` are stored            |
| `YARDI_CPU_OFFLOAD` | `1`           | `0` keeps the whole pipeline on the GPU (more VRAM)  |
| `YARDI_MAX_QUEUE`   | `200`         | Takes allowed to wait at once (protects the machine; not a usage cap) |
| `YARDI_FFMPEG`      | auto          | Path to a specific ffmpeg binary for movie cuts      |

The app has no login. It binds to localhost by default; put it behind your own
authentication before exposing it to a network.

## API

| Method | Path               | Purpose                                             |
|--------|--------------------|-----------------------------------------------------|
| GET    | `/api/config`      | Models, aspect ratios, active engine                |
| POST   | `/api/generate`    | `{model, prompt, context, aspect, seconds, count, seed, negative_prompt, start_take}`; music adds `lyrics`, voice adds `voice` and `speed` |
| POST   | `/api/battle`      | `{kind: "video" or "image", prompt, context, aspect, seconds, seed, start_take}` → two blind takes |
| GET    | `/api/arena`       | Battles, newest first, and the leaderboard            |
| POST   | `/api/battles/<id>/vote` | `{winner: "a", "b" or "tie"}`; reveals the models |
| DELETE | `/api/battles/<id>` | Discard an unvoted battle; its takes stay            |
| DELETE | `/api/jobs/<id>`   | Delete a take; a finished one waits 30 s in the trash for Undo |
| POST   | `/api/jobs/<id>/restore` | Undo a delete while the take is still in the trash |
| POST   | `/api/beat`        | `{style, bpm, bars, seed}` → a drum and bass beat as a music take |
| POST   | `/api/jobs/<id>/master` | `{preset: "vocal", "music" or "music-quiet"}` → a mastered copy with its measured loudness |
| POST   | `/api/jobs/<id>/last-frame` | A picture of the final frame of a finished video take |
| POST   | `/api/movie`       | `{clips: [take ids], voice, music, music_volume, still_seconds, title}` → one MP4. Sound finish, all optional: `duck` (0 to 1, 0 is off), `fade_in` and `fade_out` (0 to 5 seconds), `voice_start` (0 to 600 seconds; left out, the voice starts when the title card ends), `mute_clips` (true or false), `loudness` ("off", "auto", "speech" or "music"). A levelled film carries `lufs`, `true_peak` and `target_lufs`. Picture finish, all optional: `transition` ("cut" or a name from `/api/config`), `transition_seconds` (0.2 to 2), `film_fade_in` and `film_fade_out` (0 to 5 seconds), `look` (a look id) |
| GET    | `/api/looks`       | The looks a film can take: the built-in ones, then the colour files added here |
| POST   | `/api/looks`       | Multipart, one `.cube` file in `cube` (up to 16 MB): adds it as a look |
| DELETE | `/api/looks/<id>`  | Remove a colour file that was added. The built-in looks stay |
| GET    | `/api/jobs/<id>/look-preview?look=<id>` | One frame of a picture or video take with the look on it, as a small PNG |
| POST   | `/api/upload`      | Multipart, one file in `image`, `audio` or `video`: adds it to the reel as an image, music or video take. `speech=1` makes sound a voice take. Pictures up to 25 MB, sound and video up to 500 MB |
| GET    | `/api/jobs`        | Every take, newest first                            |
| GET    | `/api/jobs/<id>`   | One take with status and progress                   |
| DELETE | `/api/jobs/<id>`   | Remove a take and its file                          |

## Tests

```bash
pip install pytest && pytest -q
```

The suite drives the full request → queue → render → library flow on the
preview engine, and cuts real movies with ffmpeg. It uploads sound and video in
each listed format and reads the studio's copies back. For the sound finish it
reads the finished films back and measures the ducking, the fades, where the
voice starts and the loudness. For the picture finish it reads every frame of
the finished films and checks the blend at the middle of a transition, the
black at each end of a fade and the colours under a look, and it checks that
sound and picture are still together at the last clip of a film. It cuts films
from footage stored four ways (BT.709 and BT.601, named and not) and checks the
colours that come out, and it checks every cut of a twelve-clip film against
its beat at four tempos. Two adversarial reviews found fourteen faults in the
sound and picture finish; each has a test here that fails on the code as it was.
The suite passes on ffmpeg 6.1 and on the ffmpeg 9.0 that `imageio-ffmpeg`
bundles. The model paths have not
been run, since they need the weights (and, except for Kokoro, a GPU): the
picture, video and music pipelines follow the signatures in diffusers 0.42,
and the voice path follows the `kokoro` 0.7 package.
