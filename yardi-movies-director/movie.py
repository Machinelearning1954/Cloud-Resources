"""Cut takes into one finished movie with ffmpeg.

Clips (videos, animated previews and stills) are normalised to one frame size
and frame rate, joined in order, and an optional voiceover and soundtrack are
mixed over whatever sound the clips already carry.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from typing import Callable

import captions

FPS = 24
MAX_SIDE = 1280
AUDIO = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
# Every picture the studio writes is BT.709 in the limited range, and the file says so. Left unsaid,
# a still or a graded clip was written with the BT.601 matrix and no tag, and a player then read an
# HD film as BT.709: reds went orange, and a look that should change nothing changed the picture.
MATRIX = "out_color_matrix=bt709:out_range=tv"
# Said on every frame as well, straight after it is converted. ffmpeg 6 converts without noting it on
# the frame, and the next filter that needs red, green and blue would then read BT.709 numbers as BT.601.
TAGGED = "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
VIDEO = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def ffmpeg_path() -> str | None:
    """YARDI_FFMPEG, then ffmpeg on PATH, then the binary bundled with imageio-ffmpeg."""
    found = os.environ.get("YARDI_FFMPEG") or shutil.which("ffmpeg")
    if found:
        # A path with a folder in it is made whole. ffmpeg is run from a cut's own folder when a filter
        # reads a file there, a colour table or the captions, and a path counted from here would not find it.
        return os.path.abspath(found) if os.path.dirname(found) else found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(ff: str, args: list[str], cwd: str | None = None) -> int:
    """Run ffmpeg. Returns how many picture frames it wrote, which is 0 for a file of sound only.

    The count is ffmpeg's own, from its progress report. A transition is placed by counting
    frames, and the length ffmpeg prints for a file is rounded to a hundredth of a second.
    `cwd` is the folder a file named inside a filter is read from.
    """
    done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1", *args],
                          capture_output=True, text=True, cwd=cwd)
    if done.returncode != 0:
        tail = " ".join(done.stderr.strip().splitlines()[-2:]) or "unknown error"
        raise RuntimeError(f"ffmpeg could not finish the cut: {tail}")
    counts = re.findall(r"^frame=\s*(\d+)", done.stdout, re.M)
    return int(counts[-1]) if counts else 0


def probe(ff: str, path: str) -> tuple[float, bool]:
    """(duration in seconds, has an audio stream), read from ffmpeg's own description of the file."""
    text = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
    seconds = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3]) if match else 0.0
    return seconds, bool(re.search(r"Stream #\S+.*Audio:", text))


_MATRIX_NAMES = {"bt709", "smpte170m", "bt470bg", "bt2020nc", "bt2020c", "smpte240m", "fcc", "ycgco", "gbr"}


def read_as(ff: str, path: str) -> str:
    """The scale option that says which colour matrix a video's picture is read with, or "" to leave it to ffmpeg.

    A file that names its matrix is read with it, and ffmpeg does that by itself. A file that names
    none is read by ffmpeg as BT.601 whatever its size, while a browser reads one 720 lines high or
    more as BT.709. The reel plays in a browser, so the studio reads such a file the way the reel
    shows it: otherwise a film would not have the colours of the take it was cut from.
    Ends with a colon when it says anything, ready to go before the next scale option.
    """
    try:
        text = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, encoding="utf-8",
                              errors="replace", timeout=120).stderr
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = [line for line in re.findall(r"^  Stream #0:\d+.*$", text, re.M) if ": Video: " in line and "(attached pic)" not in line]
    # After the last "Video:" of the line only ffmpeg's own words follow: the kind of pixels, what it knows of them, the size.
    found = re.search(r", (\w+)(?:\(([^)]*)\))?, (\d+)x(\d+)(?=[ ,]|$)", lines[0].rsplit(": Video: ", 1)[1]) if lines else None
    if not found or not found[1].startswith(("yuv", "nv", "p0", "p2", "p4", "uyvy", "yuyv", "yvyu")):
        return ""                                  # no picture, or one stored as red, green and blue
    named = any(part.split("/")[0] in _MATRIX_NAMES for part in (found[2] or "").split(", "))
    return "in_color_matrix=bt709:" if not named and int(found[4]) >= 720 else ""


def frame_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, MAX_SIDE / max(width, height))
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def _animation_frames(path: str, folder: str) -> float:
    """Unpack an animated WebP (ffmpeg cannot read those) into PNGs. Returns its frame rate."""
    from PIL import Image, ImageSequence

    with Image.open(path) as img:
        duration = img.info.get("duration") or 83
        for i, frame in enumerate(ImageSequence.Iterator(img)):
            frame.convert("RGB").save(os.path.join(folder, f"f{i:05d}.png"))
    return 1000.0 / duration


CARD_SECONDS = 3.0


def tempo(ff: str, path: str) -> float | None:
    """Beats per minute of a track, or None when it has no steady beat.

    The track is read as 8 kHz mono, turned into a 100-per-second loudness curve, and the rises
    in that curve (note and drum onsets) are compared with themselves at every delay from 70 to
    180 BPM. The delay where they line up best is the beat. No audio library is needed.
    Above about 150 BPM it tends to answer with half the tempo, which still lands on the beat.
    """
    from array import array

    raw = subprocess.run([ff, "-v", "error", "-i", path, "-t", "90", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    hop = 80
    level = [sum(map(abs, samples[i:i + hop])) for i in range(0, len(samples) - hop, hop)]
    if len(level) < 400:                      # under four seconds: too short to trust
        return None
    rises = [max(0, level[i] - level[i - 1]) for i in range(1, len(level))]
    mean = sum(rises) / len(rises)
    rises = [r - mean for r in rises]
    power = sum(r * r for r in rises) / len(rises)
    if power == 0:
        return None

    def match(lag: int) -> float:
        return sum(rises[i] * rises[i - lag] for i in range(lag, len(rises))) / (len(rises) - lag) / power

    scores = {lag: match(lag) for lag in range(32, 88)}          # 187 down to 68 BPM
    lag = max(range(33, 87), key=scores.get)
    if scores[lag] < 0.3:                     # nothing repeats: noise scores about 0.1, a real beat about 1
        return None
    before, here, after = scores[lag - 1], scores[lag], scores[lag + 1]
    curve = before - 2 * here + after
    fine = lag + (0.5 * (before - after) / curve if curve else 0.0)   # the peak usually sits between two delays
    return round(6000.0 / fine, 1)


def _card(path: str, width: int, height: int, text: str, small: bool = False) -> None:
    """A plain title or credits card: light text centred on black, wrapped to fit the frame."""
    import textwrap

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), (10, 9, 8))
    draw = ImageDraw.Draw(img)
    size = max(14, height // (16 if small else 9))
    font = ImageFont.load_default(size=size)
    per_line = max(8, int(width * 0.86 / (size * 0.55)))
    lines = [part for raw in text.splitlines() for part in (textwrap.wrap(raw, per_line) or [""])][:10]
    draw.multiline_text((width / 2, height / 2), "\n".join(lines), font=font, fill=(241, 234, 223),
                        anchor="mm", align="center", spacing=size // 3)
    img.save(path)


# ---------- Sound finish ----------
# The loudness a finished film is levelled to: the same targets the mastering presets use.
FILM_LOUDNESS = {"speech": -16.0, "music": -14.0}
FILM_PEAK = -1.0          # the true peak a levelled film is kept under, in dBTP, measured on the finished file
LIMIT_DB = -2.0           # where the limiter holds the samples: the AAC encoder was measured adding up to 0.6 dB on top
MAX_SHAVE = 6.0           # how far the loudest moments may be pushed into the limiter; further starts to be heard
MAX_GAIN = 20.0           # a film is never turned up by more than this, so faint room noise is not made into its sound
# Holds the summed tracks under -1 dBFS before they are measured. level=false matters: left on, the
# limiter scales its output back up to full scale.
LIMITER = "alimiter=limit=0.89:level=false"


def film_target(job: dict) -> float | None:
    """The loudness to level this film to in LUFS, or None to leave the mix as it comes out."""
    choice = job.get("loudness") or "off"
    if choice == "auto":
        choice = "speech" if job.get("voice_file") else "music"
    return FILM_LOUDNESS.get(choice)


def loudness_report(text: str) -> dict:
    """The numbers loudnorm prints when it finishes, read from ffmpeg's log.

    A value it could not measure is left out: silence reads as -inf, which is not a loudness.
    """
    import json

    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", text, re.S)
    try:
        raw = json.loads(found[0]) if found else {}
    except ValueError:
        raw = {}
    stats = {}
    for key, value in raw.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue                          # normalization_type is a word, not a number
        if math.isfinite(number):
            stats[key] = number
    return stats


def measure(ff: str, path: str, graph: str = "loudnorm=print_format=json") -> dict:
    """How loud a file's sound is. Nothing is written; ffmpeg only listens.

    Returns loudness_report()'s numbers: input_i is the integrated loudness in LUFS and input_tp
    the true peak in dBTP. Silence has neither, and a file ffmpeg cannot read gives nothing at all.
    """
    done = subprocess.run([ff, "-hide_banner", "-nostats", "-i", path, "-vn", "-af", graph, "-f", "null", "-"],
                          capture_output=True, text=True)
    return loudness_report(done.stderr)


_compensates: dict[str, bool] = {}


def limiter(ff: str, limit_db: float) -> str:
    """A limiter that holds the samples under `limit_db` dBFS and does not scale its output back up.

    Where this ffmpeg can, the limiter also makes up for its own look-ahead, so the sound is not
    moved a two-hundredth of a second late and its last moment is not lost.
    """
    if ff not in _compensates:
        try:
            told = subprocess.run([ff, "-hide_banner", "-h", "filter=alimiter"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            told = ""
        _compensates[ff] = bool(re.search(r"^\s+latency\s", told, re.M))
    return f"alimiter=limit={10 ** (limit_db / 20):.4f}:level=false" + (":latency=1" if _compensates[ff] else "")


def level_gain(stats: dict, target: float) -> float | None:
    """How many dB the whole film is turned up or down to reach `target` LUFS, or None for silence.

    It is one amount for the whole film, so nothing in it is re-balanced: music is as loud after a
    voiceover as it was before. Turning down has no limit. Turning up stops at whichever comes
    first: the target, MAX_GAIN, or the point where the loudest moment would be pushed more than
    MAX_SHAVE into the limiter. A film that stops short of its target is quieter than it, and its
    card shows the loudness that was measured.
    """
    if "input_i" not in stats or "input_tp" not in stats or stats["input_i"] < -70.0:
        return None
    wanted = target - stats["input_i"]
    if wanted <= 0:
        return wanted
    return max(0.0, min(wanted, MAX_GAIN, LIMIT_DB + MAX_SHAVE - stats["input_tp"]))


def level_filter(stats: dict, target: float, limit_db: float = LIMIT_DB, ff: str | None = None) -> str | None:
    """The filter that levels a film: one gain from what was measured, then the limiter. None for silence."""
    gain = level_gain(stats, target)
    if gain is None:
        return None
    return f"volume={gain:.2f}dB,{limiter(ff, limit_db) if ff else f'alimiter=limit={10 ** (limit_db / 20):.4f}:level=false'}"


def mean_level(ff: str, path: str) -> float | None:
    """The average level of a file's sound in dB below full scale, or None when ffmpeg cannot tell."""
    text = subprocess.run([ff, "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "volumedetect", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    found = re.search(r"mean_volume: (-?\d+(?:\.\d+)?) dB", text)
    return float(found[1]) if found else None


def duck_filter(amount: float, voice_db: float | None) -> str:
    """The compressor that turns the music down while the voice is heard.

    The music is the signal and the voice is the key. `amount` runs from just above 0 (a little)
    to 1 (a lot). It sets the ratio, from 1 to 12, and how far under the voice's own average level
    the music starts to drop, from 9 to 18 dB. Measured on steady tones, the music drops about
    7 dB at 0.1, 13 dB at 0.5 and 19 dB at 1, and is back within about half a second of the voice stopping.
    The threshold follows the voice as measured, so a quiet voice moves the music as far as a loud
    one. A fixed threshold hardly ducks under a quiet voice.
    """
    ratio = 1.0 + 11.0 * amount
    level = -20.0 if voice_db is None else voice_db
    threshold = max(-60.0, min(0.0, level - (9.0 + 9.0 * amount)))       # the filter takes -60 to 0 dB
    return f"sidechaincompress=threshold={threshold:.1f}dB:ratio={ratio:.2f}:attack=20:release=400"


def fit_fades(fade_in: float, fade_out: float, length: float) -> tuple[float, float]:
    """Fade lengths that fit the film. When the two would overlap, both shrink by the same share."""
    total = fade_in + fade_out
    if total > length:
        fade_in, fade_out = fade_in * length / total, fade_out * length / total
    return fade_in, fade_out


def _write_levelled(ff: str, work: str, inputs: list[str], graph: str, length: float, target: float,
                    final: str, tick: Callable[[], None], picture: tuple[str, ...] | list[str] = ("-c:v", "copy"),
                    run_from: str | None = None) -> dict:
    """Write the film with its sound levelled to `target` LUFS. Returns what was measured.

    The whole film has to be heard before it can be turned up or down by one amount, so the mix is
    rendered once to a WAV and measured, and the gain goes on as the film is encoded. A limiter
    holds the peaks. The finished file is then measured again: the numbers on the take are the
    film's own, after the AAC encoder, and not what was aimed for. If the encoder has pushed a peak
    over FILM_PEAK the film is written once more with the limiter set that much lower.
    A silent film is written as it is and has no numbers. A film that could not be brought all the
    way to its target says why in "note".
    `picture` says how the picture is written: copied, or filtered and encoded when the film fades
    or has captions. `run_from` is the folder ffmpeg is run from when that filter names a file.

    This used to be a second loudnorm pass. For most music loudnorm could not apply one gain and
    fell back to a moving one, which turned the music up more before a voiceover than after it,
    and stamped its last block of sound wrongly, so the end of the film's sound was cut off.
    """
    joined, mixed, keep = inputs[1], os.path.join(work, "mix.wav"), ["-t", f"{length:.3f}"]     # inputs opens with the joined film
    _run(ff, [*inputs, "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_f32le", "-ar", "48000", "-ac", "2", *keep, mixed])
    tick()
    before = measure(ff, mixed)
    tick()
    gain, limit, after = level_gain(before, target), LIMIT_DB, {}
    for _ in range(2):
        levelling = level_filter(before, target, limit, ff)
        _run(ff, [
            "-i", joined, "-i", mixed, "-map", "0:v", "-map", "1:a", *picture,
            *(["-af", levelling] if levelling else []), *AUDIO, *keep, "-movflags", "+faststart", final,
        ], run_from)
        after = measure(ff, final) if levelling else {}
        over = after.get("input_tp", FILM_PEAK) - FILM_PEAK
        if over <= 0:
            break
        limit -= over + 0.2               # the encoder added more than expected to this film's peaks
    if "input_i" not in after or "input_tp" not in after:
        return {}
    found = {"target_lufs": target, "lufs_before": round(before["input_i"], 1),
             "lufs": round(after["input_i"], 1), "true_peak": round(after["input_tp"], 1)}
    if gain is not None and gain < target - before["input_i"] - 0.05:       # turned up, but not all the way
        found["note"] = (
            f"The film's sound was very quiet, so it was turned up by {MAX_GAIN:g} dB and no further." if gain >= MAX_GAIN else
            "The film is quieter than its loudness target, because its loudest moments leave no more room to turn it up.")
    return found


# ---------- Picture finish ----------
# The transitions the studio knows, under ffmpeg's own name for each. A film is offered only the
# ones the installed ffmpeg lists: see transitions().
XFADES = {
    "fade": "Crossfade", "fadeblack": "Dip to black", "fadewhite": "Dip to white", "dissolve": "Dissolve",
    "wipeleft": "Wipe left", "slideleft": "Slide left", "circleopen": "Circle open", "pixelize": "Pixelize",
}
MIN_OVERLAP, MAX_OVERLAP, USUAL_OVERLAP = 0.2, 2.0, 0.5     # how many seconds a transition may last, and lasts when not told
MIN_OVERLAP_FRAMES = 4                 # a sixth of a second: under that there is too little to see, so the join is a cut
BATCH = 8                              # how many files one ffmpeg run blends: its memory grows with the joins it holds
                                       # (20 files with 2 s overlaps took 3.4 GB at 1280x720). 8 x 8 covers a full film.
SAMPLES_PER_FRAME = 48000 // FPS       # every segment's sound is 48 kHz, so sound can be counted in frames as well

# One grade for every clip of a film, made from ffmpeg's own filters. No downloaded colour tables
# are bundled, because their licences were not checked.
LOOKS = {
    "none": ("None", None),
    "vintage": ("Vintage", "curves=preset=vintage"),
    "contrast": ("Strong contrast", "curves=preset=strong_contrast"),
    "warm": ("Warm", "colorbalance=rs=0.06:bs=-0.08:rm=0.05:bm=-0.06:rh=0.03:bh=-0.04"),
    "cool": ("Cool", "colorbalance=rs=-0.06:bs=0.08:rm=-0.05:bm=0.06:rh=-0.03:bh=0.04"),
    "rich": ("Rich colour", "eq=saturation=1.4"),
    "muted": ("Muted colour", "eq=saturation=0.6"),
    "mono": ("Black and white", "eq=saturation=0"),
}
LOOK_ID = re.compile(r"[0-9a-f]{32}")  # a colour table someone added: the name this studio gave its file
MAX_CUBE_SIDE = 65                     # the largest table in common use; 65 cubed is 274,625 rows
PREVIEW_WIDE = 320
# Footage tagged BT.709 made ffmpeg write colour chunks into the preview PNG. A browser then converted
# it, and the preview's dark tones came out about half as bright as the same frame in the take.
PLAIN_PNG = "setparams=color_primaries=unknown:color_trc=unknown"

_offered: dict[str, list[str]] = {}


def transitions(ff: str | None) -> list[str]:
    """The transitions from XFADES that this ffmpeg can do. It is asked once and the answer is kept."""
    if not ff:
        return []
    if ff not in _offered:
        try:
            text = subprocess.run([ff, "-hide_banner", "-h", "filter=xfade"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            text = ""
        listed = set(re.findall(r"^\s+(\w+)\s+-?\d+\s", text, re.M))       # "fade   0   ..FV.... fade transition"
        _offered[ff] = [name for name in XFADES if name in listed]
    return _offered[ff]


def wanted_joins(job: dict, clips: list[dict], offered: list[str]) -> list[tuple[str, float] | None]:
    """What is asked for where each clip meets the next: (transition, seconds), or None for a plain cut.

    A clip's own choice comes first. Where it has none the film's choice is used. That is also what
    the title card and the credits get, because they are not in the request's list of clips.
    A name this ffmpeg does not offer is a cut, so nothing unknown reaches a filter.
    """
    joins = []
    for clip in clips[:-1]:
        name = clip.get("transition") or job.get("transition") or "cut"
        seconds = float(clip.get("transition_seconds") or job.get("transition_seconds") or USUAL_OVERLAP)
        joins.append((name, max(MIN_OVERLAP, min(MAX_OVERLAP, seconds))) if name in offered else None)
    return joins


def fit_joins(wanted: list, frames: list[int]) -> list[tuple[str, int] | None]:
    """Each join as (transition, frames of overlap), or None for a cut, once every segment's length is known.

    A transition takes at most half of the clip on either side of it. A clip in the middle of a
    film is in two transitions, and this way the two can never meet inside it.
    """
    joins = []
    for i, join in enumerate(wanted):
        overlap = min(round(join[1] * FPS), frames[i] // 2, frames[i + 1] // 2) if join else 0
        joins.append((join[0], overlap) if overlap >= MIN_OVERLAP_FRAMES else None)
    return joins


def centre_on_beats(clips: list[dict], wanted: list, spare: list[float]) -> list[tuple[str, float] | None]:
    """Fit the transitions to a film that is cut to the beat. Lengthens `clips`; returns the joins that fit.

    Left alone, a transition overlaps two clips and so pulls every later cut earlier by its length.
    Here each clip runs on for half of the transition on that side instead: the outgoing clip plays
    past its beat and the incoming one starts ahead of it. The middle of the transition then lands
    on the beat, and the film is as long as it is with plain cuts.
    `spare` is how many seconds each clip has past its end to run on with. A transition is shortened
    to what both clips can spare and to half of either clip, and is a cut when that leaves too little.
    """
    lengths = [clip.get("hold") if clip["media"] == "image" else clip.get("length") for clip in clips]
    joins = []
    for i, join in enumerate(wanted):
        fits = min(join[1], spare[i], spare[i + 1], *(length / 2 for length in lengths[i:i + 2] if length)) if join else 0.0
        frames = 2 * int(fits * FPS / 2 + 1e-6)               # the same whole number of frames on each side of the beat
        joins.append((join[0], frames / FPS) if frames >= MIN_OVERLAP_FRAMES else None)
    for i, clip in enumerate(clips):
        around = [join[1] for join in (joins[i - 1] if i else None, joins[i] if i < len(joins) else None) if join]
        if around:
            clip["hold" if clip["media"] == "image" else "length"] += sum(around) / 2
    return joins


def _blend(ff: str, parts: list[tuple[str, int]], joins: list[tuple[str, int]], target: str) -> int:
    """Join files into `target` with a transition at every join. Returns its length in frames.

    `parts` is (file, frames) for each file and `joins` is (transition, frames of overlap) for each
    join. The picture goes through xfade and the sound through acrossfade. xfade is told where each
    transition starts, counted from the start of the result: the frames joined so far, less the
    overlap. Each file's sound is first made exactly as long as its picture, because the AAC encoder
    leaves it a few hundredths of a second off. Sound and picture then overlap at the same moment
    at every join, however many joins there are.
    """
    inputs, filters = [], []
    for i, (path, frames) in enumerate(parts):
        inputs += ["-i", path]
        samples = frames * SAMPLES_PER_FRAME
        filters.append(f"[{i}:a]apad=whole_len={samples},atrim=end_sample={samples}[a{i}]")
    total, picture, sound = parts[0][1], "[0:v]", "[a0]"
    for i, (name, overlap) in enumerate(joins, start=1):
        if name not in XFADES:                                # only a name from the list above goes into a filter
            raise RuntimeError("This movie asks for a transition the studio does not have.")
        start = (total - overlap) / FPS
        filters.append(f"{picture}[{i}:v]xfade=transition={name}:duration={overlap / FPS:.6f}:offset={start:.6f}[v{i}]")
        filters.append(f"{sound}[a{i}]acrossfade=ns={overlap * SAMPLES_PER_FRAME}[s{i}]")
        total, picture, sound = total + parts[i][1] - overlap, f"[v{i}]", f"[s{i}]"
    made = _run(ff, [*inputs, "-filter_complex", ";".join(filters), "-map", picture, "-map", sound, *VIDEO, *AUDIO, target])
    return made or total


def _soft_run(ff: str, work: str, parts: list[tuple[str, int]], joins: list[tuple[str, int]], tag: str) -> tuple[str, int]:
    """One file from a run of clips with a transition at every join. Returns (file, frames).

    One ffmpeg run blends up to BATCH files. A longer run is blended in groups of that size first,
    and the groups are then blended with the transitions that fall between them. A film of up to
    BATCH times BATCH clips is therefore encoded twice here and never more.
    """
    if len(parts) == 1:
        return parts[0]
    if len(parts) > BATCH:
        groups, between = [], []
        for at in range(0, len(parts), BATCH):
            groups.append(_soft_run(ff, work, parts[at:at + BATCH], joins[at:at + BATCH - 1], f"{tag}-{at}"))
            between += joins[at + BATCH - 1:at + BATCH]
        return _soft_run(ff, work, groups, between, tag + "-all")
    target = os.path.join(work, f"soft{tag}.mp4")
    return target, _blend(ff, parts, joins, target)


def _join(ff: str, work: str, segments: list[str], frames: list[int], joins: list) -> tuple[str, int]:
    """Join the segments into one file. Returns (file, its length in frames).

    The picture of plain cuts is joined by copying, which is quick and loses nothing. Clips joined
    by transitions have to be decoded and blended, so each run of them is made into one file first,
    and that file takes the run's place among the rest.

    The sound is joined apart from the picture. Copied from file to file, each file's AAC brings a
    few hundredths of a second of encoder padding with it, so the sound slid later at every cut, and
    a clip whose sound stopped before its picture left a hole that silenced the soundtrack as well.
    Here every piece's sound is decoded, made exactly as long as its picture to the sample, and
    joined as one unbroken track.
    """
    pieces, run, soft = [], [(segments[0], frames[0])], []
    for part, join in zip(zip(segments[1:], frames[1:]), joins):
        if join:
            run.append(part)
            soft.append(join)
        else:
            pieces.append(_soft_run(ff, work, run, soft, str(len(pieces))))
            run, soft = [part], []
    pieces.append(_soft_run(ff, work, run, soft, str(len(pieces))))
    listing = os.path.join(work, "list.txt")
    with open(listing, "w") as f:
        # Each piece is given its picture's exact length. Left to the file's own length, which its
        # sound can make a few thousandths of a second longer, the picture slid later at every cut.
        f.writelines(f"file '{os.path.basename(path)}'\nduration {count / FPS:.6f}\n" if count else
                     f"file '{os.path.basename(path)}'\n" for path, count in pieces)
    picture = os.path.join(work, "picture.mp4")
    _run(ff, ["-f", "concat", "-safe", "0", "-i", listing, "-an", "-c", "copy", picture])
    inputs, filters = [], []
    for i, (path, count) in enumerate(pieces):
        inputs += ["-i", path]
        samples = count * SAMPLES_PER_FRAME
        exact = f",apad=whole_len={samples},atrim=end_sample={samples}" if samples else ""
        filters.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo{exact}[a{i}]")
    filters.append("".join(f"[a{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=0:a=1[sound]")
    sound = os.path.join(work, "sound.wav")
    _run(ff, [*inputs, "-filter_complex", ";".join(filters), "-map", "[sound]", "-c:a", "pcm_s16le", sound])
    # Matroska, because it holds the copied picture beside uncompressed sound; the film's own file is written from it.
    joined = os.path.join(work, "joined.mkv")
    _run(ff, ["-i", picture, "-i", sound, "-map", "0:v", "-map", "1:a", "-c", "copy", joined])
    return joined, sum(count for _, count in pieces)


def film_fades(job: dict, length: float, frames: int) -> tuple[str, str]:
    """The filters that fade a whole film in from black and out to black: (picture, sound).

    Each is "" when the film has no such fade. The sound's part starts with a comma, ready to follow a mix.
    Fades longer than the film share it, the way the music's fades do.
    """
    fade_in, fade_out = fit_fades(job.get("film_fade_in") or 0.0, job.get("film_fade_out") or 0.0, length)
    end = frames / FPS if frames else length
    picture, sound = [], ""
    if fade_in > 0:
        picture.append(f"fade=t=in:st=0:d={fade_in:.3f}")
        sound += f",afade=t=in:st=0:d={fade_in:.3f}"
    if fade_out > 0:
        # The picture's fade ends one frame early, so the last frame shown is black and not nearly black.
        picture.append(f"fade=t=out:st={max(0.0, end - fade_out - 1 / FPS):.3f}:d={fade_out:.3f}")
        sound += f",afade=t=out:st={max(0.0, length - fade_out):.3f}:d={fade_out:.3f}"
    return ",".join(picture), sound


def look_filter(look: str | None, looks_dir: str) -> tuple[str | None, str | None]:
    """How a clip is graded: (filter, folder to run ffmpeg from). Both are None for no look.

    A built-in look is a filter written above and needs no folder. A colour table someone added is
    read by lut3d under the name this studio gave its file: 32 hex digits and ".cube", with nothing
    in it that a filter string treats as special. ffmpeg is run from `looks_dir` to find it, so the
    folder's own name, which could hold any character, never goes into the filter.
    Raises RuntimeError for a look that is gone.
    """
    if not look or look == "none":
        return None, None
    if look in LOOKS:
        return LOOKS[look][1], None
    if LOOK_ID.fullmatch(look) and os.path.exists(os.path.join(looks_dir, look + ".cube")):
        return f"lut3d=file={look}.cube", looks_dir
    raise RuntimeError("The colour file this movie uses was removed before the cut finished.")


def read_cube(text: str) -> tuple[int, list[tuple[float, float, float]]] | None:
    """The 3D colour table in the text of a .cube file, or None when the text is not a plain one.

    Returns (side, rows): `side` points along each of red, green and blue, and side cubed rows of
    output colour, red changing fastest, as the format lays them out. Only what a plain table needs
    is read: a title, the size, the usual 0 to 1 input range, comments, and rows of three numbers.
    A 1D table, any other keyword, a missing or extra row, or a number that is not a sensible
    colour value makes the whole file None.
    """
    usual = {"DOMAIN_MIN": [0.0, 0.0, 0.0], "DOMAIN_MAX": [1.0, 1.0, 1.0], "LUT_3D_INPUT_RANGE": [0.0, 1.0]}
    side, rows = 0, []
    for raw in text.splitlines():
        parts = raw.split()
        if not parts or parts[0].startswith("#") or parts[0] == "TITLE":
            continue
        keyword = parts[0] if parts[0][0].isalpha() else None       # a row of numbers starts with a digit, a sign or a point
        try:
            numbers = [float(part) for part in parts[1 if keyword else 0:]]
        except ValueError:
            return None
        if not all(math.isfinite(n) for n in numbers):
            return None
        if keyword == "LUT_3D_SIZE":
            if side or rows or len(numbers) != 1 or numbers[0] not in range(2, MAX_CUBE_SIDE + 1):
                return None
            side = int(numbers[0])
        elif keyword in usual:
            if numbers != usual[keyword]:
                return None
        elif keyword:
            return None                                       # a 1D table, or something else this studio does not read
        elif not side or len(numbers) != 3 or len(rows) >= side ** 3 or not all(-1.0 <= n <= 2.0 for n in numbers):
            return None
        else:
            rows.append((numbers[0], numbers[1], numbers[2]))
    return (side, rows) if side and len(rows) == side ** 3 else None


def write_cube(path: str, side: int, rows: list[tuple[float, float, float]]) -> None:
    """Write a colour table as this studio keeps it: the size, then the rows, and nothing else from the upload."""
    with open(path, "w") as f:
        f.write(f"LUT_3D_SIZE {side}\n")
        f.writelines(f"{r:.6f} {g:.6f} {b:.6f}\n" for r, g, b in rows)


def look_frame(ff: str, source: str, media: str, look: str | None, looks_dir: str) -> bytes | None:
    """One frame of a clip with a look applied, as a PNG no wider than PREVIEW_WIDE, or None when ffmpeg cannot.

    `media` is the take's kind of file: "image", "animation" or "video". A video gives the frame one
    second in, or its middle frame when it is shorter than two seconds. Raises RuntimeError for a look that is gone.
    """
    grade, run_from = look_filter(look, looks_dir)
    source = os.path.abspath(source)                          # ffmpeg is run from the looks folder for a colour table
    # The same steps a film takes: into the studio's matrix, the look, and back out by that matrix.
    shrink = f"scale='min({PREVIEW_WIDE},iw)':-2:{read_as(ff, source) if media == 'video' else ''}{MATRIX},{TAGGED}"
    args, first = ["-i", source], None
    if media == "animation":
        # A preview take is an animated WebP, which ffmpeg cannot read. Pillow hands over its first frame.
        import io

        from PIL import Image

        first = io.BytesIO()
        try:
            with Image.open(source) as img:
                img.convert("RGB").save(first, "PNG")
        except (OSError, ValueError):
            return None
        args = ["-f", "image2pipe", "-c:v", "png", "-i", "-"]
    elif media == "video":
        args = ["-ss", f"{min(1.0, probe(ff, source)[0] / 2):.3f}", *args]
    try:
        done = subprocess.run(
            [ff, "-hide_banner", "-loglevel", "error", *args, "-frames:v", "1",
             "-vf", f"{shrink},{grade},format=rgb24,{PLAIN_PNG}" if grade else f"{shrink},format=rgb24,{PLAIN_PNG}",
             "-f", "image2pipe", "-c:v", "png", "-"],
            input=first.getvalue() if first else None, stdin=None if first else subprocess.DEVNULL,
            capture_output=True, timeout=120, cwd=run_from,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 and done.stdout[:4] == b"\x89PNG" else None


# ---------- Captions ----------
# A film's captions are written as an .ass file into the cut's own work folder, under these fixed
# names, and ffmpeg is run from that folder. The filter string then holds a bare name and nothing
# else: a path would have to be escaped, and a folder with a comma, a colon or a bracket in its
# name made ffmpeg refuse the filter outright.
CAPTIONS_FILE = "captions.ass"
CAPTIONS_LIST = "captions.txt"         # the list of pictures, for an ffmpeg that cannot draw subtitles
# A path that can be written into a filter as it is: letters, digits and a few plain marks, with no space at either end.
PLAIN_PATH = re.compile(r"[\w./+@~-](?:[\w./ +@~-]*[\w./+@~-])?")
STILL_RATE = 25                        # the rate ffmpeg reads a single picture at, which sets how finely a list of pictures is timed

_draws: dict[tuple, str | None] = {}


def caption_fonts() -> tuple[str, str | None, str]:
    """The font captions are drawn in: (family name, folder of more fonts or None, a note for the film's card).

    The subtitle filter finds fonts through fontconfig, so YARDI_FONT can name any font installed
    on this machine. YARDI_FONT_DIR is a folder of font files to offer as well; a font in it is
    used when YARDI_FONT names its family. The folder's path goes into the filter, so it is used
    only when it exists and is plain enough to be written there unescaped. A setting that cannot
    be used is ignored and the note says why. No font is bundled with the studio.
    """
    name, folder, notes = os.environ.get("YARDI_FONT") or "Sans", os.environ.get("YARDI_FONT_DIR") or None, []
    if not captions.FONT_NAME.fullmatch(name):
        name = "Sans"
        notes.append("YARDI_FONT is not a plain font name, so the captions are in the usual font.")
    if folder:
        folder = os.path.abspath(folder)              # ffmpeg is run from the cut's own folder
        if not os.path.isdir(folder):
            folder = None
            notes.append("The folder in YARDI_FONT_DIR does not exist, so its fonts were not used for the captions.")
        elif not PLAIN_PATH.fullmatch(folder):
            folder = None
            notes.append("The path in YARDI_FONT_DIR holds a character that ffmpeg reads as part of a filter "
                         "(a colon, a comma, a quote or the like), so its fonts were not used for the captions.")
    return name, folder, " ".join(notes)


def burn_filter(name: str, fonts_dir: str | None) -> str:
    """The filter that draws CAPTIONS_FILE on the picture. `name` is "ass" or "subtitles", as caption_filter() found."""
    return f"{name}=filename={CAPTIONS_FILE}" + (f":fontsdir={fonts_dir}" if fonts_dir else "")


def _draws_text(ff: str, name: str, font: str, fonts_dir: str | None) -> bool:
    """Whether this ffmpeg's subtitle filter really puts text on a frame: one caption is drawn on black and looked at."""
    with tempfile.TemporaryDirectory(prefix="yardi-captions-") as work:
        with open(os.path.join(work, CAPTIONS_FILE), "w", encoding="utf-8") as f:
            f.write(captions.write_ass([{"start": 0.0, "end": 1.0, "text": "Ag", "words": []}], 160, 90, "clean", font))
        try:
            done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=1",
                                   "-vf", burn_filter(name, fonts_dir), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                  capture_output=True, timeout=60, cwd=work)
        except (OSError, subprocess.TimeoutExpired):
            return False
    return done.returncode == 0 and max(done.stdout, default=0) > 128


def caption_filter(ff: str | None) -> str | None:
    """The filter this ffmpeg burns captions in with: "ass", "subtitles", or None when it cannot.

    It is asked once for each ffmpeg and font setting and the answer is kept, the way transitions()
    asks about xfade. Being listed is not enough. Where the filter finds no font to draw with, it
    runs, reports nothing wrong and draws nothing, and a film would come out with no captions and
    no word of why. So a listed filter is also tried, and it counts only if text appears.
    With None the film's captions are drawn by draw_captions() instead.
    """
    if not ff:
        return None
    font, fonts_dir, _ = caption_fonts()
    key = (ff, font, fonts_dir, os.environ.get("FONTCONFIG_FILE"))
    if key not in _draws:
        try:
            told = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            told = ""
        listed = set(re.findall(r"^\s*[A-Z.|]+\s+(\w+)\s+[AVN|]+->[AVN|]+\s", told, re.M))     # " .. ass   V->V   Render ASS ..."
        _draws[key] = next((name for name in ("ass", "subtitles") if name in listed and _draws_text(ff, name, font, fonts_dir)), None)
    return _draws[key]


def _caption_picture(path: str, text: str, style: str, width: int, height: int) -> None:
    """One caption line as a see-through PNG the size of the frame, drawn with Pillow in the style's place and colours.

    It follows the styles in captions.py as closely as plain drawing allows: the same letter size
    and margins, white letters with a dark edge at the bottom for Clean, gold for Karaoke, and
    white on a dark plate at the left for Lower third. The whole line is one picture, so a
    karaoke line is not filled word by word here.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    size = captions.text_size(style, width, height)
    font = ImageFont.load_default(size=size)
    plate = style == "lower-third"
    side, up = round(width * (0.06 if plate else 0.05)), round(height * {"lower-third": 0.14, "karaoke": 0.08}.get(style, 0.06))
    rows, row = [], ""
    for word in text.split():
        longer = f"{row} {word}".strip()
        if row and draw.textlength(longer, font=font) > width - 2 * side:
            rows.append(row)
            row = word
        else:
            row = longer
    text = "\n".join(rows + [row])
    at, anchor = ((side, height - up), "ld") if plate else ((width / 2, height - up), "md")
    edge = 0 if plate else max(1, round(size * 0.07))
    if plate:
        left, top, right, bottom = draw.multiline_textbbox(at, text, font=font, anchor=anchor, spacing=size // 4)
        pad = round(size * 0.25)
        draw.rectangle((left - pad, top - pad, right + pad, bottom + pad), fill=(16, 16, 16, 175))
    draw.multiline_text(at, text, font=font, anchor=anchor, align="left" if plate else "center", spacing=size // 4,
                        fill=(247, 198, 35, 255) if style == "karaoke" else (255, 255, 255, 255),
                        stroke_width=edge, stroke_fill=(0, 0, 0, 255))
    img.save(path)


def draw_captions(work: str, track: list[dict], style: str, width: int, height: int) -> str:
    """Captions for an ffmpeg that cannot draw subtitles. Returns the filter that lays them over the film, or "".

    Each line is drawn as a see-through picture by _caption_picture(). The pictures are listed
    in CAPTIONS_LIST with how long each one stays, with an empty picture wherever no line is up.
    ffmpeg reads that list as one stream and one overlay lays it over the film, so a film of
    five hundred lines costs no more to cut than a film of five. Every name in the list and in
    the filter is chosen here, and ffmpeg is run from `work` to find them.

    A line is up from the first frame at or after its start to the last frame before its end, as
    the subtitle filter has it. ffmpeg times a single picture in twenty-fifths of a second and
    the film runs at FPS, so each change is put on the latest twenty-fifth that is not after its
    frame: the frame before it then still shows what came before.
    """
    from PIL import Image

    spans = []                                    # (first frame, frame after the last, picture)
    for line in track:
        first, last = math.ceil(line["start"] * FPS - 1e-6), math.ceil(line["end"] * FPS - 1e-6)
        if last > first and (not spans or first >= spans[-1][1]):          # a line shorter than a frame is never up
            name = f"caption{len(spans):04d}.png"
            _caption_picture(os.path.join(work, name), captions.clean(line["text"]), style, width, height)
            spans.append((first, last, name))
    if not spans:
        return ""
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(os.path.join(work, "caption-none.png"))
    changes = [] if spans[0][0] == 0 else [(0, "caption-none.png")]
    for (first, last, name), after in zip(spans, spans[1:] + [None]):
        changes.append((first, name))
        if after is None or after[0] > last:
            changes.append((last, "caption-none.png"))
    rows = ["ffconcat version 1.0"]
    for (frame, name), after in zip(changes, changes[1:] + [None]):
        ticks = (after[0] * STILL_RATE // FPS - frame * STILL_RATE // FPS) if after else STILL_RATE
        rows += [f"file {name}", f"duration {ticks / STILL_RATE:.6f}"]
    rows.append("file caption-none.png")          # the list's last length counts only when a file follows it
    with open(os.path.join(work, CAPTIONS_LIST), "w") as f:
        f.write("\n".join(rows) + "\n")
    # The pictures are red, green and blue. They are brought to the film's own matrix before they are laid over it.
    return (f"movie=filename={CAPTIONS_LIST}:f=concat,scale={MATRIX},format=yuva420p[captions];"
            f"[in][captions]overlay=0:0:format=yuv420")


def caption_track(wanted: dict, voice_start: float, first: float, last: float, length: float) -> tuple[list[dict], str]:
    """The lines a film's captions show, and what its card should say about them: (track, note).

    Lines sent with their times are used as they are. Lines sent without are spread evenly from
    `first` to `last`, the part of the film between the title card and the credits, as a first
    guess. Lines made from the voiceover's own words, and lines whose times were counted from
    the voiceover's start, are moved to where the voice starts in this film, which is only known
    here. Lines made from the voiceover's words stop where the film does.
    """
    if wanted.get("from_voice"):
        track = captions.from_words(wanted.get("words") or [], voice_start, length)
        return track, "" if track else "The voiceover is not heard in this film, so it has no captions."
    lines = wanted.get("lines") or []
    if lines and lines[0].get("start") is None:
        if not last > first:
            first, last = 0.0, length
        return (captions.spread([line["text"] for line in lines], first, last),
                "The caption lines had no times, so they were spread evenly over the film. Tap them to the sound to time them.")
    if wanted.get("timed_to") == "voice":
        lines = captions.shift(lines, voice_start)
    late = sum(1 for line in lines if line["start"] >= length)
    return lines, ("" if not late else "A caption line starts after the film ends, so it is not seen." if late == 1 else
                   f"{late} caption lines start after the film ends, so they are not seen.")


def cut(ff: str, out_dir: str, stem: str, job: dict, progress: Callable[[float], None]) -> dict:
    out_dir = os.path.abspath(out_dir)             # ffmpeg is run from another folder when a colour table is used
    width, height = frame_size(job["width"], job["height"])
    def fitted(reading: str = "") -> str:
        return (f"scale={width}:{height}:force_original_aspect_ratio=decrease:{reading}{MATRIX},{TAGGED},"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS}")

    # The look goes on each clip as it is fitted, before any fade: a grade laid over a fade lifts its black.
    # A look that works in RGB is brought back to the studio's matrix afterwards, so it changes only what it means to.
    looks_dir = os.path.join(out_dir, ".looks")
    grade, graded_from = look_filter(job.get("look"), looks_dir)
    silence = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    clips = list(job["clips"])

    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".cut-") as work:
        if graded_from:
            # A colour table is copied into this cut's own folder, so removing the look while the
            # film is being cut cannot pull the table out from under it.
            try:
                shutil.copyfile(os.path.join(looks_dir, job["look"] + ".cube"), os.path.join(work, "look.cube"))
            except OSError:
                raise RuntimeError("The colour file this movie uses was removed before the cut finished.") from None
            grade, graded_from = "lut3d=file=look.cube", work

        def shaped(card: bool, reading: str = "") -> tuple[str, str | None]:
            """The filter that fits one clip to the film, and the folder ffmpeg runs it from.
            The title card and the credits keep their own colours; the look is for the clips."""
            if card or not grade:
                return fitted(reading), None
            return f"{fitted(reading)},{grade},scale={MATRIX},{TAGGED}", graded_from
        # Title and credits are drawn here and joined like any other still.
        if job.get("title_card") and job.get("title"):
            _card(os.path.join(work, "title.png"), width, height, job["title"])
            clips.insert(0, {"file": os.path.join(work, "title.png"), "media": "image", "hold": CARD_SECONDS, "card": True})
        if job.get("credits"):
            _card(os.path.join(work, "credits.png"), width, height, job["credits"], small=True)
            clips.append({"file": os.path.join(work, "credits.png"), "media": "image", "hold": CARD_SECONDS, "card": True})
        asked = wanted_joins(job, clips, transitions(ff))
        wanted = asked
        # Cut to the beat: every clip runs for a whole number of beats of the soundtrack.
        bpm = None
        if job.get("beat_sync") and job.get("music_file"):
            bpm = job.get("music_bpm") or tempo(ff, os.path.join(out_dir, job["music_file"]))
        if bpm:
            beat = 60.0 / bpm
            synced, spare = [], []         # spare: the seconds each clip has past its end, for a transition to run on with
            # Each cut is put on the frame nearest its beat, counted from the start of the run of
            # beat-timed clips. Rounding every clip's length on its own let the cuts slide by up to half
            # a frame a clip: twenty clips at 84 BPM ended most of a beat away from the beat.
            told, placed = 0.0, 0          # how far this run has got: in seconds on the beat grid, and in frames
            for clip in clips:
                clip = dict(clip)
                extra, beats, room = 0.0, 0, 0.0       # an animated preview ends where it ends
                if clip["media"] == "image":
                    beats = max(2, round((clip.get("hold") or job["still_seconds"]) / beat))
                    extra = MAX_OVERLAP    # a still can be held for as long as a transition needs
                elif clip["media"] == "video":
                    source = os.path.join(out_dir, clip["file"])
                    room = (probe(ff, source)[0] if os.path.exists(source) else 0.0) - (clip.get("start") or 0.0)
                    beats = int(min(room, clip.get("length") or room) / beat + 1e-6)
                if beats >= 1:
                    told += beats * beat
                    edge = round(told * FPS)
                    clip["hold" if clip["media"] == "image" else "length"] = (edge - placed) / FPS
                    placed = edge
                else:
                    told, placed = 0.0, 0  # a clip that keeps its own length: the count starts again after it
                if clip["media"] == "video":
                    extra = max(0.0, room - (clip.get("length") or room))
                synced.append(clip)
                spare.append(extra)
            clips = synced
            if any(wanted):
                wanted = centre_on_beats(clips, wanted, spare)
        # How long the title card really holds: cutting to the beat may have moved it off CARD_SECONDS.
        opening = clips[0]["hold"] if job.get("title_card") and job.get("title") else 0.0
        target = film_target(job)
        steps = len(clips) + (4 if target is not None else 2)      # levelling renders the mix, measures it, then encodes
        segments, counts = [], []
        for i, clip in enumerate(clips):
            source = os.path.join(out_dir, clip["file"])
            if not os.path.exists(source):
                raise RuntimeError("A take in this movie was deleted before the cut finished.")
            segment = os.path.join(work, f"seg{i:03d}.mp4")
            shape, run_from = shaped(bool(clip.get("card")), read_as(ff, source) if clip["media"] == "video" else "")
            if clip["media"] == "image":
                # A still is read at the film's own rate and written as a count of frames. Read at ffmpeg's
                # usual 25 a second and converted, a hold half a second longer was not always 12 frames longer.
                held = max(1, round((clip.get("hold") or job["still_seconds"]) * FPS))
                picture = ["-framerate", str(FPS), "-loop", "1", "-i", source]
                made = _run(ff, [*picture, *silence, "-vf", shape, "-frames:v", str(held), "-shortest", *VIDEO, *AUDIO, segment], run_from)
            elif clip["media"] == "animation":
                frames = os.path.join(work, f"frames{i:03d}")
                os.mkdir(frames)
                rate = _animation_frames(source, frames)
                picture = ["-framerate", f"{rate:.3f}", "-i", os.path.join(frames, "f%05d.png")]
                made = _run(ff, [*picture, *silence, "-vf", shape, "-shortest", *VIDEO, *AUDIO, segment], run_from)
            else:
                # Trim: start is a seek on the input, length caps what is written.
                seek = ["-ss", f"{clip['start']:.3f}"] if clip.get("start") else []
                # -t stops the sound; -frames:v makes the picture a whole number of frames and no more.
                keep = (["-t", f"{clip['length']:.3f}", "-frames:v", str(max(1, round(clip["length"] * FPS)))]
                        if clip.get("length") else [])
                if probe(ff, source)[1]:
                    made = _run(ff, [*seek, "-i", source, *keep, "-vf", shape, *VIDEO, *AUDIO, segment], run_from)
                else:
                    made = _run(ff, [*seek, "-i", source, *silence, *keep, "-vf", shape, "-shortest", *VIDEO, *AUDIO, segment], run_from)
                if not made:
                    # A start time at or past the clip's end leaves no picture. Said plainly, not as ffmpeg's words.
                    raise RuntimeError("A clip in this movie has no picture left after its start time. Start it earlier.")
            segments.append(segment)
            counts.append(made)
            progress((i + 1) / steps)

        joins = fit_joins(wanted, counts)
        joined, pictures = _join(ff, work, segments, counts, joins)
        length = probe(ff, joined)[0]
        progress((len(clips) + 1) / steps)

        name = stem + ".mp4"
        final = os.path.join(out_dir, name)
        # Muted clip sound stays in the mix as silence, because that track is what sets the film's length.
        base = "[0:a]aresample=48000,volume=0[base]" if job.get("mute_clips") else "[0:a]aresample=48000[base]"
        inputs, filters, mix = ["-i", joined], [base], ["[base]"]
        stereo = "aresample=48000,aformat=channel_layouts=stereo"
        note = ""
        # A transition that was asked for and came out shorter, or as a cut, is said on the film's card.
        short = sum(1 for want, got in zip(asked, joins) if want and (not got or got[1] < round(want[1] * FPS) - 2))
        if short:
            note = ("A transition was shortened or left out, because a clip beside it has too little footage for it." if short == 1 else
                    f"{short} transitions were shortened or left out, because the clips beside them have too little footage for them.")
        duck = (job.get("duck") or 0.0) if job.get("voice_file") and job.get("music_file") else 0.0
        start = 0.0
        if job.get("voice_file"):
            voice = os.path.join(out_dir, job["voice_file"])
            # The voice waits for the title card to end, unless a start time was chosen.
            start = opening if job.get("voice_start") is None else job["voice_start"]
            late = ""
            if start >= length:
                late = "The voiceover is set to start after the picture ends, so it is not heard. Start it earlier or add clips."
            elif start + probe(ff, voice)[0] > length + 0.25:
                late = "The voiceover is longer than the picture, so its end was cut off. Add clips or shorten the script."
            note = " ".join(part for part in (note, late) if part)
            inputs += ["-i", voice]
            wait = f",adelay=delays={round(start * 1000)}:all=1" if start > 0 else ""
            filters.append(f"[{len(mix)}:a]{stereo}{wait}[voice]")
            if duck:
                # The music listens to a copy of the voice, taken after the wait, so the music drops when
                # the voice is heard and not before. The copy is padded with silence: the compressor
                # stops as soon as either of its inputs ends, and the voice ends before the film does.
                filters.append("[voice]asplit=2[spoken][heard];[heard]apad[key]")
            mix.append("[spoken]" if duck else "[voice]")
        if job.get("music_file"):
            # Loop the soundtrack so it always covers the picture; the mix stops with the picture.
            inputs += ["-stream_loop", "-1", "-i", os.path.join(out_dir, job["music_file"])]
            fade_in, fade_out = fit_fades(job.get("fade_in") or 0.0, job.get("fade_out") or 0.0, length)
            music = f"[{len(mix)}:a]{stereo},volume={job['music_volume']:.2f}"
            if fade_in > 0:
                music += f",afade=t=in:st=0:d={fade_in:.3f}"
            if duck:
                filters.append(music + "[bed]")
                music = "[bed][key]" + duck_filter(duck, mean_level(ff, voice))
            if fade_out > 0:
                # A looped soundtrack is cut wherever the picture ends. The fade brings it to silence there.
                music += f",afade=t=out:st={length - fade_out:.3f}:d={fade_out:.3f}"
            filters.append(music + "[music]")
            mix.append("[music]")
        measured = {}
        # Captions go on the joined film: over any look, and under the film's own fades so that they fade with it.
        burn, written = "", None
        if job.get("captions"):
            style = job["captions"].get("style") or "clean"
            closing = clips[-1]["hold"] if job.get("credits") else 0.0
            track, said = caption_track(job["captions"], start, opening, length - closing, length)
            font, fonts_dir, font_note = caption_fonts()
            drawer = caption_filter(ff)
            if track and drawer:
                with open(os.path.join(work, CAPTIONS_FILE), "w", encoding="utf-8") as f:
                    f.write(captions.write_ass(track, width, height, style, font))
                burn, said = burn_filter(drawer, fonts_dir), " ".join(part for part in (said, font_note) if part)
            elif track:
                burn = draw_captions(work, track, style, width, height)
                said = " ".join(part for part in (said, (
                    "This ffmpeg cannot draw subtitles, so the studio drew the captions itself, a line at a time."
                    + (" The words are not filled in one by one." if style == "karaoke" else ""))) if part)
            note = " ".join(part for part in (note, said) if part)
            # What the film shows is kept with it: the lines as they were timed here, for Reuse and for the files to download.
            written = {key: job["captions"][key] for key in ("from_voice", "timed_to") if job["captions"].get(key)}
            written.update(style=style, lines=track)
            if written.get("timed_to"):
                written["voice_at"] = round(start, 3)      # so the page can count the lines from the voiceover again
            if job["captions"].get("lines") and job["captions"]["lines"][0].get("start") is None:
                written["spread"] = True
        # The film's own fades cover everything: the picture goes to black and the whole mix to silence.
        # The picture is copied as it was joined unless it fades or has captions, and then it is encoded once more.
        fading, hush = film_fades(job, length, pictures)
        picture, run_from = ["-c:v", "copy"], None
        if burn or fading:
            # The frame count is given, or ffmpeg repeats the last frame to fill the moment by which the sound runs longer.
            picture = ["-vf", ",".join(part for part in (burn, fading) if part), *VIDEO,
                       *(["-frames:v", str(pictures)] if pictures else [])]
            run_from = work if burn else None      # the captions are read from this cut's own folder
        mixing = f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0{hush}"
        if target is not None:
            filters.append(f"{mixing},{limiter(ff, -1.0)}[out]")
            marks = iter((len(clips) + 2, len(clips) + 3))           # the mix is rendered, then it is measured
            measured = _write_levelled(ff, work, inputs, ";".join(filters), length, target, final,
                                       lambda: progress(next(marks) / steps), picture, run_from)
        elif len(mix) == 1 and not job.get("mute_clips") and not fading:
            # The clips' own sound is the whole mix. It is written the same way with captions as without:
            # only the picture is encoded once more, so the sound of a captioned film is the sound it had.
            _run(ff, ["-i", joined, *picture, *AUDIO, "-movflags", "+faststart", final], run_from)
        else:
            # The mix is rendered on its own and then set beside the picture. Mixed in the same run that
            # copies the picture, ffmpeg closed the film when the picture ran out, before the mixer had
            # handed over its last tenth of a second, and the film's sound ended that much early.
            filters.append(f"{mixing}[out]")
            mixed, keep = os.path.join(work, "mix.wav"), ["-t", f"{length:.3f}"]
            _run(ff, [*inputs, "-filter_complex", ";".join(filters), "-map", "[out]",
                      "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", *keep, mixed])
            _run(ff, ["-i", joined, "-i", mixed, "-map", "0:v", "-map", "1:a", *picture, *AUDIO, *keep,
                      "-movflags", "+faststart", final], run_from)

    levelling_note = measured.pop("note", "")          # why the film stopped short of its loudness target, if it did
    result = {"file": name, "media": "video", "seconds": round(length, 1), "width": width, "height": height, **measured}
    if written:
        result["captions"] = written
    if bpm:
        result["bpm"] = bpm
    elif job.get("beat_sync") and job.get("music_file"):
        note = (note + " " if note else "") + "No steady beat was found in the soundtrack, so the clips kept their own lengths."
    note = " ".join(part for part in (note, levelling_note) if part)
    if note:
        result["note"] = note
    return result


# Mastering presets. The loudness targets are the ones streaming services normalise to
# (about -14 LUFS for Spotify, YouTube, Tidal and Amazon; about -16 for Apple Music), with a
# true peak of -1 dBTP so lossy encoders have headroom. The vocal chain follows the usual
# studio order: cut the rumble, compress, de-ess, then add presence.
MASTERS = {
    "vocal": ("Vocal chain", -16.0, (
        "highpass=f=80,"
        "acompressor=threshold=-18dB:ratio=3:attack=10:release=160:makeup=2,"
        "deesser=i=0.4,"
        "equalizer=f=3500:t=q:w=1.2:g=2.5,"
    )),
    "music": ("Streaming master", -14.0, "highpass=f=25,acompressor=threshold=-14dB:ratio=2:attack=25:release=250,"),
    "music-quiet": ("Dynamic master", -16.0, "highpass=f=25,"),
}


def master(ff: str, source: str, target: str, preset: str) -> dict:
    """Run a mastering chain over a sound file. Returns the loudness measured before and after."""
    name, lufs, chain = MASTERS[preset]
    graph = f"{chain}loudnorm=I={lufs}:TP=-1.0:LRA=11:print_format=json"
    done = subprocess.run(
        [ff, "-hide_banner", "-nostats", "-y", "-i", source, "-af", graph, "-ar", "48000", "-ac", "2", target],
        capture_output=True, text=True,
    )
    if done.returncode != 0 or not os.path.exists(target):
        tail = " ".join(done.stderr.strip().splitlines()[-2:]) or "unknown error"
        raise RuntimeError(f"ffmpeg could not master that take: {tail}")
    stats = loudness_report(done.stderr)

    def number(key):
        return round(stats[key], 1) if key in stats else None

    return {"preset": name, "target_lufs": lufs, "lufs_before": number("input_i"),
            "lufs": number("output_i"), "true_peak": number("output_tp")}


# ---------- Your own song and footage ----------
# An uploaded file is untrusted, so ffmpeg may open it only as one of these containers and only from
# the local disk. A playlist or an edit script can name other files on this machine or an address;
# with the list in place ffmpeg refuses those before it reads anything they point to.
UPLOAD_FORMATS = ("wav", "mp3", "flac", "ogg", "mov", "matroska")     # mov is also MP4 and M4A; matroska is also WebM
MAX_UPLOAD_SIDE = 8192               # a larger frame can exhaust memory while it is decoded
# -max_pixels makes ffmpeg's own decoder refuse a frame with more pixels than the largest allowed
# square. It is the limit that cannot be talked around: the size in ffmpeg's report is text, and a
# tag inside the file can put text of its own into that report.
UPLOAD_INPUT = ["-nostdin", "-protocol_whitelist", "file", "-format_whitelist", ",".join(UPLOAD_FORMATS),
                "-max_pixels", str(MAX_UPLOAD_SIDE * MAX_UPLOAD_SIDE)]


def inspect(ff: str, path: str) -> dict | None:
    """What an uploaded file holds, or None when it is not a sound or video file this studio reads.

    Returns seconds (0.0 when the header gives no length), audio (has a sound stream), mono (that
    stream has one channel), video (has a picture that is not cover art) and the picture's width and
    height as stored.

    This reads ffmpeg's report, which is text, so it is a first look and not a guarantee. Most tags
    are printed deeper than the two spaces read here, so a title that says "Duration: ..." changes
    nothing, but a stream's language tag is printed inside its own line and may hold any text, even
    a line break. Three things keep that from mattering: the size is read after the last "Video:"
    of a line, where only ffmpeg's own words follow; of several picture lines the largest counts,
    so a forged line can make a file look bigger but never smaller; and the limits that protect the
    machine are enforced by ffmpeg (-max_pixels, -t) and by measuring the studio's own copy.
    """
    try:
        text = subprocess.run([ff, "-hide_banner", *UPLOAD_INPUT, "-i", path], capture_output=True,
                              encoding="utf-8", errors="replace", timeout=120).stderr
    except (OSError, subprocess.TimeoutExpired):
        return None
    opened = re.search(r"^Input #0, (\S+), from ", text, re.M)
    if not opened or opened[1].split(",")[0] not in UPLOAD_FORMATS:
        return None
    # A frame over the pixel limit is refused by the decoder, and its stream is then listed with no
    # size. That must not read as "no picture", or the file would be kept as its sound alone.
    too_big = "exceeds specified max pixel count" in text
    length = re.search(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text, re.M)
    streams = re.findall(r"^  Stream #0:\d+.*$", text, re.M)
    pictures = [s for s in streams if ": Video: " in s and "(attached pic)" not in s]
    sizes = [re.search(r", (\d+)x(\d+)(?=[ ,]|$)", s.rsplit(": Video: ", 1)[1]) for s in pictures]
    size = max((m for m in sizes if m), key=lambda m: max(int(m[1]), int(m[2])), default=None)
    sounds = [s for s in streams if ": Audio: " in s]
    return {
        "seconds": int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) if length else 0.0,
        "audio": bool(sounds),
        "mono": bool(sounds) and bool(re.search(r" Hz, (?:mono|1 channels)(?:,|$)", sounds[0])),
        "video": bool(size),
        "width": int(size[1]) if size else None,
        "height": int(size[2]) if size else None,
        "too_big": too_big,
    }


def bring_in(ff: str, source: str, target: str, found: dict, picture: bool, limit: float) -> bool:
    """Make this studio's own copy of an uploaded file, given what inspect() found in it.

    The file as sent is never kept. With a picture the copy is H.264 and AAC in an MP4, turned
    upright, with square pixels, at FPS frames a second and the size frame_size() gives (at most
    MAX_SIDE on the long side). Without one it is 48 kHz stereo WAV. Tags, chapters, subtitles and
    attachments are left behind, and nothing after `limit` seconds is written.
    Returns False when ffmpeg could not do it.
    """
    args = [*UPLOAD_INPUT, "-i", source, "-sn", "-dn", "-map_metadata", "-1", "-map_metadata:s", "-1",
            "-map_chapters", "-1", "-t", f"{limit:.3f}"]
    # ffmpeg's own mono-to-stereo mix takes 3 dB off each side. Copying the one channel to both keeps the level.
    both_sides = ["-af", "pan=stereo|c0=c0|c1=c0"] if found.get("mono") else []
    if picture:
        wide = "iw*sar"                                           # the width as it is shown, not as it is stored
        shrink = f"min(1,{MAX_SIDE}/max({wide},ih))"
        # The frame rate is changed here, in the filter. Left to the output's -r alone, footage faster
        # than FPS came out two frames longer than it was, with its picture that much behind its sound.
        fit = (f"fps={FPS},scale=w='max(2,trunc({wide}*{shrink}/2)*2)':h='max(2,trunc(ih*{shrink}/2)*2)'"
               f":{read_as(ff, source)}{MATRIX},{TAGGED},setsar=1")
        args += ["-map", "0:V:0", "-vf", fit, *VIDEO]             # V: a real picture, never cover art
        args += ["-map", "0:a:0", *both_sides, *AUDIO] if found.get("audio") else ["-an"]
        args += ["-movflags", "+faststart"]
    else:
        args += ["-map", "0:a:0", "-vn", *both_sides, "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
    try:
        done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", *args, target],
                              capture_output=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and os.path.exists(target)


def last_picture(ff: str, source: str, target: str) -> bool:
    """Write the last frame of a video's picture to `target` as a PNG. Returns False when there is none.

    The quick way looks at the final second of the file and keeps the last frame it finds. A file
    whose sound runs on after its picture has no picture in that second, so the whole picture is
    then read from the start. Each frame overwrites the one before, so what is left is the last.
    """
    # Read the way the reel shows the video, and written with no colour chunks, so the still looks like the frame it was.
    plain = f"scale={(read_as(ff, source) or 'in_color_matrix=auto:').rstrip(':')},format=rgb24,{PLAIN_PNG}"
    for seek in (["-sseof", "-1"], []):
        if os.path.exists(target):
            os.remove(target)
        try:
            done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *seek, "-i", source,
                                   "-map", "0:V:0", "-vf", plain, "-update", "1", target], capture_output=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if done.returncode == 0 and os.path.exists(target) and os.path.getsize(target) > 0:
            return True
    return False
