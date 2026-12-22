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

FPS = 24
MAX_SIDE = 1280
AUDIO = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
VIDEO = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def ffmpeg_path() -> str | None:
    """YARDI_FFMPEG, then ffmpeg on PATH, then the binary bundled with imageio-ffmpeg."""
    found = os.environ.get("YARDI_FFMPEG") or shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(ff: str, args: list[str]) -> None:
    done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if done.returncode != 0:
        tail = " ".join(done.stderr.strip().splitlines()[-2:]) or "unknown error"
        raise RuntimeError(f"ffmpeg could not finish the cut: {tail}")


def probe(ff: str, path: str) -> tuple[float, bool]:
    """(duration in seconds, has an audio stream), read from ffmpeg's own description of the file."""
    text = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
    seconds = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3]) if match else 0.0
    return seconds, bool(re.search(r"Stream #\S+.*Audio:", text))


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
# The loudness a finished film is levelled to: the same targets the mastering presets use. loudnorm
# is asked for -1.5 dBTP, not -1, because the AAC encoder overshoots by a few tenths of a dB (measured
# here: up to 0.3) and the film as it is stored should stay under -1 dBTP.
FILM_LOUDNESS = {"speech": -16.0, "music": -14.0}
FILM_PEAK = -1.5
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


def level_filter(stats: dict, target: float) -> str | None:
    """The second loudnorm pass, built from what the first pass measured, or None for silence.

    With the measurements loudnorm can turn the whole film up or down by one fixed amount. It does
    that when the peaks allow it, and otherwise falls back to its own moving gain and limiter.
    The loudness range target is kept at least as wide as the film's own, so quiet scenes stay quiet.
    """
    needed = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    if any(key not in stats for key in needed) or stats["input_i"] < -70.0:
        return None

    def within(key: str, low: float, high: float) -> str:
        return f"{max(low, min(high, stats[key])):.2f}"      # inside the range the filter accepts, as plain digits

    return (
        f"loudnorm=I={target}:TP={FILM_PEAK}:LRA={within('input_lra', 11.0, 50.0)}"
        f":measured_I={within('input_i', -99.0, 0.0)}:measured_TP={within('input_tp', -99.0, 99.0)}"
        f":measured_LRA={within('input_lra', 0.0, 99.0)}:measured_thresh={within('input_thresh', -99.0, 0.0)}"
        f":offset={within('target_offset', -99.0, 99.0)}:linear=true:print_format=json"
    )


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
                    final: str, tick: Callable[[], None]) -> dict:
    """Write the film with its sound levelled to `target` LUFS. Returns what was measured.

    loudnorm has to hear the whole film before it can turn it up or down by one amount, so the mix
    is rendered once to a WAV, measured, and brought to the target as it is encoded. The finished
    file is then measured again: the numbers on the take are the film's own, after the AAC encoder,
    and not what the filter aimed for. A silent film is written as it is and has no numbers.
    """
    joined, mixed, keep = inputs[1], os.path.join(work, "mix.wav"), ["-t", f"{length:.3f}"]     # inputs opens with the joined film
    _run(ff, [*inputs, "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_f32le", "-ar", "48000", "-ac", "2", *keep, mixed])
    tick()
    before = measure(ff, mixed, f"loudnorm=I={target}:TP={FILM_PEAK}:LRA=11:print_format=json")
    tick()
    levelling = level_filter(before, target)
    _run(ff, [
        "-i", joined, "-i", mixed, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        *(["-af", levelling] if levelling else []), *AUDIO, *keep, "-movflags", "+faststart", final,
    ])
    after = measure(ff, final) if levelling else {}
    if "input_i" not in after or "input_tp" not in after:
        return {}
    return {"target_lufs": target, "lufs_before": round(before["input_i"], 1),
            "lufs": round(after["input_i"], 1), "true_peak": round(after["input_tp"], 1)}


def cut(ff: str, out_dir: str, stem: str, job: dict, progress: Callable[[float], None]) -> dict:
    width, height = frame_size(job["width"], job["height"])
    fit = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS}"
    )
    silence = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    clips = list(job["clips"])

    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".cut-") as work:
        # Title and credits are drawn here and joined like any other still.
        if job.get("title_card") and job.get("title"):
            _card(os.path.join(work, "title.png"), width, height, job["title"])
            clips.insert(0, {"file": os.path.join(work, "title.png"), "media": "image", "hold": CARD_SECONDS})
        if job.get("credits"):
            _card(os.path.join(work, "credits.png"), width, height, job["credits"], small=True)
            clips.append({"file": os.path.join(work, "credits.png"), "media": "image", "hold": CARD_SECONDS})
        # Cut to the beat: every clip runs for a whole number of beats of the soundtrack.
        bpm = None
        if job.get("beat_sync") and job.get("music_file"):
            bpm = job.get("music_bpm") or tempo(ff, os.path.join(out_dir, job["music_file"]))
        if bpm:
            beat = 60.0 / bpm
            synced = []
            for clip in clips:
                clip = dict(clip)
                if clip["media"] == "image":
                    wanted = clip.get("hold") or job["still_seconds"]
                    clip["hold"] = max(2, round(wanted / beat)) * beat
                elif clip["media"] == "video":
                    source = os.path.join(out_dir, clip["file"])
                    room = (probe(ff, source)[0] if os.path.exists(source) else 0.0) - (clip.get("start") or 0.0)
                    beats = int(min(room, clip.get("length") or room) / beat + 1e-6)
                    if beats >= 1:
                        clip["length"] = beats * beat
                synced.append(clip)
            clips = synced
        # How long the title card really holds: cutting to the beat may have moved it off CARD_SECONDS.
        opening = clips[0]["hold"] if job.get("title_card") and job.get("title") else 0.0
        target = film_target(job)
        steps = len(clips) + (4 if target is not None else 2)      # levelling renders the mix, measures it, then encodes
        segments = []
        for i, clip in enumerate(clips):
            source = os.path.join(out_dir, clip["file"])
            if not os.path.exists(source):
                raise RuntimeError("A take in this movie was deleted before the cut finished.")
            segment = os.path.join(work, f"seg{i:03d}.mp4")
            if clip["media"] == "image":
                picture = ["-loop", "1", "-t", str(clip.get("hold") or job["still_seconds"]), "-i", source]
                _run(ff, [*picture, *silence, "-vf", fit, "-shortest", *VIDEO, *AUDIO, segment])
            elif clip["media"] == "animation":
                frames = os.path.join(work, f"frames{i:03d}")
                os.mkdir(frames)
                rate = _animation_frames(source, frames)
                picture = ["-framerate", f"{rate:.3f}", "-i", os.path.join(frames, "f%05d.png")]
                _run(ff, [*picture, *silence, "-vf", fit, "-shortest", *VIDEO, *AUDIO, segment])
            else:
                # Trim: start is a seek on the input, length caps what is written.
                seek = ["-ss", f"{clip['start']:.3f}"] if clip.get("start") else []
                keep = ["-t", f"{clip['length']:.3f}"] if clip.get("length") else []
                if probe(ff, source)[1]:
                    _run(ff, [*seek, "-i", source, *keep, "-vf", fit, *VIDEO, *AUDIO, segment])
                else:
                    _run(ff, [*seek, "-i", source, *silence, *keep, "-vf", fit, "-shortest", *VIDEO, *AUDIO, segment])
            segments.append(segment)
            progress((i + 1) / steps)

        listing = os.path.join(work, "list.txt")
        with open(listing, "w") as f:
            f.writelines(f"file '{os.path.basename(s)}'\n" for s in segments)
        joined = os.path.join(work, "joined.mp4")
        _run(ff, ["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", joined])
        length = probe(ff, joined)[0]
        progress((len(clips) + 1) / steps)

        name = stem + ".mp4"
        final = os.path.join(out_dir, name)
        # Muted clip sound stays in the mix as silence, because that track is what sets the film's length.
        base = "[0:a]aresample=48000,volume=0[base]" if job.get("mute_clips") else "[0:a]aresample=48000[base]"
        inputs, filters, mix = ["-i", joined], [base], ["[base]"]
        stereo = "aresample=48000,aformat=channel_layouts=stereo"
        note = ""
        duck = (job.get("duck") or 0.0) if job.get("voice_file") and job.get("music_file") else 0.0
        if job.get("voice_file"):
            voice = os.path.join(out_dir, job["voice_file"])
            # The voice waits for the title card to end, unless a start time was chosen.
            start = opening if job.get("voice_start") is None else job["voice_start"]
            if start >= length:
                note = "The voiceover is set to start after the picture ends, so it is not heard. Start it earlier or add clips."
            elif start + probe(ff, voice)[0] > length + 0.25:
                note = "The voiceover is longer than the picture, so its end was cut off. Add clips or shorten the script."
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
        mixing = f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0"
        if target is not None:
            filters.append(f"{mixing},{LIMITER}[out]")
            marks = iter((len(clips) + 2, len(clips) + 3))           # the mix is rendered, then it is measured
            measured = _write_levelled(ff, work, inputs, ";".join(filters), length, target, final,
                                       lambda: progress(next(marks) / steps))
        elif len(mix) == 1 and not job.get("mute_clips"):
            _run(ff, ["-i", joined, "-c", "copy", "-movflags", "+faststart", final])
        else:
            filters.append(f"{mixing}[out]")
            _run(ff, [
                *inputs, "-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[out]",
                "-c:v", "copy", *AUDIO, "-t", f"{length:.3f}", "-movflags", "+faststart", final,
            ])

    result = {"file": name, "media": "video", "seconds": round(length, 1), "width": width, "height": height, **measured}
    if bpm:
        result["bpm"] = bpm
    elif job.get("beat_sync") and job.get("music_file"):
        note = (note + " " if note else "") + "No steady beat was found in the soundtrack, so the clips kept their own lengths."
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
        fit = f"fps={FPS},scale=w='max(2,trunc({wide}*{shrink}/2)*2)':h='max(2,trunc(ih*{shrink}/2)*2)',setsar=1"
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
    for seek in (["-sseof", "-1"], []):
        if os.path.exists(target):
            os.remove(target)
        try:
            done = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *seek, "-i", source,
                                   "-map", "0:V:0", "-update", "1", target], capture_output=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if done.returncode == 0 and os.path.exists(target) and os.path.getsize(target) > 0:
            return True
    return False
