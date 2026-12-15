"""Cut takes into one finished movie with ffmpeg.

Clips (videos, animated previews and stills) are normalised to one frame size
and frame rate, joined in order, and an optional voiceover and soundtrack are
mixed over whatever sound the clips already carry.
"""
from __future__ import annotations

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
        steps = len(clips) + 2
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
        inputs, filters, mix = ["-i", joined], ["[0:a]aresample=48000[base]"], ["[base]"]
        stereo = "aresample=48000,aformat=channel_layouts=stereo"
        note = ""
        if job.get("voice_file"):
            voice = os.path.join(out_dir, job["voice_file"])
            if probe(ff, voice)[0] > length + 0.25:
                note = "The voiceover is longer than the picture, so its end was cut off. Add clips or shorten the script."
            inputs += ["-i", voice]
            filters.append(f"[{len(mix)}:a]{stereo}[voice]")
            mix.append("[voice]")
        if job.get("music_file"):
            # Loop the soundtrack so it always covers the picture; the mix stops with the picture.
            inputs += ["-stream_loop", "-1", "-i", os.path.join(out_dir, job["music_file"])]
            filters.append(f"[{len(mix)}:a]{stereo},volume={job['music_volume']:.2f}[music]")
            mix.append("[music]")
        if len(mix) == 1:
            _run(ff, ["-i", joined, "-c", "copy", "-movflags", "+faststart", final])
        else:
            filters.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0[out]")
            _run(ff, [
                *inputs, "-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[out]",
                "-c:v", "copy", *AUDIO, "-t", f"{length:.3f}", "-movflags", "+faststart", final,
            ])

    result = {"file": name, "media": "video", "seconds": round(length, 1), "width": width, "height": height}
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
    import json

    name, lufs, chain = MASTERS[preset]
    graph = f"{chain}loudnorm=I={lufs}:TP=-1.0:LRA=11:print_format=json"
    done = subprocess.run(
        [ff, "-hide_banner", "-nostats", "-y", "-i", source, "-af", graph, "-ar", "48000", "-ac", "2", target],
        capture_output=True, text=True,
    )
    if done.returncode != 0 or not os.path.exists(target):
        tail = " ".join(done.stderr.strip().splitlines()[-2:]) or "unknown error"
        raise RuntimeError(f"ffmpeg could not master that take: {tail}")
    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", done.stderr, re.S)
    stats = json.loads(found[0]) if found else {}

    def number(key):
        try:
            return round(float(stats[key]), 1)
        except (KeyError, ValueError):
            return None

    return {"preset": name, "target_lufs": lufs, "lufs_before": number("input_i"),
            "lufs": number("output_i"), "true_peak": number("output_tp")}


# ---------- Your own song and footage ----------
# An uploaded file is untrusted, so ffmpeg may open it only as one of these containers and only from
# the local disk. A playlist or an edit script can name other files on this machine or an address;
# with the list in place ffmpeg refuses those before it reads anything they point to.
UPLOAD_FORMATS = ("wav", "mp3", "flac", "ogg", "mov", "matroska")     # mov is also MP4 and M4A; matroska is also WebM
UPLOAD_INPUT = ["-nostdin", "-protocol_whitelist", "file", "-format_whitelist", ",".join(UPLOAD_FORMATS)]


def inspect(ff: str, path: str) -> dict | None:
    """What an uploaded file holds, or None when it is not a sound or video file this studio reads.

    Returns seconds (0.0 when the header gives no length), audio (has a sound stream), mono (that
    stream has one channel), video (has a picture that is not cover art) and the picture's width and
    height as stored. Only lines ffmpeg itself indents by two spaces are read: a tag inside the file
    is printed deeper, so a title that says "Duration: ..." changes nothing.
    """
    try:
        text = subprocess.run([ff, "-hide_banner", *UPLOAD_INPUT, "-i", path], capture_output=True,
                              encoding="utf-8", errors="replace", timeout=120).stderr
    except (OSError, subprocess.TimeoutExpired):
        return None
    opened = re.search(r"^Input #0, (\S+), from ", text, re.M)
    if not opened or opened[1].split(",")[0] not in UPLOAD_FORMATS:
        return None
    length = re.search(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text, re.M)
    streams = re.findall(r"^  Stream #0:\d+.*$", text, re.M)
    pictures = [s for s in streams if ": Video: " in s and "(attached pic)" not in s]
    size = re.search(r", (\d+)x(\d+)(?=[ ,]|$)", pictures[0]) if pictures else None
    sounds = [s for s in streams if ": Audio: " in s]
    return {
        "seconds": int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) if length else 0.0,
        "audio": bool(sounds),
        "mono": bool(sounds) and bool(re.search(r" Hz, (?:mono|1 channels)(?:,|$)", sounds[0])),
        "video": bool(size),
        "width": int(size[1]) if size else None,
        "height": int(size[2]) if size else None,
    }


def bring_in(ff: str, source: str, target: str, found: dict, picture: bool, limit: float) -> bool:
    """Make this studio's own copy of an uploaded file, given what inspect() found in it.

    The file as sent is never kept. With a picture the copy is H.264 and AAC in an MP4, turned
    upright, with square pixels, at FPS frames a second and the size frame_size() gives (at most
    MAX_SIDE on the long side). Without one it is 48 kHz stereo WAV. Tags, chapters, subtitles and
    attachments are left behind, and nothing after `limit` seconds is written.
    Returns False when ffmpeg could not do it.
    """
    args = [*UPLOAD_INPUT, "-i", source, "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1", "-t", f"{limit:.3f}"]
    # ffmpeg's own mono-to-stereo mix takes 3 dB off each side. Copying the one channel to both keeps the level.
    both_sides = ["-af", "pan=stereo|c0=c0|c1=c0"] if found.get("mono") else []
    if picture:
        wide = "iw*sar"                                           # the width as it is shown, not as it is stored
        shrink = f"min(1,{MAX_SIDE}/max({wide},ih))"
        fit = f"scale=w='max(2,trunc({wide}*{shrink}/2)*2)':h='max(2,trunc(ih*{shrink}/2)*2)',setsar=1"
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
