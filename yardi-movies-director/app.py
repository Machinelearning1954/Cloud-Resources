"""Yardi Movies Director - a free, self-hosted AI image and video studio.

No accounts, no subscriptions, no credit metering: generations run on your own
hardware with open-weights models, so the only limit is your GPU.
"""
from __future__ import annotations

import io
import json
import math
import os
import queue
import random
import re
import shutil
import tempfile
import threading
import time
import uuid

from flask import Flask, Request, Response, jsonify, request, send_from_directory
from flask.json.provider import DefaultJSONProvider
from werkzeug.exceptions import RequestEntityTooLarge

import arena
import audio
import captions
import movie
from engines import pick_engine
from registry import ASPECTS, MODELS

APP_NAME = "Yardi Movies Director"
MAX_PROMPT = 2000
MAX_CONTEXT = 1000
MAX_SCRIPT = 5000
MAX_BATCH = 4
MAX_CLIPS = 60
MB = 1024 * 1024
MAX_UPLOAD_BYTES = 25 * MB           # one uploaded picture
MAX_UPLOAD_SIDE = 2048
# Your own song and footage. These limits protect the machine; they are not usage caps.
MAX_MEDIA_BYTES = 500 * MB           # one sound or video file (a four-minute WAV is about 42 MB)
MAX_SOUND_SECONDS = 15 * 60
MAX_FOOTAGE_SECONDS = 5 * 60
MAX_FOOTAGE_SIDE = movie.MAX_UPLOAD_SIDE   # a larger frame can exhaust memory while it is decoded
NOT_MEDIA = ("That file is not sound or video this studio can read. "
             "It takes WAV, MP3, FLAC, OGG, M4A, MP4, MOV, MKV and WebM.")
TRASH_SECONDS = 30       # how long a deleted take can be restored with Undo
TAKE_FILE = re.compile(r"[0-9a-f]{32}\.(?:png|webp|mp4|wav)")     # every take's file: a name the studio chose, and its kind
MAX_FADE_SECONDS = 5.0
MAX_VOICE_START = 600.0  # seconds into the film; a clip can be no longer than this either
MAX_CLIP_SECONDS = 600.0 # the longest one clip may run in a film
MAX_CLIP_START = MAX_CLIPS * MAX_CLIP_SECONDS   # the longest film there can be, so the latest a clip taken from one could start
MAX_SEED = 2**32 - 1
MAX_CUBE_BYTES = 16 * MB # one colour table; the largest in common use, 65 points a side, is about 8 MB of text
MAX_LOOKS = 50           # colour tables kept at once (protects the disk; not a usage cap)
NOT_CUBE = ("That file is not a colour table this studio can read. It takes a 3D .cube file "
            f"of up to {movie.MAX_CUBE_SIDE} points a side, with the usual 0 to 1 range.")


# A number as a person types one: digits, a point, an exponent. Python's own float() also takes "inf",
# "nan", "1_0" and the digits of every other script, and none of those is what a box in the page sends.
PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
UNREADABLE = "The studio could not read that request. It takes JSON: one object, with the settings in it."
SEED_RULE = f"A seed is a whole number from 0 to {MAX_SEED}."
STILL_RULE = "A picture stays up for 1 to 15 seconds."
# The trim of one clip in a movie: its name in the request, its limits, and what is said when it is outside them.
CLIP_NUMBERS = (
    ("hold", 1.0, 15.0, STILL_RULE),
    ("start", 0.0, MAX_CLIP_START, f"A clip can start from 0 to {MAX_CLIP_START:g} seconds into its take."),
    ("length", 0.5, MAX_CLIP_SECONDS, f"A clip runs for 0.5 to {MAX_CLIP_SECONDS:g} seconds."),
)


class BadChoice(ValueError):
    """A setting in a request that cannot be used. Its message is the one the person is shown, with a 400."""


def finite(value):
    """`value` with every number that is not finite (infinity, not-a-number) replaced by None, however deep it sits."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


class StrictJSON(DefaultJSONProvider):
    """Flask's JSON writer, made unable to send Infinity or NaN in a reply.

    Python writes a number that is not finite into JSON as Infinity or NaN. Neither is JSON, and a
    browser refuses the whole of a reply that holds one: one such number in one take left the page
    with an empty reel. Every number a request carries is checked where it is read. This is the
    backstop for a number that came from anywhere else, and it sends null in its place.
    Only replies are written this way. dumps() is left alone, because Flask's test client writes
    its requests with it, and a test has to be able to send NaN to see it refused.
    """

    def response(self, *args, **kwargs):
        obj = self._prepare_response_obj(args, kwargs)       # what jsonify() was given, as one value
        # Laid out as Flask lays a reply out: close-packed, or indented while the app is being debugged.
        loose = (self.compact is None and self._app.debug) or self.compact is False
        how = {"indent": 2} if loose else {"separators": (",", ":")}
        try:
            text = self.dumps(obj, allow_nan=False, **how)
        except ValueError:                       # "Out of range float values are not JSON compliant"
            text = self.dumps(finite(obj), allow_nan=False, **how)
        return self._app.response_class(f"{text}\n", mimetype=self.mimetype)


def write_record(path: str, record) -> None:
    """Write one of the studio's records (library.json, battles.json, looks.json): strict JSON, and whole or not at all."""
    try:
        text = json.dumps(record, allow_nan=False)
    except ValueError:                           # a number that is not finite; see StrictJSON
        text = json.dumps(finite(record), allow_nan=False)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def read_record(path: str) -> tuple[object, bool]:
    """What one of the studio's records holds, and whether it had to be repaired.

    An earlier version of the studio could store a clip that started at infinity, and Python
    wrote that into the record as Infinity. A number like that is read as None here, which the
    page and the next film both take for "not set". The caller writes a repaired record back.
    Raises OSError or ValueError for a file that cannot be read, as json.load() does.
    """
    repaired = False

    def number(text):
        nonlocal repaired
        value = float(text)                      # "1e999" is JSON, and reads as infinity
        if math.isfinite(value):
            return value
        repaired = True
        return None

    def not_a_number(_word):                     # NaN, Infinity or -Infinity, written as words
        nonlocal repaired
        repaired = True
        return None

    with open(path) as f:
        found = json.load(f, parse_float=number, parse_constant=not_a_number)
    if repaired and isinstance(found, list):
        # The reel, the battles and the looks are listed by when each was made, and votes are counted in
        # the order they were cast, so those times have to stay numbers. One that was lost becomes the oldest.
        for entry in found:
            for key in ("created", "voted_at"):
                if isinstance(entry, dict) and key in entry and entry[key] is None:
                    entry[key] = 0.0
    return found, repaired


def sent_settings() -> dict:
    """The settings a request carries: its JSON object. Raises BadChoice when the body cannot be read as one.

    Flask's own reader answers only for text that is not JSON. Brackets nested twenty thousand
    deep stop Python's reader in another way, and a body that is JSON but no object (a list, a
    number, a word) has no settings to look up. Each of those used to end as a 500. A request
    that carries no JSON at all has no settings, and each route says what it is missing.
    """
    if not request.is_json:
        return {}
    try:
        body = request.get_json()
    except RequestEntityTooLarge:                # keeps its own answer, a 413 that says the limit
        raise
    except Exception:                            # however the reader failed, the body could not be read
        raise BadChoice(UNREADABLE) from None
    if body is None:
        return {}
    if not isinstance(body, dict):
        raise BadChoice(UNREADABLE)
    return body


def number_in(body: dict, key: str, low: float, high: float, problem: str, usual=None, whole: bool = False):
    """The number a request carries under `key`: one from low to high, and a whole one where `whole` says so.

    Every number a request carries is read here or by read_number(), which this uses. The one
    exception is the times of caption lines: captions.check() has a reader of its own, which
    also takes only finite numbers inside their limits.
    Left out, or sent as a blank box, the number is `usual`. Anything else that is not such a
    number raises BadChoice with `problem`, which names the limits in plain words. Nothing is
    pulled inside the limits or rounded: a take made with another number than the one asked for
    is a surprise, and a number that is not finite must never be kept, because it cannot be
    written as JSON.
    """
    value = body.get(key)
    if value is None or value == "":
        return usual
    number = read_number(value, low, high)
    if number is None or (whole and number != int(number)):
        raise BadChoice(problem)
    return int(number) if whole else number


def plain_picture(img, side: int):
    """A picture that was sent, as the studio keeps it: red, green and blue in sRGB, nothing see-through, no larger than `side`.

    A picture can carry a colour profile that says what its numbers mean; a phone's photos say
    Display P3. A browser honours the profile and ffmpeg does not, so a take that kept one was
    one colour in the reel and another in the film. The numbers are converted here, once, to
    what they mean in sRGB, and the profile is then left out. A profile that cannot be used
    (damaged, or for another kind of picture than this one) is left out with the numbers as they
    came, which is what a browser does with it too.
    A see-through colour is dropped the same way and for the same reason: the film shows every pixel.
    """
    from PIL import ImageCms, features

    profile = img.info.get("icc_profile")
    if img.mode == "P":                          # a palette; one of its colours may be marked see-through
        img = img.convert("RGBA" if "transparency" in img.info else "RGB")
    if img.mode in ("RGBA", "RGBa"):
        img = img.convert("RGB")
    elif img.mode in ("LA", "La"):
        img = img.convert("L")
    elif img.mode not in ("RGB", "L", "CMYK"):
        img = img.convert("RGB")
    img.thumbnail((side, side))
    # A profile is for one kind of picture: three colours, grey, or four inks.
    fits = {"RGB": "RGB", "GRAY": "L", "CMYK": "CMYK"}
    if profile and features.check("littlecms2"):
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            if fits.get(source.profile.xcolor_space.strip()) == img.mode:
                img = ImageCms.profileToProfile(img, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError, TypeError, AttributeError):
            pass                                 # not a profile littleCMS can use: the numbers stay as they came
    img = img.convert("RGB")
    img.info.clear()                             # the profile and any see-through colour were noted here, apart from the pixels
    return img


def read_context(body: dict, kind: str) -> tuple[str, str | None]:
    """The context box: extra notes added to a visual or music prompt.

    Voiceovers speak the scene itself, so they take no context.
    Returns (context, error); error is None when the context is usable.
    """
    if kind == "voice":
        return "", None
    context = str(body.get("context") or "").strip()
    if len(context) > MAX_CONTEXT:
        return "", f"The context box holds up to {MAX_CONTEXT} characters."
    return context, None


def read_settings(body: dict) -> tuple[str, str, list[str]]:
    """The scene text, look key and direction chips as chosen, before they are joined into the prompt."""
    scene = str(body.get("scene") or "").strip()[:MAX_PROMPT]
    look = str(body.get("look") or "")[:200]
    chosen = body.get("directions") or []
    if not isinstance(chosen, list):
        raise BadChoice("Directions take a list: the chips that were chosen.")
    directions = [str(d)[:80] for d in chosen if d][:20]
    return scene, look, directions


def read_transition(value) -> str:
    """How one clip passes into the next: "cut", or a transition the installed ffmpeg can do. Raises BadChoice."""
    offered = ["cut", *movie.transitions(movie.ffmpeg_path())]
    if not isinstance(value, str) or value not in offered:
        raise BadChoice("Choose a transition: " + ", ".join(offered) + ".")
    return value


def read_overlap(value) -> float:
    """How long a transition lasts, in seconds. Raises BadChoice."""
    seconds = read_number(value, movie.MIN_OVERLAP, movie.MAX_OVERLAP)
    if seconds is None:
        raise BadChoice(f"A transition lasts from {movie.MIN_OVERLAP:g} to {movie.MAX_OVERLAP:g} seconds.")
    return seconds


def read_clip(item) -> tuple[str | None, dict]:
    """One entry of a movie's clip list: a take id, or {id, hold, start, length, transition, transition_seconds}.

    hold is how long a still stays up; start and length trim a video. transition and
    transition_seconds are for the join into whatever follows this clip, and a clip without them
    takes the film's. Raises BadChoice on a number outside its limits and on a bad transition.
    """
    if isinstance(item, str):
        return item, {}
    if not isinstance(item, dict) or not isinstance(item.get("id"), str):
        return None, {}
    timing = {}
    for key, low, high, problem in CLIP_NUMBERS:
        number = number_in(item, key, low, high, problem)
        if number is not None:
            timing[key] = number
    if item.get("transition") not in (None, ""):
        timing["transition"] = read_transition(item["transition"])
    if item.get("transition_seconds") not in (None, ""):
        timing["transition_seconds"] = read_overlap(item["transition_seconds"])
    return item["id"], timing


def read_number(value, low: float, high: float) -> float | None:
    """A finite number from low to high, or None when `value` is not one.

    True and False are not numbers here. Text is one when it is written the plain way, as PLAIN_NUMBER says.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str) and not PLAIN_NUMBER.fullmatch(value.strip()):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):      # OverflowError: a whole number too large for a float to hold
        return None
    return number if math.isfinite(number) and low <= number <= high else None


def read_finish(body: dict) -> tuple[dict, str | None]:
    """The sound finish of a movie: ducking, fades, where the voice starts, clip sound and levelling.

    Every setting is optional. Left out, the music is not ducked or faded, the clips keep their
    sound and the film is not levelled, which is the plain mix. A voice start that is left out is
    None, and the cut then starts the voice when the title card ends.
    Returns (settings, error); error is None when the settings are usable.
    """
    finish = {"duck": 0.0, "fade_in": 0.0, "fade_out": 0.0, "voice_start": None, "mute_clips": False, "loudness": "off"}
    numbers = (
        ("duck", 1.0, "Ducking takes a number from 0 to 1. 0 leaves the music as it is."),
        ("fade_in", MAX_FADE_SECONDS, f"A fade takes from 0 to {MAX_FADE_SECONDS:g} seconds."),
        ("fade_out", MAX_FADE_SECONDS, f"A fade takes from 0 to {MAX_FADE_SECONDS:g} seconds."),
        ("voice_start", MAX_VOICE_START, f"The voiceover can start from 0 to {MAX_VOICE_START:g} seconds into the film."),
    )
    for key, high, problem in numbers:
        if body.get(key) in (None, ""):         # a blank box in the page means the default
            continue
        number = read_number(body[key], 0.0, high)
        if number is None:
            return {}, problem
        finish[key] = number
    mute = body.get("mute_clips")
    if mute is not None and not isinstance(mute, bool):
        return {}, "Muting the clips' sound takes true or false."
    finish["mute_clips"] = bool(mute)
    loudness = body.get("loudness") or "off"
    choices = ("off", "auto", *movie.FILM_LOUDNESS)
    if not isinstance(loudness, str) or loudness not in choices:
        return {}, "Choose how to level the film: " + ", ".join(choices) + "."
    finish["loudness"] = loudness
    return finish, None


def read_picture(body: dict, added_looks) -> tuple[dict, str | None]:
    """The picture finish of a movie: how its clips are joined, the film's own fades and its look.

    Every setting is optional. Left out, the clips are joined by plain cuts, the film does not fade
    and no look is applied, which is the film as it was always cut. `added_looks` holds the ids of
    the colour tables people added. Returns (settings, error); error is None when they are usable.
    """
    picture = {"transition": "cut", "transition_seconds": movie.USUAL_OVERLAP,
               "film_fade_in": 0.0, "film_fade_out": 0.0, "look": "none"}
    try:
        if body.get("transition") not in (None, ""):
            picture["transition"] = read_transition(body["transition"])
        if body.get("transition_seconds") not in (None, ""):
            picture["transition_seconds"] = read_overlap(body["transition_seconds"])
    except BadChoice as problem:
        return {}, str(problem)
    for key in ("film_fade_in", "film_fade_out"):
        if body.get(key) in (None, ""):
            continue
        seconds = read_number(body[key], 0.0, MAX_FADE_SECONDS)
        if seconds is None:
            return {}, f"A fade takes from 0 to {MAX_FADE_SECONDS:g} seconds."
        picture[key] = seconds
    look = body.get("look") or "none"
    if not isinstance(look, str) or not (look in movie.LOOKS or look in added_looks):
        return {}, "Choose a look: " + ", ".join(movie.LOOKS) + ", or a colour file you added."
    picture["look"] = look
    return picture, None


def read_captions(body: dict) -> tuple[dict | None, str | None]:
    """The captions of a movie: a style, and either the lines themselves or word that they come from the voiceover.

    Left out, the film has none. The lines are checked one by one by captions.check(): how many,
    how long, and every time a real number in order. Their times are counted from the start of
    the film, or with timed_to "voice" from where the voiceover starts, which is how lines tapped
    to a voiceover are timed; the cut moves those to the film's clock. With from_voice the lines
    are made when the film is cut, from the word times the voice take carries; the caller adds
    those, because it knows the take. Returns (captions, error); error is None when they are usable.
    """
    sent = body.get("captions")
    if sent is None:
        return None, None
    if not isinstance(sent, dict):
        return None, "Captions take a style and lines, or a style and from_voice."
    style = sent.get("style") or "clean"
    if not isinstance(style, str) or style not in captions.STYLES:
        return None, "Choose a caption style: " + ", ".join(captions.STYLES) + "."
    from_voice = sent.get("from_voice")
    if from_voice is not None and not isinstance(from_voice, bool):
        return None, "Captions from the voiceover takes true or false."
    if from_voice:
        if sent.get("lines"):
            return None, "Send the caption lines or from_voice, not both."
        return {"style": style, "from_voice": True}, None
    clock = sent.get("timed_to") or "film"
    if not isinstance(clock, str) or clock not in ("film", "voice"):
        return None, "Caption times are counted from the start of the film or of the voiceover: timed_to takes film or voice."
    track, problem = captions.check(sent.get("lines"))
    if problem:
        return None, problem
    wanted = {"style": style, "lines": track}
    if clock == "voice" and track[0].get("start") is not None:       # lines with no times are on no clock
        wanted["timed_to"] = "voice"
    return wanted, None


class StudioRequest(Request):
    """Lets an upload be as large as a song or footage. Every other request keeps the app-wide limit."""

    @property
    def max_content_length(self):
        usual = super().max_content_length
        return max(usual or 0, MAX_MEDIA_BYTES) if self.path == "/api/upload" else usual


def sent_bytes(sent) -> int:
    """The size of one uploaded file. It is measured, because Content-Length covers the whole form."""
    sent.stream.seek(0, os.SEEK_END)
    size = sent.stream.tell()
    sent.stream.seek(0)
    return size


def clock(seconds: float) -> str:
    """A length as minutes:seconds, for messages."""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def model_prompt(job: dict) -> str:
    """The text a model is given: the scene as written, then whatever is in the context box."""
    context = job.get("context")
    return f"{job['prompt']}\n\n{context}" if context else job["prompt"]


def create_app(out_dir: str | None = None, engine=None) -> Flask:
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = out_dir or os.environ.get("YARDI_OUTPUT_DIR", os.path.join(here, "outputs"))
    os.makedirs(out_dir, exist_ok=True)
    library_path = os.path.join(out_dir, "library.json")
    max_queue = int(os.environ.get("YARDI_MAX_QUEUE", "200"))

    app = Flask(__name__, static_folder=os.path.join(here, "static"), static_url_path="/static")
    app.request_class = StudioRequest
    app.json = StrictJSON(app)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["YARDI_OUT"] = out_dir
    engine = engine or pick_engine()
    lock = threading.Lock()
    jobs: dict[str, dict] = {}
    pending: queue.Queue[str] = queue.Queue()
    trash_dir = os.path.join(out_dir, ".trash")
    trashed: dict[str, dict] = {}     # job id -> {job, battle, path, at}: deleted takes waiting for Undo
    shutil.rmtree(trash_dir, ignore_errors=True)   # Undo does not survive a restart, so nothing is left behind
    # A film waiting to be cut keeps its own copy of its colour table here. The queue does not
    # survive a restart either, so a copy found now belongs to a film that will never be cut.
    shutil.rmtree(os.path.join(out_dir, movie.FILM_LOOKS), ignore_errors=True)
    repaired = set()                  # the records that held a number that is not one, and are written again below

    def purge_trash():
        now = time.time()
        for job_id, entry in list(trashed.items()):
            if now - entry["at"] > TRASH_SECONDS:
                if entry["path"]:
                    try:
                        os.remove(entry["path"])
                    except OSError:
                        pass
                del trashed[job_id]

    if os.path.exists(library_path):
        try:
            kept, mended = read_record(library_path)
            for job in kept:
                jobs[job["id"]] = job
            if mended:
                repaired.add("library")
        except (OSError, ValueError):
            app.logger.warning("Could not read %s; starting with an empty library", library_path)

    battles_path = os.path.join(out_dir, "battles.json")
    battles: dict[str, dict] = {}
    if os.path.exists(battles_path):
        try:
            kept, mended = read_record(battles_path)
            for battle in kept:
                # An unvoted battle is only useful while both of its takes still exist.
                if battle.get("winner") or (battle["a"] in jobs and battle["b"] in jobs):
                    battles[battle["id"]] = battle
            if mended:
                repaired.add("battles")
        except (OSError, ValueError, KeyError):
            app.logger.warning("Could not read %s; starting with no battles", battles_path)

    def save_battles():
        write_record(battles_path, list(battles.values()))

    # Colour tables people added. The files sit in a dot folder, which /media never serves, under
    # names chosen here. looks.json keeps what each one is called.
    looks_dir = os.path.join(out_dir, ".looks")
    looks_path = os.path.join(out_dir, "looks.json")
    looks: dict[str, dict] = {}
    if os.path.exists(looks_path):
        try:
            kept, mended = read_record(looks_path)
            for look in kept:
                if movie.LOOK_ID.fullmatch(look["id"]) and os.path.exists(os.path.join(looks_dir, look["id"] + ".cube")):
                    looks[look["id"]] = look
            if mended:
                repaired.add("looks")
        except (OSError, ValueError, KeyError, TypeError):
            app.logger.warning("Could not read %s; starting with the built-in looks only", looks_path)

    def save_looks():
        write_record(looks_path, list(looks.values()))

    def look_list() -> list[dict]:
        """Every look a film can have: the built-in ones, then the colour tables people added, oldest first."""
        own = sorted(looks.values(), key=lambda look: look["created"])
        return ([{"id": key, "name": look[0], "yours": False} for key, look in movie.LOOKS.items()]
                + [{"id": look["id"], "name": look["name"], "yours": True} for look in own])

    def shown(job: dict) -> dict:
        """A take as the browser may see it: the model stays hidden while its battle is unvoted."""
        view = dict(job)
        battle = battles.get(job.get("battle"))
        if battle and not battle.get("winner"):
            view.update(model=None, model_name="Hidden until you vote", masked=True)
        return view

    def battle_view(battle: dict) -> dict:
        view = {k: battle.get(k) for k in ("id", "kind", "prompt", "context", "a", "b", "winner", "counts", "created")}
        if battle.get("winner"):
            view["models"] = {s: MODELS[battle[s + "_model"]].name for s in ("a", "b")}
        return view

    def save_library():
        write_record(library_path, [j for j in jobs.values() if j["status"] == "done"])

    # A record that held Infinity or NaN is written again now, so the file on disk is JSON once more.
    for name, save in (("library", save_library), ("battles", save_battles), ("looks", save_looks)):
        if name in repaired:
            app.logger.warning("%s.json held a number that is not a number; it was read as not set and the file was repaired", name)
            save()

    def drop_film_look(job_id: str) -> None:
        """Remove a film's own copy of its colour table, if it has one: the film is finished, has failed or left the queue."""
        try:
            os.remove(movie.film_look(out_dir, job_id))
        except OSError:
            pass

    @app.errorhandler(BadChoice)
    def bad_choice(problem):
        return jsonify(error=str(problem)), 400

    def worker():
        while True:
            job_id = pending.get()
            with lock:
                job = jobs.get(job_id)
                if job is None:        # deleted while queued
                    continue
                job["status"] = "running"
            def progress(p: float, job=job):
                job["progress"] = round(max(0.0, min(1.0, p)), 3)

            started = time.time()
            try:
                if job["kind"] == "movie":
                    try:
                        result = movie.cut(movie.ffmpeg_path(), out_dir, job["id"], job, progress)
                    finally:
                        drop_film_look(job["id"])      # before the film is called done or failed, so nothing is left once it is
                else:
                    result = engine.generate(MODELS[job["model"]], dict(job, prompt=model_prompt(job)),
                                             out_dir, job["id"], progress)
                if result.get("media") == "video" and not result.get("frames"):
                    # A video take keeps the exact length of its picture, for a film that starts part of the way into it.
                    exe = movie.ffmpeg_path()
                    frames = movie.picture_frames(exe, os.path.join(out_dir, result["file"])) if exe else 0
                    result = dict(result, **({"frames": frames} if frames else {}))
                with lock:
                    # What a model or a cut measured is kept with the take. A measurement that is not a number is kept as not set.
                    job.update(finite(result), status="done", progress=1.0, elapsed=round(time.time() - started, 1))
                    save_library()
            except Exception as exc:  # surface the failure to the UI instead of killing the worker
                app.logger.exception("Generation failed for job %s", job_id)
                with lock:
                    job.update(status="error", error=f"{type(exc).__name__}: {exc}")

    threading.Thread(target=worker, daemon=True, name="yardi-worker").start()

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/config")
    def config():
        gpu = engine.name != "preview"
        notes = []
        if not gpu:
            notes.append(
                "No GPU engine is loaded, so pictures, video and music are placeholders, not model output. "
                "Install requirements-gpu.txt on a CUDA machine for real generations."
            )
        if not audio.voice_ready():
            notes.append(
                "Voiceovers are placeholder tones until the voice model is installed "
                "(requirements-voice.txt). It runs on an ordinary CPU, no GPU needed."
            )
        if not movie.ffmpeg_path():
            notes.append("Install ffmpeg to cut takes into a movie.")
        return jsonify(
            name=APP_NAME,
            engine=engine.name,
            engine_note=" ".join(notes),
            ready={"visual": gpu, "music": gpu, "voice": audio.voice_ready(), "movie": bool(movie.ffmpeg_path()),
                   # Whether this ffmpeg's own subtitle filter draws captions. Without it the studio draws them, a line at a time.
                   "caption_filter": bool(movie.caption_filter(movie.ffmpeg_path()))},
            models=[m.public() for m in MODELS.values()],
            beat_styles=[{"id": key, "name": style[0], "bpm": style[1], "rows": audio.style_rows(key)}
                         for key, style in audio.BEAT_STYLES.items()],
            beat_voices=list(audio.BEAT_VOICES),
            # Only the transitions the installed ffmpeg lists are offered.
            transitions=[{"id": name, "name": movie.XFADES[name]} for name in movie.transitions(movie.ffmpeg_path())],
            looks=look_list(),
            captions={
                "styles": [{"id": key, "name": name} for key, name in captions.STYLES.items()],
                "filter": movie.caption_filter(movie.ffmpeg_path()),          # "ass", "subtitles" or null
                "max_lines": captions.MAX_LINES, "max_chars": captions.MAX_LINE_CHARS, "file_bytes": captions.MAX_BYTES,
                # A line tapped on the page stays up until the next one starts, for at most `hold` seconds; the last for `last`.
                "hold": captions.MAX_HOLD, "last": captions.LAST_SECONDS,
            },
            aspects={kind: list(sizes) for kind, sizes in ASPECTS.items()},
            plan={"price": 0, "credits": "unlimited", "subscription": None},
            max_batch=MAX_BATCH,
            upload={"picture_bytes": MAX_UPLOAD_BYTES, "media_bytes": MAX_MEDIA_BYTES},
        )

    @app.post("/api/generate")
    def generate():
        body = sent_settings()
        spec = MODELS.get(body.get("model")) if isinstance(body.get("model"), str) else None
        if spec is None:
            return jsonify(error="Unknown model."), 400
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return jsonify(error="Write a prompt first."), 400
        limit = MAX_SCRIPT if spec.kind == "voice" else MAX_PROMPT
        if len(prompt) > limit:
            return jsonify(error=f"That is longer than {limit} characters."), 400
        context, problem = read_context(body, spec.kind)
        if problem:
            return jsonify(error=problem), 400
        # The settings as the person chose them, so Reuse can restore them. The prompt above has them joined in.
        scene, look, directions = read_settings(body)
        aspect, width, height = "", None, None
        if spec.kind in ASPECTS:
            aspect = body.get("aspect") or "16:9"
            if not isinstance(aspect, str) or aspect not in ASPECTS[spec.kind]:
                return jsonify(error=f"Choose an aspect for {spec.kind}: " + ", ".join(ASPECTS[spec.kind]) + "."), 400
            width, height = spec.sizes.get(aspect) or ASPECTS[spec.kind][aspect]
        voice = body.get("voice") or (spec.voices[0][0] if spec.voices else None)
        if spec.kind == "voice" and not (isinstance(voice, str) and voice in dict(spec.voices)):
            return jsonify(error="Unknown voice."), 400
        # Each number is read only for the kind of take that uses it, and is refused outside its limits.
        # The page sends the length box with a picture as well, and what it holds then means nothing.
        count, seconds, speed = 1, None, 1.0
        if spec.kind == "image":
            count = number_in(body, "count", 1, MAX_BATCH, f"Pictures are made 1 to {MAX_BATCH} at a time.", 1, whole=True)
        if spec.kind in ("video", "music"):
            shortest, usual = (5, 30) if spec.kind == "music" else (1, 5)
            seconds = number_in(body, "seconds", shortest, spec.max_seconds,
                                f"This model makes takes of {shortest} to {spec.max_seconds:g} seconds.",
                                float(min(usual, spec.max_seconds)))
        if spec.kind == "voice":
            speed = number_in(body, "speed", 0.5, 2.0, "A voice speaks at 0.5 to 2 times its usual speed.", 1.0)
        seed = number_in(body, "seed", 0, MAX_SEED, SEED_RULE, whole=True)
        start_id = body.get("start_take")
        if start_id and not spec.i2v_pipeline:
            return jsonify(error=f"{spec.name} cannot start from an image."), 400
        if start_id and not isinstance(start_id, str):
            return jsonify(error="That start frame is no longer in the reel."), 400

        created = []
        with lock:
            start = jobs.get(start_id) if start_id else None
            if start_id and not (start and start["status"] == "done" and start.get("media") == "image"):
                return jsonify(error="That start frame is no longer in the reel."), 400
            waiting = sum(1 for j in jobs.values() if j["status"] in ("queued", "running"))
            if waiting + count > max_queue:
                return jsonify(error="The render queue is full. Let a few takes finish first."), 429
            for i in range(count):
                job = {
                    "id": uuid.uuid4().hex,
                    "model": spec.id,
                    "model_name": spec.name,
                    "kind": spec.kind,
                    "prompt": prompt,
                    "scene": scene or prompt, "look": look, "directions": directions,
                    "context": context,
                    "negative_prompt": str(body.get("negative_prompt") or "")[:MAX_PROMPT],
                    "aspect": aspect,
                    "width": width,
                    "height": height,
                    "seed": (seed + i) % 2**32 if seed is not None else random.randrange(2**32),
                    "status": "queued",
                    "progress": 0.0,
                    "created": time.time(),
                }
                if spec.kind in ("video", "music"):
                    job["seconds"] = float(seconds)
                if spec.kind == "music":
                    job["lyrics"] = str(body.get("lyrics") or "").strip()[:MAX_SCRIPT]
                if spec.kind == "voice":
                    job["voice"], job["speed"] = voice, float(speed)
                if start:
                    job["start_take"], job["start_file"] = start["id"], start["file"]
                jobs[job["id"]] = job
                created.append(dict(job))
        for job in created:
            pending.put(job["id"])
        return jsonify(jobs=created), 202

    @app.post("/api/battle")
    def start_battle():
        """Same prompt and seed on two different models, picked at random, names hidden."""
        body = sent_settings()
        kind = body.get("kind")
        if not isinstance(kind, str) or kind not in ASPECTS:
            return jsonify(error="Battles are for image or video models."), 400
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return jsonify(error="Write a prompt first."), 400
        if len(prompt) > MAX_PROMPT:
            return jsonify(error=f"That is longer than {MAX_PROMPT} characters."), 400
        context, problem = read_context(body, kind)
        if problem:
            return jsonify(error=problem), 400
        scene, look, directions = read_settings(body)
        aspect = body.get("aspect") or "16:9"
        if not isinstance(aspect, str) or aspect not in ASPECTS[kind]:
            return jsonify(error=f"Choose an aspect for {kind}: " + ", ".join(ASPECTS[kind]) + "."), 400
        seed = number_in(body, "seed", 0, MAX_SEED, SEED_RULE, whole=True)
        if seed is None:
            seed = random.randrange(2**32)
        start_id = body.get("start_take")
        if start_id and not isinstance(start_id, str):
            return jsonify(error="That start frame is no longer in the reel."), 400
        pool = [m for m in MODELS.values() if m.kind == kind and (not start_id or m.i2v_pipeline)]
        if len(pool) < 2:
            return jsonify(error="A battle needs two models that can do this."), 400
        seconds = 5.0
        if kind == "video":
            # The limit is the longest that any model that might be drawn can run. The two that are drawn
            # then run the same length, the shorter of their own limits, which is why this one is not the strict one.
            longest = max(float(m.max_seconds) for m in pool)
            seconds = number_in(body, "seconds", 1, longest, f"A video battle makes takes of 1 to {longest:g} seconds.", 5.0)
        pair = random.sample(pool, 2)

        with lock:
            start = jobs.get(start_id) if start_id else None
            if start_id and not (start and start["status"] == "done" and start.get("media") == "image"):
                return jsonify(error="That start frame is no longer in the reel."), 400
            if sum(1 for j in jobs.values() if j["status"] in ("queued", "running")) + 2 > max_queue:
                return jsonify(error="The render queue is full. Let a few takes finish first."), 429
            battle_id = uuid.uuid4().hex
            now = time.time()
            takes = []
            for offset, spec in enumerate(pair):
                width, height = spec.sizes.get(aspect) or ASPECTS[kind][aspect]
                job = {
                    "id": uuid.uuid4().hex, "model": spec.id, "model_name": spec.name, "kind": kind,
                    "prompt": prompt, "scene": scene or prompt, "look": look, "directions": directions,
                    "context": context, "negative_prompt": "", "aspect": aspect,
                    "width": width, "height": height, "seed": seed, "battle": battle_id,
                    "status": "queued", "progress": 0.0, "created": now + offset / 1000,
                }
                if kind == "video":
                    # Both sides get the same length: the shorter of the two models' limits.
                    job["seconds"] = min(float(seconds), *(float(m.max_seconds) for m in pair))
                if start:
                    job["start_take"], job["start_file"] = start["id"], start["file"]
                jobs[job["id"]] = job
                takes.append(job)
            battle = {
                "id": battle_id, "kind": kind, "prompt": prompt, "context": context, "created": now, "winner": None,
                "a": takes[0]["id"], "b": takes[1]["id"], "a_model": pair[0].id, "b_model": pair[1].id,
            }
            battles[battle_id] = battle
            save_battles()
            reply = jsonify(battle=battle_view(battle), jobs=[shown(j) for j in takes])
        for job in takes:
            pending.put(job["id"])
        return reply, 202

    @app.get("/api/arena")
    def arena_state():
        with lock:
            ordered = sorted(battles.values(), key=lambda b: b["created"], reverse=True)
            board = arena.leaderboard(ordered, {m.id: m.name for m in MODELS.values()})
            return jsonify(battles=[battle_view(b) for b in ordered], leaderboard=board)

    @app.post("/api/battles/<battle_id>/vote")
    def vote(battle_id):
        winner = sent_settings().get("winner")
        if not isinstance(winner, str) or winner not in arena.SCORES:
            return jsonify(error="Vote a, b or tie."), 400
        with lock:
            battle = battles.get(battle_id)
            if battle is None:
                return jsonify(error="No such battle."), 404
            if battle["winner"]:
                return jsonify(error="This battle already has a vote."), 409
            sides = [jobs.get(battle["a"]), jobs.get(battle["b"])]
            if not all(j and j["status"] == "done" for j in sides):
                return jsonify(error="Both takes have to finish before you can vote."), 409
            # Placeholder takes are not model output, so a vote on them says nothing about the models.
            battle.update(winner=winner, voted_at=time.time(), counts=not any(j.get("placeholder") for j in sides))
            save_battles()
            return jsonify(battle_view(battle))

    @app.delete("/api/battles/<battle_id>")
    def discard_battle(battle_id):
        """Drop an unvoted battle. Its takes stay in the reel with their models revealed."""
        with lock:
            battle = battles.get(battle_id)
            if battle is None:
                return jsonify(error="No such battle."), 404
            if battle["winner"]:
                return jsonify(error="A voted battle is part of the leaderboard and cannot be discarded."), 409
            del battles[battle_id]
            save_battles()
        return jsonify(ok=True)

    @app.post("/api/movie")
    def make_movie():
        """Join takes, in order, into one MP4 with an optional voiceover and soundtrack."""
        if not movie.ffmpeg_path():
            return jsonify(error="ffmpeg is not installed, so movies cannot be cut on this machine."), 400
        body = sent_settings()
        clip_ids = body.get("clips")
        if not isinstance(clip_ids, list) or not clip_ids:
            return jsonify(error="Add at least one picture or video take to the movie."), 400
        if len(clip_ids) > MAX_CLIPS:
            return jsonify(error=f"A movie can hold up to {MAX_CLIPS} takes."), 400
        # A number outside its limits raises BadChoice, which is answered with a 400 and its reason.
        volume = number_in(body, "music_volume", 0.0, 1.0, "The soundtrack's volume is a number from 0 to 1.", 0.35)
        still = number_in(body, "still_seconds", 1.0, 15.0, STILL_RULE, 3.0)
        specs = [read_clip(item) for item in clip_ids]
        clip_ids = [spec[0] for spec in specs]
        finish, problem = read_finish(body)
        if problem:
            return jsonify(error=problem), 400
        with lock:
            picture, problem = read_picture(body, set(looks))
        if problem:
            return jsonify(error=problem), 400
        wanted, problem = read_captions(body)
        if problem:
            return jsonify(error=problem), 400

        # A video take made before the studio counted frames has no count. Its frames are counted here, the
        # first time a film starts it part of the way in, and kept with it. Counting is not done under the lock.
        started = {spec[0] for spec in specs if isinstance(spec[0], str) and spec[1].get("start")}
        with lock:
            uncounted = {i: jobs[i]["file"] for i in started if i in jobs and jobs[i]["status"] == "done"
                         and jobs[i].get("media") == "video" and not jobs[i].get("frames")}
        counted = {i: movie.picture_frames(movie.ffmpeg_path(), os.path.join(out_dir, name)) for i, name in uncounted.items()}
        with lock:
            for i, frames in counted.items():
                if frames and i in jobs and jobs[i].get("file") == uncounted[i]:
                    jobs[i]["frames"] = frames
            if any(counted.values()):
                save_library()

            def done(job_id, medias):
                take = jobs.get(job_id) if isinstance(job_id, str) else None
                return take if take and take["status"] == "done" and take.get("media") in medias else None

            clips = [done(i, ("image", "video", "animation")) for i in clip_ids]
            if not all(clips):
                return jsonify(error="A take in this movie is no longer in the reel."), 400
            for take, (_, timing) in zip(clips, specs):
                # A start at or past the end of a clip's picture leaves it none. Say so now. The picture is
                # counted in frames: the length on the card is rounded to a tenth of a second, which
                # refused a start that still had a frame after it and let through one that had none.
                frames, start = take.get("frames") or counted.get(take["id"]), timing.get("start", 0.0)
                length = math.floor(frames * 100 / movie.FPS) / 100 if frames else take.get("seconds")
                if take.get("media") == "video" and length and (start * movie.FPS >= frames if frames else start >= length):
                    return jsonify(error=f"A clip in this movie is {length:g} seconds long, so it cannot start at "
                                         f"{start:g}. Start it earlier."), 400
            tracks = {}
            for key in ("voice", "music"):
                if body.get(key):
                    tracks[key] = done(body[key], ("audio",))
                    if not tracks[key]:
                        return jsonify(error=f"That {key} take is no longer in the reel."), 400
            if wanted and wanted.get("from_voice"):
                # The voice take's own word times, copied now: the take may be deleted before the film is cut.
                if "voice" not in tracks:
                    return jsonify(error="Captions from the voiceover need a voiceover in the movie."), 400
                if not tracks["voice"].get("words"):
                    return jsonify(error="That voiceover has no word times, so captions cannot be made from it. "
                                         "A voiceover made in this studio has them; a recording you added does not."), 400
                wanted["words"] = [dict(word) for word in tracks["voice"]["words"]]
            if wanted and wanted.get("timed_to") == "voice" and "voice" not in tracks:
                return jsonify(error="Caption times counted from the voiceover need a voiceover in the movie."), 400
            if sum(1 for j in jobs.values() if j["status"] in ("queued", "running")) >= max_queue:
                return jsonify(error="The render queue is full. Let a few takes finish first."), 429
            used = clips + list(tracks.values())
            title = str(body.get("title") or "").strip()[:120]
            job = {
                "id": uuid.uuid4().hex, "model": "movie", "model_name": "Movie cut", "kind": "movie",
                "prompt": title or f"Movie: {len(clips)} take{'s' if len(clips) != 1 else ''}",
                "aspect": "", "width": clips[0]["width"], "height": clips[0]["height"],
                "clips": [{"id": c["id"], "file": c["file"], "media": c["media"], **timing}
                          for c, (_, timing) in zip(clips, specs)],
                "title": title, "title_card": bool(body.get("title_card")) and bool(title),
                "credits": str(body.get("credits") or "").strip()[:300],
                "beat_sync": bool(body.get("beat_sync")) and "music" in tracks,
                # A beat made here knows its own tempo, which is more reliable than detecting it.
                "music_bpm": tracks["music"].get("beat_bpm") if "music" in tracks else None,
                "voice_file": tracks["voice"]["file"] if "voice" in tracks else None,
                "music_file": tracks["music"]["file"] if "music" in tracks else None,
                "music_volume": volume, "still_seconds": still,
                # A setting is kept only where it applies: ducking needs both tracks, a fade needs
                # music, and a start time needs a voice.
                "duck": finish["duck"] if len(tracks) == 2 else 0.0,
                "fade_in": finish["fade_in"] if "music" in tracks else 0.0,
                "fade_out": finish["fade_out"] if "music" in tracks else 0.0,
                "voice_start": finish["voice_start"] if "voice" in tracks else None,
                "mute_clips": finish["mute_clips"], "loudness": finish["loudness"],
                # The picture finish. film_fade_in and film_fade_out fade the picture and all of the
                # sound; fade_in and fade_out above are the soundtrack's own.
                **picture,
                # The look's name is kept with the film, so its card can still say it after a colour file is removed.
                "look_name": next((look["name"] for look in look_list() if look["id"] == picture["look"]), None),
                # The captions as asked for. The cut puts in their place the lines as the film shows them.
                "captions": wanted,
                "placeholder": any(t.get("placeholder") for t in used),
                "status": "queued", "progress": 0.0, "created": time.time(),
            }
            if picture["look"] not in movie.LOOKS:
                # A colour table someone added. The film takes its own copy now, while the look is known
                # to be there: it may wait a long time behind other films, and the look may be removed meanwhile.
                if picture["look"] not in looks:         # removed since it was checked, a moment ago
                    return jsonify(error="Choose a look: " + ", ".join(movie.LOOKS) + ", or a colour file you added."), 400
                try:
                    os.makedirs(os.path.join(out_dir, movie.FILM_LOOKS), exist_ok=True)
                    shutil.copyfile(os.path.join(looks_dir, picture["look"] + ".cube"), movie.film_look(out_dir, job["id"]))
                except OSError:
                    drop_film_look(job["id"])
                    return jsonify(error="The studio could not set that look's colour table aside for the film. "
                                         "The disk may be full, or the look's file may be missing."), 500
            jobs[job["id"]] = job
        pending.put(job["id"])
        return jsonify(dict(job)), 202

    def upload_media(sent, field):
        """A song, a voice recording or footage: ffmpeg makes the studio's own copy, and that joins the reel."""
        exe = movie.ffmpeg_path()
        if not exe:
            return jsonify(error="ffmpeg is not installed, so sound and video cannot be added on this machine."), 400
        speech = str(request.form.get("speech") or "").lower() in ("1", "true", "on", "yes")
        job_id = uuid.uuid4().hex
        # The file as sent goes into a dot folder, which /media never serves, under a name chosen here
        # with no extension. ffmpeg then judges it by what is inside it, not by what it was called.
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".up-") as work:
            raw = os.path.join(work, "sent")
            sent.save(raw)
            found = movie.inspect(exe, raw)
            too_large = f"Footage can be up to {MAX_FOOTAGE_SIDE} pixels on its longer side."
            if found and found["too_big"]:
                return jsonify(error=too_large), 400
            if not found or not (found["audio"] or found["video"]):
                return jsonify(error=NOT_MEDIA), 400
            # The field is the browser's guess from the file name. What is inside the file decides:
            # a "video" with no picture is kept as sound, and "audio" keeps only the sound.
            picture = field == "video" and found["video"]
            if not picture and not found["audio"]:
                return jsonify(error="That file has no sound in it."), 400
            limit = MAX_FOOTAGE_SECONDS if picture else MAX_SOUND_SECONDS
            rule = f"{'Footage' if picture else 'Sound'} can be up to {limit // 60} minutes long."
            if found["seconds"] > limit:
                return jsonify(error=f"That file runs for {clock(found['seconds'])}. {rule}"), 400
            if picture and max(found["width"], found["height"]) > MAX_FOOTAGE_SIDE:
                return jsonify(error=too_large), 400
            name = job_id + (".mp4" if picture else ".wav")
            made = os.path.join(work, name)
            # The length in a file's header can be missing (recorders that write as they go leave it out)
            # or wrong, so the copy is what gets measured. It may run one second past the limit, which
            # is how a file that is longer than it claims is caught.
            copied = movie.bring_in(exe, raw, made, found, picture, limit + 1)
            kept = movie.inspect(exe, made) if copied else None
            if not kept or not kept["seconds"]:
                return jsonify(error="The studio could not make its own copy of that file. It may be damaged."), 400
            if kept["seconds"] > limit + 0.5:
                return jsonify(error=f"That file is too long. {rule}"), 400
            os.replace(made, os.path.join(out_dir, name))
        label = os.path.basename(sent.filename or "")[:120]
        job = {
            "id": job_id, "model": "upload", "model_name": "Your upload",
            "status": "done", "progress": 1.0, "created": time.time(),
            "file": name, "uploaded": True, "seconds": round(kept["seconds"], 1),
        }
        if picture:
            job.update(kind="video", media="video", prompt=label or "Uploaded footage",
                       aspect=f"{kept['width']}×{kept['height']}", width=kept["width"], height=kept["height"])
            frames = movie.picture_frames(exe, os.path.join(out_dir, name))     # how much picture a film can start part of the way into
            job.update({"frames": frames} if frames else {})
        else:
            # Sound joins as music unless the person says it is speech, so the right movie track takes it.
            job.update(kind="voice" if speech else "music", media="audio", aspect="",
                       prompt=label or ("Uploaded voice recording" if speech else "Uploaded song"))
        with lock:
            jobs[job_id] = job
            save_library()
        return jsonify(dict(job)), 201

    @app.post("/api/upload")
    def upload():
        """Add your own file to the reel: a picture, a song, a voice recording or footage."""
        from PIL import Image, UnidentifiedImageError

        files = [(field, one) for field in ("image", "audio", "video") for one in request.files.getlist(field)]
        if len(files) != 1:
            return jsonify(error="Choose one picture, sound or video file."), 400
        field, sent = files[0]
        limit, what = (MAX_UPLOAD_BYTES, "Pictures") if field == "image" else (MAX_MEDIA_BYTES, "Sound and video files")
        if sent_bytes(sent) > limit:
            return jsonify(error=f"{what} are limited to {limit // MB} MB."), 413
        if field != "image":
            return upload_media(sent, field)
        try:
            with Image.open(sent.stream) as img:
                img = plain_picture(img, MAX_UPLOAD_SIDE)          # sRGB, with no profile and nothing see-through
                job_id = uuid.uuid4().hex
                movie.plain_png(img, os.path.join(out_dir, job_id + ".png"))   # re-encoded: never store the raw upload
                width, height = img.size
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return jsonify(error="That file is not an image this studio can read."), 400
        job = {
            "id": job_id, "model": "upload", "model_name": "Your upload", "kind": "image",
            "prompt": os.path.basename(sent.filename or "")[:120] or "Uploaded frame",
            "aspect": f"{width}×{height}", "width": width, "height": height,
            "status": "done", "progress": 1.0, "created": time.time(),
            "file": job_id + ".png", "media": "image", "uploaded": True,
        }
        with lock:
            jobs[job_id] = job
            save_library()
        return jsonify(dict(job)), 201

    @app.get("/api/looks")
    def list_looks():
        with lock:
            return jsonify(looks=look_list())

    @app.post("/api/looks")
    def add_look():
        """Add a colour table from a .cube file, so a movie can take it as its look."""
        files = request.files.getlist("cube")
        if len(files) != 1:
            return jsonify(error="Choose one .cube file."), 400
        sent = files[0]
        if sent_bytes(sent) > MAX_CUBE_BYTES:
            return jsonify(error=f"A .cube file can be up to {MAX_CUBE_BYTES // MB} MB."), 413
        # Comments and titles are often in another encoding (a copyright sign saved by Windows). They
        # are skipped, and only numbers are kept, so a byte that is not UTF-8 is replaced, not refused.
        text = sent.stream.read().decode("utf-8-sig", errors="replace")
        table = movie.read_cube(text)
        if table is None:
            return jsonify(error=NOT_CUBE), 400
        # The name is only ever shown. The file is written from the numbers that were read, under a
        # name chosen here, so nothing else from the upload is kept or reaches ffmpeg.
        name = os.path.splitext(os.path.basename(sent.filename or ""))[0].strip()[:60] or "Your look"
        look = {"id": uuid.uuid4().hex, "name": name, "side": table[0], "created": time.time()}
        with lock:
            if len(looks) >= MAX_LOOKS:
                return jsonify(error=f"The studio keeps up to {MAX_LOOKS} added looks. Remove one first."), 400
            os.makedirs(looks_dir, exist_ok=True)
            movie.write_cube(os.path.join(looks_dir, look["id"] + ".cube"), *table)
            looks[look["id"]] = look
            save_looks()
        return jsonify(id=look["id"], name=name, yours=True), 201

    @app.delete("/api/looks/<look_id>")
    def remove_look(look_id):
        """Remove a colour table that was added. The built-in looks stay."""
        if look_id in movie.LOOKS:
            return jsonify(error="The built-in looks cannot be removed."), 400
        with lock:
            if looks.pop(look_id, None) is None:
                return jsonify(error="No such look."), 404
            save_looks()
            try:
                os.remove(os.path.join(looks_dir, look_id + ".cube"))
            except OSError:
                pass
        return jsonify(ok=True)

    @app.get("/api/jobs/<job_id>/look-preview")
    def look_preview(job_id):
        """One frame of a take with a look on it, so the grade can be judged before the film is cut."""
        exe = movie.ffmpeg_path()
        if not exe:
            return jsonify(error="ffmpeg is not installed, so a look cannot be previewed on this machine."), 400
        look = request.args.get("look") or "none"
        with lock:
            if not (look in movie.LOOKS or look in looks):
                return jsonify(error="Choose a look: " + ", ".join(movie.LOOKS) + ", or a colour file you added."), 400
            take = jobs.get(job_id)
            if take is None:
                return jsonify(error="No such take."), 404
            if not (take["status"] == "done" and take.get("media") in ("image", "video", "animation")):
                return jsonify(error="Only a finished picture or video take can be shown with a look."), 400
            source, media = os.path.join(out_dir, take["file"]), take["media"]
        try:
            frame = movie.look_frame(exe, source, media, look, looks_dir)
        except RuntimeError as exc:           # the colour table was removed a moment ago
            return jsonify(error=str(exc)), 400
        if frame is None:
            return jsonify(error="The studio could not read a frame of that take."), 500
        # A take's file and a look's table never change, so the browser may keep the frame for a while.
        return Response(frame, mimetype="image/png", headers={"Cache-Control": "private, max-age=300"})

    @app.post("/api/captions/read")
    def read_captions_file():
        """Read an .srt, .vtt or .lrc file into caption lines for the page to show and time. Nothing is kept here."""
        files = request.files.getlist("captions")
        if len(files) != 1:
            return jsonify(error="Choose one .srt, .vtt or .lrc file."), 400
        if sent_bytes(files[0]) > captions.MAX_BYTES:
            return jsonify(error=f"A captions file can be up to {captions.MAX_BYTES // 1024} KB."), 413
        track, problem = captions.read(files[0].stream.read())
        if problem:
            return jsonify(error=problem), 400
        return jsonify(lines=track)

    @app.get("/api/jobs/<job_id>/captions.<kind>")
    def captions_file(job_id, kind):
        """A film's captions as a file to download: .srt, .lrc or .vtt.

        It is not a file on disk and /media does not serve it. The text is written here, each time,
        from the track kept on the film, and the name it downloads under is the film's own id.
        """
        writer = captions.WRITERS.get(kind)
        if writer is None:
            return jsonify(error="Captions come as .srt, .lrc or .vtt."), 404
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify(error="No such take."), 404
            track = (job.get("captions") or {}).get("lines") if job["status"] == "done" and job.get("kind") == "movie" else None
            name = f"{job['id']}.{kind}"
        if not track:
            return jsonify(error="This take has no captions."), 404
        kinds = {"srt": "application/x-subrip", "vtt": "text/vtt", "lrc": "text/plain"}
        return Response(writer(track), content_type=f"{kinds[kind]}; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{name}"', "X-Content-Type-Options": "nosniff"})

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error=f"Uploads are limited to {request.max_content_length // MB} MB."), 413

    @app.get("/api/jobs")
    def list_jobs():
        with lock:
            items = sorted(jobs.values(), key=lambda j: j["created"], reverse=True)
            return jsonify(jobs=[shown(j) for j in items])

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id):
        with lock:
            job = jobs.get(job_id)
            return (jsonify(shown(job)), 200) if job else (jsonify(error="No such take."), 404)

    @app.delete("/api/jobs/<job_id>")
    def delete_job(job_id):
        """Remove a take. A finished take goes to the trash for TRASH_SECONDS, so Undo can bring it back."""
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify(error="No such take."), 404
            if job["status"] == "running":
                return jsonify(error="This take is rendering. Delete it once it finishes."), 409
            del jobs[job_id]
            drop_film_look(job_id)                   # a film taken out of the queue will never use its copy
            save_library()
            battle = battles.get(job.get("battle"))
            removed_battle = None
            if battle and not battle["winner"]:      # a battle cannot be judged with one side missing
                del battles[battle["id"]]
                save_battles()
                removed_battle = battle
            purge_trash()
            can_undo = job["status"] == "done"      # a queued or failed take has no picture to bring back
            if can_undo:
                path = None
                if job.get("file"):
                    source = os.path.join(out_dir, job["file"])
                    try:
                        os.makedirs(trash_dir, exist_ok=True)
                        path = os.path.join(trash_dir, job["file"])
                        os.replace(source, path)
                    except OSError:
                        path = None
                trashed[job_id] = {"job": job, "battle": removed_battle, "path": path, "at": time.time()}
        return jsonify(ok=True, undo=can_undo)

    @app.post("/api/jobs/<job_id>/restore")
    def restore_job(job_id):
        """Undo a delete, if the take is still in the trash."""
        with lock:
            purge_trash()
            entry = trashed.get(job_id)
            if entry is None:
                return jsonify(error="Nothing to undo: this take is gone for good."), 404
            job = entry["job"]
            try:
                if job.get("file"):
                    os.replace(entry["path"], os.path.join(out_dir, job["file"]))
            except (OSError, TypeError):
                del trashed[job_id]
                return jsonify(error="The picture was already cleaned up, so the take cannot come back."), 410
            del trashed[job_id]
            jobs[job_id] = job
            if entry["battle"]:
                battles[entry["battle"]["id"]] = entry["battle"]
                save_battles()
            save_library()
            return jsonify(shown(job))

    @app.post("/api/jobs/<job_id>/last-frame")
    def last_frame(job_id):
        """Keep the final frame of a finished video take as a picture, so the next shot can start from it."""
        from PIL import Image

        with lock:
            src = jobs.get(job_id)
            if not (src and src["status"] == "done" and src.get("media") in ("video", "animation")
                    and src.get("kind") != "movie"):
                return jsonify(error="Only a finished video take has a last frame to continue from."), 400
            source_path = os.path.join(out_dir, src["file"])
            source_prompt, source_placeholder = src["prompt"], bool(src.get("placeholder"))
        new_id = uuid.uuid4().hex
        target = os.path.join(out_dir, new_id + ".png")
        if source_path.endswith(".webp"):
            # Preview takes are animated WebP, which ffmpeg cannot seek into; Pillow reads the last frame.
            try:
                with Image.open(source_path) as anim:
                    anim.seek(anim.n_frames - 1)
                    movie.plain_png(anim, target)        # the frame's own numbers, with no profile to change them in a browser
            except (OSError, ValueError) as exc:
                app.logger.warning("Last frame failed: %s", exc)
                return jsonify(error="Could not read the last frame of that take."), 500
        else:
            exe = movie.ffmpeg_path()
            if not exe:
                return jsonify(error="ffmpeg is not installed, so the last frame cannot be taken."), 400
            if not movie.last_picture(exe, source_path, target):
                app.logger.warning("Last frame failed for take %s", job_id)
                return jsonify(error="Could not read the last frame of that take."), 500
        with Image.open(target) as img:
            width, height = img.size
        job = {
            "id": new_id, "model": "last-frame", "model_name": "Last frame", "kind": "image",
            "prompt": f"Last frame of: {source_prompt[:80]}", "aspect": f"{width}×{height}",
            "width": width, "height": height, "status": "done", "progress": 1.0, "created": time.time(),
            "file": new_id + ".png", "media": "image",
            "uploaded": True,       # a picture, not a render: there is no model to run again, so no Reuse
            "continued_from": job_id, "placeholder": source_placeholder,
        }
        with lock:
            jobs[new_id] = job
            save_library()
        return jsonify(dict(job)), 201

    @app.post("/api/beat")
    def make_beat():
        """A drum and bass beat from the built-in sequencer, as a music take."""
        body = sent_settings()
        style = body.get("style")
        if not isinstance(style, str) or style not in audio.BEAT_STYLES:
            return jsonify(error="Choose a beat style: " + ", ".join(audio.BEAT_STYLES) + "."), 400
        name, default_bpm = audio.BEAT_STYLES[style][0], audio.BEAT_STYLES[style][1]
        bpm = number_in(body, "bpm", 60.0, 180.0, "A beat's tempo is 60 to 180 beats a minute.", float(default_bpm))
        bars = number_in(body, "bars", 1, 16, "A beat is 1 to 16 bars long, in whole bars.", 4, whole=True)
        seed = number_in(body, "seed", 0, MAX_SEED, SEED_RULE, whole=True)
        if seed is None:
            seed = random.randrange(2**32)
        rows = None
        if body.get("pattern") is not None:          # a pattern drawn on the grid, played with this style's feel
            rows = audio.read_pattern(body["pattern"])
            if rows is None:
                return jsonify(error="A pattern needs sixteen steps of x or . for each sound."), 400
        new_id = uuid.uuid4().hex
        seconds = audio.make_beat(os.path.join(out_dir, new_id + ".wav"), style, bpm, bars, seed, rows)
        job = {
            "id": new_id, "model": "beat-maker", "model_name": f"Beat maker · {name}", "kind": "music",
            "prompt": f"{name} beat{', your pattern' if rows else ''}, {bpm:g} BPM, {bars} bar{'s' if bars != 1 else ''}",
            "aspect": "", "pattern": rows,
            "status": "done", "progress": 1.0, "created": time.time(), "file": new_id + ".wav", "media": "audio",
            "uploaded": True,       # made by the sequencer, not a model, so the model form cannot re-run it
            "beat_style": style, "beat_bpm": bpm, "bars": bars, "seed": seed, "seconds": round(seconds, 1),
        }
        with lock:
            jobs[new_id] = job
            save_library()
        return jsonify(dict(job)), 201

    @app.post("/api/jobs/<job_id>/master")
    def master_take(job_id):
        """A mastered copy of a sound take: a vocal chain or a streaming master, at a standard loudness."""
        preset = sent_settings().get("preset")
        if not isinstance(preset, str) or preset not in movie.MASTERS:
            return jsonify(error="Choose a mastering preset: " + ", ".join(movie.MASTERS) + "."), 400
        exe = movie.ffmpeg_path()
        if not exe:
            return jsonify(error="ffmpeg is not installed, so takes cannot be mastered on this machine."), 400
        with lock:
            src = jobs.get(job_id)
            if not (src and src["status"] == "done" and src.get("media") == "audio"):
                return jsonify(error="Only a finished music or voice take can be mastered."), 400
            source_path, kind = os.path.join(out_dir, src["file"]), src["kind"]
            prompt, placeholder, seconds = src["prompt"], bool(src.get("placeholder")), src.get("seconds")
            known_bpm, words = src.get("beat_bpm"), src.get("words")
        new_id = uuid.uuid4().hex
        try:
            measured = movie.master(exe, source_path, os.path.join(out_dir, new_id + ".wav"), preset)
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 500
        job = {
            "id": new_id, "model": "master", "model_name": f"Mastered · {measured['preset']}", "kind": kind,
            "prompt": prompt, "aspect": "", "status": "done", "progress": 1.0, "created": time.time(),
            "file": new_id + ".wav", "media": "audio",
            "uploaded": True,       # a processed copy: there is no model to run again, so no Reuse
            "mastered_from": job_id, "placeholder": placeholder, **measured,
        }
        if seconds:
            job["seconds"] = seconds
        if known_bpm:
            job["beat_bpm"] = known_bpm       # mastering does not change the tempo
        if words:
            job["words"] = words              # nor when each word is spoken, so captions can still be made from it
        with lock:
            jobs[new_id] = job
            save_library()
        return jsonify(dict(job)), 201

    @app.get("/media/<path:name>")
    def media(name):
        # Work folders and the trash are not for the browser; a deleted take must not stay reachable.
        if any(part.startswith(".") for part in name.split("/")):
            return jsonify(error="No such file."), 404
        # Only a take's own file is served. The folder also holds the studio's records (library.json,
        # battles.json, looks.json), and those name the model of each side of a battle nobody has voted on.
        if not TAKE_FILE.fullmatch(name):
            return jsonify(error="No such file."), 404
        return send_from_directory(out_dir, name)

    @app.get("/health")
    def health():
        return jsonify(status="ok", engine=engine.name)

    return app


if __name__ == "__main__":
    create_app().run(
        host=os.environ.get("YARDI_HOST", "127.0.0.1"),
        port=int(os.environ.get("YARDI_PORT", "7860")),
        threaded=True,
    )
