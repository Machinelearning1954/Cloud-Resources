"""Lyrics and captions: timed lines of text, read from and written to subtitle files.

A track is a list of lines in the order they are shown. Each line is
{"start", "end", "text", "words"}: times are seconds from the start of the film, and "words" is a
list of {"text", "start", "end"} when every word has a time of its own, or empty when only the
line has one. Standard library only.

Caption text is typed or imported by a person, so it is treated as untrusted everywhere here. It
is made one plain line on the way in (clean), and each writer then takes out whatever its own
format would read as structure: an override tag or a drawing in .ass, a forged cue in .srt and
.vtt, a forged time tag in .lrc. No writer relies on a reader having been strict.
"""
from __future__ import annotations

import math
import re
import unicodedata

# These limits protect the machine and the page. They are not usage caps.
MAX_BYTES = 512 * 1024      # one imported file; three hours of subtitles is about 150 KB of text
MAX_LINES = 500             # lines in a track
MAX_LINE_CHARS = 200        # characters in one line
MAX_LINE_WORDS = 50         # words with their own times in one line
MAX_WORDS = 5000            # words with their own times in a whole track
MAX_SECONDS = 36000.0       # ten hours: sixty clips of ten minutes is the longest film there can be
LAST_SECONDS = 4.0          # how long the last line of an .lrc stays up; the format gives lines no end
MAX_HOLD = 10.0             # an .lrc line with no end of its own is taken down after this long
LINE_WORDS = 7              # a caption made from spoken words holds about this many
LINE_CHARS = 42             # and about this many characters, the usual width of a subtitle

STYLES = {"clean": "Clean", "karaoke": "Karaoke", "lower-third": "Lower third"}
READS = "It takes .srt files (00:00:01,000 --> 00:00:04,000) and .lrc files ([00:12.50])."


def clean(text) -> str:
    """Caption text as one plain line.

    Every control character, line break and kind of space becomes one ordinary space, so no text
    can start a new line in a file that is read line by line. A half of a surrogate pair cannot be
    written as UTF-8 at all and is dropped, and so is a byte-order mark.
    """
    kept = []
    for ch in str(text):
        kind = unicodedata.category(ch)
        if kind in ("Cc", "Zl", "Zp", "Zs"):
            kept.append(" ")
        elif kind != "Cs" and ch != "\ufeff":
            kept.append(ch)
    return " ".join("".join(kept).split())


def _seen(text: str) -> bool:
    """Whether any of the text would be seen. Direction marks and joiners belong inside words, but alone they show nothing."""
    return any(unicodedata.category(ch) not in ("Cf", "Mn", "Me") for ch in text)


def _number(value, low: float, high: float) -> float | None:
    """A time in seconds from low to high, to the millisecond, or None. True and False are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:                    # a whole number too large for a float to hold
        return None
    return round(number, 3) if math.isfinite(number) and low <= number <= high else None


def check(lines) -> tuple[list[dict] | None, str | None]:
    """The lines of a movie request as a track, or the reason they cannot be used: (track, reason).

    A line is text alone, or {"text", "start", "end"} with optional "words". Either every line has
    its times or none has; lines without are returned as {"text"} alone, for the cut to spread over
    the film. Timed lines go in order and do not overlap, and a line's words lie inside it, in
    order. When words are sent the line's text is those words, so the two can never disagree.
    """
    if not isinstance(lines, list) or not lines:
        return None, "Captions need at least one line."
    if len(lines) > MAX_LINES:
        return None, f"A film can hold up to {MAX_LINES} caption lines."
    timed = [isinstance(line, dict) and (line.get("start") is not None or line.get("end") is not None) for line in lines]
    if any(timed) and not all(timed):
        return None, "Give every caption line a start and an end, or none of them."
    track, before, counted = [], 0.0, 0
    for n, line in enumerate(lines, start=1):
        if isinstance(line, str):
            line = {"text": line}
        if not isinstance(line, dict):
            return None, f"Caption line {n} is not text."
        words, said = [], line.get("words")
        if said is not None and not isinstance(said, list):
            return None, f"The words of caption line {n} are not a list."
        if said and not timed[0]:
            return None, f"Caption line {n} has timed words, so the line needs a start and an end too."
        if said and len(said) > MAX_LINE_WORDS:
            return None, f"Caption line {n} has more than {MAX_LINE_WORDS} timed words."
        text = line.get("text")
        if not said and not isinstance(text, str):
            return None, f"Caption line {n} is not text."
        start = end = None
        if timed[0]:
            start, end = _number(line.get("start"), 0.0, MAX_SECONDS), _number(line.get("end"), 0.0, MAX_SECONDS)
            if start is None or end is None or end <= start:
                return None, f"Caption line {n} needs a start and an end in seconds, with the end after the start."
            if start < before:
                return None, f"Caption line {n} starts before the line above it ends. Lines go in order and do not overlap."
            before = end
        at = start
        for word in said or []:
            spoken = clean(word.get("text") or "") if isinstance(word, dict) and isinstance(word.get("text"), str) else ""
            first = _number(word.get("start"), 0.0, MAX_SECONDS) if spoken else None
            last = _number(word.get("end"), 0.0, MAX_SECONDS) if spoken else None
            if first is None or last is None or not at <= first <= last <= end:
                return None, f"The words of caption line {n} each need text and times inside the line, in order."
            words.append({"text": spoken, "start": first, "end": last})
            at = last
        text = " ".join(word["text"] for word in words) if words else clean(text)
        if not _seen(text):
            return None, f"Caption line {n} has no text."
        if len(text) > MAX_LINE_CHARS:
            return None, f"Caption line {n} is longer than {MAX_LINE_CHARS} characters."
        counted += len(words)
        if counted > MAX_WORDS:
            return None, f"A film's captions can hold up to {MAX_WORDS} timed words."
        track.append({"start": start, "end": end, "text": text, "words": words} if timed[0] else {"text": text})
    return track, None


def spread(texts: list[str], start: float, end: float) -> list[dict]:
    """A first guess for lines that have no times: each gets an equal share of the span, in order.

    It is only a guess. Sung lines are not equally long, so the page offers tapping to put them right.
    """
    texts = [text for text in (clean(text) for text in texts) if text]
    if not texts or not end > start:
        return []
    share = (end - start) / len(texts)
    return [{"start": round(start + i * share, 3), "end": round(start + (i + 1) * share, 3), "text": text, "words": []}
            for i, text in enumerate(texts)]


def shift(track: list[dict], by: float) -> list[dict]:
    """A track with every time moved `by` seconds later: the lines and the words in them, to the millisecond.

    Lines tapped to a voiceover are timed from where the voiceover starts, and the film puts
    the voiceover wherever its cut says. Moving them by that much puts them on the film's clock.
    """
    def moved(span: dict) -> dict:
        return dict(span, start=round(span["start"] + by, 3), end=round(span["end"] + by, 3))

    return [dict(moved(line), words=[moved(word) for word in line.get("words") or []]) for line in track]


def spread_words(text: str, start: float, end: float) -> list[dict]:
    """Times for the words of a line that has only a start and an end: a longer word gets a longer share."""
    parts = clean(text).split()
    total = sum(len(part) + 1 for part in parts)
    words, at = [], start
    for part in parts:
        until = at + (end - start) * (len(part) + 1) / total
        words.append({"text": part, "start": round(at, 3), "end": round(until, 3)})
        at = until
    return words


def from_words(words: list[dict], offset: float = 0.0, until: float | None = None) -> list[dict]:
    """Caption lines made from a voiceover's own word times.

    `offset` is where the voice starts in the film. A line ends with its sentence, or at about
    LINE_WORDS words or LINE_CHARS characters. It stays up until the next line when that follows
    within a second, so the captions do not flicker between phrases. Nothing at or after `until`,
    the end of the film, is kept.
    """
    lines, group = [], []

    def close():
        if group:
            lines.append({"start": group[0]["start"], "end": group[-1]["end"],
                          "text": " ".join(word["text"] for word in group), "words": list(group)})
            group.clear()

    for word in words:
        text = clean(word.get("text") or "")
        try:
            start, end = round(float(word["start"]) + offset, 3), round(float(word["end"]) + offset, 3)
        except (KeyError, TypeError, ValueError):
            continue
        if not text or not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end < start:
            continue
        if group and start < group[-1]["end"]:
            start, end = group[-1]["end"], max(end, group[-1]["end"])        # words never run backwards inside a line
        if until is not None and start >= until:
            break
        if group and len(" ".join(w["text"] for w in group)) + 1 + len(text) > LINE_CHARS:
            close()
        group.append({"text": text[:MAX_LINE_CHARS], "start": start, "end": end if until is None else min(end, until)})
        if len(group) >= LINE_WORDS or text[-1] in ".!?":
            close()
        if len(lines) >= MAX_LINES:
            break
    close()
    for line, after in zip(lines, lines[1:] + [None]):
        if after and after["start"] < line["end"]:
            after["start"] = line["end"]
        if after and after["start"] - line["end"] <= 1.0:
            line["end"] = after["start"]
    return lines[:MAX_LINES]


# ---------- Readers ----------

def _decode(data: bytes) -> str:
    """The text of an uploaded file, whatever it was saved as.

    A byte-order mark is dropped. A file that is not UTF-8 is read as Windows-1252, which is what
    old subtitle files usually are, and a byte that means nothing there becomes a question mark
    sign. Every kind of line ending becomes a plain one.
    """
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _seconds(hours, minutes, seconds, fraction) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + (float("0." + fraction) if fraction else 0.0)


_CUE = re.compile(r"(?:(\d+):)?(\d{1,3}):(\d{1,2})(?:[,.](\d{1,3}))?\s*-->\s*(?:(\d+):)?(\d{1,3}):(\d{1,2})(?:[,.](\d{1,3}))?")
# The few tags subtitle files carry: <i>, <b>, <u>, <s>, <font ...>, and a position such as {\an8}.
_SRT_TAGS = re.compile(r"</?(?:i|b|u|s|font)(?:\s[^<>]*)?>|\{\\[^{}]*\}", re.I)


def _tidy(found: list[dict]) -> tuple[list[dict] | None, str | None]:
    """Put a file's lines in order and within the limits: (track, reason).

    A line that runs into the next one is cut short where the next begins, so two lines are never
    up at once. A file over a limit is refused whole, with the limit named; it is not shortened.
    """
    found = sorted(found, key=lambda line: line["start"])
    for line, after in zip(found, found[1:]):
        line["end"] = min(line["end"], after["start"])
    track, counted = [], 0
    for line in found:
        if line["end"] <= line["start"]:
            continue                              # another line starts at the same moment and takes its place
        if line["start"] > MAX_SECONDS or line["end"] > MAX_SECONDS:
            return None, "A caption in that file comes more than ten hours in, which is longer than any film here."
        if len(line["text"]) > MAX_LINE_CHARS:
            return None, f"Caption {len(track) + 1} in that file is longer than {MAX_LINE_CHARS} characters."
        words = [word for word in line["words"] if word["start"] < line["end"]]
        if len(words) > MAX_LINE_WORDS:
            return None, f"Caption {len(track) + 1} in that file has more than {MAX_LINE_WORDS} timed words."
        for word in words:
            word["end"] = min(word["end"], line["end"])
        if len(words) != len(line["words"]):
            words = []                            # the line was cut short inside its words, so only its own times are kept
        counted += len(words)
        track.append({"start": round(line["start"], 3), "end": round(line["end"], 3), "text": line["text"],
                      "words": [{"text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3)} for w in words]})
        if len(track) > MAX_LINES:
            return None, f"That file has more than {MAX_LINES} captions."
    if counted > MAX_WORDS:
        return None, f"That file has more than {MAX_WORDS} timed words."
    if not track:
        return None, "No timed lines were found in that file. " + READS
    return track, None


def read_srt(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in a SubRip (.srt) file: (track, reason). One of the two is None.

    A cue is a line of two times with an arrow between them and the text under it, up to the next
    blank line. The text's lines are joined into one. The numbers above the cues are not needed
    and not read. A cue with no text, or one that ends before it starts, is left out.
    """
    if len(data) > MAX_BYTES:
        return None, f"That file is larger than {MAX_BYTES // 1024} KB. A captions file is plain text and far smaller."
    found, cue = [], None
    for raw in _decode(data).split("\n"):
        line = raw.strip()
        times = _CUE.search(line) if "-->" in line else None
        if times:
            cue = {"start": _seconds(*times.group(1, 2, 3, 4)), "end": _seconds(*times.group(5, 6, 7, 8)), "parts": []}
            found.append(cue)
            if len(found) > 4 * MAX_LINES:
                return None, f"That file has more than {MAX_LINES} captions."
        elif not line:
            cue = None
        elif cue is not None:
            cue["parts"].append(line)
    lines = []
    for cue in found:
        text = clean(_SRT_TAGS.sub("", " ".join(cue["parts"])))
        if text and cue["end"] > cue["start"]:
            lines.append({"start": cue["start"], "end": cue["end"], "text": text, "words": []})
    return _tidy(lines)


_LRC_TIME = re.compile(r"\[(\d{1,4}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_LRC_WORD = re.compile(r"<(\d{1,4}):(\d{1,2})(?:[.:](\d{1,3}))?>")


def read_lrc(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in a lyrics (.lrc) file: (track, reason). One of the two is None.

    A line is one or more [mm:ss.xx] times and then its text; several times repeat the line.
    Inside the text, <mm:ss.xx> before a word is that word's own time, and one after the last word
    is where it ends. The format gives a line no end, so a line stays up until the next time in
    the file, which may be a time with no text, and for at most MAX_HOLD seconds when it has no
    word times to say otherwise. The last line stays for LAST_SECONDS.
    Tags such as [ar:...] and [offset:...] are skipped: an offset is not applied.
    """
    if len(data) > MAX_BYTES:
        return None, f"That file is larger than {MAX_BYTES // 1024} KB. A captions file is plain text and far smaller."
    entries = []                                  # (start, text, marks): marks are the word times inside the text
    for raw in _decode(data).split("\n"):
        line, at, starts = raw.strip(), 0, []
        while True:
            tag = _LRC_TIME.match(line, at)
            if not tag:
                break
            starts.append(_seconds(None, *tag.groups()))
            at = tag.end()
        if not starts:
            continue
        rest, pieces, last = line[at:], [], 0
        for mark in _LRC_WORD.finditer(rest):
            pieces.append(rest[last:mark.start()])
            pieces.append(_seconds(None, *mark.groups()))
            last = mark.end()
        pieces.append(rest[last:])
        for start in starts:
            entries.append((start, pieces if len(starts) == 1 else ["".join(p for p in pieces if isinstance(p, str))]))
        if len(entries) > 4 * MAX_LINES:
            return None, f"That file has more than {MAX_LINES} captions."
    entries.sort(key=lambda entry: entry[0])
    lines = []
    for i, (start, pieces) in enumerate(entries):
        text = clean("".join(piece for piece in pieces if isinstance(piece, str)))
        if not text:
            continue                              # a time with no text only ends the line before it
        later = next((other[0] for other in entries[i + 1:] if other[0] > start), None)
        marks = [piece for piece in pieces if not isinstance(piece, str)]
        tail = marks[-1] if marks and not clean(pieces[-1]) else None       # a time after the last word: where it ends
        if later is not None and later - start <= MAX_HOLD:
            end = later
        elif tail is not None and tail > start:
            end = tail if later is None else min(tail, later)
        else:
            end = start + (MAX_HOLD if later is not None else LAST_SECONDS)
        words = _lrc_words(pieces, start, end)
        lines.append({"start": start, "end": end, "text": " ".join(w["text"] for w in words) if words else text, "words": words})
    return _tidy(lines)


def _lrc_words(pieces: list, start: float, end: float) -> list[dict]:
    """The timed words of one .lrc line, or [] when it has none or they do not run forwards inside the line.

    `pieces` is the line's text cut at its <mm:ss.xx> marks: text and times, in order. Each run of
    text starts at the mark before it and ends at the mark after it. A run of several words
    shares its span out by length, and a mark in the middle of a word does not split the word.
    """
    if not any(not isinstance(piece, str) for piece in pieces):
        return []
    words, at, open_word = [], start, False       # open_word: the text so far stopped in the middle of a word
    for i, piece in enumerate(pieces):
        if not isinstance(piece, str):
            at = piece
            continue
        if not clean(piece):
            open_word = open_word and not piece
            continue
        until = next((later for later in pieces[i + 1:] if not isinstance(later, str)), end)
        if not start <= at <= until <= end:
            return []
        found = spread_words(piece, at, until)
        if words and open_word and not piece[0].isspace():
            words[-1]["text"] += found[0]["text"]
            words[-1]["end"] = found[0]["end"]
            found = found[1:]
        words += found
        open_word = not piece[-1].isspace()
    return words


def read(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in an uploaded captions file: (track, reason). What is inside decides, not its name."""
    if len(data) > MAX_BYTES:
        return None, f"That file is larger than {MAX_BYTES // 1024} KB. A captions file is plain text and far smaller."
    text = _decode(data)
    if _CUE.search(text):
        return read_srt(data)
    if _LRC_TIME.search(text):
        return read_lrc(data)
    return None, "No timed lines were found in that file. " + READS


# ---------- Writers ----------

def _clock(seconds: float, point: str) -> str:
    """A time as HH:MM:SS and thousandths, the way .srt (with a comma) and .vtt (with a full stop) write it."""
    ms = max(0, round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{point}{ms % 1000:03d}"


def write_srt(track: list[dict]) -> str:
    """The track as a SubRip (.srt) file. It carries lines, not word times.

    SubRip has no way to escape text. A line here is already one line, so it cannot end its cue
    with a blank line. What is left is an arrow, which a loose reader takes for the times of a new
    cue wherever it stands, so "-->" is written "->".
    """
    cues = []
    for n, line in enumerate(track, start=1):
        text = re.sub(r"-{2,}>", "->", clean(line["text"]))
        cues.append(f"{n}\n{_clock(line['start'], ',')} --> {_clock(line['end'], ',')}\n{text}\n")
    return "\n".join(cues)


def write_vtt(track: list[dict]) -> str:
    """The track as a WebVTT (.vtt) file. It carries lines, not word times.

    WebVTT reads "<" as the start of a tag and "&" as the start of an escape, and does not allow
    "-->" in a cue's text. All three are written as the escapes the format gives for them.
    """
    cues = ["WEBVTT\n"]
    for line in track:
        text = clean(line["text"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        cues.append(f"{_clock(line['start'], '.')} --> {_clock(line['end'], '.')}\n{text}\n")
    return "\n".join(cues)


def _lrc_time(seconds: float) -> str:
    hundredths = max(0, round(seconds * 100))
    return f"{hundredths // 6000:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"


def _lrc_text(text: str) -> str:
    """Caption text that an .lrc reader cannot take for a tag: square brackets and a bracketed time become round."""
    text = re.sub(r"<(\d+:\d+(?:[.:]\d+)?)>", r"(\1)", clean(text))
    return text.replace("[", "(").replace("]", ")")


def write_lrc(track: list[dict]) -> str:
    """The track as a lyrics (.lrc) file, to the hundredth of a second.

    A line with word times is written with a <mm:ss.xx> before each word and one after the last.
    The format has no end for a line, so a time with no text follows any line that is not followed
    at once by the next: that is how players, and read_lrc(), know to take the line down.
    A word in an .lrc ends where the next begins, so a pause between two words is not kept.
    """
    rows = []
    for line, after in zip(track, track[1:] + [None]):
        if line["words"]:
            text = " ".join(f"<{_lrc_time(word['start'])}>{_lrc_text(word['text'])}" for word in line["words"])
            text += f"<{_lrc_time(line['words'][-1]['end'])}>"
        else:
            text = _lrc_text(line["text"])
        rows.append(f"[{_lrc_time(line['start'])}]{text}")
        if after is None or round(after["start"] * 100) > round(line["end"] * 100):
            rows.append(f"[{_lrc_time(line['end'])}]")
    return "\n".join(rows) + "\n"


# How each style looks, as shares of the frame. Colours are written the way .ass wants them: &H, then
# how see-through (00 is solid), blue, green, red. `sung` is the colour of a karaoke word once it is
# reached and `text` the colour before that; for the other styles only `text` is seen.
_LOOKS = {
    "clean":       {"size": 0.065, "bold": 0, "text": "&H00FFFFFF", "sung": "&H00FFFFFF", "edge": "&H00000000",
                    "box": 1, "outline": 0.07, "shadow": 0.03, "align": 2, "side": 0.05, "up": 0.06},
    "karaoke":     {"size": 0.080, "bold": -1, "text": "&H00FFFFFF", "sung": "&H0023C6F7", "edge": "&H00000000",
                    "box": 1, "outline": 0.07, "shadow": 0.0, "align": 2, "side": 0.05, "up": 0.08},
    # A lower third sits at the left on a dark plate. In .ass a border style of 3 draws that plate in the outline's colour.
    "lower-third": {"size": 0.055, "bold": -1, "text": "&H00FFFFFF", "sung": "&H00FFFFFF", "edge": "&H50101010",
                    "box": 3, "outline": 0.25, "shadow": 0.0, "align": 1, "side": 0.06, "up": 0.14},
}
FONT_NAME = re.compile(r"[A-Za-z0-9 ._-]{1,60}")      # a font's name goes into a line of the file, so it may hold nothing else


def text_size(style: str, width: int, height: int) -> int:
    """How tall a style's letters are in a frame, in pixels. An upright frame is measured by its width, so a line still fits."""
    return max(10, round(min(height, width * 0.75) * _LOOKS[style]["size"]))


def _ass_text(text: str) -> str:
    """Caption text with nothing left that .ass reads as an instruction.

    A brace opens an override block, which can restyle the line, move it or draw shapes, and a
    backslash starts a line break or a hard space. The format has no escape that every renderer
    agrees on, so the three characters are written as round brackets and a slash. Line breaks are
    already gone, so the text cannot begin a Dialogue or a Style line of its own.
    """
    return clean(text).replace("\\", "/").replace("{", "(").replace("}", ")")


def _ass_time(hundredths: int) -> str:
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"


def _karaoke(line: dict, first: int, last: int) -> str:
    """One line's text with a {\\kf} before each word, so the word fills with colour as it is sung.

    Times are counted in hundredths of a second from the line's start, which is how .ass counts
    them. Each word's \\kf is its own length. A wait before a word is a \\k of that length on the
    space in front of it, so the fill stops while nobody sings. Counted from the rounded times,
    the numbers always add up to the line's own length.
    """
    words = line["words"] or spread_words(line["text"], line["start"], line["end"])
    out, at = [], first
    for i, word in enumerate(words):
        begin = min(last, max(at, round(word["start"] * 100)))
        until = min(last, max(begin, round(word["end"] * 100)))
        if i == len(words) - 1 and not line["words"]:
            until = last                                      # words spread over the line fill it to its end
        gap = "" if begin == at else f"{{\\k{begin - at}}}"
        out.append(f"{gap}{' ' if i else ''}{{\\kf{until - begin}}}{_ass_text(word['text'])}")
        at = until
    return "".join(out) + ("" if at == last else f"{{\\k{last - at}}}")


def write_ass(track: list[dict], width: int, height: int, style: str = "clean", font: str = "Sans") -> str:
    """The track as an Advanced SubStation (.ass) file for a frame of `width` by `height`, in one of STYLES.

    This is the file the film's captions are drawn from. PlayResX and PlayResY are the film's own
    frame, so every size in the file is in the film's pixels. The Karaoke style writes one {\\kf}
    per word, in hundredths of a second; a line with no word times shares its span among its words.
    The only text from a person is each line's own, written by _ass_text(). `font` is used only
    when it is a plain name.
    """
    look = _LOOKS[style if style in _LOOKS else "clean"]
    size = text_size(style if style in _LOOKS else "clean", width, height)
    font = font if isinstance(font, str) and FONT_NAME.fullmatch(font) else "Sans"
    outline, shadow = max(1, round(size * look["outline"])), round(size * look["shadow"])
    side, up = round(width * look["side"]), round(height * look["up"])
    rows = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {int(width)}", f"PlayResY: {int(height)}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        # With karaoke the first colour is the sung one and the second the one not yet sung.
        f"Style: Caption,{font},{size},{look['sung']},{look['text']},{look['edge']},&H80000000,{look['bold']},0,0,0,"
        f"100,100,0,0,{look['box']},{outline},{shadow},{look['align']},{side},{side},{up},1", "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for line in track:
        first, last = round(line["start"] * 100), round(line["end"] * 100)
        text = _karaoke(line, first, last) if style == "karaoke" else _ass_text(line["text"])
        rows.append(f"Dialogue: 0,{_ass_time(first)},{_ass_time(last)},Caption,,0,0,0,,{text}")
    return "\n".join(rows) + "\n"


WRITERS = {"srt": write_srt, "lrc": write_lrc, "vtt": write_vtt}
