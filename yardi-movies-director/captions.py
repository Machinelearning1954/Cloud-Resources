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
MAX_ROW_CHARS = 2000        # one row of an imported file; a caption is 200 characters, and fifty word times add 500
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
READS = "It takes .srt files (00:00:01,000 --> 00:00:04,000), .vtt files (WEBVTT on the first line) and .lrc files ([00:12.50])."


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
# An uploaded file is read row by row, and every reader's work grows no faster than the file does.
# A row is checked for length before any pattern sees it, every pattern is tried at one known
# place in a row, and every run of digits in a pattern has a longest length. A reader that
# searched a whole file for a time took minutes over a file of nothing but digits.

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
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _rows(data: bytes) -> tuple[list[str] | None, str | None]:
    """The rows of an uploaded file with the space around each taken off, or the reason it is not read: (rows, reason)."""
    if len(data) > MAX_BYTES:
        return None, f"That file is larger than {MAX_BYTES // 1024} KB. A captions file is plain text and far smaller."
    rows = [row.strip() for row in _decode(data).split("\n")]
    for n, row in enumerate(rows, start=1):
        if len(row) > MAX_ROW_CHARS:
            return None, f"Line {n} of that file is longer than {MAX_ROW_CHARS} characters. A line of a captions file is far shorter."
    return rows, None


def _seconds(hours, minutes, seconds, fraction) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + (float("0." + fraction) if fraction else 0.0)


# One time as .srt and .vtt write it: hours are optional, and the fraction follows a comma or a full stop.
_CLOCK = r"(?:([0-9]{1,4}):)?([0-9]{1,3}):([0-9]{1,2})(?:[,.]([0-9]{1,3}))?"
# A cue's own row begins with its two times and an arrow between them. WebVTT may put settings after them.
_CUE = re.compile(_CLOCK + r"[ \t]*-->[ \t]*" + _CLOCK + r"(?![^ \t])")
# The few tags subtitle files carry: <i>, <b>, <u>, <s>, <font ...>, and a position such as {\an8}.
_SRT_TAGS = re.compile(r"</?(?:i|b|u|s|font)(?:\s[^<>]*)?>|\{\\[^{}]*\}", re.I)
# What WebVTT allows inside a cue's text: a reading aid written over a word, which is dropped with what
# it says; the tags for a voice, a class, a language and a style of letter; and a time inside the text.
_VTT_TAGS = re.compile(r"<rt(?:[ \t.][^<>]*)?>[^<>]*</rt>|</?(?:c|v|i|b|u|lang|ruby|rt)(?:[ \t.][^<>]*)?>"
                       r"|<(?:[0-9]{1,4}:)?[0-9]{1,3}:[0-9]{1,2}(?:[.,][0-9]{1,3})?>", re.I)
_VTT_ESCAPES = {"amp": "&", "lt": "<", "gt": ">", "nbsp": "\u00a0", "lrm": "\u200e", "rlm": "\u200f"}
_VTT_ESCAPE = re.compile(r"&(amp|lt|gt|nbsp|lrm|rlm);")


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


def _cue_time(row: str):
    """The two times of a cue's own row, or None for any other row. A row with no arrow is not looked at further."""
    return _CUE.match(row) if "-->" in row else None


def _cues(rows: list[str]) -> tuple[list[dict] | None, str | None]:
    """The cues of an .srt or a .vtt file, each {"start", "end", "parts"}, or the reason there are too many: (cues, reason).

    A cue is a row of two times with an arrow between them and the text under it, up to the next
    blank row. Inside a cue every row is text, whatever it begins with. A row that belongs to no
    cue is passed over. That covers the numbers and names above the cues, and in WebVTT the
    header and the NOTE, STYLE and REGION blocks, none of which may hold an arrow.
    """
    found, cue = [], None
    for row in rows:
        times = _cue_time(row)
        if times:
            cue = {"start": _seconds(*times.group(1, 2, 3, 4)), "end": _seconds(*times.group(5, 6, 7, 8)), "parts": []}
            found.append(cue)
            if len(found) > 4 * MAX_LINES:
                return None, f"That file has more than {MAX_LINES} captions."
        elif not row:
            cue = None
        elif cue is not None:
            cue["parts"].append(row)
    return found, None


def _lines(found: list[dict], plain) -> tuple[list[dict] | None, str | None]:
    """Cues as a track. `plain` takes a cue's text as the file has it and gives it back with the file's own markup undone."""
    lines = []
    for cue in found:
        text = clean(plain(" ".join(cue["parts"])))
        if _seen(text) and cue["end"] > cue["start"]:
            lines.append({"start": cue["start"], "end": cue["end"], "text": text, "words": []})
    return _tidy(lines)


def _srt(rows: list[str]) -> tuple[list[dict] | None, str | None]:
    found, reason = _cues(rows)
    return (None, reason) if reason else _lines(found, lambda text: _SRT_TAGS.sub("", text))


def _vtt_text(text: str) -> str:
    """A WebVTT cue's text as plain text: its tags dropped, and then its escapes undone, each once.

    The order matters. "&lt;i&gt;" is how the format writes the three characters "<i>" as text,
    and they must come out as text and not be taken for a tag.
    """
    return _VTT_ESCAPE.sub(lambda found: _VTT_ESCAPES[found.group(1)], _VTT_TAGS.sub("", text))


def _vtt(rows: list[str]) -> tuple[list[dict] | None, str | None]:
    found, reason = _cues(rows)
    return (None, reason) if reason else _lines(found, _vtt_text)


def read_srt(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in a SubRip (.srt) file: (track, reason). One of the two is None.

    A cue is a row that begins with two times and an arrow between them, and the text under it,
    up to the next blank row. The text's rows are joined into one line. The numbers above the cues
    are not needed and not read. A cue with no text, or one that ends before it starts, is left out.
    """
    rows, reason = _rows(data)
    return (None, reason) if reason else _srt(rows)


def read_vtt(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in a WebVTT (.vtt) file: (track, reason). One of the two is None.

    It is read as read_srt() reads, with what WebVTT adds: the header, the names above cues and
    the NOTE, STYLE and REGION blocks are passed over, settings after a cue's times are not
    used, tags inside the text are dropped, and the format's escapes for &, <, >, a hard space
    and the two direction marks are undone. Any other "&...;" is left as it is written.
    """
    rows, reason = _rows(data)
    return (None, reason) if reason else _vtt(rows)


_LRC_TIME = re.compile(r"\[([0-9]{1,4}):([0-9]{1,2})(?:[.:]([0-9]{1,3}))?\]")
_LRC_WORD = re.compile(r"<([0-9]{1,4}):([0-9]{1,2})(?:[.:]([0-9]{1,3}))?>")


def _lrc(rows: list[str]) -> tuple[list[dict] | None, str | None]:
    entries = []                                  # (start, text, pieces): pieces are the text cut at the word times inside it
    for row in rows:
        at, starts = 0, []
        while row.startswith("[", at):
            tag = _LRC_TIME.match(row, at)
            if not tag:
                break
            starts.append(_seconds(None, *tag.groups()))
            at = tag.end()
        if not starts:
            continue
        rest, pieces, last = row[at:], [], 0
        for mark in _LRC_WORD.finditer(rest):
            pieces.append(rest[last:mark.start()])
            pieces.append(_seconds(None, *mark.groups()))
            last = mark.end()
        pieces.append(rest[last:])
        text = clean("".join(piece for piece in pieces if isinstance(piece, str)))
        for start in starts:                      # a line given at several times is repeated, without its word times
            entries.append((start, text, pieces if len(starts) == 1 else [text]))
        if len(entries) > 4 * MAX_LINES:
            return None, f"That file has more than {MAX_LINES} captions."
    entries.sort(key=lambda entry: entry[0])
    # The next time in the file after each entry's own, found in one walk back from the end.
    later, coming = [None] * len(entries), None
    for i in range(len(entries) - 2, -1, -1):
        if entries[i + 1][0] > entries[i][0]:
            coming = entries[i + 1][0]
        later[i] = coming
    lines = []
    for (start, text, pieces), after in zip(entries, later):
        if not _seen(text):
            continue                              # a time with no text only ends the line before it
        marks = [piece for piece in pieces if not isinstance(piece, str)]
        tail = marks[-1] if marks and not clean(pieces[-1]) else None       # a time after the last word: where it ends
        if after is not None and after - start <= MAX_HOLD:
            end = after
        elif tail is not None and tail > start:
            end = tail if after is None else min(tail, after)
        else:
            end = start + (MAX_HOLD if after is not None else LAST_SECONDS)
        words = _lrc_words(pieces, start, end)
        lines.append({"start": start, "end": end, "text": " ".join(w["text"] for w in words) if words else text, "words": words})
    return _tidy(lines)


def read_lrc(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in a lyrics (.lrc) file: (track, reason). One of the two is None.

    A line is a row that begins with one or more [mm:ss.xx] times, and then its text; several
    times repeat the line. Inside the text, <mm:ss.xx> before a word is that word's own time, and
    one after the last word is where it ends. The format gives a line no end, so a line stays up
    until the next time in the file, which may be a time with no text, and for at most MAX_HOLD
    seconds when it has no word times to say otherwise. The last line stays for LAST_SECONDS.
    Tags such as [ar:...] and [offset:...] are skipped: an offset is not applied.
    """
    rows, reason = _rows(data)
    return (None, reason) if reason else _lrc(rows)


def _lrc_words(pieces: list, start: float, end: float) -> list[dict]:
    """The timed words of one .lrc line, or [] when it has none or they do not run forwards inside the line.

    `pieces` is the line's text cut at its <mm:ss.xx> marks: text and times, in order. Each run of
    text starts at the mark before it and ends at the mark after it. A run of several words
    shares its span out by length, and a mark in the middle of a word does not split the word.
    """
    if not any(not isinstance(piece, str) for piece in pieces):
        return []
    # The mark that follows each piece, found in one walk back from the end. The last run of text ends with the line.
    until, coming = [end] * len(pieces), end
    for i in range(len(pieces) - 1, -1, -1):
        until[i] = coming
        if not isinstance(pieces[i], str):
            coming = pieces[i]
    words, at, open_word = [], start, False       # open_word: the text so far stopped in the middle of a word
    for piece, stop in zip(pieces, until):
        if not isinstance(piece, str):
            at = piece
            continue
        if not clean(piece):
            open_word = open_word and not piece
            continue
        if not start <= at <= stop <= end:
            return []
        found = [dict(word, text=[word["text"]]) for word in spread_words(piece, at, stop)]
        if words and open_word and not piece[0].isspace():
            words[-1]["text"] += found[0]["text"]             # the rest of a word that a mark stands in the middle of
            words[-1]["end"] = found[0]["end"]
            found = found[1:]
        words += found
        open_word = not piece[-1].isspace()
    return [dict(word, text="".join(word["text"])) for word in words]


def read(data: bytes) -> tuple[list[dict] | None, str | None]:
    """The track in an uploaded captions file: (track, reason). What is inside decides, not its name.

    The kind of file is decided row by row. A file whose first row is WEBVTT is WebVTT. Any other
    is the kind of its first timed row: SubRip when that row is a cue's two times, lyrics when it
    begins with a time in square brackets. So a lyric with an arrow in it, or a cue's text with a
    square bracket in it, does not turn the file into the other kind.
    """
    rows, reason = _rows(data)
    if reason:
        return None, reason
    try:
        opening = next((row for row in rows if row), "")
        if opening == "WEBVTT" or opening.startswith(("WEBVTT ", "WEBVTT\t")):
            return _vtt(rows)
        for row in rows:
            if _cue_time(row):
                return _srt(rows)
            if row.startswith("[") and _LRC_TIME.match(row):
                return _lrc(rows)
    except (ArithmeticError, ValueError):         # no file is known to get here; if one does, it is refused, not a fault
        pass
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


# ---------- Rows ----------
# The subtitle filter breaks a caption into rows at its spaces and nowhere else. A caption with no
# spaces in it, a line of Chinese or Japanese or one very long word, was drawn as a single row that
# ran off both sides of the frame. So a word wider than the frame's usable width is cut into pieces
# here, and whoever draws the caption starts a new row between them.
#
# How wide a letter is depends on the font, and the font is only known where the film is drawn. The
# figures below are shares of a style's letter size, and they are on the wide side of the fonts
# measured: DejaVu Sans Bold, the widest of the usual defaults, sets the Latin ones, and a full-width
# letter is never wider than the letter size itself. A piece judged to fit therefore does fit, and
# the cost of judging wide is only that a very long word is sometimes cut a little early.

def _letter(ch: str) -> float:
    """About how wide one character is drawn, as a share of the letter size."""
    if ch < "\x80":
        return 0.35 if ch == " " else 0.95 if ch in "mwMW@%" else 0.75 if ch.isupper() or ch in "#&+<=>^~" else 0.62
    kind = unicodedata.category(ch)
    if kind in ("Mn", "Me", "Cf"):
        return 0.0                                # an accent sits on its letter, and a joiner or a direction mark is not drawn
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.0                                # Chinese, Japanese and Korean letters, and most picture signs
    if "\u0e00" <= ch <= "\u0eff":
        return 0.62                               # Thai and Lao are written without spaces too, in narrow letters
    base = unicodedata.normalize("NFD", ch)[0]
    if base < "\x80":
        return _letter(base)                      # a Latin letter with an accent is as wide as the letter
    return 1.15 if kind in ("Lu", "Lt") else 1.0  # the widest Cyrillic capitals are wider than their letter size


def width(text: str) -> float:
    """About how wide a piece of text is drawn, in letter sizes: a row of ten full-width letters is 10."""
    return sum(_letter(ch) for ch in text)


def _clusters(word: str) -> list[str]:
    """A word as the smallest parts it may be cut into: each letter with the marks that belong to it.

    An accent, a tone mark, a skin tone and a joiner stay with the letter before them, and the
    letter after a joiner stays with it too, so a cut never leaves half of one sign on each row.
    """
    parts = []
    for ch in word:
        if parts and (unicodedata.category(ch) in ("Mn", "Mc", "Me", "Cf") or "\U0001f3fb" <= ch <= "\U0001f3ff"
                      or parts[-1][-1] == "\u200d"):
            parts[-1] += ch
        else:
            parts.append(ch)
    return parts


_NOT_FIRST = ("Pe", "Pf", "Po", "Lm")             # what does not begin a row: closing brackets and quotes, stops and commas, a long-vowel mark
_NOT_LAST = ("Ps", "Pi")                          # what does not end one: opening brackets and quotes


def pieces(word: str, room: float, wide=width) -> list[str]:
    """A word cut into pieces that are each no wider than `room`, or the word alone when it already is.

    `wide` measures text in the unit `room` is in: width() by default, in letter sizes, or the
    drawer's own measure in pixels. The pieces come out about equally wide, so the last row is
    not a stub. A cut is not made before a mark that closes or follows, such as a full stop, a
    comma or a closing bracket, nor after an opening bracket, when a place up to three letters
    earlier will do. A single letter wider than `room` is a piece of its own: nothing narrower can be made.
    """
    if wide(word) <= room:
        return [word]
    parts = _clusters(word)
    sizes = [wide(part) for part in parts]
    out, start, left = [], 0, sum(sizes)
    while start < len(parts):
        aim = left / max(1, math.ceil(left / room)) if room > 0 else 0.0     # the rows still to come share what is left
        end, used = start + 1, sizes[start]
        while end < len(parts) and used + sizes[end] <= aim + 1e-9:
            used += sizes[end]
            end += 1
        if end < len(parts):
            for cut in range(end, max(start, end - 4), -1):
                if unicodedata.category(parts[cut][0]) not in _NOT_FIRST and unicodedata.category(parts[cut - 1][0]) not in _NOT_LAST:
                    used -= sum(sizes[cut:end])
                    end = cut
                    break
        out.append("".join(parts[start:end]))
        start, left = end, max(0.0, left - used)
    return out


def _broken(text: str, room: float) -> list[str]:
    """Caption text as the runs between the breaks a writer must add: one run when no word is wider than `room`."""
    runs = [""]
    for n, word in enumerate(text.split(" ")):
        cut = pieces(word, room)
        runs[-1] += (" " if n else "") + cut[0]
        runs += cut[1:]
    return runs


def _frame(style: str, width_px: int, height_px: int) -> tuple[int, int, int, float]:
    """A style in a frame: (letter size, side margin, bottom margin) in pixels, and the usable width in letter sizes."""
    look = _LOOKS[style]
    size, side = text_size(style, width_px, height_px), round(width_px * look["side"])
    return size, side, round(height_px * look["up"]), (width_px - 2 * side) / size


def fits(text: str, style: str, width_px: int, height_px: int) -> bool:
    """Whether a caption is expected to fit in the frame once it is broken into rows.

    The rows are counted the way the subtitle filter fills them, a word at a time, with the
    widths of width(). Those are on the wide side, so a caption that fits by this count does
    fit. One that does not fit by this count may still fit when it has spaces in it; without
    spaces its rows are exactly the pieces cut here, and the count is exact.
    """
    style = style if style in _LOOKS else "clean"
    size, _, up, room = _frame(style, width_px, height_px)
    rows, used = 1, 0.0
    for word in _ass_text(text).split(" "):
        for n, piece in enumerate(pieces(word, room)):
            wide = width(piece)
            if wide > room:
                return False                      # one letter alone is wider than the frame
            if used and (n or used + _letter(" ") + wide > room):
                rows, used = rows + 1, wide       # a piece of a cut word starts its own row
            else:
                used += (_letter(" ") if used else 0.0) + wide
    # Rows are one letter size apart, and the lowest sits the bottom margin above the frame's edge.
    return rows * size + up + max(1, round(size * _LOOKS[style]["outline"])) <= height_px


def _ass_time(hundredths: int) -> str:
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"


def _filled(text: str, length: int, room: float) -> str:
    """One word with a {\\kf} before it. A word cut into rows has a {\\kf} before each piece and a break between them.

    The pieces share the word's time by their width, which is how the fill moves along a word,
    so the colour reaches the end of one row as it starts on the next. The shares are counted
    from running totals and always add up to the word's own length.
    """
    runs = _broken(text, room)
    total, out, done, sung = sum(width(run) for run in runs), [], 0.0, 0
    for n, run in enumerate(runs):
        done += width(run)
        upto = length if n == len(runs) - 1 or not total else round(length * done / total)
        out.append(f"{{\\kf{upto - sung}}}{run}")
        sung = upto
    return "\\N".join(out)


def _karaoke(line: dict, first: int, last: int, room: float) -> str:
    """One line's text with a {\\kf} before each word, so the word fills with colour as it is sung.

    Times are counted in hundredths of a second from the line's start, which is how .ass counts
    them. Each word's \\kf is its own length. A wait before a word is a \\k of that length on the
    space in front of it, so the fill stops while nobody sings. Counted from the rounded times,
    the numbers always add up to the line's own length. A word wider than `room` is cut by _filled().
    """
    words = line["words"] or spread_words(line["text"], line["start"], line["end"])
    out, at = [], first
    for i, word in enumerate(words):
        begin = min(last, max(at, round(word["start"] * 100)))
        until = min(last, max(begin, round(word["end"] * 100)))
        if i == len(words) - 1 and not line["words"]:
            until = last                                      # words spread over the line fill it to its end
        gap = "" if begin == at else f"{{\\k{begin - at}}}"
        out.append(f"{gap}{' ' if i else ''}{_filled(_ass_text(word['text']), until - begin, room)}")
        at = until
    return "".join(out) + ("" if at == last else f"{{\\k{last - at}}}")


def write_ass(track: list[dict], width: int, height: int, style: str = "clean", font: str = "Sans") -> str:
    """The track as an Advanced SubStation (.ass) file for a frame of `width` by `height`, in one of STYLES.

    This is the file the film's captions are drawn from. PlayResX and PlayResY are the film's own
    frame, so every size in the file is in the film's pixels. The Karaoke style writes one {\\kf}
    per word, in hundredths of a second; a line with no word times shares its span among its words.
    The only text from a person is each line's own, written by _ass_text(). `font` is used only
    when it is a plain name.

    The filter breaks a line into rows at its spaces. A word wider than the usable width is cut
    here, with a \\N between its pieces. The break is added after _ass_text() has taken every
    backslash out of the text, so a \\N in the file is always the writer's and never a person's.
    """
    look = _LOOKS[style if style in _LOOKS else "clean"]
    size, side, up, room = _frame(style if style in _LOOKS else "clean", width, height)
    font = font if isinstance(font, str) and FONT_NAME.fullmatch(font) else "Sans"
    outline, shadow = max(1, round(size * look["outline"])), round(size * look["shadow"])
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
        text = _karaoke(line, first, last, room) if style == "karaoke" else "\\N".join(_broken(_ass_text(line["text"]), room))
        rows.append(f"Dialogue: 0,{_ass_time(first)},{_ass_time(last)},Caption,,0,0,0,,{text}")
    return "\n".join(rows) + "\n"


WRITERS = {"srt": write_srt, "lrc": write_lrc, "vtt": write_vtt}
