"""Is it a real conversation? Evidence from the conversation log, in plain English.

Anyone can press a button and get a sound. The hard question is whether the
animal's answers MEAN anything. Animal-communication research has been fooled
before (the horse "Clever Hans" seemed to do arithmetic but was reading his
trainer's body), so this module looks for four signs, each with a check
against the boring explanation:

  1. Answers your questions   says yes to offers more often than it does
                              something after a plain greeting (any sound)
  2. Chooses on purpose       picks the same option whichever side it is on
  3. Means what it says       takes the thing it asked for or chose
  4. Starts conversations     uses words unprompted, and takes what it asked for

Every sign needs a minimum number of exchanges before it can be ticked. Until
then the honest answer is "not enough data yet".

Signs 3 and 4 cannot be ticked yet. A tick would need a baseline (how often the
animal takes food that was given without being asked for), and the program does
not record one, so taking food alone would pass an animal that eats whatever it
is given.
"""

import json
import math
import sys
from collections import Counter, defaultdict

from scipy.stats import binomtest, fisher_exact

from .words import WORD_BY_KEY

MIN_OFFERS = 10
MIN_CONTROLS = 10
CONTROL_WORDS = ("hello", "calm")  # things you say that are not questions and promise nothing
MIN_CHOICES = 12
MIN_FOLLOWUPS = 8
# Raised from 5: with 5 requests, 4 taken (80%) happens by chance about 1 time in 5 for an animal that
# takes food half the time (P = 6/32), so 5 is too few to read anything from.
MIN_INITIATED = 10
ALPHA = 0.05
TOOK_RATE = 0.8

CANNOT_TICK_TAKES = ("It cannot be ticked yet. Many animals take food whenever it is offered, and the program "
                     "does not yet record food given without being asked, so there is nothing to compare with.")


def load(paths) -> list:
    """Read the rows of one or more conversation logs.

    A line that cannot be read (for example one cut short when a session was killed) is skipped
    with a warning that says how many lines were skipped, so one bad line cannot stop the report."""
    rows = []
    for p in paths:
        bad = []
        with open(p) as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = None
                if isinstance(row, dict) and "type" in row:
                    rows.append(row)
                else:
                    bad.append(number)
        if bad:
            print(f"Warning: skipped {len(bad)} line(s) of {p} that could not be read "
                  f"(line {', '.join(str(n) for n in bad[:10])}{'...' if len(bad) > 10 else ''}). "
                  "The report uses the rest.", file=sys.stderr)
    return rows


def _label(key) -> str:
    return WORD_BY_KEY[key].label if key in WORD_BY_KEY else str(key)


def _as_visits(rows) -> list:
    """Logs written before a visit had its own row stored each visit as an unprompted "hello". In a watch or
    stations session every unprompted row was a visit (those animals cannot press a word), so it is read as one."""
    kind, out = None, []
    for r in rows:
        if r.get("type") == "session":
            kind = r.get("answer")
        if r.get("type") == "initiated" and kind in ("watch", "stations"):
            r = {**r, "type": "came", "word": None}
        out.append(r)
    return out


def _times(n: int) -> str:
    return f"{n} time" if n == 1 else f"{n} times"


def baseline_probability(rows, window_s: float) -> tuple:
    """Chance that the animal shows up / presses within a window when nobody asked.

    Estimated from quiet listening periods. Returns (probability, seconds_listened)."""
    idle = [r for r in rows if r["type"] == "idle"]
    seconds = sum(r["seconds"] for r in idle)
    events = sum(r["events"] for r in idle)
    if seconds <= 0:
        return None, 0.0
    # Add one imaginary event so a silent baseline never reads as "impossible by chance".
    rate = (events + 1) / seconds
    return 1 - math.exp(-rate * window_s), seconds


def _follow_through(took: int, n: int, minimum: int) -> str:
    """'no' if it takes what it asks for clearly less often than 80% of the time (not just a little
    short by bad luck), otherwise 'more'. Never 'yes' yet: a 'yes' needs a baseline, meaning how often
    it takes food that was given without being asked for, and the program does not record one. Without
    it, an animal that takes whatever it is given would pass."""
    if n < minimum or took / n >= TOOK_RATE:
        return "more"
    return "no" if binomtest(took, n, TOOK_RATE, alternative="less").pvalue < ALPHA else "more"


def _position(took: int, n: int) -> str:
    """Where a take rate sits against the 80% bar, in plain words. 'Close' only when it really is."""
    rate = took / n
    if rate >= TOOK_RATE:
        return f"That is over {TOOK_RATE:.0%} ({took} of {n})"
    if rate >= 0.7:
        return f"That is close to {TOOK_RATE:.0%} but not over it ({took} of {n})"
    return f"That is under {TOOK_RATE:.0%} ({took} of {n})"


def analyse(rows) -> dict:
    rows = _as_visits(rows)
    by_id = {r["id"]: r for r in rows if "id" in r}
    answers = {r["q"]: r for r in rows if r["type"] == "answer"}

    # Rounds where the person could not tell what the animal did are left out everywhere.
    void = {r["q"] for r in rows if r["type"] == "void"}
    rows = [r for r in rows if r.get("id") not in void and r["type"] != "void"]

    # --- sign 1: says yes to offers more often than it does anything after a plain greeting
    offers = [r for r in rows if r["type"] == "offer"]
    # On a board only the YES tile is a yes. Pressing the offered word's own tile is not counted: an animal
    # that just echoes the word it hears would pass otherwise. (Logs from before this rule store that press
    # as a yes and cannot be corrected.) Watch and stations answers have no "pressed" tile, so they count as before.
    accepted = [o for o in offers if answers.get(o["id"], {}).get("word") == "yes"
                and answers[o["id"]].get("pressed") in (None, "yes")]
    controls = [r for r in rows if r["type"] == "say" and r.get("window_s") and r.get("word") in CONTROL_WORDS]
    replied = {r["q"] for r in rows if r["type"] == "reply"}
    hits = sum(1 for c in controls if c["id"] in replied)
    window = sorted(o["window_s"] for o in offers)[len(offers) // 2] if offers else 0
    p0, idle_seconds = baseline_probability(rows, window) if offers else (None, 0.0)
    session = next((r for r in rows if r["type"] == "session"), {})
    # A board without a YES tile cannot tell a yes from pressing the offered word, so sign 1 cannot be shown.
    no_yes_tile = session.get("answer") == "board" and "yes" not in session.get("words", ["yes"])
    sign1 = {"asked": len(offers), "accepted": len(accepted), "controls": len(controls), "control_hits": hits,
             "baseline": p0, "idle_seconds": idle_seconds, "p": None, "state": "more", "no_yes_tile": no_yes_tile}
    if len(offers) >= MIN_OFFERS and len(controls) >= MIN_CONTROLS and not no_yes_tile:
        table = [[len(accepted), len(offers) - len(accepted)], [hits, len(controls) - hits]]
        sign1["p"] = float(fisher_exact(table, alternative="greater").pvalue)
        sign1["state"] = "yes" if sign1["p"] < ALPHA else "no"

    # --- sign 2: chooses the same option whichever side it is on
    pairs = defaultdict(list)
    for r in rows:
        if r["type"] == "choice" and r["id"] in answers:
            a = answers[r["id"]]
            if a.get("word") in r["options"]:
                pairs[tuple(sorted(r["options"]))].append((a["word"], a.get("side"), r.get("sides")))
    sign2 = {"pairs": [], "state": "more"}
    for options, picks in pairs.items():
        n = len(picks)
        words = Counter(w for w, _, _ in picks)
        sides = Counter(s for _, s, _ in picks if s)
        top, top_n = words.most_common(1)[0]
        # Was the favourite option actually offered on both sides?
        top_sides = Counter(side for _, _, layout in picks if layout for side, w in layout.items() if w == top)
        swapped = bool(top_sides) and min(top_sides.get("left", 0), top_sides.get("right", 0)) >= 0.25 * n
        entry = {"options": options, "n": n, "favourite": top, "favourite_n": top_n,
                 "left": sides.get("left", 0), "right": sides.get("right", 0),
                 "has_sides": bool(sides), "swapped": swapped, "verdict": "more"}
        if n >= MIN_CHOICES:
            p_word = binomtest(top_n, n, 0.5).pvalue
            p_side = binomtest(sides.get("left", 0), sum(sides.values()), 0.5).pvalue if sides else 1.0
            entry["p_word"], entry["p_side"] = p_word, p_side
            if p_word < ALPHA and swapped:
                entry["verdict"] = "prefers"
            elif p_word < ALPHA:
                # It picks one option, but that option was (almost) always in the same place,
                # so "it wants that" and "it likes that spot" cannot be told apart.
                entry["verdict"] = "not_swapped"
            elif p_side < ALPHA:
                entry["verdict"] = "side_habit"
            else:
                entry["verdict"] = "no_pattern"
        sign2["pairs"].append(entry)
    verdicts = [e["verdict"] for e in sign2["pairs"]]
    if "prefers" in verdicts:
        sign2["state"] = "yes"
    elif verdicts and all(v == "side_habit" for v in verdicts):
        # Only a clear side habit is a clear "no". "No pattern" just means not significant yet.
        sign2["state"] = "no"

    # --- sign 3: takes what it asked for or chose
    follow = [r for r in rows if r["type"] == "followup" and r.get("took") is not None]
    took = sum(1 for r in follow if r["took"])
    sign3 = {"n": len(follow), "took": took, "state": _follow_through(took, len(follow), MIN_FOLLOWUPS)}

    # --- sign 4: starts exchanges itself, and takes what it asked for
    # A word is only what the animal pressed or sounded. A visit ("came") is not a word and is not counted as one,
    # and a follow-up that came after a visit is not a request it made, so visits are left out of sign 4 entirely.
    initiated = [r for r in rows if r["type"] == "initiated"]
    init_ids = {r["id"] for r in initiated}
    visits = sum(1 for r in rows if r["type"] == "came")
    # A follow-up counts here if the animal started that exchange, even when the
    # thing it took was chosen a step later ("came over" -> "which one?" -> took it).
    init_follow = [r for r in follow if r.get("ref") in init_ids or r.get("thread") in init_ids]
    init_took = sum(1 for r in init_follow if r["took"])
    # A request you turned down ("No. Not now.") gets no follow-up, so it is counted separately and shown
    # beside the take rate. It is not in the take rate, because the rate only covers requests you granted.
    refused = {r["thread"] for r in rows
               if r["type"] == "say" and r.get("word") == "no" and r.get("thread") in init_ids}
    sign4 = {"n": len(initiated), "words": Counter(r["word"] for r in initiated), "visits": visits,
             "followed": len(init_follow), "took": init_took, "refused": len(refused),
             "state": _follow_through(init_took, len(init_follow), MIN_INITIATED)}

    signs = {"reacts": sign1, "chooses": sign2, "means_it": sign3, "initiates": sign4}
    return {"signs": signs, "score": sum(1 for s in signs.values() if s["state"] == "yes"),
            "exchanges": sum(1 for r in rows if r["type"] in ("answer", "initiated", "reply")),
            "human_turns": sum(1 for r in rows if r["type"] in ("say", "offer", "choice")),
            "by_id": len(by_id)}


_MARK = {"yes": "[yes]", "no": "[no] ", "more": "[ ? ]"}


def report(rows, name: str = "the animal") -> str:
    if not rows:
        return "No conversation has been logged yet. Run `converse` first."
    kinds = {bool(r.get("simulated")) for r in rows if r["type"] == "session"}
    if len(kinds) == 2:  # a demo (stand-in) session and a real one in the same log: never scored together
        return ("This log mixes simulated sessions (a computer stand-in) with real ones, so no score is given. "
                "Check the real sessions on their own, from their own folder.")
    a = analyse(rows)
    s = a["signs"]
    out = [f"Conversation evidence for {name}",
           f"{a['human_turns']} things said or asked by you, {a['exchanges']} words or answers from {name}.", ""]
    if any(r["type"] == "session" and r.get("simulated") for r in rows):
        out.insert(1, "NOTE: this log includes a SIMULATED animal (a computer stand-in), not a real one.")

    r = s["reacts"]
    out.append(f"{_MARK[r['state']]} 1. Answers your questions")
    if r["asked"] == 0:
        out.append("        You have not offered anything yet (Ask > Do you want ...?).")
    else:
        if r["no_yes_tile"]:
            out.append("        This board has no YES tile, so a yes cannot be told apart from pressing the offered "
                       "word. Add yes to --words to test this sign.")
        else:
            out.append(f"        Said yes to {r['accepted']} of {r['asked']} offers.")
        if r["controls"]:
            out.append(f"        After a plain greeting (no question), it did something {r['control_hits']} of "
                       f"{r['controls']} times.")
        if r["asked"] < MIN_OFFERS:
            out.append(f"        Needs at least {MIN_OFFERS} offers.")
        if r["controls"] < MIN_CONTROLS:
            out.append(f"        Needs at least {MIN_CONTROLS} plain greetings to compare against "
                       "(Say something > Hello).")
        if r["state"] == "yes":
            out.append("        So it says yes to your offers more often than it reacts to a plain greeting.")
            out.append("        That does not yet rule out a reaction to the sound of the offered word itself.")
        elif r["state"] == "no":
            out.append("        That is not clearly different. It may be reacting to any sound, or not answering yet.")

    c = s["chooses"]
    out.append(f"{_MARK[c['state']]} 2. Chooses on purpose")
    if not c["pairs"]:
        out.append("        You have not asked a 'which one?' question yet.")
    for e in c["pairs"]:
        x, y = (_label(o).lower() for o in e["options"])
        out.append(f"        {x} or {y}: chose {_label(e['favourite']).lower()} {e['favourite_n']} of {e['n']} times"
                   + (f" (left side {e['left']}, right side {e['right']})." if e["has_sides"] else "."))
        v = e["verdict"]
        if v == "more":
            out.append(f"        Needs at least {MIN_CHOICES} answers to this question.")
        elif v == "prefers":
            out.append("        A real preference: it picks the option, not the side.")
        elif v == "side_habit":
            out.append("        It mostly goes to the same side whatever is there. That is a habit, not an answer.")
        elif v == "not_swapped":
            out.append("        But that option was nearly always in the same place, so this could be a habit for "
                       "that spot.")
            out.append("        Swap the two (use --swap-tiles on a touch screen, or move the buttons and list them "
                       "in the new order with --words) and see if the choice follows the word.")
        else:  # no_pattern: not significant yet. That is not the same as "no preference".
            out.append("        Not yet enough to tell: it has not clearly picked one option over the other.")
            out.append("        Keep asking.")

    m = s["means_it"]
    out.append(f"{_MARK[m['state']]} 3. Means what it says")
    if m["n"] == 0:
        out.append("        No follow-ups recorded yet (after it asks or chooses, give the thing and record if it took it).")
    else:
        out.append(f"        Took what it asked for or chose {m['took']} of {m['n']} times.")
        if m["n"] < MIN_FOLLOWUPS:
            out.append(f"        Needs at least {MIN_FOLLOWUPS} follow-ups.")
        elif m["state"] == "no":
            out.append(f"        That is clearly under {TOOK_RATE:.0%}: it often does not take what it asks for.")
        else:
            out.append(f"        {_position(m['took'], m['n'])}.")
        out.append("        " + CANNOT_TICK_TAKES)

    i = s["initiates"]
    out.append(f"{_MARK[i['state']]} 4. Starts conversations")
    if i["n"] == 0:
        out.append(f"        {name} has not used a word unprompted yet.")
    else:
        words = ", ".join(f"{_label(w)} x{n}" for w, n in i["words"].most_common())
        out.append(f"        Used a word on its own {i['n']} times ({words}).")
        if i["followed"]:
            out.append(f"        Took what it asked for {i['took']} of {i['followed']} times.")
        if i["refused"]:
            out.append(f"        You turned down {i['refused']} of its requests. The count above leaves those out.")
        if i["followed"] < MIN_INITIATED:
            out.append(f"        Needs at least {MIN_INITIATED} unprompted requests with follow-ups.")
        elif i["state"] == "no":
            out.append("        It often ignores what it 'asked' for, so these look like accidental presses.")
        else:
            out.append(f"        {_position(i['took'], i['followed'])}.")
            out.append("        It cannot be ticked yet, for the same reason as sign 3.")
    if i["visits"]:
        out.append(f"        {name} came over on its own {_times(i['visits'])}. A visit is not a word, "
                   "so it is left out of the count above.")

    out.append("")
    out.append(f"Signs of real two-way conversation so far: {a['score']} of 4.")
    if a["score"] == 0:
        out.append("Nothing is shown yet. That is normal at the start: this takes weeks of short daily sessions.")
    elif a["score"] < 4:
        out.append("Some signs are there, but not all four. Signs 3 and 4 cannot be ticked yet (see the README), "
                   "so all four is not possible for now. Keep sessions short and regular, and check again.")
    else:  # not reachable until signs 3 and 4 have a baseline; kept so the wording is honest if they do
        out.append(f"All four signs are ticked on this log. That is not proof that the words mean anything to "
                   f"{name}. It only means these four checks passed.")
    return "\n".join(out)
