"""Training progress: is the animal learning what each phrase means?

Reads session.jsonl logs and compares how often the animal reacts after
each phrase with how often it reacts with no phrase at all (the baseline).
"""

import json
from collections import defaultdict


def load(paths) -> list:
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def summarize(rows) -> dict:
    stats = defaultdict(lambda: {"sent": 0, "responded": 0})
    for r in rows:
        if "response" not in r:
            continue
        s = stats[r["said"]]
        s["sent"] += 1
        s["responded"] += r["response"] != "none"
    return dict(stats)


def report(rows, species_name: str) -> str:
    stats = summarize(rows)
    if not stats:
        return "No responses logged yet. Run `talk` with --listen-after to record the animal's reactions."
    base = stats.get("Stop. (Send nothing.)")
    base_rate = base["responded"] / base["sent"] if base and base["sent"] else None
    lines = [f"Training report for {species_name}:"]
    for said, s in stats.items():
        rate = s["responded"] / s["sent"]
        line = f"  \"{said}\": reacted {s['responded']} of {s['sent']} times ({rate:.0%})"
        if base_rate is not None and said != "Stop. (Send nothing.)" and s["sent"] >= 5:
            if rate >= base_rate + 0.3:
                line += ". It is clearly reacting to this signal."
            elif rate > base_rate + 0.1:
                line += ". Some sign of learning. Keep pairing it."
            else:
                line += ". No sign of learning yet."
        lines.append(line)
    if base_rate is None:
        lines.append("  Tip: choose \"Stop.\" sometimes too. It gives a baseline of how often the animal moves anyway.")
    else:
        lines.append(f"  Baseline (no signal sent): reacted {base_rate:.0%} of the time.")
    return "\n".join(lines)
