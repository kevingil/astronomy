"""Build the GitHub-readable research register from cases.csv with standard Python."""

import csv
from collections import Counter
from datetime import date
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


statuses = {
    "Reopen": "A specific follow-up could resolve the ambiguity.",
    "Watch": "Wait for a relevant data release.",
    "Hold": "Evidence is incomplete or a competing explanation remains.",
    "Gas only": "Line emission is supported. A separate object is unproven.",
    "Known": "Cataloged object or published association. Some measurements might merit further work.",
    "Control": "Comparison experiment.",
    "Rejected": "The proposed interpretation failed a check.",
}


def clean(s):
    return s.replace("|", "&#124;").replace("\n", " ")


def link(t):
    k = t["id"]
    if k == "SPT J0411 A and B identity":
        return "ab/inversion/"
    if "ab" in t["reports"].split():
        return "ab/alma/" if t["track"] == "Millimeter" else "ab/muse/"
    if k == "J0148 peak 8":
        return "peak-8/"
    if k == "F02-003":
        return "f02-003/"
    if k.startswith(("J0148 field", "COOL J0542 foreground", "COOL J0335 foreground")):
        return "redshifts/"
    if t["status"] == "Reopen" and t["track"] == "Distant emitters":
        return "lines/"
    if t["track"] == "X-ray" and (
        k.startswith(("BOSS1244 SW", "AT 2024qfm")) or (k.startswith("F") and "-" in k)
    ):
        return "xray/"
    return ""


cases = read("cases.csv")
refs = {t["code"] for t in read("sources.csv")}
seen = set()
for t in cases:
    if not t["id"] or t["id"] in seen or t["status"] not in statuses:
        raise ValueError(t)
    seen.add(t["id"])
    date.fromisoformat(t["reviewed"])
    if not all(t[x] for x in ["decision", "evidence", "next_test", "track"]):
        raise ValueError(t)
    if set(t["reports"].split()) - refs:
        raise ValueError(t)
counts = Counter(t["status"] for t in cases)
lines = [
    "# Research register",
    "",
    "[Research home](README.md) · [Machine-readable table](cases.csv) · [Report codes](sources.csv) · [Findings](../findings/)",
    "",
    f"{len(cases)} research decisions, including grouped searches. Positions are ICRS in degrees unless marked as offsets. A dash indicates an unavailable or inapplicable value. Redshifts can refer to gas, a catalog object or a tested hypothesis. Read the decision before using them.",
    "",
    " / ".join(
        f"[{k} ({counts[k]})](#{k.lower().replace(' ', '-')})" for k in statuses
    ),
]
for status, definition in statuses.items():
    lines.extend(
        [
            "",
            f"## {status}",
            "",
            definition,
            "",
            "| Case | Evidence | Why it stopped | Next test |",
            "|---|---|---|---|",
        ]
    )
    for t in cases:
        if t["status"] != status:
            continue
        name = clean(t["id"])
        if link(t):
            name = f"[{name}]({link(t)})"
        key = (
            f"**{name}**<br>{clean(t['track'])}<br>{clean(t['position']) or '—'}<br>z = {t['z']}"
            if t["z"]
            else f"**{name}**<br>{clean(t['track'])}<br>{clean(t['position']) or '—'}"
        )
        lines.append(
            "| "
            + " | ".join(
                [key] + [clean(t[x]) for x in ["evidence", "decision", "next_test"]]
            )
            + " |"
        )
(root / "REGISTER.md").write_text("\n".join(lines) + "\n")
print(len(seen), dict(counts))
