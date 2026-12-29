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
    "Shelved": "Targeted review finished. New evidence is required before reconsideration.",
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
    if "ten" in t["reports"].split():
        return "surveys/review/ten/"
    if "gas226" in t["reports"].split():
        return "spt-ne/kinematics/"
    if "single379" in t["reports"].split():
        return "spt-ne/isolated/"
    if "framecheck" in t["reports"].split():
        return "spt-ne/perimeter/priority/field/epochs/"
    if "segments" in t["reports"].split():
        return "deblend/segments/"
    if "perimeter" in t["reports"].split():
        return "spt-ne/perimeter/"
    if "jointmuse" in t["reports"].split():
        return "deblend/"
    if "sptstellar" in t["reports"].split():
        return "spt-ne/stellar/"
    if "eso399" in t["reports"].split():
        return "surveys/more-muse/eso399/"
    if "carousel" in t["reports"].split():
        return "surveys/more-muse/des0603/"
    if "erassmuse" in t["reports"].split():
        return "surveys/more-muse/erass/"
    if "sptcarbon" in t["reports"].split():
        return "spt-ne/carbon/"
    if "sptwestb" in t["reports"].split():
        return "surveys/more-muse/spt-west-b/"
    if "sptwest" in t["reports"].split():
        return "surveys/more-muse/spt-west/"
    if "fcc224" in t["reports"].split():
        return "surveys/more-muse/leda/"
    if "sptuv" in t["reports"].split():
        return "spt-ne/uv/"
    if "lrd1muse" in t["reports"].split():
        return "surveys/more-muse/lrd1/"
    if "lrd2muse" in t["reports"].split():
        return "surveys/more-muse/lrd2/"
    if "a370wfss" in t["reports"].split():
        return "surveys/cross-grism/a370/"
    if "hudf7336" in t["reports"].split():
        return "surveys/cross-grism/hudf/"
    if "rebpair" in t["reports"].split():
        return "surveys/cross-grism/rebels/"
    if "wfss" in t["reports"].split():
        return "surveys/cross-grism/smacs/"
    if "blue" in t["reports"].split():
        return "blue/"
    if "jqsw" in t["reports"].split():
        return "surveys/more-muse/j0100/"
    if "north0421" in t["reports"].split():
        return "surveys/more-muse/spt-north/"
    if "south0421" in t["reports"].split():
        return "surveys/more-muse/south/"
    if "udsifu" in t["reports"].split():
        return "surveys/more-muse/uds/"
    if "ifu" in t["reports"].split():
        return "repeat-ifu/"
    if "oxygen" in t["reports"].split():
        return "oxygen/"
    if "gs347" in t["reports"].split():
        return "gs347/"
    if "sptcore" in t["reports"].split():
        return "spt-core/"
    if "act192" in t["reports"].split():
        return "act-dr11/wide/identity/"
    if "actwide" in t["reports"].split():
        return "act-dr11/wide/"
    if "actdr11" in t["reports"].split():
        return "act-dr11/"
    if "sptne" in t["reports"].split():
        return "spt-ne/"
    if k == "SPT J0411 A and B identity":
        return "surveys/ab/decision/"
    if "ab" in t["reports"].split():
        return "surveys/ab/alma/" if t["track"] == "Millimeter" else "surveys/ab/muse/"
    if k == "J0148 peak 8":
        return "peak-8/"
    if k == "F02-003":
        return "f02-003/"
    if k.startswith(("J0148 field", "COOL J0542 foreground", "COOL J0335 foreground")):
        return "surveys/redshifts/"
    if t["status"] == "Reopen" and t["track"] == "Distant emitters":
        return "surveys/lines/"
    if t["track"] == "X-ray" and (
        k.startswith(("BOSS1244 SW", "AT 2024qfm")) or (k.startswith("F") and "-" in k)
    ):
        return "surveys/xray/"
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
