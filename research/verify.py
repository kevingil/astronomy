"""Check the research handoff locally using only the standard library."""

import csv
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent


def read(f):
    with (root / f).open() as h:
        return list(csv.DictReader(h))


if __name__ == "__main__":
    before = (root / "REGISTER.md").read_bytes()
    subprocess.run([sys.executable, str(root / "build.py")], check=True)
    assert (root / "REGISTER.md").read_bytes() == before, (
        "Updated REGISTER.md. Review and include it with cases.csv."
    )
    for f in root.rglob("*.csv"):
        with f.open() as h:
            rows = csv.reader(h)
            header = next(rows)
            assert all(len(row) == len(header) for row in rows), f
    for p in root.rglob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            path = target.split("#")[0]
            if path and not path.startswith(("http://", "https://")):
                assert (p.parent / path).exists(), (p, path)
    entries = read("surveys/next/skydex.csv")
    active = [r for r in entries if r["state"] == "included"]
    assert len(entries) == 1255 and len(active) == 1245
    for key, n in [("body_muse", 110), ("body_alma", 22), ("body_planetary_nebula", 8)]:
        assert sum(int(t[key]) for t in active) == n, key
    muse = read("surveys/next/muse.csv")
    raw = [k for t in muse for k in t["raw"].split()]
    assert len(muse) == 16 and len(raw) == len(set(raw)) == 33
    assert all(not t["error"] and float(t["valid_fraction"]) == 1 for t in muse)
    assert len({t["member_ous_uid"] for t in read("surveys/next/alma.csv")}) == 2
    for k, n in [("UDS16442", (32, 49, 2)), ("UDS28473", (53, 54, 6))]:
        c = Counter(t["instrument_name"] for t in read("surveys/next/" + k + ".csv"))
        assert (c["NIRCAM/IMAGE"], c["NIRSPEC/MSA"], c["MIRI/IMAGE"]) == n, k
    cleaned = read("f02-003/cleaned.csv")
    assert len(cleaned) == 10 and sum(int(t["on"]) for t in cleaned) == 76
    assert len(read("surveys/redshifts/5201/inputs.csv")) == 7
    print(
        "Research links, CSV tables, exposure identities and December 2026 summary counts passed"
    )
