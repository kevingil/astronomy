"""Verify the frozen signed samples, receipts and the two submitted-format packages."""

import csv, hashlib, subprocess, sys
from collections import Counter
from pathlib import Path
import yaml

root = Path(__file__).resolve().parent


def read(file):
    with open(file) as f:
        return list(csv.DictReader(f))


def run(folder, *args):
    subprocess.run([sys.executable, *args], cwd=root / folder, check=True)


for field, expected in {
    "core": (136, 140, 36, 17),
    "ne": (178, 259, 117, 14),
    "act": (120, 126, 8, 17),
}.items():

    def table(name):
        return read(root / "muse" / f"{field}-{name}.csv")

    inputs = table("inputs")
    assert all(not t["error"] and len(t["science_sha"]) == 64 for t in inputs)
    assert (
        len(inputs)
        == len({t["science_sha"] for t in inputs})
        == (30 if field == "act" else 24)
    )
    rows = table("tests")
    assert (
        len(rows)
        == len(table("trials"))
        == sum(int(t["total"]) for t in table("coverage"))
    )
    assert [int(r["id"]) for r in rows] == list(range(len(rows)))
    counts = tuple(
        sum(r["sign"] == sign and (not rep or r["repeat"] == "1") for r in rows)
        for rep in [False, True]
        for sign in ["1", "-1"]
    )
    assert counts == expected
    for r in rows:
        ok = min(float(r["early"]), float(r["late"])) >= 4 and all(
            float(x) > 0 for x in r["individual"].split()
        )
        assert int(r["repeat"]) == int(ok)
    print(field, counts)
for folder in ["alma", "webb"]:
    run(folder, "verify.py")
run("model", "test.py")
run("inversion", "verify.py")
run("decision", "verify.py")
for key, field in [("spt0411-inner", "core"), ("act0414-200", "act")]:
    package = root.parents[1] / "findings" / key / "skydex"
    page = package / "findings" / f"muse-{key}.md"
    m = yaml.safe_load(page.read_text().split("---", 2)[1])
    assert m["claim_type"] == "candidate" and m["reported_to"] == "not yet"
    files = {entry["path"] for entry in m["reproduce"]["files"]}
    files.update(m["images"][kind] for kind in ["cutout", "figure"])
    actual = {
        str(p.relative_to(package))
        for p in package.rglob("*")
        if p.is_file() and p != page and "__pycache__" not in p.parts
    }
    assert actual == files, actual ^ files
    d = package / "findings" / "code" / m["id"]
    assert (d / "selection.csv").read_bytes() == (
        root / "muse" / f"{field}-tests.csv"
    ).read_bytes()
    receipt = "decision" if key == "spt0411-inner" else "prior"
    for path in [*files, str(page.relative_to(package))]:
        data = (package / path).read_bytes()
        assert (
            hashlib.sha256(data).hexdigest()[:16]
            in (root / receipt / "checker.md").read_text()
        ), path
    run(d, "verify.py")
print("Signed counts, package hashes and both spectrum checks passed")
