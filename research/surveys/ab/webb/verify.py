"""Offline cross-check of the recorded results. No raw downloads required."""

import csv, math
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent


def read(stem):
    with (base / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def separation(r, s):
    dx = (float(r["ra"]) - float(s["ra"])) * math.cos(math.radians(float(s["dec"])))
    return 3600 * math.hypot(dx, float(r["dec"]) - float(s["dec"]))


assert len(read("catalog")) == 2604
spectra = read("x1d")
assert len(spectra) == 102 and all(
    r["status"] == "ok" and int(r["n_valid"]) > 0 and len(r["sha256"]) == 64
    for r in spectra
)
assert len(read("matches")) == sum(
    len(read("../alma/" + f))
    for f in ["broad", "cubes-peaks", "candidate-peaks", "priors-peaks"]
)
for t in read("predictions"):
    assert (
        abs(float(t["rest_GHz"]) / (1 + float(t["z_spec"])) - float(t["obs_GHz"]))
        < 1e-6
    )
    if t["id"] in ("107193", "120701", "108121"):
        assert t["in_band"] == "False"
broad = [t for t in read("matches") if t["file"] == "broad"]
assert Counter(float(r["score"]) > 0 for r in broad) == {True: 20, False: 20}
matched = [t for t in broad if float(t["PRIMER_sep"]) < 0.2]
assert len(matched) == 2 and all(
    t["PRIMER_id"] == "61783"
    and t["UDS_id"] == "108121"
    and not t["bounds_containing_peak"]
    for t in matched
)
anchor = max(matched, key=lambda r: float(r["score"]))
assert abs(separation(*matched) - 0.054) < 0.001
assert min(separation(t, anchor) for t in spectra) > 6.8
for r in read("apertures"):
    assert float(r["wht"]) > 0 and int(r["ncontrols"]) >= 400
    if r["position"] == "MFS":
        assert separation(r, anchor) < 1e-5
        assert (
            abs(float(r["flux_uJy"]) - {"F200W": 1.074, "F444W": 7.451}[r["band"]])
            < 0.001
        )
u4 = [r for r in read("confirm") if r["target"] == "U4-17519"]
assert len(u4) == 8 and all(float(t["local_snr"]) > 10 for t in u4)
assert any("2.222" in r["row"] and "CO" in r["row"] for r in read("kaoss"))
assert any("2.223" in r["row"] and r["table"] == "A1" for r in read("kaoss"))
assert (
    sum(t["source"] == "4138" and float(t["ratio"]) > 5 for t in read("line-checks"))
    == 4
)
print(
    "Verified catalog, source position, two smoothing scales, Webb and archival radio checks, and literature record."
)
