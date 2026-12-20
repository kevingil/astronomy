"""Audit the retained catalog evidence and the counts used in the decision."""
import csv
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name, delimiter=","):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def main():
    for manifest, key, suffix in [
        ("sources/requests.tsv", "query", ".csv"),
        ("extra/logs.csv", "query", ""),
        ("extra/raw-log.csv", "field", "-raw.csv"),
        ("extra/gaia-log.csv", "target", "-dr3.tsv"),
    ]:
        for r in rows(manifest, "\t" if manifest.endswith(".tsv") else ","):
            if r["status"] != "200" or r[key].startswith("papers"):
                continue
            path = (ROOT / manifest).parent / (r[key] + suffix)
            assert sha256(path.read_bytes()).hexdigest() == r["sha256"], path
    north = rows("extra/north.csv")
    assert len(north) == 4 and all(r["status"] == "200" and
                                   r["pixelsA"] == r["pixelsB"] == "0" for r in north)
    points = rows("data/localize.csv")
    for line, expected in [("O3", 5), ("weak", 4)]:
        wins = 0
        for j in "01234":
            sample = {r["site"]: float(r["contrast"]) for r in points
                      if r["line"] == line and r["product"] == j}
            ring = [v for k, v in sample.items() if k.startswith("ring")]
            assert len(ring) == 12
            wins += sample["knot"] > max(ring)
        assert wins == expected
    profiles = rows("data/profiles.csv")
    assert len(profiles) == 24 and all(float(r["ratio"]) > 1 for r in profiles)
    later = [float(r["ratio"]) for r in profiles if r["aperture"] == "fixed" and r["train"] == "01"]
    assert len(later) == 4 and (round(min(later), 2), round(max(later), 2)) == (2.76, 4.14)
    fits = rows("data/apertures.csv")
    assert len(fits) == 80
    for night in "0123":
        a, b = [[float(r["sigma_A"]) for r in fits
                 if r["region"] == region and r["night"] == night] for region in "AB"]
        assert len(a) == len(b) == 10 and min(b) > max(a)
    print("Catalog hashes, coverage, ACT ring comparisons and SPT profile tests passed.")


if __name__ == "__main__":
    main()
