"""Live catalog repeat. A failed query is unresolved. Run separately from event analysis."""

from pathlib import Path
import json, csv, hashlib
import requests, pyvo
from astropy.coordinates import SkyCoord
from astropy.table import Table

p = SkyCoord(350.33897288, 11.90414128, unit="deg")


def nearest(t):
    if not len(t):
        return "empty query"
    d = SkyCoord(t["ra"], t["dec"], unit="deg").separation(p).arcsec
    return (len(t), str(t[d.argmin()][0]), float(min(d)))


def live():
    for q in json.loads(Path(__file__).with_name("queries.json").read_text()):
        result = pyvo.dal.TAPService(q["service"]).run_sync(q["adql"], maxrec=100000)
        if result.status[0] != "OK" or len(result) >= 100000:
            raise RuntimeError("incomplete query")
        print(
            q["adql"].split("FROM")[1].split()[0],
            nearest(result.to_table()),
            flush=True,
        )
    for tab, c in [
        (
            "mean",
            "[objID,raMean,decMean,nDetections,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag]",
        ),
        ("stack", "[objID,raStack,decStack]"),
    ]:
        response = requests.get(
            "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/" + tab + ".csv",
            params={"ra": 350.338973, "dec": 11.90414, "radius": 0.005, "columns": c},
            timeout=60,
        )
        response.raise_for_status()
        t = Table.read(response.text, format="ascii.csv")
        t.rename_columns(t.colnames[1:3], ["ra", "dec"])
        print(tab, nearest(t))


def swift():
    path = Path("LSXPS_Sources.csv")
    if not path.exists():
        with requests.get(
            "https://www.swift.ac.uk/LSXPS/DBDumps/LSXPS_Sources.csv",
            stream=True,
            timeout=180,
        ) as r:
            r.raise_for_status()
            with path.open("xb") as h:
                for block in r.iter_content(1 << 20):
                    h.write(block)
    with path.open("rb") as h:
        digest = hashlib.file_digest(h, "sha256").hexdigest()
        print(
            "Swift snapshot",
            digest,
            "same as original",
            digest
            == "d876d6c566dd7f9be9bc49f6020033509dbb813dd7930790c8967a8b46cf29d9",
        )
    with path.open() as f:
        t = csv.reader(f)
        assert next(t)[1:4] == ["IAUName", "RA", "Decl"]
        rows = [
            (r[1], float(r[2]), float(r[3]))
            for r in t
            if 350.24 < float(r[2]) < 350.45 and 11.81 < float(r[3]) < 12
        ]
    print("Swift", nearest(Table(rows=rows, names=["id", "ra", "dec"])))


if __name__ == "__main__":
    swift()
    live()
