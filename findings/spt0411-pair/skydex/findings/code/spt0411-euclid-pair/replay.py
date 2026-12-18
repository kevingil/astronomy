"""Optional source checks. Run with --maps, --templates or --block N."""
import argparse
import hashlib
import io
import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from stellar import read, extract, table


def fetch(row):
    response = requests.get(row["url"], timeout=180)
    response.raise_for_status()
    if "pixels_sha256" in row and not response.content.startswith(b"SIMPLE"):
        # Reformat radius at the original precision in degrees. ESA sometimes
        # responds with status 200 and an empty body for an earlier request.
        response = requests.get(row["url"].replace("0.0025", "0.0025000"), timeout=90)
        response.raise_for_status()
    data = response.content
    if not data.startswith(b"SIMPLE"):
        raise ValueError(f"No FITS data for {row.get('product',row.get('url'))}")
    if "sha" in row:
        assert hashlib.sha256(data).hexdigest() == row["sha"]
    return fits.open(io.BytesIO(data))


def segments():
    points = [[float(row[k]) for k in ("ALPHA_J2000", "DELTA_J2000")]
              for row in read("optical.csv")]
    for r in read("segments.csv"):
        with fetch(r) as hd:
            assert hashlib.sha256(hd[0].data.tobytes()).hexdigest() == r["pixels_sha256"]
            xy = WCS(hd[0].header).all_world2pix(points, 0)
            for key, (x, y) in zip(("3648", "3647"), np.rint(xy).astype(int)):
                assert (x, y) == (int(r["x"+key]), int(r["y"+key]))
                assert hd[0].data[y, x] == int(r["label"+key])
    print("Matched 13 Euclid maps")


def templates():
    for i, r in enumerate(read("sources.csv")):
        with fetch(r) as hd:
            assert np.allclose([hd[0].header["COEFF0"], hd[0].header["COEFF1"]],
                               [3.544068, .0001])
            np.testing.assert_allclose(hd[0].data[0], table("templates.csv")[:, i])
    print("Matched both SDSS templates")


def stellar_block(j):
    row = read("compact.csv")[j]
    reg = next(r for r in read("inputs.csv") if int(r["j"]) == j)
    assert int(row["j"]) == j
    with fetch(row) as hd:
        h = hd[0].header
        assert " ".join(h[k] for k in h if k.startswith("PROV")) == reg["raw"]
        a = hd["DATA"].data
        assert hashlib.sha256(a.tobytes()).hexdigest() == row["science"]
        w = WCS(hd["DATA"].header)
        assert w.wcs.ctype[2] == "AWAV"
        sky = WCS(fits.Header.fromstring(w.celestial.to_header().tostring()))
        xy = np.array(sky.all_world2pix(62.814926, -48.315190, 0))
        xy -= [float(reg[k]) for k in ("dx", "dy")]
        wave = w.spectral.pixel_to_world_values(np.arange(len(a))) * 1e10

        def load(index, start):
            assert index == j
            keep = (wave >= start-25) & (wave <= start+250)
            return wave[keep], a[keep].astype("f"), xy

        data = extract(j, load)
    np.testing.assert_allclose(data.T, table(f"block{j}.csv"), rtol=1e-6, atol=1e-5)
    print("Matched stellar block", j)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--templates", action="store_true")
    parser.add_argument("--block", type=int, choices=range(4))
    args = parser.parse_args()
    if args.maps:
        segments()
    if args.templates:
        templates()
    if args.block is not None:
        stellar_block(args.block)
