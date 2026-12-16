"""Check the OGIP products and cache linear response operators."""

import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

here = Path.cwd()
ids = [28066, 28067, 28068, 28069, 28070, 30474, 30584, 28071]
summary = []
counts = []
background = []
response = []
throughput = []
scales = []
for n in ids:
    p = Path(str(n)) / "repro"
    x, y, u, v, chip = np.loadtxt(p / "coords.txt")
    evt, h = fits.getdata(p / f"acisf{n}_repro_evt2.fits", 1, header=True)
    assert h["CTI_CORR"] and h["TGAINCOR"] and h["ASCDSVER"].startswith("CIAO")

    def radii(d):
        return np.hypot(d["x"].astype(float) - x, d["y"].astype(float) - y) * 0.492

    r = radii(evt)
    rc = np.hypot(evt["x"].astype(float) - u, evt["y"].astype(float) - v) * 0.492

    def hist(d, mask):
        return np.bincount(d["pi"][mask], minlength=1025)[35:480]

    visit = [hist(evt, a) for a in (r <= 2, r <= 3, rc <= 2)]
    off = hist(evt, (r > 6) & (r <= 15))
    pha, sh = fits.getdata(p / "src.pi", "SPECTRUM", header=True)
    bkg, bh = fits.getdata(p / "src_bkg.pi", "SPECTRUM", header=True)
    assert np.array_equal(pha["COUNTS"][34:479], visit[0])
    assert np.array_equal(bkg["COUNTS"][34:479], off)
    assert abs(sh["BACKSCAL"] / bh["BACKSCAL"] - 4 / 189) < 1e-6
    assert np.all(evt["ccd_id"][r <= 3] == chip)
    exposure = sh["EXPOSURE"]
    counts.append(visit)
    background.append(off)
    item = dict(
        obsid=n,
        date=h["DATE-OBS"][:10],
        chip=int(chip),
        seconds=round(exposure, 3),
        on=int(sum(visit[0])),
        off=int(sum(off)),
        wide=int(sum(visit[1])),
        centered=int(sum(visit[2])),
        gain=h["TGAINFIL"],
    )
    orig = fits.getdata(next((p.parent / "primary").glob("*evt2*")), 1)
    for label, d in [("original", orig), ("reprocessed", evt)]:
        good = (
            (d["energy"] >= 500)
            & (d["energy"] <= 7000)
            & np.isin(d["grade"], [0, 2, 3, 4, 6])
        )
        item[label] = int(sum(good & (radii(d) <= 2)))
    if n in (28070, 30584, 28071):
        alt = fits.getdata(next((p.parent / "unfiltered").glob("*evt2*")), 1)
        item["vf_off"] = int(sum(hist(alt, radii(alt) <= 2)))
    arf = fits.getdata(p / "src.arf")
    with fits.open(p / "src.rmf") as f:
        m = f["MATRIX"].data
        assert np.allclose(m["ENERG_LO"], arf["ENERG_LO"])
        eb = f["EBOUNDS"].data
        assert np.array_equal(eb["CHANNEL"], np.arange(1, 1025))
        channels = ((eb["E_MIN"] + eb["E_MAX"]) / 2)[34:479]
        R = np.zeros((len(m), 1024))
        for i, row in enumerate(m):
            k = 0
            for a, length in zip(
                row["F_CHAN"][: row["N_GRP"]], row["N_CHAN"][: row["N_GRP"]]
            ):
                R[i, a - 1 : a - 1 + length] = row["MATRIX"][k : k + length]
                k += length
        assert np.all(R >= 0) and R.sum(axis=1).max() < 1.01
    response.append(R[:, 34:479])
    E = (arf["ENERG_LO"].astype(float) + arf["ENERG_HI"]) / 2
    dE = arf["ENERG_HI"] - arf["ENERG_LO"]
    areas = []
    for choice in ("fixed", "wide", "centered"):
        corr = fits.getdata(p / (choice + ".arf"))
        assert np.allclose(corr["SPECRESP"], arf["SPECRESP"] * corr["PSF_FRAC"])
        areas.append(corr["SPECRESP"].astype(float) * exposure * dE)
        if choice == "fixed":
            frac = corr["PSF_FRAC"]
    throughput.append(areas)
    # Include map gradients only in ON/OFF scaling. Source ARF already contains exposure losses.
    for en in [1.5, 4.0]:
        im, mh = fits.getdata(p / f"exp{en}.fits", header=True)
        w = WCS(mh).celestial
        i, j = w.all_world2pix([[350.3388696281124, 11.904224313627221]], 0)[0]
        jj, ii = np.indices(im.shape)
        rad = np.hypot(ii - i, jj - j) * abs(mh["CDELT1"]) * 3600
        assert rad.min() < 0.1 and im.min() >= 0
        mean = im[rad <= 2].mean()
        ratio = mean / im[(rad > 6) & (rad <= 15)].mean()
        if en == 1.5:
            scales.append(ratio * 4 / 189)
        area = np.interp(en, E, arf["SPECRESP"])
        item.update(
            {
                f"arf{en}": round(area, 2),
                f"psf{en}": round(np.interp(en, E, frac), 4),
                f"map_area{en}": round(float(mean / exposure), 2),
                f"on_off_ratio{en}": round(float(ratio), 4),
            }
        )
    summary.append(item)
with open(here / "detector.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=summary[-1].keys())
    writer.writeheader()
    writer.writerows(summary)
np.savez_compressed(
    "operators.npz",
    ids=ids,
    E=E,
    dE=dE,
    channels=channels,
    counts=counts,
    off=background,
    R=response,
    area=throughput,
    alpha=scales,
)
