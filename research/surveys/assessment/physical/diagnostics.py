"""Summaries and sensitivity limits. Run after the individual analyses."""

import csv, numpy as np
from pathlib import Path
from astropy.io import fits
from act import save
import os


def rows(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


# Is a compact copy at the predicted spectrum observable on BOTH nights?
obs = {(row["site"], row["band"], row["product"]): row for row in rows("act_images")}
tests = []
for site in rows("act_geometry")[4:]:
    result = dict(name=site["name"], ratio=float(site["ratio"]))
    key = site["name"]
    for band in ["O3", "weak"]:
        nights = []
        limit = []
        replayed = []
        for group in ["0", "1234"]:
            block = [j for j in group if (key, band, j) in obs]
            target = np.array([float(obs["gas", band, j]["amplitude"]) for j in block])
            amp = np.array([float(obs[key, band, j]["amplitude"]) for j in block])
            sc = np.array([float(obs[key, band, j]["scatter"]) for j in block])
            assert len(block) > 0 and (target > 0).all()
            nights.append(np.median(amp / sc))
            limit.append(np.median(3 * sc / target))
            replayed.append(np.median((amp + target * result["ratio"]) / sc))
        result.update(
            {
                band + "_early": nights[0],
                band + "_late": nights[1],
                band + "_minimum_scale": max(limit),
                band + "_would_detect": int(min(replayed) > 3),
            }
        )
    result["products"] = sum((key, "O3", j) in obs for j in "01234")
    tests.append(result)
save("act_limits", tests)
for k in ["O3", "weak"]:
    print(
        k,
        "max lower contrast",
        max(min(row[k + "_early"], row[k + "_late"]) for row in tests),
        "would detect",
        sum(row[k + "_would_detect"] for row in tests),
    )
print(
    "both predicted",
    sum(row["O3_would_detect"] * row["weak_would_detect"] for row in tests),
)
# Estimate differential instrument and beam-smearing effects. Widths may be unresolved.
peaks = rows("../../spt0411-inner/skydex/findings/code/muse-spt0411-inner/peaks")
out = []
for rec in rows("resolution"):
    if rec["sky_A"] != "6300.3" or rec["radius"] != "3.5":
        continue
    j = int(rec["night"])
    seeing = fits.getheader(Path(os.environ["INNER"]) / f"{j}-O2.fits")[
        "ESO TEL IA FWHM"
    ]
    for side, region in [("a", "inner"), ("b", "outer")]:
        for sample in ["all", "first", "last"]:
            peak = next(
                r for r in peaks if r["sample"] == sample and r["region"] == region
            )
            grad = np.hypot(float(peak["dv_dwest"]), float(peak["dv_dnorth"]))
            beam = grad * np.hypot(seeing / 2.35482, 0.32)
            var = float(rec["corrected_var_" + side]) * (299792.458 / 7163.6) ** 2
            out.append(
                dict(
                    night=j,
                    region=region,
                    gradient_from=sample,
                    grad_kms_arcsec=grad,
                    seeing=seeing,
                    after_sky_kms=np.sqrt(max(0, var)),
                    beam_kms=beam,
                    residual_variance=var - beam**2,
                )
            )
save("broadening", out)
for region in ["inner", "outer"]:
    sub = [t for t in out if t["region"] == region]
    print(
        region,
        [
            (k, np.round([min(t[k] for t in sub), max(t[k] for t in sub)], 1))
            for k in ["after_sky_kms", "beam_kms", "residual_variance"]
        ],
    )
