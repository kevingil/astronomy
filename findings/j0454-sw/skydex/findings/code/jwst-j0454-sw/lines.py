"""Fixed-z, spatially weighted re-extraction from the archival J0454 cube."""

import numpy as np
from scipy.stats import median_abs_deviation as mad
from scipy.special import ndtr
from astropy.io import fits
from astropy.wcs import WCS
from archive import save

cube = np.load("J0454.npz")
wave = cube["v"] * 1e4
w = WCS(fits.Header.fromstring(cube["h"].item())).celestial
omega = abs(np.linalg.det(w.pixel_scale_matrix)) * (np.pi / 180) ** 2
z = 6.33306392
transitions = {
    "NeIII3969": 3968.59,
    "Hd": 4102.89,
    "Hg": 4341.68,
    "OIII4364": 4364.44,
    "HeII": 4687.02,
    "Hb": 4862.68,
    "OIII4960": 4960.295,
    "OIII5008": 5008.24,
    "HeI": 5877.25,
    "FeVII": 6088.65,
    "OI": 6302.05,
    "FeX": 6376.3,
    "NII6550": 6549.86,
    "Ha": 6564.61,
    "NII6585": 6585.27,
    "SII6718": 6718.29,
    "SII6733": 6732.67,
}
y, x = np.indices(cube["a"].shape[1:])
x = x - 27.96344
y = y - 8.62159
r = np.hypot(x, y)
ok = r <= 3.8
im = cube["a"][:, ok].astype(float)
fluxfactor = 10 * omega * np.abs(np.gradient(2.99792458e18 / wave))


def extract(scale):
    out = np.full(len(wave), np.nan)
    for i, row in enumerate(im):
        m = np.isfinite(row)
        if m.sum() < 0.85 * len(row) or not m[r[ok] < 1.7].all():
            continue
        sigma = scale * 0.93 * wave[i] / 36726
        basis = np.c_[
            np.exp(-0.5 * (r[ok] / sigma) ** 2) / (2 * np.pi * sigma**2),
            np.ones(len(row)),
            x[ok],
            y[ok],
        ]
        out[i] = np.linalg.lstsq(basis[m], row[m], rcond=None)[0][0] * fluxfactor[i]
    return out


def estimate(lam, f, width):
    # Fit in a narrow window that excludes the nearest adjacent line center.
    vel = (wave / lam - 1) * 299792.458
    m = abs(vel) < 405
    if m.sum() < 11 or not np.isfinite(f[m]).all():
        return np.nan
    dv = np.median(np.diff(vel[m]))
    p = ndtr((vel[m] + dv / 2) / width) - ndtr((vel[m] - dv / 2) / width)
    return np.linalg.lstsq(np.c_[p, np.ones(len(p)), vel[m] / 400], f[m], rcond=None)[
        0
    ][0]


def offsets(lam):
    for j in range(-185, 186, 5):
        l = lam + j * 6.65
        if (
            min(abs(299792.458 * (l / (v * (1 + z)) - 1)) for v in transitions.values())
            > 655
        ):
            yield l


rows = []
controls = []
for scale, dv in [(1, 51), (0.8, 51), (1.2, 51), (1, 72)]:
    f = extract(scale)
    if scale == 1 and dv == 51:
        np.savetxt(
            "extracted.csv",
            np.c_[wave, f],
            delimiter=",",
            header="vacuum_A,flux_per_channel_1e-18",
            comments="",
        )
    for key, rest in transitions.items():
        lam = rest * (1 + z)
        flux = estimate(lam, f, dv)
        vals = []
        for l in offsets(lam):
            v = estimate(l, f, dv)
            if np.isfinite(v):
                vals.append(v)
                controls.append(
                    dict(line=key, scale=scale, sigma=dv, observed=l, flux=v)
                )
        if len(vals) < 10:
            continue
        med = np.median(vals)
        err = mad(vals, scale="normal")
        rows.append(
            dict(
                line=key,
                scale=scale,
                sigma=dv,
                observed=lam,
                flux=flux,
                n=len(vals),
                median=med,
                scatter=err,
                contrast=(flux - med) / err,
                above=int((np.array(vals) >= flux).sum()),
            )
        )
save("lines", rows)
save("spectral_controls", controls)
