"""Conditional geometric consistency checks. No inference of a cluster mass posterior."""

from pathlib import Path
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.cosmology import Planck18
from scipy.ndimage import shift
from scipy.optimize import brentq

base = Path(__file__).resolve().parent
import sys

cache = Path(sys.argv[1])


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def save(n, rows):
    with open(Path.cwd() / (n + ".csv"), "w") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


offsets = read(base / "alignment.csv")
bcg = (62.7956728, -48.32760431)
w = WCS(fits.getheader(cache / "0-O2.fits", extname="DATA")).celestial
ox, oy = np.array(w.world_to_pixel_values(*bcg)) - np.array(
    [float(offsets[0][k]) for k in ("dx", "dy")]
)
sy, sx = np.mgrid[55:153, 90:186]
X = (sx - ox) * 0.2
Y = (sy - oy) * 0.2
R = np.hypot(X, Y)
axis = (X + Y) / np.sqrt(2)


def load():
    cubes = []
    for j, r in enumerate(offsets):
        with fits.open(cache / f"{j}-O2.fits") as d:
            v = (
                WCS(d["DATA"].header).spectral.pixel_to_world_values(
                    np.arange(len(d["DATA"].data))
                )
                * 1e10
            )
            band = abs(v - 7163.6) < 35
            data = d["DATA"].data[band, 55:153, 90:186].astype(float)
            q = shift(data, (0, -float(r["y"]), -float(r["x"])), order=1, cval=np.nan)
            cubes.append(q)
    return v[band], np.array(cubes)


def fit(v, a, width=1.5):
    d = v - 7163.6
    side = (abs(d) > 11) & (abs(d) < 31)
    # Least-squares local continuum. Both doublet members fitted at a common velocity.
    cont = np.column_stack([np.ones(len(d)), d])
    q = a.reshape(len(v), -1)
    q -= cont @ np.linalg.pinv(cont[side]) @ q[side]
    ok = abs(d) < 10
    v = v[ok]
    q = q[ok]
    grid = np.arange(-240, 241, 5)
    best = np.full(q.shape[1], np.inf)
    vel = best.copy()
    ratio = best.copy()
    flux = best.copy()
    for dv in grid:
        c = np.array([3727.092, 3729.875]) * 1.92185 / 1.0002756 * (1 + dv / 299792.458)
        M = np.exp(-0.5 * ((v[:, None] - c) / width) ** 2)
        coef = np.linalg.pinv(M) @ q
        t = np.clip(coef[1] / np.maximum(coef[0], 1e-12), 0.55, 1.5)
        h = M[:, 0, None] + M[:, 1, None] * t
        scale = np.maximum(0, (q * h).sum(axis=0) / (h * h).sum(axis=0))
        err = np.sum((q - h * scale) ** 2, axis=0)
        mask = err < best
        best[mask] = err[mask]
        vel[mask] = dv
        ratio[mask] = t[mask]
        flux[mask] = (scale * (1 + t))[mask]
    for arr in (flux, vel, ratio):
        arr[~np.isfinite(best)] = np.nan
    return [a.reshape(R.shape) for a in [flux, vel, ratio]]


def efficiency(z):
    try:
        d = Planck18.angular_diameter_distance(0.424, z)
    except TypeError:
        d = Planck18.angular_diameter_distance_z1z2(0.424, z)
    return (d / Planck18.angular_diameter_distance(z)).value


ratio = efficiency(0.92185) / efficiency(1.771)


def geom(f, u, t, label):
    peaks = []
    measurements = []
    for name, x, y in [("inner", -1.1, -1.2), ("outer", 3.2, 3.6)]:
        region = ((X - x) ** 2 + (Y - y) ** 2) < 2.0**2
        pk = np.unravel_index(np.nanargmax(np.where(region, f, np.nan)), f.shape)
        peaks.append(np.array([X[pk], Y[pk]]))
        mask = region & (f > 10)
        wt = np.sqrt(f[mask])
        D = np.c_[X[mask] - X[pk], Y[mask] - Y[pk], np.ones(mask.sum())]
        grad = np.linalg.lstsq(D * wt[:, None], wt * u[mask], rcond=None)[0]
        lo, hi = np.percentile(u[mask], [5, 95])
        measurements.append(
            dict(
                sample=label,
                region=name,
                x=sx[pk],
                y=sy[pk],
                west=X[pk],
                north=Y[pk],
                radius=R[pk],
                velocity=u[pk],
                ratio=t[pk],
                v05=lo,
                v95=hi,
                dv_dwest=grad[0],
                dv_dnorth=grad[1],
            )
        )
    return peaks, measurements


def lens(peaks, E, center, tag):
    A, B = peaks - center
    a, b = np.linalg.norm(A), np.linalg.norm(B)

    def g(r, t):
        return r - ratio * E**t * r ** (1 - t)

    t = brentq(lambda t: g(a, t) + g(b, t), 0.01, 1.8)
    re = E * ratio ** (1 / t)
    critical = re * (1 - t) ** (1 / t)
    beta = g(b, t)
    third = brentq(lambda r: g(r, t) + beta, 0, critical)

    def mu(r):
        return r / g(r, t) / (t + (1 - t) * g(r, t) / r)

    cutoff = brentq(lambda r: g(r, t) + g(critical, t), re, 20)
    return dict(
        center=tag,
        outer_scale=E,
        distance_ratio=ratio,
        anti_angle_deg=np.degrees(np.arccos(-A @ B / a / b)),
        inner_radius=a,
        outer_radius=b,
        sis_pair=(a + b) / 2,
        sis_scaled=ratio * E,
        sis_prediction_from_A=2 * ratio * E - a,
        t=t,
        theta_E=re,
        radial_critical=critical,
        beta=beta,
        outer_cutoff=cutoff,
        third_radius=third,
        mu_inner=mu(a),
        mu_outer=mu(b),
        mu_third=mu(third),
        inner_miss=np.linalg.norm(A + a * B / b),
    )


def compare(model, f, u, threshold=10):

    # Outer samples on a polar grid. Preserve cases where signal at the prediction is too weak.
    t, E, rc = model["t"], model["theta_E"], model["radial_critical"]

    def g(r):
        return r - E**t * r ** (1 - t)

    def point(r, phi):
        pos = (r * np.cos(np.deg2rad(phi)), r * np.sin(np.deg2rad(phi)))
        idx = (round(oy + pos[1] / 0.2) - 55, round(ox + pos[0] / 0.2) - 90)
        return (
            (round(f[idx], 3), u[idx]) if f[idx] > threshold else (round(f[idx], 3), "")
        )

    rows = []
    for r in np.arange(3.75, 6.51, 0.25):
        for phi in range(20, 76, 5):
            flux, vel = point(r, phi)
            if vel == "":
                continue
            ra = fa = va = ""
            if g(r) <= -g(rc):
                ra = brentq(lambda a: g(a) + g(r), rc, E)
                fa, va = point(-ra, phi)
            rows.append(
                dict(
                    outer_r=r,
                    angle_deg=phi,
                    outer_amplitude=flux,
                    outer_velocity=vel,
                    predicted_inner_r=ra,
                    inner_amplitude=fa,
                    inner_velocity=va,
                    residual=va - vel if va != "" else "",
                )
            )
    return rows


def run():
    v, cubes = load()
    records = []
    cases = []
    for name, image, width in [
        ("all", cubes.mean(0), 1.50),
        ("first", cubes[:2].mean(0), 1.50),
        ("last", cubes[2:].mean(0), 1.50),
        ("narrow", cubes.mean(0), 1.25),
        ("broad", cubes.mean(0), 1.8),
    ]:
        f, u, t = fit(v, image, width)
        cases.append((name, f, u))
        p, obs = geom(f, u, t, name)
        records += obs
        if name == "all":
            peaks = np.array(p)
            flux, vel = f, u
    save("peaks", records)
    ctr = np.array(
        [
            (bcg[0] - 62.79574) * 3600 * np.cos(np.deg2rad(bcg[1])),
            (-48.32765 - bcg[1]) * 3600,
        ]
    )
    models = [
        lens(peaks, E, center, name)
        for name, center in [("BCG", np.zeros(2)), ("Euclid-paper", ctr)]
        for E in (6.5, 7.5, 8.5)
    ]
    save("geometry", models)
    model = models[1]
    rows = compare(model, flux, vel)
    save("pairing", rows)
    for q in [model, records[0], records[1]]:
        print(q)
    residuals = [abs(r["residual"]) for r in rows if r["residual"] != ""]
    print(
        "samples",
        len(rows),
        sum(t["predicted_inner_r"] != "" for t in rows),
        len(residuals),
        np.percentile(residuals, [25, 50, 75, 90]),
        max(residuals),
    )
    checks = []
    for case, f0, u0 in cases:
        for k, p0 in [
            (
                "SIS",
                -peaks[0] * model["sis_prediction_from_A"] / np.linalg.norm(peaks[0]),
            ),
            ("PL_third", -peaks[1] * model["third_radius"] / np.linalg.norm(peaks[1])),
        ]:
            dist = np.hypot(X - p0[0], Y - p0[1])
            idx = np.unravel_index(np.argmin(dist), dist.shape)
            checks.append(
                dict(
                    sample=case,
                    model=k,
                    west=p0[0],
                    north=p0[1],
                    amplitude=f0[idx],
                    max_within_0p5=np.nanmax(f0[dist < 0.5]),
                    velocity=u0[idx] if f0[idx] > 10 else "",
                )
            )
    save("counter", checks)
    sensitivity = []
    for case, f0, u0 in cases:
        for threshold in (7, 10, 15):
            test = compare(model, f0, u0, threshold)
            pairs = [abs(r["residual"]) for r in test if r["residual"] != ""]
            sensitivity.append(
                dict(
                    sample=case,
                    threshold=threshold,
                    n_outer=len(test),
                    n_pred=sum(t["predicted_inner_r"] != "" for t in test),
                    n_valid=len(pairs),
                    median_abs_diff=np.median(pairs),
                )
            )
    save("sensitivity", sensitivity)
    save("parity", [r for key, f, u in cases for r in parity(key, peaks, f, u, model)])


def parity(key, peaks, f, u, m):
    rows = []
    unit = peaks[1] / np.linalg.norm(peaks[1])
    perp = np.array([-unit[1], unit[0]])
    t, E = m["t"], m["theta_E"]
    for r in (0.6, 1, 1.5):
        for name, p in zip(("inner", "outer"), peaks):
            mask = (np.hypot(X - p[0], Y - p[1]) <= r) & (f > 10)
            weights = np.sqrt(f[mask])
            D = np.c_[X[mask] - p[0], Y[mask] - p[1], np.ones(mask.sum())]
            grad = np.linalg.lstsq(D * weights[:, None], weights * u[mask], rcond=None)[
                0
            ]
            jT = 1 - (E / np.linalg.norm(p)) ** t
            jR = t + (1 - t) * jT
            rows.append(
                dict(
                    sample=key,
                    region=name,
                    aperture=r,
                    radial=unit @ grad[:2],
                    tangential=perp @ grad[:2],
                    radial_lambda=jR,
                    tangential_lambda=jT,
                )
            )
    return rows


if __name__ == "__main__":
    run()
