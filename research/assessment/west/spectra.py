"""Fixed-position native-spaxel measurements. Flux units 1e-18 erg cm^-2 s^-1."""

import warnings

import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit
from scipy.stats import median_abs_deviation as mad

from fetch import cache, hashlib, p, read, save

warnings.filterwarnings("ignore", category=RuntimeWarning)
z = 6.52109
c = 299792.458
lines = dict(
    O3=5008.24,
    O3w=4960.295,
    Hb=4862.68,
    Ha=6564.61,
    N2=6585.27,
    S2a=6718.29,
    S2b=6732.67,
    auroral=4364.44,
    He2=4687.02,
    Ne3=3869.86,
    Hg=4341.68,
    OI=6302.05,
)


def load(path):
    with fits.open(path) as f:
        h = f[1].header
        assert (h["CUNIT3"], h["BUNIT"], h["PC1_1"], h["PC2_2"]) == (
            "um",
            "MJy/sr",
            -1,
            1,
        )
        if path.stem in ("early", "late"):
            s = next(r for r in read(p / (path.stem + ".csv")) if r["idx"] == "4")
            assert hashlib.sha256(f[1].data.tobytes()).hexdigest() == s["sci_sha"]
        a, e = f[1].data.astype(float), f[2].data.astype(float)
        bad = (
            (f["DQ"].data & 1 != 0)
            | (f["WMAP"].data <= 0)
            | ~np.isfinite(a + e)
            | (e <= 0)
        )
        a[bad] = e[bad] = np.nan
        w = (h["CRVAL3"] + (np.arange(len(a)) + 1 - h["CRPIX3"]) * h["CDELT3"]) * 1e4
        fac = 10 * h["PIXAR_SR"] * c * 1e13 * h["CDELT3"] * 1e4 / w**2
        return w, a, e, fac


def center(w, a, rest):
    v = abs(w / (rest * (1 + z)) - 1)
    im = np.nanmedian(a[(v > 0.019) & (v < 0.045)], axis=0)
    y, x = np.indices(im.shape)
    y0, x0 = np.unravel_index(np.nanargmax(im), im.shape)
    for _ in range(8):
        r = np.hypot(x - x0, y - y0)
        wt = np.maximum(0, np.nan_to_num(im - np.nanmedian(im))) * np.exp(
            -0.5 * (r / 1.35) ** 2
        )
        x0, y0 = np.average(x, weights=wt), np.average(y, weights=wt)
    return (x - x0) * 0.1, (y - y0) * 0.1


def profile(v, A, m, s, b):
    return A * np.exp(-0.5 * ((v - m) / s) ** 2) + b


def fit(v, y):
    t = abs(v) < 370
    a, m, s, b = curve_fit(
        profile,
        v[t],
        y[t],
        p0=[np.max(y[t]), 0, 80, 0],
        bounds=([0, -180, 25, -np.inf], [np.inf, 180, 250, np.inf]),
    )[0]
    return m, s * 2.355


def measure(data, xy, name, r, dx=1.705, dy=0.061, mode="plain"):
    w, a, e, fac = data
    x, y = xy
    v = (w / (lines[name] * (1 + z)) - 1) * c
    i = np.argmin(abs(v))
    if abs(v[i]) > 70:
        return
    rr = np.hypot(x - dx, y - dy)
    ap = rr <= r
    # Drop pixels with holes in the line or mostly absent continuum.
    on = abs(v) <= 185
    off = (abs(v) > 400) & (abs(v) < 1250)
    if name in ["Ha", "N2", "S2a", "S2b"]:
        off = (abs(v) > 1450) & (abs(v) < 2400)
    valid = (
        ap & np.all(np.isfinite(a[on]), axis=0) & (np.isfinite(a[off]).mean(0) > 0.8)
    )
    coverage = valid.sum() / ap.sum()
    if coverage < 0.5:
        return
    spec = np.mean(a[:, valid], axis=1) * valid.sum()
    err2 = np.sum(e[:, valid] ** 2, axis=1)
    nuc = np.hypot(x, y) < 0.2
    nuclear = np.nanmean(a[:, nuc], axis=1) * nuc.sum()
    scale = np.nanmedian(spec[off] / nuclear[off])
    if mode == "nuclear":
        spec -= scale * nuclear
    if mode == "annulus":
        spec -= np.nanmedian(a[:, (rr > 0.37) & (rr < 0.59)], axis=1) * valid.sum()
    # Compare translated identical windows in the same spaxels, including continuum noise.
    u = np.flatnonzero(on)
    b = np.flatnonzero(off)
    offsets = np.arange(-182, 183, len(u))
    offsets = offsets[abs(offsets) > max(abs(b - i)) + len(u)]
    offsets = offsets[(offsets + min(b) >= 0) & (offsets + max(b) < len(w))]
    indices = u + offsets[:, None]
    samples = (
        spec[indices] - np.nanmean(spec[b + offsets[:, None]], axis=1)[:, None]
    ) * fac[i]
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if len(samples) < 6:
        return
    y0 = (spec - np.nanmean(spec[b])) * fac[i]
    flux = np.sum(y0[u])
    pipe = (
        np.sqrt(
            np.sum(err2[u])
            + len(u) ** 2 * np.nanmean(err2[b]) / np.isfinite(err2[b]).sum()
        )
        * fac[i]
    )
    rms = mad(samples.sum(1), scale="normal")
    err = max(rms, pipe)
    out = dict(
        line=name,
        r=r,
        mode=mode,
        west=dx,
        north=dy,
        coverage=coverage,
        n=valid.sum(),
        blanks=len(samples),
        flux=flux,
        pipeline=pipe,
        empirical=rms,
        score=flux / err,
        scale=scale,
    )
    return out, v, y0, offsets, spec, fac[i]


def main():
    result = []
    fitsrows = []
    near = []
    for phase in ["early", "late"]:
        data = load(cache / (phase + ".fits"))
        w, a, *_ = data
        xy = center(w, a, 5008.24)
        for name in lines:
            for r, method in [
                (0.15, "plain"),
                (0.2, "plain"),
                (0.25, "plain"),
                (0.3, "plain"),
                (0.2, "nuclear"),
                (0.2, "annulus"),
            ]:
                m = measure(data, xy, name, r, mode=method)
                if m is None:
                    continue
                row, v, yy, shifts, spec, fac = m
                result.append(dict(phase=phase, **row))
                if name in ("O3", "O3w") and r == 0.2 and method == "plain":
                    mu, width = fit(v, yy)
                    t = np.flatnonzero(abs(v) < 370)
                    trials = []
                    for s in shifts:
                        blank = spec[t + s] * fac
                        if not np.all(np.isfinite(blank)):
                            continue
                        try:
                            trials.append(
                                fit(
                                    v[t],
                                    profile(v[t], max(yy[t]), mu, width / 2.355, 0)
                                    + blank
                                    - np.mean(blank),
                                )
                            )
                        except (ValueError, RuntimeError):
                            continue
                    dmu, dwidth = mad(trials, axis=0, scale="normal")
                    redshift = (1 + z) * (1 + mu / c) - 1
                    fitsrows.append(
                        dict(
                            phase=phase,
                            line=name,
                            z=redshift,
                            dv_qso=(redshift - 6.5222) * c / 7.5222,
                            dmu=dmu,
                            FWHM=width,
                            dwidth=dwidth,
                            trials=len(trials),
                        )
                    )
        for x0 in [1.105, 1.305, 1.705, 2.105, 2.305]:
            for name in ("O3", "O3w", "Hb", "Ha"):
                m = measure(data, xy, name, 0.15, dx=x0)
                near.append(
                    dict(
                        phase=phase,
                        line=name,
                        west=x0,
                        score=m[0]["score"] if m else "",
                        coverage=m[0]["coverage"] if m else "",
                    )
                )
    save("lines.csv", result)
    save("gauss.csv", fitsrows)
    save("flanks.csv", near)


if __name__ == "__main__":
    main()
