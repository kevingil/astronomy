"""Independent long slit consistency check. Identify wavelengths from MUSE sky variance."""

import io

from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import correlate

from spectra import c, cache, fits, mad, np, profile, read, save, z


def raw(name):
    a = fits.open(io.BytesIO((cache / name).read_bytes()))
    h = a[5].header
    y0 = WCS(h).celestial.all_world2pix(36.110621, -47.19149, 0)[1]
    m = []
    for q in list(a)[1:]:
        raw = q.data.astype(float)
        if q.header["DATASEC"].startswith("[1:"):
            data, bias = raw[:, :256], raw[:, 259:-3]
        else:
            data, bias = raw[:, 32:], raw[:, 3:29]
        m.append(data - np.median(bias, axis=1)[:, None])
    return np.column_stack(m), y0, a[0].header["CENTWAVE"]


def align(m, cen):
    sky = np.nanmedian(m[400:1600], axis=0)
    a = fits.open(cache / "3721802.fits")
    v = np.sqrt(np.nanmedian(a[2].data, axis=(1, 2)))
    lam = 4749.73779 + (np.arange(len(v)) + 3344) * 1.25
    keep = (lam > 9030) & (lam < 9240)
    v = gaussian_filter1d(v[keep], 1)
    lam = lam[keep]
    v = v - median_filter(v, 33)
    ret = []
    for direction in [-1]:
        for d in np.arange(1.44, 1.615, 0.005):
            idx = round(1536 + direction * (9140 - cen * 10) / d)
            # Match on a single CCD.
            if idx <= 1024:
                s = slice(0, 1024)
            else:
                s = slice(2048, 3072)
            spec = sky[s] - median_filter(sky[s], 27)
            x = np.arange(int(np.ptp(lam) / d) + 1) * d
            template = np.interp(lam[0] + x, lam, v)[::direction]
            score = correlate(spec, template, "valid") / np.sqrt(
                np.maximum(1, correlate(spec**2, np.ones(len(x)), "valid"))
                * np.sum(template**2)
            )
            expected = 883 + (cen - 810) * 6.6
            starts = (
                s.start
                + np.arange(len(score))
                + (9140 - (lam[0] if direction > 0 else lam[0] + x[-1]))
                / (direction * d)
            )
            score[abs(starts - expected) > 35] = -1
            k = np.argmax(score)
            w0 = (s.start + k) + (
                9140 - (lam[0] if direction > 0 else lam[0] + x[-1])
            ) / (direction * d)
            ret.append((score[k], w0, d * direction))
    return max(ret)


if __name__ == "__main__":
    out = []
    for r in read("slits.csv")[:4]:
        a, y0, cen = raw(r["file"])
        score, i, d = align(a, cen)
        ix = np.arange(int(i) - 90, int(i) + 90)
        wave = 9140 + (ix - i) * d
        v = c * (wave * 1.0002745 / (1215.67 * (1 + z)) - 1)
        sub = a[:, ix] - np.median(a[400:1600, ix], axis=0)
        profile = np.median(sub[:, (v > 1300) & (v < 3800)], axis=1)
        u = np.arange(len(profile))
        peak = np.argmax(np.where(abs(u - y0) < 20, profile, -np.inf))
        near = abs(u - peak) < 5
        center0 = np.average(u[near], weights=np.maximum(0, profile[near]))

        def diff(delta):
            return np.nanmedian(
                sub[abs(u - center0 - delta) < 2.6], axis=0
            ) - np.nanmedian(sub[abs(u - center0 + delta) < 2.6], axis=0)

        spec = diff(1.705 / 0.1602)
        for dv in [0, 250, 500, 750]:
            on = abs(v - dv) < 185
            off = ((v > -1600) & (v < -650)) | ((v > 1600) & (v < 2500))

            def contrast(s):
                return np.median(s[on]) - np.median(s[off])

            ctrl = [contrast(diff(t)) for t in np.arange(25, 220, 5)]
            out.append(
                dict(
                    file=r["file"],
                    corr=score,
                    pix9140=i,
                    dispersion=d,
                    y=center0,
                    velocity=dv,
                    contrast=contrast(spec),
                    score=(contrast(spec) - np.median(ctrl))
                    / mad(ctrl, scale="normal"),
                )
            )
    save("gmos.csv", out)
