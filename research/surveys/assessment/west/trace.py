"""Check both signs along each X-shooter slit, primary and alternative wavelength conventions."""

from spectra import c, cache, fits, hashlib, mad, np, read, save, z

out = []
for r in read("aux.csv"):
    path = cache / r["name"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    with fits.open(path) as f:
        h = f[0].header
        pa = np.deg2rad(h["ESO ADA POSANG"])
        across = abs(1.705 * np.cos(pa) + 0.061 * np.sin(pa))
        along = abs(-1.705 * np.sin(pa) + 0.061 * np.cos(pa))
        wave = h["CRVAL1"] + h["CDELT1"] * (np.arange(h["NAXIS1"]) + 1 - h["CRPIX1"])
        sel = (wave > 891) & (wave < 937)
        wave = wave[sel]
        a = f[0].data[:, sel].astype(float)
        err = f[1].data[:, sel]
        a[(f[2].data[:, sel] != 0) | (err <= 0) | ~np.isfinite(err)] = np.nan
        y = np.arange(len(a))
        profile = np.nanmedian(a[:, (wave > 919) & (wave < 934)], axis=1)
        k = np.nanargmax(profile)
        central = abs(y - k) < 4
        cy = np.average(y[central], weights=np.maximum(0, profile[central]))
        dist = (y - cy) * 0.16
        core = np.nanmedian(a[abs(dist) < 0.32], axis=0)
        for sign in [1, -1]:
            ap = abs(dist - sign * along) < 0.36
            arr = np.nanmedian(a[ap], axis=0)
            err0 = np.nanmedian(err[ap], axis=0)
            red = (wave > 919) & (wave < 934)
            spec = arr - core * np.nanmedian(arr[red]) / np.nanmedian(core[red])
            for medium, mul in [("air", 1.0002745), ("vac", 1.0)]:
                vel = c * (wave * mul / (121.567 * (1 + z)) - 1)
                for dv in [0, 250, 500, 750]:

                    def score(v):
                        sel = (
                            (abs(vel - v) < 150) & np.isfinite(spec + err0) & (err0 > 0)
                        )
                        if sel.sum() < 16:
                            return np.nan
                        return np.sum(spec[sel] / err0[sel] ** 2) / np.sqrt(
                            np.sum(1 / err0[sel] ** 2)
                        )

                    blank = np.array(
                        [
                            score(shift)
                            for shift in np.arange(-6400, 6801, 310)
                            if shift < -400 or shift > 1200
                        ]
                    )
                    scatter = mad(blank, scale="normal", nan_policy="omit")
                    out.append(
                        dict(
                            file=path.name,
                            pa=np.rad2deg(pa),
                            across=across,
                            along=along,
                            within=across <= 0.45,
                            sign=sign,
                            medium=medium,
                            dv=dv,
                            controls=sum(np.isfinite(blank)),
                            score=(score(dv) - np.nanmedian(blank)) / scatter,
                        )
                    )
save("trace.csv", out)
