"""Check the +250 km/s fluctuation with fixed spatial weights, projected against quasar wings."""

from spectra import c, cache, fits, mad, np, read, save, z

rows = []
local = []
for r in read("aux.csv"):
    with fits.open(cache / r["name"]) as h:
        pa = np.deg2rad(h[0].header["ESO ADA POSANG"])
        if abs(1.705 * np.cos(pa) + 0.061 * np.sin(pa)) > 0.45:
            continue
        along = abs(-1.705 * np.sin(pa) + 0.061 * np.cos(pa))
        wavelength = 533.66 + np.arange(h[0].data.shape[1]) * 0.02
        sel = (wavelength > 891) & (wavelength < 937)
        x = wavelength[sel]
        a = h[0].data[:, sel].astype(float)
        err = h[1].data[:, sel]
        a[(h[2].data[:, sel] != 0) | (err <= 0) | ~np.isfinite(err)] = np.nan
        red = (x > 919) & (x < 934)
        y = np.arange(len(a))
        p = np.nanmean(a[:, red], axis=1)
        k = np.nanargmax(p)
        core = abs(y - k) <= 3
        dist = (y - np.average(y[core], weights=np.maximum(p[core], 0))) * 0.16
        # Remove the mean red continuum profile scaled by the central rows of each channel.
        res = a - np.nanmean(a[core], axis=0) * p[:, None] / np.nanmean(p[core])
        for side in [1, -1]:
            for width in [0.21, 0.34, 0.48]:
                wt = np.exp(-0.5 * ((dist - side * along) / width) ** 2)
                wt[abs(dist) < 0.65] = 0
                spec = np.nansum(res * wt[:, None], axis=0) / np.sum(
                    wt[:, None] * np.isfinite(res), axis=0
                )
                wings = []
                for delta in [-0.70, 0.70]:
                    w0 = np.exp(-0.5 * ((dist - side * (along + delta)) / width) ** 2)
                    w0[abs(dist) < 0.5] = 0
                    wings.append(
                        np.nansum(res * w0[:, None], axis=0)
                        / np.sum(w0[:, None] * np.isfinite(res), axis=0)
                    )
                direct = spec.copy()
                for correction in [1.0002745, 1]:
                    v = c * (x * correction / (121.567 * (1 + z)) - 1)
                    for mode in ["mean", "weighted"]:
                        spec = direct

                        def get(d):
                            ok = (abs(v - d) < 150) & np.isfinite(spec)
                            if ok.sum() < 16:
                                return np.nan
                            weight = (
                                1 / np.nanmedian(err[:, ok], axis=0) ** 2
                                if mode == "weighted"
                                else np.ones(ok.sum())
                            )
                            return np.nansum(spec[ok] * weight) / np.sqrt(
                                np.sum(weight)
                            )

                        noise = [
                            get(i)
                            for i in np.arange(-6400, 6801, 310)
                            if i < -400 or i > 1200
                        ]
                        rows.append(
                            dict(
                                file=r["name"],
                                side=side,
                                width=width,
                                air=correction > 1,
                                mode=mode,
                                score=(get(250) - np.nanmedian(noise))
                                / mad(noise, scale="normal", nan_policy="omit"),
                            )
                        )
                        spec = direct - np.mean(wings, axis=0)
                        noise = [
                            get(i)
                            for i in np.arange(-6400, 6801, 310)
                            if i < -400 or i > 1200
                        ]
                        local.append(
                            {
                                **rows[-1],
                                "score": (get(250) - np.nanmedian(noise))
                                / mad(noise, scale="normal", nan_policy="omit"),
                            }
                        )
save("robustness.csv", rows)
save("localized.csv", local)
