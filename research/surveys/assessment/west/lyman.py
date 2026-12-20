"""Fixed MUSE Ly-alpha windows after continuum PSF subtraction, two local controls."""

from astropy.wcs import WCS

from spectra import c, cache, fits, hashlib, mad, np, read, save, z


def run(path):
    with fits.open(path) as h:
        a = h[1].data.astype(float)
        s = h[1].header
        var = h[2].data
        assert s["CTYPE3"] == "AWAV" and s["CD3_3"] == 1.25
        lam = s["CRVAL3"] + (np.arange(len(a)) + 1 - s["CRPIX3"]) * 1.25
        a[(var <= 0) | ~np.isfinite(var)] = np.nan
        v = c * (lam * 1.0002745 / (1215.67 * (1 + z)) - 1)
        y, x = np.indices(a.shape[1:])
        px, py = WCS(s).celestial.all_world2pix(36.110621, -47.19149, 0)
        red = (v > 1700) & (v < 5300)
        im = np.nanmedian(a[red], axis=0)
        for _ in range(7):
            rad = np.hypot(x - px, y - py) * 0.2
            wt = np.maximum(0, np.nan_to_num(im - np.nanmedian(im))) * np.exp(
                -0.5 * (rad / 0.48) ** 2
            )
            px, py = np.average(x, weights=wt), np.average(y, weights=wt)
        assert abs(s["CD1_1"] * 3600 + 0.2) < 1e-4
        u = (x - px) * 0.2
        w = (y - py) * 0.2
        a -= np.nanmedian(a[:, rad > 3.7], axis=1)[:, None, None]
        psf = np.nanmean(a[red], axis=0)
        core = rad < 0.48
        residual = a - np.nanmean(a[:, core], axis=1)[:, None, None] * psf / np.nanmean(
            psf[core]
        )
        maps = []
        for dv in [0, 250, 500, 750]:
            on = abs(v - dv) < 155
            off = ((v > -1700) & (v < -600)) | ((v > 1200) & (v < 1600))
            for kind, cube in [("psf", residual), ("opposite", a)]:
                line = (
                    (np.nanmean(cube[on], axis=0) - np.nanmean(cube[off], axis=0))
                    * on.sum()
                    * 0.0125
                )
                weights = []
                for phi in np.arange(48) * np.pi / 24:
                    r = np.hypot(
                        u - 1.705 * np.cos(phi) + 0.061 * np.sin(phi),
                        w - 0.061 * np.cos(phi) - 1.705 * np.sin(phi),
                    )
                    weights.append(np.exp(-0.5 * (r / 0.40) ** 2))
                values = np.nansum(line * np.array(weights), axis=(1, 2))
                if kind == "opposite":
                    values = values - np.roll(values, 24)
                ctrl = values[4:45]
                med = np.median(ctrl)
                err = mad(ctrl, scale="normal")
                maps.append(
                    dict(
                        obs=path.stem,
                        method=kind,
                        velocity=dv,
                        flux=values[0] - med,
                        noise=err,
                        score=(values[0] - med) / err,
                        x=px,
                        y=py,
                    )
                )
    return maps


if __name__ == "__main__":
    result = []
    for r in read("muse.csv"):
        path = cache / r["name"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        result.extend(run(path))
    save("lyman.csv", result)
    combined = []
    for method in ["psf", "opposite"]:
        for dv in [0, 250, 500, 750]:
            a = [r for r in result if r["velocity"] == dv and r["method"] == method]
            combined.append(
                dict(
                    method=method,
                    velocity=dv,
                    median=np.median([r["score"] for r in a]),
                    stouffer=sum(r["score"] for r in a) / np.sqrt(len(a)),
                    positive=sum(int(r["score"] > 0) for r in a),
                    above3=sum(int(r["score"] > 3) for r in a),
                )
            )
    save("lymanstack.csv", combined)
