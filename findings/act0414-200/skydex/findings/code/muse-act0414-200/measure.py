"""Forced ACT 200 extraction with aperture and field controls. MUSE 0.2 arcsec pixels."""

from archive import *
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation
from scipy.ndimage import shift, gaussian_filter
from astropy.cosmology import Planck18

rest = {"O3": 5008.24, "weak": 4960.295, "Hb": 4862.68, "Hg": 4341.68, "O2": 3728.484}


def air(v):
    s = (1e4 / v) ** 2
    return v / (1 + 1.0e-8 * (8342.13 + 2406030 / (130 - s) + 15997 / (38.9 - s)))


def center(k):
    return air(rest[k] * 1.710793)


def mad(x):
    return median_abs_deviation(x, scale="normal", nan_policy="omit")


def gauss(x, s):
    return np.exp(-0.5 * (x / s) ** 2)


def spatial(m, x, y):
    j, i = np.mgrid[-6:7, -6:7]
    a = m[j + y, i + x]
    ok = np.isfinite(a)

    def res(p):
        u, v, w, h, b, tx, ty = p
        return (b + tx * i + ty * j + h * gauss(np.hypot(i - u, j - v), w) - a)[ok]

    p = least_squares(
        res,
        [0, 0, 2, np.nanmax(a) - np.nanmedian(a), np.nanmedian(a), 0, 0],
        bounds=(
            [-3, -3, 0.5, 0, -np.inf, -np.inf, -np.inf],
            [3, 3, 5, np.inf, np.inf, np.inf, np.inf],
        ),
    )
    return p.x[0] + x, p.x[1] + y, 0.2 * 2.35482 * p.x[2]


def extract(folder):
    rows = []
    checks = []
    maps = {}
    align = read("alignment.csv")
    for t in read("inputs.csv"):
        j, k = t["key"].split("-")
        dx, dy = [float(align[int(j)][key]) for key in ("x", "y")]
        with fits.open(folder / (t["key"] + ".fits")) as hd:
            a = hd["DATA"].data.astype(float)
            w = WCS(hd["DATA"].header)
            v = w.spectral.pixel_to_world_values(np.arange(len(a))) * 1e10
            assert np.allclose(
                w.celestial.pixel_scale_matrix * 3600,
                [[-0.2, 0], [0, 0.2]],
                atol=0.0001,
            )
            y, x = np.indices(a.shape[1:])
            d = v - center(k)
            side = (abs(d) > 12) & (abs(d) < 35)
            co = np.nanmedian(a[side], axis=0)
            win = abs(d) < (6 if k == "O2" else 3.5)
            im = np.nanmean(a[win], axis=0) - co
            for key, img in [(k, im), ("continuum", co)]:
                new = shift(img, (-dy, -dx), order=1, cval=np.nan, prefilter=False)
                maps.setdefault(key, []).append(new[83:154, 77:148])
            r = np.hypot(x - 112 - dx, y - 118 - dy)
            for lim in [2.5, 3.5, 5.0]:
                src = a[:, r <= lim]
                ann = a[:, (r >= lim + 2) & (r <= lim + 5)]
                spec = (
                    np.nanmean(src, axis=1) - np.nanmedian(ann, axis=1)
                ) * src.shape[1]
                spec[np.isfinite(src).mean(axis=1) < 0.85] = np.nan
                rows.extend(
                    dict(block=j, line=k, r=lim, air=round(u, 5), flux=round(s, 5))
                    for u, s in zip(v, spec)
                )
            sm = gaussian_filter(np.nan_to_num(im), 1.6)
            field = sm[(np.hypot(x - 103, y - 103) <= 82) & np.isfinite(im)]
            sc = (sm - np.median(field)) / mad(field)
            ix, iy = int(round(112 + dx)), int(round(118 + dy))
            sample = sc[(np.hypot(x - 103, y - 103) <= 82) & np.isfinite(im)]
            out = dict(
                block=j,
                line=k,
                target=round(sc[iy, ix], 2),
                low=round(sample.min(), 2),
                high=round(sample.max(), 2),
                x="",
                y="",
                fwhm="",
                nearby_fwhm="",
            )
            if k == "O3":
                X, Y, width = spatial(im, ix, iy)
                _, _, ref = spatial(co, int(round(125 + dx)), int(round(108 + dy)))
                out.update(
                    x=round(X - dx, 3),
                    y=round(Y - dy, 3),
                    fwhm=round(width, 3),
                    nearby_fwhm=round(ref, 3),
                )
                if j == "0":
                    w0 = w.celestial
            checks.append(out)
    write("spectra.csv", rows)
    write("controls.csv", checks)
    m = np.nanmedian(maps["O3"], axis=0)
    px, py, _ = spatial(m, 35, 35)
    ra, dec = w0.all_pix2world(
        px + 77 + float(align[0]["dx"]), py + 83 + float(align[0]["dy"]), 0
    )
    write(
        "position.csv",
        [
            dict(
                x=round(px + 77, 3),
                y=round(py + 83, 3),
                ra=round(float(ra), 8),
                dec=round(float(dec), 8),
            )
        ],
    )
    for k in maps:
        np.savetxt(k + ".csv", np.nanmedian(maps[k], axis=0), delimiter=",", fmt="%.5g")


def summarize(path):
    a = {}
    for row in csv.DictReader((path / "spectra.csv").open()):
        key = (float(row["r"]), row["line"], row["block"])
        a.setdefault(key, []).append([float(row["air"]), float(row["flux"])])
    out = []
    for r in [2.5, 3.5, 5.0]:
        for blocks in ["0", "1", "2", "3", "4", "1234", "01234"]:
            for k in rest:
                v, s = np.nanmean([np.array(a[r, k, j]).T for j in blocks], axis=0)
                d = v - center(k)
                side = (abs(d) > 11) & (abs(d) < 53) & np.isfinite(s)
                coeff = np.polyfit(d[side], s[side], 1)
                b = s - np.polyval(coeff, d)
                g = gauss(d[:, None] - d[None, :], 1.25)
                matched = (g @ np.nan_to_num(b)) / np.maximum(g @ np.isfinite(b), 1e-10)
                weight = gauss(d, 1.25) * np.isfinite(b)
                signal = weight @ np.nan_to_num(b) / weight.sum()
                score = (signal - np.median(matched[side])) / mad(matched[side])
                sl = (abs(d) < (7 if k == "O2" else 4)) & np.isfinite(b)
                flux = b[sl].sum() * 1.25
                z = ""
                if k in ["O3", "weak", "Hb", "Hg"]:

                    def res(p):
                        return (b - p[0] * gauss(d - p[1], p[2]))[sl]

                    fit = least_squares(
                        res,
                        [max(1, np.nanmax(b[sl])), 0, 1.2],
                        bounds=([0, -2, 0.65], [np.inf, 2, 2.5]),
                    )
                    z = round(0.710793 + fit.x[1] * 1.710793 / center(k), 7)
                out.append(
                    dict(
                        r=r,
                        blocks=blocks,
                        line=k,
                        air_pred=round(center(k), 3),
                        z=z,
                        contrast=round(score, 2),
                        flux_1e20=round(flux, 2),
                    )
                )
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    fetch(folder, read("inputs.csv"))
    extract(folder)
    write("results.csv", summarize(Path.cwd()))
