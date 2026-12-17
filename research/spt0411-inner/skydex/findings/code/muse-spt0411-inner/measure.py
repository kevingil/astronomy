"""Independent re-extraction of the two fixed coordinates using ESO cutouts."""

from archive import *
from scipy.optimize import least_squares
from scipy.ndimage import shift, gaussian_filter
from scipy.stats import median_abs_deviation
from astropy.cosmology import Planck18

points = {"A": (132, 96), "B": (153, 121)}
rest = {"O2": 3729.875, "Ne": 3869.86, "Hd": 4102.89, "Hg": 4341.68, "Hb": 4862.68}
blue = 3727.092
align = read("alignment.csv")


def mad(x):
    return median_abs_deviation(x, scale="normal", nan_policy="omit")


def air(v):
    s = (1e4 / v) ** 2
    return v / (1 + 1e-8 * (8342.13 + 2406030 / (130 - s) + 15997 / (38.9 - s)))


def bell(x, s):
    return np.exp(-0.5 * (x / s) ** 2)


def model(u, p):
    z, w, b, r, c, t = p
    return (
        b * bell(u - air(blue * (1 + z)), w)
        + r * bell(u - air(rest["O2"] * (1 + z)), w)
        + c
        + t * (u - 7164)
    )


def fit(u, f):
    mask = (u >= 7145) & (u <= 7181) & np.isfinite(f)
    v = u[mask]
    a = f[mask]
    initial = a.max() - np.median(a)
    return least_squares(
        lambda p: model(v, p) - a,
        [0.9219, 1.5, initial * 0.7, initial, np.median(a), 0],
        bounds=(
            [0.920, 0.65, 0, 0, -np.inf, -np.inf],
            [0.924, 4, np.inf, np.inf, np.inf, np.inf],
        ),
        x_scale="jac",
    ).x


def score(u, f, c, s, skip=0):
    # matched-filter contrast relative to nearby channels, not a Gaussian significance
    d = u - c
    good = np.isfinite(f)
    ctrl = good & (abs(d) > max(13, skip)) & (abs(d) < 65)
    w = bell(u[:, None] - u[None, :], s) * good
    a = (w @ np.nan_to_num(f)) / np.maximum(w.sum(axis=1), 1e-6)
    w = bell(d, s) * good
    peak = (w @ np.nan_to_num(f)) / w.sum()
    return (peak - np.nanmedian(a[ctrl])) / mad(a[ctrl])


def compute(folder):
    spectra = []
    maps = []
    controls = []
    coord = []
    for t in read("inputs.csv"):
        j, k = t["key"].split("-")
        q = align[int(j)]
        dx, dy = [float(q[i]) for i in ["x", "y"]]
        with fits.open(folder / (t["key"] + ".fits")) as hd:
            data = hd["DATA"].data.astype(float)
            w = WCS(hd["DATA"].header)
            u = w.spectral.pixel_to_world_values(np.arange(len(data))) * 1e10
            assert np.allclose(
                w.celestial.pixel_scale_matrix * 3600,
                [[-0.2, 0], [0, 0.2]],
                atol=0.0001,
            )
            y, x = np.indices(data.shape[1:])
            for label, (px, py) in points.items():
                radius = np.hypot(x - px - dx, y - py - dy)
                for kind, lim in [("fixed", 3.5), ("small", 2.5), ("wide", 5)]:
                    take = radius <= lim
                    spec = np.average(
                        data[:, take], axis=1, weights=bell(radius[take], 1.6)
                    )
                    spec -= np.nanmean(
                        data[:, (radius >= lim + 1.5) & (radius <= lim + 4.5)], axis=1
                    )
                    spectra.extend(
                        dict(
                            region=label,
                            block=j,
                            line=k,
                            ap=kind,
                            air=round(v, 5),
                            flux=round(a, 6),
                        )
                        for v, a in zip(u, spec)
                    )
                if k == "O2":
                    ra, dec = w.celestial.all_pix2world(
                        px + dx + float(q["dx"]), py + dy + float(q["dy"]), 0
                    )
                    coord.append(
                        dict(
                            region=label,
                            block=j,
                            ra=round(float(ra), 8),
                            dec=round(float(dec), 8),
                        )
                    )
            if k in ("O2", "Hb"):
                s = u - (7163.6 if k == "O2" else 9342.9)
                cont = np.nanmedian(data[(abs(s) > 13) & (abs(s) < 42)], axis=0)
                line = np.nansum(
                    data[abs(s) < (7.8 if k == "O2" else 4.0)] - cont, axis=0
                )
                smaps = [
                    shift(a, (-dy, -dx), order=1, prefilter=False, cval=np.nan)
                    for a in [line, cont]
                ]
                if k == "O2":
                    maps.append(smaps)
                a = gaussian_filter(smaps[0], 1.6)
                mask = (np.hypot(x - 103, y - 103) < 82) & np.isfinite(a)
                sc = (a - np.median(a[mask])) / mad(a[mask])
                controls.append(
                    dict(
                        line=k,
                        block=j,
                        A=round(sc[96, 132], 2),
                        B=round(sc[121, 153], 2),
                        minimum=round(sc[mask].min(), 2),
                        maximum=round(sc[mask].max(), 2),
                    )
                )
    write("spectra.csv", spectra)
    write("coordinates.csv", coord)
    write("controls.csv", controls)
    line, cont = np.mean(maps, axis=0)[:, 47:157, 87:197]
    np.savetxt("oxygen.csv", line, fmt="%.5g", delimiter=",")
    np.savetxt("continuum.csv", cont, fmt="%.5g", delimiter=",")


def measure(path):
    raw = {}
    for row in csv.DictReader(open(path / "spectra.csv")):
        key = (row["region"], row["block"], row["line"], row["ap"])
        raw.setdefault(key, []).append([float(row["air"]), float(row["flux"])])
    results = []
    for ap in ("fixed", "small", "wide"):
        for label in points:
            for group in ("0", "1", "2", "3", "01", "23", "0123"):

                def get(k):
                    return np.mean(
                        [np.array(raw[label, j, k, ap]).T for j in group], axis=0
                    )

                v, f = get("O2")
                p = fit(v, f)
                z, w, b, r = p[:4]
                # Free spacing checks the constraint imposed by a fixed oxygen doublet.
                sl = (v >= 7145) & (v <= 7181)
                a = air(blue * (1 + z))

                def residual(x):
                    m = model(v, x[:6])
                    cen = air(blue * (1 + x[0]))
                    m += x[2] * (bell(v - cen - x[-1], x[1]) - bell(v - cen, x[1]))
                    return (m - f)[sl]

                free = least_squares(residual, [*p, 0], x_scale="jac").x
                sep = (
                    air(rest["O2"] * (1 + free[0]))
                    - air(blue * (1 + free[0]))
                    - free[-1]
                )
                row = dict(
                    free_sep=round(sep, 3),
                    region=label,
                    ap=ap,
                    blocks=group,
                    z=round(z, 7),
                    sigma_A=round(w, 3),
                    red_blue=round(r / b, 3),
                    red=round(air(rest["O2"] * (1 + z)), 3),
                    blue=round(air(blue * (1 + z)), 3),
                )
                for k, l in rest.items():
                    u, s = get(k)
                    row[k] = round(score(u, s, air(l * (1 + z)), 1.5), 2)
                results.append(row)
    return results


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    fetch(folder, read("inputs.csv"))
    compute(folder)
    write("results.csv", measure(Path.cwd()))
    print("Planck18 Gyr", Planck18.lookback_time(0.922))
