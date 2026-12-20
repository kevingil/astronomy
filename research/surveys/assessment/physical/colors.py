"""Broadband consistency only. The galaxy mixture, seeing, and annuli are uncertain."""

from act import *
from scipy.optimize import nnls
from astropy.io.votable import parse_single_table

for r in csv.DictReader(open("templates.csv")):
    assert hashlib.sha256((cache / r["name"]).read_bytes()).hexdigest() == r["sha"]
bands = ["g", "r", "i", "z", "VIS", "Y", "J", "H"]
filters = {}
for b in bands:
    t = parse_single_table(str(cache / (b + ".xml"))).to_table()
    filters[b] = [np.array(t[n]) for n in t.colnames[:2]]
sed = [np.loadtxt(cache / f"t{i}.dat").T for i in range(1, 7)]


def template(z):
    result = []
    for b in bands:
        w, resp = filters[b]
        # Photon counting average of f_nu ~ wavelength^2 f_lambda.
        result.append(
            [
                np.trapezoid(resp * w * np.interp(w / (1 + z), x, y), w)
                / np.trapezoid(resp / w, w)
                for x, y in sed
            ]
        )
    mat = np.array(result)
    return mat / mat.max(0)


grid = np.unique(np.r_[np.arange(0.02, 1.601, 0.02), 0.1898, 0.71085])
library = {z: template(z) for z in grid}
rows = []
scores = []
for order in [1, 2]:
    for b in bands:
        a, x, y, pix = data(b)
        res = subtract(a, x, y, order)
        native = dict(VIS=0.18, Y=0.35, J=0.36, H=0.38).get(b, 1.2)
        for target in [1.4] if b in "griz" else [0.5, 1.4]:
            m = filt(
                gaussian_filter(res, np.sqrt(target**2 - native**2) / 2.35482 / pix),
                target / 2.35482 / pix,
            )
            rr = np.hypot(x, y)
            blank = (rr > 1.25) & (rr < 4.8)
            for cx, cy in centers:
                blank &= np.hypot(x - cx, y - cy) > 1.65
            noise = mad(m[blank], scale="normal")
            for name, u, v in [("gas", 0.0, 0.0), ("peak", -0.263, 0.550)]:
                f = interp(m, x, y, pix, np.array([u]), np.array([v]))[0] - np.median(
                    m[blank]
                )
                rows.append(
                    dict(
                        order=order,
                        site=name,
                        blur=target,
                        band=b,
                        flux_uJy=f,
                        scatter=noise,
                    )
                )
    for target in [0.5, 1.4]:
        for name in ["gas", "peak"]:
            selected = [
                t
                for t in rows
                if t["blur"] == target and t["site"] == name and t["order"] == order
            ]
            flux = np.array([r["flux_uJy"] for r in selected])
            err = np.hypot(np.array([r["scatter"] for r in selected]), 0.15 * flux)
            for z, basis in library.items():
                coeff, rms = nnls(basis[-len(flux) :] / err[:, None], flux / err)
                scores.append(
                    dict(order=order, site=name, blur=target, z=z, rss=rms**2)
                )
            trial = scores[-len(library) :]
            best = min(trial, key=lambda r: r["rss"])
            print(
                name,
                target,
                order,
                "flux",
                flux.round(2),
                "scatter",
                err.round(2),
                "zbest",
                best["z"],
                "min fg bg",
                np.round(
                    [best["rss"]]
                    + [r["rss"] for r in trial if r["z"] in [0.1898, 0.71085]],
                    2,
                ),
            )
save("colors", rows)
save("sed", scores)
