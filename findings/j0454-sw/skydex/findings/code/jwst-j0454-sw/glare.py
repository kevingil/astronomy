"""Fixed-wavelength test after fitting a quasar continuum template to each plane."""

from pathlib import Path
import sys, csv, warnings
import numpy as np
from scipy.special import ndtr
from astropy.io import fits
from astropy.wcs import WCS


def save(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def extract(path):
    d = np.load(Path(path) / "J0454.npz")
    w = WCS(fits.Header.fromstring(d["h"].item())).celestial
    ctr = next(csv.DictReader((Path(__file__).resolve().parent / "centers.csv").open()))
    x, y = w.all_world2pix(
        [[float(ctr[k + "ra"]), float(ctr[k + "dec"])] for k in ("", "quasar_")], 0
    ).T
    assert np.allclose(
        np.abs(np.linalg.det(w.pixel_scale_matrix)) * 3600**2, 0.01, rtol=1e-4
    )
    pack = dict(x=x, y=y)
    for k, rest in features.items():
        v = (d["v"] * 1e4 / (rest * 7.33306392) - 1) * 299792.458
        ok = abs(v) < 1200
        pack["v" + k] = v[ok]
        pack["a" + k] = d["a"][ok]
    np.savez_compressed("windows.npz", **pack)


features = {"strong": 5008.24, "weak": 4960.295, "Ha": 6564.61, "Hb": 4862.68}


def run():
    data = np.load("windows.npz")
    X, Y = data["x"], data["y"]
    rx, ry = X[0] - X[1], Y[0] - Y[1]
    rows = []
    for k, rest in features.items():
        v = data["v" + k]
        a = data["a" + k].astype(float)
        side = abs(v) > 600
        use = abs(v) <= 500
        cube = a[use]
        v = v[use]
        yy, xx = np.indices(a.shape[1:])
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            template = np.nanmedian(a[side], axis=0)
        u = np.hypot(xx - X[0], yy - Y[0])
        design = np.stack([np.ones_like(xx), xx - X[1], yy - Y[1], template], axis=2)
        step = np.median(np.diff(v))
        f = ndtr((v + step / 2) / 51) - ndtr((v - step / 2) / 51)
        scale = (
            (0.1 * np.pi / 648000) ** 2
            * 10
            * 2.99792458e18
            / (7.33306392 * rest)
            * step
            / 299792.458
        )
        for angle in range(0, 360, 12):
            t = np.radians(angle)
            x = X[1] + rx * np.cos(t) - ry * np.sin(t)
            y = Y[1] + ry * np.cos(t) + rx * np.sin(t)
            if angle and np.hypot(x - X[0], y - Y[0]) < 5:
                continue
            r = np.hypot(xx - x, yy - y)
            base = (r >= 4) & (u >= 4) & np.isfinite(template)
            for cols in [4, 3]:
                residual = []
                for plane in cube:
                    valid = base & np.isfinite(plane)
                    model = design[:, :, :cols]
                    coeff = np.linalg.lstsq(model[valid], plane[valid], rcond=None)[0]
                    residual.append(plane - model @ coeff)
                for radius in [1.6, 2.1]:
                    ix = r < radius
                    s = np.array(residual)[:, ix]
                    ok = np.isfinite(s).all()
                    amplitude = (
                        np.linalg.lstsq(
                            np.c_[f, v / 500, np.ones(len(f))],
                            s.sum(axis=1),
                            rcond=None,
                        )[0][0]
                        * scale
                        if ok
                        else ""
                    )
                    rows.append(
                        dict(
                            line=k,
                            angle=angle,
                            model="quasar" if cols == 4 else "plane",
                            radius=radius * 0.1,
                            pixels=ix.sum(),
                            ok=int(ok),
                            f18=amplitude,
                        )
                    )
    save("rotations", rows)
    summary = []
    for model in ["quasar", "plane"]:
        for radius in [1.6, 2.1]:
            scores = {
                k: {
                    r["angle"]: r["f18"]
                    for r in rows
                    if r["line"] == k
                    and r["model"] == model
                    and r["radius"] == radius * 0.1
                    and r["ok"]
                }
                for k in features
            }
            for k, s in scores.items():
                null = [a for i, a in s.items() if i]
                summary.append(
                    dict(
                        model=model,
                        radius=round(radius / 10, 2),
                        line=k,
                        target=s.get(0, ""),
                        controls=len(null),
                        minimum=min(null),
                        maximum=max(null),
                    )
                )
            print(
                model,
                radius,
                "ratio",
                scores["strong"].get(0, np.nan) / scores["weak"].get(0, np.nan),
            )
    save("glare", summary)


if __name__ == "__main__":
    if "--windows" not in sys.argv:
        extract(Path.cwd())
    run()
