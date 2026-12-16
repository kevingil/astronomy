"""Explore local tangential alignment. No lens model or detection significance."""

from act_plot import *
from near import near
import math
from astropy.coordinates import SkyCoord


def geometry():
    for key in ("SPEC", "VISTA", "LENS"):
        raw = (cache / ("ACT-" + key)).read_bytes()
        assert b"#Table" in raw
        Path("act-" + key.lower() + ".tsv").write_bytes(
            b"\n".join(x.rstrip() for x in raw.splitlines()).rstrip() + b"\n"
        )
    rows = [r for r in read("../muse/act-trials") if int(r["id"]) in (192, 200)]
    extra = []
    geo = []
    for r in rows:
        a, b = float(r["ra"]), float(r["dec"])
        pos = SkyCoord(a, b, unit="deg")
        center = SkyCoord(63.5499167, -46.2083056, unit="deg")
        sep = pos.separation(center).arcsec
        tangent = (pos.position_angle(center).deg + 90) % 180
        for d, t in near(a, b, 10):
            extra.append(
                dict(
                    trial=r["id"],
                    survey=t["survey"],
                    sep_arcsec=round(d, 3),
                    id=t["id"],
                    ra=t["ra"],
                    dec=t["dec"],
                    z=t["z"],
                )
            )
        for k, id in [("EuclidQ1", "object_id"), ("Gaia", "source_id")]:
            for t in csv.DictReader((cache / ("ACT-" + k)).open()):
                d = pos.separation(
                    SkyCoord(float(t["ra"]), float(t["dec"]), unit="deg")
                ).arcsec
                if d <= 10:
                    extra.append(
                        dict(
                            trial=r["id"],
                            survey=k,
                            sep_arcsec=round(d, 3),
                            id=t[id],
                            ra=t["ra"],
                            dec=t["dec"],
                            z="",
                        )
                    )
        for k in ("VIS", "Q1"):
            data, h = fits.getdata(cache / ("ACT-" + k + ".fits"), header=True)
            w = WCS(h)
            x, y = w.all_world2pix([[a, b]], 0)[0]
            py, px = np.indices(data.shape)
            east, north = (x - px) * 0.1, (py - y) * 0.1
            for smooth in (4, 6, 8):
                residual = gaussian_filter(data, 1.1) - gaussian_filter(data, smooth)
                for radius in (1.0, 1.4):
                    inside = np.hypot(east, north) < radius
                    weight = np.clip(residual[inside], 0, None)
                    xy = np.stack([east[inside], north[inside]])
                    eig, vec = np.linalg.eigh(np.cov(xy, aweights=weight))
                    pa = np.rad2deg(np.arctan2(*vec[:, 1])) % 180
                    delta = abs((pa - tangent + 90) % 180 - 90)
                    geo.append(
                        dict(
                            trial=r["id"],
                            image=k,
                            radius=radius,
                            background_sigma=smooth / 10,
                            sep_arcsec=round(sep, 2),
                            tangent_deg=round(tangent, 1),
                            measured_deg=round(pa, 1),
                            difference_deg=round(delta, 1),
                            axis_ratio=round((eig[1] / eig[0]) ** 0.5, 2),
                        )
                    )
    save("act-geometry", geo)
    save("act-near", sorted(extra, key=lambda x: (x["trial"], x["sep_arcsec"])))


if __name__ == "__main__":
    geometry()
