"""Fixed-wavelength diagnostics only. No search over aperture center or line width."""

from common import *


def run():
    rows = []
    for r in read("x1d"):
        if r["sourceid"] not in ("4138", "4139"):
            continue
        peak = next(t for t in read("spectra") if t["srcid"] == r["sourceid"])
        z = float(peak["z_best"])
        t = fits.getdata(cache / r["product"], "EXTRACT1D")
        w = t["WAVELENGTH"]
        f, e = t["FLUX"], t["FLUX_ERROR"]
        good = (t["DQ"] == 0) & np.isfinite(f + e + w) & (e > 0)
        for k, rest in [("OIII", 0.500824), ("Ha", 0.656461)]:
            mu = rest * (1 + z)
            if not w[good].min() < mu < w[good].max():
                continue
            width = np.median(np.diff(w)[np.abs(w[:-1] - mu) < 0.05])
            window = 2.2 * width if "prism" in r["product"] else mu * 230 / 299792.458
            line = good & (abs(w - mu) <= window)
            side = good & (abs(w - mu) >= window * 2) & (abs(w - mu) <= window * 5)
            if line.sum() < 2 or side.sum() < 4:
                continue
            continuum = np.median(f[side])
            signal = np.sum(f[line] - continuum)
            scatter = 1.4826 * np.median(abs(f[side] - continuum))
            err = np.hypot(
                np.linalg.norm(e[line]),
                line.sum() * 1.253 * scatter / np.sqrt(side.sum()),
            )
            rows.append(
                dict(
                    file=r["product"],
                    source=r["sourceid"],
                    z=z,
                    line=k,
                    center_um=mu,
                    half_width_um=window,
                    n=line.sum(),
                    n_side=side.sum(),
                    sum_Jy=signal,
                    error_Jy=err,
                    ratio=signal / err,
                )
            )
            print(r["sourceid"], r["product"][37:43], k, round(signal / err, 2))
    save("line-checks", rows)


if __name__ == "__main__":
    run()
