"""Signed spatial controls at the wavelengths predicted from trial 200."""

from measure import *
from scipy.ndimage import maximum_filter


def compare(folder):
    y, x = np.indices((206, 206))
    align = read("alignment.csv")
    keep = np.hypot(x - 103, y - 103) < 82
    maps = {}
    for t in read("inputs.csv"):
        j, k = t["key"].split("-")
        if k not in ("O3", "weak", "Hb"):
            continue
        dx, dy = [float(align[int(j)][key]) for key in ("x", "y")]
        with fits.open(folder / (t["key"] + ".fits")) as hd:
            a = hd["DATA"].data
            w = WCS(hd["DATA"].header)
            d = w.spectral.pixel_to_world_values(np.arange(len(a))) * 1e10 - center(k)
            co = np.nanmedian(a[(abs(d) > 12) & (abs(d) < 35)], axis=0)
            m = np.nanmean(a[abs(d) < 3.5], axis=0) - co
            sm = gaussian_filter(np.nan_to_num(m), 1.6)
            sm -= gaussian_filter(np.nan_to_num(m), 5)
            im = shift(sm, (-dy, -dx), order=1, cval=np.nan, prefilter=False)
            ok = shift(np.isfinite(m).astype(float), (-dy, -dx), order=1, cval=0)
            keep &= gaussian_filter(ok, 2) > 0.97
            maps[j, k] = im
    rows = []
    for js in ("0", "1234", "01234"):
        res = {}
        for k in ["O3", "weak", "Hb"]:
            im = np.mean([maps[j, k] for j in js], axis=0)
            res[k] = (im - np.median(im[keep])) / mad(im[keep])
        for sign in [1, -1]:
            score = np.minimum(sign * res["O3"], sign * res["weak"])
            z = np.where(keep, score, -np.inf)
            peak = keep & (z == maximum_filter(z, size=9))
            ii = np.argsort(z[peak])[::-1]
            for rank, (r, c) in enumerate(np.argwhere(peak)[ii[:5]], 1):
                rows.append(
                    dict(
                        blocks=js,
                        sign=sign,
                        rank=rank,
                        pixels=keep.sum(),
                        x=c,
                        y=r,
                        score=round(z[r, c], 2),
                        **{k: round(a[r, c], 2) for k, a in res.items()},
                    )
                )
        for label, i, l in [
            ("target", 112, 118),
            ("west", 125, 108),
            ("central", 86, 97),
        ]:
            rows.append(
                dict(
                    blocks=js,
                    sign=label,
                    rank=0,
                    pixels=keep.sum(),
                    x=i,
                    y=l,
                    score="",
                    **{k: round(a[l, i], 2) for k, a in res.items()},
                )
            )
    return rows


if __name__ == "__main__":
    write("field.csv", compare(Path(sys.argv[1])))
