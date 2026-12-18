"""Repeat the aperture extraction at both adverse controls and a neighboring galaxy."""

from measure import *


def check_locations(folder):
    align = read("alignment.csv")
    rows = []
    for t in read("inputs.csv"):
        j, k = t["key"].split("-")
        dx, dy = [float(align[int(j)][key]) for key in ("x", "y")]
        with fits.open(folder / (t["key"] + ".fits")) as hd:
            a = hd["DATA"].data
            v = (
                WCS(hd["DATA"].header).spectral.pixel_to_world_values(np.arange(len(a)))
                * 1e10
            )
            y, x = np.indices(a.shape[1:])
            for label, i, l in [
                ("A", 112, 118),
                ("west", 125, 108),
                ("neg1", 86, 96),
                ("neg2", 85, 51),
                ("pos2", 82, 88),
            ]:
                r = np.hypot(x - i - dx, y - l - dy)
                src = a[:, r <= 3.5]
                ann = a[:, (r >= 5.5) & (r <= 8.5)]
                spec = np.nanmean(src, axis=1) - np.nanmedian(ann, axis=1)
                d = v - center(k)
                sm = gauss(d[:, None] - d[None, :], 1.25)
                m = sm @ np.nan_to_num(spec) / np.maximum(sm @ np.isfinite(spec), 1e-6)
                side = (abs(d) > 11) & (abs(d) < 53) & np.isfinite(spec)
                control = m[side]
                strength = (np.interp(0, d, m) - np.median(control)) / mad(control)
                rows.append(
                    dict(
                        location=label, block=j, line=k, score=round(float(strength), 2)
                    )
                )
    return rows


if __name__ == "__main__":
    write("contrast.csv", check_locations(Path(sys.argv[1])))
