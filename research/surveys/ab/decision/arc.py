"""Look for a common outer-arc signature in independent wavelength intervals."""

from stars import *
from mass import outer
from scipy.ndimage import median_filter


def line_template(w, rest, z, sig):
    c = np.array(rest) * (1 + z) / 1.000277
    t = np.exp(-0.5 * ((w[:, None] - c) / sig) ** 2).sum(1)
    return t / np.linalg.norm(t)


def samples(b):
    theta = np.arange(32) * 2 * np.pi / 32
    points = list(outer) + [
        (r * np.cos(t), r * np.sin(t)) for t in theta for r in [6.0, 8.0, 9.6]
    ]
    result = []
    for j in range(4):
        lam, a, x, y = product(j, b)
        spec = []
        for i, k in points:
            mask = (x - i) ** 2 + (y - k) ** 2 < 0.7**2
            spec.append(np.mean(a[:, mask], axis=1))
        result.append(spec)
    return lam, np.array(result)


def scores(b, lines):
    w, all_spec = samples(b)
    for line, rest, width, sign in lines:
        Z = np.arange(1.765, 1.7771, 0.0002)
        matrix = np.array([line_template(w, rest, z, width) for z in Z])
        rows = []
        for name, spec in [
            ("early", all_spec[:2]),
            ("late", all_spec[2:]),
            ("all", all_spec),
        ]:
            m = spec.mean(0)
            # Remove slow continuum and common sky at each wavelength.
            m = m - median_filter(m, (1, 35))
            m -= np.median(m[2:], axis=0)
            score = sign * m @ matrix.T
            score /= mad(score[2:], axis=0, scale="normal")
            pair = score[:2].min(0)
            i = np.argmax(pair)
            rows.append(
                dict(
                    feature=line,
                    sample=name,
                    peak_z=round(Z[i], 5),
                    first=round(score[0, i], 2),
                    second=round(score[1, i], 2),
                    negative_pair=round((-score[:2]).min(0).max(), 2),
                    control_max=round(score[2:].max(), 2),
                    control_min=round(score[2:].min(), 2),
                )
            )
        for r in rows:
            yield r


if __name__ == "__main__":
    rows = list(scores("C", [("CIII", [1906.68, 1908.73], 1.55, 1)]))
    rows += list(
        scores(
            7050,
            [
                ("FeII", [2586.65, 2600.17], 2.6, -1),
                ("MgII", [2796.35, 2803.53], 2.6, -1),
            ],
        )
    )
    save("outer.csv", rows)
