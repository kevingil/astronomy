"""Relax ridge centroid, width, angle and thickness. Evaluate out-of-visit predictions."""

from scipy.optimize import least_squares

from morphology import cache, load, maps, np, save


def predict(x, y, params, sig):
    a, u, v, w, h, b, k, l, d, t, angle, offset, knot = params
    core = a * np.exp(-0.5 * (((x - u) / w) ** 2 + ((y - v) / h) ** 2))
    ridge = b * np.exp(
        -0.5 * (((x - k) / d) ** 2 + ((y - l - angle * (x - k)) / t) ** 2)
    )
    patch = knot * np.exp(-0.5 * (((x - 1.305) / sig) ** 2 + ((y - 0.061) / sig) ** 2))
    return core + ridge + patch + offset


def fitflex(data, sig, allowed):
    x, y, m, _ = data
    lo = [0, 1.60, -0.02, 0.07, 0.065, 0, 1.05, -0.12, 0.129, 0.07, -0.6, -0.1, 0]
    hi = [1, 1.81, 0.14, 0.22, 0.21, 0.45, 1.92, 0.23, 0.65, 0.24, 0.6, 0.1, 0.45]
    n = 12 + int(allowed)

    def params(par):
        return list(par) + ([] if allowed else [0.0])

    candidates = []
    for x0 in [1.31, 1.52, 1.78]:
        start = [
            max(m),
            1.705,
            0.061,
            0.10,
            0.085,
            0.04,
            x0,
            0.061,
            0.22,
            0.12,
            0,
            0,
            0.03,
        ]
        f = least_squares(
            lambda par: predict(x, y, params(par), sig) - m,
            start[:n],
            bounds=(lo[:n], hi[:n]),
            max_nfev=750,
        )
        if f.success:
            candidates.append(f)
    return params(min(candidates, key=lambda f: f.cost).x)


def run():
    samples = {}
    rows = []
    for phase in ["early", "late"]:
        data = load(cache / (phase + ".fits"))
        for line in ["O3", "O3w", "Ha"]:
            samples[phase, line] = maps(data, line)
    for phase, other in [("early", "late"), ("late", "early")]:
        for line in ["O3", "O3w", "Ha"]:
            for wh in [0.18, 0.21, 0.24]:
                s = wh / 2.355
                pars = [fitflex(samples[phase, line], s, b) for b in [False, True]]
                x, y, m, noise = samples[other, line]
                null, alt = [predict(x, y, p, s) for p in pars]
                gain = lambda f: (
                    np.sum((f - null) ** 2, axis=-1) - np.sum((f - alt) ** 2, axis=-1)
                )
                delta = gain(m)
                ctrl = gain(noise + null)
                rows.append(
                    dict(
                        train=phase,
                        line=line,
                        FWHM=wh,
                        amplitude=pars[1][-1],
                        ridge_x=pars[0][6],
                        ridge_sigma=pars[0][8],
                        improvement=delta / np.sum((m - null) ** 2),
                        n=len(ctrl),
                        as_good=sum(ctrl >= delta),
                    )
                )
    save("flex.csv", rows)


if __name__ == "__main__":
    run()
