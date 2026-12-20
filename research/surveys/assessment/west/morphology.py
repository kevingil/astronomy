"""Can an extra compact peak predict the other visit beyond an elongated ridge?"""

from scipy.optimize import least_squares

from spectra import c, cache, center, lines, load, mad, np, save, z


def maps(data, line):
    w, a, *_, fac = data
    x, y = center(w, a, 5008.24)
    v = (w / (lines[line] * (1 + z)) - 1) * c
    on = np.flatnonzero(abs(v) < 185)
    off = (
        np.flatnonzero((abs(v) > 1450) & (abs(v) < 2400))
        if line == "Ha"
        else np.flatnonzero((abs(v) > 400) & (abs(v) < 1250))
    )

    def im(i):
        return (
            (np.mean(a[on + i], axis=0) - np.nanmean(a[off + i], axis=0))
            * fac[on].mean()
            * len(on)
        )

    m = im(0)
    ok = (abs(y - 0.061) < 0.32) & (x > 0.91) & (x < 1.93) & np.isfinite(m)
    blanks = []
    for i in range(-240, 241, len(on)):
        if max(off) + i >= len(w) or abs(i) <= max(abs(off - on.mean())) + len(on):
            continue
        blank = im(i)[ok]
        if np.isfinite(blank).all():
            blanks.append(blank)
    return x[ok], y[ok], m[ok], np.array(blanks)


def model(x, y, s, params):
    # Compact core plus a free elongated component. Extra term is an unresolved knot.
    amp, u, v, w, h, a, b, d, tilt, base, knot = params
    core = amp * np.exp(-0.5 * (((x - u) / w) ** 2 + ((y - v) / h) ** 2))
    ridge = a * np.exp(
        -0.5 * (((x - b) / d) ** 2 + ((y - v - tilt * (x - u)) / 0.127) ** 2)
    )
    patch = knot * np.exp(-0.5 * (((x - 1.305) / s) ** 2 + ((y - 0.061) / s) ** 2))
    return core + ridge + base + patch


def train(data, s):
    x, y, m, _ = data
    start = [max(m), 1.705, 0.061, 0.108, 0.10, 0.03, 1.5, 0.28, 0, 0, 0.025]
    lo = [0, 1.625, -0.018, s * 0.88, s * 0.81, 0, 1.15, 0.18, -0.65, -0.1, 0]
    hi = [1, 1.785, 0.14, 0.20, 0.21, 0.4, 1.92, 0.75, 0.65, 0.1, 0.4]
    pars = []
    for knot in [False, True]:
        n = 10 + int(knot)
        core = lambda par: list(par) + ([] if knot else [0.0])
        fit = least_squares(
            lambda par: model(x, y, s, core(par)) - m,
            start[:n],
            bounds=(lo[:n], hi[:n]),
            max_nfev=500,
        )
        assert fit.success
        pars.append(core(fit.x))
    return pars


def main():
    rows = []
    data = {}
    for phase in ["early", "late"]:
        cube = load(cache / (phase + ".fits"))
        for name in ["O3", "Ha", "O3w"]:
            data[phase, name] = maps(cube, name)
    for line in ["O3", "Ha", "O3w"]:
        for fwhm in [0.18, 0.21, 0.24]:
            s = fwhm / 2.355
            for train_on, test_on in [("early", "late"), ("late", "early")]:
                pars = train(data[train_on, line], s)
                x, y, m, noise = data[test_on, line]
                simple, complex_ = [model(x, y, s, p) for p in pars]

                # No refitting of validation map, including overall normalization.
                def loss(obs):
                    return np.sum((obs - simple) ** 2, axis=-1) - np.sum(
                        (obs - complex_) ** 2, axis=-1
                    )

                delta = loss(m)
                null = loss(noise + simple)
                rows.append(
                    dict(
                        line=line,
                        train=train_on,
                        test=test_on,
                        fwhm=fwhm,
                        amplitude=pars[-1][-1],
                        improvement=delta,
                        fraction=delta / np.sum((m - simple) ** 2),
                        controls=len(null),
                        as_good=int(sum(null >= delta)),
                        contrast=(delta - np.median(null))
                        / max(1e-12, mad(null, scale="normal")),
                    )
                )
    save("models.csv", rows)


if __name__ == "__main__":
    main()
