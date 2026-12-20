"""Test frozen coordinates and wavelength predictions against local spectral noise."""

from search import *


def vac(a):
    s = (1e4 / a) ** 2
    return a * (1 + 1e-8 * (8342.13 + 2406030 / (130 - s) + 15997 / (38.9 - s)))


def air(v):
    a = v
    for _ in range(3):
        a = v * a / vac(a)
    return a


rest = dict(
    O3=5008.24,
    weak=4960.295,
    Hb=4862.68,
    O2=3728.484,
    Ne=3869.86,
    Ha=6564.61,
    N2=6585.27,
    S1=6718.29,
    S2=6732.67,
    Hg=4341.68,
)


def test(v, b, center, sgn, f):
    if not 4800 <= center < 9300 or 5778 <= center <= 5990:
        return
    a = np.searchsorted(v, center)
    idx = np.arange(max(0, a - 52), min(len(v), a + 53))
    c = v[idx] - center
    side = (abs(c) > 16) & (abs(c) <= 65)
    if side.sum() < 22:
        return
    sm = gaussian_filter1d(b[:, idx], 1, axis=-1)
    ctr = abs(c) < 4
    line = np.average(
        b[:, idx[ctr]], axis=1, weights=np.exp(-0.5 * (c[ctr] / 1.25) ** 2)
    )
    ctrl = sm[:, side]
    u = np.column_stack([ctrl, line]) * sgn
    u = (u - np.nanmedian(ctrl * sgn, axis=1)[:, None]) / mad(ctrl, axis=1)[:, None]

    def score(js):
        r = u[js].mean(axis=0)
        return (r[-1] - np.nanmedian(r[:-1])) / mad(r[:-1])

    return np.round(
        [score(parts(f, 0)), score(parts(f, 1)), score(list(range(len(u)))), *u[:, -1]],
        2,
    )


def vet(f):
    d = np.load(f + "-spectra.npz")
    assert np.ptp(d["wave"], axis=0).max() < 0.15
    v = d["wave"][0]
    spec = d["spec"]
    rows = read(f + "-trials.csv")
    tested = []
    out = []
    for i, t in enumerate(rows):
        c = float(t["air"])
        sgn = int(t["sign"])
        s = spec[:, i]
        a = test(v, s, c, sgn, f)
        if a is None:
            continue
        repeat = bool(min(a[:2]) >= 4 and np.all(a[3:] > 0))
        tested.append(
            dict(
                t,
                early=a[0],
                late=a[1],
                combined=a[2],
                individual=" ".join(map(str, a[3:])),
                repeat=int(repeat),
            )
        )
        if not repeat:
            continue
        for label in ["O3", "O2", "Ha", "Hb", "weak"]:
            z = vac(c) / rest[label] - 1
            if z < 0:
                continue
            hits = []
            evidence = []
            strong = False
            for line, r in rest.items():
                if line == label:
                    continue
                u = air(r * (1 + z))
                b = test(v, s, u, sgn, f)
                if b is None:
                    continue
                evidence.append(line + "=" + "/".join(map(str, b[:3])))
                if min(b[:2]) > 3:
                    strong = True
                if b[2] > 3 and min(b[:2]) > 0:
                    hits.append(line)
            out.append(
                dict(
                    id=t["id"],
                    sign=sgn,
                    primary=label,
                    z=round(z, 6),
                    hits=" ".join(hits),
                    passes=int(strong or len(hits) >= 2),
                    scores=" ".join(evidence),
                )
            )
    save(f + "-tests.csv", tested)
    save(f + "-hypotheses.csv", out)
    for sign in (1, -1):
        rep = [t for t in tested if int(t["sign"]) == sign and t["repeat"]]
        print(f, sign, len(rep), "trials repeat")
        for t in sorted(rep, key=lambda t: -t["combined"]):
            h = [
                s["primary"] + "@" + str(s["z"]) + "+" + s["hits"]
                for s in out
                if t["id"] == s["id"] and s["passes"]
            ]
            print(
                *(t[k] for k in "id air x y early late distance".split()), ";".join(h)
            )


if __name__ == "__main__":
    vet(sys.argv[1])
