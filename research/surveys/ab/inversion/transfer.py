"""Compare line profile transfer for actual data and two noise-matched mock scenarios."""

from kinematics import *
from overlap import count


def anchors():
    for m in load_models():
        p = m["mass"]
        if not np.any(p):
            continue
        for which, pts in [
            ("peak", np.array([A, B])),
            ("aperture", (np.array([[132, 96], [153, 121]]) - cen) * 0.2),
        ]:
            s = coords(p, pts)
            yield dict(
                model=m["name"],
                position=which,
                sky_sep=round(np.linalg.norm(pts[0] - pts[1]), 4),
                source_sep=round(np.linalg.norm(s[0] - s[1]), 4),
                B_has_A=int(count(p, s[1:], "A")[0]),
                A_has_B=int(count(p, s[:1], "B")[0]),
            )


def simulate():
    # Differences approximate noise in a two-night mean. Roll both sky axes to move residuals.
    diff = [(d["D"][i, channels] - d["D"][i + 1, channels]) / 2 for i in (0, 2)]
    assert np.isfinite(diff).all()
    rng = np.random.default_rng(419)
    noise = np.array(
        [
            [np.roll(a, rng.integers(14, 75, size=2), axis=(1, 2)) for a in diff]
            for i in range(12)
        ]
    )
    models = {m["name"]: m for m in load_models()}
    kin = {
        row["model"]: np.fromstring(row["parameters"], sep=" ").reshape(-1, 7)
        for row in read("kinematic.csv")
    }
    for name in ["outer", "extended", "strongmass", "tied"]:
        m = models[name]
        M, _ = mapping(m["mass"])
        L, R = [blur(s) @ M for s in sigma]
        scenarios = [signal[:2]]
        for key in [name, "clumpy_two"]:
            alt = models[key.removesuffix("_two")]
            c = np.array(
                [cube_model(alt, key.endswith("_two"), kin[key], i) for i in range(2)]
            )
            scenarios.extend(c[None] + noise)
        spectra = np.array(scenarios)
        ns = len(scenarios)
        for key, cut, opposite in [
            ("A", along < 0.95, along > 2.05),
            ("B", along > 2.05, along < 0.95),
        ]:
            used = (cut & mask).ravel()
            D = L[used]
            support = R @ (np.asarray(D.sum(0)).ravel() > 0.32).astype(float)
            # Fixed evaluation pixels in all mocks, chosen from observed first-half flux.
            test = (opposite & fieldmask & (F[0] > 40)).ravel() & (support > 0.6)
            inp = spectra[:, 0].reshape(ns * channels.sum(), -1).T[used]
            pred = (R[test] @ solution(D, inp, 0.75)).T.reshape(ns, channels.sum(), -1)
            obs = spectra[:, 1].reshape(ns, channels.sum(), -1)[:, :, test]
            target = pred / np.maximum(
                1.0e-15, np.linalg.norm(pred, axis=1, keepdims=True)
            )
            scaled = target * np.maximum(0, (target * obs).sum(1, keepdims=True))
            rms = lambda a: np.sqrt(np.mean(a**2, axis=(1, 2)))
            for i, (full, profile) in enumerate(
                zip(rms(pred - obs), rms(scaled - obs))
            ):
                yield dict(
                    model=name,
                    source=key,
                    input="sky" if i == 0 else "lens" if i <= 12 else "clumpy_two",
                    draw=(i - 1) % 12 if i else "",
                    samples=test.sum(),
                    full_rms=round(full, 4),
                    profile_rms=round(profile, 4),
                )


if __name__ == "__main__":
    save("anchors.csv", list(anchors()))
    save("transfer.csv", list(simulate()))
