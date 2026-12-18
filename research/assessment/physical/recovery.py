"""Full image-level injections followed by foreground refitting and forced recovery."""

from act import *
from concurrent.futures import ProcessPoolExecutor


def trial(band):
    a, x, y, pix = data(band)
    base = subtract(a, x, y, 2)
    rng = np.random.default_rng(2025)
    rec = []
    width = {"VIS": 0.18, "Y": 0.35, "J": 0.36, "H": 0.38}[band]
    rad = np.hypot(x, y)
    blank = (rad > 1.25) & (rad < 4.8)
    for cx, cy in centers:
        blank &= np.hypot(x - cx, y - cy) > 1.65
    for size in [0, 0.45, 0.85]:
        sig = np.hypot(width, size) / 2.35482 / pix
        filt0 = filt(base, sig)
        bias = np.median(filt0[blank])
        noise = mad(filt0[blank], scale="normal")
        for batch in range(6):
            pts = []
            for i in rng.permutation(np.flatnonzero(blank)):
                if all(
                    np.hypot(x.flat[i] - x.flat[j], y.flat[i] - y.flat[j]) > 2.35
                    for j in pts
                ):
                    pts.append(i)
                if len(pts) == 6:
                    break
            assert len(pts) == 6
            model = np.zeros_like(a)
            for i in pts:
                prof = np.exp(
                    -0.5
                    * ((x - x.flat[i]) ** 2 + (y - y.flat[i]) ** 2)
                    / (sig * pix) ** 2
                )
                model += prof / prof.sum()
            for level in [5, 10]:
                f = noise * level
                new = filt(subtract(a + f * model, x, y, 2), sig)
                for i in pts:
                    before = filt0.flat[i] - bias
                    after = new.flat[i] - bias
                    rec.append(
                        dict(
                            band=band,
                            size=size,
                            batch=batch,
                            x=x.flat[i],
                            y=y.flat[i],
                            level=level,
                            uJy=f,
                            pre=before / noise,
                            post=after / noise,
                            gain=(after - before) / f,
                            pass_cut=int(
                                before < 3 * noise
                                and after > 3 * noise
                                and abs(after / f - 1) < 0.5
                            ),
                        )
                    )
    return rec


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        save(
            "recovery",
            [r for group in ex.map(trial, ["VIS", "Y", "J", "H"]) for r in group],
        )
