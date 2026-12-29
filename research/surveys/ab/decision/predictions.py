"""Check the geometry of both peaks, without equating an image somewhere in A with peak A."""

from strength import *
from scipy.optimize import root


def nearest(p, pt, other):
    source = coords(p, pt[None, :])[0]
    answers = []
    for start in (
        np.array(np.meshgrid(np.arange(-7.0, 8, 1.8), np.arange(-7.0, 8, 1.8)))
        .reshape(2, -1)
        .T
    ):
        sol = root(lambda z: coords(p, z[None, :])[0] - source, start)
        if (
            np.linalg.norm(sol.fun) < 1.0e-6
            and np.linalg.norm(sol.x - pt) > 0.01
            and np.linalg.norm(sol.x) < 7.7
        ):
            if (
                sol.x.sum() / 2**0.5 < 0.95
                if other is A
                else sol.x.sum() / 2**0.5 > 2.05
            ):
                answers.append(sol.x)
    if not answers:
        return ("", "", "", "", "")
    q = min(answers, key=lambda z: np.linalg.norm(z - other))
    dist = np.linalg.norm(q - other)
    where = np.unravel_index(np.argmin((x - q[0]) ** 2 + (y - q[1]) ** 2), x.shape)
    return tuple(np.round([*q, dist, F[1][where], U[1][where]], 3))


def checks():
    for row in read("combined.csv"):
        p = np.fromstring(row["params"], sep=" ")[:11]
        for label, pt, target in [("A", A, B), ("B", B, A)]:
            keys = ["west", "north", "miss", "later_brightness", "later_velocity"]
            yield dict(
                bcg=row["bcg"],
                mode=row["mode"],
                from_peak=label,
                **dict(zip(keys, nearest(p, pt, target))),
            )


if __name__ == "__main__":
    save("locations.csv", list(checks()))
