"""Fit the outer arc using only Mg II, spectrally disjoint from inner oxygen."""

import simultaneous as sim
from simultaneous import *


def test(q):
    sim.images = [stack[i : i + 2, 1].mean(0) for i in [0, 2]]
    row = sim.task((q, "arc"))
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("mg.csv", list(pool.map(test, [1.0, 1.55, 1.75, 2.05, 2.35])))
