"""Forward-fold through each RMF and aperture-corrected ARF. Run with OPENBLAS_NUM_THREADS=1."""

import csv
import hashlib
import requests
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.optimize import brentq, minimize_scalar
from scipy.special import xlogy
from scipy.stats import chi2

here = Path.cwd()
from visit_test import test_visits

z = np.load("operators.npz")
ids, E, dE, channels, counts, off, R, area, alpha = [
    z[k] for k in ("ids", "E", "dE", "channels", "counts", "off", "R", "area", "alpha")
]
y = counts[:, 0, :]
on = y.sum(axis=1)
# Smooth local annulus background separately for FI and BI chips in broad bands.
b = np.zeros_like(y, dtype=float)
for sl in (slice(0, 4), slice(4, 8)):
    cat = np.digitize(channels, [1, 2, 4])
    histogram = np.bincount(cat, weights=off[sl].sum(axis=0))
    shape = (histogram / np.bincount(cat))[cat]
    b[sl] = shape[None, :] / shape.sum() * (alpha[sl] * off[sl].sum(axis=1))[:, None]
bg = b.sum(axis=1)
table = Path("tbabs.fits")
if not table.exists():
    response = requests.get(
        "https://raw.githubusercontent.com/threeML/astromodels/master/astromodels/data/xsect/xsect_tbabs_wilm.fits",
        timeout=90,
    )
    response.raise_for_status()
    table.write_bytes(response.content)
if hashlib.sha256(table.read_bytes()).hexdigest() != "3cf45e45c9d671c4c4fc128314b7c3a68b30f096eede6b3eb08bf55224a44935":
    raise ValueError("Check the TBabs cross sections")
tb = fits.getdata(table)
sigma = np.interp(E, tb["ENERGY"], tb["SIGMA"])
nh0 = 0.047
# F denotes absorbed energy flux in 1e-14 erg cm^-2 s^-1. Use fractional bin widths.
bandwidth = np.maximum(0, np.minimum(7, E + dE / 2) - np.maximum(0.5, E - dE / 2))


def spectrum(t, kind="power", nh=nh0):
    if kind == "power":
        phot = E ** (-t)
    elif kind == "bb":
        phot = E**2 / np.expm1(E / t)
    else:
        raise ValueError(kind)
    phot *= np.exp(-nh * sigma)
    return phot * 1e-14 / np.sum(phot * E * 1.602176634e-9 * bandwidth)


A = R.sum(axis=2)[:, None, :] * area
i, j = np.nonzero(y)
events = R[i, :, j] * area[i, 0]


def predictions(t, kind="power", nh=nh0):
    phot = spectrum(t, kind, nh)
    return A[:, 0] @ phot, events @ phot


def stat(F, w, r, scale=1):
    mu = F * w + bg * scale
    return 2 * (
        mu.sum()
        - xlogy(y[i, j], np.broadcast_to(F, on.shape)[i] * r + scale * b[i, j]).sum()
    )


def minimize(f, lo, hi):
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    assert res.success
    return res.fun, res.x


def profile(t, kind="power", nh=nh0, scale=1):
    w, r = predictions(t, kind, nh)
    return minimize(lambda F: stat(F, w, r, scale), 1e-6, 50)


def interval(f, x, dmin, bounds):
    def root(a):
        d = lambda v: f(v) - dmin - chi2.ppf(0.9, 1)
        return brentq(d, *sorted([a, x])) if d(a) > 0 else None

    return [root(a) for a in bounds]


def model(kind, nh=nh0, scale=1):
    bounds = (-1, 6) if kind == "power" else (0.06, 4)
    f = lambda t: profile(t, kind, nh, scale)[0]
    c, t = minimize(f, *bounds)
    flux = profile(t, kind, nh, scale)[1]
    return c, t, flux


c0, g, F = model("power")
print("on", on, "off", off.sum(axis=1), "background", bg, "sum", sum(bg))
for kind in ("power", "bb"):
    c, t, flux = model(kind)
    bounds = (-1, 6) if kind == "power" else (0.06, 4)
    ci = interval(lambda value: profile(value, kind)[0], t, c, bounds)

    def fluxstat(f):
        return minimize(lambda par: stat(f, *predictions(par, kind)), *bounds)[0]

    print(
        kind,
        "delta C",
        c - c0,
        "param",
        t,
        ci,
        "observed F14",
        flux,
        interval(fluxstat, flux, c, (0.01, 8)),
    )
    if kind == "power":
        glo, ghi = ci
    else:
        bbt = t
for temp in [0.15, 0.2, 0.3]:
    print("fixed bb", temp, "delta C", profile(temp, "bb")[0] - c0)
for s in [0, 2]:
    print("background factor", s, "C, slope, flux", model("power", scale=s))
for nh in [0, 0.047, 0.1, 0.2, 0.5, 1, 2]:
    c, t, f = model("power", nh)
    print("NH22", nh, "delta C", c - c0, "gamma", t, "F14", f)
c, nhfit = minimize(lambda nh: model("power", nh)[0], nh0, 3)
print(
    "best NH22",
    nhfit,
    "delta C",
    c - c0,
    "90% profile endpoints",
    interval(lambda nh: model("power", nh)[0], nhfit, c, (nh0, 4)),
)
print("best free column model", model("power", nhfit))
w, r = predictions(g)


# Compare the maximized likelihoods with a common slope and separate fluxes.
def variable(t, groups):
    ww, rr = predictions(t)
    fluxes = np.zeros(len(on))
    for group in groups:
        mask = np.isin(i, group)

        def local(f):
            return (
                f * ww[group].sum()
                - xlogy(y[i[mask], j[mask]], f * rr[mask] + b[i[mask], j[mask]]).sum()
            )

        fluxes[group] = minimize(local, 0, 50)[1]
    return stat(fluxes, ww, rr), fluxes


for groups in [[np.arange(4), np.arange(4, 8)], [[k] for k in range(8)]]:
    c, t = minimize(lambda t: variable(t, groups)[0], -1, 6)
    print(
        "groups",
        len(groups),
        "improvement",
        c0 - c,
        "slope",
        t,
        "F14",
        variable(t, groups)[1],
    )
results = {}
for label, ww, nn, bb in [
    ("baseline", w, on, bg),
    ("no_background", w, on, bg * 0),
    ("double_background", w, on, bg * 2),
    ("hard", predictions(glo)[0], on, bg),
    ("soft", predictions(ghi)[0], on, bg),
    ("hot_bb", predictions(bbt, "bb")[0], on, bg),
    ("wide", A[:, 1] @ spectrum(g), counts[:, 1].sum(axis=1), 2.25 * bg),
    ("centered", A[:, 2] @ spectrum(g), counts[:, 2].sum(axis=1), bg),
    (
        "original",
        w,
        np.array([6, 10, 9, 13, 11, 11, 1, 6]),
        np.array([13, 19, 14, 12, 12, 5, 12, 13]) * alpha,
    ),
]:
    for key, sl in [("S2", slice(4, 8)), ("S3", slice(0, 4)), ("all", slice(None))]:
        if key == "S3" and label != "baseline":
            continue
        res = test_visits(nn[sl], ww[sl], bb[sl], draws=500000, seed=20241022)
        results[label + "_" + key] = res
        print(
            label,
            key,
            "expected",
            np.round(res["expected"], 3),
            "min",
            round(min(res["single_lower_tail"]), 5),
            "any dip",
            res["p_any_dip"],
            "any change",
            res["p_any_change"],
        )
(here / "trials.json").write_text(json.dumps(results, indent=2) + "\n")
with open(here / "visits.csv", "w") as f:
    wr = csv.writer(f)
    wr.writerow(["visit", "on", "response", "background"])
    wr.writerows(zip(ids, on, w, bg))
print("fixed visits, F14", np.maximum(0, on - bg) / w)
print("October share of S2 folded source response", w[6] / sum(w[4:]))


def fold(t, kind):
    c, par, flux = model(kind)
    return np.einsum("ij,ijk->ik", area[:, 0] * spectrum(t, kind) * flux, R) + b


pred = fold(g, "power")
assert np.allclose(pred.sum(axis=1), w * F + bg)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
xx = np.arange(8)


def errors(n):
    return [
        n - 0.5 * chi2.ppf(0.15865, 2 * n),
        0.5 * chi2.ppf(0.84135, 2 * (n + 1)) - n,
    ]


ax.axvspan(3.5, 7.5, color="#eaf2f7")
ax.errorbar(
    xx,
    on,
    yerr=errors(on),
    fmt="o",
    color="#163851",
    capsize=3,
    label="Observed, 68% Poisson intervals",
)
ax.plot(
    xx,
    results["baseline_all"]["expected"],
    "D--",
    color="#d06028",
    ms=5,
    label="Steady source, all visits",
)
ax.set_xticks(xx, [str(i) for i in ids], rotation=40)
ax.get_xticklabels()[6].set_color("#b14318")
ax.set(
    ylabel="Counts in 2″ aperture",
    xlabel="Observation ID in time order",
    title="August – November 2024",
    ylim=(0, 22),
)
ax.text(1.5, 15.8, "S3", ha="center")
ax.text(5.5, 15.8, "S2", ha="center")
ax.legend(frameon=False, fontsize=9, loc="upper center")
edges = np.array([0.5, 1, 1.4, 1.8, 2.2, 2.7, 3.4, 4.4, 5.5, 7])


def bins(mat):
    return np.histogram(channels, edges, weights=mat.sum(axis=0))[0]


obs = bins(y)
ax2.errorbar(
    (edges[1:] + edges[:-1]) / 2,
    obs,
    yerr=errors(obs),
    fmt="o",
    color="#163851",
    capsize=3,
    label="Observed",
)
for yy, label, color in [
    (bins(pred), "Power law", "#d06028"),
    (bins(fold(bbt, "bb")), "Blackbody", "#339686"),
    (bins(b), "Local background", "#8292a0"),
]:
    ax2.stairs(yy, edges, label=label, color=color, lw=1.8)
ax2.set(
    xlabel="Detected energy (keV)",
    ylabel="Counts per displayed bin",
    title="All eight visits · grouped for display",
)
ax2.legend(frameon=False, fontsize=9)
for a in (ax, ax2):
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(here / "spectra.png", dpi=165)
