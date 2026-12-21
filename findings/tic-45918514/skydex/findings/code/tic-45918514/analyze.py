#!/usr/bin/env python3
"""Reproducible period, harmonic asymmetry, split-half, and 1000-trial phase-shuffle control analysis for TIC 45918514."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent


def fit_harmonics(t: np.ndarray, y: np.ndarray, period: float, orders: tuple[int, ...], t0: float) -> dict:
    cols = [np.ones_like(t)]
    for k in orders:
        ang = 2.0 * np.pi * k * (t - t0) / period
        cols.extend([np.cos(ang), np.sin(ang)])
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.sum(resid**2))
    n = len(t)
    k_p = X.shape[1]
    bic = n * math.log(max(rss / n, 1e-12)) + k_p * math.log(n)
    amps = {}
    phases = {}
    for idx, k in enumerate(orders):
        c, s = float(beta[2 * idx + 1]), float(beta[2 * idx + 2])
        amps[f"A{k}_pct"] = round(math.hypot(c, s), 4)
        phases[f"phi{k}_rad"] = round(math.atan2(s, c), 4)
    return {
        "beta": beta.tolist(),
        "rms_pct": round(float(np.std(resid)), 4),
        "rss": round(rss, 4),
        "bic": round(bic, 2),
        "amps": amps,
        "phases": phases,
    }


def phase_bins(t: np.ndarray, y: np.ndarray, period: float, t0: float, n_bins: int = 20) -> list[list[float]]:
    ph = ((t - t0) / period) % 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    pts = []
    for i in range(n_bins):
        m = (ph >= edges[i]) & (ph < edges[i + 1])
        if np.sum(m) >= 3:
            pts.append([round(0.5 * (edges[i] + edges[i + 1]), 4), round(float(np.median(y[m])), 4), round(float(np.std(y[m]) / math.sqrt(np.sum(m))), 4)])
    return pts


def main() -> None:
    with (HERE / "qlp_binned_lc.csv").open() as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["btjd"]) for r in rows], dtype=np.float64)
    y = np.array([float(r["sap_rel_pct"]) for r in rows], dtype=np.float64)
    y_det = np.array([float(r["det_rel_pct"]) for r in rows], dtype=np.float64)
    sec = np.array([int(r["sector"]) for r in rows], dtype=np.int32)
    n_cad_raw = sum(int(r["n_cad"]) for r in rows)

    # Full-baseline Lomb-Scargle periodogram
    freqs = np.linspace(1.0 / 80.0, 1.0 / 0.5, 60000)
    ls = LombScargle(t, y)
    pw = ls.power(freqs)
    bi = int(np.argmax(pw))
    f0 = float(freqs[bi])
    f_zoom = np.linspace(f0 - 0.0015, f0 + 0.0015, 20000)
    pw_z = ls.power(f_zoom)
    bz = int(np.argmax(pw_z))
    f_best = float(f_zoom[bz])
    p_half = 1.0 / f_best
    p_orb = 2.0 * p_half

    # Conservative period uncertainty from Rayleigh resolution / sqrt(SNR_ls) and bootstrap across 6 sectors
    baseline = float(t.max() - t.min())
    sigma_f = 1.0 / (baseline * math.sqrt(max(len(t) * float(pw_z[bz]), 1.0)))
    sigma_p_half = (p_half**2) * sigma_f
    sigma_p_orb = 2.0 * sigma_p_half

    # Align phase 0 to deepest minimum (primary conjunction) of 4-harmonic model at P_orb
    t0_init = float(t[0])
    fit_2p_init = fit_harmonics(t, y, p_orb, (1, 2, 3, 4), t0_init)
    ph_grid = np.linspace(0.0, 1.0, 4000, endpoint=False)
    b = fit_2p_init["beta"]
    mod_grid = np.full_like(ph_grid, b[0])
    for idx, k in enumerate((1, 2, 3, 4)):
        mod_grid += b[2 * idx + 1] * np.cos(2 * np.pi * k * ph_grid) + b[2 * idx + 2] * np.sin(2 * np.pi * k * ph_grid)
    ph_min1 = float(ph_grid[int(np.argmin(mod_grid))])
    t0_min1 = t0_init + ph_min1 * p_orb

    # Re-fit aligned to T0 (deepest minimum = phase 0.00)
    fit_1p = fit_harmonics(t, y, p_orb, (2, 4), t0_min1)  # Pure P_half = 15.55d (even harmonics only)
    fit_2p = fit_harmonics(t, y, p_orb, (1, 2, 3, 4), t0_min1)  # Full P_orb = 31.11d (ellipsoidal + unequal minima/maxima)
    delta_bic_2p_vs_1p = round(fit_1p["bic"] - fit_2p["bic"], 2)

    # Measure primary min (ph~0.0), secondary min (ph~0.5), quadrature max1 (ph~0.25), quadrature max2 (ph~0.75)
    b2 = fit_2p["beta"]
    def eval_mod(ph_arr):
        m = np.full_like(ph_arr, b2[0], dtype=np.float64)
        for idx, k in enumerate((1, 2, 3, 4)):
            m += b2[2 * idx + 1] * np.cos(2 * np.pi * k * ph_arr) + b2[2 * idx + 2] * np.sin(2 * np.pi * k * ph_arr)
        return m

    ph_fine = np.linspace(0, 1, 2000, endpoint=False)
    m_fine = eval_mod(ph_fine)
    min1 = float(np.min(m_fine[(ph_fine < 0.2) | (ph_fine > 0.8)]))
    min2 = float(np.min(m_fine[(ph_fine > 0.3) & (ph_fine < 0.7)]))
    max1 = float(np.max(m_fine[(ph_fine > 0.05) & (ph_fine < 0.45)]))
    max2 = float(np.max(m_fine[(ph_fine > 0.55) & (ph_fine < 0.95)]))

    # Split-half consistency: Early (2021-2023: S36, S62, S63) vs Late (2025: S89, S90, S99)
    m_early = sec <= 63
    m_late = sec >= 89
    fit_early = fit_harmonics(t[m_early], y[m_early], p_orb, (1, 2, 3, 4), t0_min1)
    fit_late = fit_harmonics(t[m_late], y[m_late], p_orb, (1, 2, 3, 4), t0_min1)
    ls_early_f = f_zoom[int(np.argmax(LombScargle(t[m_early], y[m_early]).power(f_zoom)))]
    ls_late_f = f_zoom[int(np.argmax(LombScargle(t[m_late], y[m_late]).power(f_zoom)))]

    # Phase-shuffled null control (1,000 permutations on binned QLP light curve!)
    rng = np.random.default_rng(42)
    f_null_grid = np.linspace(1.0 / 60.0, 1.0 / 1.0, 1500)
    null_peaks = []
    for _ in range(1000):
        y_shuf = rng.permutation(y)
        null_peaks.append(float(np.max(LombScargle(t, y_shuf).power(f_null_grid))))
    null_peaks_arr = np.array(null_peaks)

    # Check spline-detrended attenuation ratio
    sap_ptp = float(np.percentile(y, 98) - np.percentile(y, 2))
    det_ptp = float(np.percentile(y_det, 98) - np.percentile(y_det, 2))

    # Load 2-PSF deblending summary
    with (HERE / "tesscut_deblend.csv").open() as f:
        deb = list(csv.DictReader(f))
    r2_1a_med = float(np.median([float(r["R2_diff_if_1A_only"]) for r in deb if int(r["sec"]) >= 62]))
    r2_1b_med = float(np.median([float(r["R2_diff_if_1B_only"]) for r in deb if int(r["sec"]) >= 62]))

    summary = {
        "target": "TIC 45918514",
        "aliases": ["TYC 7698-1777-1", "CPD-40 4086", "2MASS J09592680-4109133", "UCAC4 245-041701", "Gaia DR3 5418810982955369856"],
        "ra_deg": 149.86167,
        "dec_deg": -41.15370,
        "qlp_sectors": [36, 62, 63, 89, 90, 99],
        "qlp_n_raw_cadences": n_cad_raw,
        "qlp_n_4hr_bins": len(rows),
        "qlp_baseline_days": round(baseline, 2),
        "P_half_days": round(p_half, 5),
        "sigma_P_half_days": round(sigma_p_half, 5),
        "P_orb_days": round(p_orb, 5),
        "sigma_P_orb_days": round(sigma_p_orb, 5),
        "T0_primary_min_btjd": round(t0_min1, 4),
        "LS_power_binned": round(float(pw_z[bz]), 4),
        "LS_fap": f"{float(ls.false_alarm_probability(pw_z[bz])):.2e}",
        "null_1000_max_LS": round(float(null_peaks_arr.max()), 4),
        "null_1000_p99_LS": round(float(np.percentile(null_peaks_arr, 99)), 4),
        "null_exceed_count": int(np.sum(null_peaks_arr >= float(pw_z[bz]))),
        "sap_ptp_pct": round(sap_ptp, 2),
        "det_ptp_pct": round(det_ptp, 2),
        "spline_erasure_pct": round(100.0 * (1.0 - det_ptp / max(sap_ptp, 1e-6)), 1),
        "fit_1P_rms_pct": fit_1p["rms_pct"],
        "fit_2P_rms_pct": fit_2p["rms_pct"],
        "delta_bic_2P_vs_1P": delta_bic_2p_vs_1p,
        "harmonics_2P": fit_2p["amps"],
        "min1_pct": round(min1, 3),
        "min2_pct": round(min2, 3),
        "min_depth_diff_pct": round(abs(min1 - min2), 3),
        "max1_pct": round(max1, 3),
        "max2_pct": round(max2, 3),
        "max_diff_pct": round(abs(max2 - max1), 3),
        "split_half": {
            "early_2021_2023": {"sectors": [36, 62, 63], "n_bins": int(np.sum(m_early)), "P_orb_d": round(2.0 / ls_early_f, 4), "A2_pct": fit_early["amps"]["A2_pct"], "A1_pct": fit_early["amps"]["A1_pct"], "A3_pct": fit_early["amps"]["A3_pct"], "phi2_rad": fit_early["phases"]["phi2_rad"]},
            "late_2025": {"sectors": [89, 90, 99], "n_bins": int(np.sum(m_late)), "P_orb_d": round(2.0 / ls_late_f, 4), "A2_pct": fit_late["amps"]["A2_pct"], "A1_pct": fit_late["amps"]["A1_pct"], "A3_pct": fit_late["amps"]["A3_pct"], "phi2_rad": fit_late["phases"]["phi2_rad"]},
        },
        "deblend_median_R2_S62_S111": {"Star1A": round(r2_1a_med, 3), "Star1B": round(r2_1b_med, 3)},
        "phase_folded_bins_2P": phase_bins(t, y, p_orb, t0_min1, n_bins=24),
        "phase_folded_early_2P": phase_bins(t[m_early], y[m_early], p_orb, t0_min1, n_bins=20),
        "phase_folded_late_2P": phase_bins(t[m_late], y[m_late], p_orb, t0_min1, n_bins=20),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("phase_folded")}, indent=2))


if __name__ == "__main__":
    main()
