#!/usr/bin/env python3
"""Reproducible 11.5-year joint Gaia DR4 (2014-2020) + TESS MIT QLP (2021-2025) ellipsoidal binary analysis for CD-40 5673 / TIC 45918514."""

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
    amps, phases = {}, {}
    for idx, k in enumerate(orders):
        c, s = float(beta[2 * idx + 1]), float(beta[2 * idx + 2])
        amps[f"A{k}_pct"] = round(math.hypot(c, s), 4)
        phases[f"phi{k}_rad"] = round(math.atan2(s, c), 4)
    return {"beta": beta.tolist(), "rms_pct": round(float(np.std(resid)), 4), "bic": round(bic, 2), "amps": amps, "phases": phases}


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
    # 1. Load 4-hour binned MIT QLP SAP & detrended light curves
    with (HERE / "qlp_binned_lc.csv").open() as f:
        qrows = list(csv.DictReader(f))
    qt = np.array([float(r["btjd"]) for r in qrows], dtype=np.float64)
    qy = np.array([float(r["sap_rel_pct"]) for r in qrows], dtype=np.float64)
    qdet = np.array([float(r["det_rel_pct"]) for r in qrows], dtype=np.float64)
    qsec = np.array([int(r["sector"]) for r in qrows], dtype=np.int32)
    n_cad_raw = sum(int(r["n_cad"]) for r in qrows)

    # 2. Load 132 Gaia DR4 epoch-photometry transits (BP, G, RP)
    g_t, g_f, bp_t, bp_f, rp_t, rp_f = [], [], [], [], [], []
    with (HERE / "gaia_dr4_epoch_phot.csv").open() as f:
        for r in csv.DictReader(f):
            if r["g_btjd"] and r["g_flux"]:
                g_t.append(float(r["g_btjd"])); g_f.append(float(r["g_flux"]))
            if r["bp_btjd"] and r["bp_flux"]:
                bp_t.append(float(r["bp_btjd"])); bp_f.append(float(r["bp_flux"]))
            if r["rp_btjd"] and r["rp_flux"]:
                rp_t.append(float(r["rp_btjd"])); rp_f.append(float(r["rp_flux"]))
    g_t, g_y = np.array(g_t), (np.array(g_f) / np.median(g_f) - 1.0) * 100.0
    bp_t, bp_y = np.array(bp_t), (np.array(bp_f) / np.median(bp_f) - 1.0) * 100.0
    rp_t, rp_y = np.array(rp_t), (np.array(rp_f) / np.median(rp_f) - 1.0) * 100.0

    # 3. Joint 11.5-year Gaia DR4 RP + TESS QLP period fit (normalized to unit RMS so neither dominates)
    T_joint = np.concatenate([rp_t, qt])
    Y_joint = np.concatenate([rp_y / np.std(rp_y), qy / np.std(qy)])
    f_zoom = np.linspace(1.0 / 15.70, 1.0 / 15.40, 40000)
    ls_j = LombScargle(T_joint, Y_joint)
    pw_j = ls_j.power(f_zoom)
    bj = int(np.argmax(pw_j))
    f_best = float(f_zoom[bj])
    p_half = 1.0 / f_best
    p_orb = 2.0 * p_half
    joint_baseline = float(T_joint.max() - T_joint.min())
    sigma_f = 1.0 / (joint_baseline * math.sqrt(max(len(T_joint) * float(pw_j[bj]), 1.0)))
    sigma_p_orb = 2.0 * (p_half**2) * sigma_f

    # TESS-only LS & 1,000-trial phase-shuffle null control
    ls_t = LombScargle(qt, qy)
    pw_t = ls_t.power(f_zoom)
    bt = int(np.argmax(pw_t))
    rng = np.random.default_rng(42)
    f_null = np.linspace(1.0 / 60.0, 1.0 / 1.0, 1500)
    null_max = float(max(np.max(LombScargle(qt, rng.permutation(qy)).power(f_null)) for _ in range(1000)))

    # Align phase 0 to deepest minimum in TESS 4-harmonic fit at joint P_orb
    t0_init = float(qt[0])
    fit0 = fit_harmonics(qt, qy, p_orb, (1, 2, 3, 4), t0_init)
    ph_g = np.linspace(0.0, 1.0, 4000, endpoint=False)
    b0 = fit0["beta"]
    mg = np.full_like(ph_g, b0[0])
    for idx, k in enumerate((1, 2, 3, 4)):
        mg += b0[2 * idx + 1] * np.cos(2 * np.pi * k * ph_g) + b0[2 * idx + 2] * np.sin(2 * np.pi * k * ph_g)
    t0_min1 = t0_init + float(ph_g[int(np.argmin(mg))]) * p_orb

    # TESS 2P vs P ΔBIC test (unequal minima / maxima)
    fit_1p = fit_harmonics(qt, qy, p_orb, (2, 4), t0_min1)
    fit_2p = fit_harmonics(qt, qy, p_orb, (1, 2, 3, 4), t0_min1)
    delta_bic = round(fit_1p["bic"] - fit_2p["bic"], 2)

    b2 = fit_2p["beta"]
    m_fine = np.full_like(ph_g, b2[0])
    for idx, k in enumerate((1, 2, 3, 4)):
        m_fine += b2[2 * idx + 1] * np.cos(2 * np.pi * k * ph_g) + b2[2 * idx + 2] * np.sin(2 * np.pi * k * ph_g)
    min1 = float(np.min(m_fine[(ph_g < 0.2) | (ph_g > 0.8)]))
    min2 = float(np.min(m_fine[(ph_g > 0.3) & (ph_g < 0.7)]))
    max1 = float(np.max(m_fine[(ph_g > 0.05) & (ph_g < 0.45)]))
    max2 = float(np.max(m_fine[(ph_g > 0.55) & (ph_g < 0.95)]))

    # Chromatic 2-harmonic fits at shared 11.5-yr ephemeris (Gaia BP, G, RP & TESS!)
    chrom = {}
    for nm, ti, yi in [("Gaia_BP", bp_t, bp_y), ("Gaia_G", g_t, g_y), ("Gaia_RP", rp_t, rp_y), ("TESS_QLP", qt, qy)]:
        fh = fit_harmonics(ti, yi, p_orb, (1, 2), t0_min1)
        chrom[nm] = {
            "n": int(len(ti)),
            "A1_pct": fh["amps"]["A1_pct"],
            "A2_pct": fh["amps"]["A2_pct"],
            "phi2_rad": fh["phases"]["phi2_rad"],
            "resid_rms_pct": fh["rms_pct"],
        }

    # Split-half TESS coherence
    m_e = qsec <= 63
    m_l = qsec >= 89
    fe = fit_harmonics(qt[m_e], qy[m_e], p_orb, (1, 2), t0_min1)
    fl = fit_harmonics(qt[m_l], qy[m_l], p_orb, (1, 2), t0_min1)

    # Spline detrend erasure & 2-PSF deblending
    sap_ptp = float(np.percentile(qy, 98) - np.percentile(qy, 2))
    det_ptp = float(np.percentile(qdet, 98) - np.percentile(qdet, 2))
    with (HERE / "tesscut_deblend.csv").open() as f:
        deb = list(csv.DictReader(f))
    r2_1a = float(np.median([float(r["R2_diff_if_1A_only"]) for r in deb if int(r["sec"]) >= 62]))
    r2_1b = float(np.median([float(r["R2_diff_if_1B_only"]) for r in deb if int(r["sec"]) >= 62]))

    # Circular phase difference |phi2_RP - phi2_TESS|
    dphi_gaia_tess = abs((chrom["Gaia_RP"]["phi2_rad"] - chrom["TESS_QLP"]["phi2_rad"] + math.pi) % (2 * math.pi) - math.pi)
    dphi_split = abs((fe["phases"]["phi2_rad"] - fl["phases"]["phi2_rad"] + math.pi) % (2 * math.pi) - math.pi)

    summary = {
        "target": "CD-40 5673 (Hen 3-349 / TIC 45918514)",
        "gaia_dr4_id": "5418810982964885632",
        "gaia_dr3_id": "5418810982955369856",
        "ra_deg": 149.86167,
        "dec_deg": -41.15370,
        "joint_baseline_days": round(joint_baseline, 1),
        "joint_baseline_years": round(joint_baseline / 365.25, 2),
        "n_orbits_11yr": round(joint_baseline / p_orb, 1),
        "P_half_days": round(p_half, 6),
        "P_orb_days": round(p_orb, 6),
        "sigma_P_orb_days": round(sigma_p_orb, 5),
        "T0_primary_min_btjd": round(t0_min1, 4),
        "joint_LS_power": round(float(pw_j[bj]), 4),
        "tess_LS_power": round(float(pw_t[bt]), 4),
        "null_1000_max_LS": round(null_max, 4),
        "qlp_n_raw_cadences": n_cad_raw,
        "qlp_n_4hr_bins": len(qrows),
        "sap_ptp_pct": round(sap_ptp, 2),
        "det_ptp_pct": round(det_ptp, 2),
        "spline_erasure_pct": round(100.0 * (1.0 - det_ptp / max(sap_ptp, 1e-6)), 1),
        "delta_bic_2P_vs_1P": delta_bic,
        "min1_pct": round(min1, 3),
        "min2_pct": round(min2, 3),
        "min_depth_diff_pct": round(abs(min1 - min2), 3),
        "max1_pct": round(max1, 3),
        "max2_pct": round(max2, 3),
        "chromatic_A2_ratio_RP_over_BP": round(chrom["Gaia_RP"]["A2_pct"] / max(chrom["Gaia_BP"]["A2_pct"], 1e-6), 2),
        "dphi2_gaia_rp_vs_tess_rad": round(dphi_gaia_tess, 4),
        "dphi2_tess_split_half_rad": round(dphi_split, 4),
        "chromatic_harmonics": chrom,
        "deblend_median_R2_S62_S111": {"Star1A": round(r2_1a, 3), "Star1B": round(r2_1b, 3)},
        "phase_bins_tess": phase_bins(qt, qy, p_orb, t0_min1, 24),
        "phase_bins_gaia_bp": phase_bins(bp_t, bp_y, p_orb, t0_min1, 14),
        "phase_bins_gaia_g": phase_bins(g_t, g_y, p_orb, t0_min1, 14),
        "phase_bins_gaia_rp": phase_bins(rp_t, rp_y, p_orb, t0_min1, 14),
        "phase_bins_early": phase_bins(qt[m_e], qy[m_e], p_orb, t0_min1, 18),
        "phase_bins_late": phase_bins(qt[m_l], qy[m_l], p_orb, t0_min1, 18),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("phase_bins")}, indent=2))


if __name__ == "__main__":
    main()
