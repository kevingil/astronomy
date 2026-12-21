#!/usr/bin/env python3
"""Generate publication-grade 4-panel vector SVG diagnostic figure (<= 50 KB) for TIC 45918514."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE.parents[1] / "assets" / "tic-45918514"
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def _polyline(xs, ys, x0, y0, w, h, xmin, xmax, ymin, ymax, color, width=1.6, dash="", opacity=1.0) -> str:
    pts = []
    for xv, yv in zip(xs, ys):
        px = x0 + (xv - xmin) / (xmax - xmin) * w
        py = y0 + h - (yv - ymin) / (ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}"{da} points="{" ".join(pts)}"/>'


def _circle(xv, yv, x0, y0, w, h, xmin, xmax, ymin, ymax, r, color, opacity=0.85) -> str:
    px = x0 + (xv - xmin) / (xmax - xmin) * w
    py = y0 + h - (yv - ymin) / (ymax - ymin) * h
    return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" fill-opacity="{opacity}"/>'


def _panel_frame(x0, y0, w, h, title, xlabel, ylabel, xmin, xmax, ymin, ymax, xticks, yticks) -> list[str]:
    els = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="4" fill="#111827" stroke="#334155" stroke-width="1"/>',
        f'<text x="{x0 + 6}" y="{y0 - 8}" fill="#f1f5f9" font-size="12" font-weight="600">{title}</text>',
        f'<text x="{x0 + w / 2:.1f}" y="{y0 + h + 30}" text-anchor="middle" fill="#cbd5e1" font-size="11">{xlabel}</text>',
        f'<text x="{x0 - 38}" y="{y0 + h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" transform="rotate(-90 {x0 - 38} {y0 + h / 2:.1f})">{ylabel}</text>',
    ]
    for xt, xlbl in xticks:
        px = x0 + (xt - xmin) / (xmax - xmin) * w
        els.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0 + h}" stroke="#1e293b" stroke-width="0.8"/>')
        els.append(f'<text x="{px:.1f}" y="{y0 + h + 15}" text-anchor="middle" fill="#94a3b8" font-size="10">{xlbl}</text>')
    for yt, ylbl in yticks:
        py = y0 + h - (yt - ymin) / (ymax - ymin) * h
        els.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + w}" y2="{py:.1f}" stroke="#1e293b" stroke-width="0.8"/>')
        els.append(f'<text x="{x0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{ylbl}</text>')
    return els


def main() -> None:
    s = json.loads((HERE / "summary.json").read_text())
    with (HERE / "qlp_binned_lc.csv").open() as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["btjd"]) for r in rows])
    y = np.array([float(r["sap_rel_pct"]) for r in rows])
    yd = np.array([float(r["det_rel_pct"]) for r in rows])
    porb = float(s["P_orb_days"])
    t0 = float(s["T0_primary_min_btjd"])
    ph = ((t - t0) / porb) % 1.0

    W, H = 1040, 700
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif;">',
        f'<rect width="{W}" height="{H}" fill="#0b101b"/>',
        f'<text x="{W/2:.0f}" y="28" text-anchor="middle" fill="#f8fafc" font-size="15.5" font-weight="700">TIC 45918514 (TYC 7698-1777-1) · P_orb = {porb:.4f} d Composite Ellipsoidal Binary Candidate</text>',
        f'<text x="{W/2:.0f}" y="46" text-anchor="middle" fill="#94a3b8" font-size="11">6-Sector MIT QLP SAP ({s["qlp_n_raw_cadences"]:,} cadences, {s["qlp_baseline_days"]:.0f} d) + Independent Gaia DR3 Chromatic RMS &amp; 2-PSF Deblending</text>',
    ]

    pw, ph_box = 435, 245

    # Panel A: Phase-folded QLP SAP vs Spline-erased Detrended
    x0, y0 = 68, 82
    els.extend(_panel_frame(
        x0, y0, pw, ph_box,
        f"A. MIT QLP Phase Fold (ΔBIC = +{s['delta_bic_2P_vs_1P']:.0f} for 2P vs P)",
        "Orbital Phase φ (0 = deeper minimum)", "Relative TESS Flux (%)",
        0.0, 1.0, -5.5, 6.0,
        [(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-4, "-4"), (-2, "-2"), (0, "0"), (2, "+2"), (4, "+4")],
    ))
    y_zero = y0 + ph_box - (0.0 - (-5.5)) / 11.5 * ph_box
    els.append(f'<line x1="{x0}" y1="{y_zero:.1f}" x2="{x0 + pw}" y2="{y_zero:.1f}" stroke="#475569" stroke-width="0.9" stroke-dasharray="4,3"/>')
    # Subsample raw 4-hr bins lightly for compact SVG size
    for i in range(0, len(ph), 2):
        els.append(_circle(ph[i], yd[i], x0, y0, pw, ph_box, 0, 1, -5.5, 6.0, 1.6, "#64748b", 0.35))
        els.append(_circle(ph[i], y[i], x0, y0, pw, ph_box, 0, 1, -5.5, 6.0, 2.0, "#38bdf8", 0.45))
    ba = np.array(s["phase_folded_bins_2P"])
    els.append(_polyline(ba[:, 0], ba[:, 1], x0, y0, pw, ph_box, 0, 1, -5.5, 6.0, "#facc15", 2.2))
    for xv, yv, _ in ba:
        els.append(_circle(xv, yv, x0, y0, pw, ph_box, 0, 1, -5.5, 6.0, 3.0, "#facc15", 0.95))
    els.append(f'<text x="{x0 + 10}" y="{y0 + 18}" fill="#facc15" font-size="10">● QLP SAP median (Min1 {s["min1_pct"]:.2f}% vs Min2 {s["min2_pct"]:.2f}%)</text>')
    els.append(f'<text x="{x0 + 10}" y="{y0 + 32}" fill="#94a3b8" font-size="10">● QLP Detrended (spline erased {s["spline_erasure_pct"]}% of wave)</text>')

    # Panel B: Split-Half Phase Coherence (2021-2023 vs 2025)
    x0, y0 = 578, 82
    els.extend(_panel_frame(
        x0, y0, pw, ph_box,
        "B. Split-Half Coherence Across 1,788 Days (~57 Orbits)",
        "Orbital Phase φ (shared ephemeris)", "Relative TESS Flux (%)",
        0.0, 1.0, -5.0, 5.8,
        [(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-4, "-4"), (-2, "-2"), (0, "0"), (2, "+2"), (4, "+4")],
    ))
    y_zero = y0 + ph_box - (0.0 - (-5.0)) / 10.8 * ph_box
    els.append(f'<line x1="{x0}" y1="{y_zero:.1f}" x2="{x0 + pw}" y2="{y_zero:.1f}" stroke="#475569" stroke-width="0.9" stroke-dasharray="4,3"/>')
    be = np.array(s["phase_folded_early_2P"])
    bl = np.array(s["phase_folded_late_2P"])
    els.append(_polyline(be[:, 0], be[:, 1], x0, y0, pw, ph_box, 0, 1, -5.0, 5.8, "#60a5fa", 2.1))
    els.append(_polyline(bl[:, 0], bl[:, 1], x0, y0, pw, ph_box, 0, 1, -5.0, 5.8, "#f97316", 2.1))
    for xv, yv, _ in be:
        els.append(_circle(xv, yv, x0, y0, pw, ph_box, 0, 1, -5.0, 5.8, 3.0, "#60a5fa", 0.95))
    for xv, yv, _ in bl:
        els.append(_circle(xv, yv, x0, y0, pw, ph_box, 0, 1, -5.0, 5.8, 3.0, "#f97316", 0.95))
    els.append(f'<text x="{x0 + 10}" y="{y0 + 18}" fill="#60a5fa" font-size="10">● Early 2021–2023 (S36, S62, S63; A2={s["split_half"]["early_2021_2023"]["A2_pct"]:.2f}%)</text>')
    els.append(f'<text x="{x0 + 10}" y="{y0 + 32}" fill="#f97316" font-size="10">● Late 2025 (S89, S90, S99; A2={s["split_half"]["late_2025"]["A2_pct"]:.2f}%)</text>')

    # Panel C: Independent Gaia DR3 Chromatic RMS vs Control Star 1B
    x0, y0 = 68, 402
    els.extend(_panel_frame(
        x0, y0, pw, ph_box,
        "C. Independent Gaia DR3 Chromatic RMS (Red > Blue)",
        "Effective Wavelength (μm)", "Photometric RMS (%)",
        0.44, 0.86, 0.0, 3.6,
        [(0.50, "0.50"), (0.60, "0.60"), (0.70, "0.70"), (0.80, "0.80")],
        [(0, "0"), (1, "1"), (2, "2"), (3, "3")],
    ))
    w1a = [0.504, 0.622, 0.773, 0.786]
    r1a = [1.47, 2.21, 2.69, 2.86]
    w1b = [0.504, 0.622, 0.773]
    r1b = [0.49, 0.35, 0.37]
    els.append(_polyline(w1a, r1a, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 3.6, "#f43f5e", 2.4))
    els.append(_polyline(w1b, r1b, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 3.6, "#94a3b8", 1.8, dash="5,3"))
    for xv, yv, lbl in zip(w1a, r1a, ["BP 1.47%", "G 2.21%", "RP 2.69%", "TESS 2.86%"]):
        els.append(_circle(xv, yv, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 3.6, 4.5, "#f43f5e", 1.0))
        px = x0 + (xv - 0.44) / 0.42 * pw
        py = y0 + ph_box - yv / 3.6 * ph_box
        dy_t = -10 if lbl != "TESS 2.86%" else 16
        els.append(f'<text x="{px:.1f}" y="{py + dy_t:.1f}" text-anchor="middle" fill="#fecdd3" font-size="9.5">{lbl}</text>')
    for xv, yv in zip(w1b, r1b):
        els.append(_circle(xv, yv, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 3.6, 3.8, "#94a3b8", 1.0))
    els.append(f'<text x="{x0 + 10}" y="{y0 + 18}" fill="#f43f5e" font-size="10">● TIC 45918514 (B−V=+0.28, V−K=+2.18; 603 Gaia obs)</text>')
    els.append(f'<text x="{x0 + 10}" y="{y0 + 32}" fill="#94a3b8" font-size="10">● Control Star 1B (16.3″ SW; 609 Gaia obs, flat 0.35%)</text>')

    # Panel D: Lomb-Scargle Periodogram vs 1,000-Trial Phase-Shuffle Null
    x0, y0 = 578, 402
    els.extend(_panel_frame(
        x0, y0, pw, ph_box,
        "D. Lomb-Scargle Periodogram & 1,000× Shuffled Null",
        "Period (days)", "Lomb-Scargle Power",
        2.0, 45.0, 0.0, 1.02,
        [(5, "5"), (10, "10"), (15, "15"), (20, "20"), (30, "30"), (40, "40")],
        [(0.0, "0.0"), (0.25, "0.25"), (0.50, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
    ))
    f_plot = np.linspace(1.0 / 45.0, 1.0 / 2.0, 900)
    p_plot = 1.0 / f_plot
    pw_plot = LombScargle(t, y).power(f_plot)
    els.append(_polyline(p_plot[::-1], pw_plot[::-1], x0, y0, pw, ph_box, 2.0, 45.0, 0.0, 1.02, "#34d399", 1.6))
    y_null = y0 + ph_box - s["null_1000_max_LS"] / 1.02 * ph_box
    els.append(f'<line x1="{x0}" y1="{y_null:.1f}" x2="{x0 + pw}" y2="{y_null:.1f}" stroke="#f43f5e" stroke-width="1.3" stroke-dasharray="5,3"/>')
    x_orb = x0 + (13.7 - 2.0) / 43.0 * pw
    els.append(f'<line x1="{x_orb:.1f}" y1="{y0}" x2="{x_orb:.1f}" y2="{y0 + ph_box}" stroke="#94a3b8" stroke-width="1.0" stroke-dasharray="2,3"/>')
    els.append(f'<text x="{x0 + 175}" y="{y0 + 18}" fill="#34d399" font-size="10">Peak: P/2 = {s["P_half_days"]:.4f} d (pow={s["LS_power_binned"]:.3f})</text>')
    els.append(f'<text x="{x0 + 175}" y="{y0 + 32}" fill="#f43f5e" font-size="10">1,000× shuffled null max = {s["null_1000_max_LS"]:.3f} (0/1000 exceed)</text>')
    els.append(f'<text x="{x0 + 175}" y="{y0 + 46}" fill="#94a3b8" font-size="10">2-PSF diff R² (S62–S111): 1A={s["deblend_median_R2_S62_S111"]["Star1A"]:.3f} vs 1B={s["deblend_median_R2_S62_S111"]["Star1B"]:.3f}</text>')

    els.append("</svg>")
    out_svg = ASSET_DIR / "figure.svg"
    out_svg.write_text("\n".join(els))
    print(f"Saved {out_svg} ({out_svg.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
