#!/usr/bin/env python3
"""Generate 4-panel vector SVG diagnostic figure (<= 100 KB) for CD-40 5673 / TIC 45918514 (11.5-yr Gaia DR4 + TESS)."""

from __future__ import annotations

import csv
from html import escape as _esc
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE.parents[1] / "assets" / "tic-45918514"
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def _poly(xs, ys, x0, y0, w, h, xmin, xmax, ymin, ymax, color, width=1.8, dash="", op=1.0) -> str:
    pts = [f"{x0 + (xv - xmin)/(xmax - xmin)*w:.1f},{y0 + h - (yv - ymin)/(ymax - ymin)*h:.1f}" for xv, yv in zip(xs, ys)]
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-opacity="{op}"{da} points="{" ".join(pts)}"/>'


def _dot(xv, yv, x0, y0, w, h, xmin, xmax, ymin, ymax, r, color, op=0.85) -> str:
    if xv < xmin or xv > xmax or yv < ymin or yv > ymax:
        return ""
    px = x0 + (xv - xmin) / (xmax - xmin) * w
    py = y0 + h - (yv - ymin) / (ymax - ymin) * h
    return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" fill-opacity="{op}"/>'


def _frame(x0, y0, w, h, title, xlabel, ylabel, xmin, xmax, ymin, ymax, xticks, yticks) -> list[str]:
    els = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="4" fill="#111827" stroke="#334155" stroke-width="1"/>',
        f'<text x="{x0 + 6}" y="{y0 - 8}" fill="#f1f5f9" font-size="11.5" font-weight="600">{_esc(title)}</text>',
        f'<text x="{x0 + w / 2:.1f}" y="{y0 + h + 29}" text-anchor="middle" fill="#cbd5e1" font-size="10.5">{_esc(xlabel)}</text>',
        f'<text x="{x0 - 38}" y="{y0 + h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" transform="rotate(-90 {x0 - 38} {y0 + h / 2:.1f})">{_esc(ylabel)}</text>',
    ]
    for xt, xlbl in xticks:
        px = x0 + (xt - xmin) / (xmax - xmin) * w
        els.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0 + h}" stroke="#1e293b" stroke-width="0.8"/>')
        els.append(f'<text x="{px:.1f}" y="{y0 + h + 14}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{_esc(xlbl)}</text>')
    for yt, ylbl in yticks:
        py = y0 + h - (yt - ymin) / (ymax - ymin) * h
        els.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + w}" y2="{py:.1f}" stroke="#1e293b" stroke-width="0.8"/>')
        els.append(f'<text x="{x0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{_esc(ylbl)}</text>')
    return els


def main() -> None:
    s = json.loads((HERE / "summary.json").read_text())
    with (HERE / "qlp_binned_lc.csv").open() as f:
        qrows = list(csv.DictReader(f))
    qt = np.array([float(r["btjd"]) for r in qrows])
    qy = np.array([float(r["sap_rel_pct"]) for r in qrows])
    qd = np.array([float(r["det_rel_pct"]) for r in qrows])

    rp_t, rp_f = [], []
    with (HERE / "gaia_dr4_epoch_phot.csv").open() as f:
        for r in csv.DictReader(f):
            if r["rp_btjd"] and r["rp_flux"]:
                rp_t.append(float(r["rp_btjd"])); rp_f.append(float(r["rp_flux"]))
    rp_t = np.array(rp_t)
    rp_y = (np.array(rp_f) / np.median(rp_f) - 1.0) * 100.0

    porb = float(s["P_orb_days"])
    t0 = float(s["T0_primary_min_btjd"])
    qph = ((qt - t0) / porb) % 1.0
    rph = ((rp_t - t0) / porb) % 1.0

    W, H = 1040, 700
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif;">',
        f'<rect width="{W}" height="{H}" fill="#0b101b"/>',
        f'<text x="{W/2:.0f}" y="27" text-anchor="middle" fill="#f8fafc" font-size="15" font-weight="700">CD-40 5673 (Hen 3-349 / TIC 45918514) · P_orb = {porb:.4f} d Interacting Binary Candidate</text>',
        f'<text x="{W/2:.0f}" y="45" text-anchor="middle" fill="#94a3b8" font-size="11">11.5-Year Phase Lock ({s["joint_baseline_days"]:.0f} d, ~{s["n_orbits_11yr"]:.0f} orbits): Gaia DR4 (2014–2020) + MIT QLP TESS (2021–2025)</text>',
    ]
    pw, ph_box = 435, 245

    # Panel A: Joint 11.5-yr Phase Fold (TESS QLP SAP + Gaia DR4 RP + Spline-Erased QLP)
    x0, y0 = 68, 82
    els.extend(_frame(
        x0, y0, pw, ph_box,
        f"A. 11.5-yr Joint Phase Fold (ΔBIC = +{s['delta_bic_2P_vs_1P']:.1f} for 2P vs P)",
        "Orbital Phase φ (0 = deeper minimum)", "Relative Flux (%)",
        0.0, 1.0, -5.8, 7.4,
        [(0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-4, "-4"), (-2, "-2"), (0, "0"), (2, "+2"), (4, "+4"), (6, "+6")],
    ))
    yz = y0 + ph_box - (0.0 - (-5.8)) / 13.2 * ph_box
    els.append(f'<line x1="{x0}" y1="{yz:.1f}" x2="{x0 + pw}" y2="{yz:.1f}" stroke="#475569" stroke-width="0.9" stroke-dasharray="4,3"/>')
    for i in range(0, len(qph), 3):
        els.append(_dot(qph[i], qd[i], x0, y0, pw, ph_box, 0, 1, -5.8, 7.4, 1.4, "#64748b", 0.30))
        els.append(_dot(qph[i], qy[i], x0, y0, pw, ph_box, 0, 1, -5.8, 7.4, 1.8, "#38bdf8", 0.40))
    for xv, yv in zip(rph, rp_y):
        els.append(_dot(xv, yv, x0, y0, pw, ph_box, 0, 1, -5.8, 7.4, 2.3, "#fb7185", 0.65))
    bt = np.array(s["phase_bins_tess"])
    els.append(_poly(bt[:, 0], bt[:, 1], x0, y0, pw, ph_box, 0, 1, -5.8, 7.4, "#facc15", 2.2))
    els.append(f'<text x="{x0 + 8}" y="{y0 + 16}" fill="#facc15" font-size="9.5">━ TESS QLP SAP 2021–25 (Min1 {s["min1_pct"]:.2f}% vs Min2 {s["min2_pct"]:.2f}%)</text>')
    els.append(f'<text x="{x0 + 8}" y="{y0 + 29}" fill="#fb7185" font-size="9.5">● Gaia DR4 RP 2014–20 (Δφ₂={s["dphi2_gaia_rp_vs_tess_rad"]:.3f} rad over 11.5 yr)</text>')
    els.append(f'<text x="{x0 + 8}" y="{y0 + 42}" fill="#94a3b8" font-size="9.5">● QLP Detrended (spline erased {s["spline_erasure_pct"]}% of wave)</text>')

    # Panel B: Chromatic Gaia DR4 Orbital Wave (BP vs G vs RP — 1.89x Red-Rising!)
    x0, y0 = 578, 82
    els.extend(_frame(
        x0, y0, pw, ph_box,
        f"B. Gaia DR4 Chromatic Wave (A₂ rises {s['chromatic_A2_ratio_RP_over_BP']:.2f}× BP→RP!)",
        "Orbital Phase φ (shared 31.1089 d ephemeris)", "Relative Gaia Flux (%)",
        0.0, 1.0, -5.0, 7.2,
        [(0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-4, "-4"), (-2, "-2"), (0, "0"), (2, "+2"), (4, "+4"), (6, "+6")],
    ))
    yz = y0 + ph_box - (0.0 - (-5.0)) / 12.2 * ph_box
    els.append(f'<line x1="{x0}" y1="{yz:.1f}" x2="{x0 + pw}" y2="{yz:.1f}" stroke="#475569" stroke-width="0.9" stroke-dasharray="4,3"/>')
    for key, col, lbl in [
        ("phase_bins_gaia_bp", "#60a5fa", f"Gaia BP (0.50 μm): A₂ = {s['chromatic_harmonics']['Gaia_BP']['A2_pct']:.2f}%"),
        ("phase_bins_gaia_g", "#34d399", f"Gaia G  (0.62 μm): A₂ = {s['chromatic_harmonics']['Gaia_G']['A2_pct']:.2f}%"),
        ("phase_bins_gaia_rp", "#f43f5e", f"Gaia RP (0.77 μm): A₂ = {s['chromatic_harmonics']['Gaia_RP']['A2_pct']:.2f}%"),
    ]:
        arr = np.array(s[key])
        els.append(_poly(arr[:, 0], arr[:, 1], x0, y0, pw, ph_box, 0, 1, -5.0, 7.2, col, 2.2))
        for xv, yv, _ in arr:
            els.append(_dot(xv, yv, x0, y0, pw, ph_box, 0, 1, -5.0, 7.2, 2.8, col, 0.95))
    els.append(f'<text x="{x0 + 8}" y="{y0 + 16}" fill="#f43f5e" font-size="9.5">● Gaia RP (0.77 μm): A₂ = {s["chromatic_harmonics"]["Gaia_RP"]["A2_pct"]:.2f}% (cool donor dominates)</text>')
    els.append(f'<text x="{x0 + 8}" y="{y0 + 29}" fill="#34d399" font-size="9.5">● Gaia G  (0.62 μm): A₂ = {s["chromatic_harmonics"]["Gaia_G"]["A2_pct"]:.2f}%</text>')
    els.append(f'<text x="{x0 + 8}" y="{y0 + 42}" fill="#60a5fa" font-size="9.5">● Gaia BP (0.50 μm): A₂ = {s["chromatic_harmonics"]["Gaia_BP"]["A2_pct"]:.2f}% (16.5kK B star dilutes)</text>')

    # Panel C: Chromatic A2 Scaling vs Flat Control Star 1B + Split-Half
    x0, y0 = 68, 402
    els.extend(_frame(
        x0, y0, pw, ph_box,
        "C. Wavelength Scaling & Neighbor Control (Star 1B = 0.35%)",
        "Effective Wavelength (μm)", "Ellipsoidal A₂ / Photometric RMS (%)",
        0.44, 0.86, 0.0, 4.4,
        [(0.50, "0.50"), (0.60, "0.60"), (0.70, "0.70"), (0.80, "0.80")],
        [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4")],
    ))
    w1a = [0.504, 0.622, 0.773, 0.786]
    a2_1a = [s["chromatic_harmonics"]["Gaia_BP"]["A2_pct"], s["chromatic_harmonics"]["Gaia_G"]["A2_pct"], s["chromatic_harmonics"]["Gaia_RP"]["A2_pct"], s["chromatic_harmonics"]["TESS_QLP"]["A2_pct"]]
    w1b = [0.504, 0.622, 0.773]
    r1b = [0.49, 0.35, 0.37]
    els.append(_poly(w1a, a2_1a, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 4.4, "#f43f5e", 2.4))
    els.append(_poly(w1b, r1b, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 4.4, "#94a3b8", 1.8, dash="5,3"))
    for xv, yv, lbl in zip(w1a, a2_1a, ["BP", "G", "RP", "TESS"]):
        els.append(_dot(xv, yv, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 4.4, 4.5, "#f43f5e", 1.0))
        px = x0 + (xv - 0.44) / 0.42 * pw
        py = y0 + ph_box - yv / 4.4 * ph_box
        dy_t = -10 if lbl != "TESS" else 16
        els.append(f'<text x="{px:.1f}" y="{py + dy_t:.1f}" text-anchor="middle" fill="#fecdd3" font-size="9.5">{lbl} {yv:.2f}%</text>')
    for xv, yv in zip(w1b, r1b):
        els.append(_dot(xv, yv, x0, y0, pw, ph_box, 0.44, 0.86, 0.0, 4.4, 3.8, "#94a3b8", 1.0))
    els.append(f'<text x="{x0 + 8}" y="{y0 + 18}" fill="#f43f5e" font-size="9.5">● CD-40 5673 (16.5kK B + Hα −2.85 Å; 2-PSF R²={s["deblend_median_R2_S62_S111"]["Star1A"]:.3f})</text>')
    els.append(f'<text x="{x0 + 8}" y="{y0 + 32}" fill="#94a3b8" font-size="9.5">● Control Star 1B (16.3″ SW; 609 Gaia obs, flat 0.35%)</text>')

    # Panel D: Joint 11.5-yr Lomb-Scargle Periodogram vs 1,000x Shuffled Null
    x0, y0 = 578, 402
    els.extend(_frame(
        x0, y0, pw, ph_box,
        "D. Joint 11.5-yr Lomb-Scargle & 1,000× Shuffled Null",
        "Period (days)", "Lomb-Scargle Power",
        2.0, 45.0, 0.0, 1.02,
        [(5, "5"), (10, "10"), (15, "15"), (20, "20"), (30, "30"), (40, "40")],
        [(0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
    ))
    T_j = np.concatenate([rp_t, qt])
    Y_j = np.concatenate([rp_y / np.std(rp_y), qy / np.std(qy)])
    f_plot = np.linspace(1.0 / 45.0, 1.0 / 2.0, 900)
    p_plot = 1.0 / f_plot
    pw_plot = LombScargle(T_j, Y_j).power(f_plot)
    els.append(_poly(p_plot[::-1], pw_plot[::-1], x0, y0, pw, ph_box, 2.0, 45.0, 0.0, 1.02, "#34d399", 1.6))
    yn = y0 + ph_box - s["null_1000_max_LS"] / 1.02 * ph_box
    els.append(f'<line x1="{x0}" y1="{yn:.1f}" x2="{x0 + pw}" y2="{yn:.1f}" stroke="#f43f5e" stroke-width="1.3" stroke-dasharray="5,3"/>')
    xo = x0 + (13.7 - 2.0) / 43.0 * pw
    els.append(f'<line x1="{xo:.1f}" y1="{y0}" x2="{xo:.1f}" y2="{y0 + ph_box}" stroke="#94a3b8" stroke-width="1.0" stroke-dasharray="2,3"/>')
    els.append(f'<text x="{x0 + 165}" y="{y0 + 18}" fill="#34d399" font-size="9.5">Joint peak: P/2 = {s["P_half_days"]:.4f} d (LS={s["joint_LS_power"]:.3f})</text>')
    els.append(f'<text x="{x0 + 165}" y="{y0 + 32}" fill="#f43f5e" font-size="9.5">1,000× shuffled null max = {s["null_1000_max_LS"]:.3f} (0/1000)</text>')
    els.append(f'<text x="{x0 + 165}" y="{y0 + 46}" fill="#94a3b8" font-size="9.5">TESS 13.7 d orbit (dashed) excluded</text>')

    els.append("</svg>")
    svg_text = "\n".join(els)
    ET.fromstring(svg_text)  # Fail loudly if any XML syntax error is ever introduced
    out_svg = ASSET_DIR / "figure.svg"
    out_svg.write_text(svg_text)
    print(f"Saved {out_svg} ({out_svg.stat().st_size / 1024:.1f} KB, XML verified)")


if __name__ == "__main__":
    main()
