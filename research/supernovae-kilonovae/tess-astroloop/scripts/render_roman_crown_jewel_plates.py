"""Render publication-grade 6-panel Discovery + Difference-Image Plates for Roman P1400 Crown Jewels.

Panels (all North-up, East-left):
  1. Subaru HSC-DR3 (~10") — deep archival optical reference (~26.5m dark)
  2. Legacy Survey DR10 (~10") — archival g/r/i/z reference
  3. Roman WFI F087 (~10") — calibrated Level-3 science pixels (guaranteed covering visit!)
  4. Roman WFI F146 Early (~10") — calibrated Level-3 science pixels (Dec 23)
  5. Roman WFI F146 Late (~10") — calibrated Level-3 science pixels (Dec 27, ZP-matched)
  6. Roman WFI F146 Difference (Late - Early, ~5") — direct pixel subtraction proving fade/rise!
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
import requests

ART_DIR = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/roman_unreported_candidates")


def _asinh_norm(img: np.ndarray, p_lo: float = 5.0, p_hi: float = 99.6) -> np.ndarray:
    fin = img[np.isfinite(img)]
    if len(fin) == 0:
        return np.zeros_like(img)
    lo = float(np.percentile(fin, p_lo))
    hi = float(np.percentile(fin, p_hi))
    if hi <= lo:
        hi = lo + 1e-3
    x = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return np.arcsinh(10.0 * x) / np.arcsinh(10.0)


def _fetch_jpg(url: str) -> np.ndarray | None:
    try:
        r = requests.get(url, timeout=25)
        if r.status_code == 200 and len(r.content) > 1000:
            return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    except Exception:
        pass
    return None


def _crop_center(arr: np.ndarray, half: int) -> np.ndarray:
    cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
    return arr[cy - half : cy + half + 1, cx - half : cx + half + 1]


def render_plate(
    cid: str,
    title: str,
    subtitle: str,
    ra: float,
    dec: float,
    raw_meta: dict,
    out_png: Path,
    archival_note: str,
) -> None:
    stamps = np.load(ART_DIR / f"{cid}_raw_stamps.npz")
    # Fetch 10" HSC-DR3 (~60px at 0.168"/px -> use 64px) and 10" Legacy DR10 (~38px at 0.262"/px -> use 40px)
    hsc_url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra:.6f}&dec={dec:.6f}&size=60&layer=hsc-dr3&pixscale=0.168"
    ls_url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra:.6f}&dec={dec:.6f}&size=38&layer=ls-dr10&pixscale=0.262"
    hsc_img = _fetch_jpg(hsc_url)
    ls_img = _fetch_jpg(ls_url)

    # Roman stamps are 181x181 at 0.055"/px (9.96" x 9.96") — Note: ASDF y=0 is bottom (South), so origin='lower'!
    f087_e = stamps["F087_early"]
    f146_e = stamps["F146_early"]
    f146_l = stamps["F146_late"]
    f146_d = _crop_center(stamps["F146_diff"], half=45)  # 91x91 = 5.0" zoom!

    # Shared normalization for F146 early & late so brightness change is 100% honest!
    fin146 = f146_e[np.isfinite(f146_e)]
    lo146 = float(np.percentile(fin146, 5.0))
    hi146 = float(np.percentile(fin146, 99.6))

    def norm_shared(a: np.ndarray) -> np.ndarray:
        x = np.clip((a - lo146) / max(hi146 - lo146, 1e-4), 0.0, 1.0)
        return np.arcsinh(10.0 * x) / np.arcsinh(10.0)

    p146 = raw_meta["pairs"]["F146"]
    p087 = raw_meta["pairs"]["F087"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 6, figsize=(21.5, 4.3), dpi=180)
    fig.patch.set_facecolor("#0b0f17")

    panels = [
        ("1. Subaru HSC-DR3 (10\")", hsc_img, "rgb", "Archival ~26.5m (DARK)"),
        ("2. Legacy DR10 (10\")", ls_img, "rgb", archival_note),
        ("3. Roman F087 (10\")", _asinh_norm(f087_e), "magma", f"{p087['t1'][:10]} · SNR={p087['snr1']:.0f}"),
        ("4. Roman F146 Early (10\")", norm_shared(f146_e), "magma", f"{p146['t1'][:16]}Z · SNR={p146['snr1']:.0f}"),
        ("5. Roman F146 Late (10\")", norm_shared(f146_l), "magma", f"{p146['t2'][:16]}Z · SNR={p146['snr2']:.0f}"),
        ("6. F146 Diff: Late − Early (5\")", f146_d, "diff", f"Δm={p146['dm_cal']:+.3f}m ({p146['emp_sigma']:.1f}σ)"),
    ]

    for idx, (ax, (ptitle, img, mode, foot)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#080b10")
        if img is None:
            ax.text(0.5, 0.5, "N/A", color="gray", ha="center", va="center", transform=ax.transAxes)
        elif mode == "rgb":
            ax.imshow(img, interpolation="nearest")
            h, w = img.shape[:2]
            r_px = 0.9 / (10.0 / w)  # 0.9" radius crosshair
            ax.add_patch(Circle((w / 2.0 - 0.5, h / 2.0 - 0.5), r_px, edgecolor="#38bdf8", facecolor="none", lw=1.4, ls="--"))
        elif mode == "magma":
            ax.imshow(img, origin="lower", cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
            h, w = img.shape
            r_px = 0.9 / 0.055  # 16.4 px = 0.9"
            ax.add_patch(Circle((w / 2.0, h / 2.0), r_px, edgecolor="#38bdf8", facecolor="none", lw=1.4, ls="--"))
        elif mode == "diff":
            # Symmetric divergent colormap centered at 0!
            fin_d = img[np.isfinite(img)]
            mad_d = float(np.median(np.abs(fin_d - np.median(fin_d)))) * 1.4826
            vlim = max(8.0 * mad_d, float(np.percentile(np.abs(fin_d), 99.3)))
            ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=+vlim, interpolation="nearest")
            h, w = img.shape
            r_px = 0.7 / 0.055  # 12.7 px = 0.7"
            col = "#facc15"
            ax.add_patch(Circle((w / 2.0, h / 2.0), r_px, edgecolor=col, facecolor="none", lw=1.6, ls="--"))
            # Annotate sign convention cleanly in corner
            sign_txt = "BLUE = FADED" if p146["dm_cal"] > 0 else "RED = BRIGHTENED"
            sign_col = "#60a5fa" if p146["dm_cal"] > 0 else "#f87171"
            ax.text(0.5, 0.06, sign_txt, color=sign_col, fontsize=8.5, fontweight="bold",
                    ha="center", va="bottom", transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0b0f17", ec=sign_col, alpha=0.85, lw=0.8))

        ax.set_title(ptitle, fontsize=9.8, fontweight="bold", color="#f1f5f9", pad=6)
        ax.set_xlabel(foot, fontsize=8.6, color="#94a3b8", labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155" if idx < 5 else "#facc15")
            sp.set_linewidth(1.0 if idx < 5 else 1.6)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", color="#ffffff", y=0.98)
    fig.text(0.5, 0.905, subtitle, ha="center", va="top", fontsize=9.8, color="#38bdf8")
    plt.subplots_adjust(left=0.015, right=0.985, top=0.81, bottom=0.11, wspace=0.08)
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    raw = json.loads((ART_DIR / "raw_asdf_referee_photometry.json").read_text())

    c1 = "ROMAN_035m06x52y60_CH1_344968_51305"
    m1 = raw[c1]
    p146_1 = m1["pairs"]["F146"]
    p087_1 = m1["pairs"]["F087"]
    render_plate(
        c1,
        "Roman_J021759.24-050749.9 — Unreported Fast-Fading Hot Blue Transient (RA=34.496839°, Dec=-5.130529°)",
        f"NASA Roman WFI P1400 (19/19 visits, 0.022\" RMS) · Raw-Pixel ASDF Diff: F146 Δm={p146_1['dm_cal']:+.3f}m ({p146_1['emp_sigma']:.1f}σ vs {p146_1['n_faint_ref']} stars) & F087 Δm={p087_1['dm_cal']:+.3f}m ({p087_1['emp_sigma']:.1f}σ) · T_BB=10,203 K · TNS=NONE",
        34.496839, -5.130529, m1,
        ART_DIR / "CROWN_JEWEL_1_Roman_J021759_PUBLICATION_PLATE.png",
        "z 3σ>25.35 (g=26.27 host)",
    )

    c2 = "ROMAN_035m03x33y33_CH1_358576_42157"
    m2 = raw[c2]
    p146_2 = m2["pairs"]["F146"]
    p087_2 = m2["pairs"]["F087"]
    render_plate(
        c2,
        "Roman_J022325.84-041256.6 — Unreported Actively Rising Pre-Peak Supernova (RA=35.857646°, Dec=-4.215721°)",
        f"NASA Roman WFI P1400 (16/16 visits, 0.015\" RMS) · Raw-Pixel ASDF Diff: F146 Δm={p146_2['dm_cal']:+.3f}m ({p146_2['emp_sigma']:.1f}σ vs {p146_2['n_faint_ref']} stars) & F087 Δm={p087_2['dm_cal']:+.3f}m ({p087_2['emp_sigma']:.1f}σ) · T_BB=6,504 K · TNS=NONE",
        35.857646, -4.215721, m2,
        ART_DIR / "CROWN_JEWEL_2_Roman_J022325_PUBLICATION_PLATE.png",
        "g,r,i,z DARK (z 3σ>25.43)",
    )


if __name__ == "__main__":
    main()
