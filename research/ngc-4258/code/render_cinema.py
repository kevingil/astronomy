#!/usr/bin/env python3
"""
NGC 4258 (M106) Seamless Single-Shot Visible-Light Cinema Renderer (v4)
=======================================================================
Produces ONE unbroken, non-halting 18.0-second (540 frames @ 30 fps, 1280x720,
H.264 yuv420p -crf 17 -movflags +faststart) deep-space cinema shot in exact
astronomical orientation (North UP, East LEFT):

  - True astronomical sky orientation locked end-to-end:
      * Real SDSS DR9 + NASA/ESA Hubble (heic1302a, rotated +34.4 deg CCW, r = +0.922)
        full galaxy M106 (major axis PA ~ 150 deg: NW upper-right -> SE lower-left)
      * Redshifted (+DeltaRA, East) H2O masers on the LEFT
      * Blueshifted (-DeltaRA, West) H2O masers on the RIGHT
      * Brighter approaching Northern AGN jet (PA = -7.3 deg W of N, NNW) leaning
        TOP-RIGHT; fainter receding Southern counter-jet leaning BOTTOM-LEFT —
        directly aligned with M106's real nuclear jet & NW-SE anomalous-arm axis!
  - Zero hitch / zero stop at t = 6 s:
      * Single global C-infinity strictly-monotonic log-FOV trajectory (d(log FOV)/dt < 0
        everywhere from 50,000 pc -> 0.54 pc)
      * Steady Keplerian disk shear, 22 orbiting inner nuclear stars, 367 masers, and
        outward-streaming jet plasma knots ALREADY IN FULL MOTION from t = 0.0 s!
      * Smooth camera elevation & azimuth bank starts early at t = 3.2 s while still diving in
  - Early smooth optical -> 3D AGN diffusion starting right at FOV ~ 2,500 pc (t ~ 2.0 s)
  - Unmistakable active black hole accretion disk (X-ray-irradiated inner molecular rim +
    wispy inward-spiraling accretion streams feeding the tiny luminous AGN launch core)
  - 64 px bottom player safe zone (all bottom HUD sits cleanly at y <= 646)

Usage:
  python3 render_cinema.py --stills-only   # Fast 4-frame v4 QA (~6 s)
  python3 render_cinema.py                 # Full 540-frame 18s cinema.mp4 + preview + QA stills
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRATCH_HIPS = "/home/antigravity/.gemini/jetski/brain/d646ab15d2560b1c77aec3639c729511/scratch/m106_hips"
DATASET_PATH = os.path.join(BASE_DIR, "dataset.json")
CPP_PATH = os.path.join(BASE_DIR, "render_cinema.cpp")
BIN_PATH = os.path.join(BASE_DIR, "render_cinema_bin")
PREVIEW_PATH = os.path.join(BASE_DIR, "cinema_preview.png")
VIDEO_PATH = os.path.join(BASE_DIR, "cinema.mp4")

STILL_T25 = os.path.join(BASE_DIR, "_v5_t25.png")
STILL_T30 = os.path.join(BASE_DIR, "_v5_t30.png")
STILL_T35 = os.path.join(BASE_DIR, "_v5_t35.png")
STILL_T6  = os.path.join(BASE_DIR, "_v5_t6_arrival.png")
STILL_T13 = os.path.join(BASE_DIR, "_v5_t13_hero.png")

W, H = 1280, 720
ASPECT = W / float(H)
FPS = 30
DURATION_S = 18.0
N_FRAMES = int(FPS * DURATION_S)  # 540 frames

PC_PER_MAS = 0.0367295
LY_PER_PC = 3.26156378
FOV_DEG = 33.0
FOV_TAN = math.tan(0.5 * math.radians(FOV_DEG))
HORIZ_FACTOR = 2.0 * FOV_TAN * ASPECT  # 1.05371


def load_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_BOLD = load_font([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
], 22)
FONT_SUB = load_font([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
], 12)
FONT_MONO = load_font([
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
], 11)
FONT_MONO_SM = load_font([
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
], 10)
FONT_TINY = load_font([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
], 11)


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def compile_renderer():
    need_build = (not os.path.exists(BIN_PATH)) or (
        os.path.getmtime(CPP_PATH) > os.path.getmtime(BIN_PATH)
    )
    if need_build:
        cmd = [
            "g++", "-O3", "-std=c++17", "-fopenmp", "-march=native", "-ffast-math",
            CPP_PATH, "-o", BIN_PATH,
        ]
        print("Compiling C++17+OpenMP v5 cinema engine:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return BIN_PATH


def export_spots(data, path):
    cls_map = {"blueshifted": 0, "systemic": 1, "redshifted": 2}
    with open(path, "w", encoding="utf-8") as f:
        f.write("# x_bh y_bh z_bh r_mas phi_deg v_opt flux_peak cls\n")
        for s in data["observed_vlbi_spots"]:
            m3 = s["model_3d"]
            f.write(
                f"{s['x_bh_mas']:.5f} {s['y_bh_mas']:.5f} {m3['z_bh_mas']:.5f} "
                f"{m3['r_mas']:.5f} {m3['phi_deg']:.3f} {s['v_opt_kms']:.2f} "
                f"{s['flux_peak_jy']:.5f} {cls_map[s['class']]}\n"
            )


class OpticalGalaxyPlates:
    """Real pixel-aligned SDSS DR9 (60.8 kpc) + NASA/ESA Hubble heic1302a (6.98 kpc), North UP / East LEFT."""
    def __init__(self):
        self.wide = Image.open(os.path.join(SCRATCH_HIPS, "sdss_hubble_wide_2048.png")).convert("RGB")
        self.wide_fov_pc = 60824.0
        self.hub = Image.open(os.path.join(SCRATCH_HIPS, "hubble_clean_2560.png")).convert("RGB")
        self.hub_fov_pc = 6978.6

    def _crop_plate(self, img, plate_fov_pc, target_fov_w_pc):
        w_frac = target_fov_w_pc / plate_fov_pc
        h_frac = w_frac / ASPECT
        pw, ph = img.size
        cx, cy = pw * 0.5, ph * 0.5
        hw = max(3.0, 0.5 * w_frac * pw)
        hh = max(1.7, 0.5 * h_frac * ph)
        return img.crop((cx - hw, cy - hh, cx + hw, cy + hh)).resize((W, H), Image.Resampling.LANCZOS)

    def render_optical(self, fov_w_pc):
        if fov_w_pc >= 6200.0:
            im = self._crop_plate(self.wide, self.wide_fov_pc, min(fov_w_pc, self.wide_fov_pc * 0.98))
        elif fov_w_pc <= 3800.0:
            im = self._crop_plate(self.hub, self.hub_fov_pc, max(fov_w_pc, 18.0))
        else:
            alpha = smoothstep((6200.0 - fov_w_pc) / (6200.0 - 3800.0))
            im_w = self._crop_plate(self.wide, self.wide_fov_pc, fov_w_pc)
            im_h = self._crop_plate(self.hub, self.hub_fov_pc, fov_w_pc)
            im = Image.blend(im_w, im_h, alpha)

        # Gently prevent Hubble's saturated white-cream core (< 1,500 pc) from turning into flat beige washout
        # as we resolve into the dark high-contrast 3D nuclear star cluster!
        if fov_w_pc < 1600.0:
            t_dim = smoothstep((math.log10(1600.0) - math.log10(max(fov_w_pc, 40.0))) / (math.log10(1600.0) - math.log10(90.0)))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            gamma = 1.0 + 1.15 * t_dim
            scale = 1.0 - 0.52 * t_dim
            arr = np.clip(np.power(arr, gamma) * scale, 0.0, 1.0)
            im = Image.fromarray((arr * 255.0).astype(np.uint8))
        return im


# ---------------------------------------------------------------------------
# Precompute ONE Global Strictly-Monotonic Non-Halting Log-FOV Curve (0 -> 18 s)
# ZERO piecewise seam, ZERO stop/hitch at t = 6 s!
# ---------------------------------------------------------------------------
_T_GRID = np.linspace(0.0, DURATION_S, 3601)
_V_RAW = (
    0.015
    + 1.24
    * (0.16 + 0.84 / (1.0 + np.exp(-(_T_GRID - 1.55) / 0.48)))
    * (1.0 / (1.0 + np.exp((_T_GRID - 5.15) / 0.65)))
)
_CUM = np.cumsum(_V_RAW) * (_T_GRID[1] - _T_GRID[0])
_CUM -= _CUM[0]
_L0, _L1 = math.log10(50000.0), math.log10(0.54)
_LOG_FOV_GRID = _L0 - (_L0 - _L1) * (_CUM / _CUM[-1])


def eval_fov_pc(t_sec):
    return float(10.0 ** np.interp(t_sec, _T_GRID, _LOG_FOV_GRID))


def get_frame_state(t_sec):
    """
    ONE continuous, non-halting 18.0-second flight curve:
      - TRUE unclamped physical camera distance `cam_dist_mas_true` passed straight to C++!
        Every single 3D bulge & nuclear star rushes smoothly past at the exact zoom rate!
      - Steady continuous orbital/jet motion (`sim_yr = 26.0 * t_sec`) from t = 0.0 s!
      - Early smooth optical -> 3D nuclear diffusion across FOV = 2,500 pc -> 120 pc!
    """
    fov_w_pc = eval_fov_pc(t_sec)
    log_fov = math.log10(max(fov_w_pc, 0.01))

    sim_yr = 26.0 * t_sec

    u_el = max(0.0, min(1.0, (t_sec - 3.2) / 14.8))
    elev = 3.0 + 35.0 * smoothstep(u_el)
    u_az = max(0.0, min(1.0, (t_sec - 3.8) / 14.2))
    azim = -44.0 * smoothstep(u_az)

    # UNCLAMPED true physical camera distance in milliarcseconds (65,000 mas -> 14 mas)!
    # ZERO frozen stars!
    cam_dist_mas_true = (fov_w_pc / PC_PER_MAS) / HORIZ_FACTOR

    # EARLY smooth optical -> 3D AGN diffusion across FOV = 2,500 pc -> 110 pc!
    w_3d = smoothstep((math.log10(2500.0) - log_fov) / (math.log10(2500.0) - math.log10(110.0)))
    w_opt = 1.0 - w_3d

    # Controlled, rich, high-contrast golden nuclear core glow (NO flat washed-out beige fog!)
    bulge_haze = smoothstep((math.log10(2400.0) - log_fov) / (math.log10(2400.0) - math.log10(220.0))) * (
        1.0 - smoothstep((math.log10(110.0) - log_fov) / (math.log10(110.0) - math.log10(3.5)))
    )

    disk_vis = smoothstep((math.log10(55.0) - log_fov) / (math.log10(55.0) - math.log10(2.8)))
    maser_a = smoothstep((math.log10(5.5) - log_fov) / (math.log10(5.5) - math.log10(1.05)))
    grav_fx = smoothstep((math.log10(2.6) - log_fov) / (math.log10(2.6) - math.log10(0.95)))

    return {
        "t_sec": t_sec,
        "fov_w_pc": fov_w_pc,
        "cam_dist_mas": cam_dist_mas_true,
        "w_opt": w_opt,
        "w_3d": w_3d,
        "cpp_key": (elev, azim, cam_dist_mas_true, sim_yr, disk_vis, maser_a, grav_fx, bulge_haze) if w_3d > 0.002 else None,
        "elev_deg": elev,
        "sim_yr": sim_yr,
        "maser_a": maser_a,
        "grav_fx": grav_fx,
    }


def choose_scale_bar(fov_w_pc):
    candidates = [
        (50000.0 / LY_PER_PC, "50,000 ly  (15.3 kpc)"),
        (20000.0 / LY_PER_PC, "20,000 ly  (6.1 kpc)"),
        (10000.0 / LY_PER_PC, "10,000 ly  (3.1 kpc)"),
        (5000.0 / LY_PER_PC,  "5,000 ly  (1.5 kpc)"),
        (2000.0 / LY_PER_PC,  "2,000 ly  (613 pc)"),
        (1000.0 / LY_PER_PC,  "1,000 ly  (307 pc)"),
        (300.0 / LY_PER_PC,   "300 ly  (92 pc)"),
        (100.0 / LY_PER_PC,   "100 ly  (31 pc)"),
        (30.0 / LY_PER_PC,    "30 ly  (9.2 pc)"),
        (10.0 / LY_PER_PC,    "10 ly  (3.1 pc)"),
        (1.0,                 "1.0 pc  (3.26 ly)"),
        (0.20,                "0.20 pc  (5.4 mas · 0.65 ly)"),
        (0.10,                "0.10 pc  (2.7 mas · 0.33 ly)"),
    ]
    best = candidates[-1]
    best_err = 1e9
    for sz_pc, lbl in candidates:
        frac = sz_pc / fov_w_pc
        if 0.09 <= frac <= 0.34:
            err = abs(frac - 0.21)
            if err < best_err:
                best_err = err
                best = (sz_pc, lbl)
    if best_err > 1e8:
        best = min(candidates, key=lambda c: abs((c[0] / fov_w_pc) - 0.20))
    px = max(42, min(420, int(round((best[0] / fov_w_pc) * W))))
    return px, best[1]


def format_fov(fov_w_pc):
    fov_ly = fov_w_pc * LY_PER_PC
    if fov_ly >= 1000.0:
        return f"FOV {fov_ly:,.0f} ly ({fov_w_pc/1000.0:.1f} kpc)"
    elif fov_w_pc >= 2.0:
        return f"FOV {fov_w_pc:,.1f} pc ({fov_ly:,.1f} ly)"
    else:
        return f"FOV {fov_w_pc:.2f} pc ({fov_w_pc/PC_PER_MAS:.1f} mas)"


def overlay_cinema_hud(img_rgb, st):
    """
    Ultra-minimal seamless cinema HUD:
      - ALL bottom HUD sits safely at y <= 630 (90 px above bottom edge, 100% clear of any <video> scrubber!)
    """
    img = img_rgb.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    tx, ty = 34, 24
    title = "NGC 4258 (M106)"
    sub = "3.98 × 10⁷ M☉ SMBH · Warped Molecular Accretion Disk & Bipolar Jet · 7.58 Mpc"
    draw.text((tx + 1, ty + 1), title, font=FONT_BOLD, fill=(0, 0, 0, 185))
    draw.text((tx, ty), title, font=FONT_BOLD, fill=(244, 248, 255, 238))
    draw.text((tx + 1, ty + 28), sub, font=FONT_SUB, fill=(0, 0, 0, 180))
    draw.text((tx, ty + 27), sub, font=FONT_SUB, fill=(192, 212, 236, 215))

    if st["grav_fx"] > 0.15:
        a = int(208 * st["grav_fx"])
        a_sh = int(170 * st["grav_fx"])
        cx, cy = W // 2, H // 2
        lx0, ly0 = cx - 15, cy - 12
        lx1, ly1 = cx - 54, cy - 42
        draw.line([(lx0, ly0), (lx1, ly1), (lx1 - 10, ly1)], fill=(156, 206, 248, int(155 * st["grav_fx"])), width=1)
        lbl = "3.98 × 10⁷ M☉ SMBH"
        lw = draw.textlength(lbl, font=FONT_MONO_SM)
        draw.text((lx1 - 14 - lw + 1, ly1 - 5), lbl, font=FONT_MONO_SM, fill=(0, 0, 0, a_sh))
        draw.text((lx1 - 14 - lw, ly1 - 6), lbl, font=FONT_MONO_SM, fill=(218, 236, 255, a))

    # BOTTOM HUD — RAISED CLEANLY ABOVE 88 px SAFE ZONE (y = 588 .. 630)!
    bx, by = 34, H - 126  # y = 594 .. 628 (92 px above bottom edge!)
    draw.line([(bx, by + 2), (bx, by + 32)], fill=(108, 198, 255, 175), width=2)
    fov_str = format_fov(st["fov_w_pc"])
    if st["fov_w_pc"] > 800.0:
        line1 = f"{fov_str}   ·   SDSS & NASA/ESA Hubble Optical (North ↑  East ←)"
        line2 = "Approaching the active galactic nucleus of Messier 106 (24.7 million light-years)"
    elif st["fov_w_pc"] > 2.2:
        line1 = f"{fov_str}   ·   Nuclear Star Cluster & AGN Core"
        line2 = "Flying through 3D bulge & nuclear stars toward the sub-parsec accretion disk & jet"
    else:
        line1 = f"{fov_str}   ·   Incl. {st['elev_deg']:4.1f}°   ·   Keplerian flow +{st['sim_yr']:05.1f} yr"
        line2 = "Warped molecular accretion disk, bipolar AGN jet, frame-dragging torque & inner orbits"

    draw.text((bx + 11, by + 1), line1, font=FONT_MONO, fill=(0, 0, 0, 200))
    draw.text((bx + 10, by), line1, font=FONT_MONO, fill=(234, 246, 255, 235))
    draw.text((bx + 11, by + 18), line2, font=FONT_TINY, fill=(0, 0, 0, 200))
    draw.text((bx + 10, by + 17), line2, font=FONT_TINY, fill=(176, 196, 222, 215))

    # Bottom-right dynamic physical scale bar at y = 626 (94 px above bottom edge!)
    bar_px, scale_txt = choose_scale_bar(st["fov_w_pc"])
    rx_end = W - 34
    rx_start = rx_end - bar_px
    ry_bar = H - 94  # y = 626 -> 100% clear of browser <video> scrubber!
    draw.line([(rx_start, ry_bar), (rx_end, ry_bar)], fill=(230, 240, 252, 215), width=2)
    draw.line([(rx_start, ry_bar - 4), (rx_start, ry_bar + 4)], fill=(230, 240, 252, 215), width=1)
    draw.line([(rx_end, ry_bar - 4), (rx_end, ry_bar + 4)], fill=(230, 240, 252, 215), width=1)
    sb_w = draw.textlength(scale_txt, font=FONT_MONO)
    draw.text((rx_end - sb_w + 1, ry_bar - 18), scale_txt, font=FONT_MONO, fill=(0, 0, 0, 190))
    draw.text((rx_end - sb_w, ry_bar - 19), scale_txt, font=FONT_MONO, fill=(224, 236, 250, 224))

    # Compact 3-dot 22 GHz H2O maser legend cleanly above scale bar (y = 589)
    if st["maser_a"] > 0.25:
        ka = st["maser_a"]
        ky = ry_bar - 37
        items = [
            ("Approaching (W)", (64, 206, 255, int(235 * ka))),
            ("Systemic", (105, 245, 194, int(235 * ka))),
            ("Receding (E)", (255, 118, 66, int(235 * ka))),
        ]
        cur_x = rx_end
        for label, col in items:
            tw = draw.textlength(label, font=FONT_TINY)
            cur_x -= tw
            draw.text((cur_x + 1, ky + 1), label, font=FONT_TINY, fill=(0, 0, 0, int(185 * ka)))
            draw.text((cur_x, ky), label, font=FONT_TINY, fill=(188, 204, 226, int(212 * ka)))
            cur_x -= 13
            draw.ellipse([(cur_x, ky + 3), (cur_x + 7, ky + 10)], fill=col)
            cur_x -= 14
        hdr = "22 GHz H₂O Masers (Argon+ 07): "
        hw = draw.textlength(hdr, font=FONT_TINY)
        draw.text((cur_x - hw + 1, ky + 1), hdr, font=FONT_TINY, fill=(0, 0, 0, int(185 * ka)))
        draw.text((cur_x - hw, ky), hdr, font=FONT_TINY, fill=(158, 176, 202, int(198 * ka)))

    return Image.alpha_composite(img, overlay).convert("RGB")


def render_batch_cpp(bin_path, spots_txt, key_tuples, tmpdir):
    if not key_tuples:
        return []
    keys_txt = os.path.join(tmpdir, "batch_keys.txt")
    raw_bin = os.path.join(tmpdir, "batch_out.rgb")
    with open(keys_txt, "w", encoding="utf-8") as f:
        for k in key_tuples:
            f.write(" ".join(f"{v:.6f}" for v in k) + "\n")
    subprocess.run([bin_path, spots_txt, keys_txt, raw_bin, str(W), str(H)], check=True)
    imgs = []
    fbytes = W * H * 3
    with open(raw_bin, "rb") as fb:
        for _ in key_tuples:
            imgs.append(Image.frombytes("RGB", (W, H), fb.read(fbytes)))
    return imgs


def main():
    stills_only = "--stills-only" in sys.argv
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    bin_path = compile_renderer()
    plates = OpticalGalaxyPlates()

    with tempfile.TemporaryDirectory() as tmpdir:
        spots_txt = os.path.join(tmpdir, "spots.txt")
        export_spots(data, spots_txt)

        if stills_only:
            still_specs = [
                (2.5,  STILL_T25),
                (3.0,  STILL_T30),
                (3.5,  STILL_T35),
                (6.0,  STILL_T6),
                (13.5, STILL_T13),
            ]
            states = [get_frame_state(t) for t, _ in still_specs]
            cpp_keys = []
            key_idx = []
            for st in states:
                if st["cpp_key"] is not None:
                    key_idx.append(len(cpp_keys)); cpp_keys.append(st["cpp_key"])
                else:
                    key_idx.append(None)

            cpp_imgs = render_batch_cpp(bin_path, spots_txt, cpp_keys, tmpdir)
            for (t_s, out_p), st, ci in zip(still_specs, states, key_idx):
                base = None
                if st["w_opt"] > 0.002:
                    base = plates.render_optical(st["fov_w_pc"])
                if ci is not None:
                    im3d = cpp_imgs[ci]
                    base = im3d if base is None else Image.blend(base, im3d, st["w_3d"])
                final = overlay_cinema_hud(base, st)
                final.save(out_p, "PNG", optimize=True)
                print(
                    f"Saved v5 QA still {out_p} (t={t_s:.1f}s, FOV={st['fov_w_pc']:.2f} pc, "
                    f"cam_dist={st['cam_dist_mas']:.1f} mas, w_3d={st['w_3d']:.2f})"
                )
            Image.open(STILL_T13).save(PREVIEW_PATH, "PNG", optimize=True)
            return

        # Full 18.0 s / 540-frame @ 30 fps seamless single-shot render!
        states = [get_frame_state(i / float(N_FRAMES - 1) * DURATION_S) for i in range(N_FRAMES)]
        cpp_keys = [st["cpp_key"] for st in states if st["cpp_key"] is not None]
        keys_txt = os.path.join(tmpdir, "all_keys.txt")
        with open(keys_txt, "w", encoding="utf-8") as kf:
            for k in cpp_keys:
                kf.write(" ".join(f"{v:.6f}" for v in k) + "\n")

        print(f"Total frames: {N_FRAMES} ({DURATION_S:.1f}s @ {FPS}fps) | C++ frames: {len(cpp_keys)}")
        cpp_proc = subprocess.Popen(
            [bin_path, spots_txt, keys_txt, "-", str(W), str(H)],
            stdout=subprocess.PIPE,
            bufsize=W * H * 3 * 2,
        )
        ff_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            VIDEO_PATH,
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, bufsize=W * H * 3 * 2)

        fbytes = W * H * 3
        still_map = {
            int(round(2.5 * FPS)):  STILL_T25,
            int(round(3.0 * FPS)):  STILL_T30,
            int(round(3.5 * FPS)):  STILL_T35,
            int(round(6.0 * FPS)):  STILL_T6,
            int(round(13.5 * FPS)): STILL_T13,
        }
        hero_idx = int(round(13.5 * FPS))

        for i, st in enumerate(states):
            base = None
            if st["w_opt"] > 0.002:
                base = plates.render_optical(st["fov_w_pc"])
            if st["cpp_key"] is not None:
                raw = cpp_proc.stdout.read(fbytes)
                if len(raw) != fbytes:
                    raise RuntimeError(f"Short C++ frame read at {i}")
                im3d = Image.frombytes("RGB", (W, H), raw)
                base = im3d if base is None else Image.blend(base, im3d, st["w_3d"])

            final = overlay_cinema_hud(base, st)
            if i in still_map:
                out_s = still_map[i]
                final.save(out_s, "PNG", optimize=True)
                print(f"Saved v5 QA still: {out_s} ({os.path.getsize(out_s)/1024:.1f} KB)")
            if i == hero_idx:
                final.save(PREVIEW_PATH, "PNG", optimize=True)
                print(f"Saved hero preview: {PREVIEW_PATH} ({os.path.getsize(PREVIEW_PATH)/1024:.1f} KB)")
            ff_proc.stdin.write(final.tobytes())

        ff_proc.stdin.close()
        cpp_rc = cpp_proc.wait()
        ff_rc = ff_proc.wait()
        if cpp_rc != 0 or ff_rc != 0:
            raise RuntimeError(f"Render failed: cpp_rc={cpp_rc}, ff_rc={ff_rc}")

        print(f"Saved v5 cinema video: {VIDEO_PATH} ({os.path.getsize(VIDEO_PATH)/1024:.1f} KB, {N_FRAMES} frames @ {FPS} fps)")


if __name__ == "__main__":
    main()
