#!/usr/bin/env python3
"""
Gaia BH27 Photorealistic Visible-Light Cinema Pipeline
Compiles and drives render_cinema.cpp using verified 3D Thiele-Innes orbital
elements from dataset.json, overlays an ultra-minimal translucent cinema HUD
via Pillow, and outputs:
  - cinema_preview.png  (1280x720 hero keyframe)
  - cinema.mp4          (1280x720, 30 fps, 10.0 s, H.264 yuv420p -crf 17)
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 30
N_FRAMES = 300        # 10.0 seconds @ 30 fps
START_YEAR = 2014.50  # Covers Gaia DR4 (2014.6–2019.9), Periastron (2015.22), ZTF (2018–2026)
END_YEAR = 2030.78    # Full 16.28-yr orbital revolution

AU_KM = 149597870.7
C_KM_S = 299792.458
AU_LIGHT_MIN = (AU_KM / C_KM_S) / 60.0
JD_J2000 = 2451545.0
DAYS_PER_YR = 365.25

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def solve_kepler(M, ecc):
    E = M
    for _ in range(25):
        E -= (E - ecc * math.sin(E) - M) / (1.0 - ecc * math.cos(E))
    return E


def orbit_state(year, el):
    jd = JD_J2000 + (year - 2000.0) * DAYS_PER_YR
    P_d = el["P_days"]
    ecc = el["e"]
    M = 2.0 * math.pi * (jd - el["Tp_jd"]) / P_d
    E = solve_kepler(M, ecc)
    X = math.cos(E) - ecc
    Y = math.sqrt(1.0 - ecc * ecc) * math.sin(E)

    w = math.radians(el["omega_wd_deg"])
    O = math.radians(el["Omega_deg"])
    inc = math.radians(el["i_deg"])
    a1 = el["a1_wd_au"]

    A = a1 * ( math.cos(w) * math.cos(O) - math.sin(w) * math.sin(O) * math.cos(inc))
    B = a1 * ( math.cos(w) * math.sin(O) + math.sin(w) * math.cos(O) * math.cos(inc))
    F = a1 * (-math.sin(w) * math.cos(O) - math.cos(w) * math.sin(O) * math.cos(inc))
    G = a1 * (-math.sin(w) * math.sin(O) + math.cos(w) * math.cos(O) * math.cos(inc))
    C = a1 * math.sin(w) * math.sin(inc)
    H_ti = a1 * math.cos(w) * math.sin(inc)

    wd = np.array([B * X + G * Y, A * X + F * Y, C * X + H_ti * Y], dtype=float)
    bh = -el["mass_ratio_wd_over_bh"] * wd
    romer_min = float(wd[2] * AU_LIGHT_MIN)
    sep_au = float(np.linalg.norm(wd - bh))
    phase = ((jd - el["Tp_jd"]) / P_d) % 1.0
    return wd, bh, romer_min, sep_au, phase


def camera_basis(frame_idx, total_frames, wd_pos):
    u = frame_idx / (total_frames - 1) if total_frames > 1 else 0.62
    glide = smoothstep(0.10, 0.88, u)
    az = -0.04 + 0.78 * glide + 0.06 * math.sin(u * math.pi)
    elev = 0.03 + 0.56 * glide
    dist = 48.0 - 7.5 * glide - 2.0 * math.sin(u * math.pi)

    cam_dir = np.array([
        -math.sin(az) * math.cos(elev),
        -math.sin(elev),
        -math.cos(az) * math.cos(elev),
    ])
    cam_dir /= np.linalg.norm(cam_dir)
    cam_pos = cam_dir * dist
    target = 0.06 * wd_pos

    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_half_y = math.tan(0.5 * math.radians(42.0))
    return cam_pos, fwd, right, up, tan_half_y, dist


def project_pt(p, cam_pos, fwd, right, up, tan_half_y):
    rel = p - cam_pos
    depth = float(np.dot(rel, fwd))
    if depth <= 0.1:
        return None
    aspect = W / H
    x = float(np.dot(rel, right)) / (depth * aspect * tan_half_y)
    y = float(np.dot(rel, up)) / (depth * tan_half_y)
    return ((x + 1.0) * 0.5 * W, (1.0 - y) * 0.5 * H, depth)


class CinemaHUD:
    def __init__(self, data):
        self.el = data["kepler_orbit"]["elements"]
        self.f_title = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_sub = ImageFont.truetype(FONT_SANS, 12)
        self.f_mono_lg = ImageFont.truetype(FONT_MONO_BOLD, 17)
        self.f_mono_sm = ImageFont.truetype(FONT_MONO, 12)
        self.f_micro = ImageFont.truetype(FONT_SANS, 11)
        self.f_tag = ImageFont.truetype(FONT_SANS, 12)

    def _text_shadow(self, draw, xy, text, font, fill, anchor=None):
        x, y = xy
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (2, 2)):
            draw.text((x + ox, y + oy), text, font=font, fill=(4, 7, 14, 175), anchor=anchor)
        draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

    def overlay(self, img_rgb, frame_idx, total_frames, year):
        wd, bh, romer_min, sep_au, phase = orbit_state(year, self.el)
        cam_pos, fwd, right, up, tan_half_y, dist = camera_basis(frame_idx, total_frames, wd)

        base = img_rgb.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # 1. Top-left sleek cinema title (no heavy card!)
        self._text_shadow(d, (34, 26), "G A I A   B H 2 7", self.f_title, (238, 245, 255, 240))
        self._text_shadow(
            d, (35, 57),
            "8.88 M☉ DORMANT BLACK HOLE  ·  1.10 M☉ MAGNETIC WHITE DWARF  ·  129.4 PC (422 LY)",
            self.f_sub, (175, 200, 232, 205),
        )

        # 2. Delicate minimal screen-space labels cleanly offset from BH reticle & WD
        bh_p = project_pt(bh, cam_pos, fwd, right, up, tan_half_y)
        wd_p = project_pt(wd, cam_pos, fwd, right, up, tan_half_y)
        if bh_p is not None:
            bx, by, bdep = bh_p
            bh_rad_px = (0.72 / (bdep * tan_half_y)) * (0.5 * H)
            lx = bx - bh_rad_px * 0.4
            ly = by - bh_rad_px * 2.25 - 18
            if 80 < lx < W - 180 and 85 < ly < H - 110:
                self._text_shadow(d, (lx, ly), "8.88 M☉ BH (unseen)", self.f_tag, (245, 198, 130, 205), anchor="mm")
        if wd_p is not None:
            wx, wy, _ = wd_p
            dx = (wx - (bh_p[0] if bh_p else W * 0.5))
            dy = (wy - (bh_p[1] if bh_p else H * 0.5))
            norm = math.hypot(dx, dy) + 1e-6
            ux, uy = dx / norm, dy / norm
            lx = wx + ux * 32.0
            ly = wy + uy * 24.0
            lx = max(40, min(W - 180, lx))
            ly = max(85, min(H - 110, ly))
            self._text_shadow(d, (lx, ly), "16,260 K DQH WD", self.f_tag, (182, 226, 255, 210))

        # 3. Bottom-left dynamic optical scale bar (10 AU at barycenter depth)
        bary_depth = float(np.dot(-cam_pos, fwd))
        px_per_au = (0.5 * H) / (bary_depth * tan_half_y)
        bar_au = 10.0
        bar_px = bar_au * px_per_au
        bx0, by0 = 36, H - 56
        d.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(220, 232, 248, 215), width=2)
        d.line([(bx0, by0 - 4), (bx0, by0 + 4)], fill=(220, 232, 248, 215), width=1)
        d.line([(bx0 + bar_px, by0 - 4), (bx0 + bar_px, by0 + 4)], fill=(220, 232, 248, 215), width=1)
        self._text_shadow(
            d, (bx0 + bar_px * 0.5, by0 - 16),
            "10 AU  (77.3 mas at 129.4 pc)",
            self.f_mono_sm, (218, 230, 248, 215), anchor="mm",
        )
        self._text_shadow(
            d, (35, H - 30),
            "Verified 3D Thiele-Innes orbit (El-Badry 2026, arXiv:2612.05617v1; preprint) · BH lensing & WD size magnified for visibility",
            self.f_micro, (152, 174, 206, 175),
        )

        # 4. Bottom-right ultra-minimal live telemetry (Epoch + Rømer Light-Travel Delay gauge)
        rx = W - 36
        self._text_shadow(d, (rx, H - 94), f"EPOCH  {year:7.2f}", self.f_mono_lg, (240, 247, 255, 240), anchor="ra")
        self._text_shadow(
            d, (rx, H - 70),
            f"RØMER DELAY  {romer_min:+5.1f} min  ·  SEP {sep_au:4.1f} AU",
            self.f_mono_sm, (192, 216, 248, 225), anchor="ra",
        )

        # Minimalist hairline Rømer delay gauge (-90 to +90 min; eccentric extrema [-71, +90] min)
        gw = 196
        gx0 = rx - gw
        gy = H - 43
        gmid = gx0 + gw * 0.5
        d.line([(gx0, gy), (rx, gy)], fill=(120, 145, 185, 130), width=2)
        d.line([(gmid, gy - 5), (gmid, gy + 5)], fill=(175, 198, 230, 175), width=1)
        frac_r = max(-1.0, min(1.0, romer_min / 90.0))
        px_r = gmid + frac_r * (gw * 0.5)
        bar_col = (120, 210, 255, 235) if romer_min >= 0 else (188, 155, 255, 235)
        d.line([(gmid, gy), (px_r, gy)], fill=bar_col, width=3)
        d.ellipse([(px_r - 3.5, gy - 3.5), (px_r + 3.5, gy + 3.5)], fill=(242, 249, 255, 250))
        self._text_shadow(d, (gx0, gy + 8), "−90m", self.f_micro, (150, 172, 204, 175), anchor="la")
        self._text_shadow(d, (gmid, gy + 8), "0", self.f_micro, (150, 172, 204, 175), anchor="ma")
        self._text_shadow(d, (rx, gy + 8), "+90m", self.f_micro, (150, 172, 204, 175), anchor="ra")

        return Image.alpha_composite(base, ov).convert("RGB")


def ensure_binary(out_dir):
    src = out_dir / "render_cinema.cpp"
    exe = out_dir / "render_cinema"
    if not exe.exists() or src.stat().st_mtime > exe.stat().st_mtime:
        cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-std=c++17", str(src), "-o", str(exe)]
        print("Compiling:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return exe


def build_env(data):
    el = data["kepler_orbit"]["elements"]
    env = os.environ.copy()
    env.update({
        "BH27_P_DAYS":    str(el["P_days"]),
        "BH27_E":         str(el["e"]),
        "BH27_I_DEG":     str(el["i_deg"]),
        "BH27_OMEGA_BIG": str(el["Omega_deg"]),
        "BH27_OMEGA_WD":  str(el["omega_wd_deg"]),
        "BH27_TP_JD":     str(el["Tp_jd"]),
        "BH27_A1_AU":     str(el["a1_wd_au"]),
        "BH27_Q":         str(el["mass_ratio_wd_over_bh"]),
    })
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="Render only cinema_preview.png")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    with open(out_dir / "dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    exe = ensure_binary(out_dir)
    env = build_env(data)
    hud = CinemaHUD(data)

    # 1. Render dramatic 3D hero keyframe (frame 175/300, epoch ~2024.0, rich 3D glide + lensing view)
    prev_idx = 175
    prev_yr = START_YEAR + (END_YEAR - START_YEAR) * (prev_idx / (N_FRAMES - 1))
    tmp_ppm = out_dir / "_tmp_preview.ppm"
    subprocess.run(
        [str(exe), "preview", str(tmp_ppm), f"{prev_yr:.4f}", str(prev_idx), str(N_FRAMES)],
        env=env, check=True,
    )
    raw_img = Image.open(tmp_ppm)
    prev_img = hud.overlay(raw_img, prev_idx, N_FRAMES, prev_yr)
    prev_path = out_dir / "cinema_preview.png"
    prev_img.save(prev_path, optimize=True)
    tmp_ppm.unlink(missing_ok=True)
    print(f"Saved cinema preview: {prev_path} ({prev_path.stat().st_size:,} bytes)")

    if args.preview_only:
        return

    # 2. Stream all 300 HDR-rendered frames from C++ -> Pillow HUD -> ffmpeg H.264 MP4
    mp4_path = out_dir / "cinema.mp4"
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "17", "-preset", "medium", "-movflags", "+faststart",
        str(mp4_path),
    ]
    cpp_proc = subprocess.Popen(
        [str(exe), "sequence", str(N_FRAMES), f"{START_YEAR:.4f}", f"{END_YEAR:.4f}"],
        stdout=subprocess.PIPE, env=env,
    )
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_bytes = W * H * 3
    for f_idx in range(N_FRAMES):
        buf = cpp_proc.stdout.read(frame_bytes)
        if len(buf) != frame_bytes:
            raise RuntimeError(f"Short read at frame {f_idx}: got {len(buf)} bytes")
        yr = START_YEAR + (END_YEAR - START_YEAR) * (f_idx / (N_FRAMES - 1))
        img = Image.frombytes("RGB", (W, H), buf)
        img_hud = hud.overlay(img, f_idx, N_FRAMES, yr)
        ff_proc.stdin.write(img_hud.tobytes())

    cpp_proc.stdout.close()
    cpp_proc.wait()
    ff_proc.stdin.close()
    ff_proc.wait()
    if cpp_proc.returncode != 0 or ff_proc.returncode != 0:
        raise RuntimeError(f"Render failed: cpp={cpp_proc.returncode}, ffmpeg={ff_proc.returncode}")

    print(f"Saved cinema video: {mp4_path} ({mp4_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
