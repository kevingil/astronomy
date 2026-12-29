#!/usr/bin/env python3
"""
Cygnus X-1: Future Evolution (~90%+ Likely Fate) — v3 STRICT 1:1 TRUE-SCALE 28s Orchestrator

Compiles and runs `render_future.cpp` (28.0 s / 840 frames @ 30 fps, 1280x720),
composites the Omega-matched 4-pill translucent dark-glass HUD with the live
cosmic time clock on the TOP RIGHT and strict 64 px bottom safe zone (y <= 644),
plus whisper-thin continuous Keplerian orbit tracks and small delicate dashed
pinpoint finder rings (12 px for 21.2 M_sun BH · R_s = 63 km, 9 px for ~13 M_sun
BH · R_s = 38 km) so the viewer tracks the EXACT same two objects seamlessly into
darkness at 100% strict 1:1 physical scale!

Outputs in `/home/antigravity/bh-orbits-studio/cygnus-x1-future/`:
  - cinema.mp4 (1280x720, 30 fps, 28.0 s / 840 frames, H.264 yuv420p -crf 17 -preset medium -movflags +faststart)
  - cinema_preview.png (clean hero still)
  - _v3_t9_stripping.png   (t = 9.0 s, organic stripping & shrinking)
  - _v3_t15_wolf_rayet.png (t = 15.0 s, compact WR star widening orbit)
  - _v3_t19_collapse.png   (t = 19.2 s, clean quiet radial collapse + draining disk)
  - _v3_t26_silent_bbh.png (t = 26.0 s, strict 1:1 true-scale dark silent BBH at +14.0 Gyr)
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path("/home/antigravity/bh-orbits-studio/cygnus-x1-future")
CPP_SRC = BASE_DIR / "render_future.cpp"
CPP_BIN = BASE_DIR / "render_future"
VIDEO_OUT = BASE_DIR / "cinema.mp4"
PREVIEW_OUT = BASE_DIR / "cinema_preview.png"

WIDTH = 1280
HEIGHT = 720
FPS = 30
N_FRAMES = 840  # 28.0 seconds @ 30 fps

STILLS = {
    270: BASE_DIR / "_v3_t9_stripping.png",    # t = 9.0 s
    450: BASE_DIR / "_v3_t15_wolf_rayet.png",  # t = 15.0 s
    576: BASE_DIR / "_v3_t19_collapse.png",    # t = 19.2 s
    780: BASE_DIR / "_v3_t26_silent_bbh.png",  # t = 26.0 s
}
HERO_FRAME_IDX = 270  # Dramatic active stripping & glowing nebula (or 780 true-scale dark BBH)

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO_REG = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"


def compile_renderer():
    cmd = [
        "g++", "-O3", "-fopenmp", "-march=native", "-ffast-math",
        "-std=c++17", str(CPP_SRC), "-o", str(CPP_BIN),
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def get_track_data(n_frames):
    res = subprocess.run(
        [str(CPP_BIN), "track", str(n_frames), str(WIDTH), str(HEIGHT)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


def draw_glass_pill(draw, box, radius=10, fill=(8, 12, 22, 178), outline=(145, 185, 235, 78)):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)


def draw_dashed_circle(draw, cx, cy, r, color, n_dashes=16, width=1):
    step = 2.0 * math.pi / n_dashes
    for i in range(n_dashes):
        a0 = i * step
        a1 = a0 + step * 0.50
        pts = [
            (cx + r * math.cos(a0), cy + r * math.sin(a0)),
            (cx + r * math.cos(0.5 * (a0 + a1)), cy + r * math.sin(0.5 * (a0 + a1))),
            (cx + r * math.cos(a1), cy + r * math.sin(a1)),
        ]
        draw.line(pts, fill=color, width=width)


def draw_orbit_trail(draw, pts, rgb, master_alpha):
    """Draw whisper-thin 1-px elliptical Keplerian orbit track with a gently brighter tapered wake behind object."""
    n = len(pts)
    if n < 3 or master_alpha <= 0.01:
        return
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        # i=0 is right behind the object; fade smoothly from brighter wake -> whisper-thin full ellipse!
        u = i / float(n)
        wake = math.exp(-u * 4.5) * 0.65
        base = 0.22
        a = int(round(255 * master_alpha * (base + wake)))
        if a > 4:
            draw.line([(p0[0], p0[1]), (p1[0], p1[1])], fill=(*rgb, min(215, a)), width=1)


def format_cosmic_time(myr):
    if myr < 10.0:
        return f"+{myr:0.2f} Myr"
    elif myr < 950.0:
        return f"+{myr:0.0f} Myr"
    else:
        gyr = myr / 1000.0
        if gyr >= 13.85:
            return "+14.0 Gyr  (Age of Universe)"
        return f"+{gyr:0.2f} Gyr"


def phase_banner(tr):
    pid = int(tr["phase_id"])
    t = float(tr["t"])
    if pid == 1:
        return (56, 189, 248, 255), "PRESENT EPOCH · O-SUPERGIANT + 21.2 M☉ BH"
    elif pid == 2:
        return (224, 242, 254, 255), "ROCHE OVERFLOW · ENVELOPE STRIPPING"
    elif pid == 3:
        return (167, 139, 250, 255), "WOLF–RAYET STAR · WIND WIDENING ORBIT"
    elif pid == 4:
        if t < 19.7:
            return (253, 230, 138, 255), "QUIET DIRECT COLLAPSE · FAILED SUPERNOVA"
        return (251, 191, 36, 255), "NEWBORN ~13 M☉ BH · ACCRETION DRAINING"
    else:
        return (245, 158, 11, 255), "SILENT BINARY BH · NO MERGER IN 14 Gyr"


def overlay_omega_hud(img_rgb, tr, fonts):
    f_title, f_sub, f_clock, f_phase, f_med, f_small, f_tiny, f_micro = fonts
    rgba = img_rgb.convert("RGBA")
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # ------------------------------------------------------------------
    # Seamless Object Continuity Markers (Strictly 1:1 True Scale!)
    #  - Whisper-thin Keplerian orbit tracks (fading in 16.5 -> 21.5 s)
    #  - Small delicate dashed pinpoint finder rings (12 px & 9 px)
    # ------------------------------------------------------------------
    track_a = float(tr["track_a"])
    if track_a > 0.01:
        draw_orbit_trail(draw, tr["orb_st"], (130, 190, 255), track_a * 0.72)
        draw_orbit_trail(draw, tr["orb_bh"], (255, 196, 118), track_a * 0.78)
        # Tiny subtle barycenter crosshair (+)
        cmx, cmy = float(tr["cm_x"]), float(tr["cm_y"])
        cm_a = int(round(95 * track_a))
        draw.line([(cmx - 3, cmy), (cmx + 3, cmy)], fill=(190, 210, 235, cm_a), width=1)
        draw.line([(cmx, cmy - 3), (cmx, cmy + 3)], fill=(190, 210, 235, cm_a), width=1)

    for (cx, cy, r_px, alpha_f, lbl1, lbl2, col_rgb) in [
        (float(tr["st_x"]), float(tr["st_y"]), 9.0,  float(tr["ring1_a"]), "~13 M☉ BH",  "R_s = 38 km (sub-pixel)", (150, 205, 255)),
        (float(tr["bh_x"]), float(tr["bh_y"]), 12.0, float(tr["ring2_a"]), "21.2 M☉ BH", "R_s = 63 km (sub-pixel)", (255, 204, 132)),
    ]:
        if alpha_f > 0.02 and 50 < cx < WIDTH - 50 and 85 < cy < 565:
            a_ring = int(round(175 * alpha_f))
            a_txt  = int(round(225 * alpha_f))
            a_sub  = int(round(170 * alpha_f))
            draw_dashed_circle(draw, cx, cy, r_px, (*col_rgb, a_ring), n_dashes=14, width=1)
            # Crisp 1-px pinpoint center dot inside dashed finder ring
            draw.ellipse([cx - 1, cy - 1, cx + 1, cy + 1], fill=(*col_rgb, int(round(210 * alpha_f))))
            # Subtle clean two-line tag tucked neatly beside ring
            lb1 = draw.textbbox((0, 0), lbl1, font=f_tiny)
            lw1 = lb1[2] - lb1[0]
            lx = cx + r_px + 8
            if lx + 125 > WIDTH - 20:
                lx = cx - r_px - 8 - max(lw1, 118)
            ly = cy - 11
            draw.text((lx + 1, ly + 1), lbl1, font=f_tiny, fill=(3, 6, 12, a_txt))
            draw.text((lx, ly), lbl1, font=f_tiny, fill=(*col_rgb, a_txt))
            draw.text((lx + 1, ly + 14), lbl2, font=f_micro, fill=(3, 6, 12, a_sub))
            draw.text((lx, ly + 13), lbl2, font=f_micro, fill=(182, 202, 228, a_sub))

    # 1. TOP-LEFT PILL
    tl_t1 = "CYGNUS X-1 · FUTURE EVOLUTION (~90%+ FATE)"
    tl_t2 = "Miller-Jones+ 2021 · Neijssel+ 2021 · 7,240 ly"
    w_tl = max(
        draw.textbbox((0, 0), tl_t1, font=f_title)[2],
        draw.textbbox((0, 0), tl_t2, font=f_sub)[2],
    ) + 28
    draw_glass_pill(draw, (22, 18, 22 + w_tl, 72))
    draw.text((36, 26), tl_t1, font=f_title, fill=(244, 249, 255, 245))
    draw.text((36, 48), tl_t2, font=f_sub, fill=(176, 200, 228, 220))

    # 2. TOP-RIGHT PILL (Live Cosmic Time Clock + Colored Phase Dot)
    time_str = format_cosmic_time(float(tr["myr"]))
    dot_col, phase_str = phase_banner(tr)
    w_clk = draw.textbbox((0, 0), time_str, font=f_clock)[2]
    w_ph = draw.textbbox((0, 0), phase_str, font=f_phase)[2] + 16
    w_tr = max(w_clk, w_ph) + 30
    tr_x0 = WIDTH - 22 - w_tr
    draw_glass_pill(draw, (tr_x0, 18, WIDTH - 22, 74))
    draw.text((WIDTH - 36 - w_clk, 24), time_str, font=f_clock, fill=(248, 251, 255, 248))
    ph_x = WIDTH - 36 - w_ph
    draw.ellipse([ph_x, 53, ph_x + 8, 61], fill=dot_col)
    draw.text((ph_x + 14, 50), phase_str, font=f_phase, fill=(214, 228, 246, 232))

    # 3. BOTTOM-LEFT PILL (strictly y = 588..644, 76 px safe zone!)
    cam_dist = float(tr["cam_dist"])
    fov_y = math.radians(42.0)
    px_per_au = (HEIGHT / 2.0) / (cam_dist * math.tan(fov_y / 2.0))
    if cam_dist < 0.96:
        bar_au, bar_lbl = 0.10, "0.10 AU (21.5 R☉)"
    elif cam_dist < 1.24:
        bar_au, bar_lbl = 0.25, "0.25 AU (53.8 R☉)"
    else:
        bar_au, bar_lbl = 0.50, "0.50 AU (107.5 R☉)"
    bar_px = int(round(bar_au * px_per_au))

    bl_info = f"a = {tr['a_rsun']:.0f} R☉ ({tr['a_au']:.2f} AU)  ·  P = {tr['p_days']:.1f} d"
    w_bl_txt = draw.textbbox((0, 0), bl_info, font=f_small)[2]
    w_bl_lbl = draw.textbbox((0, 0), bar_lbl, font=f_small)[2]
    w_bl = max(w_bl_txt, bar_px + w_bl_lbl + 18) + 28
    draw_glass_pill(draw, (22, 588, 22 + w_bl, 644))
    bx0, by = 36, 605
    bx1 = bx0 + bar_px
    draw.line([(bx0, by), (bx1, by)], fill=(230, 242, 255, 228), width=2)
    draw.line([(bx0, by - 4), (bx0, by + 4)], fill=(230, 242, 255, 228), width=2)
    draw.line([(bx1, by - 4), (bx1, by + 4)], fill=(230, 242, 255, 228), width=2)
    draw.text((bx1 + 10, 598), bar_lbl, font=f_small, fill=(224, 238, 255, 232))
    draw.text((36, 621), bl_info, font=f_small, fill=(176, 202, 232, 220))

    # 4. BOTTOM-RIGHT PILL (strictly y = 588..644, honest 1:1 true-scale note!)
    pid = int(tr["phase_id"])
    m1, m2 = float(tr["m1"]), float(tr["m2"])
    r1 = float(tr["r_rsun"])
    if pid == 1:
        br_l1 = f"M₁ = {m1:.1f} M☉ (O9.7Iab, {r1:.1f} R☉)  +  {m2:.1f} M☉ BH"
        br_l2 = "Neijssel+ 2021 (~90%+ path) · Strict 1:1 true binary scale"
    elif pid == 2:
        br_l1 = f"M₁ = {m1:.1f} M☉ (Stripping, {r1:.1f} R☉)  +  {m2:.1f} M☉ BH"
        br_l2 = "Neijssel+ 2021 · Strict 1:1 scale · RLOF & circumbinary outflow"
    elif pid == 3:
        br_l1 = f"M₁ = {m1:.1f} M☉ (Wolf–Rayet, {r1:.1f} R☉)  +  {m2:.1f} M☉ BH"
        br_l2 = "Neijssel+ 2021 · Strict 1:1 scale · WR winds widen orbit"
    elif pid == 4 and r1 > 0.20:
        br_l1 = f"M₁ = {m1:.1f} M☉ (Collapsing, {r1:.1f} R☉)  +  {m2:.1f} M☉ BH"
        br_l2 = "Neijssel+ 2021 · Quiet direct collapse (failed supernova)"
    else:
        br_l1 = f"~{m1:.0f} M☉ BH  +  {m2:.1f} M☉ BH   (t_merge ≫ 14 Gyr)"
        br_l2 = "Neijssel+ 2021 (~90%+ path) · Strict 1:1 true scale (BHs sub-pixel; dashed rings mark positions)"

    w_br = max(
        draw.textbbox((0, 0), br_l1, font=f_small)[2],
        draw.textbbox((0, 0), br_l2, font=f_micro)[2],
    ) + 28
    br_x0 = WIDTH - 22 - w_br
    draw_glass_pill(draw, (br_x0, 588, WIDTH - 22, 644))
    draw.text((br_x0 + 14, 597), br_l1, font=f_small, fill=(242, 248, 255, 240))
    draw.text((br_x0 + 14, 622), br_l2, font=f_micro, fill=(168, 192, 222, 212))

    rgba.alpha_composite(ov)
    return rgba.convert("RGB")


def load_fonts():
    return (
        ImageFont.truetype(FONT_SANS_BOLD, 15),
        ImageFont.truetype(FONT_SANS_REG, 11),
        ImageFont.truetype(FONT_MONO_BOLD, 19),
        ImageFont.truetype(FONT_SANS_BOLD, 11),
        ImageFont.truetype(FONT_SANS_REG, 13),
        ImageFont.truetype(FONT_SANS_REG, 12),
        ImageFont.truetype(FONT_SANS_REG, 11),
        ImageFont.truetype(FONT_SANS_REG, 10),
    )


def render_check_stills(tracks, fonts):
    for f_idx, out_path in STILLS.items():
        tr = tracks[f_idx]
        tmp_ppm = BASE_DIR / "_tmp_still.ppm"
        subprocess.run(
            [str(CPP_BIN), "preview_t", f"{tr['t']:.4f}", str(tmp_ppm), str(WIDTH), str(HEIGHT)],
            check=True,
        )
        img = Image.open(tmp_ppm).convert("RGB")
        out = overlay_omega_hud(img, tr, fonts)
        out.save(out_path, optimize=True)
        tmp_ppm.unlink(missing_ok=True)
        print(f"Saved v3 QA still (frame {f_idx}, t={tr['t']:.1f}s): {out_path} ({out_path.stat().st_size:,} bytes)")


def main():
    check_only = "--check-stills" in sys.argv
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    if "--no-compile" not in sys.argv:
        compile_renderer()
    tracks = get_track_data(N_FRAMES)
    fonts = load_fonts()

    if check_only:
        render_check_stills(tracks, fonts)
        return

    f_start, f_end, out_mp4 = 0, N_FRAMES, VIDEO_OUT
    if "--chunk" in sys.argv:
        ci = sys.argv.index("--chunk")
        f_start = int(sys.argv[ci + 1])
        f_end = int(sys.argv[ci + 2])
        out_mp4 = Path(sys.argv[ci + 3])

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    ff_cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24",
        "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "17", "-preset", "medium", "-movflags", "+faststart",
        str(out_mp4),
    ]

    render_proc = subprocess.Popen(
        [str(CPP_BIN), "stream_range", str(f_start), str(f_end), str(N_FRAMES), str(WIDTH), str(HEIGHT)],
        stdout=subprocess.PIPE,
    )
    ff_proc = subprocess.Popen(
        ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )

    frame_bytes = WIDTH * HEIGHT * 3
    for f_idx in range(f_start, f_end):
        raw = b""
        while len(raw) < frame_bytes:
            chunk = render_proc.stdout.read(frame_bytes - len(raw))
            if not chunk:
                break
            raw += chunk
        if len(raw) != frame_bytes:
            raise RuntimeError(f"Short read at frame {f_idx}: got {len(raw)} bytes")

        tr = tracks[f_idx]
        raw_img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
        final_img = overlay_omega_hud(raw_img, tr, fonts)

        if f_idx in STILLS:
            out_p = STILLS[f_idx]
            final_img.save(out_p, optimize=True)
            print(f"Saved v3 QA still (frame {f_idx}, t={tr['t']:.1f}s): {out_p} ({out_p.stat().st_size:,} bytes)")
        if f_idx == HERO_FRAME_IDX:
            final_img.save(PREVIEW_OUT, optimize=True)
            print(f"Saved hero preview: {PREVIEW_OUT} ({PREVIEW_OUT.stat().st_size:,} bytes)")

        ff_proc.stdin.write(final_img.tobytes())

    ff_proc.stdin.close()
    render_rc = render_proc.wait()
    ff_stderr = ff_proc.stderr.read().decode("utf-8", errors="ignore")
    ff_rc = ff_proc.wait()

    if render_rc != 0:
        raise RuntimeError(f"render_future failed with code {render_rc}")
    if ff_rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {ff_rc}:\n{ff_stderr[-500:]}")

    print(f"Saved video chunk/output: {out_mp4} ({out_mp4.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
