#!/usr/bin/env python3
"""
Cygnus X-1 Feature-Film Photorealistic Visible-Light Cinema Orchestrator (v4)

Compiles and runs `render_cinema.cpp` (C++17 + OpenMP 1:1 true-physical-scale
SDO-detail supergiant + Interstellar-grade compact relativistic disk + braided
volumetric L1 stream & helical synchrotron jet engine), composites a sleek minimal
HUD strictly above the 64 px bottom safe zone (y <= 640 in 720p), saves
`cinema_preview.png`, `_v4_quadrature.png`, `_v4_closeup_bridge.png`, and a
2x zoomed `_v4_detail_crop.png` (showing granulation + L1 hotspot + compact disk),
and encodes `cinema.mp4` (1280x720, 30 fps, 14.0 s / 420 frames, H.264 yuv420p
-crf 17 -preset medium -movflags +faststart).
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path("/home/antigravity/bh-orbits-studio/cygnus-x1")
DATASET_PATH = BASE_DIR / "dataset.json"
CPP_SRC = BASE_DIR / "render_cinema.cpp"
CPP_BIN = BASE_DIR / "render_cinema"
PREVIEW_OUT = BASE_DIR / "cinema_preview.png"
STILL_QUAD_OUT = BASE_DIR / "_v4_quadrature.png"
STILL_BRIDGE_OUT = BASE_DIR / "_v4_closeup_bridge.png"
STILL_CROP_OUT = BASE_DIR / "_v4_detail_crop.png"
VIDEO_OUT = BASE_DIR / "cinema.mp4"

WIDTH = 1280
HEIGHT = 720
FPS = 30
N_FRAMES = 420  # 14.0 seconds @ 30 fps unbroken 3D circling camera glide
QUAD_FRAME_IDX = int(round(0.08 * N_FRAMES))  # u=0.08 -> phi=0.250 wide quadrature

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"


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


def draw_text_shadow(draw, xy, text, font, fill, shadow=(3, 5, 12, 225), offset=(1, 2)):
    x, y = xy
    draw.text((x + offset[0], y + offset[1]), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=fill)


def build_static_hud(dataset):
    hud = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)

    f_title = ImageFont.truetype(FONT_SANS_BOLD, 24)
    f_sub = ImageFont.truetype(FONT_SANS_REG, 13)
    f_note = ImageFont.truetype(FONT_SANS_REG, 11)

    p = dataset["cygnus_x1"]["system_parameters"]
    m_bh = p["bh_mass_msun"]["value"]
    m_st = p["donor_mass_msun"]["value"]
    r_st = p["donor_radius_rsun"]["value"]
    d_kpc = p["distance_kpc"]["value"]

    draw_text_shadow(draw, (32, 22), "C Y G N U S   X - 1", f_title, (246, 250, 255, 245))
    draw.line([(32, 54), (252, 54)], fill=(125, 188, 255, 140), width=1)
    draw_text_shadow(
        draw, (32, 61),
        f"1:1 True Physical Scale  ·  {m_st:.1f} M☉ O9.7 Iab Supergiant ({r_st:.1f} R☉) + {m_bh:.1f} M☉ Black Hole  ·  d = {d_kpc:.2f} kpc",
        f_sub, (204, 222, 246, 228),
    )

    note = "True 1:1 physical scale  ·  Miller-Jones+21 orbit & Prabu+25 wind-bent helical jet"
    bbox = draw.textbbox((0, 0), note, font=f_note)
    nw = bbox[2] - bbox[0]
    draw_text_shadow(draw, (WIDTH - 32 - nw, 628), note, f_note, (168, 190, 218, 196))

    return hud


def overlay_dynamic_hud(img_rgb, static_hud, tr, P_days, f_mono, f_small, f_tiny):
    rgba = img_rgb.convert("RGBA")
    rgba.alpha_composite(static_hud)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    phi_raw = float(tr["phi"])
    phi_mod = phi_raw % 1.0
    day_in_orb = phi_mod * P_days

    if phi_mod < 0.06 or phi_mod > 0.94:
        conj = "SUPERIOR CONJUNCTION  (BH behind HDE 226868)"
        conj_col = (145, 208, 255, 236)
    elif abs(phi_mod - 0.5) < 0.06:
        conj = "INFERIOR CONJUNCTION  (BH in front of HDE 226868)"
        conj_col = (255, 208, 130, 240)
    else:
        conj = "5.60-DAY CLOCKWISE BINARY  (a = 52.5 R☉ · e = 0.019)"
        conj_col = (205, 222, 242, 220)

    # Bottom-left live clock strictly above 64 px bottom safe zone (y = 598..638)
    clock_str = f"PHASE φ = {phi_mod:0.3f}   ·   DAY {day_in_orb:0.2f} / {P_days:0.2f} d"
    draw_text_shadow(draw, (32, 600), clock_str, f_mono, (244, 249, 255, 242))
    draw_text_shadow(draw, (32, 622), conj, f_small, conj_col)

    # Bottom-right dynamic scale bar strictly above 64 px bottom safe zone (y = 592..618)
    cam_dist = float(tr["cam_dist"])
    fov_y = math.radians(42.0)
    px_per_au = (HEIGHT / 2.0) / (cam_dist * math.tan(fov_y / 2.0))
    bar_px = int(round(0.10 * px_per_au))
    bx1 = WIDTH - 34
    bx0 = bx1 - bar_px
    by = 612
    draw.line([(bx0, by), (bx1, by)], fill=(230, 242, 255, 222), width=2)
    draw.line([(bx0, by - 4), (bx0, by + 4)], fill=(230, 242, 255, 222), width=2)
    draw.line([(bx1, by - 4), (bx1, by + 4)], fill=(230, 242, 255, 222), width=2)
    lbl = "0.10 AU  (21.5 R☉)"
    lb = draw.textbbox((0, 0), lbl, font=f_small)
    lw = lb[2] - lb[0]
    draw_text_shadow(draw, ((bx0 + bx1) // 2 - lw // 2, by - 20), lbl, f_small, (220, 236, 252, 228))

    # Whisper-thin dynamic hairline callout pointing cleanly to the sub-pixel 21.2 M_sun BH core
    bx, by_pt = float(tr["bh_x"]), float(tr["bh_y"])
    sx, sy_pt = float(tr["st_x"]), float(tr["st_y"])
    if 110 < bx < WIDTH - 110 and 95 < by_pt < 540:
        dx_st = bx - sx
        side = 1.0 if dx_st >= -15.0 else -1.0
        disk_px = max(32.0, 0.038 * px_per_au)
        x0 = bx + side * (disk_px + 8.0)
        y0 = by_pt + 14.0
        x1 = bx + side * (disk_px + 54.0)
        y1 = min(535.0, max(105.0, by_pt + 34.0))
        x2 = x1 + side * 22.0
        line_col = (255, 212, 148, 165) if tr["bh_vis"] else (175, 195, 220, 110)
        draw.line([(x0, y0), (x1, y1), (x2, y1)], fill=line_col, width=1)
        draw.ellipse([x0 - 2, y0 - 2, x0 + 2, y0 + 2], fill=line_col)

        txt1 = "21.2 M☉ BH (R_s = 63 km, sub-pixel)"
        txt2 = "Compact relativistic disk (~6.7 R☉)"
        t1b = draw.textbbox((0, 0), txt1, font=f_tiny)
        t2b = draw.textbbox((0, 0), txt2, font=f_tiny)
        w1 = t1b[2] - t1b[0]
        w2 = t2b[2] - t2b[0]
        if side > 0:
            tx1 = min(WIDTH - 26 - w1, x2 + 7)
            tx2 = min(WIDTH - 26 - w2, x2 + 7)
        else:
            tx1 = max(26, x2 - 7 - w1)
            tx2 = max(26, x2 - 7 - w2)
        draw_text_shadow(draw, (tx1, y1 - 13), txt1, f_tiny, (255, 228, 182, 228))
        draw_text_shadow(draw, (tx2, y1 + 2), txt2, f_tiny, (188, 210, 238, 198))

    rgba.alpha_composite(ov)
    return rgba.convert("RGB")


def save_detail_crop(raw_bridge_img, tr):
    """Save a crisp 2x zoomed crop (1280x720) centered on the supergiant granulation + L1 hotspot + compact relativistic disk."""
    cx = int(round(0.42 * float(tr["st_x"]) + 0.58 * float(tr["bh_x"])))
    cy = int(round(0.50 * float(tr["st_y"]) + 0.50 * float(tr["bh_y"])))
    cw, ch = WIDTH // 2, HEIGHT // 2  # 640x360 -> 2x upscale to 1280x720!
    x0 = max(0, min(WIDTH - cw, cx - cw // 2))
    y0 = max(0, min(HEIGHT - ch, cy - ch // 2))
    crop = raw_bridge_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    crop.save(STILL_CROP_OUT, optimize=True)
    print(f"Saved 2x detail crop: {STILL_CROP_OUT} ({STILL_CROP_OUT.stat().st_size:,} bytes)")


def render_check_stills(dataset, static_hud, f_mono, f_small, f_tiny):
    P_days = float(dataset["cygnus_x1"]["orbital_elements"]["period_days"])
    tracks = get_track_data(N_FRAMES)
    best_bridge_idx = max(
        range(int(0.58 * N_FRAMES), int(0.95 * N_FRAMES)),
        key=lambda i: abs(tracks[i]["bh_x"] - tracks[i]["st_x"]) if tracks[i]["bh_vis"] else 0.0,
    )
    print(f"Selected v4 check frames: QUAD={QUAD_FRAME_IDX} (u={tracks[QUAD_FRAME_IDX]['u']:.3f}, phi={tracks[QUAD_FRAME_IDX]['phi']:.3f}), "
          f"BRIDGE={best_bridge_idx} (u={tracks[best_bridge_idx]['u']:.3f}, phi={tracks[best_bridge_idx]['phi']:.3f})")

    for idx, out_path in [(QUAD_FRAME_IDX, STILL_QUAD_OUT), (best_bridge_idx, STILL_BRIDGE_OUT)]:
        tr = tracks[idx]
        tmp_ppm = BASE_DIR / "_tmp_check.ppm"
        subprocess.run(
            [str(CPP_BIN), "preview_u", f"{tr['u']:.6f}", str(tmp_ppm), str(WIDTH), str(HEIGHT)],
            check=True,
        )
        raw_img = Image.open(tmp_ppm).convert("RGB")
        if idx == best_bridge_idx:
            save_detail_crop(raw_img, tr)
        out = overlay_dynamic_hud(raw_img, static_hud, tr, P_days, f_mono, f_small, f_tiny)
        out.save(out_path, optimize=True)
        tmp_ppm.unlink(missing_ok=True)
        print(f"Saved still: {out_path} ({out_path.stat().st_size:,} bytes)")


def main():
    check_only = "--check-stills" in sys.argv
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    P_days = float(dataset["cygnus_x1"]["orbital_elements"]["period_days"])

    compile_renderer()
    static_hud = build_static_hud(dataset)
    f_mono = ImageFont.truetype(FONT_MONO, 14)
    f_small = ImageFont.truetype(FONT_SANS_REG, 12)
    f_tiny = ImageFont.truetype(FONT_SANS_REG, 11)

    if check_only:
        render_check_stills(dataset, static_hud, f_mono, f_small, f_tiny)
        return

    tracks = get_track_data(N_FRAMES)
    best_bridge_idx = max(
        range(int(0.58 * N_FRAMES), int(0.95 * N_FRAMES)),
        key=lambda i: abs(tracks[i]["bh_x"] - tracks[i]["st_x"]) if tracks[i]["bh_vis"] else 0.0,
    )
    print(f"Keyframes: QUAD={QUAD_FRAME_IDX} (u={tracks[QUAD_FRAME_IDX]['u']:.3f}), "
          f"BRIDGE={best_bridge_idx} (u={tracks[best_bridge_idx]['u']:.3f})")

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
        str(VIDEO_OUT),
    ]

    render_proc = subprocess.Popen(
        [str(CPP_BIN), "stream", str(N_FRAMES), str(WIDTH), str(HEIGHT)],
        stdout=subprocess.PIPE,
    )
    ff_proc = subprocess.Popen(
        ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )

    frame_bytes = WIDTH * HEIGHT * 3
    for f_idx in range(N_FRAMES):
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
        if f_idx == best_bridge_idx:
            save_detail_crop(raw_img, tr)
        final_img = overlay_dynamic_hud(raw_img, static_hud, tr, P_days, f_mono, f_small, f_tiny)

        if f_idx == QUAD_FRAME_IDX:
            final_img.save(STILL_QUAD_OUT, optimize=True)
            print(f"Saved {STILL_QUAD_OUT} ({STILL_QUAD_OUT.stat().st_size:,} bytes)")
        if f_idx == best_bridge_idx:
            final_img.save(STILL_BRIDGE_OUT, optimize=True)
            final_img.save(PREVIEW_OUT, optimize=True)
            print(f"Saved hero {PREVIEW_OUT} & {STILL_BRIDGE_OUT} ({PREVIEW_OUT.stat().st_size:,} bytes)")

        ff_proc.stdin.write(final_img.tobytes())

    ff_proc.stdin.close()
    render_rc = render_proc.wait()
    ff_stderr = ff_proc.stderr.read().decode("utf-8", errors="ignore")
    ff_rc = ff_proc.wait()

    if render_rc != 0:
        raise RuntimeError(f"render_cinema failed with code {render_rc}")
    if ff_rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {ff_rc}:\n{ff_stderr[-500:]}")

    print(f"Saved cinema video: {VIDEO_OUT} ({VIDEO_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
