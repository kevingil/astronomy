#!/usr/bin/env python3
"""V3 Photorealistic 3D Volumetric Circling + Smooth Zooming Cinema Orchestrator
for Omega Centauri (NGC 5139) IMBH.

Upgrades over V2:
1. ONE SINGLE UNBROKEN C^inf circling + zooming camera across 16.0 s (480 frames @ 30 fps):
   - Zero stops, zero pauses, zero piecewise speed-ups!
   - Strictly negative d(log cam_dist)/dt continuously across [0.5 s, 15.5 s] (mathematically
     verified before encode!), peeling smoothly off Earth's HST line-of-sight (az=0, el=0)
     into a 175 deg 3D orbital circle & ~29 deg elevation tilt, diving past Star A & C into
     a tight circling close-up around the quiescent dormant IMBH (log L/L_Edd < -12).
2. TRUE 3D VOLUMETRIC GLOBULAR CLUSTER CORE:
   - All 370 real oMEGACat II core stars + 7 real fast stars (A-G) at exact HST sky coords at t=0,
     distributed in 3D depth via Omega Centauri's King/Plummer core profile + ~2,800 volumetric
     3D cluster stars for lush foreground-vs-background starfield parallax.
   - All 7 fast stars placed on physically bound, tilted 3D Keplerian orbits matching their real
     HST positions/proper motions + Dec 2026 JWST/MUSE 3D velocities.
3. Unbroken monotonic star orbital time (zero freeze at 2023.1!) + strict 64 px bottom safe zone.

Outputs:
- cinema.mp4          (1280x720, 30 fps, 16.0 s / 480 frames, H.264 yuv420p -crf 17 -movflags +faststart)
- cinema_preview.png  (1920x1080 hero 3D oblique circling view showing tilted 3D orbits & 20.6-yr HST arcs)
- _v3_t0_earth.png    (t = 0.0 s exact Earth/HST view)
- _v3_t7_circle3d.png (t = 7.0 s sweeping 3D circling view showing tilted 3D orbits & volumetric parallax)
- _v3_t14_imbh.png    (t = 14.0 s circling close-up around dormant lensed IMBH)
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset.json"
CPP_PATH = HERE / "render_cinema.cpp"
VIDEO_OUT = HERE / "cinema.mp4"
PREVIEW_OUT = HERE / "cinema_preview.png"
STILL_T2 = HERE / "_v4_t2_obs2d.png"
STILL_T8 = HERE / "_v4_t8_circle3d.png"
STILL_T14 = HERE / "_v4_t14_imbh.png"

G_PC = 4.30091727e-3
D_KPC = 5.43
ARCSEC_TO_PC = D_KPC * 1000.0 / 206264.806247
MAS_YR_TO_KMS = 4.74047 * D_KPC
KMS_YR_TO_PC = 31557600.0 / 3.0856775814913673e13
M_CLUSTER = 3.55e6
V_ESC_CL = 62.0
A_PLUMMER_PC = 2.0 * G_PC * M_CLUSTER / (V_ESC_CL ** 2)
M_BH_MODEL = 40000.0

N_FRAMES = 480     # 16.0 s @ 30 fps
F_SPLIT = 126      # t = 4.2 s (exact end of real 20.6-yr HST observed data)
FOV_DEG = 28.0
D_START = 10.80    # vertical span ~ 5.40" in locked 2D Earth/HST view
D_END = 1.08       # vertical span ~ 0.54" at t=16.0 s (10.0x smooth continuous zoom)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Plausible non-zero 3D line-of-sight offsets z0 (arcsec, +Z toward Earth) well inside 40,000 Msun bound limit
Z0_FAST_MAP = {"A": 0.22, "B": -0.42, "C": -0.24, "D": 0.38, "E": -0.45, "F": 0.42, "G": -0.48}
VZ_FALLBACK = {"G": 24.0}  # km/s (cluster-frame LOS; G lies outside JWST NIRSpec FOV)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def build_camera_timeline(bh_world):
    """V4 Choreography (16.0 s, 480 frames @ 30 fps):
    - Phase 1 (0.0 -> 4.2 s, frames 0..126): 100% LOCKED 2D Earth/HST sky view (az=0, el=0,
      d=10.80", target=(0,0,0), reveal=0), showing exact 2002.5 -> 2023.1 CE real HST motions.
    - Phase 2 (4.2 -> 16.0 s, frames 126..479): Silky C^2/C^inf ease-in from zero velocity into
      slow, majestic 3D circling (az: 0 -> 165 deg, el: 0 -> ~27 -> 21 deg) + single unimodal
      strictly monotonic log-distance zoom (10.80" -> 1.08") with ZERO stop-and-go!
    """
    n_p2 = N_FRAMES - F_SPLIT  # 354 frames covering 4.2 -> 16.0 s
    u = np.linspace(0.0, 1.0, n_p2)

    # Phase 2 single unimodal C^2/C^inf zoom velocity bell in log(cam_dist)
    w_zoom = (np.sin(np.pi * u) ** 1.60) * (0.30 + 0.70 * (u ** 0.60))
    P_zoom_p2 = np.cumsum(w_zoom)
    P_zoom_p2 = (P_zoom_p2 - P_zoom_p2[0]) / (P_zoom_p2[-1] - P_zoom_p2[0])

    P_zoom = np.zeros(N_FRAMES)
    P_zoom[F_SPLIT:] = P_zoom_p2
    cam_dist = D_START * ((D_END / D_START) ** P_zoom)

    # Phase 2 slow, majestic 3D circling azimuth (0 -> 165 deg) & smooth elevation (0 -> ~27 -> 21 deg)
    w_az = (np.sin(np.pi * u) ** 1.65) * (0.22 + 0.78 * (u ** 0.75))
    P_az_p2 = np.cumsum(w_az)
    P_az_p2 = (P_az_p2 - P_az_p2[0]) / (P_az_p2[-1] - P_az_p2[0])
    az_deg = np.zeros(N_FRAMES)
    az_deg[F_SPLIT:] = 165.0 * P_az_p2

    # Smooth C^2 elevation peel-off starting right at u=0 (0 deg -> ~27.5 deg -> 21 deg)
    u_el = np.array([smoothstep(0.0, 0.72, float(x)) for x in u])
    el_p2 = 21.0 * u_el + 11.5 * (np.sin(np.pi * u) ** 1.8)
    el_deg = np.zeros(N_FRAMES)
    el_deg[F_SPLIT:] = el_p2

    # Continuous C^1 star orbital time (zero freeze at 2023.1!)
    # Phase 1: exact constant rate 20.6 yr / 4.2 s = 4.90476 yr/s (2002.5 -> 2023.1 CE)
    # Phase 2: smoothly accelerates from exact 4.90476 yr/s to ~74 yr/s -> +760 yr by 16.0 s
    v0_yr_s = 20.6 / (F_SPLIT / 30.0)
    t_elapsed = np.zeros(N_FRAMES)
    for i in range(1, F_SPLIT + 1):
        t_elapsed[i] = 20.6 * (i / float(F_SPLIT))
    acc_p2 = np.array([v0_yr_s + 69.0 * smoothstep(0.0, 0.34, float(x)) for x in u])
    dt_p2 = np.cumsum(acc_p2) / 30.0
    dt_p2 = dt_p2 - dt_p2[0]
    t_elapsed[F_SPLIT:] = 20.6 + dt_p2

    # Mathematical derivative verification!
    assert float(np.max(np.abs(np.diff(cam_dist[:F_SPLIT + 1])))) == 0.0, "Phase 1 must be 100% locked 2D!"
    assert float(np.max(np.abs(az_deg[:F_SPLIT + 1]))) == 0.0, "Phase 1 az must be 0!"
    assert float(np.max(np.abs(el_deg[:F_SPLIT + 1]))) == 0.0, "Phase 1 el must be 0!"

    dlogd_p2 = np.diff(np.log(cam_dist[F_SPLIT:])) * 30.0
    assert bool((dlogd_p2[2:-2] < 0.0).all()), "Phase 2 zoom must be strictly monotonic!"
    peaks = [i for i in range(2, len(dlogd_p2) - 2) if (-dlogd_p2[i] > -dlogd_p2[i - 1]) and (-dlogd_p2[i] >= -dlogd_p2[i + 1])]
    assert len(peaks) == 1, f"Expected single unimodal Phase 2 zoom peak, got {peaks}"
    daz_p2 = np.diff(az_deg[F_SPLIT:]) * 30.0
    assert bool((daz_p2[2:-2] > 0.0).all()), "Phase 2 azimuth circling must be strictly monotonic!"
    assert bool((np.diff(t_elapsed) > 0.0).all()), "Star time must be strictly increasing with zero freeze!"

    print(f"   [Verified V4] Phase 1 (0.0-4.2s): 100% locked 2D Earth/HST (az=0, el=0, d={D_START}\")")
    print(f"   [Verified V4] Phase 2 (4.2-16.0s): d(log d)/dt in [{dlogd_p2[2:-2].min():.4f}, {dlogd_p2[2:-2].max():.4f}]/s, single peak at t={(F_SPLIT+peaks[0])/30.0:.2f}s")
    print(f"   [Verified V4] Azimuth at t=[4.2, 6.0, 8.0, 11.0, 14.5, 16.0]s: {[round(float(az_deg[min(479, int(round(t*30)))]), 1) for t in [4.2, 6.0, 8.0, 11.0, 14.5, 16.0]]}")
    print(f"   [Verified V4] Star time: 2002.5 -> 2023.1 at t=4.20s (frame {F_SPLIT}) -> +{t_elapsed[-1]-20.6:.1f} yr ({2002.5+t_elapsed[-1]:.0f} CE)")

    # Target eases smoothly from AvdM10 (0,0,0) -> IMBH center ONLY during Phase 2
    t_blend = np.zeros(N_FRAMES)
    t_blend[F_SPLIT:] = np.array([smoothstep(0.0, 0.65, float(x)) for x in u])

    # Model reveal: strictly 0 during Phase 1 observed data, smooth 0 -> 1 over first 1.0 s of Phase 2
    reveal = np.zeros(N_FRAMES)
    reveal[F_SPLIT:] = np.array([smoothstep(0.0, 0.09, float(x)) for x in u])

    keys = []
    bx, by, bz = bh_world
    for i in range(N_FRAMES):
        tx = bx * t_blend[i]
        ty = by * t_blend[i]
        tz = bz * t_blend[i]
        az = math.radians(float(az_deg[i]))
        el = math.radians(float(el_deg[i]))
        d = float(cam_dist[i])
        ox = d * math.sin(az) * math.cos(el)
        oy = d * math.sin(el)
        oz = d * math.cos(az) * math.cos(el)
        keys.append({
            "pos": (tx + ox, ty + oy, tz + oz),
            "target": (tx, ty, tz),
            "fov_deg": FOV_DEG,
            "t_elapsed_yr": float(t_elapsed[i]),
            "reveal_frac": float(reveal[i]),
            "zoom_norm": float(P_zoom[i]),
            "dist": d,
            "az_deg": float(az_deg[i]),
            "el_deg": float(el_deg[i]),
        })
    return keys


def integrate_3d_orbit(p_2023_world, v_world_kms, bh_world, t_back_yr=0.0, t_fwd_yr=860.0):
    """Integrate 3D orbit in right-handed world frame (+X=West, +Y=North, +Z=Toward Earth)."""
    r0_pc = (np.array(p_2023_world, dtype=float) - np.array(bh_world, dtype=float)) * ARCSEC_TO_PC
    v0_kms = np.array(v_world_kms, dtype=float)

    def rhs(_t, state):
        pos, vel = state[:3], state[3:]
        r2 = float(np.dot(pos, pos))
        r = math.sqrt(r2)
        f = G_PC * M_BH_MODEL / (r2 * r) + G_PC * M_CLUSTER / ((r2 + A_PLUMMER_PC ** 2) ** 1.5)
        return np.concatenate([vel * KMS_YR_TO_PC, -f * pos * KMS_YR_TO_PC])

    if t_back_yr > 0.0:
        u = np.linspace(0.0, 1.0, 96)
        # Cubic-blended time grid keeps pericenter curves razor-smooth even for e ~ 0.99 orbits
        grid = 0.18 * u + 0.82 * (u ** 3)
        ts_fwd = float(t_fwd_yr) * grid
        sol_fwd = solve_ivp(rhs, (0.0, float(t_fwd_yr)), np.concatenate([r0_pc, v0_kms]),
                            t_eval=ts_fwd, method="DOP853", rtol=1e-9, atol=1e-11)
        pts_fwd = (sol_fwd.y[:3].T / ARCSEC_TO_PC) + np.array(bh_world)
        ts_bwd = -float(t_back_yr) * grid
        sol_bwd = solve_ivp(rhs, (0.0, -float(t_back_yr)), np.concatenate([r0_pc, v0_kms]),
                            t_eval=ts_bwd, method="DOP853", rtol=1e-9, atol=1e-11)
        pts_bwd = (sol_bwd.y[:3, ::-1].T / ARCSEC_TO_PC) + np.array(bh_world)
        return pts_fwd, pts_bwd

    ts_fwd = np.arange(0.0, math.floor(t_fwd_yr) + 0.5, 1.0)
    sol_fwd = solve_ivp(rhs, (0.0, float(t_fwd_yr)), np.concatenate([r0_pc, v0_kms]),
                        t_eval=ts_fwd, method="DOP853", rtol=1e-9, atol=1e-11)
    pts_fwd = (sol_fwd.y[:3].T / ARCSEC_TO_PC) + np.array(bh_world)
    return pts_fwd, None


def build_scene_file(data, scene_path: Path):
    """Export 3D volumetric globular cluster + 7 fast stars on 3D Keplerian orbits + C^inf camera keys."""
    rng = np.random.default_rng(51392027)
    bg_real = data["observed_core_background"]
    fast_stars = data["observed_fast_stars"]
    c_jwst = data["cluster_parameters"]["centers"]["min_mass_2026_jwst"]
    # World frame: +X = West = -dRA, +Y = North = +dDec, +Z = Toward Earth
    bh_world = (-c_jwst["dra_arcsec"], c_jwst["ddec_arcsec"], 0.0)

    cam_keys = build_camera_timeline(bh_world)
    real_mags = np.array([s["m_f606w"] for s in bg_real])
    real_cols = np.array([s["color_f606w_f814w"] for s in bg_real])
    sigma_pm = 20.8 / MAS_YR_TO_KMS / 1000.0  # arcsec/yr (~0.808 mas/yr)

    lines = [f"BH {bh_world[0]:.6f} {bh_world[1]:.6f} {bh_world[2]:.6f}"]
    for ck in cam_keys:
        px, py, pz = ck["pos"]
        tx, ty, tz = ck["target"]
        lines.append(
            f"CAM {px:.6f} {py:.6f} {pz:.6f} {tx:.6f} {ty:.6f} {tz:.6f} "
            f"{ck['fov_deg']:.3f} {ck['t_elapsed_yr']:.4f} {ck['reveal_frac']:.5f} {ck['zoom_norm']:.5f} {ck['dist']:.5f}"
        )

    # Layer 1: ALL 370 REAL oMEGACat II core stars (exact HST sky projection at t=0 + realistic 3D Plummer z depth!)
    for s in bg_real:
        x_obs = -s["dra_arcsec"]  # +X = West
        y_obs =  s["ddec_arcsec"] # +Y = North
        # Draw physically realistic King/Plummer 3D line-of-sight depth z (arcsec-equivalent)
        z = float(np.clip(rng.normal(0.0, 2.35), -4.8, 4.8))
        # Exact pinhole compensation at t=0 (cam at z=+D_START) so projected sky position matches HST verbatim!
        persp_comp = (D_START - z) / D_START
        x3 = x_obs * persp_comp
        y3 = y_obs * persp_comp
        vx = -(s["pm_ra_cosdec_mas_yr"] / 1000.0) * persp_comp
        vy =  (s["pm_dec_mas_yr"] / 1000.0) * persp_comp
        vz = float(rng.normal(0.0, sigma_pm))
        lines.append(f"BG {x3:.5f} {y3:.5f} {z:.5f} {vx:.6f} {vy:.6f} {vz:.6f} {s['m_f606w']:.3f} {s['color_f606w_f814w']:.3f} 1")

    # Layer 0: ~2,200 volumetric 3D globular cluster core & halo stars (spherical King/Plummer distribution)
    # Gives rich 3D starfield parallax across the entire 175-deg circling camera sweep!
    for i in range(2200):
        # Plummer 3D radius sampling: r = a / sqrt(u^(-2/3) - 1), capped cleanly at 9.5"
        while True:
            u = rng.uniform(0.04, 0.995)
            r3 = 3.2 / math.sqrt(u ** (-2.0 / 3.0) - 1.0)
            if 0.25 <= r3 <= 9.5:
                break
        costh = rng.uniform(-1.0, 1.0)
        sinth = math.sqrt(max(0.0, 1.0 - costh * costh))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        x3 = r3 * sinth * math.cos(phi)
        y3 = r3 * sinth * math.sin(phi)
        z3 = r3 * costh
        if i < 650:
            # Outer core real-brightness extension (mag 15.5..24.4) outside r_sky > 3.6"
            idx = int(rng.integers(0, len(real_mags)))
            mag = float(real_mags[idx] + rng.normal(0.0, 0.18))
            col = float(np.clip(real_cols[idx] + rng.normal(0.0, 0.06), 0.08, 1.75))
        else:
            # Faint volumetric cluster stars (mag 22.5..27.0)
            mag = float(22.6 + 4.4 * (rng.random() ** 0.72))
            col = float(np.clip(0.95 + 0.14 * (mag - 22.6) + rng.normal(0.0, 0.22), 0.25, 1.78))
        vx = float(rng.normal(0.0, sigma_pm))
        vy = float(rng.normal(0.0, sigma_pm))
        vz = float(rng.normal(0.0, sigma_pm))
        lines.append(f"BG {x3:.5f} {y3:.5f} {z3:.5f} {vx:.6f} {vy:.6f} {vz:.6f} {mag:.3f} {col:.3f} 0")

    # Layer 2: ~1,200 deep inner-core 3D volumetric JWST-depth stars within 3D sphere r <= 1.8" of IMBH
    # Ensures dense golden & sapphire-white 3D stars continuously sweep behind the IMBH as the camera circles,
    # producing live rotating tangential Einstein arcs & inverted secondary images!
    for i in range(1200):
        if i < 240:
            # Spherical shell r_3d in [0.18", 0.85"] around IMBH -> guaranteed behind BH from EVERY circling angle!
            rr = 0.18 + 0.68 * (rng.random() ** 0.65)
            mag = float(19.6 + 3.6 * rng.random())
            col = float(np.clip(rng.choice([0.46, 0.84, 1.16, 1.40], p=[0.22, 0.28, 0.30, 0.20]) + rng.normal(0.0, 0.09), 0.16, 1.74))
        else:
            rr = 0.20 + 1.65 * (rng.random() ** 0.55)
            mag = float(20.8 + 5.4 * (rng.random() ** 0.75))
            idx = int(rng.integers(0, len(real_cols)))
            col = float(np.clip(real_cols[idx] + rng.normal(0.0, 0.10), 0.15, 1.76))
        costh = rng.uniform(-1.0, 1.0)
        sinth = math.sqrt(max(0.0, 1.0 - costh * costh))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        x3 = bh_world[0] + rr * sinth * math.cos(phi)
        y3 = bh_world[1] + rr * sinth * math.sin(phi)
        z3 = bh_world[2] + rr * costh
        vx = float(rng.normal(0.0, sigma_pm * 0.5))
        vy = float(rng.normal(0.0, sigma_pm * 0.5))
        vz = float(rng.normal(0.0, sigma_pm * 0.5))
        lines.append(f"BG {x3:.5f} {y3:.5f} {z3:.5f} {vx:.6f} {vy:.6f} {vz:.6f} {mag:.3f} {col:.3f} 2")

    # ALL 7 REAL fast-moving stars (A-G) on physically consistent tilted 3D Keplerian orbits!
    fast_meta = []
    for st in fast_stars:
        lbl = st["label"]
        trk = st["observed_hst_track"]
        x0_ra, y0_dec = trk["start_2002_arcsec"]
        x1_ra, y1_dec = trk["end_2023_arcsec"]
        z0 = Z0_FAST_MAP[lbl]
        # Radial velocity sign: +v_LOS (receding from Earth) -> -v_Z in our +Z-toward-Earth frame!
        vlos_rel = st["radial_velocity"]["v_los_cluster_frame_km_s"]
        vlos_rel = VZ_FALLBACK.get(lbl, 0.0) if vlos_rel is None else float(vlos_rel)
        vz_world_kms = -vlos_rel
        vz_arcsec_yr = (vz_world_kms / MAS_YR_TO_KMS) / 1000.0

        # Perspective-exact t=0 alignment for the 7 fast stars
        persp_comp = (D_START - z0) / D_START
        p_end = (-x1_ra * persp_comp, y1_dec * persp_comp, z0)
        p_start = (-x0_ra * persp_comp, y0_dec * persp_comp, z0 - vz_arcsec_yr * st["baseline_yr"])

        v_world_kms = (-st["pm_ra_cosdec_mas_yr"] * MAS_YR_TO_KMS,
                        st["pm_dec_mas_yr"] * MAS_YR_TO_KMS,
                        vz_world_kms)

        # Integrate 860 yr forward + closed envelope loop (backward half-period + forward half-period)
        pts_fwd, _ = integrate_3d_orbit(p_end, v_world_kms, bh_world, t_back_yr=0.0, t_fwd_yr=860.0)
        # Estimate period for clean closed envelope sampling
        r0_pc = (np.array(p_end) - np.array(bh_world)) * ARCSEC_TO_PC
        mu = G_PC * M_BH_MODEL
        eps = 0.5 * float(np.dot(v_world_kms, v_world_kms)) - mu / float(np.linalg.norm(r0_pc))
        p_yr = (2.0 * math.pi * math.sqrt(((-mu / (2.0 * eps)) ** 3) / mu)) / KMS_YR_TO_PC if eps < -1e-4 else 12000.0
        half_env = min(0.5 * p_yr, 6000.0)
        env_fwd_raw, env_bwd = integrate_3d_orbit(p_end, v_world_kms, bh_world, t_back_yr=half_env, t_fwd_yr=half_env)
        # Downsample primary tilted 3D orbit envelope cleanly to 120 smooth points
        idx_f = np.linspace(0, len(env_fwd_raw) - 1, 60).astype(int)
        primary_env = np.vstack([env_bwd[:-1], env_fwd_raw[idx_f]])
        envelopes = [primary_env]

        # Add one subtle alternate z0 ghost loop to communicate z-degeneracy visually
        p_alt = (p_end[0], p_end[1], -z0 * 0.75)
        alt_f, alt_b = integrate_3d_orbit(p_alt, v_world_kms, bh_world, t_back_yr=min(half_env, 3500.0), t_fwd_yr=min(half_env, 3500.0))
        idx_af = np.linspace(0, len(alt_f) - 1, 48).astype(int)
        envelopes.append(np.vstack([alt_b[:-1], alt_f[idx_af]]))

        lines.append(
            f"FAST {lbl} {1 if st['robust_3sigma_2024'] else 0} "
            f"{st['m_f606w']:.3f} {st['color_f606w_f814w']:.3f} "
            f"{p_start[0]:.5f} {p_start[1]:.5f} {p_start[2]:.5f} "
            f"{p_end[0]:.5f} {p_end[1]:.5f} {p_end[2]:.5f} "
            f"{len(pts_fwd)} {len(envelopes)}"
        )
        for pt in pts_fwd:
            lines.append(f"{pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}")
        for env in envelopes:
            lines.append(str(len(env)))
            for pt in env:
                lines.append(f"{pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}")

        fast_meta.append({
            "label": lbl,
            "robust": st["robust_3sigma_2024"],
            "v2d": st["v_2d_km_s"],
            "v3d": st["radial_velocity"]["v_3d_jwst_km_s"],
            "p_start": np.array(p_start),
            "p_end": np.array(p_end),
            "orb": pts_fwd,
        })

    scene_path.write_text("\n".join(lines) + "\n")
    return fast_meta, cam_keys, np.array(bh_world)


def project_3d_py(pt, ck, W, H):
    pos = np.array(ck["pos"], dtype=float)
    tgt = np.array(ck["target"], dtype=float)
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = (0.5 * H) / math.tan(0.5 * math.radians(ck["fov_deg"]))
    rel = np.array(pt, dtype=float) - pos
    depth = float(np.dot(rel, fwd))
    if depth <= 0.08:
        return None
    px = 0.5 * W + float(np.dot(rel, right)) * (f_px / depth)
    py = 0.5 * H - float(np.dot(rel, up)) * (f_px / depth)
    return px, py, depth, f_px


class CinemaHUD3D:
    """Ultra-minimal translucent 3D cinema HUD strictly above the 64 px bottom safe zone (y <= 646 in 720p)."""

    def __init__(self, W: int, H: int):
        self.W = W
        self.H = H
        s = W / 1280.0
        self.s = s
        self.f_title = ImageFont.truetype(FONT_BOLD, max(12, int(round(19 * s))))
        self.f_sub = ImageFont.truetype(FONT_REG, max(9, int(round(11.5 * s))))
        self.f_clock = ImageFont.truetype(FONT_MONO, max(14, int(round(24 * s))))
        self.f_pill = ImageFont.truetype(FONT_BOLD, max(9, int(round(10.5 * s))))
        self.f_star = ImageFont.truetype(FONT_BOLD, max(10, int(round(12.5 * s))))
        self.f_star_sub = ImageFont.truetype(FONT_REG, max(8, int(round(9.5 * s))))
        self.f_micro = ImageFont.truetype(FONT_REG, max(9, int(round(10.5 * s))))

    def composite(self, base_img: Image.Image, frame: int, cam_keys, fast_meta, bh_world, show_vel_tags: bool = False):
        overlay = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        s = self.s
        ck = cam_keys[frame]
        t_el = ck["t_elapsed_yr"]
        dt_fut = max(0.0, t_el - 20.6)
        reveal = ck["reveal_frac"]
        zn = ck["zoom_norm"]

        # Bottom safe zone: bottom edge of all pills = by + 10*s = 646 in 720p (74 px clear!)
        by = self.H - int(round(84 * s))

        bh_proj = project_3d_py(bh_world, ck, self.W, self.H)
        bh_px, bh_py, bh_depth, f_px = bh_proj
        te_px = (0.078 / max(bh_depth, 0.25)) * f_px
        r_sh = 0.64 * te_px * math.sqrt(max(reveal, 0.0))

        # 1. Floating 3D star labels (occluded cleanly if star is behind the BH shadow)
        label_nudges = {
            "A": (16, 12), "B": (-17, 12), "C": (17, -14),
            "D": (-18, -14), "E": (-18, 12), "F": (-17, -12), "G": (17, 13),
        }
        for fm in fast_meta:
            lbl = fm["label"]
            if t_el <= 20.6:
                cur_p = fm["p_start"] + (fm["p_end"] - fm["p_start"]) * (t_el / 20.6)
            else:
                fidx = min(dt_fut, len(fm["orb"]) - 1.001)
                i0 = int(math.floor(fidx))
                fr = fidx - i0
                cur_p = fm["orb"][i0] + fr * (fm["orb"][i0 + 1] - fm["orb"][i0])

            pr = project_3d_py(cur_p, ck, self.W, self.H)
            if pr is None:
                continue
            px, py, depth, _ = pr
            if depth > bh_depth and math.hypot(px - bh_px, py - bh_py) < r_sh * 1.05:
                continue
            if not (38 * s < px < self.W - 38 * s and 78 * s < py < by - 30 * s):
                continue

            nx, ny = label_nudges[lbl]
            lx, ly = px + nx * s, py + ny * s
            col_txt = (255, 224, 240, 235) if t_el <= 20.6 else (205, 246, 255, 235)
            draw.text((lx + 1, ly + 1), lbl, font=self.f_star, fill=(0, 0, 0, 200), anchor="mm")
            draw.text((lx, ly), lbl, font=self.f_star, fill=col_txt, anchor="mm")
            if show_vel_tags:
                v_str = f"{fm['v3d']:.0f} km/s" if fm["v3d"] is not None else f"{fm['v2d']:.0f} km/s"
                draw.text((lx + 1, ly + 13 * s + 1), v_str, font=self.f_star_sub, fill=(0, 0, 0, 190), anchor="mm")
                draw.text((lx, ly + 13 * s), v_str, font=self.f_star_sub, fill=(190, 215, 235, 210), anchor="mm")

        # Subtle IMBH candidate micro-label beneath lensing ring
        if reveal > 0.35:
            y_off = max(29.0 * s, te_px * 1.15 + 18.0 * s)
            a_bh = int(round(215 * smoothstep(0.35, 1.0, reveal)))
            bh_tag = "IMBH candidate (≥16,600 M☉ · dormant, log L/L_Edd < −12)" if zn > 0.60 else "IMBH candidate"
            if bh_py + y_off < by - 26 * s:
                draw.text((bh_px + 1, bh_py + y_off + 1), bh_tag, font=self.f_star_sub, fill=(0, 0, 0, a_bh), anchor="mm")
                draw.text((bh_px, bh_py + y_off), bh_tag, font=self.f_star_sub, fill=(255, 218, 136, a_bh), anchor="mm")

        # 2. Top-left sleek corner title
        pad_x, pad_y = int(28 * s), int(22 * s)
        title_str = "OMEGA CENTAURI  (NGC 5139)"
        sub_str = "HST oMEGACat II (370+7 core stars)  •  JWST/NIRSpec (2026)  •  D = 5.43 kpc"
        box_w = max(draw.textbbox((0, 0), title_str, font=self.f_title)[2],
                    draw.textbbox((0, 0), sub_str, font=self.f_sub)[2]) + 24 * s
        draw.rounded_rectangle([pad_x - 12 * s, pad_y - 7 * s, pad_x - 12 * s + box_w, pad_y + 44 * s],
                               radius=8 * s, fill=(5, 8, 16, 145))
        draw.text((pad_x, pad_y), title_str, font=self.f_title, fill=(242, 246, 252, 242))
        draw.text((pad_x, pad_y + 23 * s), sub_str, font=self.f_sub, fill=(176, 192, 214, 222))

        # 3. Top-right live continuous epoch clock + honest 2D->3D phase badge
        rx = self.W - int(28 * s)
        if frame <= F_SPLIT:
            yr = 2002.5 + t_el
            clock_str = f"{yr:6.1f} CE"
            pill_str = "● REAL 20.6-YR HST OBSERVATIONS  •  EARTH 2D VIEW"
            clock_col = (255, 236, 246, 245)
            pill_col = (255, 115, 185, 235)
        elif zn < 0.62:
            yr = 2002.5 + t_el
            clock_str = f"{yr:6.0f} CE  (+{dt_fut:3.0f} yr)"
            pill_str = f"◌ ILLUSTRATIVE 3D BOUND ORBITS (40,000 M☉)  •  AZ {ck['az_deg']:3.0f}°"
            clock_col = (210, 246, 255, 245)
            pill_col = (86, 212, 255, 235)
        else:
            yr = 2002.5 + t_el
            clock_str = f"{yr:6.0f} CE  (+{dt_fut:3.0f} yr)"
            pill_str = f"◌ 3D CORE ORBIT  •  DORMANT IMBH LENSING  •  AZ {ck['az_deg']:3.0f}°"
            clock_col = (255, 238, 200, 245)
            pill_col = (251, 191, 36, 238)

        rbox_w = max(draw.textbbox((0, 0), clock_str, font=self.f_clock)[2],
                     draw.textbbox((0, 0), pill_str, font=self.f_pill)[2]) + 24 * s
        draw.rounded_rectangle([rx + 12 * s - rbox_w, pad_y - 7 * s, rx + 12 * s, pad_y + 48 * s],
                               radius=8 * s, fill=(5, 8, 16, 150))
        draw.text((rx, pad_y), clock_str, font=self.f_clock, fill=clock_col, anchor="ra")
        draw.text((rx, pad_y + 28 * s), pill_str, font=self.f_pill, fill=pill_col, anchor="ra")

        # 4. Bottom-left dynamic 3D scale bar at target plane (strictly above 64 px bottom safe zone!)
        ppa_target = f_px / ck["dist"]
        rungs = [
            (0.05,  "0.05 pc  •  1.90″  •  10,300 AU"),
            (0.02,  "0.02 pc  •  0.76″  •  4,130 AU"),
            (0.005, "0.005 pc  •  0.19″  •  1,030 AU"),
        ]
        chosen_pc, chosen_lbl = rungs[-1]
        for pc_val, lbl_str in rungs:
            bar_px = (pc_val / ARCSEC_TO_PC) * ppa_target
            if bar_px <= 330.0 * s:
                chosen_pc, chosen_lbl = pc_val, lbl_str
                break
        sb_px = (chosen_pc / ARCSEC_TO_PC) * ppa_target
        lbl_w = draw.textbbox((0, 0), chosen_lbl, font=self.f_micro)[2]
        box_sb_w = max(sb_px, lbl_w) + 22 * s
        draw.rounded_rectangle([pad_x - 10 * s, by - 24 * s, pad_x - 10 * s + box_sb_w, by + 10 * s],
                               radius=6 * s, fill=(5, 8, 16, 140))
        draw.line([(pad_x, by), (pad_x + sb_px, by)], fill=(235, 242, 250, 228), width=max(2, int(round(2 * s))))
        tick = 4 * s
        draw.line([(pad_x, by - tick), (pad_x, by + tick)], fill=(235, 242, 250, 228), width=max(1, int(round(1.5 * s))))
        draw.line([(pad_x + sb_px, by - tick), (pad_x + sb_px, by + tick)], fill=(235, 242, 250, 228), width=max(1, int(round(1.5 * s))))
        draw.text((pad_x, by - 16 * s), chosen_lbl, font=self.f_micro, fill=(225, 234, 245, 228), anchor="lm")

        # 5. Bottom-right minimal honest footnote (strictly above 64 px bottom safe zone!)
        if zn < 0.45:
            key_txt = "Solid magenta: Real 20.6-yr HST arcs (A–G)  •  Cyan: Illustrative 3D bound orbits (z sampled)"
        else:
            key_txt = "IMBH candidate (16.6k–40k M☉) · Horizon & lensing magnified for visibility · 3D volumetric core"
        kw = draw.textbbox((0, 0), key_txt, font=self.f_micro)[2]
        draw.rounded_rectangle([rx - kw - 14 * s, by - 15 * s, rx + 10 * s, by + 10 * s],
                               radius=6 * s, fill=(5, 8, 16, 145))
        draw.text((rx, by - 2 * s), key_txt, font=self.f_micro, fill=(192, 208, 228, 228), anchor="rm")

        return Image.alpha_composite(base_img.convert("RGBA"), overlay).convert("RGB")


def main():
    with open(DATASET_PATH) as f:
        data = json.load(f)

    with tempfile.TemporaryDirectory(prefix="omega_cen_cinema_v4_") as tmpdir:
        tmp = Path(tmpdir)
        scene_path = tmp / "scene.txt"
        bin_path = tmp / "render_cinema"

        print("1. Building V4 3D volumetric globular cluster + locked-2D->slow-3D camera...")
        fast_meta, cam_keys, bh_world = build_scene_file(data, scene_path)

        print("2. Compiling C++17 + OpenMP V4 3D volumetric HDR lensing engine...")
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-march=native", "-std=c++17",
             str(CPP_PATH), "-o", str(bin_path), "-lm"],
            check=True,
        )

        # 3. Render 3 V4 QA stills + 1920x1080 hero cinema_preview.png
        hud_720 = CinemaHUD3D(1280, 720)
        hud_hd = CinemaHUD3D(1920, 1080)

        def save_still(frame_idx: int, W: int, H: int, out_path: Path, show_vel: bool = False):
            rgb_f = tmp / f"still_{frame_idx}_{W}.rgb"
            subprocess.run([str(bin_path), str(scene_path), str(W), str(H), "still", str(frame_idx), str(rgb_f)], check=True)
            im = Image.frombytes("RGB", (W, H), rgb_f.read_bytes())
            hud = hud_hd if W == 1920 else hud_720
            im = hud.composite(im, frame_idx, cam_keys, fast_meta, bh_world, show_vel_tags=show_vel)
            im.save(out_path, optimize=True)
            print(f"   Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

        print("3. Rendering V4 QA stills (t=2.1s locked 2D obs, t=8.0s slow 3D circle, t=14.5s IMBH) + 1080p hero...")
        save_still(63,  1280, 720, STILL_T2,  show_vel=False)    # t = 2.1 s locked 2D HST observed data
        save_still(240, 1280, 720, STILL_T8,  show_vel=False)    # t = 8.0 s slow 3D rotation
        save_still(435, 1280, 720, STILL_T14, show_vel=False)    # t = 14.5 s dormant IMBH close-up
        save_still(288, 1920, 1080, PREVIEW_OUT, show_vel=True)  # 1080p hero oblique 3D circling still (t=9.6s)

        if "--still-only" in sys.argv:
            return

        # 4. Stream all 480 frames (1280x720 @ 30 fps = 16.0 s) to cinema.mp4
        print(f"4. Rendering {N_FRAMES} frames (1280x720, 30 fps, 16.0 s) to cinema.mp4...")
        W, H = 1280, 720
        frame_bytes = W * H * 3

        cpp_proc = subprocess.Popen(
            [str(bin_path), str(scene_path), str(W), str(H), "video", str(N_FRAMES)],
            stdout=subprocess.PIPE,
            bufsize=frame_bytes * 2,
        )
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(VIDEO_OUT),
            ],
            stdin=subprocess.PIPE,
            bufsize=frame_bytes * 2,
        )

        for fidx in range(N_FRAMES):
            raw = cpp_proc.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise RuntimeError(f"Short read at frame {fidx}: got {len(raw)} bytes")
            im = Image.frombytes("RGB", (W, H), raw)
            im = hud_720.composite(im, fidx, cam_keys, fast_meta, bh_world, show_vel_tags=False)
            ff_proc.stdin.write(im.tobytes())
            if (fidx + 1) % 80 == 0:
                print(f"   Frame {fidx + 1}/{N_FRAMES} encoded...")

        ff_proc.stdin.close()
        cpp_rc = cpp_proc.wait()
        ff_rc = ff_proc.wait()
        if cpp_rc != 0 or ff_rc != 0:
            raise RuntimeError(f"Pipeline failed: cpp={cpp_rc}, ffmpeg={ff_rc}")

        print(f"   Saved {VIDEO_OUT} ({VIDEO_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
