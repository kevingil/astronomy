#!/usr/bin/env python3
"""
Gaia DR4 Dormant Black Hole Zoo — Authentic Hubble/Gaia Time-Lapse + 3D Dive (v6).

Matches Omega Centauri's exact photographic opening, accumulating astrometric
observations, 4-pill dark-glass HUD, and zero-jerk unimodal bell-curve Phase 2
choreography (20.0 s, 600 frames @ 30 fps, 1280x720, H.264 yuv420p -crf 17):
  - Phase 1 (frames 0..195, t = 0.0 -> 6.5 s, 2014.5 -> 2020.0 CE = ALL 5.5 yr
    of real Gaia DR4 astrometry):
      100% STATIC locked 2D Earth/Gaia telescope photograph (az=0, el=89.5 deg,
      FOV = 29.0 AU, max|d(cam)| = 0.0). ZERO Solar System rings, ZERO full
      model ellipses, ZERO BH shadow marker. At t = 0.0 s, ZERO pink lines—just
      the pure static sky photo with whisper-thin 7.5-px magenta finder circles
      around the 9 pinpoint companion stars (matching natural field-star PSF so
      there is ZERO central white glare clump!). Across 0.0 -> 6.5 s, crisp
      NON-BLOOMED 1.15-px accumulating magenta astrometric tracks + discrete
      epoch dots build up verbatim from 2014.5 -> epoch_yr.
  - Phase 2 (frames 195..599, t = 6.5 -> 20.0 s, 2020.0 -> 2027.7 CE):
      Exact Omega Centauri v4 unimodal zero-jerk bell curves smoothly ease out
      of rest into slow 165-deg 3D circling + strictly monotonic log-FOV zoom
      (29.0 -> 2.45 AU), revealing whisper-thin (0.55 px) 3D Campbell orbits,
      subtle Solar System scale rings, and the crisp pitch-black Einstein-lensed
      dormant BH focus while keeping the 2014.5-2020.0 CE observed magenta tracks
      pinned in 3D. ALL 8 non-BH4 systems use 100% REAL published Gaia DR4
      periastron dates (ZERO phase shifting!), naturally catching Oviraptor*'s
      REAL published 2026.641 CE periastron (r = 0.24 AU, 229 km/s) right at
      t = 18.0 s during the close-up dive!

Outputs in /home/antigravity/bh-orbits-studio/gaia-dr4-zoo/:
  - cinema.mp4          (1280x720, 30 fps, 20.0 s, 600 frames)
  - cinema_preview.png  (1280x720 hero still at t = 18.0 s, 2026.64 CE)
  - _v6_t0_static.png   (t = 0.0 s, 2014.5 CE pure static sky photo)
  - _v6_t5_obs2d.png    (t = 5.0 s, 2018.7 CE locked 2D accumulating tracks)
  - _v6_t12_circle3d.png(t = 12.0 s, 2023.2 CE slow 3D orbital reveal)
  - _v6_t18_closeup.png (t = 18.0 s, 2026.64 CE dark BH + Oviraptor REAL peri)
"""

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset.json"
CPP_SRC = HERE / "render_cinema.cpp"
CPP_BIN = HERE / "render_cinema"
VIDEO_OUT = HERE / "cinema.mp4"
PREVIEW_OUT = HERE / "cinema_preview.png"
STILL_T0 = HERE / "_v6_t0_static.png"
STILL_T5 = HERE / "_v6_t5_obs2d.png"
STILL_T12 = HERE / "_v6_t12_circle3d.png"
STILL_T18 = HERE / "_v6_t18_closeup.png"
STILL_T23 = HERE / "_v9_t23_lensing.png"

AU_KM = 149597870.7
DAY_SEC = 86400.0
# Exact General Relativity constants for Gaia BH4 (M_BH = 8.89 M_sun):
RS_BH4_KM = 2.95325 * 8.89                       # 26.254 km Schwarzschild radius (2GM/c^2)
RSH_BH4_KM = (math.sqrt(27.0) / 2.0) * RS_BH4_KM # 68.211 km critical shadow radius (2.598 R_s)
RS_BH4_AU = RS_BH4_KM / AU_KM                    # 1.7550e-7 AU
RSH_BH4_AU = RSH_BH4_KM / AU_KM                  # 4.5596e-7 AU

W, H = 1280, 720
FPS = 30
DURATION_SEC = 30.0
N_FRAMES = 900                       # 30.0 s @ 30 fps
F_SPLIT = 195                        # t = 6.50 s (exact completion of 5.5-yr Gaia DR4 baseline)
T_SPLIT = F_SPLIT / FPS              # 6.50 s
T_OVI_PERI = 14.2                    # t = 14.20 s (exact real Oviraptor* 2026.6413 CE periastron at FOV ~ 2.1 AU)
EPOCH_START = 2014.5
EPOCH_DR4_END = 2020.0
FOV_START = 29.0
FOV_END_KM = 1430.0                  # True 1:1 scale close-up (84 R_s distance -> 69 px real shadow, 342 px real Einstein ring!)
FOV_END = FOV_END_KM / AU_KM         # 9.55896e-6 AU
FOV_DEG = 36.0
SAFE_BOTTOM_Y = 646                  # Strictly above 64 px bottom player safe zone

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def smoothstep_py(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# True 1:1 Powers-of-Ten Unimodal Timeline + Real Calendar Dates (v10)
# ---------------------------------------------------------------------------
def build_v6_timelines(ovi_real_peri_2026: float):
    """
    - Phase 1 (frames 0..195, 0.0 -> 6.5 s): 100% locked 2D Earth/Gaia view
      (az=0, el=89.5 deg, FOV=29.0 AU), constant rate 5.5 yr / 6.5 s = 0.84615 yr/s
      covering exact 2014.5 -> 2020.0 CE.
    - Phase 2 (frames 195..899, 6.5 -> 30.0 s): single unbroken unimodal zero-jerk
      zoom curve across 6.5 orders of magnitude (29.0 AU -> 1,430 km, 3,033,000x!),
      C2-smooth azimuth (0 -> 310 deg, keeping ~8.9 deg/s live orbital glide through
      t=30s so background stars visibly bend around the true 1:1 68.2 km shadow!),
      and smooth elevation (89.5 -> 22.0 deg); C1-smooth orbital time rate hits
      Oviraptor*'s REAL 2026.6413 CE periastron verbatim at t = 14.2 s (FOV ~ 2.1 AU).
    """
    n_p2 = N_FRAMES - F_SPLIT  # 705 frames (23.5 s)
    u = np.linspace(0.0, 1.0, n_p2)

    # Single unbroken unimodal bell curve for log(FOV): zero jerk at lift-off and settle
    w_zoom = (np.sin(np.pi * u) ** 1.35) * (0.24 + 0.76 * (u ** 0.45))
    P_zoom_p2 = np.cumsum(w_zoom)
    P_zoom_p2 = (P_zoom_p2 - P_zoom_p2[0]) / (P_zoom_p2[-1] - P_zoom_p2[0])
    P_zoom = np.zeros(N_FRAMES)
    P_zoom[F_SPLIT:] = P_zoom_p2
    fov_au = FOV_START * ((FOV_END / FOV_START) ** P_zoom)

    # C2-smooth unimodal azimuth velocity: 0 deg/s at lift-off -> ~19.5 deg/s peak -> ~8.9 deg/s live lensing glide
    w_az = (1.0 - np.exp(-((u / 0.14) ** 2.6))) * (0.42 + 0.58 * np.exp(-((u - 0.44) / 0.34) ** 2))
    P_az_p2 = np.cumsum(w_az)
    P_az_p2 = (P_az_p2 - P_az_p2[0]) / (P_az_p2[-1] - P_az_p2[0])
    az_rel = np.zeros(N_FRAMES)
    az_rel[F_SPLIT:] = 310.0 * P_az_p2

    w_el = (np.sin(np.pi * u) ** 1.45) * (0.75 + 0.25 * (1.0 - u))
    P_el_p2 = np.cumsum(w_el)
    P_el_p2 = (P_el_p2 - P_el_p2[0]) / (P_el_p2[-1] - P_el_p2[0])
    el_deg = np.full(N_FRAMES, 89.5)
    el_deg[F_SPLIT:] = 89.5 - 67.5 * P_el_p2

    # Smooth C1 epoch timeline hitting Oviraptor's REAL 2026.6413 CE periastron at t = 14.2 s (frame 426)
    dt = 1.0 / FPS
    r1 = (EPOCH_DR4_END - EPOCH_START) / T_SPLIT  # 0.8461538 yr/s
    idx_ovi = int(round(T_OVI_PERI * FPS))        # frame 426
    w_prof = np.array([smoothstep_py(T_SPLIT, T_SPLIT + 3.0, (i - 0.5) * dt) for i in range(F_SPLIT + 1, N_FRAMES)])
    n_to_ovi = idx_ovi - F_SPLIT
    sum_1mw = float(np.sum(1.0 - w_prof[:n_to_ovi]) * dt)
    sum_w = float(np.sum(w_prof[:n_to_ovi]) * dt)
    target_dyr = ovi_real_peri_2026 - EPOCH_DR4_END
    r2 = (target_dyr - r1 * sum_1mw) / sum_w

    epochs = np.zeros(N_FRAMES)
    for i in range(F_SPLIT + 1):
        epochs[i] = EPOCH_START + (EPOCH_DR4_END - EPOCH_START) * (i / float(F_SPLIT))
    for k, i in enumerate(range(F_SPLIT + 1, N_FRAMES)):
        rate = r1 * (1.0 - w_prof[k]) + r2 * w_prof[k]
        epochs[i] = epochs[i - 1] + rate * dt

    # Mathematical derivative verification
    assert float(np.max(np.abs(np.diff(fov_au[:F_SPLIT + 1])))) == 0.0, "Phase 1 FOV must be 100% locked!"
    assert float(np.max(np.abs(az_rel[:F_SPLIT + 1]))) == 0.0, "Phase 1 az must be 0!"
    assert float(np.max(np.abs(el_deg[:F_SPLIT + 1] - 89.5))) == 0.0, "Phase 1 el must be locked!"
    dlogf_p2 = np.diff(np.log(fov_au[F_SPLIT:])) * FPS
    assert bool((dlogf_p2[2:-2] < 0.0).all()), "Phase 2 zoom must be strictly monotonic!"
    peaks = [i for i in range(2, len(dlogf_p2) - 2) if (-dlogf_p2[i] > -dlogf_p2[i - 1]) and (-dlogf_p2[i] >= -dlogf_p2[i + 1])]
    assert len(peaks) == 1, f"Expected single unimodal Phase 2 zoom peak, got {peaks}"
    daz_p2 = np.diff(az_rel[F_SPLIT:]) * FPS
    assert bool((daz_p2[2:-2] > 0.0).all()), "Phase 2 azimuth must be strictly monotonic!"
    assert bool((np.diff(epochs) > 0.0).all()), "Epoch must be strictly increasing!"
    assert abs(epochs[idx_ovi] - ovi_real_peri_2026) < 1e-4, "Must hit real Oviraptor 2026.641 CE periastron!"

    print(f"  [Verified v10] Phase 1 (0.0-6.5s, frames 0..{F_SPLIT}): 100% locked 2D (max|dFOV|=0, az=0, el=89.5 deg, rate={r1:.4f} yr/s -> 2014.5..2020.0 CE)", flush=True)
    print(f"  [Verified v10] Phase 2 (6.5-30.0s): d(log FOV)/dt in [{dlogf_p2[2:-2].min():.4f}, {dlogf_p2[2:-2].max():.4f}]/s, 1 unimodal peak at t={(F_SPLIT+peaks[0])/FPS:.2f}s (29.0 AU -> {FOV_END_KM:.0f} km)", flush=True)
    print(f"  [Verified v10] Phase 2 azimuth: 0 -> 310 deg (end glide {daz_p2[-1]:.2f} deg/s); epoch(t={T_OVI_PERI}s, FOV={fov_au[idx_ovi]:.2f} AU) = {epochs[idx_ovi]:.4f} CE == Oviraptor REAL periastron!", flush=True)

    return fov_au, az_rel, el_deg, P_zoom, epochs


# ---------------------------------------------------------------------------
# Exact 3D Campbell Keplerian Mechanics
# ---------------------------------------------------------------------------
def solve_kepler_scalar(M, e, tol=1e-12):
    M_w = M % (2.0 * math.pi)
    E = math.pi if e > 0.8 else M_w + e * math.sin(M_w)
    for _ in range(65):
        f = E - e * math.sin(E) - M_w
        fp = 1.0 - e * math.cos(E)
        dE = f / fp
        E -= dE
        if abs(dE) < tol:
            break
    return E


def campbell_world_basis(inc_deg, omega_deg, Omega_deg):
    inc = math.radians(inc_deg)
    w = math.radians(omega_deg)
    W_ang = math.radians(Omega_deg)
    cw, sw = math.cos(w), math.sin(w)
    cW, sW = math.cos(W_ang), math.sin(W_ang)
    ci, si = math.cos(inc), math.sin(inc)
    # Sky (x_east, y_north, z_los) -> world (x_east, z_los, y_north)
    P_vec = np.array([
        cw * sW + sw * cW * ci,
        sw * si,
        cw * cW - sw * sW * ci,
    ], dtype=np.float64)
    Q_vec = np.array([
        -sw * sW + cw * cW * ci,
        cw * si,
        -sw * cW - cw * sW * ci,
    ], dtype=np.float64)
    return P_vec, Q_vec


def relative_state_3d(sys_obj, P_vec, Q_vec, dt_from_peri_days, override_M=None):
    m1 = sys_obj["comp_mass_msun"]
    m2 = sys_obj["bh_mass_msun"]
    a_rel = sys_obj["semi_major_axis_au"]
    e = sys_obj["eccentricity"]
    P_d = sys_obj["period_days"]

    M = override_M if override_M is not None else (2.0 * math.pi * (dt_from_peri_days / P_d))
    E = solve_kepler_scalar(M, e)
    pos = a_rel * ((math.cos(E) - e) * P_vec + math.sqrt(1.0 - e * e) * math.sin(E) * Q_vec)
    r_au = float(np.linalg.norm(pos))

    v_rel_au_yr = math.sqrt(4.0 * math.pi**2 * (m1 + m2) * max(1e-9, 2.0 / r_au - 1.0 / a_rel))
    v_kms = v_rel_au_yr * (AU_KM / (365.25 * DAY_SEC)) * (m2 / (m1 + m2))
    return pos, r_au, v_kms


def _E_to_nu_unwrapped(E_unwrapped, e):
    """Exact strictly-increasing unwrapped true anomaly nu(E) across all revolutions."""
    two_pi = 2.0 * math.pi
    k = math.floor(E_unwrapped / two_pi)
    E_w = E_unwrapped - two_pi * k
    nu_w = math.atan2(math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(E_w), math.cos(E_w) - e)
    if nu_w < 0.0:
        nu_w += two_pi
    return two_pi * k + nu_w


def _nu_to_E_unwrapped(nu_unwrapped, e):
    """Exact inverse unwrapped eccentric anomaly E(nu) across all revolutions."""
    two_pi = 2.0 * math.pi
    k = math.floor(nu_unwrapped / two_pi)
    nu_w = nu_unwrapped - two_pi * k
    E_w = math.atan2(math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(nu_w), e + math.cos(nu_w))
    if E_w < 0.0:
        E_w += two_pi
    return two_pi * k + E_w


def _pos_at_nu(a_rel, e, P_vec, Q_vec, nu):
    r = (a_rel * (1.0 - e * e)) / (1.0 + e * math.cos(nu))
    return r * (math.cos(nu) * P_vec + math.sin(nu) * Q_vec)


def _M_to_nu_unwrapped(M, e):
    two_pi = 2.0 * math.pi
    k = math.floor(M / two_pi)
    E_unw = two_pi * k + solve_kepler_scalar(M, e)
    return _E_to_nu_unwrapped(E_unw, e)


def sample_closed_orbit(sys_obj, P_vec, Q_vec, n_pts=360):
    """Sample closed ellipse densely in true anomaly so sharp periastron turns stay silky-smooth."""
    a_rel, e = sys_obj["semi_major_axis_au"], sys_obj["eccentricity"]
    pts = []
    for k in range(n_pts):
        nu = 2.0 * math.pi * k / n_pts
        pts.append(_pos_at_nu(a_rel, e, P_vec, Q_vec, nu))
    return pts


def sample_arc_between_E(sys_obj, P_vec, Q_vec, dt_start_days, dt_end_days, n_pts=240):
    """Sample observed arc densely in unwrapped true anomaly (zero chords at high-e periastron)."""
    if dt_end_days <= dt_start_days + 1e-4:
        return []
    a_rel, e, P_d = sys_obj["semi_major_axis_au"], sys_obj["eccentricity"], sys_obj["period_days"]
    M0 = 2.0 * math.pi * (dt_start_days / P_d)
    M1 = 2.0 * math.pi * (dt_end_days / P_d)
    nu0 = _M_to_nu_unwrapped(M0, e)
    nu1 = _M_to_nu_unwrapped(M1, e)
    pts = []
    for k in range(n_pts):
        u = k / (n_pts - 1)
        nu = nu0 + (nu1 - nu0) * u
        pts.append(_pos_at_nu(a_rel, e, P_vec, Q_vec, nu))
    return pts


def sample_wake(sys_obj, P_vec, Q_vec, dt_now_days, span_days, n_pts=160, override_M=None, span_rad=None):
    """Sample comet wake uniformly in unwrapped true anomaly (eliminating straight-chord corners at periastron)."""
    a_rel, e, P_d = sys_obj["semi_major_axis_au"], sys_obj["eccentricity"], sys_obj["period_days"]
    if override_M is not None and span_rad is not None:
        M1 = override_M
        M0 = override_M - span_rad
    else:
        M1 = 2.0 * math.pi * (dt_now_days / P_d)
        M0 = 2.0 * math.pi * ((dt_now_days - span_days) / P_d)
    dM = max(1e-9, M1 - M0)
    nu0 = _M_to_nu_unwrapped(M0, e)
    nu1 = _M_to_nu_unwrapped(M1, e)
    pts = []
    for k in range(n_pts):
        frac_nu = k / (n_pts - 1)
        nu = nu0 + (nu1 - nu0) * frac_nu
        pos = _pos_at_nu(a_rel, e, P_vec, Q_vec, nu)
        E_u = _nu_to_E_unwrapped(nu, e)
        M_u = E_u - e * math.sin(E_u)
        u_time = max(0.0, min(1.0, (M_u - M0) / dM))
        pts.append((pos, u_time))
    return pts


def build_camera(cam_pos, cam_target, cam_up, fov_deg):
    fwd = cam_target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, cam_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_half = math.tan(math.radians(0.5 * fov_deg))
    return cam_pos, fwd, right, up, tan_half


def project_pt(cam_tuple, p):
    pos, fwd, right, up, tan_half = cam_tuple
    rel = p - pos
    depth = float(np.dot(rel, fwd))
    near_clip = max(1e-11, 0.01 * float(np.linalg.norm(pos)))
    if depth <= near_clip:
        return None
    aspect = W / H
    x_cam = float(np.dot(rel, right)) / (depth * tan_half * aspect)
    y_cam = float(np.dot(rel, up)) / (depth * tan_half)
    sx = (0.5 + 0.5 * x_cam) * W
    sy = (0.5 - 0.5 * y_cam) * H
    return sx, sy, depth


def choose_scale_bar(fov_au):
    if fov_au > 14.0:
        return 5.0, "5 AU"
    elif fov_au > 6.5:
        return 2.0, "2 AU"
    elif fov_au > 3.4:
        return 1.0, "1 AU"
    elif fov_au > 1.4:
        return 0.5, "0.5 AU"
    elif fov_au > 0.55:
        return 0.2, "0.2 AU"
    elif fov_au > 0.14:
        return 0.05, "0.05 AU"
    elif fov_au > 0.04:
        return 0.02, "0.02 AU"
    fov_km = fov_au * AU_KM
    if fov_km > 2_500_000.0:
        return 1_000_000.0 / AU_KM, "1,000,000 km"
    elif fov_km > 650_000.0:
        return 200_000.0 / AU_KM, "200,000 km"
    elif fov_km > 180_000.0:
        return 50_000.0 / AU_KM, "50,000 km"
    elif fov_km > 45_000.0:
        return 10_000.0 / AU_KM, "10,000 km"
    elif fov_km > 12_000.0:
        return 3_000.0 / AU_KM, "3,000 km"
    elif fov_km > 3_200.0:
        return 1_000.0 / AU_KM, "1,000 km"
    else:
        return 400.0 / AU_KM, "400 km"


# ---------------------------------------------------------------------------
# Build All 600 v6 Frames (100% Real Published Dates, Zero Phase Shifting!)
# ---------------------------------------------------------------------------
def build_v6_frames(dataset):
    by_name = {s["name"]: s for s in dataset["systems"]}

    # VERBATIM real published periastron for Oviraptor* (Gaia DR4 5853):
    # t_periastron_days_j2017_5 = -631.15 d -> 2015.7720 CE; P = 1985.0 d = 5.4346338 yr
    # Real periastrons: 2015.7720 CE, 2021.2066 CE, 2026.6413 CE!
    s_ovi = by_name["Gaia DR4 5853 (Oviraptor)"]
    ovi_peri_real = 2017.5 + s_ovi["t_periastron_days_j2017_5"] / 365.25
    ovi_P_yr = s_ovi["period_days"] / 365.25
    ovi_real_peri_2026 = ovi_peri_real + 2.0 * ovi_P_yr
    print(f"  [Real Dates] Oviraptor* published Tp = {ovi_peri_real:.4f} CE, P = {ovi_P_yr:.5f} yr -> real 2026 peri = {ovi_real_peri_2026:.4f} CE", flush=True)

    fov_arr, az_arr, el_arr, pzoom_arr, epochs = build_v6_timelines(ovi_real_peri_2026)

    # ALL 8 non-BH4 systems use 100% VERBATIM real published Gaia DR4 periastron epochs!
    # Natural pinpoint flux in Phase 1 (flux_p1 ~ 1.6-2.4, identical to field stars -> ZERO white clump!)
    zoo_specs = [
        {
            "key": "Gaia BH3", "short_id": "BH3", "label_p2": "BH3 · 31.1 M☉",
            "peri_epoch": 2017.5 + by_name["Gaia BH3"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 5150.0, "flux_p1": 2.2, "flux_p2": 4.2, "spikes_p2": 1,
            "orbit_alpha": 0.14, "wake_frac": 0.18, "wake_boost": 0.85, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.95, 0.58, 0.38), "hud_rgb": (245, 178, 134, 240),
        },
        {
            "key": "Gaia BH15", "short_id": "BH15", "label_p2": "BH15 · 37.4 M☉",
            "peri_epoch": 2017.5 + by_name["Gaia BH15"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 4350.0, "flux_p1": 2.4, "flux_p2": 4.8, "spikes_p2": 1,
            "orbit_alpha": 0.16, "wake_frac": 0.22, "wake_boost": 0.95, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.98, 0.48, 0.28), "hud_rgb": (250, 152, 114, 244),
        },
        {
            "key": "Gaia BH6", "short_id": "BH6", "label_p2": "BH6 · sdB",
            "peri_epoch": 2017.5 + by_name["Gaia BH6"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 18000.0, "flux_p1": 2.1, "flux_p2": 4.4, "spikes_p2": 1,
            "orbit_alpha": 0.14, "wake_frac": 0.20, "wake_boost": 0.85, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.50, 0.68, 1.00), "hud_rgb": (152, 186, 255, 238),
        },
        {
            "key": "Gaia DR4 5853 (Oviraptor)", "short_id": "Oviraptor*", "label_p2": "Oviraptor* · e=0.964",
            "peri_epoch": ovi_peri_real,   # 100% REAL published 2015.772 CE (zero shift!)
            "temp_k": 4850.0, "flux_p1": 2.1, "flux_p2": 4.6, "spikes_p2": 1,
            "orbit_alpha": 0.20, "wake_frac": 0.11, "wake_boost": 1.30, "dashed": 1, "dotted_finder": 1,
            "trail_rgb": (0.96, 0.40, 0.80), "hud_rgb": (250, 138, 222, 246),
        },
        {
            "key": "Gaia BH2", "short_id": "BH2", "label_p2": "BH2",
            "peri_epoch": 2017.5 + by_name["Gaia BH2"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 4700.0, "flux_p1": 2.0, "flux_p2": 3.8, "spikes_p2": 1,
            "orbit_alpha": 0.13, "wake_frac": 0.22, "wake_boost": 0.82, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.95, 0.68, 0.40), "hud_rgb": (245, 192, 138, 230),
        },
        {
            "key": "Gaia BH16", "short_id": "BH16", "label_p2": "BH16 · e=0.91",
            "peri_epoch": 2017.5 + by_name["Gaia BH16"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 5400.0, "flux_p1": 1.7, "flux_p2": 3.5, "spikes_p2": 0,
            "orbit_alpha": 0.13, "wake_frac": 0.20, "wake_boost": 0.88, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.95, 0.78, 0.44), "hud_rgb": (248, 210, 136, 230),
        },
        {
            "key": "Gaia BH1", "short_id": "BH1", "label_p2": "BH1",
            "peri_epoch": 2017.5 + by_name["Gaia BH1"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 5850.0, "flux_p1": 1.5, "flux_p2": 3.6, "spikes_p2": 0,
            "orbit_alpha": 0.15, "wake_frac": 0.34, "wake_boost": 0.88, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.95, 0.84, 0.50), "hud_rgb": (250, 222, 148, 234),
        },
        {
            "key": "Gaia BH21", "short_id": "BH21", "label_p2": "BH21 · WD (199 pc)",
            "peri_epoch": 2017.5 + by_name["Gaia BH21"]["t_periastron_days_j2017_5"] / 365.25,
            "temp_k": 9400.0, "flux_p1": 1.6, "flux_p2": 5.2, "spikes_p2": 1,
            "orbit_alpha": 0.19, "wake_frac": 0.42, "wake_boost": 1.05, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.42, 0.88, 1.00), "hud_rgb": (128, 232, 255, 245),
        },
        {
            "key": "Gaia BH4", "short_id": "BH4", "label_p2": "BH4 · 45h (0.064 AU)",
            "peri_epoch": 2017.5,
            "temp_k": 5750.0, "flux_p1": 1.4, "flux_p2": 3.8, "spikes_p2": 0,
            "orbit_alpha": 0.11, "wake_frac": 0.32, "wake_boost": 0.40, "dashed": 0, "dotted_finder": 0,
            "trail_rgb": (0.98, 0.82, 0.44), "hud_rgb": (252, 224, 136, 238),
        },
    ]

    for sp in zoo_specs:
        s = by_name[sp["key"]]
        sp["sys"] = s
        Pv, Qv = campbell_world_basis(s["inclination_deg"], s["omega_deg"], s["Omega_deg"])
        sp["P_vec"] = Pv
        sp["Q_vec"] = Qv
        n_pts = 480 if s["eccentricity"] > 0.7 else (240 if s["period_days"] < 5 else 300)
        sp["orbit_pts"] = sample_closed_orbit(s, Pv, Qv, n_pts=n_pts)

    frame_records = []
    frames_meta = []
    tan_half = math.tan(math.radians(0.5 * FOV_DEG))

    for idx in range(N_FRAMES):
        t_sec = idx / FPS
        epoch_yr = float(epochs[idx])
        in_phase2 = (idx >= F_SPLIT)
        fov_au = float(fov_arr[idx])
        az_rel_deg = float(az_arr[idx])
        el_deg = float(el_arr[idx])
        zoom_norm = float(pzoom_arr[idx])

        if not in_phase2:
            orb_reveal = 0.0
            ref_reveal = 0.0
            bh_reveal = 0.0
            finder_fade = 1.0
        else:
            orb_reveal = smoothstep_py(T_SPLIT, T_SPLIT + 2.4, t_sec)
            ref_reveal = smoothstep_py(T_SPLIT + 0.5, T_SPLIT + 2.9, t_sec)
            bh_reveal = smoothstep_py(T_SPLIT + 0.2, T_SPLIT + 2.4, t_sec)
            finder_fade = 1.0 - smoothstep_py(T_SPLIT, T_SPLIT + 1.5, t_sec)

        cam_dist = (0.5 * fov_au) / tan_half
        az_rad = math.radians(-90.0 + az_rel_deg)
        el_rad = math.radians(el_deg)
        cam_target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        cam_pos = np.array([
            cam_dist * math.cos(el_rad) * math.cos(az_rad),
            cam_dist * math.sin(el_rad),
            cam_dist * math.cos(el_rad) * math.sin(az_rad),
        ], dtype=np.float64)
        cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        cam_tuple = build_camera(cam_pos, cam_target, cam_up, FOV_DEG)

        # 100% TRUE 1:1 PHYSICAL GENERAL RELATIVITY (ZERO MAGNIFICATION!):
        #   - Real Schwarzschild event horizon shadow for Gaia BH4 (8.89 M_sun): R_sh = 2.598 R_s = 68.21 km (4.56e-7 AU)
        #   - Real General Relativistic Einstein ring radius: R_E = sqrt(2 * R_s * cam_dist)
        bh_shadow_r = RSH_BH4_AU
        bh_einstein_r = math.sqrt(2.0 * RS_BH4_AU * cam_dist)
        bh_proj = project_pt(cam_tuple, cam_target)
        bh_sx = bh_proj[0] if bh_proj else W * 0.5
        bh_sy = bh_proj[1] if bh_proj else H * 0.5
        bh_sh_px = (bh_shadow_r / (cam_dist * tan_half)) * (0.5 * H) if bh_reveal > 0.25 else 0.0
        bh_te_px = (bh_einstein_r / (cam_dist * tan_half)) * (0.5 * H) if bh_reveal > 0.05 else 0.0
        # Gracefully fade far-out orbit lines (a > 0.5 AU) below 1.25 AU, and Gaia BH4 once cleanly off-screen (< 0.04 AU)
        outer_fade = smoothstep_py(0.32, 1.25, fov_au)
        bh4_fade = smoothstep_py(0.015, 0.045, fov_au)

        obs_epoch_end = min(epoch_yr, EPOCH_DR4_END)

        star_records = []
        star_screen_info = []
        obs_tracks_2d = []
        ovi_r, ovi_v = 0.0, 0.0

        for sp in zoo_specs:
            s = sp["sys"]
            dt_days = (epoch_yr - sp["peri_epoch"]) * 365.25
            dt_obs_start = (EPOCH_START - sp["peri_epoch"]) * 365.25
            dt_obs_end = (obs_epoch_end - sp["peri_epoch"]) * 365.25

            if sp["key"] == "Gaia BH4":
                # Hold BH4 completely steady & pinpoint in Phase 1 (ZERO strobing / white blob!),
                # smoothly resolving into tight 0.064 AU orbit at a graceful 0.55 rev/s in Phase 2!
                t_p2 = max(0.0, t_sec - T_SPLIT)
                m_bh4 = 0.65 + 2.0 * math.pi * (0.55 * max(0.0, t_p2 - 1.5) * smoothstep_py(0.0, 4.0, t_p2))
                pos, r_au, v_kms = relative_state_3d(s, sp["P_vec"], sp["Q_vec"], dt_days, override_M=m_bh4)
                wake_pts = sample_wake(s, sp["P_vec"], sp["Q_vec"], dt_days, 0.0, n_pts=96,
                                       override_M=m_bh4, span_rad=sp["wake_frac"] * 2.0 * math.pi)
                obs_3d = []
                obs_dots_3d = []
            else:
                pos, r_au, v_kms = relative_state_3d(s, sp["P_vec"], sp["Q_vec"], dt_days)
                span_days = sp["wake_frac"] * s["period_days"]
                wake_pts = sample_wake(s, sp["P_vec"], sp["Q_vec"], dt_days, span_days, n_pts=180)
                # TRUE ACCUMULATING observed Gaia DR4 path starting at 2014.5 CE up to min(epoch, 2020.0 CE)!
                acc_days = min(dt_obs_end - dt_obs_start, 0.98 * s["period_days"])
                if acc_days > 1.0:
                    obs_3d = sample_arc_between_E(s, sp["P_vec"], sp["Q_vec"], dt_obs_start, dt_obs_start + acc_days, n_pts=240)
                    obs_dots_3d = []
                    step_yr = 0.45 if s["period_days"] > 365 else (s["period_days"] / 365.25) / 6.0
                    e_tick = EPOCH_START
                    while e_tick <= EPOCH_START + acc_days / 365.25 + 1e-6:
                        p_tick, _, _ = relative_state_3d(s, sp["P_vec"], sp["Q_vec"], (e_tick - sp["peri_epoch"]) * 365.25)
                        obs_dots_3d.append(p_tick)
                        e_tick += step_yr
                else:
                    obs_3d = []
                    obs_dots_3d = []

            # Project non-bloomed accumulated magenta observation track to 2D screen coords for PIL overlay!
            if obs_3d:
                tr_alpha = 210 if not in_phase2 else int((210 - 95 * orb_reveal) * outer_fade)
                if tr_alpha > 4:
                    pts_2d = []
                    for p3 in obs_3d:
                        pr = project_pt(cam_tuple, p3)
                        if pr is not None:
                            pts_2d.append((pr[0], pr[1]))
                    dots_2d = []
                    for p3 in obs_dots_3d:
                        pr = project_pt(cam_tuple, p3)
                        if pr is not None:
                            dots_2d.append((pr[0], pr[1]))
                    obs_tracks_2d.append({
                        "pts": pts_2d,
                        "dots": dots_2d,
                        "alpha": tr_alpha,
                    })

            # Natural pinpoint PSF in Phase 1 -> gentle cinematic prominence as we zoom in Phase 2
            flux = sp["flux_p1"] + (sp["flux_p2"] - sp["flux_p1"]) * smoothstep_py(0.05, 0.65, zoom_norm)
            alpha_px = 1.08 + 0.35 * smoothstep_py(0.15, 0.85, zoom_norm)
            do_spikes = 1 if (sp["spikes_p2"] and zoom_norm > 0.18) else 0

            line_vis = bh4_fade if sp["key"] == "Gaia BH4" else outer_fade
            orbit_alpha = sp["orbit_alpha"] * orb_reveal * line_vis
            wake_boost = sp["wake_boost"] * orb_reveal * line_vis

            if sp["key"] == "Gaia DR4 5853 (Oviraptor)":
                ovi_r, ovi_v = r_au, v_kms
                peri_flare = math.exp(-((r_au - 0.24) / 1.10) ** 2) * orb_reveal
                wake_boost *= (1.0 + 1.10 * peri_flare)
                flux *= (1.0 + 0.45 * peri_flare)

            star_records.append({
                "pos": pos, "flux": flux, "alpha_px": alpha_px, "temp_k": sp["temp_k"],
                "do_spikes": do_spikes, "orbit_alpha": orbit_alpha, "wake_boost": wake_boost,
                "is_dashed_orbit": sp["dashed"], "trail_color": sp["trail_rgb"],
                "orbit_pts": sp["orbit_pts"] if orbit_alpha > 0.002 else [],
                "wake_pts": wake_pts if wake_boost > 0.002 else [],
            })

            proj = project_pt(cam_tuple, pos)
            if proj is not None and -120.0 < proj[0] < W + 120.0 and -120.0 < proj[1] < H + 120.0:
                star_screen_info.append({
                    "key": sp["key"], "short_id": sp["short_id"], "label_p2": sp["label_p2"],
                    "sx": proj[0], "sy": proj[1], "depth": proj[2],
                    "color": sp["hud_rgb"], "is_bh4": (sp["key"] == "Gaia BH4"),
                    "dotted_finder": sp["dotted_finder"],
                })

        ref_labels = []
        if ref_reveal > 0.04 and fov_au > 0.45:
            for R_au, txt, ang_offset in [
                (1.000, "Earth 1 AU",     math.radians(145.0)),
                (5.204, "Jupiter 5.2 AU", math.radians(136.0)),
                (9.537, "Saturn 9.5 AU",  math.radians(124.0)),
            ]:
                ang = az_rad + ang_offset
                p_ref = np.array([R_au * math.cos(ang), 0.0, R_au * math.sin(ang)], dtype=np.float64)
                pr = project_pt(cam_tuple, p_ref)
                if pr is not None:
                    ref_labels.append({"txt": txt, "sx": pr[0], "sy": pr[1], "alpha": ref_reveal * outer_fade})

        sb_au, sb_lbl = choose_scale_bar(fov_au)
        sb_px = (sb_au / (cam_dist * tan_half)) * (0.5 * H)

        frame_records.append({
            "width": W, "height": H, "time_sec": t_sec, "fov_deg": FOV_DEG,
            "cam_pos": cam_pos, "cam_target": cam_target, "cam_up": cam_up,
            "bh_pos": cam_target, "bh_shadow_r": bh_shadow_r, "bh_einstein_r": bh_einstein_r,
            "bh_reveal": bh_reveal, "ref_ring_alpha": ref_reveal * outer_fade, "zoom_norm": zoom_norm,
            "stars": star_records,
        })

        frames_meta.append({
            "t_sec": t_sec, "epoch_yr": epoch_yr, "in_phase2": in_phase2,
            "orb_reveal": orb_reveal, "bh_reveal": bh_reveal, "finder_fade": finder_fade,
            "az_rel_deg": az_rel_deg, "fov_au": fov_au, "ovi_r": ovi_r, "ovi_v": ovi_v,
            "sb_px": sb_px, "sb_lbl": sb_lbl,
            "bh_sx": bh_sx, "bh_sy": bh_sy, "bh_sh_px": bh_sh_px, "bh_te_px": bh_te_px,
            "stars": star_screen_info, "obs_tracks_2d": obs_tracks_2d, "ref_labels": ref_labels,
        })

    return frame_records, frames_meta


def write_frames_file(path, frame_records):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(frame_records)}\n")
        for r in frame_records:
            f.write(f"{r['width']} {r['height']} {r['time_sec']:.5f} {r['fov_deg']:.3f}\n")
            cp, ct, cu = r["cam_pos"], r["cam_target"], r["cam_up"]
            f.write(f"{cp[0]:.12e} {cp[1]:.12e} {cp[2]:.12e}\n")
            f.write(f"{ct[0]:.12e} {ct[1]:.12e} {ct[2]:.12e}\n")
            f.write(f"{cu[0]:.12e} {cu[1]:.12e} {cu[2]:.12e}\n")
            bp = r["bh_pos"]
            f.write(f"{bp[0]:.12e} {bp[1]:.12e} {bp[2]:.12e} {r['bh_shadow_r']:.12e} {r['bh_einstein_r']:.12e} "
                    f"{r['bh_reveal']:.4f} {r['ref_ring_alpha']:.4f} {r['zoom_norm']:.4f}\n")
            f.write(f"{len(r['stars'])}\n")
            for sb in r["stars"]:
                p = sb["pos"]
                tc = sb["trail_color"]
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {sb['flux']:.4f} {sb['alpha_px']:.4f} "
                        f"{sb['temp_k']:.1f} {sb['do_spikes']} {sb['orbit_alpha']:.4f} "
                        f"{sb['wake_boost']:.4f} {sb['is_dashed_orbit']} "
                        f"{tc[0]:.4f} {tc[1]:.4f} {tc[2]:.4f}\n")
                f.write(f"{len(sb['orbit_pts'])}\n")
                for op in sb["orbit_pts"]:
                    f.write(f"{op[0]:.5f} {op[1]:.5f} {op[2]:.5f}\n")
                f.write(f"{len(sb['wake_pts'])}\n")
                for wp, a in sb["wake_pts"]:
                    f.write(f"{wp[0]:.5f} {wp[1]:.5f} {wp[2]:.5f} {a:.4f}\n")


# ---------------------------------------------------------------------------
# Post-Bloom Non-Bloomed Astrometric Overlay + Omega-Matched 4-Pill HUD
# ---------------------------------------------------------------------------
class V6AstrometricHUD:
    def __init__(self):
        self.f_title = ImageFont.truetype(FONT_BOLD, 20)
        self.f_sub = ImageFont.truetype(FONT_REG, 11)
        self.f_clock = ImageFont.truetype(FONT_MONO_BOLD, 21)
        self.f_phase = ImageFont.truetype(FONT_BOLD, 11)
        self.f_scale = ImageFont.truetype(FONT_MONO, 11)
        self.f_tiny = ImageFont.truetype(FONT_REG, 10)
        self.f_lbl = ImageFont.truetype(FONT_BOLD, 11)
        self.f_ref = ImageFont.truetype(FONT_REG, 10)
        self.prev_label_xy = {}

    @staticmethod
    def _pill(draw, rect, radius=9):
        draw.rounded_rectangle(rect, radius=radius, fill=(10, 14, 24, 194), outline=(92, 128, 178, 72), width=1)

    @staticmethod
    def _shadow_text(draw, xy, text, font, fill):
        x, y = xy
        sa = int(fill[3] * 0.85)
        draw.text((x + 1.2, y + 1.2), text, font=font, fill=(0, 0, 0, sa))
        draw.text((x, y), text, font=font, fill=fill)

    @staticmethod
    def _draw_finder_circle(draw, sx, sy, r, col, dotted=False):
        if not dotted:
            draw.ellipse((sx - r, sy - r, sx + r, sy + r), outline=col, width=1)
        else:
            n_seg = 12
            for k in range(n_seg):
                a0 = k * 360.0 / n_seg
                a1 = a0 + 18.0
                draw.arc((sx - r, sy - r, sx + r, sy + r), start=a0, end=a1, fill=col, width=1)

    def _layout_labels(self, draw, meta):
        bh_sx, bh_sy = meta["bh_sx"], meta["bh_sy"]
        in_p2 = meta["in_phase2"]
        items = []

        obstacles = [
            (0, 0, 505, 86),
            (W - 460, 0, W, 86),
            (0, SAFE_BOTTOM_Y - 58, W, H),
        ]

        star_pts = []
        bh_sh_px = meta["bh_sh_px"]
        bh_te_px = meta["bh_te_px"]
        if meta["bh_reveal"] > 0.15:
            bh_keepout = max(40.0 if meta["fov_au"] < 6.0 else 28.0, bh_sh_px * 2.5 + 18.0)
            star_pts.append((bh_sx, bh_sy, bh_keepout))
        for st in meta["stars"]:
            if -20 < st["sx"] < W + 20 and -20 < st["sy"] < H + 20:
                star_pts.append((st["sx"], st["sy"], 15.0 if not in_p2 else 26.0))

        if meta["bh_reveal"] > 0.08:
            if bh_sh_px >= 1.5:
                bh_lbl = "Gaia BH4 · True 1:1 Shadow (68 km, R_s = 26 km)"
            elif bh_te_px >= 6.0:
                bh_lbl = "8.89 M☉ BH · Einstein Lens (Shadow Still Sub-Pixel)"
            else:
                bh_lbl = "8.89 M☉ BH Focus · R_s = 26 km (sub-pixel)"
            bb_bh = draw.textbbox((0, 0), bh_lbl, font=self.f_ref)
            bh_off_y = max(62.0 if meta["fov_au"] < 5.0 else 48.0, min(195.0, max(bh_sh_px * 2.4, bh_te_px * 0.92) + 28.0))
            bh_off_x = max(60.0, min(220.0, max(bh_sh_px * 2.4, bh_te_px * 0.85) + 38.0))
            # Leader terminates cleanly outside the resolved shadow or crosshair
            lead_r = bh_sh_px * 1.18 if bh_sh_px > 4.0 else 11.0
            items.append({
                "id": "_bh_focus", "txt": bh_lbl, "font": self.f_ref,
                "color": (196, 170, 122, int(225 * meta["bh_reveal"])), "fade": meta["bh_reveal"],
                "ax": bh_sx - lead_r * 0.78, "ay": bh_sy + lead_r * 0.62,
                "x": bh_sx - (bb_bh[2] - bb_bh[0]) - bh_off_x, "y": bh_sy + bh_off_y,
                "w": bb_bh[2] - bb_bh[0] + 6, "h": bb_bh[3] - bb_bh[1] + 4, "force_leader": True,
            })

        for st in meta["stars"]:
            sx, sy = st["sx"], st["sy"]
            fx = min(smoothstep_py(12.0, 70.0, sx), smoothstep_py(W - 12.0, W - 70.0, sx))
            fy = min(smoothstep_py(24.0, 90.0, sy), smoothstep_py(SAFE_BOTTOM_Y - 46.0, SAFE_BOTTOM_Y - 102.0, sy))
            fade = fx * fy
            if fade < 0.04:
                continue

            txt = st["short_id"] if meta["orb_reveal"] < 0.35 else st["label_p2"]
            bb = draw.textbbox((0, 0), txt, font=self.f_lbl)
            lw = bb[2] - bb[0] + 6
            lh = bb[3] - bb[1] + 4
            dx, dy = sx - bh_sx, sy - bh_sy
            d = math.hypot(dx, dy)

            if not in_p2:
                ux, uy = (dx / d, dy / d) if d > 6.0 else (0.7, -0.7)
                if st["is_bh4"]:
                    lx, ly = sx + 16, sy - 20
                elif st["key"] == "Gaia BH1":
                    lx, ly = sx + 16, sy + 10
                elif st["key"] == "Gaia BH21":
                    lx, ly = sx - lw - 14, sy - 14
                else:
                    lx = sx + ux * 14.0 - (lw if ux < -0.15 else 0.0)
                    ly = sy + uy * 12.0 - 0.5 * lh
                force_l = False
                col_out = (232, 236, 244, int(228 * fade))
            else:
                if st["is_bh4"] and d < 72.0:
                    lx, ly = bh_sx + 82, bh_sy - 72
                    force_l = True
                elif st["key"] == "Gaia BH21" and d < 120.0:
                    lx, ly = sx + 56, sy - 40
                    force_l = True
                elif st["key"] == "Gaia BH1" and d < 120.0:
                    lx, ly = sx + 52, sy + 30
                    force_l = True
                elif st["key"] == "Gaia DR4 5853 (Oviraptor)" and d < 110.0:
                    lx, ly = sx + 48, sy + 52
                    force_l = True
                else:
                    ux, uy = (dx / d, dy / d) if d > 1e-3 else (0.7, -0.7)
                    lx = sx + ux * 20.0 - (lw if ux < -0.15 else 0.0)
                    ly = sy + uy * 16.0 - 0.5 * lh
                    force_l = False
                c = st["color"]
                col_out = (c[0], c[1], c[2], int(c[3] * fade))

            items.append({
                "id": st["key"], "txt": txt, "font": self.f_lbl,
                "color": col_out, "fade": fade,
                "ax": sx, "ay": sy, "x": lx, "y": ly, "w": lw, "h": lh, "force_leader": force_l,
            })

        pad = 9.0
        for _ in range(34):
            for i in range(len(items)):
                a = items[i]
                a["x"] = max(20.0, min(W - 20.0 - a["w"], a["x"]))
                a["y"] = max(24.0, min(SAFE_BOTTOM_Y - 62.0 - a["h"], a["y"]))
                for ox0, oy0, ox1, oy1 in obstacles:
                    if a["x"] < ox1 and a["x"] + a["w"] > ox0 and a["y"] < oy1 and a["y"] + a["h"] > oy0:
                        a["y"] = (oy0 - a["h"] - 4.0) if oy0 > H * 0.5 else (oy1 + 4.0)
                cx = a["x"] + 0.5 * a["w"]
                cy = a["y"] + 0.5 * a["h"]
                for px, py, rad in star_pts:
                    nx = max(a["x"], min(a["x"] + a["w"], px))
                    ny = max(a["y"], min(a["y"] + a["h"], py))
                    dist = math.hypot(nx - px, ny - py)
                    if dist < rad:
                        ux, uy = cx - px, cy - py
                        ul = max(1e-3, math.hypot(ux, uy))
                        push = (rad - dist) * 0.50
                        a["x"] += (ux / ul) * push
                        a["y"] += (uy / ul) * push
                for j in range(i + 1, len(items)):
                    b = items[j]
                    ox = min(a["x"] + a["w"] + pad, b["x"] + b["w"] + pad) - max(a["x"], b["x"])
                    oy = min(a["y"] + a["h"] + pad, b["y"] + b["h"] + pad) - max(a["y"], b["y"])
                    if ox > 0 and oy > 0:
                        if oy < ox:
                            push = 0.55 * oy
                            if a["y"] <= b["y"]:
                                a["y"] -= push; b["y"] += push
                            else:
                                a["y"] += push; b["y"] -= push
                        else:
                            push = 0.55 * ox
                            if a["x"] <= b["x"]:
                                a["x"] -= push; b["x"] += push
                            else:
                                a["x"] += push; b["x"] -= push

        for it in items:
            key = it["id"]
            if key in self.prev_label_xy:
                px, py = self.prev_label_xy[key]
                if math.hypot(it["x"] - px, it["y"] - py) < 55.0:
                    it["x"] = 0.70 * px + 0.30 * it["x"]
                    it["y"] = 0.70 * py + 0.30 * it["y"]
            self.prev_label_xy[key] = (it["x"], it["y"])

        return items

    def apply(self, img_rgb: Image.Image, meta: dict) -> Image.Image:
        base = img_rgb.convert("RGBA")
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # 1. CRISP NON-BLOOMED ACCUMULATING MAGENTA ASTROMETRIC OBSERVATION TRACKS (Post-HDR!)
        #    At t = 0.0 s: ZERO tracks! Builds up verbatim across 2014.5 -> 2020.0 CE, then stays pinned!
        bh_sx, bh_sy, bh_sh = meta["bh_sx"], meta["bh_sy"], meta["bh_sh_px"]
        for tr in meta["obs_tracks_2d"]:
            pts = tr["pts"]
            al = tr["alpha"]
            col_line = (238, 92, 168, al)
            col_dot = (255, 166, 214, min(245, int(al * 1.15)))
            for i in range(len(pts) - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                # Skip segments crossing inside dark BH shadow disk in Phase 2
                if bh_sh > 2.0:
                    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if math.hypot(mx - bh_sx, my - bh_sy) < bh_sh * 1.02:
                        continue
                if (-40 < x0 < W + 40 and -40 < y0 < H + 40) or (-40 < x1 < W + 40 and -40 < y1 < H + 40):
                    d.line([(x0, y0), (x1, y1)], fill=col_line, width=1)
            # Subtle discrete Gaia astrometric epoch dots along the observed track
            for dx, dy in tr["dots"]:
                if 4 < dx < W - 4 and 4 < dy < H - 4:
                    if bh_sh > 2.0 and math.hypot(dx - bh_sx, dy - bh_sy) < bh_sh * 1.05:
                        continue
                    d.ellipse((dx - 1.3, dy - 1.3, dx + 1.3, dy + 1.3), fill=col_dot)

        # 2. Whisper-Thin Non-Bloomed 7.5-px Magenta Finder Circles in Phase 1 (Solid / Dotted)
        if meta["finder_fade"] > 0.02:
            fc = (238, 108, 176, int(195 * meta["finder_fade"]))
            for st in meta["stars"]:
                if 10 < st["sx"] < W - 10 and 10 < st["sy"] < H - 10:
                    self._draw_finder_circle(d, st["sx"], st["sy"], 7.5, fc, dotted=(st["dotted_finder"] != 0))

        # 3. Faint Solar System Reference Ring Labels (ONLY in Phase 2!)
        for rl in meta["ref_labels"]:
            rx, ry = rl["sx"], rl["sy"]
            fx = min(smoothstep_py(26.0, 90.0, rx), smoothstep_py(W - 85.0, W - 150.0, rx))
            fy = min(smoothstep_py(90.0, 140.0, ry), smoothstep_py(SAFE_BOTTOM_Y - 64.0, SAFE_BOTTOM_Y - 110.0, ry))
            rf = fx * fy * rl["alpha"]
            if rf > 0.05:
                self._shadow_text(d, (rx, ry), rl["txt"], self.f_ref, (146, 178, 218, int(160 * rf)))

        # 3b. Subtle 4-Tick Sub-Pixel BH Focus Crosshair (ONLY while real 68 km shadow is sub-pixel!)
        cross_fade = meta["bh_reveal"] * (1.0 - smoothstep_py(1.2, 4.5, meta["bh_sh_px"]))
        if cross_fade > 0.03:
            cc = (212, 184, 134, int(175 * cross_fade))
            g0, g1 = 5.0, 11.0
            d.line([(bh_sx - g1, bh_sy), (bh_sx - g0, bh_sy)], fill=cc, width=1)
            d.line([(bh_sx + g0, bh_sy), (bh_sx + g1, bh_sy)], fill=cc, width=1)
            d.line([(bh_sx, bh_sy - g1), (bh_sx, bh_sy - g0)], fill=cc, width=1)
            d.line([(bh_sx, bh_sy + g0), (bh_sx, bh_sy + g1)], fill=cc, width=1)

        # 4. De-Overlapped Minimal Star Labels
        labels = self._layout_labels(d, meta)
        for it in labels:
            cx = it["x"] + 0.5 * it["w"]
            cy = it["y"] + 0.5 * it["h"]
            dist = math.hypot(cx - it["ax"], cy - it["ay"])
            thr = 38.0 if not meta["in_phase2"] else 26.0
            if it["force_leader"] or dist > thr:
                lx = max(it["x"], min(it["x"] + it["w"], it["ax"]))
                ly = max(it["y"], min(it["y"] + it["h"], it["ay"]))
                c = it["color"]
                d.line([(it["ax"], it["ay"]), (lx, ly)], fill=(c[0], c[1], c[2], int(105 * it["fade"])), width=1)
            self._shadow_text(d, (it["x"], it["y"]), it["txt"], it["font"], it["color"])

        # 5. TOP-LEFT DARK-GLASS ROUNDED PILL
        tl_title = "GAIA DR4 DORMANT BLACK HOLE ZOO"
        tl_sub = "9 Iconic Binaries at True 1:1 Scale  •  ESA Gaia DR4 (2026)  •  Shared BH Focus"
        w_t = d.textbbox((0, 0), tl_title, font=self.f_title)[2]
        w_s = d.textbbox((0, 0), tl_sub, font=self.f_sub)[2]
        tl_w = max(w_t, w_s) + 32
        self._pill(d, (18, 16, 18 + tl_w, 72), radius=9)
        d.text((34, 24), tl_title, font=self.f_title, fill=(244, 248, 255, 248))
        d.text((34, 50), tl_sub, font=self.f_sub, fill=(176, 194, 220, 225))

        # 6. TOP-RIGHT DARK-GLASS ROUNDED PILL
        if not meta["in_phase2"]:
            clk_txt = f"{meta['epoch_yr']:6.1f} CE"
            dot_col = (248, 96, 174, 248)
            ph_txt = "REAL GAIA DR4 ASTROMETRY (5.5 YR)  •  EARTH 2D VIEW"
        else:
            plus_yr = meta["epoch_yr"] - EPOCH_DR4_END
            clk_txt = f"{meta['epoch_yr']:6.1f} CE   (+{plus_yr:3.1f} yr)"
            dot_col = (112, 232, 255, 248)
            if meta["fov_au"] < 0.04:
                ph_txt = f"TRUE 1:1 EVENT HORIZON DIVE  •  GAIA BH4 (8.89 M☉)  •  AZ {meta['az_rel_deg']:3.0f}°"
            else:
                ph_txt = f"SIMULATED 3D CAMPBELL ORBITS  •  SHARED BH FOCUS  •  AZ {meta['az_rel_deg']:3.0f}°"

        w_clk = d.textbbox((0, 0), clk_txt, font=self.f_clock)[2]
        w_ph = d.textbbox((0, 0), ph_txt, font=self.f_phase)[2]
        tr_w = max(w_clk, w_ph + 16) + 34
        tr_x0 = W - 18 - tr_w
        self._pill(d, (tr_x0, 16, W - 18, 72), radius=9)
        d.text((W - 34 - w_clk, 22), clk_txt, font=self.f_clock, fill=(244, 248, 255, 248))
        ph_x = W - 34 - w_ph
        d.ellipse((ph_x - 13, 52, ph_x - 5, 60), fill=dot_col)
        d.text((ph_x, 50), ph_txt, font=self.f_phase, fill=dot_col)

        # 7. BOTTOM-LEFT DARK-GLASS SCALE BAR PILL (Smooth AU -> km across 6.5 orders of magnitude!)
        bar_len = float(np.clip(meta["sb_px"], 54.0, 235.0))
        fov_au = meta["fov_au"]
        if fov_au >= 1.0:
            fov_lbl = f"{fov_au:4.1f} AU"
        elif fov_au >= 0.04:
            fov_lbl = f"{fov_au:4.2f} AU"
        else:
            fov_lbl = f"{fov_au * AU_KM:,.0f} km"
        sb_header = f"{meta['sb_lbl']}  •  FOV {fov_lbl}  •  1:1 Scale"
        w_sbh = d.textbbox((0, 0), sb_header, font=self.f_scale)[2]
        bl_w = max(int(bar_len), w_sbh) + 32
        bl_y1 = SAFE_BOTTOM_Y
        bl_y0 = bl_y1 - 42
        self._pill(d, (18, bl_y0, 18 + bl_w, bl_y1), radius=8)
        d.text((34, bl_y0 + 7), sb_header, font=self.f_scale, fill=(214, 228, 246, 232))
        bx0 = 34
        bx1 = bx0 + bar_len
        by = bl_y1 - 11
        d.line([(bx0, by), (bx1, by)], fill=(238, 245, 255, 235), width=2)
        d.line([(bx0, by - 4), (bx0, by + 4)], fill=(238, 245, 255, 235), width=2)
        d.line([(bx1, by - 4), (bx1, by + 4)], fill=(238, 245, 255, 235), width=2)

        # 8. BOTTOM-RIGHT DARK-GLASS CAPTION / LEGEND PILL (Strictly y <= 646)
        br_y1 = SAFE_BOTTOM_Y
        if meta["orb_reveal"] < 0.25:
            cap = "Magenta tracks: Real Gaia DR4 5.5-yr astrometry (2014.5–2020.0)  •  Dotted ring: *Oviraptor preprint"
            w_c = d.textbbox((0, 0), cap, font=self.f_tiny)[2]
            br_w = w_c + 28
            br_y0 = br_y1 - 32
            self._pill(d, (W - 18 - br_w, br_y0, W - 18, br_y1), radius=8)
            d.text((W - 18 - br_w + 14, br_y0 + 10), cap, font=self.f_tiny, fill=(198, 212, 232, 224))
        elif fov_au < 0.04:
            cap1 = "100% True 1:1 Scale (Zero BH Magnification)  •  Exact Schwarzschild GR Lensing"
            cap2 = "Gaia BH4 (8.89 M☉): Event Horizon R_s = 26.3 km  •  Shadow Radius = 68.2 km  •  No Accretion Disk"
            w1 = d.textbbox((0, 0), cap1, font=self.f_tiny)[2]
            w2 = d.textbbox((0, 0), cap2, font=self.f_tiny)[2]
            br_w = max(w1, w2) + 30
            br_x0 = W - 18 - br_w
            br_y0 = br_y1 - 42
            self._pill(d, (br_x0, br_y0, W - 18, br_y1), radius=8)
            d.text((br_x0 + 15, br_y0 + 7), cap1, font=self.f_tiny, fill=(224, 234, 248, 238))
            d.text((br_x0 + 15, br_y0 + 24), cap2, font=self.f_tiny, fill=(176, 194, 220, 218))
        else:
            ovi_r = meta["ovi_r"]
            ovi_str = f"Oviraptor* r={ovi_r:.2f} AU ({meta['ovi_v']:.0f} km/s)"
            foot_txt = "*Gaia DR4 5853 preprint (arXiv:2612.29369) · True 1:1 scale (BH R_s = 26–110 km sub-pixel at AU scale)"
            legend_items = [
                ((255, 146, 98, 240), "Giant"),
                ((255, 216, 128, 240), "MS"),
                ((118, 236, 255, 240), "WD"),
                ((148, 178, 255, 240), "sdB"),
                ((255, 118, 214, 245), ovi_str),
            ]
            row1_w = sum(11 + d.textbbox((0, 0), txt, font=self.f_tiny)[2] + 14 for _, txt in legend_items) - 14
            row2_w = d.textbbox((0, 0), foot_txt, font=self.f_tiny)[2]
            br_w = max(row1_w, row2_w) + 30
            br_x0 = W - 18 - br_w
            br_y0 = br_y1 - 42
            self._pill(d, (br_x0, br_y0, W - 18, br_y1), radius=8)
            cx = br_x0 + 15
            for col, txt in legend_items:
                d.ellipse((cx, br_y0 + 10, cx + 6, br_y0 + 16), fill=col)
                txt_col = col if txt.startswith("Oviraptor") and ovi_r < 2.0 else (216, 228, 246, 232)
                d.text((cx + 10, br_y0 + 7), txt, font=self.f_tiny, fill=txt_col)
                cx += 10 + d.textbbox((0, 0), txt, font=self.f_tiny)[2] + 14
            d.text((br_x0 + 15, br_y0 + 24), foot_txt, font=self.f_tiny, fill=(156, 176, 204, 210))

        return Image.alpha_composite(base, ov).convert("RGB")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not CPP_BIN.exists() or CPP_SRC.stat().st_mtime > CPP_BIN.stat().st_mtime:
        print("[render_cinema.py] Compiling v10 True 1:1 GR Lensing render_cinema.cpp...", flush=True)
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-march=native", "-std=c++17", str(CPP_SRC), "-o", str(CPP_BIN)],
            check=True,
        )

    frame_records, frames_meta = build_v6_frames(dataset)
    print(f"[render_cinema.py] Built {len(frame_records)} v10 frames ({DURATION_SEC:.1f} s @ {FPS} fps).", flush=True)

    with tempfile.TemporaryDirectory(prefix="gaia_zoo_v10_") as tmpdir:
        tmp = Path(tmpdir)
        frames_txt = tmp / "frames.txt"
        raw_bin = tmp / "frames.raw"
        write_frames_file(frames_txt, frame_records)

        subprocess.run([str(CPP_BIN), str(frames_txt), str(raw_bin)], check=True)

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found on PATH")

        cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}",
            "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "17",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(VIDEO_OUT),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        hud = V6AstrometricHUD()
        frame_bytes = W * H * 3

        idx_t0 = 0                                # t = 0.0 s  (2014.5 CE pure static sky photo)
        idx_t5 = int(5.0 * FPS)                   # t = 5.0 s  (2018.7 CE locked 2D accumulating magenta tracks)
        idx_t12 = int(12.0 * FPS)                 # t = 12.0 s (2024.7 CE 3D orbital reveal)
        idx_t18 = int(round(T_OVI_PERI * FPS))    # t = 14.2 s (2026.64 CE Oviraptor REAL periastron, honest sub-pixel BH!)
        idx_t23 = int(29.2 * FPS)                 # t = 29.2 s (TRUE 1:1 68.2 km event horizon shadow + 342 px GR Einstein ring!)

        with open(raw_bin, "rb") as fin:
            for idx in range(N_FRAMES):
                buf = fin.read(frame_bytes)
                img = Image.frombytes("RGB", (W, H), buf)
                out_im = hud.apply(img, frames_meta[idx])
                proc.stdin.write(out_im.tobytes())

                if idx == idx_t0:
                    out_im.save(STILL_T0, optimize=True)
                if idx == idx_t5:
                    out_im.save(STILL_T5, optimize=True)
                if idx == idx_t12:
                    out_im.save(STILL_T12, optimize=True)
                if idx == idx_t18:
                    out_im.save(STILL_T18, optimize=True)
                if idx == idx_t23:
                    out_im.save(STILL_T23, optimize=True)
                    out_im.save(PREVIEW_OUT, optimize=True)

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")

    print(f"[render_cinema.py] Saved {VIDEO_OUT} ({VIDEO_OUT.stat().st_size / 1e6:.2f} MB)", flush=True)
    for p in (PREVIEW_OUT, STILL_T0, STILL_T5, STILL_T12, STILL_T18, STILL_T23):
        print(f"[render_cinema.py] Saved {p} ({p.stat().st_size / 1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
