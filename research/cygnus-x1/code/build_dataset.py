#!/usr/bin/env python3
"""
Build the verified Cygnus X-1 (+ V404 Cygni Triple bonus) observational and
physical-model dataset for Black Hole Orbit Visualization.

Sources:
  - Miller-Jones et al. (2021), Science 371, 1046 (arXiv:2102.09091v1)
    & official data repo https://github.com/bersavosh/CygX-1_JMJ2020
  - Reid et al. (2011), ApJ 742, 83 (archival 2009-2010 VLBA BR141 epochs)
  - Prabu et al. (Dec 2025), arXiv:2512.09645v1 (Nature Astronomy review)
  - Burdge et al. (2024), Nature 635, 316 (arXiv:2404.03719v1)
  - Miller-Jones et al. (2009), ApJ 706, L230; Khargharia et al. (2010), ApJ 716, 1105
"""

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np


OUT_PATH = Path("/home/antigravity/bh-orbits-studio/cygnus-x1/dataset.json")

# ---------------------------------------------------------------------------
# 1. Exact Published VLBA 8.4 GHz Astrometric Measurements (11 epochs, A-K)
#    Directly from bersavosh/CygX-1_JMJ2020/astrometry/cyg_x1_measurements_combined.txt
#    (Table S1 of Miller-Jones et al. 2021 Science)
# ---------------------------------------------------------------------------
VLBA_RAW_EPOCHS = [
    ("A", 54854.79289, "19:58:21.67292565", 4.249584454690135e-06, "+35:12:05.72829450", 5.9101607423148817e-05, "BR141", "Reid et al. 2011"),
    ("B", 54934.57445, "19:58:21.67288710", 4.199934036177128e-06, "+35:12:05.72720200", 5.8625932828399406e-05, "BR141", "Reid et al. 2011"),
    ("C", 55025.32598, "19:58:21.67277459", 4.180050092775798e-06, "+35:12:05.72610300", 5.8283788483591214e-05, "BR141", "Reid et al. 2011"),
    ("D", 55136.02289, "19:58:21.67263540", 4.261377183527788e-06, "+35:12:05.72375600", 5.9548299723837620e-05, "BR141", "Reid et al. 2011"),
    ("E", 55221.78809, "19:58:21.67262317", 4.2276066819205545e-06, "+35:12:05.72170050", 5.8847259919217985e-05, "BR141", "Reid et al. 2011"),
    ("F", 57537.43716, "19:58:21.67067129", 2.796992512578769e-06, "+35:12:05.68273035", 4.7864228814428840e-05, "BM429B", "Miller-Jones et al. 2021"),
    ("G", 57538.43443, "19:58:21.67066201", 2.8726933555368234e-06, "+35:12:05.68271005", 4.9899419836306716e-05, "BM429C", "Miller-Jones et al. 2021"),
    ("H", 57539.43170, "19:58:21.67067130", 2.6008127788245346e-06, "+35:12:05.68252045", 4.5525118341416750e-05, "BM429D", "Miller-Jones et al. 2021"),
    ("I", 57540.42896, "19:58:21.67067462", 2.5112481179739597e-06, "+35:12:05.68250045", 4.2910605915088170e-05, "BM429E", "Miller-Jones et al. 2021"),
    ("J", 57541.42623, "19:58:21.67067635", 2.5459693853901663e-06, "+35:12:05.68255655", 4.4597851966210210e-05, "BM429F", "Miller-Jones et al. 2021"),
    ("K", 57542.42350, "19:58:21.67066786", 2.5959029474280174e-06, "+35:12:05.68260435", 4.6598971018682375e-05, "BM429G", "Miller-Jones et al. 2021"),
]


def parse_hms(s: str) -> float:
    h, m, sec = map(float, s.split(":"))
    return (h + m / 60.0 + sec / 3600.0) * 15.0


def parse_dms(s: str) -> float:
    sign = -1.0 if s.startswith("-") else 1.0
    d, m, sec = map(float, s.lstrip("+-").split(":"))
    return sign * (d + m / 60.0 + sec / 3600.0)


def mjd_to_iso(mjd: float) -> str:
    # MJD 0 = 1858-11-17 00:00:00 UTC
    dt = datetime(1858, 11, 17, tzinfo=timezone.utc) + timedelta(days=mjd)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def earth_xyz_au(mjd: np.ndarray):
    """J2000 equatorial heliocentric Earth position in AU (sub-0.001 AU accuracy)."""
    jd = mjd + 2400000.5
    n = jd - 2451545.0
    T = n / 36525.0
    L = (280.460 + 0.9856474 * n) % 360.0
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam_sun = np.radians(
        L + 1.914602 * np.sin(g) + 0.019993 * np.sin(2.0 * g) + 0.000289 * np.sin(3.0 * g)
    )
    R = 1.000140612 - 0.016708617 * np.cos(g) - 0.000139589 * np.cos(2.0 * g)
    eps = np.radians(23.4392911 - 0.0130042 * T)
    X = -R * np.cos(lam_sun)
    Y = -R * np.sin(lam_sun) * np.cos(eps)
    Z = -R * np.sin(lam_sun) * np.sin(eps)
    return X, Y, Z


def kepler_orbit_sky(t_arr, T0_peri, P, e, i_deg, omega_deg, Omega_deg, a_val):
    """
    Sky-plane & line-of-sight orbital coordinates matching Miller-Jones et al. (2021):
      x: East (+RA*cosDec)
      y: North (+Dec)
      z: Line-of-sight (+z behind center of mass / away from observer)
    """
    M = 2.0 * np.pi * (t_arr - T0_peri) / P
    E = M.copy()
    for _ in range(12):
        E = E + (M - (E - e * np.sin(E))) / (1.0 - e * np.cos(E))
    theta = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0)
    )
    om = np.radians(omega_deg)
    Om = np.radians(Omega_deg)
    inc = np.radians(i_deg)
    r = a_val * (1.0 - e * np.cos(E))
    u = theta + om
    x = r * (np.cos(u) * np.sin(Om) + np.sin(u) * np.cos(Om) * np.cos(inc))
    y = r * (np.cos(u) * np.cos(Om) - np.sin(u) * np.sin(Om) * np.cos(inc))
    z = r * (np.sin(u) * np.sin(inc))
    return x, y, z, theta


def compute_helical_wind_bent_jet(
    phase_sup_conj: float,
    side: int = +1,
    n_steps: int = 45,
    max_sky_mas: float = 11.5,
    L_jet_erg_s: float = 10.0 ** 37.3,
    beta_jet: float = 0.68,
    half_open_deg: float = 1.8,
    misalign_deg: float = 5.2,
    misalign_az: float = 0.34,
    jet_pa_launch_deg: float = -26.0,
    inclination_deg: float = 27.51,
    d_kpc: float = 2.22,
    a_au: float = 0.244,
    P_days: float = 5.599829,
    Mdot_w_msun_yr: float = 2.57e-6,
    v_wind_kms: float = 1850.0,
):
    """
    Physical stellar-wind jet-bending + orbital helical propagation model
    following Bosch-Ramon & Barkov (2016) & Prabu et al. (Dec 2025, arXiv:2512.09645).

    Integrates momentum transfer dp = F_wind * dt from the O9.7Iab stellar wind
    onto the relativistic jet launched from the black hole, plus ballistic
    helical advection with finite propagation time and Doppler light-travel
    time delay (approaching jet side=+1, receding jet side=-1).

    Returns list of points from core out to max_sky_mas projected on the sky:
      ra_mas (+East), dec_mas (+North), los_mas (+away), sky_dist_mas, local_pa_deg
    """
    AU_CM = 1.495978707e13
    C_CM_S = 2.99792458e10
    MSUN_G = 1.98847e33
    YR_S = 365.25 * 86400.0
    DAY_S = 86400.0

    a_cm = a_au * AU_CM
    R_star_cm = 22.3 * 6.957e10
    P_s = P_days * DAY_S
    Mdot_g_s = Mdot_w_msun_yr * MSUN_G / YR_S
    v_w_inf = v_wind_kms * 1e5
    v_j = beta_jet * C_CM_S
    gamma_j = 1.0 / math.sqrt(1.0 - beta_jet ** 2)

    # Single-jet momentum flux (Prabu et al. 2025 Eq. 1)
    p_jet_0 = L_jet_erg_s * gamma_j * beta_jet / ((gamma_j - 1.0) * C_CM_S)
    tan_half = math.tan(math.radians(half_open_deg))

    # Build orthonormal sky basis aligned with orbital angular momentum L_orb:
    # Sky axes: e_E = (1, 0, 0) [+RA], e_N = (0, 1, 0) [+Dec], e_los = (0, 0, 1) [+away from Earth]
    # Approaching jet axis (nominal L_orb) has sky PA = jet_pa_launch_deg (East of North, ~ -25 deg -> NW)
    # and points toward the observer (-z) at inclination i = 27.51 deg from -e_los:
    inc_rad = math.radians(inclination_deg)
    pa_rad = math.radians(jet_pa_launch_deg)
    e_jet_sky = np.array([math.sin(pa_rad), math.cos(pa_rad), 0.0])   # unit along NW jet on sky
    e_perp_sky = np.array([math.cos(pa_rad), -math.sin(pa_rad), 0.0]) # unit perp to jet (ENE, PA=+65 deg)
    e_los = np.array([0.0, 0.0, 1.0])

    # Orbital normal (pointing along approaching jet, toward observer)
    n_orb = math.sin(inc_rad) * e_jet_sky - math.cos(inc_rad) * e_los
    n_orb /= np.linalg.norm(n_orb)

    # In-plane orbital basis (clockwise on sky: phi=0 superior conj -> NW/+z, phi=0.25 -> WSW, phi=0.5 -> SE/-z)
    e_1 = e_perp_sky.copy()
    e_2 = math.cos(inc_rad) * e_jet_sky + math.sin(inc_rad) * e_los

    # Fixed inertial BH spin/jet launch axis tilted by misalign_deg from n_orb at azimuth misalign_az,
    # rotated so the observed mean VLBA jet axis on the sky sits at PA = -25.0 deg NW (Prabu et al. 2025).
    mis_rad = math.radians(misalign_deg)
    az_fixed = 2.0 * math.pi * misalign_az
    n_spin_raw = (
        math.cos(mis_rad) * n_orb
        + math.sin(mis_rad) * (math.cos(az_fixed) * e_2 - math.sin(az_fixed) * e_1)
    )
    raw_pa = math.degrees(math.atan2(n_spin_raw[0], n_spin_raw[1]))
    dpa = math.radians(-25.0 - raw_pa)
    # Rotate n_spin around line-of-sight e_los by dpa so its sky PA is exactly -25.0 deg NW
    c_r, s_r = math.cos(dpa), math.sin(dpa)
    n_spin = np.array([
        c_r * n_spin_raw[0] + s_r * n_spin_raw[1],
        -s_r * n_spin_raw[0] + c_r * n_spin_raw[1],
        n_spin_raw[2],
    ])
    n_spin /= np.linalg.norm(n_spin)

    # Integrate asymptotic wind bending angle delta_bend (Bosch-Ramon & Barkov 2016):
    # Normal component of radial stellar wind onto jet scales as (a / r_s)^2 in momentum flux.
    z_grid = np.geomspace(0.15 * a_cm, 20.0 * a_cm, 200)
    dz = np.diff(z_grid, prepend=0.0)
    r_from_star = np.sqrt(a_cm ** 2 + z_grid ** 2)
    v_w_r = v_w_inf * np.maximum(0.15, (1.0 - R_star_cm / r_from_star) ** 0.8)
    P_wind = (Mdot_g_s * v_w_r) / (4.0 * math.pi * r_from_star ** 2)
    r_jet = np.maximum(0.03 * a_cm, z_grid * tan_half)
    dF_lat = P_wind * (2.0 * r_jet * dz) * ((a_cm / r_from_star) ** 2)
    delta_bend_rad = float(np.sum(dF_lat) / p_jet_0)

    # Compute apparent jet spine at observer phase = phase_sup_conj (0 to max_sky_mas).
    # Includes relativistic travel-time lag + wind-interaction phase lag (~0.25 orbit at VLBI scales per Prabu et al. 2025 Fig. 1).
    s_grid_mas = np.linspace(0.0, max_sky_mas, n_steps)
    pts = []
    u_launch = side * n_spin

    for s_mas in s_grid_mas:
        z_au = (s_mas * d_kpc) / math.sin(inc_rad)
        z_cm = z_au * AU_CM
        # Relativistic observer-frame propagation delay along jet
        dt_prop_s = (z_cm / v_j) * (1.0 - side * beta_jet * math.cos(inc_rad))
        # Effective orbital phase at which parcel experienced peak inner-binary wind deflection
        # (approaching jet reaches VLBI scales faster than receding jet due to light-travel-time projection)
        dphi_launch = (dt_prop_s / P_s) + 0.12 * (1.0 - math.exp(-s_mas / 2.0))
        phi_launch = (phase_sup_conj - dphi_launch) % 1.0
        ang_orb = 2.0 * math.pi * phi_launch

        # Unit vector from O-star to BH at launch (in orbital plane):
        r_hat_bh = math.cos(ang_orb) * e_2 - math.sin(ang_orb) * e_1

        # Asymmetric non-ballistic wind boost when misaligned jet tilts slightly toward the donor star
        star_tilt_boost = 1.0 - 0.35 * float(np.dot(u_launch, r_hat_bh))
        bend_frac = 1.0 - math.exp(-z_cm / (1.5 * a_cm)) if z_cm > 0 else 0.0
        eff_bend = delta_bend_rad * star_tilt_boost * bend_frac

        # Direction vector of this jet parcel in 3D space (both approaching and receding jets bend AWAY from O-star)
        u_vec = u_launch + eff_bend * r_hat_bh
        u_vec /= np.linalg.norm(u_vec)

        pos_bh_au = 0.160 * r_hat_bh
        pos_3d_au = pos_bh_au + z_au * u_vec
        pos_mas = pos_3d_au / d_kpc

        ra_m = float(pos_mas[0])
        dec_m = float(pos_mas[1])
        los_m = float(pos_mas[2])
        sky_r = math.hypot(ra_m, dec_m)
        local_pa = math.degrees(math.atan2(ra_m, dec_m)) if sky_r > 0.05 else (jet_pa_launch_deg if side > 0 else jet_pa_launch_deg + 180.0)
        pts.append({
            "ra_mas": round(ra_m, 4),
            "dec_mas": round(dec_m, 4),
            "los_mas": round(los_m, 4),
            "sky_dist_mas": round(sky_r, 4),
            "local_pa_deg": round(local_pa, 2),
        })

    # Compute effective ridge PA at VLBI scale (2.5 to 8.5 mas downstream)
    ridge_pts = [p for p in pts if 2.5 <= p["sky_dist_mas"] <= 8.5]
    mean_pa = float(np.mean([p["local_pa_deg"] for p in ridge_pts])) if ridge_pts else jet_pa_launch_deg
    return pts, round(mean_pa, 2), round(math.degrees(delta_bend_rad), 2)


def main():
    # -----------------------------------------------------------------------
    # Process 11 real VLBA epochs and subtract PM + parallax (Model 2 fit)
    # -----------------------------------------------------------------------
    t = np.array([r[1] for r in VLBA_RAW_EPOCHS])
    ra = np.array([parse_hms(r[2]) for r in VLBA_RAW_EPOCHS])
    dec = np.array([parse_dms(r[4]) for r in VLBA_RAW_EPOCHS])
    ra_err_uas = np.array([r[3] * 15.0 * np.cos(np.radians(d)) * 1e6 for r, d in zip(VLBA_RAW_EPOCHS, dec)])
    dec_err_uas = np.array([r[5] * 1e6 for r in VLBA_RAW_EPOCHS])

    t_ref = float(np.floor(t.min() + (t.max() - t.min()) / 2.0))  # MJD 56198.0
    dt_yr = (t - t_ref) / 365.25
    X, Y, Z = earth_xyz_au(t)
    ra_rad = np.radians(ra)
    dec_rad = np.radians(dec)
    f_alpha = X * np.sin(ra_rad) - Y * np.cos(ra_rad)
    f_delta = X * np.cos(ra_rad) * np.sin(dec_rad) + Y * np.sin(ra_rad) * np.sin(dec_rad) - Z * np.cos(dec_rad)

    # Published Miller-Jones et al. (2021) Model 2 / Table 1 parameters
    orb_P = 5.599829
    orb_T0_sup = 41163.029  # equiv to 41874.20 - 127*P (Brocksopp et al. 1999)
    orb_T0_peri = orb_T0_sup + 0.109 * orb_P
    orb_e = 0.0189
    orb_i_sky = 180.0 - 27.51  # 152.49 deg clockwise on sky
    orb_omega_bh = 126.6       # 306.6 - 180
    orb_omega_star = 306.6
    orb_Omega = 64.09
    d_kpc = 2.22
    a_bh_au = 0.160
    a_star_au = 0.0838
    a_bh_uas = (a_bh_au / d_kpc) * 1000.0      # 72.07 uas (paper quotes 73 ± 8 uas)
    a_star_uas = (a_star_au / d_kpc) * 1000.0  # 37.75 uas

    pm_ra_mas_yr = -3.804
    pm_dec_mas_yr = -6.283
    parallax_mas = 0.458
    jet_pa_astrom_deg = -26.0
    beta_rot = np.radians(26.0)  # matches jet_coordinates() in Cyg_X1_astrometry.ipynb

    # Model BH sky positions at the 11 VLBA epochs
    x_mod, y_mod, z_mod, _ = kepler_orbit_sky(
        t, orb_T0_peri, orb_P, orb_e, orb_i_sky, orb_omega_bh, orb_Omega, a_bh_uas
    )

    # Subtract PM + parallax to isolate orbital wobble + wind absorption residuals
    ra0_approx = ra.mean()
    dec0_approx = dec.mean()
    dra_uas = (ra - ra0_approx) * np.cos(dec_rad) * 3.6e9
    ddec_uas = (dec - dec0_approx) * 3.6e9

    orb_ra_uas = dra_uas - (pm_ra_mas_yr * 1000.0 * dt_yr + parallax_mas * 1000.0 * f_alpha)
    orb_dec_uas = ddec_uas - (pm_dec_mas_yr * 1000.0 * dt_yr + parallax_mas * 1000.0 * f_delta)

    # Center reference coordinate (alpha_0, delta_0) using inverse-variance weighted mean relative to Keplerian model
    w_ra = 1.0 / (ra_err_uas ** 2)
    w_dec = 1.0 / (dec_err_uas ** 2)
    ra_shift = float(np.sum(w_ra * (orb_ra_uas - x_mod)) / np.sum(w_ra))
    dec_shift = float(np.sum(w_dec * (orb_dec_uas - y_mod)) / np.sum(w_dec))
    orb_ra_uas -= ra_shift
    orb_dec_uas -= dec_shift

    vlba_epochs = []
    for k, r in enumerate(VLBA_RAW_EPOCHS):
        ep_id, mjd, ra_str, ras_err, dec_str, decs_err, prog, ref = r
        phase_sup = float(((mjd - orb_T0_sup) / orb_P) % 1.0)
        phase_peri = float(((mjd - orb_T0_peri) / orb_P) % 1.0)

        perp_obs = float(orb_ra_uas[k] * np.cos(beta_rot) + orb_dec_uas[k] * np.sin(beta_rot))
        para_obs = float(orb_dec_uas[k] * np.cos(beta_rot) - orb_ra_uas[k] * np.sin(beta_rot))
        perp_err = float(np.hypot(ra_err_uas[k] * np.cos(beta_rot), dec_err_uas[k] * np.sin(beta_rot)))
        para_err = float(np.hypot(ra_err_uas[k] * np.sin(beta_rot), dec_err_uas[k] * np.cos(beta_rot)))

        perp_mod = float(x_mod[k] * np.cos(beta_rot) + y_mod[k] * np.sin(beta_rot))
        para_mod = float(y_mod[k] * np.cos(beta_rot) - x_mod[k] * np.sin(beta_rot))

        vlba_epochs.append({
            "id": ep_id,
            "data_type": "observed_published",
            "date_utc": mjd_to_iso(mjd),
            "mjd": round(mjd, 5),
            "program": prog,
            "source_ref": ref,
            "ra_icrs": ra_str,
            "dec_icrs": dec_str,
            "ra_err_sec": ras_err,
            "dec_err_arcsec": decs_err,
            "ra_err_uas": round(float(ra_err_uas[k]), 2),
            "dec_err_uas": round(float(dec_err_uas[k]), 2),
            "orbital_phase": round(phase_sup, 4),
            "orbital_phase_periastron": round(phase_peri, 4),
            "orbit_offset_ra_uas": round(float(orb_ra_uas[k]), 2),
            "orbit_offset_dec_uas": round(float(orb_dec_uas[k]), 2),
            "orbit_offset_perp_jet_uas": round(perp_obs, 2),
            "orbit_offset_perp_jet_err_uas": round(perp_err, 2),
            "orbit_offset_para_jet_uas": round(para_obs, 2),
            "orbit_offset_para_jet_err_uas": round(para_err, 2),
            "model_bh_ra_uas": round(float(x_mod[k]), 2),
            "model_bh_dec_uas": round(float(y_mod[k]), 2),
            "model_bh_los_z_uas": round(float(z_mod[k]), 2),
            "model_perp_jet_uas": round(perp_mod, 2),
            "model_para_jet_uas": round(para_mod, 2),
            "wind_absorption_residual_para_uas": round(para_obs - para_mod, 2),
        })

    # -----------------------------------------------------------------------
    # Dense 72-point orbital curves for Cygnus X-1 (BH + O9.7Iab donor star)
    # -----------------------------------------------------------------------
    n_orb = 72
    phases = np.linspace(0.0, 1.0, n_orb, endpoint=False)
    t_orb = orb_T0_sup + phases * orb_P
    bh_x_uas, bh_y_uas, bh_z_uas, _ = kepler_orbit_sky(
        t_orb, orb_T0_peri, orb_P, orb_e, orb_i_sky, orb_omega_bh, orb_Omega, a_bh_uas
    )
    st_x_uas, st_y_uas, st_z_uas, theta_st = kepler_orbit_sky(
        t_orb, orb_T0_peri, orb_P, orb_e, orb_i_sky, orb_omega_star, orb_Omega, a_star_uas
    )
    # Donor radial velocity curve: K1 = 75.21 km/s, systemic gamma ~ -2.7 km/s
    K1 = 75.21
    gamma_sys = -2.70
    rv_donor = gamma_sys + K1 * (np.cos(theta_st + np.radians(orb_omega_star)) + orb_e * np.cos(np.radians(orb_omega_star)))

    orbit_curve_points = []
    for j in range(n_orb):
        bx_u, by_u, bz_u = float(bh_x_uas[j]), float(bh_y_uas[j]), float(bh_z_uas[j])
        sx_u, sy_u, sz_u = float(st_x_uas[j]), float(st_y_uas[j]), float(st_z_uas[j])
        perp_m = bx_u * math.cos(beta_rot) + by_u * math.sin(beta_rot)
        para_m = by_u * math.cos(beta_rot) - bx_u * math.sin(beta_rot)
        # Illustrative free-free wind absorption photosphere shift along jet axis:
        # peaks downstream (+NW, ~ +95 uas) near superior conjunction (phi=0) and upstream (-95 uas) near inferior conjunction (phi=0.5)
        wind_shift_para = 95.0 * math.cos(2.0 * math.pi * float(phases[j]))
        orbit_curve_points.append({
            "phase": round(float(phases[j]), 5),
            "bh_ra_uas": round(bx_u, 2),
            "bh_dec_uas": round(by_u, 2),
            "bh_los_uas": round(bz_u, 2),
            "bh_x_east_au": round(bx_u * d_kpc / 1000.0, 5),
            "bh_y_north_au": round(by_u * d_kpc / 1000.0, 5),
            "bh_z_los_au": round(bz_u * d_kpc / 1000.0, 5),
            "bh_perp_jet_uas": round(perp_m, 2),
            "bh_para_jet_uas": round(para_m, 2),
            "donor_ra_uas": round(sx_u, 2),
            "donor_dec_uas": round(sy_u, 2),
            "donor_los_uas": round(sz_u, 2),
            "donor_x_east_au": round(sx_u * d_kpc / 1000.0, 5),
            "donor_y_north_au": round(sy_u * d_kpc / 1000.0, 5),
            "donor_z_los_au": round(sz_u * d_kpc / 1000.0, 5),
            "donor_rv_kms": round(float(rv_donor[j]), 2),
            "wind_photosphere_shift_para_uas": round(wind_shift_para, 2),
        })

    # -----------------------------------------------------------------------
    # Wind-Bent Relativistic Helical Jet trajectories over 24 orbital phases
    # (Prabu et al. Dec 2025, arXiv:2512.09645v1 physical model)
    # -----------------------------------------------------------------------
    n_jet_phases = 24
    jet_phase_models = []
    delta_bend_3d_deg = None
    for idx in range(n_jet_phases):
        ph = idx / float(n_jet_phases)
        app_pts, app_pa, bend_deg = compute_helical_wind_bent_jet(ph, side=+1, n_steps=25, max_sky_mas=11.0)
        rec_pts, rec_pa, _ = compute_helical_wind_bent_jet(ph, side=-1, n_steps=25, max_sky_mas=11.0)
        delta_bend_3d_deg = bend_deg
        # Express receding PA modulo 180 relative to approaching axis (180 + PA_rec_equiv)
        rec_pa_flipped = rec_pa - 180.0 if rec_pa > 0 else rec_pa + 180.0
        jet_phase_models.append({
            "phase": round(ph, 4),
            "approaching_ridge_pa_deg": app_pa,
            "receding_ridge_pa_deg": rec_pa,
            "receding_axis_equiv_pa_deg": round(rec_pa_flipped, 2),
            "non_collinearity_angle_deg": round(app_pa - rec_pa_flipped, 2),
            "approaching_jet_mas": app_pts,
            "receding_jet_mas": rec_pts,
        })

    # -----------------------------------------------------------------------
    # V404 Cygni Triple Bonus Module (Burdge et al. 2024 Nature, arXiv:2404.03719)
    # -----------------------------------------------------------------------
    v404_ra_in = 306.0159085525
    v404_dec_in = 33.8671768648
    v404_ra_tert = 306.0159299085
    v404_dec_tert = 33.8675732739
    v404_d_ra_arcsec = (v404_ra_tert - v404_ra_in) * math.cos(math.radians(v404_dec_in)) * 3600.0
    v404_d_dec_arcsec = (v404_dec_tert - v404_dec_in) * 3600.0
    v404_sep_arcsec = math.hypot(v404_d_ra_arcsec, v404_d_dec_arcsec)
    v404_pa_deg = math.degrees(math.atan2(v404_d_ra_arcsec, v404_d_dec_arcsec))
    v404_d_kpc = 2.39
    v404_proj_sep_au = v404_sep_arcsec * v404_d_kpc * 1000.0  # 3414 AU (~3500 AU quoted in Burdge et al. 2024)

    # Inner binary orbit (V404 Cyg A = 9.0 M_sun BH, B = 0.7 M_sun K0-K3 III/IV giant)
    v404_m_bh = 9.0
    v404_m_2 = 0.7
    v404_m_3 = 1.2
    v404_P_in_days = 6.47129
    v404_a_in_au = ((v404_m_bh + v404_m_2) * (v404_P_in_days / 365.25) ** 2) ** (1.0 / 3.0)  # 0.1449 AU (~0.14 AU)
    v404_a_bh_au = v404_a_in_au * (v404_m_2 / (v404_m_bh + v404_m_2))
    v404_a_2_au = v404_a_in_au * (v404_m_bh / (v404_m_bh + v404_m_2))
    v404_inc_in_deg = 67.0  # Khargharia et al. 2010

    v404_inner_curve = []
    for j in range(64):
        ph = j / 64.0
        ang = 2.0 * math.pi * ph
        # Inclined circular orbit (i = 67 deg)
        inc_r = math.radians(v404_inc_in_deg)
        bh_x = -v404_a_bh_au * math.cos(ang)
        bh_y = -v404_a_bh_au * math.sin(ang) * math.cos(inc_r)
        bh_z = -v404_a_bh_au * math.sin(ang) * math.sin(inc_r)
        s2_x = v404_a_2_au * math.cos(ang)
        s2_y = v404_a_2_au * math.sin(ang) * math.cos(inc_r)
        s2_z = v404_a_2_au * math.sin(ang) * math.sin(inc_r)
        v404_inner_curve.append({
            "phase": round(ph, 5),
            "bh_x_au": round(bh_x, 5),
            "bh_y_au": round(bh_y, 5),
            "bh_z_au": round(bh_z, 5),
            "donor_x_au": round(s2_x, 5),
            "donor_y_au": round(s2_y, 5),
            "donor_z_au": round(s2_z, 5),
        })

    # Outer tertiary illustrative bound orbit (semi-major axis a_out = 3760 AU -> P_out = 70,000 yr)
    v404_a_out_au = (70000.0 ** 2 * (v404_m_bh + v404_m_2 + v404_m_3)) ** (1.0 / 3.0)  # 3766 AU
    v404_v_out_kms = 29.7847 * math.sqrt((v404_m_bh + v404_m_2 + v404_m_3) / v404_a_out_au)  # 1.60 km/s
    v404_outer_curve = []
    # Orient illustrative outer ellipse (e=0.25, i=40 deg) so phase=0 matches observed sky offset (+0.064" E, +1.427" N)
    pa_out_r = math.radians(v404_pa_deg)
    for j in range(72):
        ph = j / 72.0
        ang = 2.0 * math.pi * ph
        # In-plane tilted ellipse passing through observed sky position (v404_d_ra_arcsec, v404_d_dec_arcsec) at ang=0
        r_par = v404_proj_sep_au * math.cos(ang)
        r_perp = v404_proj_sep_au * 0.78 * math.sin(ang)
        x_east_au = r_par * math.sin(pa_out_r) + r_perp * math.cos(pa_out_r)
        y_north_au = r_par * math.cos(pa_out_r) - r_perp * math.sin(pa_out_r)
        z_los_au = v404_proj_sep_au * 0.62 * math.sin(ang)
        v404_outer_curve.append({
            "phase": round(ph, 5),
            "tertiary_x_east_au": round(x_east_au, 1),
            "tertiary_y_north_au": round(y_north_au, 1),
            "tertiary_z_los_au": round(z_los_au, 1),
            "tertiary_ra_arcsec": round(x_east_au / (v404_d_kpc * 1000.0), 4),
            "tertiary_dec_arcsec": round(y_north_au / (v404_d_kpc * 1000.0), 4),
        })

    dataset = {
        "metadata": {
            "id": "cygnus-x1",
            "name": "Cygnus X-1 (HDE 226868 / V1357 Cyg)",
            "subtitle": "21.2 M_sun Spinning Black Hole + O9.7 Iab Supergiant & Wind-Bent Relativistic Jet",
            "bonus_system": "V404 Cygni — First Confirmed Black Hole Hierarchical Triple",
            "constellation": "Cygnus",
            "sky_coordinates_icrs": {
                "ra_hms": "19h 58m 21.67s",
                "dec_dms": "+35° 12' 05.7\"",
                "ra_deg": 299.590295,
                "dec_deg": 35.201583,
                "astrometric_reference_mjd": t_ref,
            },
            "schema_version": "1.0",
            "data_provenance": {
                "observed_published": [
                    "11 VLBA 8.4 GHz radio-core astrometric epochs (A–K, 2009–2016) from Reid et al. (2011) and Miller-Jones et al. (2021) Table S1 / GitHub repo bersavosh/CygX-1_JMJ2020",
                    "Physical binary parameters (Table 1) and 1D perpendicular-to-jet astrometric fit (Table S3) from Miller-Jones et al. (2021, Science 371, 1046)",
                    "Instantaneous jet power, launch speed, conical index, and spin-orbit misalignment constraints from Prabu et al. (Dec 2025, arXiv:2512.09645v1)",
                    "V404 Cygni + tertiary Gaia DR3 astrometry (Extended Data Table 1), spectroscopy, SED, and triple constraints from Burdge et al. (2024, Nature 635, 316)",
                ],
                "model_derived": [
                    "72-point 3D & sky-plane Keplerian orbit curves for Cygnus X-1 BH and O9.7 Iab donor star",
                    "24-phase 3D & sky-plane wind-bent helical relativistic jet spine curves integrated from the Prabu et al. (2025) / Bosch-Ramon & Barkov (2016) wind-jet momentum balance model",
                    "64-point inner binary orbit and 72-point illustrative outer hierarchical orbit for V404 Cygni triple",
                ],
            },
        },
        "cygnus_x1": {
            "system_parameters": {
                "bh_mass_msun": {"value": 21.2, "err_plus": 2.2, "err_minus": 2.2, "ci_68": [18.9, 23.4], "mode": 21.4, "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_name": "HDE 226868",
                "donor_spectral_type": "O9.7 Iab",
                "donor_mass_msun": {"value": 40.6, "err_plus": 7.7, "err_minus": 7.1, "ci_68": [33.5, 48.3], "mode": 39.8, "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_radius_rsun": {"value": 22.3, "err_plus": 1.8, "err_minus": 1.7, "ci_68": [20.6, 24.1], "au": 0.1037, "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_roche_filling_factor": {"value": 0.960, "err_plus": 0.028, "err_minus": 0.030, "ci_68": [0.930, 0.988], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_teff_k": {"value": 31138, "err_plus": 702, "err_minus": 740, "ci_68": [30398, 31840], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_log_luminosity_lsun": {"value": 5.625, "err_plus": 0.073, "err_minus": 0.078, "ci_68": [5.547, 5.698], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_log_g_cgs": {"value": 3.348, "err_plus": 0.012, "err_minus": 0.013, "ci_68": [3.335, 3.360], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_rv_semiamplitude_kms": {"value": 75.21, "err_plus": 0.42, "err_minus": 0.41, "ci_68": [74.80, 75.63], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_rotation_to_orbit_ratio": {"value": 1.05, "err_plus": 0.11, "err_minus": 0.10, "ci_68": [0.95, 1.16], "source": "Miller-Jones et al. 2021 Table 1"},
                "donor_wind_mass_loss_msun_yr": {"value": 2.57e-6, "err": 0.05e-6, "source": "Gies et al. 2003 / Prabu et al. 2025"},
                "donor_wind_terminal_vel_kms": {"value": 1850, "model_prior_range": [1600, 2400], "model1_upper_limit": 1870, "model2_upper_limit": 1980, "source": "Prabu et al. 2025"},
                "bh_spin_a_star": {"lower_limit_aligned": 0.9985, "value_15deg_misaligned": 0.9696, "source": "Miller-Jones et al. 2021 (continuum fitting)"},
                "bh_schwarzschild_radius_km": 62.61,
                "bh_kerr_horizon_radius_km": 33.0,
                "parallax_mas": {"value": 0.458, "err": 0.035, "published_rounded": "0.46 ± 0.04", "gaia_dr2_zp_corrected": "0.47 ± 0.04", "source": "Miller-Jones et al. 2021 Model 2 (1D perp-to-jet)"},
                "distance_kpc": {"value": 2.22, "err_plus": 0.18, "err_minus": 0.17, "source": "Miller-Jones et al. 2021"},
                "distance_ly": {"value": 7240, "err_plus": 590, "err_minus": 550, "source": "Derived from 2.22 +0.18/-0.17 kpc"},
                "proper_motion_ra_mas_yr": {"value": -3.804, "err": 0.005, "source": "Miller-Jones et al. 2021 Model 2"},
                "proper_motion_dec_mas_yr": {"value": -6.283, "err": 0.017, "source": "Miller-Jones et al. 2021 Model 2"},
                "peculiar_velocity_cygob3_kms": {"value": 9.0, "err": 2.0, "source": "Mirabel & Rodrigues 2003"},
                "system_age_myr": {"value": 5.0, "err": 1.5, "source": "Cygnus OB3 association"},
            },
            "orbital_elements": {
                "period_days": 5.599829,
                "t0_superior_conjunction_mjd": 41874.20,
                "t0_superior_conjunction_notebook_mjd": 41163.029,
                "t0_periastron_mjd": round(41874.20 + 0.109 * 5.599829, 5),
                "periastron_phase_offset_from_sup_conj": 0.109,
                "eccentricity": {"value": 0.0189, "err_plus": 0.0028, "err_minus": 0.0026, "ci_68": [0.0163, 0.0217]},
                "inclination_deg": {"value": 27.51, "err_plus": 0.77, "err_minus": 0.57, "ci_68": [26.94, 28.28]},
                "inclination_sky_clockwise_deg": 152.49,
                "sky_orbit_sense": "clockwise",
                "omega_donor_deg": {"value": 306.6, "err_plus": 6.5, "err_minus": 6.3, "ci_68": [300.3, 313.1]},
                "omega_bh_deg": {"value": 126.6, "vlba_fit": 124.8, "vlba_err": 5.2},
                "longitude_ascending_node_deg": {"value": 64.09, "err": 1.00},
                "semi_major_axis_total_au": {"value": 0.244, "err_plus": 0.012, "err_minus": 0.013, "ci_68": [0.231, 0.256], "rsun": 52.4},
                "semi_major_axis_donor_au": {"value": 0.0838, "err_plus": 0.0018, "err_minus": 0.0022, "ci_68": [0.0816, 0.0856]},
                "semi_major_axis_bh_au": {"value": 0.160, "err_plus": 0.013, "err_minus": 0.013, "ci_68": [0.147, 0.173]},
                "angular_separation_total_mas": round(0.244 / d_kpc, 4),
                "angular_semi_major_axis_bh_optical_uas": {"value": 73.0, "err": 8.0, "exact_from_median": round(a_bh_uas, 2)},
                "angular_semi_major_axis_bh_vlba_uas": {"value": 58.0, "err": 20.0},
                "angular_semi_major_axis_donor_uas": round(a_star_uas, 2),
                "orbital_velocity_bh_kms": round(2.0 * math.pi * a_bh_au * 1.495978707e8 / (orb_P * 86400.0), 1),
                "orbital_velocity_donor_kms": round(2.0 * math.pi * a_star_au * 1.495978707e8 / (orb_P * 86400.0), 1),
            },
            "vlba_astrometry_epochs": vlba_epochs,
            "orbit_curves": {
                "data_type": "model_derived",
                "phase_convention": "phase 0.0 = superior conjunction of black hole (BH behind O-star); phase 0.5 = inferior conjunction (BH in front of O-star); clockwise on sky (+RA East left, +Dec North up)",
                "points": orbit_curve_points,
            },
            "relativistic_jet": {
                "summary": "Two-sided mildly relativistic steady hard-state jet bent away from HDE 226868 by its O-star stellar wind, forming a phase-modulated helical outflow over the 5.6-day binary orbit.",
                "vlbi_baseline_years": 18,
                "campaign_2016": {
                    "vlba_8_4ghz_epochs": 6,
                    "evn_5ghz_epochs": 3,
                    "total_full_orbit_images": 9,
                    "orbital_phase_coverage": [0.09, 0.98],
                    "dates_utc": "2016-05-29 to 2016-06-03",
                    "program_codes": ["VLBA BM429B-G", "EVN RT013", "VLA 15B-236"],
                },
                "observed_properties": {
                    "mean_approaching_pa_deg": -25.0,
                    "historical_pa_range_deg": [-26.0, -22.0],
                    "receding_jet_detected": True,
                    "brightness_ratio_approaching_to_receding": [1.5, 5.5],
                    "intrinsic_spectral_index_alpha": {"value": 0.055, "err": 0.016, "note": "VLA 5.25/7.45 GHz near inferior conjunction (2016 Jun 1)"},
                    "brightness_ratio_beta_68ci": [0.27, 0.46],
                    "radio_timing_beta_68ci": [0.42, 0.64],
                    "bending_phase_lag_orbits": 0.25,
                    "bending_signature": "Approaching (NW) and receding (SE) jets are non-co-linear and bend in opposite directions (both deflected away from the O-star), ruling out simple jet precession.",
                },
                "physical_models_prabu2025": {
                    "model_1_aligned_conical": {
                        "log10_L_jet_erg_s": {"value": 36.94, "err_plus": 0.22, "err_minus": 0.49},
                        "beta_launch": {"value": 0.47, "err_plus": 0.06, "err_minus": 0.05},
                        "half_opening_angle_deg": {"value": 0.8, "err": 0.5},
                        "launch_pa_deg": {"value": -25.0, "err": 0.1},
                        "wind_vel_upper_limit_kms": 1870,
                    },
                    "model_2_misaligned_conical": {
                        "log10_L_jet_erg_s": {"value": 37.28, "err_plus": 0.13, "err_minus": 0.23},
                        "beta_launch": {"value": 0.68, "err_plus": 0.07, "err_minus": 0.11},
                        "half_opening_angle_deg": {"value": 1.8, "err": 0.7},
                        "misalignment_deg": {"value": 5.2, "err_plus": 1.0, "err_minus": 1.1},
                        "misalignment_az_phase": {"value": 0.34, "err_plus": 0.03, "err_minus": 0.02},
                        "launch_pa_deg": {"value": -27.8, "err_plus": 0.5, "err_minus": 0.4},
                        "wind_vel_upper_limit_kms": 1980,
                    },
                    "model_3_preferred_misaligned_nonconical": {
                        "log10_L_jet_erg_s": {"value": 37.3, "err_plus": 0.1, "err_minus": 0.2},
                        "L_jet_erg_s_median": 2.0e37,
                        "conical_index_epsilon": {"value": 1.02, "err_plus": 0.08, "err_minus": 0.08},
                        "misalignment_3sigma_upper_limit_deg": 8.2,
                        "calorimetric_nebula_L_jet_erg_s": [4.0e36, 1.4e37],
                        "critical_recollimation_power_erg_s": [2.5e37, 5.9e37],
                        "lifetime_kinetic_feedback_erg": "~few x 1e50 (comparable to a supernova)",
                    },
                },
                "wind_bent_phase_trajectories": {
                    "data_type": "model_derived",
                    "asymptotic_3d_bend_angle_deg": delta_bend_3d_deg,
                    "note": "Computed from Prabu et al. (2025) / Bosch-Ramon & Barkov (2016) wind-jet momentum-flux balance (L_jet=2e37 erg/s, beta=0.68, phi_1/2=1.8 deg, theta_mis=5.2 deg, Mdot_w=2.57e-6 M_sun/yr, v_w=1850 km/s) including relativistic propagation delay.",
                    "phases": jet_phase_models,
                },
            },
        },
        "v404_cygni_triple": {
            "name": "V404 Cygni (GS 2023+338) Hierarchical Black Hole Triple",
            "significance": "First confirmed black hole triple system — wide evolved tertiary at >=3,500 AU proves the ~9 M_sun black hole formed with a sub-5 km/s natal kick (direct collapse / near-complete implosion) 3–5 Gyr ago.",
            "distance_kpc": {"value": 2.39, "err": 0.14, "vlbi_parallax_mas": 0.418, "vlbi_parallax_err_mas": 0.024, "source": "Miller-Jones et al. 2009 (adopted as 2.39 ± 0.15 kpc in Burdge et al. 2024)"},
            "distance_ly": {"value": 7800, "err": 460},
            "system_age_gyr": [3.0, 5.0],
            "natal_kick_constraints": {
                "upper_limit_kms": 5.0,
                "wide_secondary_zlk_upper_limit_kms": 3.0,
                "tight_secondary_ejected_mass_limit_msun": 1.0,
                "chance_alignment_probability": 1.0e-7,
            },
            "gaia_dr3_astrometry": {
                "data_type": "observed_published",
                "source": "Burdge et al. 2024 Extended Data Table 1 (Gaia DR3, epoch 2016)",
                "inner_binary": {
                    "ra_deg": v404_ra_in,
                    "dec_deg": v404_dec_in,
                    "parallax_mas": {"value": 0.3024, "err": 0.0783},
                    "pm_ra_mas_yr": {"value": -5.1775, "err": 0.0785},
                    "pm_dec_mas_yr": {"value": -7.7776, "err": 0.0922},
                    "systemic_rv_kms": {"value": -2.0, "err": 0.4, "source": "Casares et al. 2019"},
                },
                "tertiary": {
                    "ra_deg": v404_ra_tert,
                    "dec_deg": v404_dec_tert,
                    "parallax_mas": {"value": 0.1423, "err": 0.1161},
                    "pm_ra_mas_yr": {"value": -5.1500, "err": 0.1564},
                    "pm_dec_mas_yr": {"value": -7.7647, "err": 0.1316},
                    "gaia_g_mag": 17.9,
                    "rv_xshooter_kms": {"value": -4.5, "stat_err": 2.5, "sys_err": 1.0},
                    "rv_gmos_kms": {"value": -4.1, "err": 1.9},
                },
                "sky_offset_tertiary_from_inner": {
                    "delta_ra_cosdec_arcsec": round(v404_d_ra_arcsec, 4),
                    "delta_dec_arcsec": round(v404_d_dec_arcsec, 4),
                    "angular_separation_arcsec": round(v404_sep_arcsec, 3),
                    "published_separation_arcsec": 1.43,
                    "position_angle_deg_e_of_n": round(v404_pa_deg, 2),
                },
            },
            "inner_binary": {
                "bh_mass_msun": {"value": 9.0, "err_plus": 0.2, "err_minus": 0.6, "source": "Khargharia et al. 2010"},
                "donor_spectral_type": "K0–K3 III/IV (evolved stripped subgiant/giant)",
                "donor_mass_msun": 0.7,
                "donor_radius_rsun": 6.0,
                "mass_function_msun": {"value": 6.08, "err": 0.04, "source": "Casares & Charles 1994"},
                "period_days": 6.47129,
                "inclination_deg": {"value": 67.0, "literature_range": [56.0, 67.0]},
                "eccentricity": 0.0,
                "semi_major_axis_au": {"published_rounded": 0.14, "keplerian_exact": round(v404_a_in_au, 4)},
                "bh_semi_major_axis_au": round(v404_a_bh_au, 5),
                "donor_semi_major_axis_au": round(v404_a_2_au, 5),
                "note_jets": "Showed rapidly precessing (minute-scale Lense-Thirring) relativistic jets during June 2015 outburst (Miller-Jones et al. 2019); spin-orbit misalignment likely arose via von Zeipel-Lidov-Kozai cycles rather than a natal kick.",
                "orbit_curve": {
                    "data_type": "model_derived",
                    "points": v404_inner_curve,
                },
            },
            "outer_tertiary": {
                "mass_msun": {"value": 1.2, "isochrone_range": [1.2, 1.3]},
                "radius_rsun": {"value": 1.882, "err": 0.047, "evolution_state": "Evolved subgiant (~2x ZAMS radius)"},
                "teff_k": {"value": 6080, "err": 86},
                "log_g_cgs": 3.95,
                "metallicity_fe_h": {"value": -0.21, "err": 0.28},
                "projected_separation_au": {"minimum_published": 3500, "exact_at_2_39kpc": round(v404_proj_sep_au, 0)},
                "estimated_period_yr": 70000,
                "keplerian_period_at_3500au_yr": round(math.sqrt(3500.0 ** 3 / (v404_m_bh + v404_m_2 + v404_m_3)), 0),
                "typical_orbital_velocity_kms": round(v404_v_out_kms, 2),
                "illustrative_outer_orbit_curve": {
                    "data_type": "model_derived",
                    "caveat": "Illustrative bound orbit passing through the observed instantaneous sky offset (1.43\" at PA +2.6 deg); true 3D inclination, eccentricity, and line-of-sight separation are unconstrained over human timescales because P_out ~ 70,000 yr.",
                    "points": v404_outer_curve,
                },
            },
            "scale_hierarchy": {
                "inner_binary_separation_au": 0.14,
                "outer_tertiary_min_separation_au": 3500,
                "outer_to_inner_separation_ratio": 25000,
                "outer_to_pluto_orbit_ratio": 90,
                "outer_to_inner_period_ratio": round(70000.0 * 365.25 / 6.47129, 0),
            },
        },
        "scientific_caveats": [
            "Cygnus X-1 VLBA astrometry tracks the 8.4 GHz radio photosphere of the relativistic jet (located ~0.5–5 mas downstream of the black hole), NOT the event horizon directly. Free-free absorption in HDE 226868's ionized stellar wind shifts this photosphere downstream along the jet axis near superior conjunction (phase ~0) and upstream near inferior conjunction (phase ~0.5); Miller-Jones et al. (2021) isolated the true parallax (0.46 ± 0.04 mas) and orbital wobble (58 ± 20 uas) by fitting 1D motion perpendicular to the jet axis.",
            "Cygnus X-1's sky-plane orbital semi-major axis is only ~0.072 mas (total separation ~0.110 mas), roughly 100x smaller than the resolved ~10–15 mas VLBA radio jet; any combined view of the binary orbit and the resolved jet must clearly state scale magnification.",
            "Cygnus X-1's extreme spin (a* > 0.9985) from continuum fitting assumes alignment of the BH spin axis with the orbital axis and relies on disk-atmosphere modeling; Prabu et al. (Dec 2025) conservatively cap jet-orbit misalignment at <8.2 deg (3-sigma), favoring small misalignment (5.2 +1.0/-1.1 deg) and ruling out earlier 18–30 deg misalignment claims from IXPE X-ray polarization or radio phase lags.",
            "The 24-phase wind-bent helical jet trajectories in this dataset are physics-based numerical integrations (`model_derived`) parameterized by Prabu et al. (Dec 2025) Model 2/3 posteriors, whereas the 11 VLBA core astrometric epochs A–K are exact published measurements (`observed_published`).",
            "For V404 Cygni, only the instantaneous projected sky separation (1.43\" => >=3,500 AU), matching Gaia DR3 proper motions, and matching X-shooter/GMOS radial velocities are observed; with an outer orbital period of ~70,000 years, no outer orbital curvature has been measured yet, so the plotted outer ellipse is illustrative (`model_derived`).",
        ],
        "sources": [
            {
                "id": "miller-jones-2021",
                "citation": "Miller-Jones, J. C. A. et al. (2021), 'Cygnus X-1 contains a 21-solar mass black hole — implications for massive star winds', Science 371, 1046–1049",
                "arxiv": "2102.09091",
                "doi": "10.1126/science.abb3363",
                "data_repo": "https://github.com/bersavosh/CygX-1_JMJ2020",
            },
            {
                "id": "prabu-2025",
                "citation": "Prabu, S., Miller-Jones, J. C. A., Bahramian, A. et al. (Dec 2025), 'A jet bent by a stellar wind in the black hole X-ray binary Cygnus X-1', arXiv:2512.09645 (in review at Nature Astronomy)",
                "arxiv": "2512.09645",
                "doi": "10.48550/arXiv.2512.09645",
            },
            {
                "id": "reid-2011",
                "citation": "Reid, M. J. et al. (2011), 'The Trigonometric Parallax of Cygnus X-1', ApJ 742, 83",
                "doi": "10.1088/0004-637X/742/2/83",
            },
            {
                "id": "burdge-2024",
                "citation": "Burdge, K. B., El-Badry, K., Kara, E. et al. (2024), 'The black hole low mass X-ray binary V404 Cygni is part of a wide hierarchical triple, and formed without a kick', Nature 635, 316–320",
                "arxiv": "2404.03719",
                "doi": "10.1038/s41586-024-08120-6",
            },
            {
                "id": "miller-jones-2009",
                "citation": "Miller-Jones, J. C. A. et al. (2009), 'The First Accurate Parallax Distance to a Black Hole', ApJ 706, L230 (V404 Cygni VLBI distance 2.39 ± 0.14 kpc)",
                "doi": "10.1088/0004-637X/706/2/L230",
            },
            {
                "id": "khargharia-2010",
                "citation": "Khargharia, J., Froning, C. S. & Robinson, E. L. (2010), 'Near-Infrared Spectroscopy of Low-Mass X-Ray Binaries: Accretion Disk Contamination and Compact Object Mass Determination in V404 Cyg and Cen X-4', ApJ 716, 1105",
                "doi": "10.1088/0004-637X/716/2/1105",
            },
        ],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    # Sanity verification printout
    app_pas = [p["approaching_ridge_pa_deg"] for p in jet_phase_models]
    rec_pas = [p["receding_axis_equiv_pa_deg"] for p in jet_phase_models]
    non_col = [p["non_collinearity_angle_deg"] for p in jet_phase_models]
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    print(f"VLBA real epochs: {len(vlba_epochs)} (A-E Reid2011, F-K Miller-Jones2021)")
    print(f"Jet 3D asymptotic bend: {delta_bend_3d_deg:.2f} deg")
    print(f"Jet approaching PA range: {min(app_pas):.2f} to {max(app_pas):.2f} deg")
    print(f"Jet receding (flipped) PA range: {min(rec_pas):.2f} to {max(rec_pas):.2f} deg")
    print(f"Jet non-collinearity swing: {min(non_col):.2f} to {max(non_col):.2f} deg")
    print(f"V404 Cygni Gaia offset: dRA={v404_d_ra_arcsec:+.4f}\", dDec={v404_d_dec_arcsec:+.4f}\", sep={v404_sep_arcsec:.3f}\" (PA={v404_pa_deg:.2f} deg), proj={v404_proj_sep_au:.0f} AU")


if __name__ == "__main__":
    main()
