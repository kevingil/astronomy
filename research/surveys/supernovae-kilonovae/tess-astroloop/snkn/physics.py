"""Physical transient light-curve models (Villar+2017 KNe, SNe, FBOTs, SBOs, flares) and TESS ePSF injection.

Supports both nuclear (r = 0") and off-nuclear (r up to 74"+) stationary transient injections,
plus realistic moving-asteroid PSF tracks for impostor rejection benchmarking.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as nd_shift

# Physical constants (CGS)
C_CGS = 2.99792458e10
M_SUN_CGS = 1.98847e33
H_CGS = 6.62607015e-27
K_B_CGS = 1.380649e-16
SIGMA_SB_CGS = 5.670374419e-5
DAY_SEC = 86400.0
MPC_CM = 3.085677581e24

# TESS bandpass (600-1000 nm, effective wavelength ~786.5 nm)
TESS_LAMBDA_CM = np.linspace(6000e-8, 10000e-8, 25)
_lam_nm = TESS_LAMBDA_CM * 1e7
TESS_TRANS = np.clip((_lam_nm - 580.0) / 50.0, 0.0, 1.0) * np.clip(
    (1020.0 - _lam_nm) / 50.0, 0.0, 1.0
)
TESS_TRANS /= np.trapezoid(TESS_TRANS, TESS_LAMBDA_CM)


def mag_to_flux_eps(mag: float | np.ndarray, zp: float = 20.44) -> np.ndarray:
    """Convert TESS magnitude to electrons/sec using standard FFI zeropoint."""
    return np.asarray(10.0 ** (-0.4 * (np.asarray(mag, dtype=np.float64) - zp)))


def flux_eps_to_mag(flux_eps: float | np.ndarray, zp: float = 20.44) -> np.ndarray:
    """Convert positive TESS flux (e-/s) to apparent TESS magnitude."""
    f = np.maximum(np.asarray(flux_eps, dtype=np.float64), 1e-9)
    return zp - 2.5 * np.log10(f)


def _villar17_component_L_T_R(
    t_days: np.ndarray,
    m_ej_msun: float,
    v_ej_c: float,
    kappa: float,
    t_floor: float = 2500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-component Villar et al. (2017, arXiv:1710.11576) r-process kilonova model."""
    t = np.asarray(t_days, dtype=np.float64)
    L = np.zeros_like(t)
    T = np.full_like(t, t_floor)
    R = np.zeros_like(t)

    pos = t > 0.01
    if not np.any(pos):
        return L, T, R

    t_max = float(np.max(t[pos]))
    n_grid = max(400, int(t_max * 40))
    tg = np.linspace(0.01, max(t_max, 0.05), n_grid)
    tg_s = tg * DAY_SEC

    m_ej = m_ej_msun * M_SUN_CGS
    v_ej = v_ej_c * C_CGS
    beta = 13.7
    t_d = np.sqrt(2.0 * kappa * m_ej / (beta * v_ej * C_CGS))

    # Korobkin+2012 r-process heating rate
    eps0 = 4.0e18
    t0 = 1.3
    sigma = 0.11
    alpha = 1.3
    q_dot = eps0 * (0.5 - (1.0 / np.pi) * np.arctan((tg_s - t0) / sigma)) ** alpha

    # Barnes+2016 thermalization efficiency
    a_th, b_th, d_th = 0.36, 0.56, 0.74
    bt = b_th * (tg**d_th)
    eps_th = np.clip(
        a_th * (np.exp(-a_th * tg) + np.log1p(2.0 * bt) / np.maximum(2.0 * bt, 1e-6)),
        0.05,
        1.0,
    )
    L_in = m_ej * q_dot * eps_th

    # Numerically stable incremental Arnett integral
    x = tg_s / t_d
    L_bol = np.zeros_like(tg)
    for k in range(1, len(tg)):
        dx2 = x[k] ** 2 - x[k - 1] ** 2
        decay = np.exp(-min(dx2, 700.0))
        du = x[k] - x[k - 1]
        L_bol[k] = L_bol[k - 1] * decay + 0.5 * (2.0 * x[k - 1] * L_in[k - 1] * decay + 2.0 * x[k] * L_in[k]) * du

    R_ph = v_ej * tg_s
    T_eff = (L_bol / np.maximum(4.0 * np.pi * SIGMA_SB_CGS * R_ph**2, 1e-30)) ** 0.25
    below = T_eff < t_floor
    T_ph = np.where(below, t_floor, T_eff)
    R_ph = np.where(below, np.sqrt(L_bol / (4.0 * np.pi * SIGMA_SB_CGS * t_floor**4)), R_ph)

    L[pos] = np.interp(t[pos], tg, L_bol)
    T[pos] = np.interp(t[pos], tg, T_ph)
    R[pos] = np.interp(t[pos], tg, R_ph)
    return L, T, R


def _blackbody_tess_flux(R_cm: np.ndarray, T_K: np.ndarray, dist_mpc: float) -> np.ndarray:
    """Observed AB flux density (erg/s/cm^2/Hz) in the TESS band."""
    d_cm = dist_mpc * MPC_CM
    lam = TESS_LAMBDA_CM[None, :]
    T = np.maximum(T_K[:, None], 300.0)
    expo = np.clip((H_CGS * C_CGS) / (lam * K_B_CGS * T), 1e-4, 500.0)
    B_lam = (2.0 * H_CGS * C_CGS**2 / lam**5) / np.expm1(expo)
    F_lam = np.pi * B_lam * ((R_cm[:, None] / d_cm) ** 2)
    num = np.trapezoid(F_lam * TESS_TRANS[None, :] * lam, TESS_LAMBDA_CM, axis=1)
    den = np.trapezoid((C_CGS / TESS_LAMBDA_CM) * TESS_TRANS, TESS_LAMBDA_CM)
    return np.maximum(num / den, 0.0)


def villar17_kilonova_mag(
    t_days: np.ndarray,
    dist_mpc: float = 40.0,
    variant: str = "gw170817",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """TESS-band apparent magnitude light curve of a Villar+2017 kilonova."""
    if rng is None:
        rng = np.random.default_rng(0)

    if variant == "gw170817":
        comps = [
            (0.020, 0.27, 0.5, 4000.0),
            (0.047, 0.15, 3.0, 2500.0),
            (0.011, 0.14, 10.0, 1500.0),
        ]
    elif variant == "blue":
        comps = [
            (0.030, 0.28, 0.5, 4200.0),
            (0.020, 0.16, 2.0, 2800.0),
        ]
    elif variant == "red":
        comps = [
            (0.008, 0.22, 1.0, 3500.0),
            (0.055, 0.13, 8.0, 1800.0),
        ]
    else:
        m_b = float(rng.uniform(0.005, 0.04))
        v_b = float(rng.uniform(0.18, 0.30))
        m_r = float(rng.uniform(0.015, 0.07))
        v_r = float(rng.uniform(0.10, 0.20))
        k_r = float(10.0 ** rng.uniform(0.3, 1.0))
        comps = [(m_b, v_b, 0.5, 3800.0), (m_r, v_r, k_r, 2000.0)]

    f_nu_tot = np.zeros_like(np.asarray(t_days, dtype=np.float64))
    for m_ej, v_ej, kap, t_fl in comps:
        _, T_k, R_cm = _villar17_component_L_T_R(t_days, m_ej, v_ej, kap, t_floor=t_fl)
        f_nu_tot += _blackbody_tess_flux(R_cm, T_k, dist_mpc)

    with np.errstate(divide="ignore"):
        mag = np.where(f_nu_tot > 1e-40, -2.5 * np.log10(np.maximum(f_nu_tot, 1e-40)) - 48.60, 40.0)
    return mag


def generate_kn_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    variant: str = "gw170817",
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Generate a Villar+2017 kilonova flux curve (e-/s) scaled to peak_mag."""
    dt = np.asarray(time, dtype=np.float64) - t0
    mag = villar17_kilonova_mag(dt, dist_mpc=40.0, variant=variant, rng=rng)
    raw_f = mag_to_flux_eps(mag, zp=zp)
    raw_f = np.where(dt > 0.0, raw_f, 0.0)
    pk = float(np.max(raw_f)) if np.max(raw_f) > 0 else 1.0
    target_pk = float(mag_to_flux_eps(peak_mag, zp=zp))
    flux = raw_f * (target_pk / pk)
    t_peak = float(time[int(np.argmax(flux))]) if np.max(flux) > 0 else t0 + 1.0
    return flux, t_peak


def generate_sn_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    subtype: str = "sn_ia",
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Generate realistic SN Ia, SN II, FBOT, or SBO flux light curve in TESS band."""
    if rng is None:
        rng = np.random.default_rng(0)
    dt = np.asarray(time, dtype=np.float64) - t0
    f = np.zeros_like(dt)
    pos = dt > 0.0
    if not np.any(pos):
        return f, t0 + 5.0

    tp = dt[pos]
    if subtype == "sn_ia":
        t_rise = float(rng.uniform(14.0, 20.0))
        t_fall = float(rng.uniform(20.0, 32.0))
        dt_post = np.maximum(tp - t_rise, 0.0)
        shape = np.where(tp <= t_rise, (tp / t_rise) ** 2.0, np.exp(-((dt_post / t_fall) ** 1.35)))
    elif subtype == "sn_ii":
        t_rise = float(rng.uniform(5.0, 12.0))
        t_plat = float(rng.uniform(40.0, 80.0))
        dt_post = np.maximum(tp - t_rise, 0.0)
        shape = np.where(tp <= t_rise, (tp / t_rise) ** 1.6, np.exp(-dt_post / t_plat))
    elif subtype == "fbot":
        t_rise = float(rng.uniform(1.5, 4.0))
        t_fall = float(rng.uniform(3.5, 8.0))
        dt_post = np.maximum(tp - t_rise, 0.0)
        shape = np.where(tp <= t_rise, (tp / t_rise) ** 1.7, np.exp(-((dt_post / t_fall) ** 1.15)))
    else:  # sbo (shock breakout cooling)
        t_rise = float(rng.uniform(0.15, 0.5))
        t_fall = float(rng.uniform(0.8, 2.5))
        shape = (1.0 - np.exp(-tp / t_rise)) * np.exp(-tp / t_fall)

    f[pos] = shape
    pk = float(np.max(f)) if np.max(f) > 0 else 1.0
    target_pk = float(mag_to_flux_eps(peak_mag, zp=zp))
    f *= target_pk / pk
    t_peak = float(time[int(np.argmax(f))])
    return f, t_peak


def generate_flare_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Generate a fast M-dwarf stellar flare (Davenport+2014 style: minutes rise, 0.5-3h decay)."""
    if rng is None:
        rng = np.random.default_rng(0)
    dt = np.asarray(time, dtype=np.float64) - t0
    tau_r = float(rng.uniform(0.005, 0.02))
    tau_d = float(rng.uniform(0.02, 0.14))
    dt_pos = np.maximum(dt, 0.0)
    f = np.where(dt > 0.0, (1.0 - np.exp(-np.minimum(dt_pos / tau_r, 50.0))) * np.exp(-np.minimum(dt_pos / tau_d, 50.0)), 0.0)
    pk = float(np.max(f)) if np.max(f) > 0 else 1.0
    f *= float(mag_to_flux_eps(peak_mag, zp=zp)) / pk
    return f, float(time[int(np.argmax(f))]) if np.max(f) > 0 else t0


def make_tess_epsf(
    shape: tuple[int, int],
    cx: float,
    cy: float,
    sigma: float = 0.85,
    oversample: int = 3,
) -> np.ndarray:
    """Pixel-integrated circular + wing TESS effective PSF normalized to unit sum."""
    H, W = shape
    offs = (np.arange(oversample) + 0.5) / oversample - 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.zeros((H, W), dtype=np.float64)
    s2_core = 2.0 * (sigma**2)
    s2_wing = 2.0 * ((2.1 * sigma) ** 2)
    for oy in offs:
        dy2 = (yy + oy - cy) ** 2
        for ox in offs:
            r2 = dy2 + (xx + ox - cx) ** 2
            img += 0.88 * np.exp(-r2 / s2_core) + 0.12 * np.exp(-r2 / s2_wing)
    img /= max(float(np.sum(img)), 1e-12)
    return img.astype(np.float32)


def estimate_local_psf_sigma(flux_med: np.ndarray, default: float = 0.85) -> float:
    """Estimate local TESS PSF sigma from brightest compact star in median image."""
    H, W = flux_med.shape
    if H < 7 or W < 7:
        return default
    bg = float(np.nanmedian(flux_med))
    sub = np.nan_to_num(flux_med - bg, nan=0.0)
    inner = sub[2:-2, 2:-2]
    if inner.size == 0 or np.max(inner) <= 20.0:
        return default
    iy, ix = np.unravel_index(int(np.argmax(inner)), inner.shape)
    cy, cx = iy + 2, ix + 2
    patch = np.maximum(sub[cy - 2 : cy + 3, cx - 2 : cx + 3], 0.0)
    tot = float(np.sum(patch))
    if tot <= 1e-6:
        return default
    yy, xx = np.mgrid[-2:3, -2:3]
    mx = float(np.sum(patch * xx) / tot)
    my = float(np.sum(patch * yy) / tot)
    var = float(np.sum(patch * ((xx - mx) ** 2 + (yy - my) ** 2)) / tot)
    sig = float(np.sqrt(max(var / 2.0, 0.25)))
    return float(np.clip(sig, 0.65, 1.25))


def inject_stationary_transient(
    flux: np.ndarray,
    time: np.ndarray,
    lc_flux: np.ndarray,
    cx: float,
    cy: float,
    psf_sigma: float = 0.85,
    add_poisson: bool = True,
    cadence_sec: float = 1800.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Inject a stationary point-source transient at (cx, cy) into a (T, H, W) cube."""
    out = np.array(flux, dtype=np.float32, copy=True)
    T, H, W = out.shape
    psf = make_tess_epsf((H, W), cx, cy, sigma=psf_sigma)
    signal = lc_flux[:, None, None].astype(np.float32) * psf[None, :, :]
    if add_poisson and rng is not None:
        # Shot noise in e-/s for exposure duration cadence_sec
        t_exp = max(cadence_sec * 0.8, 100.0)
        std = np.sqrt(np.maximum(signal, 0.0) / t_exp).astype(np.float32)
        signal = signal + rng.normal(0.0, 1.0, size=signal.shape).astype(np.float32) * std
    out += signal
    return out


def inject_moving_asteroid(
    flux: np.ndarray,
    time: np.ndarray,
    t_cross: float,
    cx: float,
    cy: float,
    peak_mag: float,
    speed_px_per_day: float = 2.0,
    angle_rad: float = 0.7,
    psf_sigma: float = 0.85,
    zp: float = 20.44,
) -> np.ndarray:
    """Inject a realistic moving main-belt / NEO asteroid crossing (cx, cy) at t_cross."""
    out = np.array(flux, dtype=np.float32, copy=True)
    T, H, W = out.shape
    amp = float(mag_to_flux_eps(peak_mag, zp=zp))
    vx = speed_px_per_day * np.cos(angle_rad)
    vy = speed_px_per_day * np.sin(angle_rad)
    dt = time - t_cross
    xs = cx + vx * dt
    ys = cy + vy * dt
    in_bounds = (xs >= -2.5) & (xs <= W + 1.5) & (ys >= -2.5) & (ys <= H + 1.5)
    for i in np.where(in_bounds)[0]:
        psf = make_tess_epsf((H, W), float(xs[i]), float(ys[i]), sigma=psf_sigma, oversample=2)
        out[i] += amp * psf
    return out
