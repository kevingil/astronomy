"""Physical transient light-curve models (Villar+2017 KNe, SNe, impostors) and ePSF injection."""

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

# TESS bandpass approximation (600-1000 nm, effective wavelength ~786.5 nm)
TESS_LAMBDA_CM = np.linspace(6000e-8, 10000e-8, 25)
# Smooth trapezoid approximating TESS transmission curve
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
    """Single-component Villar et al. (2017, arXiv:1710.11576) r-process kilonova model.

    Computes bolometric luminosity L(t), photospheric temperature T(t), and radius R(t)
    using the semi-analytic Arnett integral with Korobkin+2012 r-process heating and
    Barnes+2016 thermalization efficiency.
    """
    t = np.asarray(t_days, dtype=np.float64)
    L = np.zeros_like(t)
    T = np.full_like(t, t_floor)
    R = np.zeros_like(t)

    pos = t > 0.01
    if not np.any(pos):
        return L, T, R

    # Build fine uniform grid in days from 0.01 to max(t) for accurate Arnett integral
    t_max = float(np.max(t[pos]))
    n_grid = max(400, int(t_max * 40))
    tg = np.linspace(0.01, max(t_max, 0.05), n_grid)
    tg_s = tg * DAY_SEC

    m_ej = m_ej_msun * M_SUN_CGS
    v_ej = v_ej_c * C_CGS
    beta = 13.7  # density profile constant (Villar+2017)

    # Diffusion timescale (seconds)
    t_d = np.sqrt(2.0 * kappa * m_ej / (beta * v_ej * C_CGS))

    # Korobkin+2012 r-process heating rate (erg/s/g)
    eps0 = 4.0e18
    t0 = 1.3  # s
    sigma = 0.11  # s
    alpha = 1.3
    q_dot = eps0 * (0.5 - (1.0 / np.pi) * np.arctan((tg_s - t0) / sigma)) ** alpha

    # Barnes+2016 approximate thermalization efficiency
    a_th, b_th, d_th = 0.36, 0.56, 0.74
    bt = b_th * (tg ** d_th)
    eps_th = a_th * (np.exp(-a_th * tg) + np.log1p(2.0 * bt) / np.maximum(2.0 * bt, 1e-6))
    eps_th = np.clip(eps_th, 0.05, 1.0)

    L_in = m_ej * q_dot * eps_th  # erg/s

    # Arnett integral: L_bol(t) = exp(-x^2) * int_0^x 2*u*exp(u^2)*L_in(u*t_d) du
    x = tg_s / t_d
    # Numerically stable log-space / incremental integration to avoid exp(x^2) overflow
    L_bol = np.zeros_like(tg)
    # Use exact recurrence on grid: y_{k+1} = y_k * exp(-(x_{k+1}^2 - x_k^2)) + trapezoid step
    for k in range(1, len(tg)):
        dx2 = x[k] ** 2 - x[k - 1] ** 2
        decay = np.exp(-min(dx2, 700.0))
        # Midpoint approximation of int_{x_{k-1}}^{x_k} 2 u exp(u^2 - x_k^2) L_in du
        du = x[k] - x[k - 1]
        term_prev = 2.0 * x[k - 1] * L_in[k - 1] * decay
        term_curr = 2.0 * x[k] * L_in[k]
        L_bol[k] = L_bol[k - 1] * decay + 0.5 * (term_prev + term_curr) * du

    R_ph = v_ej * tg_s
    T_eff = (L_bol / np.maximum(4.0 * np.pi * SIGMA_SB_CGS * R_ph**2, 1e-30)) ** 0.25
    # Photosphere recedes once temperature hits floor T_floor
    below = T_eff < t_floor
    T_ph = np.where(below, t_floor, T_eff)
    R_ph = np.where(
        below,
        np.sqrt(L_bol / (4.0 * np.pi * SIGMA_SB_CGS * t_floor**4)),
        R_ph,
    )

    L[pos] = np.interp(t[pos], tg, L_bol)
    T[pos] = np.interp(t[pos], tg, T_ph)
    R[pos] = np.interp(t[pos], tg, R_ph)
    return L, T, R


def _blackbody_tess_flux(R_cm: np.ndarray, T_K: np.ndarray, dist_mpc: float) -> np.ndarray:
    """Compute observed AB flux density (erg/s/cm^2/Hz) in the TESS band."""
    d_cm = dist_mpc * MPC_CM
    # B_lambda(T) = 2 h c^2 / lambda^5 / (exp(h c / (lambda k T)) - 1)
    lam = TESS_LAMBDA_CM[None, :]  # (1, L)
    T = np.maximum(T_K[:, None], 300.0)  # (N, 1)
    expo = np.clip((H_CGS * C_CGS) / (lam * K_B_CGS * T), 1e-4, 500.0)
    B_lam = (2.0 * H_CGS * C_CGS**2 / lam**5) / np.expm1(expo)  # erg/s/cm^2/cm/sr
    # Observed F_lambda = pi * B_lambda * (R / d)^2
    F_lam = np.pi * B_lam * ((R_cm[:, None] / d_cm) ** 2)
    # Convert to AB flux density F_nu using photon-weighted TESS bandpass
    # <F_nu> = int F_lam * T(lam) * lam dlam / int (c/lam) * T(lam) dlam
    num = np.trapezoid(F_lam * TESS_TRANS[None, :] * lam, TESS_LAMBDA_CM, axis=1)
    den = np.trapezoid((C_CGS / TESS_LAMBDA_CM) * TESS_TRANS, TESS_LAMBDA_CM)
    return np.maximum(num / den, 0.0)


def villar17_kilonova_mag(
    t_days: np.ndarray,
    dist_mpc: float = 40.0,
    variant: str = "gw170817",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate TESS-band apparent magnitude light curve of a Villar+2017 kilonova.

    Variants:
      - "gw170817": Fiducial 3-component (blue + purple + red) fit to AT 2017gfo.
      - "blue": Lanthanide-poor fast blue-dominated KN (rise ~0.3d, fade ~3d).
      - "red": Lanthanide-rich red KN (slower peak ~1.5-2.5d, longer red tail ~8d).
      - "random": Randomized physical parameters spanning BNS/NSBH model grid.
    """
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
            (0.025, 0.28, 0.5, 4200.0),
            (0.015, 0.18, 2.0, 2800.0),
        ]
    elif variant == "red":
        comps = [
            (0.005, 0.22, 1.5, 3200.0),
            (0.045, 0.13, 10.0, 1500.0),
        ]
    else:  # random
        m_blue = float(10 ** rng.uniform(-2.6, -1.5))
        v_blue = float(rng.uniform(0.18, 0.32))
        m_red = float(10 ** rng.uniform(-2.2, -1.2))
        v_red = float(rng.uniform(0.10, 0.22))
        kap_red = float(10 ** rng.uniform(0.4, 1.15))
        comps = [
            (m_blue, v_blue, 0.5, float(rng.uniform(3200, 4500))),
            (m_red, v_red, kap_red, float(rng.uniform(1400, 2600))),
        ]

    f_nu_tot = np.zeros_like(np.asarray(t_days, dtype=np.float64))
    for m_ej, v_ej, kap, t_fl in comps:
        _, T, R = _villar17_component_L_T_R(t_days, m_ej, v_ej, kap, t_floor=t_fl)
        f_nu_tot += _blackbody_tess_flux(R, T, dist_mpc)

    # AB magnitude: m_AB = -2.5 log10(F_nu) - 48.60
    mag = np.full_like(f_nu_tot, 99.0)
    ok = f_nu_tot > 1e-40
    mag[ok] = -2.5 * np.log10(f_nu_tot[ok]) - 48.60
    return mag


def generate_kn_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    variant: str = "random",
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return TESS flux (e-/s) vs time for a kilonova scaled to exact peak_mag."""
    dt = np.asarray(time, dtype=np.float64) - t0
    # Evaluate on dense phase grid to normalize exact peak reliably even across downlink gaps
    phase_dense = np.linspace(0.02, 20.0, 400)
    m_dense = villar17_kilonova_mag(phase_dense, dist_mpc=40.0, variant=variant, rng=rng)
    m_min = float(np.min(m_dense))

    # Re-evaluate using deterministic curve interpolated from dense grid
    flux = np.zeros_like(dt)
    active = (dt > 0.0) & (dt <= 20.0)
    if np.any(active):
        m_interp = np.interp(dt[active], phase_dense, m_dense)
        m_scaled = m_interp - m_min + peak_mag
        flux[active] = mag_to_flux_eps(m_scaled, zp=zp)
    return flux


def generate_sn_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    subtype: str = "random",
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return TESS flux (e-/s) vs time for diverse supernova & FBOT light curves.

    Subtypes:
      - "ia": Fireball t^2 rise (~14-18d) + smooth post-peak decline
      - "iip": Fast shock-cooling rise (2-5d) + long plateau
      - "fast_fbot": Fast transient / Ca-rich gap transient (rise 2-4d, fade 5-12d)
      - "sbo_iib": Double-peaked shock breakout (1-2d peak) + Ni-56 rise
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if subtype == "random":
        subtype = str(rng.choice(["ia", "iip", "fast_fbot", "sbo_iib"], p=[0.35, 0.30, 0.25, 0.10]))

    dt = np.asarray(time, dtype=np.float64) - t0
    norm_flux = np.zeros_like(dt)
    pos = dt > 0.0
    if not np.any(pos):
        return norm_flux

    x = dt[pos]
    if subtype == "ia":
        t_peak = float(rng.uniform(12.0, 18.0))
        alpha = float(rng.uniform(1.8, 2.3))
        tau_fall = float(rng.uniform(18.0, 28.0))
        # Smooth fireball rise + exponential fall (Villar/Bazin-like)
        y = ((x / t_peak) ** alpha) / (1.0 + (x / t_peak) ** (alpha + 1.2))
        y *= np.exp(-np.maximum(x - t_peak, 0.0) / tau_fall)
        # Normalize to peak of analytic shape
        grid = np.linspace(0.05, 40.0, 500)
        yg = ((grid / t_peak) ** alpha) / (1.0 + (grid / t_peak) ** (alpha + 1.2)) * np.exp(
            -np.maximum(grid - t_peak, 0.0) / tau_fall
        )
        y /= max(float(np.max(yg)), 1e-12)
    elif subtype == "iip":
        t_rise = float(rng.uniform(2.0, 6.0))
        y = 1.0 - np.exp(-((x / t_rise) ** 1.5))
        # Slight plateau decline
        y *= np.exp(-np.maximum(x - t_rise, 0.0) / 80.0)
        y /= max(float(np.max(y)), 1e-12) if len(y) else 1.0
        # Ensure exact peak = 1.0 over [0, 30]d
        grid = np.linspace(0.05, 30.0, 400)
        yg = (1.0 - np.exp(-((grid / t_rise) ** 1.5))) * np.exp(-np.maximum(grid - t_rise, 0.0) / 80.0)
        y = ((1.0 - np.exp(-((x / t_rise) ** 1.5))) * np.exp(-np.maximum(x - t_rise, 0.0) / 80.0)) / max(
            float(np.max(yg)), 1e-12
        )
    elif subtype == "fast_fbot":
        t_rise = float(rng.uniform(1.0, 3.5))
        t_fall = float(rng.uniform(4.0, 11.0))
        grid = np.linspace(0.05, 35.0, 500)
        yg = (1.0 - np.exp(-((grid / t_rise) ** 1.8))) * np.exp(-grid / t_fall)
        y = ((1.0 - np.exp(-((x / t_rise) ** 1.8))) * np.exp(-x / t_fall)) / max(float(np.max(yg)), 1e-12)
    else:  # sbo_iib
        # Shock breakout cooling peak (0.5-1.5d) + main Ni-56 peak (12-16d)
        t_sbo = float(rng.uniform(0.4, 1.2))
        amp_sbo = float(rng.uniform(0.45, 0.85))
        t_main = float(rng.uniform(11.0, 16.0))
        grid = np.linspace(0.05, 35.0, 500)
        def _shape(u):
            sbo = amp_sbo * (u / t_sbo) * np.exp(1.0 - u / t_sbo)
            main = ((u / t_main) ** 2.0) * np.exp(2.0 * (1.0 - u / t_main))
            return sbo + main
        y = _shape(x) / max(float(np.max(_shape(grid))), 1e-12)

    peak_flux = float(mag_to_flux_eps(peak_mag, zp=zp))
    norm_flux[pos] = peak_flux * y
    return norm_flux


def generate_flare_flux_curve(
    time: np.ndarray,
    t0: float,
    peak_mag: float,
    zp: float = 20.44,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Fast M-dwarf stellar flare (Davenport 2014-like: minutes rise, 0.03-0.25d decay)."""
    if rng is None:
        rng = np.random.default_rng(0)
    dt = np.asarray(time, dtype=np.float64) - t0
    tau_rise = float(rng.uniform(0.005, 0.03))
    tau_decay = float(rng.uniform(0.03, 0.25))
    flux = np.zeros_like(dt)
    pos = dt > 0.0
    if np.any(pos):
        x = dt[pos]
        y = (1.0 - np.exp(-x / tau_rise)) * np.exp(-x / tau_decay)
        grid = np.linspace(0.001, 2.0, 1000)
        yg = (1.0 - np.exp(-grid / tau_rise)) * np.exp(-grid / tau_decay)
        y /= max(float(np.max(yg)), 1e-12)
        flux[pos] = float(mag_to_flux_eps(peak_mag, zp=zp)) * y
    return flux


def make_tess_epsf(
    shape: tuple[int, int],
    x0: float,
    y0: float,
    sigma: float = 0.72,
    beta: float = 3.2,
    oversample: int = 5,
) -> np.ndarray:
    """Pixel-integrated 2D Moffat ePSF approximating TESS FFI PSF (FWHM ~1.7 pix).

    Normalized so sum(psf) == 1.0 over the stamp.
    """
    H, W = shape
    # Oversampled sub-pixel grid
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # Broadcast (H, W, oversample, oversample)
    dx = (xx[:, :, None, None] + sub[None, None, None, :]) - x0
    dy = (yy[:, :, None, None] + sub[None, None, :, None]) - y0
    r2 = dx**2 + dy**2
    # Moffat core radius alpha linked to FWHM ~ 2.355 * sigma
    fwhm = 2.355 * sigma
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    psf_hi = (1.0 + r2 / (alpha**2)) ** (-beta)
    psf = psf_hi.mean(axis=(2, 3))
    total = float(np.sum(psf))
    if total > 0:
        psf /= total
    return psf.astype(np.float32)


def estimate_local_psf_sigma(flux_cube: np.ndarray, quality: np.ndarray) -> float:
    """Estimate empirical PSF width (sigma in pixels) from brightest isolated star in stamp."""
    good = (quality == 0) & np.all(np.isfinite(flux_cube), axis=(1, 2))
    if np.sum(good) < 10:
        return 0.72
    med = np.nanmedian(flux_cube[good], axis=0)
    bg = np.nanpercentile(med, 20)
    img = med - bg
    H, W = img.shape
    # Look for a strong local peak away from edges (margin 3 px)
    interior = img[3 : H - 3, 3 : W - 3]
    if interior.size == 0 or np.nanmax(interior) < 50.0:
        return 0.72
    py, px = np.unravel_index(int(np.nanargmax(interior)), interior.shape)
    py += 3
    px += 3
    patch = np.maximum(img[py - 2 : py + 3, px - 2 : px + 3], 0.0)
    s = float(np.sum(patch))
    if s <= 0:
        return 0.72
    yy, xx = np.mgrid[-2:3, -2:3]
    cx = float(np.sum(xx * patch) / s)
    cy = float(np.sum(yy * patch) / s)
    var = float(np.sum(((xx - cx) ** 2 + (yy - cy) ** 2) * patch) / (2.0 * s))
    sigma = float(np.clip(np.sqrt(max(var, 0.25)), 0.55, 1.05))
    return sigma


def inject_stationary_transient(
    flux_cube: np.ndarray,
    flux_err: np.ndarray,
    time: np.ndarray,
    quality: np.ndarray,
    flux_lc_eps: np.ndarray,
    x0: float,
    y0: float,
    cadence_sec: float = 1800.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a stationary point-source transient into a real TESS pixel cube.

    Includes local ePSF width, Poisson photon shot noise, and updated flux_err.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    T, H, W = flux_cube.shape
    sigma_psf = estimate_local_psf_sigma(flux_cube, quality)
    psf = make_tess_epsf((H, W), x0, y0, sigma=sigma_psf)

    # Expected signal per frame in e-/s
    sig_cube = flux_lc_eps[:, None, None].astype(np.float64) * psf[None, :, :]
    # Add Poisson shot noise on the injected photons (counts = rate * cadence_sec)
    exp_counts = np.maximum(sig_cube * cadence_sec, 0.0)
    noisy_counts = rng.poisson(exp_counts).astype(np.float64)
    noisy_rate = noisy_counts / cadence_sec

    out_flux = flux_cube.astype(np.float32) + noisy_rate.astype(np.float32)
    out_err = np.sqrt(
        np.maximum(flux_err.astype(np.float64), 0.0) ** 2 + np.maximum(sig_cube, 0.0) / cadence_sec
    ).astype(np.float32)
    return out_flux, out_err


def inject_moving_asteroid(
    flux_cube: np.ndarray,
    flux_err: np.ndarray,
    time: np.ndarray,
    quality: np.ndarray,
    t_cross: float,
    mag: float,
    x_cross: float,
    y_cross: float,
    vx_pix_per_day: float,
    vy_pix_per_day: float,
    zp: float = 20.44,
    cadence_sec: float = 1800.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a moving asteroid crossing (x_cross, y_cross) at t_cross into a real TESS cube."""
    if rng is None:
        rng = np.random.default_rng(0)
    T, H, W = flux_cube.shape
    sigma_psf = estimate_local_psf_sigma(flux_cube, quality)
    rate_tot = float(mag_to_flux_eps(mag, zp=zp))

    dt = np.asarray(time, dtype=np.float64) - t_cross
    xs = x_cross + vx_pix_per_day * dt
    ys = y_cross + vy_pix_per_day * dt

    sig_cube = np.zeros((T, H, W), dtype=np.float64)
    inside = (xs >= -2.0) & (xs <= W + 1.0) & (ys >= -2.0) & (ys <= H + 1.0)
    idx_in = np.where(inside)[0]
    if len(idx_in) > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        beta = 3.2
        fwhm = 2.355 * sigma_psf
        alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
        dx = xx[None, :, :] - xs[idx_in, None, None]
        dy = yy[None, :, :] - ys[idx_in, None, None]
        psf = (1.0 + (dx**2 + dy**2) / (alpha**2)) ** (-beta)
        norm = np.sum(psf, axis=(1, 2), keepdims=True)
        psf = psf / np.maximum(norm, 1e-12)
        sig_cube[idx_in] = rate_tot * psf

    exp_counts = np.maximum(sig_cube * cadence_sec, 0.0)
    noisy_rate = rng.poisson(exp_counts).astype(np.float64) / cadence_sec
    out_flux = flux_cube.astype(np.float32) + noisy_rate.astype(np.float32)
    out_err = np.sqrt(
        np.maximum(flux_err.astype(np.float64), 0.0) ** 2 + np.maximum(sig_cube, 0.0) / cadence_sec
    ).astype(np.float32)
    return out_flux, out_err
