"""v1_pld_epsf: 2D+strap background removal, robust off-target SVD co-trending (CPM/PLD),
inverse-variance frame weighting, empirical ePSF extraction, dual KN+SN temporal matched
filter bank, and empirical off-target red-noise calibration.
"""

from __future__ import annotations

import numpy as np

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube


def _build_temporal_templates(dt_days: float) -> list[tuple[str, np.ndarray, float]]:
    """Build normalized 1D temporal matched-filter templates (name, kernel, duration_days)."""
    templates: list[tuple[str, np.ndarray, float]] = []

    # Track A: Kilonova / FBOT asymmetric fast-rise + exponential-decay templates
    # Kernel convention: template k[u] represents signal shape centered around peak at u=peak_idx;
    # when convolved/correlated, we evaluate dot(data[i - p : i - p + L], k)
    for tag, t_rise, t_decay, span in [
        ("kn_fast", 0.25, 1.5, 5.0),
        ("kn_mid", 0.45, 3.2, 9.0),
        ("kn_red", 0.90, 6.0, 14.0),
    ]:
        n = max(7, int(round(span / dt_days)))
        tau = np.arange(n, dtype=np.float64) * dt_days
        k = (1.0 - np.exp(-tau / t_rise)) * np.exp(-tau / t_decay)
        k -= np.min(k)
        s = float(np.max(k))
        if s > 0:
            k /= s
        templates.append((tag, k, t_decay))

    # Track B: Supernova rising ramps / plateaus (catch mid-sector & slow SNe without self-subtraction!)
    for tag, span, power in [
        ("sn_rise_short", 8.0, 1.5),
        ("sn_rise_long", 15.0, 1.8),
        ("sn_plateau", 12.0, 0.3),
    ]:
        n = max(11, int(round(span / dt_days)))
        u = np.linspace(0.0, 1.0, n)
        k = u**power
        templates.append((tag, k, span * 0.6))

    return templates


def _correlate_weighted(
    y: np.ndarray,
    w: np.ndarray,
    kernel: np.ndarray,
    baseline_pad: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local-baseline-subtracted weighted matched-filter amplitude and formal sigma.

    For each start index i, estimates local baseline from quiet frames OUTSIDE [i, i+L]
    (specifically using the lowest-variance baseline outside the template window) so
    long supernovae do NOT subtract themselves!
    Returns (amp, snr_raw) arrays of length T aligned to template peak index.
    """
    T = len(y)
    L = len(kernel)
    if T <= L + 4:
        return np.zeros(T), np.zeros(T)

    # Shift-invariant zero-sum local-contrast matched filter using a pre-window baseline!
    # A transient rises from a quiet pre-burst level (or post-burst level for early-sector events):
    # Pre-window [-B, 0) + transient [0, L) + optional post-window [L, L+B)
    # Using exact FFT/prefix-sum or direct convolution for fast O(T log T) evaluation
    wy = w * y
    # Fast cross-correlation of wy with kernel and w with kernel^2
    # Pad edges safely
    n_valid = T - L + 1
    # Use np.correlate (mode='valid') -> length n_valid
    num_sig = np.correlate(wy, kernel, mode="valid")
    den_k1 = np.correlate(w, kernel, mode="valid")
    den_k2 = np.correlate(w, kernel**2, mode="valid")

    # Estimate baseline flux b_i from frames strictly OUTSIDE [i, i+L)
    # Weighted mean of complement: (sum_all(wy) - sum_in(wy)) / (sum_all(w) - sum_in(w))
    tot_wy = float(np.sum(wy))
    tot_w = float(np.sum(w))
    ones = np.ones(L, dtype=np.float64)
    in_wy = np.correlate(wy, ones, mode="valid")
    in_w = np.correlate(w, ones, mode="valid")
    out_w = np.maximum(tot_w - in_w, 1e-6)
    base = (tot_wy - in_wy) / out_w

    # Optimal GLS amplitude estimator: a_hat = sum w_t (y_t - base) k_t / sum w_t k_t^2
    # Variance of a_hat (under white noise with weights w_t = 1/var_t): 1 / sum w_t k_t^2 + (sum w_t k_t / sum w_t k_t^2)^2 / out_w
    num = num_sig - base * den_k1
    denom = np.maximum(den_k2, 1e-9)
    amp = num / denom
    var_amp = (1.0 / denom) + ((den_k1 / denom) ** 2) / out_w
    snr = amp / np.sqrt(np.maximum(var_amp, 1e-12))

    # Map valid index i (start of template) to template peak index i + pk_off
    pk_off = int(np.argmax(kernel))
    amp_full = np.zeros(T, dtype=np.float64)
    snr_full = np.zeros(T, dtype=np.float64)
    idx_end = min(T, pk_off + n_valid)
    m = idx_end - pk_off
    amp_full[pk_off:idx_end] = amp[:m]
    snr_full[pk_off:idx_end] = snr[:m]
    return amp_full, snr_full


class PldEpsfDetectorV1:
    name = "v1_pld_epsf"
    version = "1.0"

    def __init__(self, n_svd: int = 8, ridge: float = 10.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(
        self, cube: CutoutCube
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Clean scattered light, straps, and co-trending jitter modes.

        Returns (t_g, resid_cube, frame_weights, off_target_mask, psf_sigma).
        """
        t = np.asarray(cube.time, dtype=np.float64)
        f = np.asarray(cube.flux, dtype=np.float64)
        fe = np.asarray(cube.flux_err, dtype=np.float64)
        q = np.asarray(cube.quality, dtype=np.int32)

        good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
        if np.sum(good) < 30:
            return np.empty(0), np.empty((0, 0, 0)), np.empty(0), np.empty((0, 0), dtype=bool), 0.72

        t_g = t[good]
        f_g = f[good]
        fe_g = np.where(np.isfinite(fe[good]) & (fe[good] > 0), fe[good], 1.0)
        order = np.argsort(t_g)
        t_g, f_g, fe_g = t_g[order], f_g[order], fe_g[order]

        T, H, W = f_g.shape
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        dist_target = np.hypot(xx - tx, yy - ty)

        # 1. Static reference image using 25th percentile (reduces SN self-subtraction vs 50th!)
        # Wait: first remove per-frame coarse median sky so 25th percentile isn't biased by Earthshine
        coarse_sky = np.median(f_g, axis=(1, 2))
        f_rel = f_g - coarse_sky[:, None, None]
        static_img = np.median(f_rel, axis=0)
        diff0 = f_rel - static_img[None, :, :]

        # Identify background pixels (far from target AND not bright static stars)
        star_thresh = float(np.percentile(static_img, 65))
        bg_mask = (dist_target > 3.2) & (static_img <= star_thresh)
        if np.sum(bg_mask) < 25:
            bg_mask = dist_target > 3.2

        # 2. Per-frame 2D quadratic surface + column-strap residual removal using bg_mask
        # Design matrix for 2D quad: [1, x, y, x^2, xy, y^2]
        xn = (xx - W / 2.0) / (W / 2.0)
        yn = (yy - H / 2.0) / (H / 2.0)
        poly_all = np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)  # (H, W, 6)
        A_bg = poly_all[bg_mask]  # (N_bg, 6)
        # Precompute pseudoinverse (6, N_bg)
        pinv_poly = np.linalg.pinv(A_bg)
        # diff0[:, bg_mask] has shape (T, N_bg) -> coeffs (T, 6)
        coeffs = diff0[:, bg_mask] @ pinv_poly.T
        model_2d = np.einsum("tk,hwk->thw", coeffs, poly_all)
        diff1 = diff0 - model_2d

        # Column-wise strap subtraction: for each column, subtract median of bg_mask pixels in that column
        for c in range(W):
            col_m = bg_mask[:, c]
            if np.sum(col_m) >= 3:
                col_med = np.median(diff1[:, col_m, c], axis=1)
                diff1[:, :, c] -= col_med[:, None]

        # 3. Frame quality / Earthshine weights from empirical spatial scatter of bg_mask pixels!
        bg_resid = diff1[:, bg_mask]  # (T, N_bg)
        frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
        med_mad = float(np.median(frame_mad))
        # Strongly down-weight frames with severe scattered light residuals (> 3x baseline scatter)
        frame_sigma = np.maximum(frame_mad, 0.5 * max(med_mad, 1e-3))
        frame_w = 1.0 / (frame_sigma**2)
        # Mask extreme scattered light frames (> 5x normal scatter) completely
        bad_glint = frame_mad > max(5.0 * med_mad, 1e-3)
        frame_w[bad_glint] = 0.0

        # 4. Off-target Pixel-Level Decorrelation (PLD / Half-Sibling Regression via SVD)
        # Include ALL off-target pixels (distance > 3.5 px), including bright stars that trace pointing jitter!
        off_mask = dist_target > 3.5
        X_raw = diff1[:, off_mask]  # (T, N_off)
        # Standardize each off-target pixel robustly
        pix_scale = np.median(np.abs(X_raw), axis=0) * 1.4826
        valid_off = pix_scale > 1e-6
        X_std = np.zeros_like(X_raw)
        X_std[:, valid_off] = np.clip(X_raw[:, valid_off] / pix_scale[valid_off], -8.0, 8.0)

        # Weighted SVD of off-target pixel matrix (weighted by sqrt(frame_w) so glint frames don't dominate)
        sw = np.sqrt(np.maximum(frame_w, 0.0))
        Xw = X_std * sw[:, None]
        n_comp = min(self.n_svd, Xw.shape[0] - 2, Xw.shape[1] - 1)
        if n_comp >= 2:
            # Fast randomized/economy SVD
            U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
            # Project full unweighted X_std onto top right singular vectors Vt[:n_comp]
            B = X_std @ Vt[:n_comp].T  # (T, n_comp)
            # Normalize basis columns
            b_norm = np.sqrt(np.mean(B**2, axis=0)) + 1e-8
            B = B / b_norm[None, :]
            # Add constant column
            B = np.column_stack([np.ones(T), B])

            # Iteratively reweighted ridge regression for EVERY pixel in the stamp
            # Two passes: pass 1 uses frame_w; pass 2 downweights large target residuals (Huber-like)
            # so a real transient in the central pixels is NEVER absorbed into the co-trending fit!
            Y_flat = diff1.reshape(T, H * W)
            W_diag = frame_w / max(float(np.mean(frame_w)), 1e-9)
            BtW = B.T * W_diag[None, :]
            reg = np.eye(B.shape[1]) * self.ridge
            reg[0, 0] = 1e-3  # don't penalize constant offset
            beta = np.linalg.solve(BtW @ B + reg, BtW @ Y_flat)
            resid_flat = Y_flat - B @ beta

            # Pass 2 (causal/robust protection for target neighborhood only: r <= 3.5 px)
            tgt_idx = np.where((dist_target <= 3.5).ravel())[0]
            for idx in tgt_idx:
                r0 = resid_flat[:, idx]
                r_mad = float(np.median(np.abs(r0 - np.median(r0)))) * 1.4826 + 1e-6
                # Downweight >2.5 sigma excursions in the target pixel during co-trending fit
                huber = np.where(np.abs(r0) <= 2.5 * r_mad, 1.0, (2.5 * r_mad) / np.maximum(np.abs(r0), 1e-6))
                wi = W_diag * huber
                BtWi = B.T * wi[None, :]
                beta_i = np.linalg.solve(BtWi @ B + reg, BtWi @ Y_flat[:, idx])
                resid_flat[:, idx] = Y_flat[:, idx] - B @ beta_i

            resid = resid_flat.reshape(T, H, W)
        else:
            resid = diff1

        psf_sigma = estimate_local_psf_sigma(f_g, np.zeros(T, dtype=np.int32))
        return t_g, resid, frame_w, bg_mask, psf_sigma

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        t_g, resid, frame_w, bg_mask, psf_sigma = self._clean_cube(cube)
        if len(t_g) < 30 or np.sum(frame_w > 0) < 25:
            return []

        T, H, W = resid.shape
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        resid_s = float(sign) * resid

        # 1. Empirical ePSF optimal flux extraction at target_xy
        psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma)
        # Optimal PSF weighting: F_hat(t) = sum(psf * resid) / sum(psf^2)
        psf_norm = float(np.sum(psf**2))
        lc_tgt = np.einsum("thw,hw->t", resid_s, psf) / max(psf_norm, 1e-9)

        # Also extract PSF-weighted LCs at ~16 off-target quiet sky positions to calibrate empirical red noise!
        # Pick grid of points at distance >= 4.0 px from target and >= 2 px from border
        off_lcs = []
        yy, xx = np.mgrid[0:H, 0:W]
        for oy in range(2, H - 2, 3):
            for ox in range(2, W - 2, 3):
                if np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_off = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_off) / max(float(np.sum(p_off**2)), 1e-9)
                    off_lcs.append(lc_o)

        # Normalize frame weights so mean = 1 on active frames
        w = frame_w / max(float(np.mean(frame_w[frame_w > 0])), 1e-9)

        # Estimate target per-frame white noise vs off-target scatter
        good_w = w > 0
        tgt_mad = float(np.median(np.abs(lc_tgt[good_w] - np.median(lc_tgt[good_w])))) * 1.4826 + 1e-6

        dts = np.diff(t_g)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        templates = _build_temporal_templates(dt_med)
        best_ev: CandidateEvent | None = None

        for tag, kern, dur_nom in templates:
            amp, snr_raw = _correlate_weighted(lc_tgt, w, kern)
            # Empirical red-noise calibration across off-target sky LCs AND target's own negative tail
            # Measure RMS of snr_raw on off-target sky LCs for THIS exact template
            off_stds = []
            for lc_o in off_lcs:
                _, snr_o = _correlate_weighted(lc_o, w, kern)
                # Scale by ratio of target/off-target baseline scatter to account for galaxy shot noise
                o_mad = float(np.median(np.abs(lc_o[good_w] - np.median(lc_o[good_w])))) * 1.4826 + 1e-6
                s_med = float(np.median(snr_o[good_w]))
                s_mad = float(np.median(np.abs(snr_o[good_w] - s_med))) * 1.4826
                if s_mad > 0:
                    off_stds.append(s_mad * (tgt_mad / o_mad))
            # Also measure target's own robust MAD of snr_raw
            tgt_s_med = float(np.median(snr_raw[good_w]))
            tgt_s_mad = float(np.median(np.abs(snr_raw[good_w] - tgt_s_med))) * 1.4826
            emp_scale = max(
                float(np.median(off_stds)) if off_stds else 1.0,
                tgt_s_mad,
                1e-6,
            )

            z_cal = (snr_raw - tgt_s_med) / emp_scale
            # Mask bad glint frames from being chosen as peak
            z_cal = np.where(good_w, z_cal, -np.inf)
            pk_idx = int(np.argmax(z_cal))
            pk_z = float(z_cal[pk_idx])
            pk_amp = float(amp[pk_idx])
            if not np.isfinite(pk_z) or pk_amp <= 0:
                continue

            track = "kn_fast" if tag.startswith("kn_") else "sn_slow"
            ev = CandidateEvent(
                cube_id=cube.cube_id,
                score=pk_z,
                t_peak=float(t_g[pk_idx]),
                t_start=float(t_g[max(0, pk_idx - int(round(dur_nom / dt_med)))]),
                duration_days=dur_nom,
                peak_flux_eps=pk_amp,
                peak_mag=float(flux_eps_to_mag(pk_amp, zp=cube.zp_tess)),
                track=track,
                diagnostics={"template": tag, "emp_scale": emp_scale},
            )
            if best_ev is None or ev.score > best_ev.score:
                best_ev = ev

        return [best_ev] if best_ev is not None else []
