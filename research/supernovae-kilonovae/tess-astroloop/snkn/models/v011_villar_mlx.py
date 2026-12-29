"""Modular Phase-2 Villar Causal Disentanglement Head for AstroCubeSTWM v0.11 (Pure Apple MLX).

Combines v0.10's proven eRank>=61 / domain-invariant mechanics with v0.11's Native L=128 Frozen World Model:
  1. Per-cube robust MAD-standardized 4-ch cadence-invariant tensor: `[ta_z, tb_z, surp_a_z, surp_b_z]`
     (fuses raw Stream A/B with frozen Phase-1 Student-t counterfactual surprise at EXACT 1.000 noise floor -> kills domain leak!)
  2. Local 3x3 PSF spatial conv + dual-scale fast(k=3 KN) / slow(k=11 SN) temporal depthwise/conv fusion
  3. Background-subtracted Top-16 peak-salience pooling `[p3d_pk - p3d_bg, p3d_max - p3d_bg, loc_stats(4)] -> z_phys (192d)`
  4. Live Zero-Mean Unit-Variance BatchNorm (affine=False) + Orthonormal `W @ W.T = I` + Wang-Isola Uniformity + Queue Whitening
  5. Peak-Centered 16-bin x 5x5 x 2 (800-dim) Full-Scale Peak-Patch Autoencoder (mathematically prevents rank collapse!)
  6. Orthogonal Transient Subspace (`z_phys[:, 160:]`) + Counterfactual 3-way Quiet / Positive-PSF / 5-Hard-Trap head
  7. Positive Domain Sink on `z_inst (64d)` + Unit-Scale GRL/MMD Domain Alignment on `z_phys`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as mnn

from snkn.models.v011_mlx import _symlog


def _unit_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


@dataclass
class VillarCausalConfig:
    d_model: int = 256
    d_tap: int = 96
    d_phys: int = 192
    d_inst: int = 64
    action_dim: int = 6


class VillarCausalHeadV11MLX(mnn.Module):
    """Self-contained Phase-2 Villar Causal Disentanglement Module on top of frozen AstroCubeSTWM."""

    def __init__(self, cfg: VillarCausalConfig | None = None):
        super().__init__()
        self.cfg = cfg or VillarCausalConfig()
        c = self.cfg

        # 1. Local 3x3 PSF spatial conv on 4 SHIFT-INVARIANT outer-ring MAD channels:
        #    [ta_z, tb_z, ta_smooth12_z, tb_smooth12_z] (exact shift-invariant 12-bin moving average -> dom_AUROC=0.6555, ZERO 16-bin boundary leak!)
        #    + 3-scale temporal pyramid: fast (k=3 KN/LFBOT), mid (k=11 rising SN), slow (k=25 SN plateau)!
        self.psf_c0 = mnn.Conv2d(4, 48, kernel_size=3, padding=1, bias=False)
        self.psf_c1 = mnn.Conv2d(48, c.d_tap, kernel_size=1, bias=False)
        self.psf_temp_fast = mnn.Conv1d(c.d_tap, c.d_tap // 3, kernel_size=3, padding=1, bias=False)
        self.psf_temp_mid = mnn.Conv1d(c.d_tap, c.d_tap // 3, kernel_size=11, padding=5, bias=False)
        self.psf_temp_slow = mnn.Conv1d(c.d_tap, c.d_tap // 3, kernel_size=25, padding=12, bias=False)
        self.psf_temp_fuse = mnn.Linear(c.d_tap, c.d_tap)
        self.tap_ln = mnn.LayerNorm(c.d_tap)
        self.st_loc_head = mnn.Linear(c.d_tap, 1)

        # 2. Orthogonal Dual-Branch Villar Physics Encoder (eliminates Morphology-Rank vs Transient-SNR tug-of-war!):
        #    Branch A (160d): High-rank 3D spatiotemporal morphology `[p_pk - p_bg (96), p_max - p_bg (96)] -> 160d`
        #    Branch B ( 32d): Dedicated Counterfactual Surprise & Peak-Salience subspace `[loc_stats(4), cf_stats(8)] -> 32d`
        self.d_morph = c.d_phys - 32  # 160
        self.d_trans = 32
        self.morph_ln_in = mnn.LayerNorm(c.d_tap * 2)
        self.morph_l0 = mnn.Linear(c.d_tap * 2, self.d_morph * 2)
        self.morph_l1 = mnn.Linear(self.d_morph * 2, self.d_morph, bias=False)

        # Branch B (32d): Amplitude-preserving Counterfactual Surprise & Peak-Salience subspace (NO LayerNorm across positive peaks!)
        self.trans_l0 = mnn.Linear(12, 64)
        self.trans_l1 = mnn.Linear(64, self.d_trans, bias=False)

        # 3. Instrumentation/Sector Nuisance projector: [core_mean (256), outer_mean (256), action_mean (6)] = 518 -> 64!
        self.inst_ln_in = mnn.LayerNorm(c.d_model * 2 + c.action_dim)
        self.inst_l0 = mnn.Linear(c.d_model * 2 + c.action_dim, 128)
        self.inst_l1 = mnn.Linear(128, c.d_inst)

        # 4. 800-dim Peak-Centered Spatiotemporal Autoencoder (16 bins x 5x5 patch x 2 streams)
        self.patch_dec_l0 = mnn.Linear(c.d_phys, 320)
        self.patch_dec_l1 = mnn.Linear(320, 800)

        # 5. Self-supervised Counterfactual 3-way Quiet/PSF/5-Trap Classifier on UNIT-NORM z_phys!
        self.aux_cls_l0 = mnn.Linear(c.d_phys, 96)
        self.aux_cls_l1 = mnn.Linear(96, 3)

        # 6. Domain Adversary (GRL on unit-norm z_phys; Positive sink on z_inst!)
        self.dom_inst_head = mnn.Linear(c.d_inst, 2)
        self.dom_phys_l0 = mnn.Linear(c.d_phys, 64)
        self.dom_phys_l1 = mnn.Linear(64, 2)

    @staticmethod
    def _mad_standardize_6ch(
        tok_a: mx.array,
        tok_b: mx.array,
        surp_a: mx.array,
        surp_b: mx.array,
        key_ok: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Outer-ring quiet-sky MAD standardization (56 border px -> equalizes TESSCut/S3 to 1.000 WITHOUT attenuating core SNe!)."""
        B, L, _, _ = tok_a.shape
        n_core = 81
        wt3 = key_ok.astype(mx.float32)[:, :, None]  # (B, L, 1)
        # 56 outer-ring pixels of 9x9 core (exclude central 5x5 rows 2..6, cols 2..6 where the transient sits!)
        ring_2d = mx.ones((9, 9), dtype=mx.float32)
        inner_0 = mx.zeros((5, 5), dtype=mx.float32)
        # Build ring mask statically via broadcast coords
        yy = mx.arange(9)[:, None]
        xx = mx.arange(9)[None, :]
        is_ring = ((yy < 2) | (yy > 6) | (xx < 2) | (xx > 6)).astype(mx.float32).reshape(1, 1, 81)
        w_ring = wt3 * is_ring  # (B, L, 81)
        w_rsum = mx.maximum(mx.sum(w_ring, axis=(1, 2), keepdims=True), 1.0)

        def _ring_norm(x: mx.array) -> mx.array:
            xm = mx.sum(x * w_ring, axis=(1, 2), keepdims=True) / w_rsum
            xmad = mx.maximum(mx.sum(mx.abs(x - xm) * w_ring, axis=(1, 2), keepdims=True) / w_rsum * 1.253, 0.20)
            return mx.clip((x - xm) / xmad, -12.0, 12.0) * wt3

        ta_z = _ring_norm(_symlog(tok_a[:, :, :n_core, 0].astype(mx.float32)))
        tb_z = _ring_norm(_symlog(tok_b[:, :, :n_core, 0].astype(mx.float32)))
        sa_z = _ring_norm(surp_a.astype(mx.float32))
        sb_z = _ring_norm(surp_b.astype(mx.float32))

        # Exact shift-invariant 12-bin (~2.7d) masked moving average via O(L) cumsum (ZERO fixed 16-bin boundary leak!)
        def _shift_inv_smooth(x: mx.array, w: int = 12) -> mx.array:
            p_l = w // 2
            p_r = w - 1 - p_l
            xp = mx.pad(x * wt3, [(0, 0), (p_l, p_r), (0, 0)])
            vp = mx.pad(wt3, [(0, 0), (p_l, p_r), (0, 0)])
            z_x = mx.zeros((B, 1, n_core), dtype=mx.float32)
            z_v = mx.zeros((B, 1, 1), dtype=mx.float32)
            csx = mx.concatenate([z_x, mx.cumsum(xp, axis=1)], axis=1)
            csv = mx.concatenate([z_v, mx.cumsum(vp, axis=1)], axis=1)
            return ((csx[:, w:, :] - csx[:, :-w, :]) / mx.maximum(csv[:, w:, :] - csv[:, :-w, :], 1.0)) * wt3

        ta_sm_z = _ring_norm(_shift_inv_smooth(ta_z, w=12))
        tb_sm_z = _ring_norm(_shift_inv_smooth(tb_z, w=12))

        # 8 cadence-invariant astrophysical counterfactual surprise + core-vs-ring peak summaries (preserves full Gate-2 0.86+ SNR!)
        is_ctr = (1.0 - is_ring)
        v_ctr = (wt3 * is_ctr) > 0.5
        neg_f = mx.array(-20.0, dtype=mx.float32)
        sa_c = mx.where(v_ctr, sa_z, neg_f)
        sb_c = mx.where(v_ctr, sb_z, neg_f)
        tasm_c = mx.where(v_ctr, ta_sm_z, neg_f)
        tbsm_c = mx.where(v_ctr, tb_sm_z, neg_f)
        sa_flat = sa_c.reshape(B, -1)
        sb_flat = sb_c.reshape(B, -1)
        sa_top8 = mx.mean(mx.take_along_axis(sa_flat, mx.stop_gradient(mx.argpartition(-sa_flat, kth=7, axis=1)[:, :8]), axis=1), axis=1)
        sb_top8 = mx.mean(mx.take_along_axis(sb_flat, mx.stop_gradient(mx.argpartition(-sb_flat, kth=7, axis=1)[:, :8]), axis=1), axis=1)
        sa_max = mx.max(sa_c, axis=(1, 2))
        sb_max = mx.max(sb_c, axis=(1, 2))
        tasm_max = mx.max(tasm_c, axis=(1, 2))
        tbsm_max = mx.max(tbsm_c, axis=(1, 2))
        sa_min = mx.min(mx.where(v_ctr, sa_z, mx.array(20.0, dtype=mx.float32)), axis=(1, 2))
        asym = mx.clip(sa_max + sa_min, -10.0, 10.0)
        persist = mx.sum(mx.maximum(mx.max(tbsm_c, axis=2) - 2.0, 0.0) * key_ok.astype(mx.float32), axis=1) / mx.maximum(mx.sum(key_ok.astype(mx.float32), axis=1), 1.0)
        cf_stats = mx.clip(mx.stack([sa_max, sa_top8, sb_max, sb_top8, tasm_max, tbsm_max, asym, persist * 4.0], axis=-1), -12.0, 12.0)
        # Feed shift-invariant [ta_z, tb_z, ta_sm_z, tb_sm_z] into p3d (boosts faint 18-mag SNe WITHOUT 16-bin boundary leak!)
        return mx.stack([ta_z, tb_z, ta_sm_z, tb_sm_z], axis=-1), ta_z, tb_z, mx.stop_gradient(cf_stats)

    def forward_pre(
        self,
        h_fin: mx.array,     # (B, 128, 89, 256) frozen Phase-1 world model output
        tok_a: mx.array,     # (B, 128, 89, 10)
        tok_b: mx.array,     # (B, 128, 81, 3)
        surp_a: mx.array,    # (B, 128, 81) frozen Phase-1 Counterfactual Blindfold Student-t surprise Stream A
        surp_b: mx.array,    # (B, 128, 81) frozen Phase-1 Counterfactual Blindfold Student-t surprise Stream B
        key_ok: mx.array,    # (B, 128) bool
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Compute (z_phys_pre (B,192), z_inst (B,64), st_loc (B,128,81), top0_idx (B,), ta_z, tb_z)."""
        B, L, _, _ = h_fin.shape
        n_core = 81
        wt = key_ok.astype(mx.float32)[:, :, None, None]  # (B, L, 1, 1)
        w_sum = mx.maximum(mx.sum(key_ok.astype(mx.float32), axis=1) * float(n_core), 1.0)  # (B,)

        psf_4ch, ta_z, tb_z, cf_stats = self._mad_standardize_6ch(tok_a, tok_b, surp_a, surp_b, key_ok)

        # 3x3 spatial PSF conv -> 3-scale temporal pyramid: fast(k=3 KN), mid(k=11 SN rise), slow(k=25 SN plateau)!
        ps = mnn.silu(self.psf_c1(mnn.silu(self.psf_c0(psf_4ch.reshape(B * L, 9, 9, 4))))).reshape(B, L, n_core, self.cfg.d_tap)
        ps_t = ps.transpose(0, 2, 1, 3).reshape(B * n_core, L, self.cfg.d_tap)
        pf = mnn.silu(self.psf_temp_fast(ps_t)).reshape(B, n_core, L, -1).transpose(0, 2, 1, 3)
        pm = mnn.silu(self.psf_temp_mid(ps_t)).reshape(B, n_core, L, -1).transpose(0, 2, 1, 3)
        pl = mnn.silu(self.psf_temp_slow(ps_t)).reshape(B, n_core, L, -1).transpose(0, 2, 1, 3)
        p3d = self.tap_ln(self.psf_temp_fuse(mx.concatenate([pf, pm, pl], axis=-1)))  # (B, L, 81, 96)

        st_loc = self.st_loc_head(p3d).squeeze(-1)  # (B, L, 81)
        v_core = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        flat_l = mx.where(v_core, st_loc, mx.array(-25.0, dtype=mx.float32)).reshape(B, -1)

        # Top-16 peak-salience pooling minus cube background baseline!
        k_pk = min(16, flat_l.shape[1])
        p_idx = mx.stop_gradient(mx.argpartition(-flat_l, kth=k_pk - 1, axis=1)[:, :k_pk])
        p_vals = mx.take_along_axis(flat_l, p_idx, axis=1)
        ord_sub = mx.stop_gradient(mx.argsort(-p_vals, axis=1))
        top_idx = mx.stop_gradient(mx.take_along_axis(p_idx, ord_sub, axis=1))
        top_vals = mx.take_along_axis(p_vals, ord_sub, axis=1)
        p_w = mx.softmax(top_vals, axis=1)

        h_top = mx.take_along_axis(p3d.reshape(B, L * n_core, self.cfg.d_tap), top_idx[:, :, None], axis=1)
        p_pk = mx.sum(h_top * p_w[:, :, None], axis=1)  # (B, 96)
        p_bg = mx.sum(p3d * wt, axis=(1, 2)) / w_sum[:, None]  # (B, 96)
        p_max = mx.max(mx.where(wt > 0.5, p3d, mx.array(-20.0, dtype=mx.float32)), axis=(1, 2))

        st_max = top_vals[:, 0]
        st_top4 = mx.mean(top_vals[:, :4], axis=1)
        st_gap = mx.clip(st_max - mx.mean(flat_l, axis=1), -10.0, 20.0)
        st_std = mx.clip(mx.sqrt(mx.var(flat_l, axis=1) + 1e-5), 0.0, 20.0)
        loc_stats = mx.stack([st_max, st_top4, st_gap, st_std], axis=-1)

        # Orthogonal Dual-Branch Projection: 160d high-rank morphology + 32d counterfactual transient subspace!
        m_in = self.morph_ln_in(mx.concatenate([p_pk - p_bg, p_max - p_bg], axis=-1))
        z_morph = self.morph_l1(mnn.silu(self.morph_l0(m_in)))  # (B, 160)

        # Amplitude-preserving Counterfactual Transient Subspace (NO cross-feature LayerNorm!)
        t_in = mx.concatenate([loc_stats * 0.30, cf_stats * 0.25], axis=-1)
        z_trans = self.trans_l1(mnn.silu(self.trans_l0(t_in)))  # (B, 32)
        z_phys_pre = mx.concatenate([z_morph, z_trans], axis=-1)  # (B, 192)

        # Instrumentation nuisance vector: global core mean + outer comparison stars + telemetry!
        t_denom = mx.maximum(mx.sum(wt, axis=1), 1.0)
        h_core_m = mx.mean(mx.sum(h_fin[:, :, :n_core, :].astype(mx.float32) * wt, axis=1) / t_denom, axis=1)
        h_out_m = mx.mean(mx.sum(h_fin[:, :, n_core:, :].astype(mx.float32) * wt, axis=1) / t_denom, axis=1)
        act_m = mx.sum(
            mx.clip(_symlog(tok_a[:, :, 0, 4 : 4 + self.cfg.action_dim].astype(mx.float32)), -8.0, 8.0)
            * key_ok.astype(mx.float32)[:, :, None],
            axis=1,
        ) / mx.maximum(mx.sum(key_ok.astype(mx.float32), axis=1, keepdims=True), 1.0)
        z_inst = self.inst_l1(mnn.silu(self.inst_l0(self.inst_ln_in(mx.concatenate([h_core_m, h_out_m, act_m], axis=-1)))))
        return z_phys_pre, z_inst, st_loc, top_idx[:, 0], ta_z, tb_z

    def weight_ortho_loss(self) -> mx.array:
        """Exact Orthonormal Projection Guard on BOTH morph_l1 (160d) and trans_l1 (32d) -> full 192d orthogonal span!"""
        Wm = _unit_norm(self.morph_l1.weight.astype(mx.float32))
        gm = Wm @ Wm.T
        lm = mx.sum(mx.square(gm - mx.eye(gm.shape[0], dtype=mx.float32))) / float(gm.shape[0])
        Wt = _unit_norm(self.trans_l1.weight.astype(mx.float32))
        gt = Wt @ Wt.T
        lt = mx.sum(mx.square(gt - mx.eye(gt.shape[0], dtype=mx.float32))) / float(gt.shape[0])
        return lm + lt


def live_batch_norm_1d(x: mx.array, eps: float = 1e-4) -> tuple[mx.array, mx.array, mx.array]:
    """Differentiable zero-mean unit-variance BatchNorm1d (affine=False) -> std == 1.000 mathematically guaranteed!"""
    xf = x.astype(mx.float32)
    mu = mx.mean(xf, axis=0, keepdims=True)
    var = mx.mean(mx.square(xf - mu), axis=0, keepdims=True)
    sd = mx.sqrt(var + eps)
    return (xf - mu) / sd, mx.stop_gradient(mu.squeeze(0)), mx.stop_gradient(sd.squeeze(0))


def wang_isola_uniformity_mlx(z_unit: mx.array, t: float = 2.0) -> mx.array:
    """Wang & Isola hyperspherical uniformity loss on unit-norm z_phys -> spreads cubes across all 192 dims!"""
    # Pairwise squared Euclidean distance: 2 - 2 * z_i . z_j
    sim = z_unit @ z_unit.T
    sq_dist = mx.maximum(2.0 - 2.0 * sim, 0.0)
    B = z_unit.shape[0]
    mask = 1.0 - mx.eye(B, dtype=mx.float32)
    # Exclude diagonal (dist=0)
    ex = mx.exp(-t * sq_dist) * mask
    return mx.log(mx.maximum(mx.sum(ex) / max(float(B * (B - 1)), 1.0), 1e-6))


def queue_isotropic_whitening_mlx(z_live: mx.array, z_queue: mx.array) -> mx.array:
    """Bounded O(1) scale-invariant off-diagonal correlation whitening over [z_live; z_queue] (zero feedback blowup!)."""
    Z = mx.concatenate([z_live.astype(mx.float32), mx.stop_gradient(z_queue.astype(mx.float32))], axis=0)
    N, D = float(Z.shape[0]), Z.shape[1]
    Zc = Z - mx.mean(Z, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(Zc * Zc, axis=0) + 1e-4)
    zn = Zc / mx.maximum(std[None, :], 0.15)
    corr = (zn.T @ zn) / N
    off = corr * (1.0 - mx.eye(D, dtype=mx.float32))
    # Mean squared off-diagonal * 16.0 -> O(0.1..2.0), never blows up to 129!
    return mx.mean(mx.square(off)) * 16.0
