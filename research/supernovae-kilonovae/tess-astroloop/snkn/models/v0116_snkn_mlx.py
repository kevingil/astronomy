"""AstroCubeSTWM-SNKN v0.11.6 — Un-Harmonized 120k CF-NLL + Linear Multi-Stream + 3L 192d 3H Diff-Attn (Pure MLX).

Fixes EVERY root cause uncovered by our head-to-head forensic audit of v0.11.5 vs v0.7.3:
  1. ZERO `harmonize_cube_ab_mlx` into the 120k backbone:
       Passes exact raw un-harmonized `tok_a, tok_b, tok_c, gaia_p` into `AstroCubeSTV11MLX.encode(..., pred_mask=core)`
       (100% exact distribution match to 120k pretraining — stops 3x noise amplification on quiet galaxies like
       QUIET_G37459_S26 & QUIET_G7451_S26!) AND masks `tok_b[:, :, :81, 1]` inside the CF pass so the World Model
       cannot peek at smoothed Stream-B when predicting the quiet core from the 8 outer comparison stars!
  2. ZERO double-symlog on counterfactual surprise + EXACT linear multi-stream SNR into the head:
       - Linear counterfactual z-scores `cf_6ch = [z_a, z_b, z_c, ls_a, ls_b, ls_c * c_ok]` (clipped +-25)
       - Raw linear clipped `tok_a` (+-25), `tok_b` (+-40), `tok_c` (+-25) through an fp32 `Linear(89, 192)` +
         `FastRMSNorm(192)` stem so 1.6-sigma quiet ripples and 8-sigma off-nuclear KNe stay 5x apart in linear SNR
         with zero bf16 overflow!
  3. Full M5 Max NAX-Sweet-Spot 3-Layer Full S=89 x L=128 Differential Attention Head (`d_head=192, n_heads=3`,
     `sub_dim=32, Dv=64`, `5.99 ms/cube`, `dropout=0.14`):
       50% wider and 50% more Diff-Attn heads than v0.11.5 while staying on the exact Metal STEEL/NAX fast path!
  4. Exact `v0.7.3` pure `st_logits`-guided softmax pooling `[h_pool, st_max, st_lse]` + `8.0 * tanh` soft cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as mnn

from snkn.models.v011_mlx import (
    AstroCubeSTV11Config,
    AstroCubeSTV11MLX,
    BF16Linear,
    ContinuousRoPE1DMLX,
    FastRMSNorm,
    SpatialRoPE2DMLX,
    _symlog,
)
from snkn.models.v0114_snkn_mlx import DiffAttnSpatiotemporalBlockMLX


@dataclass
class AstroCubeSTWMSNKNV116Config:
    d_head: int = 192
    n_head_heads: int = 3   # head_dim=64 -> sub_dim=32, Dv=64 (exact M5 Max NAX fast path!)
    n_head_layers: int = 3
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.14
    n_classes: int = 8
    logit_cap: float = 8.0
    surp_clip: float = 25.0


class AstroCubeSTWMSNKNV116MLX(mnn.Module):
    """AstroCubeSTWM-SNKN v0.11.6: Exact Un-Harmonized 120k CF-NLL + Linear SNR + 3L 192d Diff-Attn (Pure MLX)."""

    def __init__(
        self,
        backbone: AstroCubeSTV11MLX | None = None,
        bb_cfg: AstroCubeSTV11Config | None = None,
        head_cfg: AstroCubeSTWMSNKNV116Config | None = None,
    ):
        super().__init__()
        self.backbone = backbone or AstroCubeSTV11MLX(bb_cfg or AstroCubeSTV11Config())
        self.hcfg = head_cfg or AstroCubeSTWMSNKNV116Config()
        dm = self.backbone.cfg.d_model  # 256
        dh = self.hcfg.d_head           # 192

        # 1. Project 120k counterfactual context (256 -> 64)
        self.pre_norm = FastRMSNorm(dm)
        self.pre_proj = BF16Linear(dm, 64)

        # 2. fp32 Linear Stem + FastRMSNorm over [64 pre_h + 6 linear cf_6ch + 10 raw A + 3 raw B + 3 raw C + 2 Gaia + 1 is_outer] = 89 ch!
        fuse_in = 64 + 6 + 10 + 3 + 3 + 2 + 1
        self.fuse_l0 = mnn.Linear(fuse_in, dh)
        self.fuse_norm = FastRMSNorm(dh)
        self.fuse_drop = mnn.Dropout(self.hcfg.dropout)
        self.fuse_l1 = mnn.Linear(dh, dh)

        # Zero-init residual 3x3 PSF spatial conv on the 9x9 core
        self.psf_c0 = mnn.Conv2d(dh, dh // 2, kernel_size=3, padding=1, bias=False)
        self.psf_c1 = mnn.Conv2d(dh // 2, dh, kernel_size=1, bias=False)
        self.psf_c1.weight = mx.zeros_like(self.psf_c1.weight)

        # 3. 3-Layer Full S=89 x L=128 Differential Attention Head (sub_dim=32, Dv=64!)
        sub_dim = (dh // self.hcfg.n_head_heads) // 2  # 32
        self.head_t_rope = ContinuousRoPE1DMLX(dim=sub_dim, min_period_days=0.10, max_period_days=60.0)
        self.head_s_rope = SpatialRoPE2DMLX(dim=sub_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = [
            DiffAttnSpatiotemporalBlockMLX(dh, self.hcfg.n_head_heads, self.hcfg.ffn_mult, layer_idx=i + 1, dropout=self.hcfg.dropout)
            for i in range(self.hcfg.n_head_layers)
        ]
        self.head_norm = FastRMSNorm(dh)

        # 4. Exact v0.7.3 Pure st_logits-Guided Softmax Pooling
        self.st_head = mnn.Linear(dh, 1)
        self.pool_drop = mnn.Dropout(self.hcfg.dropout)
        self.pool_l0 = mnn.Linear(dh + 2, 96)
        self.pool_l1 = mnn.Linear(96, 1)
        self.type_l0 = mnn.Linear(dh + 2, 96)
        self.type_l1 = mnn.Linear(96, self.hcfg.n_classes)
        self.phys_l0 = mnn.Linear(dh + 2, 64)
        self.phys_l1 = mnn.Linear(64, 3)

    def set_backbone_trainable(self, unfreeze_last_layers: int = 0) -> None:
        self.backbone.freeze()
        if unfreeze_last_layers > 0:
            for blk in self.backbone.blocks[-unfreeze_last_layers:]:
                blk.unfreeze()
            self.backbone.final_norm.unfreeze()
            self.backbone.nll_a.unfreeze()
            self.backbone.nll_b.unfreeze()
            self.backbone.nll_c.unfreeze()

    def __call__(
        self,
        tok_a: mx.array,     # (B, 128, 89, 10) bf16
        tok_b: mx.array,     # (B, 128, 81, 3)  bf16
        tok_c: mx.array,     # (B, 128, 81, 3)  bf16
        gaia_p: mx.array,    # (B, 81, 2)       bf16
        times: mx.array,     # (B, 128)         fp32
        coords: mx.array,    # (B, 89, 2)       fp32
        is_outer: mx.array,  # (B, 89)          bool/u8
        valid: mx.array,     # (B, 128)         fp32
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        B, L, S, _ = tok_a.shape
        n_core = 81
        pad_s = S - n_core
        dh = self.hcfg.d_head

        # 1. Exact Un-Harmonized Core-Masked Counterfactual Pass of 120k World Model!
        # Also zero smoothed tok_b[..., 1] on masked core so backbone predicts strictly from 8 outer stars + telemetry!
        pm_core = mx.broadcast_to((valid > 0.5).astype(mx.float32)[:, :, None], (B, L, n_core))
        pred_mask = mx.concatenate([pm_core, mx.zeros((B, L, pad_s), dtype=mx.float32)], axis=2)
        tb_for_bb = mx.concatenate(
            [tok_b[..., 0:1], mx.zeros_like(tok_b[..., 1:2]), tok_b[..., 2:3]], axis=-1
        )
        h_cf, key_ok = self.backbone.encode(
            tok_a, tb_for_bb, tok_c, gaia_p, times, coords, is_outer, valid, pred_mask=pred_mask
        )

        # Exact LINEAR counterfactual NLL z-scores (ZERO double-symlog!)
        hc_cf = h_cf[:, :, :n_core, :]
        pa = self.backbone.nll_a(hc_cf).astype(mx.float32)
        pb = self.backbone.nll_b(hc_cf).astype(mx.float32)
        pc = self.backbone.nll_c(hc_cf).astype(mx.float32)
        mu_a, ls_a = pa[..., 0], mx.clip(pa[..., 1], -2.5, 2.8)
        mu_b, ls_b = pb[..., 0], mx.clip(pb[..., 1], -2.5, 2.8)
        mu_c, ls_c = pc[..., 0], mx.clip(pc[..., 1], -2.5, 2.8)

        sa_tgt = _symlog(tok_a[:, :, :n_core, 0].astype(mx.float32))
        sb_tgt = _symlog(tok_b[:, :, :, 0].astype(mx.float32))
        sc_tgt = _symlog(tok_c[:, :, :, 0].astype(mx.float32))
        c_ok = (tok_c[:, :, :, 2].astype(mx.float32) > 0.5).astype(mx.float32)

        clip_s = self.hcfg.surp_clip
        z_a = mx.clip((sa_tgt - mu_a) * mx.exp(-ls_a), -clip_s, clip_s)
        z_b = mx.clip((sb_tgt - mu_b) * mx.exp(-ls_b), -clip_s, clip_s)
        z_c = mx.clip(((sc_tgt - mu_c) * mx.exp(-ls_c)) * c_ok, -clip_s, clip_s)
        cf_core = mx.stack([z_a, z_b, z_c, ls_a, ls_b, ls_c * c_ok], axis=-1)
        cf_full = mx.concatenate([cf_core, mx.zeros((B, L, pad_s, 6), dtype=mx.float32)], axis=2)

        # 2. Exact LINEAR Multi-Stream Fusion in fp32 -> FastRMSNorm (preserves full 1.6s vs 8s SNR contrast!)
        ta_f = mx.clip(tok_a.astype(mx.float32), -25.0, 25.0)
        tb_f = mx.clip(tok_b.astype(mx.float32), -40.0, 40.0)
        tc_f = mx.clip(tok_c.astype(mx.float32), -25.0, 25.0)
        tb_full = mx.concatenate([tb_f, mx.zeros((B, L, pad_s, 3), dtype=mx.float32)], axis=2)
        tc_full = mx.concatenate([tc_f, mx.zeros((B, L, pad_s, 3), dtype=mx.float32)], axis=2)
        gp_full = mx.concatenate(
            [mx.broadcast_to(gaia_p.astype(mx.float32)[:, None, :, :], (B, L, n_core, 2)), mx.zeros((B, L, pad_s, 2), dtype=mx.float32)],
            axis=2,
        )
        io_f = mx.broadcast_to(is_outer.astype(mx.float32)[:, None, :, None], (B, L, S, 1))
        h_p = mnn.silu(self.pre_proj(self.pre_norm(h_cf))).astype(mx.float32)

        h = self.fuse_l1(self.fuse_drop(mnn.silu(self.fuse_norm(self.fuse_l0(
            mx.concatenate([h_p, cf_full, ta_f, tb_full, tc_full, gp_full, io_f], axis=-1)
        )))))

        c_in = h[:, :, :n_core, :].reshape(B * L, 9, 9, dh)
        c_delta = self.psf_c1(mnn.silu(self.psf_c0(c_in))).reshape(B, L, n_core, dh)
        h = mx.concatenate([h[:, :, :n_core, :] + c_delta, h[:, :, n_core:, :]], axis=2)

        # 3. 3-Layer Full S=89 x L=128 Differential Attention Head (d_head=192, n_heads=3, sub_dim=32, Dv=64)
        t_cos, t_sin = self.head_t_rope.compute_cos_sin(times)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, S, 1, L, t_cos.shape[-1])).reshape(B * S, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, S, 1, L, t_sin.shape[-1])).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.head_s_rope.compute_cos_sin(coords)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, S, s_cos.shape[-1])).reshape(B * L, 1, S, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, S, s_sin.shape[-1])).reshape(B * L, 1, S, -1)

        t_mask = mx.where(key_ok, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, S, 1, 1, L)).reshape(B * S, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        h = self.head_norm(h).astype(mx.float32)

        # 4. Exact v0.7.3 Pure st_logits-Guided Softmax Pooling
        h_core = h[:, :, :n_core, :]
        st_logits = self.st_head(h_core).squeeze(-1).astype(mx.float32)
        v_core = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        st_masked = mx.where(v_core, st_logits, mx.array(-30.0, dtype=mx.float32))

        flat_l = st_masked.reshape(B, -1)
        st_max = mx.max(flat_l, axis=1)
        st_lse = mx.logsumexp(flat_l, axis=1) - float(math.log(max(L * n_core, 1)))
        att_w = mx.softmax(flat_l, axis=1)
        h_pool = mx.sum(h_core.reshape(B, L * n_core, dh) * att_w[:, :, None], axis=1)
        feat_pool = self.pool_drop(mx.concatenate([h_pool, st_max[:, None], st_lse[:, None]], axis=-1))

        raw_ev = self.pool_l1(mnn.silu(self.pool_l0(feat_pool))).squeeze(-1).astype(mx.float32)
        ev_logit = self.hcfg.logit_cap * mx.tanh(raw_ev / self.hcfg.logit_cap)
        type_logits = self.type_l1(mnn.silu(self.type_l0(feat_pool))).astype(mx.float32)
        phys_p = self.phys_l1(mnn.silu(self.phys_l0(feat_pool))).astype(mx.float32)
        return ev_logit, st_logits, type_logits, phys_p
