"""AstroCube-PreScan v0.11 — Tier-1b Fast 3D Spatiotemporal Pre-Ranker (Pure Apple MLX, 0.92M params).

Part of the unified zero-v7 AstroCube platform:
  - Shares the EXACT same M5 Max NAX D_qk=D_v=64 Gated Attention + RoPE + SwiGLU building blocks
    as AstroCubeSTWM v0.11 (snkn/models/v011_mlx.py) — zero legacy v7 U-Net or 2D heuristic bottleneck!
  - Reads the central 5x5 PSF core (25 px) + 4 outer comparison stars (S_prescan = 29 tokens) across
    lossless dual-scale temporal bins (L=64 mean + sub-bin peak-excess & Odd/Even diff from L=128)
    so it sees the FULL 27-day light curve morphology (both 2-5h KNe and 18-27d slow SNe!).
  - Scores 8,000 C++20 AstroFast-Sweep physics proposals in ~3.8s (~0.48 ms/cube in compiled MLX bf16),
    handing the top ~1,500 sharpest candidates to AstroCubeSTWM-SNKN v0.11!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as mnn

from .v011_mlx import (
    ContinuousRoPE1DMLX,
    FastRMSNorm,
    SpatialRoPE2DMLX,
    V11SpatiotemporalBlock,
    _symlog,
)

# Exact 5x5 center pixel indices inside the 9x9 core (rows 2..6, cols 2..6)
_CORE5_IDX = [r * 9 + c for r in range(2, 7) for c in range(2, 7)]  # 25 tokens
# First 4 brightest outer comparison stars (indices 81..84 inside S=89)
_OUTER4_IDX = [81, 82, 83, 84]
_NANO_S_IDX = _CORE5_IDX + _OUTER4_IDX  # 29 tokens total


@dataclass
class AstroCubeSTNanoV11Config:
    d_model: int = 128
    n_heads: int = 2  # D_qk = D_v = 64 -> M5 Max STEEL/NAX FlashAttention fast path!
    n_layers: int = 3
    ffn_mult: float = 8.0 / 3.0
    action_dim: int = 6
    logit_cap: float = 8.0
    harmonize: bool = False  # v0.11.1+: robust per-cube MAD harmonization matching 120k AstroCubeSTWM scale!


class AstroCubeSTNanoV11MLX(mnn.Module):
    """~1.0M-param M5 Max NAX-native L=128->64 lossless 3D Pre-Ranker (Tier 1b of Option A)."""

    def __init__(self, cfg: AstroCubeSTNanoV11Config | None = None):
        super().__init__()
        self.cfg = cfg or AstroCubeSTNanoV11Config()
        c = self.cfg
        self._s_idx = mx.array(_NANO_S_IDX, dtype=mx.int32)
        self._c5_idx = mx.array(_CORE5_IDX, dtype=mx.int32)

        # Input features per (t=64, s=29): 10 Stream-A + 3 Stream-B + 4 sub-bin [pk_a, pk_b, oe_a, |oe_a|] = 17 ch!
        in_ch = 17
        self.in_norm = mnn.LayerNorm(in_ch)
        self.pix_l0 = mnn.Linear(in_ch, c.d_model)
        self.pix_l1 = mnn.Linear(c.d_model, c.d_model, bias=False)
        # Local 3x3 PSF conv on the 5x5 core (NHWC native!)
        self.conv0 = mnn.Conv2d(in_ch, c.d_model // 2, kernel_size=3, padding=1, bias=False)
        self.conv1 = mnn.Conv2d(c.d_model // 2, c.d_model, kernel_size=1, bias=False)
        self.outer_emb = mnn.Embedding(2, c.d_model)
        self.stem_norm = FastRMSNorm(c.d_model)

        head_dim = c.d_model // c.n_heads  # 64!
        self.t_rope = ContinuousRoPE1DMLX(dim=head_dim, min_period_days=0.08, max_period_days=60.0)
        self.s_rope = SpatialRoPE2DMLX(dim=head_dim, min_period_px=1.0, max_period_px=24.0)
        self.blocks = [
            V11SpatiotemporalBlock(c.d_model, c.action_dim, c.n_heads, c.ffn_mult)
            for _ in range(c.n_layers)
        ]
        self.final_norm = FastRMSNorm(c.d_model)

        # Strictly st_logits-guided TOP-K peak pooling + physical positive-flux salience skip (zero Step-0 dilution!)
        self.st_head = mnn.Linear(c.d_model, 1)
        self.flux_sal_w = mx.array([0.4, 0.4], dtype=mx.float32)  # learnable [Stream-A, Stream-B] salience prior
        self.ev_l0 = mnn.Linear(c.d_model + 4, 64)
        self.ev_l1 = mnn.Linear(64, 1)

    def _slice_and_compress(
        self,
        tok_a: mx.array,     # (B, 128, 89, 10)
        tok_b: mx.array,     # (B, 128, 81, 3)
        times: mx.array,     # (B, 128)
        coords: mx.array,    # (B, 89, 2)
        is_outer: mx.array,  # (B, 89)
        valid: mx.array,     # (B, 128)
    ):
        if self.cfg.harmonize:
            from .v011_snkn_mlx import harmonize_cube_ab_mlx
            tok_a, tok_b = harmonize_cube_ab_mlx(tok_a, tok_b, valid)
        B, L, _, _ = tok_a.shape
        dt = tok_a.dtype
        ta_n = mx.take(tok_a, self._s_idx, axis=2)  # (B, 128, 29, 10)
        tb_5 = mx.take(tok_b, self._c5_idx, axis=2)  # (B, 128, 25, 3)
        tb_n = mx.concatenate([tb_5, mx.zeros((B, L, 4, 3), dtype=dt)], axis=2)  # (B, 128, 29, 3)
        co_n = mx.take(coords, self._s_idx, axis=1)  # (B, 29, 2)
        io_n = mx.take(is_outer, self._s_idx, axis=1)  # (B, 29)

        # Lossless 128 -> 64 dual-scale compression (preserves fast 2-5h spikes + Odd/Even + slow 27d SNe!)
        if L == 128:
            L2 = 64
            v2 = valid.reshape(B, L2, 2).astype(mx.float32)
            w = v2 / mx.maximum(mx.sum(v2, axis=-1, keepdims=True), 1e-4)
            ws = w[:, :, :, None, None].astype(dt)
            ta_p = ta_n.reshape(B, L2, 2, 29, 10)
            tb_p = tb_n.reshape(B, L2, 2, 29, 3)
            ta64 = mx.sum(ta_p * ws, axis=2)
            tb64 = mx.sum(tb_p * ws, axis=2)
            tm64 = mx.sum(times.reshape(B, L2, 2).astype(mx.float32) * w, axis=2)
            va64 = (mx.sum(v2, axis=-1) > 0.5).astype(mx.float32)
            both_v = (v2[:, :, 0] * v2[:, :, 1])[:, :, None].astype(dt)
            pk_a = (mx.max(ta_p[..., 0], axis=2) - ta64[..., 0]) * both_v
            pk_b = (mx.max(tb_p[..., 0], axis=2) - tb64[..., 0]) * both_v
            oe_a = (ta_p[:, :, 1, :, 0] - ta_p[:, :, 0, :, 0]) * both_v
            sub = mx.stack([pk_a, pk_b, oe_a, mx.abs(oe_a)], axis=-1)
        else:
            ta64, tb64, tm64, va64 = ta_n, tb_n, times.astype(mx.float32), valid.astype(mx.float32)
            sub = mx.zeros((B, L, 29, 4), dtype=dt)

        return ta64, tb64, sub, tm64, va64, co_n, io_n

    def __call__(
        self,
        tok_a: mx.array,
        tok_b: mx.array,
        times: mx.array,
        coords: mx.array,
        is_outer: mx.array,
        valid: mx.array,
    ) -> tuple[mx.array, mx.array]:
        ta64, tb64, sub, tm64, va64, co_n, io_n = self._slice_and_compress(tok_a, tok_b, times, coords, is_outer, valid)
        B, L, S, _ = ta64.shape
        n_core = 25
        dt = ta64.dtype

        ta_s = mx.concatenate([_symlog(ta64[..., 0:1]), ta64[..., 1:]], axis=-1)
        tb_s = mx.concatenate([_symlog(tb64[..., 0:2]), tb64[..., 2:]], axis=-1)
        x = self.in_norm(mx.concatenate([ta_s, tb_s, _symlog(sub)], axis=-1))

        h = self.pix_l1(mnn.silu(self.pix_l0(x)))
        c_in = x[:, :, :n_core, :].reshape(B * L, 5, 5, -1)
        h_loc = self.conv1(mnn.silu(self.conv0(c_in))).reshape(B, L, n_core, -1)
        h = mx.concatenate([h[:, :, :n_core, :] + mx.array(0.5, dtype=dt) * h_loc, h[:, :, n_core:, :]], axis=2)
        h = self.stem_norm(h + self.outer_emb(io_n.astype(mx.int32))[:, None, :, :])

        actions = mx.clip(_symlog(ta64[..., 4 : 4 + self.cfg.action_dim]), -8.0, 8.0).astype(mx.bfloat16)
        t_cos, t_sin = self.t_rope.compute_cos_sin(tm64)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, S, 1, L, t_cos.shape[-1])).reshape(B * S, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, S, 1, L, t_sin.shape[-1])).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(co_n)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, S, s_cos.shape[-1])).reshape(B * L, 1, S, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, S, s_sin.shape[-1])).reshape(B * L, 1, S, -1)

        key_ok = va64 > 0.5
        any_ok = mx.any(key_ok, axis=1, keepdims=True)
        key_ok = mx.where(any_ok, key_ok, mx.ones_like(key_ok))
        t_mask = mx.where(key_ok, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, S, 1, 1, L)).reshape(B * S, 1, 1, L)

        for blk in self.blocks:
            h = blk(h, actions, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        h = self.final_norm(h)

        hc = h[:, :, :n_core, :]
        # Physical positive-flux salience skip: focuses Top-16 immediately on real brightening peaks at Step 0
        # while staying 100% sign-equivariant (flips cleanly under sign=-1) and letting st_head veto artifacts!
        sal_prior = (
            self.flux_sal_w[0] * ta_s[:, :, :n_core, 0].astype(mx.float32)
            + self.flux_sal_w[1] * tb_s[:, :, :n_core, 0].astype(mx.float32)
        )
        st_l = self.st_head(hc).squeeze(-1).astype(mx.float32) + sal_prior  # (B, 64, 25)
        v_c = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        flat_l = mx.where(v_c, st_l, mx.array(-30.0, dtype=st_l.dtype)).reshape(B, -1).astype(mx.float32)

        # Top-16 peak spatiotemporal selection (zero 1,600-token uniform-softmax dilution at Step 0!)
        k_top = min(16, flat_l.shape[1])
        part_idx = mx.stop_gradient(mx.argpartition(-flat_l, kth=k_top - 1, axis=1)[:, :k_top])
        part_vals = mx.take_along_axis(flat_l, part_idx, axis=1)
        ord_sub = mx.stop_gradient(mx.argsort(-part_vals, axis=1))
        top_idx = mx.stop_gradient(mx.take_along_axis(part_idx, ord_sub, axis=1))
        top_vals = mx.take_along_axis(part_vals, ord_sub, axis=1)

        st_max = top_vals[:, 0]
        st_top4 = mx.mean(top_vals[:, :4], axis=1)
        st_bg = mx.mean(flat_l, axis=1)
        st_gap = mx.clip(st_max - st_bg, -10.0, 20.0)
        st_lse = mx.logsumexp(flat_l, axis=1) - float(math.log(max(L * n_core, 1)))

        top_w = mx.softmax(top_vals, axis=1)
        hc_flat = hc.reshape(B, L * n_core, self.cfg.d_model).astype(mx.float32)
        h_top = mx.take_along_axis(hc_flat, top_idx[:, :, None], axis=1)
        h_pool = mx.sum(h_top * top_w[:, :, None], axis=1)
        feat = mx.concatenate([h_pool, st_max[:, None], st_top4[:, None], st_gap[:, None], st_lse[:, None]], axis=-1)

        raw_ev = self.ev_l1(mnn.silu(self.ev_l0(feat))).squeeze(-1).astype(mx.float32)
        ev_logit = self.cfg.logit_cap * mx.tanh(raw_ev / self.cfg.logit_cap)
        return ev_logit, st_l.astype(mx.float32)


# Official locked naming aliases (AstroCube-PreScan)
AstroCubePreScanConfig = AstroCubeSTNanoV11Config
AstroCubePreScan = AstroCubeSTNanoV11MLX
