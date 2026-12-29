"""AstroCubeSTWM-SNKN v0.11.4 — Differential-Attention 3L S=89 NAX Specialist on 120k World Model (Pure Apple MLX).

Directly solves the exact top-1% negative-tail gap identified in our head-to-head v0.7.3 vs v0.11.3 audit
(where v0.11.3 already beat v0.7.3 on real_sn median +2.86 vs +2.52, but leaked neg_clean/neg_flare top-3%
to +2.74/+3.11 vs v0.7.3's +1.24/+1.17!):
  1. Unmasked 120k `AstroCubeSTV11MLX` Backbone (9.88M Pure Apple MLX NAX, D=64): reads harmonized A+B cleanly.
  2. 3-Layer Full-Resolution S=89 x L=128 **QK-Norm Differential Attention** Head (`d_head=128, n_heads=2`,
     `head_dim=64 -> sub_dim=32, Dv=64` M5 Max fast path!):
       Explicitly computes `Attn_1 - lambda * Attn_2` inside every temporal & spatial head layer so common-mode
       sky/pointing/earthshine/flare residuals cancel against the 8 outer comparison stars!
  3. Regularized `dropout=0.12` (matching v0.7.3, preventing Ep 11-16 negative-tail overfitting!) +
     raw un-crushed multi-stream fusion `[pre_h (64), tok_a (10), tok_b (3), tok_c (3), gaia_p (2), is_outer (1)]`
     + zero-init residual 3x3 PSF spatial conv.
  4. Pure `st_logits`-guided softmax pooling `[h_pool, st_max, st_lse]` + `8.0 * tanh` soft logit cap.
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
    SwiGLUMLX,
    _apply_rope_pair,
    _symlog,
)
from snkn.models.v011_snkn_mlx import harmonize_cube_ab_mlx


class QKNormDiffAttentionMLX(mnn.Module):
    """Trainable Pure Apple MLX QK-RMSNorm Differential Attention (a1 - lambda * a2, sub_dim=32, Dv=64)."""

    def __init__(self, d_model: int, n_heads: int = 2, layer_idx: int = 1, dropout: float = 0.12):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # 64
        self.sub_dim = self.head_dim // 2   # 32
        self.scale = 1.0 / math.sqrt(self.sub_dim)

        self.qkv = BF16Linear(d_model, 3 * d_model, bias=False)
        self.q1_norm = FastRMSNorm(self.sub_dim)
        self.k1_norm = FastRMSNorm(self.sub_dim)
        self.q2_norm = FastRMSNorm(self.sub_dim)
        self.k2_norm = FastRMSNorm(self.sub_dim)
        self.sub_norm = FastRMSNorm(self.head_dim)
        self.o_proj = BF16Linear(d_model, d_model, bias=False)
        self.drop = mnn.Dropout(dropout)

        # Ye et al. (2024) Differential Transformer learnable lambda init
        self.lam_init = 0.8 - 0.6 * math.exp(-0.3 * max(layer_idx - 1, 0))
        self.lam_q1 = mx.random.normal((self.sub_dim,)) * 0.1
        self.lam_k1 = mx.random.normal((self.sub_dim,)) * 0.1
        self.lam_q2 = mx.random.normal((self.sub_dim,)) * 0.1
        self.lam_k2 = mx.random.normal((self.sub_dim,)) * 0.1

    def __call__(self, x: mx.array, rope_cos_sin=None, attn_mask=None) -> mx.array:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, N, 64)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3).astype(mx.bfloat16)

        q1, q2 = mx.split(q, 2, axis=-1)
        k1, k2 = mx.split(k, 2, axis=-1)
        q1 = self.q1_norm(q1).astype(mx.bfloat16)
        k1 = self.k1_norm(k1).astype(mx.bfloat16)
        q2 = self.q2_norm(q2).astype(mx.bfloat16)
        k2 = self.k2_norm(k2).astype(mx.bfloat16)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q1, k1 = _apply_rope_pair(q1, k1, cos, sin)
            q2, k2 = _apply_rope_pair(q2, k2, cos, sin)

        a1 = mx.fast.scaled_dot_product_attention(q1, k1, v, scale=self.scale, mask=attn_mask)
        a2 = mx.fast.scaled_dot_product_attention(q2, k2, v, scale=self.scale, mask=attn_mask)

        lam = (
            mx.exp(mx.clip(mx.sum(self.lam_q1 * self.lam_k1), -4.0, 4.0))
            - mx.exp(mx.clip(mx.sum(self.lam_q2 * self.lam_k2), -4.0, 4.0))
            + self.lam_init
        ).astype(mx.bfloat16)
        out = self.sub_norm(a1 - lam * a2).astype(mx.bfloat16) * mx.array(1.0 - self.lam_init, dtype=mx.bfloat16)
        out = self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, N, D))
        return self.drop(out)


class DiffAttnSpatiotemporalBlockMLX(mnn.Module):
    """Full-Res S=89 x L=128 Differential-Attention Spatiotemporal Block w/ Dropout (matches v0.7.3!)."""

    def __init__(self, d_model: int = 128, n_heads: int = 2, ffn_mult: float = 8.0 / 3.0, layer_idx: int = 1, dropout: float = 0.12):
        super().__init__()
        self.t_norm = FastRMSNorm(d_model)
        self.s_norm = FastRMSNorm(d_model)
        self.f_norm = FastRMSNorm(d_model)
        self.t_attn = QKNormDiffAttentionMLX(d_model, n_heads=n_heads, layer_idx=layer_idx, dropout=dropout)
        self.s_attn = QKNormDiffAttentionMLX(d_model, n_heads=n_heads, layer_idx=layer_idx, dropout=dropout)
        self.ffn = SwiGLUMLX(d_model, ffn_mult)
        self.ffn_drop = mnn.Dropout(dropout)

    def __call__(self, h: mx.array, t_rope, s_rope, t_attn_mask) -> mx.array:
        B, L, S, D = h.shape
        xt = self.t_norm(h).astype(mx.bfloat16).transpose(0, 2, 1, 3).reshape(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask).reshape(B, S, L, D).transpose(0, 2, 1, 3)
        h = h + xt.astype(h.dtype)

        xs = self.s_norm(h).astype(mx.bfloat16).reshape(B * L, S, D)
        xs = self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None).reshape(B, L, S, D)
        h = h + xs.astype(h.dtype)

        xf = self.f_norm(h).astype(mx.bfloat16)
        return h + self.ffn_drop(self.ffn(xf)).astype(h.dtype)


@dataclass
class AstroCubeSTWMSNKNV114Config:
    d_head: int = 128
    n_head_heads: int = 2   # head_dim=64 -> sub_dim=32, Dv=64 (fast M5 Max Diff-Attn!)
    n_head_layers: int = 3  # Exact 3-layer full S=89 L=128 Differential Attention head!
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.12
    n_classes: int = 8
    logit_cap: float = 8.0


class AstroCubeSTWMSNKNV114MLX(mnn.Module):
    """AstroCubeSTWM-SNKN v0.11.4: 120k Unmasked World Model + 3L Full S=89 Differential Attention Head."""

    def __init__(
        self,
        backbone: AstroCubeSTV11MLX | None = None,
        bb_cfg: AstroCubeSTV11Config | None = None,
        head_cfg: AstroCubeSTWMSNKNV114Config | None = None,
    ):
        super().__init__()
        self.backbone = backbone or AstroCubeSTV11MLX(bb_cfg or AstroCubeSTV11Config())
        self.hcfg = head_cfg or AstroCubeSTWMSNKNV114Config()
        dm = self.backbone.cfg.d_model  # 256
        dh = self.hcfg.d_head           # 128

        # 1. Project unmasked 120k World-Model representations (256 -> 64)
        self.pre_norm = FastRMSNorm(dm)
        self.pre_proj = BF16Linear(dm, 64)

        # 2. Fuse [64 pre_h + 10 raw_tok_a + 3 raw_tok_b + 3 raw_tok_c + 2 gaia_p + 1 is_outer] = 83 ch
        fuse_in = 64 + 10 + 3 + 3 + 2 + 1
        self.fuse_l0 = BF16Linear(fuse_in, dh)
        self.fuse_norm = FastRMSNorm(dh)
        self.fuse_drop = mnn.Dropout(self.hcfg.dropout)
        self.fuse_l1 = BF16Linear(dh, dh)

        # Zero-init residual 3x3 PSF spatial conv on the 9x9 core
        self.psf_c0 = mnn.Conv2d(dh, dh // 2, kernel_size=3, padding=1, bias=False)
        self.psf_c1 = mnn.Conv2d(dh // 2, dh, kernel_size=1, bias=False)
        self.psf_c1.weight = mx.zeros_like(self.psf_c1.weight)

        # 3. 3-Layer Full S=89 x L=128 Differential Attention Head (RoPE dim = sub_dim = 32!)
        sub_dim = (dh // self.hcfg.n_head_heads) // 2  # 32
        self.head_t_rope = ContinuousRoPE1DMLX(dim=sub_dim, min_period_days=0.10, max_period_days=60.0)
        self.head_s_rope = SpatialRoPE2DMLX(dim=sub_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = [
            DiffAttnSpatiotemporalBlockMLX(dh, self.hcfg.n_head_heads, self.hcfg.ffn_mult, layer_idx=i + 1, dropout=self.hcfg.dropout)
            for i in range(self.hcfg.n_head_layers)
        ]
        self.head_norm = FastRMSNorm(dh)

        # 4. Pure v0.7.3 st_logits-guided softmax pooling (ZERO outlier shortcuts!)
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
        dt = tok_a.dtype

        # 1. Harmonized input ONLY into the 120k pretrained backbone (unmasked!)
        ta_h, tb_h = harmonize_cube_ab_mlx(tok_a, tok_b, valid)
        h_bb, key_ok = self.backbone.encode(ta_h, tb_h, tok_c, gaia_p, times, coords, is_outer, valid, pred_mask=None)
        h_p = mnn.silu(self.pre_proj(self.pre_norm(h_bb))).astype(dt)

        # 2. Fuse World-Model context + 100% RAW un-crushed A + B + C + Gaia + is_outer across ALL S=89 tokens!
        ta_raw = mx.clip(tok_a.astype(mx.float32), -30.0, 30.0).astype(dt)
        tb_raw = mx.clip(tok_b.astype(mx.float32), -40.0, 40.0).astype(dt)
        tc_raw = mx.clip(tok_c.astype(mx.float32), -30.0, 30.0).astype(dt)
        tb_full = mx.concatenate([tb_raw, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        tc_full = mx.concatenate([tc_raw, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        gp_full = mx.concatenate(
            [mx.broadcast_to(gaia_p[:, None, :, :], (B, L, n_core, 2)), mx.zeros((B, L, pad_s, 2), dtype=dt)], axis=2
        )
        io_f = mx.broadcast_to(is_outer.astype(dt)[:, None, :, None], (B, L, S, 1))

        h = self.fuse_l1(self.fuse_drop(mnn.silu(self.fuse_norm(self.fuse_l0(
            mx.concatenate([h_p, ta_raw, tb_full, tc_full, gp_full, io_f], axis=-1)
        ))))).astype(mx.float32)

        c_in = h[:, :, :n_core, :].reshape(B * L, 9, 9, dh)
        c_delta = self.psf_c1(mnn.silu(self.psf_c0(c_in))).reshape(B, L, n_core, dh)
        h = mx.concatenate([h[:, :, :n_core, :] + c_delta, h[:, :, n_core:, :]], axis=2)

        # 3. 3-Layer Full S=89 x L=128 Differential Attention Head (subtracts correlated noise!)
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
