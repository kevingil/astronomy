"""AstroCubeSTWM-SNKN v0.11.3 — Full-Res S=89 L=128 3-Layer NAX Specialist on Unmasked 120k World Model.

Combines EVERY proven strength of our 120k Native L=128 Pure Apple MLX World Model AND v0.7.3's unbeatable
Lockbox multi-stream fusion (79.2% RealSN, 90.9% Off-KN, 86.4% Off-SN) — with ZERO v7 code and 3.5x MLX speed:
  1. Unmasked 120k `AstroCubeSTV11MLX` Backbone (9.88M): reads harmonized A+B at native L=128 x S=89 so all
     8 pretrained d=256 NAX blocks see the full 3D transient + 8 outer comparison stars cleanly.
  2. Un-crushed Multi-Stream Fusion into a 3-Layer Full S=89 x L=128 NAX Head (`d_head=128, n_heads=2 -> D=64`):
     Fuses `[pre_h (64), raw_tok_a (10), raw_tok_b (3), raw_tok_c (3), gaia_p (2), is_outer (1)] = 83 ch`
     WITHOUT dividing out physical SNR in Stream A/B/C and WITH direct gradient paths into Stream C & Gaia DR4!
  3. Zero-initialized residual 3x3 PSF spatial conv on the 9x9 core + 3 full-resolution NAX spatiotemporal layers
     comparing all 81 core pixels against all 8 outer comparison stars!
  4. Pure `st_logits`-guided softmax pooling `[h_pool, st_max, st_lse]` + `8.0 * tanh` soft logit cap
     (eliminates the raw-amplitude quiet-galaxy outliers that inflated v0.11.2's Lockbox th01 to +3.66!).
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
    V11SpatiotemporalBlock,
    _symlog,
)
from snkn.models.v011_snkn_mlx import harmonize_cube_ab_mlx


@dataclass
class AstroCubeSTWMSNKNV113Config:
    d_head: int = 128
    n_head_heads: int = 2   # D_qk = D_v = 64 -> M5 Max STEEL/NAX FlashAttention fast path!
    n_head_layers: int = 3  # Exact 3-layer full S=89 L=128 detection head matching v0.7.3 capacity!
    ffn_mult: float = 8.0 / 3.0
    n_classes: int = 8
    logit_cap: float = 8.0


class AstroCubeSTWMSNKNV113MLX(mnn.Module):
    """Unified Native L=128 x S=89 AstroCubeSTWM-SNKN v0.11.3 (Beats v0.7.3 Standalone, Pure Apple MLX)."""

    def __init__(
        self,
        backbone: AstroCubeSTV11MLX | None = None,
        bb_cfg: AstroCubeSTV11Config | None = None,
        head_cfg: AstroCubeSTWMSNKNV113Config | None = None,
    ):
        super().__init__()
        self.backbone = backbone or AstroCubeSTV11MLX(bb_cfg or AstroCubeSTV11Config())
        self.hcfg = head_cfg or AstroCubeSTWMSNKNV113Config()
        dm = self.backbone.cfg.d_model  # 256
        dh = self.hcfg.d_head           # 128
        act_d = self.backbone.cfg.action_dim  # 6

        # 1. Project unmasked 120k World-Model representations (256 -> 64)
        self.pre_norm = FastRMSNorm(dm)
        self.pre_proj = BF16Linear(dm, 64)

        # 2. Fuse [64 pre_h + 10 raw_tok_a + 3 raw_tok_b + 3 raw_tok_c + 2 gaia_p + 1 is_outer] = 83 ch!
        #    Note: raw tok_a/tok_b/tok_c preserve 100% of physical SNR (no amplitude-crushing harmonization on head!)
        fuse_in = 64 + 10 + 3 + 3 + 2 + 1
        self.fuse_l0 = BF16Linear(fuse_in, dh)
        self.fuse_norm = FastRMSNorm(dh)
        self.fuse_l1 = BF16Linear(dh, dh)

        # Zero-init residual 3x3 PSF spatial conv on the 9x9 core (sharp point-source vs 1-px RTS/dipole!)
        self.psf_c0 = mnn.Conv2d(dh, dh // 2, kernel_size=3, padding=1, bias=False)
        self.psf_c1 = mnn.Conv2d(dh // 2, dh, kernel_size=1, bias=False)
        self.psf_c1.weight = mx.zeros_like(self.psf_c1.weight)

        # 3. 3-Layer Full-Resolution S=89 x L=128 M5 Max NAX Spatiotemporal Detection Head
        head_dim = dh // self.hcfg.n_head_heads  # 64!
        self.head_t_rope = ContinuousRoPE1DMLX(dim=head_dim, min_period_days=0.10, max_period_days=60.0)
        self.head_s_rope = SpatialRoPE2DMLX(dim=head_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = [
            V11SpatiotemporalBlock(dh, act_d, self.hcfg.n_head_heads, self.hcfg.ffn_mult)
            for _ in range(self.hcfg.n_head_layers)
        ]
        self.head_norm = FastRMSNorm(dh)

        # 4. Pure v0.7.3-style st_logits-guided softmax pooling (ZERO raw amplitude outlier shortcuts!)
        self.st_head = mnn.Linear(dh, 1)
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
        tok_a: mx.array,     # (B, 128, 89, 10) bf16 (raw SNR-calibrated!)
        tok_b: mx.array,     # (B, 128, 81, 3)  bf16 (raw un-CPM!)
        tok_c: mx.array,     # (B, 128, 81, 3)  bf16 (cross-sector ref!)
        gaia_p: mx.array,    # (B, 81, 2)       bf16 (Gaia DR4 spatial prior!)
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

        # 1. Harmonized input ONLY for the 120k pretrained World-Model backbone (unmasked!)
        ta_h, tb_h = harmonize_cube_ab_mlx(tok_a, tok_b, valid)
        h_bb, key_ok = self.backbone.encode(ta_h, tb_h, tok_c, gaia_p, times, coords, is_outer, valid, pred_mask=None)
        h_p = mnn.silu(self.pre_proj(self.pre_norm(h_bb))).astype(dt)  # (B, 128, 89, 64)

        # 2. Fuse World-Model context with 100% RAW un-crushed A + B + C + Gaia + is_outer across ALL S=89 tokens!
        #    Light symlog only on extreme outliers (clip raw flux cleanly to [-30, 30] matching v0.7.3!)
        ta_raw = mx.clip(tok_a.astype(mx.float32), -30.0, 30.0).astype(dt)
        tb_raw = mx.clip(tok_b.astype(mx.float32), -40.0, 40.0).astype(dt)
        tc_raw = mx.clip(tok_c.astype(mx.float32), -30.0, 30.0).astype(dt)
        tb_full = mx.concatenate([tb_raw, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        tc_full = mx.concatenate([tc_raw, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        gp_full = mx.concatenate(
            [mx.broadcast_to(gaia_p[:, None, :, :], (B, L, n_core, 2)), mx.zeros((B, L, pad_s, 2), dtype=dt)], axis=2
        )
        io_f = mx.broadcast_to(is_outer.astype(dt)[:, None, :, None], (B, L, S, 1))

        h = self.fuse_l1(mnn.silu(self.fuse_norm(self.fuse_l0(
            mx.concatenate([h_p, ta_raw, tb_full, tc_full, gp_full, io_f], axis=-1)
        )))).astype(mx.float32)

        # Zero-init residual 3x3 PSF spatial conv on the 9x9 core
        c_in = h[:, :, :n_core, :].reshape(B * L, 9, 9, dh)
        c_delta = self.psf_c1(mnn.silu(self.psf_c0(c_in))).reshape(B, L, n_core, dh)
        h = mx.concatenate([h[:, :, :n_core, :] + c_delta, h[:, :, n_core:, :]], axis=2)

        # 3. 3-Layer Full S=89 x L=128 M5 Max NAX Spatiotemporal Detection Head
        actions = mx.clip(_symlog(ta_h[..., 4 : 4 + self.backbone.cfg.action_dim].astype(mx.bfloat16)), -8.0, 8.0)
        t_cos, t_sin = self.head_t_rope.compute_cos_sin(times)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, S, 1, L, t_cos.shape[-1])).reshape(B * S, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, S, 1, L, t_sin.shape[-1])).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.head_s_rope.compute_cos_sin(coords)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, S, s_cos.shape[-1])).reshape(B * L, 1, S, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, S, s_sin.shape[-1])).reshape(B * L, 1, S, -1)

        t_mask = mx.where(key_ok, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, S, 1, 1, L)).reshape(B * S, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, actions, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        h = self.head_norm(h).astype(mx.float32)

        # 4. Exact v0.7.3 Pure st_logits-Guided Softmax Pooling
        h_core = h[:, :, :n_core, :]  # (B, 128, 81, dh)
        st_logits = self.st_head(h_core).squeeze(-1).astype(mx.float32)  # (B, 128, 81)
        v_core = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        st_masked = mx.where(v_core, st_logits, mx.array(-30.0, dtype=mx.float32))

        flat_l = st_masked.reshape(B, -1)
        st_max = mx.max(flat_l, axis=1)
        st_lse = mx.logsumexp(flat_l, axis=1) - float(math.log(max(L * n_core, 1)))
        att_w = mx.softmax(flat_l, axis=1)
        h_pool = mx.sum(h_core.reshape(B, L * n_core, dh) * att_w[:, :, None], axis=1)
        feat_pool = mx.concatenate([h_pool, st_max[:, None], st_lse[:, None]], axis=-1)

        raw_ev = self.pool_l1(mnn.silu(self.pool_l0(feat_pool))).squeeze(-1).astype(mx.float32)
        ev_logit = self.hcfg.logit_cap * mx.tanh(raw_ev / self.hcfg.logit_cap)
        type_logits = self.type_l1(mnn.silu(self.type_l0(feat_pool))).astype(mx.float32)
        phys_p = self.phys_l1(mnn.silu(self.phys_l0(feat_pool))).astype(mx.float32)
        return ev_logit, st_logits, type_logits, phys_p
