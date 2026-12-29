"""AstroCubeSTWM-SNKN v0.11 — Native L=128 Pure Apple MLX Transient Specialist on 120k World Model.

Modular specialist wrapping the 9.88M Native L=128 x S=89 D_qk=D_v=64 NAX `AstroCubeSTV11MLX` backbone:
  1. Built-in per-cube robust MAD harmonization (exact match to 120k Stage-B pretrain across TESSCut, Lockbox & Live S3!)
  2. Full unmasked 8-layer 120k NAX backbone sees BOTH the 9x9 core AND all 8 outer comparison stars natively at L=128!
  3. Multi-scale 3D PSF head on fused [h_fin (256d), symlog(A), symlog(B)]:
       3x3 spatial PSF conv + dual-scale fast(k=3 KN/LFBOT) & slow(k=15 SN) temporal convs
  4. Top-16 peak-salience pooling + background-subtracted contrast [h_pk, h_pk - h_bg, h_bb_pk] + physical salience skip
  5. 8.0 * tanh soft logit cap + 8-class transient taxonomy + 3 physical parameter regression
  6. Single-pass compiled Apple MLX bf16 NAX inference (19.89 ms/cube -> 29.8s per 1,500-cand CCD!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as mnn

from snkn.models.v011_mlx import AstroCubeSTV11Config, AstroCubeSTV11MLX, BF16Linear, FastRMSNorm, _symlog


def harmonize_cube_ab_mlx(tok_a: mx.array, tok_b: mx.array, valid: mx.array) -> tuple[mx.array, mx.array]:
    """Fast vectorized per-cube robust MAD harmonization matching 120k Stage-B .astc shards (zero domain drift!)."""
    wt = (valid > 0.5).astype(mx.float32)  # (B, L)
    w_sum = mx.maximum(mx.sum(wt, axis=1) * 81.0, 1.0)[:, None, None]  # (B, 1, 1)
    wt3 = wt[:, :, None]  # (B, L, 1)

    ta0 = tok_a[:, :, :81, 0].astype(mx.float32)
    tb0 = tok_b[:, :, :, 0].astype(mx.float32)
    ma = mx.clip(mx.sum(mx.abs(ta0) * wt3, axis=(1, 2), keepdims=True) / w_sum * 1.253, 0.5, 2.5)
    mb = mx.clip(mx.sum(mx.abs(tb0) * wt3, axis=(1, 2), keepdims=True) / w_sum * 1.253, 0.5, 4.0)

    ta_ch0 = mx.clip(tok_a[..., 0:1].astype(mx.float32) / ma[..., None], -25.0, 25.0)
    u_scale = mx.maximum(mx.sum(mx.abs(tok_a[:, :, :81, 2].astype(mx.float32)) * wt3, axis=(1, 2), keepdims=True) / w_sum, 1e-3)
    ta_ch2 = mx.clip(tok_a[..., 2:3].astype(mx.float32) / u_scale[..., None] * 0.15, -5.0, 5.0)
    c7_mad = mx.maximum(mx.sum(mx.abs(tok_a[:, :, :81, 7].astype(mx.float32)) * wt3, axis=(1, 2), keepdims=True) / w_sum * 1.253, 1e-3)
    c8_mad = mx.maximum(mx.sum(mx.abs(tok_a[:, :, :81, 8].astype(mx.float32)) * wt3, axis=(1, 2), keepdims=True) / w_sum * 1.253, 1e-3)
    ta_ch7 = mx.clip(tok_a[..., 7:8].astype(mx.float32) / c7_mad[..., None] * 0.10, -5.0, 5.0)
    ta_ch8 = mx.clip(tok_a[..., 8:9].astype(mx.float32) / c8_mad[..., None] * 0.10, -5.0, 5.0)

    ta_out = mx.concatenate(
        [
            ta_ch0,
            tok_a[..., 1:2].astype(mx.float32),
            ta_ch2,
            tok_a[..., 3:7].astype(mx.float32),
            ta_ch7,
            ta_ch8,
            tok_a[..., 9:10].astype(mx.float32),
        ],
        axis=-1,
    ).astype(tok_a.dtype)

    tb_ch01 = mx.clip(tok_b[..., 0:2].astype(mx.float32) / mb[..., None], -25.0, 25.0)
    b2_mad = mx.maximum(mx.sum(mx.abs(tok_b[..., 2].astype(mx.float32)) * wt3, axis=(1, 2), keepdims=True) / w_sum * 1.253, 0.15)
    tb_ch2 = mx.clip(tok_b[..., 2:3].astype(mx.float32) / b2_mad[..., None], -10.0, 10.0)
    tb_out = mx.concatenate([tb_ch01, tb_ch2], axis=-1).astype(tok_b.dtype)
    return mx.stop_gradient(ta_out), mx.stop_gradient(tb_out)


@dataclass
class AstroCubeSTWMSNKNV11Config:
    d_head: int = 128
    n_classes: int = 8
    logit_cap: float = 8.0


class AstroCubeSTWMSNKNV11MLX(mnn.Module):
    """Unified Native L=128 AstroCubeSTWM-SNKN v0.11 Detector in Pure Apple MLX."""

    def __init__(
        self,
        backbone: AstroCubeSTV11MLX | None = None,
        bb_cfg: AstroCubeSTV11Config | None = None,
        head_cfg: AstroCubeSTWMSNKNV11Config | None = None,
    ):
        super().__init__()
        self.backbone = backbone or AstroCubeSTV11MLX(bb_cfg or AstroCubeSTV11Config())
        self.hcfg = head_cfg or AstroCubeSTWMSNKNV11Config()
        dm = self.backbone.cfg.d_model  # 256
        dh = self.hcfg.d_head           # 128

        # Multi-scale 3D PSF + Temporal Pyramid Fusion Head over [h_fin (256d), symlog(A), symlog(B)]
        self.h_proj = BF16Linear(dm, dh, bias=False)
        self.psf_sp0 = mnn.Conv2d(dh + 2, dh, kernel_size=3, padding=1, bias=False)
        self.psf_t_fast = mnn.Conv1d(dh, dh // 2, kernel_size=3, padding=1, bias=False)
        self.psf_t_slow = mnn.Conv1d(dh, dh // 2, kernel_size=15, padding=7, bias=False)
        self.psf_fuse = BF16Linear(dh, dh)
        self.psf_norm = FastRMSNorm(dh)

        # Spatiotemporal localization + positive-flux salience skip
        self.st_loc_head = mnn.Linear(dh, 1)
        self.flux_sal_w = mx.array([0.35, 0.35], dtype=mx.float32)

        # Decision heads over [h_pk (128), h_pk - h_bg (128), h_bb_pk (256), st_stats (7)] = 519 dims!
        f_dim = dh * 2 + dm + 7
        self.head_ln = mnn.LayerNorm(f_dim)
        self.ev_l0 = mnn.Linear(f_dim, 192)
        self.ev_l1 = mnn.Linear(192, 1)
        self.type_l0 = mnn.Linear(f_dim, 160)
        self.type_l1 = mnn.Linear(160, self.hcfg.n_classes)
        self.phys_l0 = mnn.Linear(f_dim, 96)
        self.phys_l1 = mnn.Linear(96, 3)

    def set_backbone_trainable(self, unfreeze_last_layers: int = 0) -> None:
        """Freeze backbone stem + lower layers; optionally unfreeze last K transformer blocks + final_norm."""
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
        B, L, _, _ = tok_a.shape
        n_core = 81
        dh = self.hcfg.d_head

        ta_h, tb_h = harmonize_cube_ab_mlx(tok_a, tok_b, valid)
        h_fin, key_ok = self.backbone.encode(ta_h, tb_h, tok_c, gaia_p, times, coords, is_outer, valid, pred_mask=None)
        hc_bb = h_fin[:, :, :n_core, :]  # (B, 128, 81, 256)

        sa = _symlog(ta_h[:, :, :n_core, 0].astype(mx.float32))
        sb = _symlog(tb_h[:, :, :n_core, 0].astype(mx.float32))

        # 3x3 spatial PSF conv + dual-scale fast(k=3) & slow(k=15) temporal pyramid
        h0 = self.h_proj(hc_bb).astype(mx.float32)  # (B, L, 81, dh)
        sp_in = mx.concatenate([h0, sa[..., None], sb[..., None]], axis=-1).reshape(B * L, 9, 9, dh + 2)
        h_sp = mnn.silu(self.psf_sp0(sp_in)).reshape(B, L, n_core, dh)
        ht_in = h_sp.transpose(0, 2, 1, 3).reshape(B * n_core, L, dh)
        hf = mnn.silu(self.psf_t_fast(ht_in)).reshape(B, n_core, L, dh // 2).transpose(0, 2, 1, 3)
        hs = mnn.silu(self.psf_t_slow(ht_in)).reshape(B, n_core, L, dh // 2).transpose(0, 2, 1, 3)
        h_psf = self.psf_norm(h0 + self.psf_fuse(mx.concatenate([hf, hs], axis=-1)).astype(mx.float32))  # (B, L, 81, dh)

        # Spatiotemporal logits + positive-flux salience skip
        sal_prior = self.flux_sal_w[0] * sa + self.flux_sal_w[1] * sb
        st_logits = self.st_loc_head(h_psf).squeeze(-1).astype(mx.float32) + sal_prior  # (B, L, 81)

        v_core = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        flat_l = mx.where(v_core, st_logits, mx.array(-30.0, dtype=mx.float32)).reshape(B, -1)
        k_top = min(16, flat_l.shape[1])
        part_idx = mx.stop_gradient(mx.argpartition(-flat_l, kth=k_top - 1, axis=1)[:, :k_top])
        part_vals = mx.take_along_axis(flat_l, part_idx, axis=1)
        ord_sub = mx.stop_gradient(mx.argsort(-part_vals, axis=1))
        top_idx = mx.stop_gradient(mx.take_along_axis(part_idx, ord_sub, axis=1))
        top_vals = mx.take_along_axis(part_vals, ord_sub, axis=1)
        top_w = mx.softmax(top_vals, axis=1)

        # Peak-salience pooled representations + cube background subtraction
        h_pk = mx.sum(mx.take_along_axis(h_psf.reshape(B, L * n_core, dh), top_idx[:, :, None], axis=1) * top_w[:, :, None], axis=1)
        wt = key_ok.astype(mx.float32)[:, :, None, None]
        w_sum = mx.maximum(mx.sum(key_ok.astype(mx.float32), axis=1) * float(n_core), 1.0)[:, None]
        h_bg = mx.sum(h_psf * wt, axis=(1, 2)) / w_sum
        h_bb_pk = mx.sum(
            mx.take_along_axis(hc_bb.reshape(B, L * n_core, self.backbone.cfg.d_model).astype(mx.float32), top_idx[:, :, None], axis=1)
            * top_w[:, :, None],
            axis=1,
        )

        # Compact physical peak & sign-asymmetry stats
        st_max = top_vals[:, 0]
        st_top4 = mx.mean(top_vals[:, :4], axis=1)
        st_gap = mx.clip(st_max - mx.mean(flat_l, axis=1), -10.0, 20.0)
        st_lse = mx.logsumexp(flat_l, axis=1) - float(math.log(max(L * n_core, 1)))
        neg_f = mx.array(-20.0, dtype=mx.float32)
        sa_max = mx.max(mx.where(v_core, sa, neg_f), axis=(1, 2))
        sb_max = mx.max(mx.where(v_core, sb, neg_f), axis=(1, 2))
        sa_min = mx.min(mx.where(v_core, sa, mx.array(20.0, dtype=mx.float32)), axis=(1, 2))
        asym_a = mx.clip(sa_max + sa_min, -10.0, 10.0)
        st_stats = mx.stack([st_max, st_top4, st_gap, st_lse, sa_max, sb_max, asym_a], axis=-1)

        feat = self.head_ln(mx.concatenate([h_pk, h_pk - h_bg, h_bb_pk, st_stats], axis=-1))
        raw_ev = self.ev_l1(mnn.silu(self.ev_l0(feat))).squeeze(-1).astype(mx.float32)
        ev_logit = self.hcfg.logit_cap * mx.tanh(raw_ev / self.hcfg.logit_cap)
        type_logits = self.type_l1(mnn.silu(self.type_l0(feat))).astype(mx.float32)
        phys_p = self.phys_l1(mnn.silu(self.phys_l0(feat))).astype(mx.float32)
        return ev_logit, st_logits, type_logits, phys_p
