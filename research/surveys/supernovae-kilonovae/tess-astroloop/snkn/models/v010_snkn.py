"""AstroCubeST-SNKN v0.10.1 — Downstream SN/KN/LFBOT Detector on top of 120k AstroCubeST v0.10.0!

Combines:
  1. Core-masked zero-leakage Student-t counterfactual surprise from the 120k 9.25M d=256 8L QK-RMSNorm world model
  2. Lossless Dual-Scale (128->64 mean + 6 sub-bin peak-excess & Odd<->Even channels) skip residuals
  3. Native Villar Causal z_phys (192d, eRank >= 50) + st_loc_logits + aux_cls_logits fused cleanly into
     a 2-layer Spatiotemporal Diff-Attn detection head with 128-bin upsampled st_logits & 8-class Villar taxonomy!
  4. Drop-in compatible with CausalDisentangleWrapper (v0.10.2-CausalGRPO) & DualArchitectureEnsembleDetector!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config, DualScalePixelStemV10, QKNormDiffAttention
from .blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D, SwiGLU


class V10HeadBlock(nn.Module):
    """Spatiotemporal QK-RMSNorm Diff-Attn + SwiGLU block for AstroCubeST-SNKN v0.10.x detection head."""

    def __init__(self, d_model: int, n_heads: int = 4, layer_idx: int = 1, dropout: float = 0.05):
        super().__init__()
        self.t_norm = RMSNorm(d_model)
        self.s_norm = RMSNorm(d_model)
        self.f_norm = RMSNorm(d_model)
        self.t_attn = QKNormDiffAttention(d_model, n_heads, layer_idx=layer_idx, dropout=dropout)
        self.s_attn = QKNormDiffAttention(d_model, n_heads, layer_idx=layer_idx, dropout=dropout)
        self.ffn = SwiGLU(d_model, ffn_mult=8.0 / 3.0, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        t_rope: tuple[torch.Tensor, torch.Tensor],
        s_rope: tuple[torch.Tensor, torch.Tensor],
        t_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, S, D = h.shape
        xt = self.t_norm(h).permute(0, 2, 1, 3).reshape(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask).reshape(B, S, L, D).permute(0, 2, 1, 3)
        h = h + xt
        xs = self.s_norm(h).reshape(B * L, S, D)
        h = h + self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None).reshape(B, L, S, D)
        return h + self.ffn(self.f_norm(h))


@dataclass
class SNKNV010Output:
    event_logit: torch.Tensor
    st_logits: torch.Tensor
    type_logits: torch.Tensor
    phys_params: torch.Tensor
    z_phys: torch.Tensor
    z_inst: torch.Tensor


class AstroCubeSTSNKNV010(nn.Module):
    """v0.10.1 SN/KN/LFBOT Detector built on the 120k 2-Phase AstroCubeST v0.10.0 foundation model."""

    def __init__(self, backbone: AstroCubeSTV10, d_head: int = 128, n_head_layers: int = 2, n_classes: int = 8):
        super().__init__()
        self.backbone = backbone
        self.d_head = int(d_head)
        self.n_head_layers = int(n_head_layers)
        self.n_classes = int(n_classes)
        self._backbone_frozen = False

        d_bb = backbone.cfg.d_model  # 256
        self.pre_proj = nn.Sequential(RMSNorm(d_bb), nn.Linear(d_bb, d_head, bias=False))

        # Per-token fused features:
        #   h_pre (128) + surp_a/b/c (3) + ls_a/b (2) + bb_st_loc (1) + skip_a (10) + skip_b (3) + skip_c (3) + sub_ch (6) + gaia (2) = d_head + 30
        fuse_in = d_head + 30
        self.fuse_proj = nn.Sequential(nn.Linear(fuse_in, d_head), nn.SiLU(), RMSNorm(d_head))
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(d_head, d_head, kernel_size=3, padding=1, groups=4, bias=False),
            nn.SiLU(),
            nn.Conv2d(d_head, d_head, kernel_size=1, bias=False),
        )

        head_dim = d_head // 4
        rope_dim = head_dim // 2
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.12, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=32.0)
        self.head_blocks = nn.ModuleList(
            [V10HeadBlock(d_model=d_head, n_heads=4, layer_idx=i + 1, dropout=0.05) for i in range(n_head_layers)]
        )
        self.norm_out = RMSNorm(d_head)

        self.st_head = nn.Linear(d_head, 1)
        self.attn_pool = nn.Linear(d_head, 1)

        # Fuse pooled spatiotemporal features (2*d_head + 2) + native Villar Causal z_phys (192) + aux_cls (3)
        self.z_phys_proj = nn.Sequential(nn.LayerNorm(backbone.cfg.d_phys), nn.Linear(backbone.cfg.d_phys, 64), nn.SiLU())
        pool_dim = 2 * d_head + 2 + 64 + 3  # 325
        self.pool_dim = pool_dim
        self.ev_head = nn.Sequential(nn.LayerNorm(pool_dim), nn.Linear(pool_dim, 128), nn.SiLU(), nn.Linear(128, 1))
        self.type_head = nn.Sequential(nn.LayerNorm(pool_dim), nn.Linear(pool_dim, 96), nn.SiLU(), nn.Linear(96, n_classes))
        self.phys_head = nn.Sequential(nn.LayerNorm(pool_dim), nn.Linear(pool_dim, 64), nn.SiLU(), nn.Linear(64, 3))

    def freeze_backbone(self, unfreeze_last_layers: int = 2) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self._backbone_frozen = unfreeze_last_layers <= 0
        if unfreeze_last_layers > 0:
            for blk in self.backbone.blocks[-unfreeze_last_layers:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.final_norm.parameters():
                p.requires_grad = True
            for m in (
                self.backbone.psf_loc_conv,
                self.backbone.psf_temp_fast,
                self.backbone.psf_temp_slow,
                self.backbone.psf_temp_fuse,
                self.backbone.st_loc_head,
                self.backbone.phys_proj,
                self.backbone.aux_cls_head,
            ):
                for p in m.parameters():
                    p.requires_grad = True

    def forward(
        self,
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        tok_c_core: torch.Tensor | None = None,
        gaia_prior_core: torch.Tensor | None = None,
    ) -> SNKNV010Output:
        B, L_orig, S, _ = tok_a.shape
        n_core = 81
        dev, dt = tok_a.device, tok_a.dtype

        ta64, sb64, sc64, sub_ch, tm64, va64 = self.backbone.stem.compress_dual_scale(tok_a, tok_b, tok_c_core, times, valid)
        L = ta64.shape[1]

        # 1. Core-masked zero-leakage Student-t counterfactual pass (predicts quiet core purely from outer stars + telemetry!)
        pm_core = torch.zeros((B, L, S), device=dev, dtype=torch.float32)
        pm_core[:, :, :n_core] = va64.unsqueeze(-1).float()
        with torch.no_grad():
            o_cf = self.backbone.encode_and_predict(
                tok_a, tok_b, tok_c_core, times, coords, is_outer, valid, pred_mask=pm_core, grl_lambda=0.0
            )
            ls_a = o_cf.log_sig_a.float().clamp(-2.5, 2.8)
            ls_b = o_cf.log_sig_b.float().clamp(-2.5, 2.8)
            ls_c = o_cf.log_sig_c.float().clamp(-2.5, 2.8)
            tgt_a = DualScalePixelStemV10._symlog(ta64[:, :, :n_core, 0].float())
            tgt_b = DualScalePixelStemV10._symlog(sb64[:, :, :n_core, 0].float())
            tgt_c = DualScalePixelStemV10._symlog(sc64[:, :, :n_core, 0].float())
            surp_a = ((tgt_a - o_cf.mu_a.float()) * torch.exp(-ls_a)).clamp(-12.0, 12.0).to(dt)
            surp_b = ((tgt_b - o_cf.mu_b.float()) * torch.exp(-ls_b)).clamp(-12.0, 12.0).to(dt)
            c_ok = (sc64[:, :, :n_core, 2].float() > 0.5).float()
            surp_c = (((tgt_c - o_cf.mu_c.float()) * torch.exp(-ls_c)) * c_ok).clamp(-12.0, 12.0).to(dt)

        # 2. Unmasked v0.10.0 backbone pass -> rich 256d h_fin + Villar Causal z_phys + st_loc + aux_cls!
        if self._backbone_frozen:
            with torch.no_grad():
                o_u = self.backbone.encode_and_predict(
                    tok_a, tok_b, tok_c_core, times, coords, is_outer, valid, pred_mask=None, grl_lambda=0.0
                )
        else:
            o_u = self.backbone.encode_and_predict(
                tok_a, tok_b, tok_c_core, times, coords, is_outer, valid, pred_mask=None, grl_lambda=0.0
            )

        h_core = o_u.h_fin[:, :, :n_core, :]
        h_pre = self.pre_proj(h_core)
        skip_a = DualScalePixelStemV10._symlog(ta64[:, :, :n_core, :]).clamp(-8.0, 8.0)
        skip_b = DualScalePixelStemV10._symlog(sb64[:, :, :n_core, :]).clamp(-8.0, 8.0)
        skip_c = DualScalePixelStemV10._symlog(sc64[:, :, :n_core, :]).clamp(-8.0, 8.0)
        skip_sub = DualScalePixelStemV10._symlog(sub_ch[:, :, :n_core, :]).clamp(-8.0, 8.0)
        bb_loc = o_u.st_loc_logits.clamp(-12.0, 12.0).to(dt)

        if gaia_prior_core is None:
            gp = torch.zeros((B, L, n_core, 2), device=dev, dtype=dt)
        else:
            gp_in = gaia_prior_core.to(device=dev, dtype=dt)[..., :2]
            if gp_in.shape[-1] < 2:
                gp_in = F.pad(gp_in, (0, 2 - gp_in.shape[-1]))
            gp = gp_in.unsqueeze(1).expand(B, L, n_core, 2)

        fused = torch.cat(
            [
                h_pre,
                surp_a.unsqueeze(-1),
                surp_b.unsqueeze(-1),
                surp_c.unsqueeze(-1),
                ls_a.to(dt).unsqueeze(-1),
                ls_b.to(dt).unsqueeze(-1),
                bb_loc.unsqueeze(-1),
                skip_a,
                skip_b,
                skip_c,
                skip_sub,
                gp,
            ],
            dim=-1,
        )
        h = self.fuse_proj(fused)
        hs = h.reshape(B * L, 9, 9, self.d_head).permute(0, 3, 1, 2)
        h = h + self.spatial_conv(hs).permute(0, 2, 3, 1).reshape(B, L, n_core, self.d_head)

        t_cos, t_sin = self.t_rope.compute_cos_sin(tm64)
        t_cos = t_cos.unsqueeze(1).expand(B, n_core, 1, L, -1).reshape(B * n_core, 1, L, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, n_core, 1, L, -1).reshape(B * n_core, 1, L, -1)
        coords_c = coords[:, :n_core, :]
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords_c)
        s_cos = s_cos.unsqueeze(1).expand(B, L, 1, n_core, -1).reshape(B * L, 1, n_core, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L, 1, n_core, -1).reshape(B * L, 1, n_core, -1)

        key_ok = va64 > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, n_core, L).reshape(B * n_core, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        h = self.norm_out(h)

        st_logits_64 = self.st_head(h).squeeze(-1)
        v_m = key_ok.unsqueeze(-1).expand(B, L, n_core)
        st_masked = st_logits_64.masked_fill(~v_m, -30.0)
        st_max = st_masked.amax(dim=(1, 2))
        st_lse = torch.logsumexp(st_masked.reshape(B, -1), dim=-1) - float(np.log(max(L * n_core, 1)))

        att_w = self.attn_pool(h).squeeze(-1).masked_fill(~v_m, -30.0)
        att_p = torch.softmax(att_w.reshape(B, -1), dim=-1)
        h_flat = h.reshape(B, L * n_core, self.d_head)
        h_att = torch.bmm(att_p.unsqueeze(1), h_flat).squeeze(1)
        h_max = h_flat.masked_fill(~v_m.reshape(B, L * n_core, 1), -1e4).amax(dim=1)

        zp_feat = self.z_phys_proj(o_u.z_phys.float()).to(h_att.dtype)
        aux_feat = o_u.aux_cls_logits.clamp(-10.0, 10.0).to(h_att.dtype)
        feat_pool = torch.cat(
            [h_att, h_max, st_max.unsqueeze(-1).to(h_att.dtype), st_lse.unsqueeze(-1).to(h_att.dtype), zp_feat, aux_feat],
            dim=-1,
        )

        event_logit = self.ev_head(feat_pool).squeeze(-1).float()
        type_logits = self.type_head(feat_pool)
        phys_params = self.phys_head(feat_pool)

        st_out = st_logits_64.repeat_interleave(2, dim=1) if (L_orig == 128 and L == 64) else st_logits_64
        return SNKNV010Output(
            event_logit=event_logit,
            st_logits=st_out,
            type_logits=type_logits,
            phys_params=phys_params,
            z_phys=o_u.z_phys.float(),
            z_inst=o_u.z_inst.float(),
        )


def load_v010_snkn(ckpt_path: Path, device: torch.device) -> AstroCubeSTSNKNV010:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = AstroCubeSTV10(AstroCubeSTV10Config(**ck["backbone_cfg"]))
    mdl = AstroCubeSTSNKNV010(bb, **ck["head_cfg"])
    mdl.load_state_dict(ck["state_dict"], strict=True)
    return mdl.to(device).eval()
