"""AstroCubeST-SNKN v0.10.4 — Unblindfolded 120k Foundation Detector (8L d=256 p1_best + 2L L=128 S=89 QK-Norm Head)!

Fixes the critical OOD blindfold bug discovered empirically on v0.10.3:
  - v0.10.0 Stage-B (120k p1_best, val_nll_b=-2.131) was pretrained with 12% block / 50% Odd-Even masking —
    NEVER 100%-masked cores. Blindfolding all 81 core pixels in v0.10.3 dropped p1_best's zero-shot probe to
    0.4954 (coin-flip!), leaving only a random 3L head to learn everything from scratch.
  - v0.10.4 REMOVES THE BLINDFOLD (pred_mask=None): all 8 pretrained layers (d=256, 9.25M params) directly read
    the full visible 9x9 core + 8 outer comparison stars + 6 lossless dual-scale peak/Odd-Even channels + telemetry
    AdaLN-Zero, then fuse their 256d features + learned heteroscedastic uncertainty (log_sig_a/b/c) with full-res
    L=128 x S=89 raw Streams A/B/C + Gaia priors inside a 2-layer d=160 QK-RMSNorm Diff-Attn + 3x3 PSF head
    (10 total spatiotemporal layers seeing the transient!), strictly st_logits-guided pooling + 8.0*tanh logit cap!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config, DualScalePixelStemV10
from .blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D
from .v0103_snkn import SNKNV0103Output, V0103HeadBlock


class AstroCubeSTSNKNV0104(nn.Module):
    """v0.10.4 Unblindfolded 120k Foundation SN/KN/LFBOT Detector (10 spatiotemporal layers on full S=89)."""

    def __init__(
        self,
        backbone: AstroCubeSTV10,
        d_head: int = 160,
        n_heads: int = 4,
        n_head_layers: int = 2,
        n_classes: int = 8,
        dropout: float = 0.10,
        logit_cap: float = 8.0,
        grad_checkpoint: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_head = int(d_head)
        self.n_heads = int(n_heads)
        self.n_head_layers = int(n_head_layers)
        self.n_classes = int(n_classes)
        self.logit_cap = float(logit_cap)
        self.grad_checkpoint = bool(grad_checkpoint)
        self._backbone_frozen = False

        d_bb = backbone.cfg.d_model  # 256
        f_a = backbone.cfg.stream_a_ch  # 10

        # Richer 96d projection of UNBLINDFOLDED 120k p1_best representations across ALL S=89 tokens!
        self.pre_proj = nn.Sequential(RMSNorm(d_bb), nn.Linear(d_bb, 96, bias=False), nn.SiLU())

        # Per (t=128, s=89) fused features:
        #   96 pre_h + 6 (res_a/b/c + ls_a/b/c) + 10 raw tok_a + 3 raw tok_b + 3 raw tok_c + 2 gaia + 1 is_outer = 121
        fuse_in = 96 + 6 + f_a + 3 + 3 + 2 + 1
        self.fuse_proj = nn.Sequential(
            nn.Linear(fuse_in, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
        )
        # Residual 3x3 PSF spatial conv on the 9x9 core
        self.core_psf_conv = nn.Sequential(
            nn.Conv2d(d_head, d_head, kernel_size=3, padding=1, groups=4, bias=False),
            nn.SiLU(),
            nn.Conv2d(d_head, d_head, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.core_psf_conv[-1].weight)

        rope_dim = (d_head // n_heads) // 2
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.15, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = nn.ModuleList(
            [V0103HeadBlock(d_model=d_head, n_heads=n_heads, layer_idx=i + 1, dropout=dropout) for i in range(n_head_layers)]
        )
        self.head_norm = RMSNorm(d_head)

        self.st_head = nn.Linear(d_head, 1)
        self.pool_head = nn.Sequential(nn.Linear(d_head + 2, 96), nn.SiLU(), nn.Linear(96, 1))
        self.type_head = nn.Sequential(nn.Linear(d_head + 2, 96), nn.SiLU(), nn.Linear(96, n_classes))
        self.phys_head = nn.Sequential(nn.Linear(d_head + 2, 64), nn.SiLU(), nn.Linear(64, 3))

    def freeze_backbone(self, unfreeze_last_layers: int = 4) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self._backbone_frozen = unfreeze_last_layers <= 0
        if unfreeze_last_layers > 0:
            for blk in self.backbone.blocks[-unfreeze_last_layers:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.final_norm.parameters():
                p.requires_grad = True
            for head in (self.backbone.nll_head_a, self.backbone.nll_head_b, self.backbone.nll_head_c):
                for p in head.parameters():
                    p.requires_grad = True

    def _run_unblindfolded_backbone(
        self,
        tok_a: torch.Tensor,
        tok_b_core: torch.Tensor,
        tok_c_core: torch.Tensor | None,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run UNBLINDFOLDED 120k p1_best (pred_mask=None!) -> (h_vis [B,64,89,256], aux_6ch [B,64,89,6])."""
        B, L_orig, S, _ = tok_a.shape
        n_core = 81
        dev, dt = tok_a.device, tok_a.dtype

        ta64, sb64, sc64, sub_ch, tm64, va64 = self.backbone.stem.compress_dual_scale(tok_a, tok_b_core, tok_c_core, times, valid)
        L64 = ta64.shape[1]

        # ZERO BLINDFOLD: all 81 core pixels + 8 outer reference stars + 6 lossless dual-scale channels visible!
        h = self.backbone.stem(ta64, sb64, sc64, sub_ch, is_outer)
        actions = DualScalePixelStemV10._symlog(ta64[..., 4 : 4 + self.backbone.cfg.action_dim]).clamp(-8.0, 8.0)

        t_cos, t_sin = self.backbone.t_rope.compute_cos_sin(tm64)
        t_cos = t_cos.unsqueeze(1).expand(B, S, 1, L64, -1).reshape(B * S, 1, L64, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, S, 1, L64, -1).reshape(B * S, 1, L64, -1)
        s_cos, s_sin = self.backbone.s_rope.compute_cos_sin(coords)
        s_cos = s_cos.unsqueeze(1).expand(B, L64, 1, S, -1).reshape(B * L64, 1, S, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L64, 1, S, -1).reshape(B * L64, 1, S, -1)

        key_ok = va64 > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, S, L64).reshape(B * S, 1, 1, L64)

        for blk in self.backbone.blocks:
            if self.backbone.cfg.grad_checkpoint and self.training and h.requires_grad:
                h = _grad_ckpt(blk, h, actions, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                h = blk(h, actions, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        h_fin = self.backbone.final_norm(h)  # (B, 64, 89, 256)

        # Learned heteroscedastic uncertainty & innovation residuals from the 120k world model
        hc = h_fin[:, :, :n_core, :]
        pa = self.backbone.nll_head_a(hc); mu_a, ls_a = pa[..., 0].float(), pa[..., 1].float().clamp(-2.5, 2.8)
        pb = self.backbone.nll_head_b(hc); mu_b, ls_b = pb[..., 0].float(), pb[..., 1].float().clamp(-2.5, 2.8)
        pc = self.backbone.nll_head_c(hc); mu_c, ls_c = pc[..., 0].float(), pc[..., 1].float().clamp(-2.5, 2.8)

        tgt_a = DualScalePixelStemV10._symlog(ta64[:, :, :n_core, 0].float())
        tgt_b = DualScalePixelStemV10._symlog(sb64[:, :, :n_core, 0].float())
        tgt_c = DualScalePixelStemV10._symlog(sc64[:, :, :n_core, 0].float())
        c_ok = (sc64[:, :, :n_core, 2].float() > 0.5).float()

        res_a = ((tgt_a - mu_a) * torch.exp(-ls_a)).clamp(-18.0, 18.0)
        res_b = ((tgt_b - mu_b) * torch.exp(-ls_b)).clamp(-18.0, 18.0)
        res_c = (((tgt_c - mu_c) * torch.exp(-ls_c)) * c_ok).clamp(-18.0, 18.0)

        aux_core = torch.stack([res_a, res_b, res_c, ls_a, ls_b, ls_c * c_ok], dim=-1).to(dt)
        aux_full = torch.zeros((B, L64, S, 6), device=dev, dtype=dt)
        aux_full[:, :, :n_core, :] = aux_core
        return h_fin, aux_full

    def forward(
        self,
        tok_a: torch.Tensor,  # (B, 128, 89, 10)
        tok_b_core: torch.Tensor,  # (B, 128, 81, 3)
        times: torch.Tensor,  # (B, 128)
        coords: torch.Tensor,  # (B, 89, 2)
        is_outer: torch.Tensor,  # (B, 89)
        valid: torch.Tensor,  # (B, 128)
        tok_c_core: torch.Tensor | None = None,  # (B, 128, 81, 3)
        gaia_prior_core: torch.Tensor | None = None,  # (B, 81, 2)
    ) -> SNKNV0103Output:
        B, L, S, _ = tok_a.shape
        n_core = tok_b_core.shape[2]
        dev, dt = tok_a.device, tok_a.dtype

        if self._backbone_frozen:
            with torch.no_grad():
                h_bb_64, aux_64 = self._run_unblindfolded_backbone(tok_a, tok_b_core, tok_c_core, times, coords, is_outer, valid)
        else:
            h_bb_64, aux_64 = self._run_unblindfolded_backbone(tok_a, tok_b_core, tok_c_core, times, coords, is_outer, valid)

        if L == 128 and h_bb_64.shape[1] == 64:
            h_bb = h_bb_64.repeat_interleave(2, dim=1)
            aux_full = aux_64.repeat_interleave(2, dim=1)
        else:
            h_bb = h_bb_64
            aux_full = aux_64

        tok_b_full = torch.zeros((B, L, S, 3), device=dev, dtype=dt)
        tok_b_full[:, :, :n_core, :] = tok_b_core.to(dt)

        tok_c_full = torch.zeros((B, L, S, 3), device=dev, dtype=dt)
        if tok_c_core is not None:
            tok_c_full[:, :, :n_core, :] = tok_c_core.to(dt)

        gaia_full = torch.zeros((B, L, S, 2), device=dev, dtype=dt)
        if gaia_prior_core is not None:
            gp_in = gaia_prior_core.to(device=dev, dtype=dt)[..., :2]
            if gp_in.shape[-1] < 2:
                gp_in = F.pad(gp_in, (0, 2 - gp_in.shape[-1]))
            gaia_full[:, :, :n_core, :] = gp_in.unsqueeze(1).expand(B, L, n_core, 2)

        outer_f = is_outer.to(dt).unsqueeze(1).unsqueeze(-1).expand(B, L, S, 1)

        h_p = self.pre_proj(h_bb)
        h = self.fuse_proj(torch.cat([h_p, aux_full, tok_a, tok_b_full, tok_c_full, gaia_full, outer_f], dim=-1))

        hc_in = h[:, :, :n_core, :].reshape(B * L, 9, 9, self.d_head).permute(0, 3, 1, 2)
        hc_delta = self.core_psf_conv(hc_in).permute(0, 2, 3, 1).reshape(B, L, n_core, self.d_head)
        h = torch.cat([h[:, :, :n_core, :] + hc_delta, h[:, :, n_core:, :]], dim=2)

        t_cos, t_sin = self.t_rope.compute_cos_sin(times)
        t_cos = t_cos.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords)
        s_cos = s_cos.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)

        key_ok = valid > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, S, L).reshape(B * S, 1, 1, L)

        for blk in self.head_blocks:
            if self.grad_checkpoint and self.training and h.requires_grad:
                h = _grad_ckpt(blk, h, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        h = self.head_norm(h)

        h_core = h[:, :, :n_core, :]
        st_logits = self.st_head(h_core).squeeze(-1)  # (B, 128, 81)
        v_core = key_ok.unsqueeze(-1).expand(B, L, n_core)
        st_masked = torch.where(v_core, st_logits, torch.full_like(st_logits, -30.0))

        flat_logits = st_masked.reshape(B, -1)
        st_max = flat_logits.max(dim=1).values
        st_lse = torch.logsumexp(flat_logits, dim=1) - float(np.log(max(L * n_core, 1)))
        att_w = torch.softmax(flat_logits, dim=1)
        h_pool = torch.sum(h_core.reshape(B, L * n_core, -1) * att_w.unsqueeze(-1), dim=1)
        feat_pool = torch.cat([h_pool, st_max.unsqueeze(-1), st_lse.unsqueeze(-1)], dim=-1)

        raw_logit = self.pool_head(feat_pool).squeeze(-1)
        event_logit = self.logit_cap * torch.tanh(raw_logit / self.logit_cap)
        type_logits = self.type_head(feat_pool)
        phys_params = self.phys_head(feat_pool)

        return SNKNV0103Output(
            event_logit=event_logit.float(),
            st_logits=st_logits,
            type_logits=type_logits,
            phys_params=phys_params,
            h_pool=h_pool.float(),
        )


def load_v0104_snkn(ckpt_path: Path, device: torch.device) -> AstroCubeSTSNKNV0104:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb_cfg = AstroCubeSTV10Config(**ck["backbone_cfg"])
    bb = AstroCubeSTV10(bb_cfg)
    hcfg = ck.get("head_cfg", {"d_head": 160, "n_heads": 4, "n_head_layers": 2, "n_classes": 8})
    m = AstroCubeSTSNKNV0104(bb, **hcfg)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device).eval()
