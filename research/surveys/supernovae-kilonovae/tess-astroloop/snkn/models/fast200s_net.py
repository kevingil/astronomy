"""AstroLoop v0.7.1: Native 200-Second Fast-Transient Neural Branch (Shock Breakouts & GRB Afterglows).

Closes reflection `gap_v070_native_200s_fast_branch` and directly models `artifact_post_orbit_gap_settling`:
Operates on peak-centered (L=256, C=32) native 200s/600s zoom tensors covering ±12 hours around a
candidate peak (5x5 pixel grid + outer comparison stars + sky/dSky + post-orbit-gap thermal settling timer).

Classes (4):
  0: artifact_gap_glint  (cosmic ray, Earthshine glint, post-orbit-gap thermal step)
  1: mdwarf_flare        (Galactic M-dwarf stellar flare: FRED rise <15m, FWHM <45m)
  2: sbo_grb_afterglow   (Extragalactic Shock Breakout / Orphan GRB Optical Afterglow / FBOT: 45m-12h)
  3: slow_sn_kn          (Rising/plateau supernova or kilonova >12h)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .blocks import ContinuousRoPE1D, LoopTransformerBlock, RMSNorm

FAST200S_CLASSES = (
    "artifact_gap_glint",
    "mdwarf_flare",
    "sbo_grb_afterglow",
    "slow_sn_kn",
)


@dataclass
class Fast200sOutput:
    sbo_event_logit: torch.Tensor  # (B,) bounded logit for genuine extragalactic fast transient (SBO/GRB/FBOT)
    class_logits: torch.Tensor  # (B, 4)
    morph_pred: torch.Tensor  # (B, 3) [log1p(rise_min), log1p(fwhm_min), log1p(fade_min)]
    time_logits: torch.Tensor  # (B, L) per-bin localization logits


class AstroFast200sNet(nn.Module):
    """Compact Differential-Attention Transformer for native 200s/600s ±12h fast-transient zoom cubes."""

    def __init__(
        self,
        in_channels: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.10,
        logit_cap: float = 8.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.logit_cap = float(logit_cap)

        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        # Continuous RoPE tuned for 7-minute to 2-day fast-transient timescales!
        rope_dim = (d_model // n_heads) // 2
        self.rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.004, max_period_days=2.0)
        self.blocks = nn.ModuleList(
            [
                LoopTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=8.0 / 3.0,
                    layer_idx=i + 1,
                    dropout=dropout,
                    use_diff_attn=True,
                )
                for i in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.time_head = nn.Linear(d_model, 1)
        self.attn_pool = nn.Linear(d_model, 1)
        self.sbo_head = nn.Sequential(nn.Linear(d_model + 2, 64), nn.SiLU(), nn.Linear(64, 1))
        self.class_head = nn.Sequential(nn.Linear(d_model + 2, 64), nn.SiLU(), nn.Linear(64, len(FAST200S_CLASSES)))
        self.morph_head = nn.Sequential(nn.Linear(d_model + 2, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(
        self,
        x: torch.Tensor,  # (B, L, 32)
        times: torch.Tensor,  # (B, L) relative days in [-0.5, +0.5]
        valid: torch.Tensor,  # (B, L) 0/1 mask
    ) -> Fast200sOutput:
        B, L, _ = x.shape
        h = self.in_proj(x)
        cos_sin = self.rope.compute_cos_sin(times)

        key_ok = valid > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        amask = key_ok.unsqueeze(1).unsqueeze(2).expand(B, 1, L, L)

        for blk in self.blocks:
            h = blk(h, rope_cos_sin=cos_sin, attn_mask=amask)
        h = self.final_norm(h)

        time_logits = self.time_head(h).squeeze(-1)
        t_masked = torch.where(key_ok, time_logits, torch.full_like(time_logits, -30.0))
        a_log = self.attn_pool(h).squeeze(-1).masked_fill(~key_ok, -30.0)
        a_w = torch.softmax(a_log, dim=-1)
        pooled = torch.sum(h * a_w.unsqueeze(-1), dim=1)

        t_max = t_masked.max(dim=1).values
        t_p90 = torch.quantile(t_masked.float(), 0.90, dim=1).to(h.dtype)
        feat = torch.cat([pooled, t_max.unsqueeze(-1), t_p90.unsqueeze(-1)], dim=-1)

        raw_sbo = self.sbo_head(feat).squeeze(-1)
        sbo_logit = self.logit_cap * torch.tanh(raw_sbo / self.logit_cap)
        cls_logits = self.class_head(feat)
        morph = self.morph_head(feat)
        return Fast200sOutput(
            sbo_event_logit=sbo_logit,
            class_logits=cls_logits,
            morph_pred=morph,
            time_logits=time_logits,
        )
