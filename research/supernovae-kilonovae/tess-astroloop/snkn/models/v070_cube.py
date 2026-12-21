"""AstroLoop-SNKN v0.7.0: Multi-Stream Cross-Sector + Gaia Spatial Prior + Multi-Class/Physics 3D Model.

Folds all accelerated v0.7/v0.8 capabilities directly into a unified, warm-startable 3D architecture
on top of pretrained AstroLoopCube v0.6.0 (or AstroLoop-SNKN-Cube v0.6.1):
  - Stream A (10-feat): Pretrained AstroLoopCube v0.6.0 CPM-deshifted counterfactual + uncertainty
  - Stream B (3-feat):  Un-CPM-subtracted, first-difference-noise-normalized 2nd-order deshifted core
  - Stream C (3-feat):  Cross-sector WCS-aligned quiet-reference difference + reference RMS + availability mask
  - Spatial Priors (2-feat): 2D Gaia DR3 foreground-star PSF density + Gaia VARIABLE mask (strictly sign-invariant!)
  - Multi-Task Heads:
      * Calibrated, bounded event logit (prevents single-outlier 1% FAR threshold inflation!)
      * 3D (t, y, x) pixel-time localization logits
      * 8-class astrophysical transient type logits:
          [0: Quiet/Artifact, 1: SN Ia, 2: SN II/IIP, 3: SN Ibc/SLSN,
           4: Fast KN/FBOT, 5: AGN/TDE, 6: Variable Star, 7: Flare/Asteroid]
      * Physical parameter regression head: [rise_log_days, fade_log_days, peak_mag_norm]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D
from .loop_cube import AstroLoopCube, SpatiotemporalLoopBlock

TRANSIENT_CLASSES_V070 = (
    "quiet_artifact",
    "sn_ia",
    "sn_ii",
    "sn_ibc_slsn",
    "fast_kn_fbot",
    "agn_tde",
    "var_star",
    "flare_asteroid",
)


@dataclass
class SNKNCubeV070Output:
    event_logit: torch.Tensor  # (B,) bounded detection logit
    st_logits: torch.Tensor  # (B, L, 81) 3D (t, y, x) localization logits
    type_logits: torch.Tensor  # (B, 8) multi-class astrophysical typing logits
    phys_params: torch.Tensor  # (B, 3) [log1p(rise_d), log1p(fade_d), (peak_mag - 17.5)/2.0]


class AstroLoopSNKNCubeV070(nn.Module):
    """Next-Gen v0.7.0 3D Spatiotemporal Transient Hunter + Classifier + Physics Estimator."""

    def __init__(
        self,
        backbone: AstroLoopCube,
        d_head: int = 160,
        n_heads: int = 4,
        n_layers: int = 3,
        n_classes: int = 8,
        dropout: float = 0.12,
        logit_cap: float = 8.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_head = d_head
        self.n_classes = n_classes
        self.logit_cap = float(logit_cap)
        D_pre = backbone.cfg.d_model
        F_in = backbone.cfg.token_features

        self.pre_proj = nn.Sequential(RMSNorm(D_pre), nn.Linear(D_pre, 64), nn.SiLU())
        # Per (t, s): [64 pre_h + 2 cf_3d + F_in Stream-A + 3 Stream-B + 3 Stream-C (cross-sec) + 2 Gaia priors + 1 is_outer]
        fuse_in = 64 + 2 + F_in + 3 + 3 + 2 + 1
        self.fuse_proj = nn.Sequential(
            nn.Linear(fuse_in, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
        )
        rope_dim = (d_head // n_heads) // 2
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.15, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=d_head,
                    n_heads=n_heads,
                    ffn_mult=8.0 / 3.0,
                    layer_idx=i + 1,
                    dropout=dropout,
                    use_diff_attn=True,
                )
                for i in range(n_layers)
            ]
        )
        self.head_norm = RMSNorm(d_head)
        self.st_head = nn.Linear(d_head, 1)
        self.pool_head = nn.Sequential(nn.Linear(d_head + 2, 64), nn.SiLU(), nn.Linear(64, 1))
        self.type_head = nn.Sequential(nn.Linear(d_head + 2, 64), nn.SiLU(), nn.Linear(64, n_classes))
        self.phys_head = nn.Sequential(nn.Linear(d_head + 2, 64), nn.SiLU(), nn.Linear(64, 3))

    def freeze_backbone(self, unfreeze_coda_layers: int = 0) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_coda_layers > 0:
            for blk in list(self.backbone.coda)[-unfreeze_coda_layers:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.final_norm.parameters():
                p.requires_grad = True
            for p in self.backbone.head.parameters():
                p.requires_grad = True

    def forward(
        self,
        tok_a: torch.Tensor,  # (B, L, 89, 10) Stream A
        tok_b_core: torch.Tensor,  # (B, L, 81, 3) Stream B (un-CPM deshifted)
        times: torch.Tensor,  # (B, L)
        coords: torch.Tensor,  # (B, 89, 2)
        is_outer: torch.Tensor,  # (B, 89)
        valid: torch.Tensor,  # (B, L)
        tok_c_core: torch.Tensor | None = None,  # (B, L, 81, 3) optional Stream C (cross-sector static ref)
        gaia_prior_core: torch.Tensor | None = None,  # (B, 81, 2) optional Gaia DR3 foreground/var 2D prior
    ) -> SNKNCubeV070Output:
        B, L, S, _ = tok_a.shape
        n_core = tok_b_core.shape[2]

        # Full-core counterfactual from pretrained AstroLoopCube backbone
        tok_masked = tok_a.clone()
        tok_masked[:, :, :n_core, 0] = 0.0
        pm = torch.zeros((B, L, S), device=tok_a.device, dtype=tok_a.dtype)
        pm[:, :, :n_core] = valid.unsqueeze(-1)
        out_bb = self.backbone(
            tok_in=tok_masked,
            times=times,
            coords=coords,
            is_outer=is_outer,
            valid=valid,
            pred_mask=pm,
            n_loops=1,
            return_all_steps=False,
        )
        sig = torch.exp(out_bb.log_sigma).clamp(min=0.05)
        z_3d = ((tok_a[..., 0] - out_bb.mu) / sig).clamp(-25.0, 25.0)
        cf_3d = torch.stack([z_3d, out_bb.log_sigma], dim=-1)

        tok_b_full = torch.zeros((B, L, S, 3), device=tok_a.device, dtype=tok_a.dtype)
        tok_b_full[:, :, :n_core, :] = tok_b_core

        tok_c_full = torch.zeros((B, L, S, 3), device=tok_a.device, dtype=tok_a.dtype)
        if tok_c_core is not None:
            tok_c_full[:, :, :n_core, :] = tok_c_core.to(tok_a.dtype)

        gaia_full = torch.zeros((B, L, S, 2), device=tok_a.device, dtype=tok_a.dtype)
        if gaia_prior_core is not None:
            gaia_full[:, :, :n_core, :] = gaia_prior_core.to(tok_a.dtype).unsqueeze(1).expand(B, L, n_core, 2)

        outer_f = is_outer.to(tok_a.dtype).unsqueeze(1).unsqueeze(-1).expand(B, L, S, 1)

        h_p = self.pre_proj(out_bb.final_hidden)
        h = self.fuse_proj(torch.cat([h_p, cf_3d, tok_a, tok_b_full, tok_c_full, gaia_full, outer_f], dim=-1))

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
            h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        h = self.head_norm(h)

        h_core = h[:, :, :n_core, :]
        st_logits = self.st_head(h_core).squeeze(-1)
        v_core = key_ok.unsqueeze(-1).expand(B, L, n_core)
        st_masked = torch.where(v_core, st_logits, torch.full_like(st_logits, -30.0))

        flat_logits = st_masked.reshape(B, -1)
        st_max = flat_logits.max(dim=1).values
        st_lse = torch.logsumexp(flat_logits, dim=1) - float(np.log(max(L * n_core, 1)))
        att_w = torch.softmax(flat_logits, dim=1)
        h_pool = torch.sum(h_core.reshape(B, L * n_core, -1) * att_w.unsqueeze(-1), dim=1)
        feat_pool = torch.cat([h_pool, st_max.unsqueeze(-1), st_lse.unsqueeze(-1)], dim=-1)

        # Soft-bounded event logit prevents single outlier negatives from inflating 1% FAR threshold!
        raw_logit = self.pool_head(feat_pool).squeeze(-1)
        event_logit = self.logit_cap * torch.tanh(raw_logit / self.logit_cap)
        type_logits = self.type_head(feat_pool)
        phys_params = self.phys_head(feat_pool)
        return SNKNCubeV070Output(
            event_logit=event_logit,
            st_logits=st_logits,
            type_logits=type_logits,
            phys_params=phys_params,
        )
