"""AstroJEPA v0.8: Telemetry-Action-Conditioned Spatiotemporal JEPA World Model for TESS FFIs.

Synthesizes 2025-2026 JEPA breakthroughs with all AstroLoop v0.5-v0.7.2 discovery reflections:
  1. V-JEPA 2 & 2.1 (Meta FAIR, 2025-2026):
     - Continuous 1D Temporal RoPE (real elapsed days across downlink gaps & mixed cadences)
       + 2D Spatial RoPE (pixel dx, dy) with unique Differential-Attention layers (K=1).
     - Deep Self-Supervision: predicts multi-depth latent representations (mid + final encoder layers)
       capturing both 1-2 px local PSF/dipole geometry and orbit-scale temporal systematics.
     - Dense Predictive Loss: supervises both masked transient-scale blocks (3-15 d holes)
       AND visible context tokens for crisp spatiotemporal grounding.
  2. V-JEPA 2-AC (Action-Conditioned World Model adapted to telescope telemetry):
     - Camera/instrument telemetry (sky excess, dSky/dt, PSF width, post-orbit-gap timer,
       pointing/focus gradients, detector/strap geometry) acts as explicit "actions" via
       AdaLN-Zero modulation inside every predictor block: any latent state unexplained by
       the telescope's own telemetry actions is a genuine astrophysical anomaly.
  3. LeJEPA + SIGReg (LeCun & Balestriero, late 2025) & Dual Temporal-Batch Stability (MotionJEPA 2026):
     - Sketched Isotropic Gaussian Regularization (Epps-Pulley characteristic-function test
       along random 1D unit-sphere projections) applied globally AND within each cube's time
       axis — provably preventing both dimensional collapse and slow-feature suppression while
       calibrating quiet-sky latents to N(0, I) for extreme-tail anomaly scoring.
  4. Astro-JEPA (2026) Error-Aware Numeric Embedding (EANE) + Cross-Sector Reference Conditioning
     + Sign-Asymmetric (+flux vs -flux) Tail Energy Calibration.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D, SwiGLU
from .loop_cube import SpatiotemporalLoopBlock


@dataclass
class AstroJEPAConfig:
    """Configuration for AstroJEPA v0.8 Spatiotemporal Latent World Model."""

    token_features: int = 10  # Compatible with v0.6.0 10-feat shards (or expanded wide-field/cross-sec)
    action_dim: int = 6  # Telemetry channels [4..9] by default (orbit, sky, dSky/dt, psf_w, gap, strap/geom)
    d_model: int = 192
    d_latent: int = 128  # Per-depth latent dim (total multi-depth latent = 2 * d_latent)
    d_pred: int = 160
    n_heads: int = 6
    n_enc_layers: int = 6
    n_pred_layers: int = 3
    pred_heads: int = 4
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.05
    use_diff_attn: bool = True
    use_ema_target: bool = True  # EMA teacher + SIGReg (set False for pure single-encoder LeJEPA)
    grad_checkpoint: bool = True  # Cuts Apple Silicon MPS activation VRAM ~4x!
    sigreg_slices: int = 64
    sigreg_n_t: int = 17
    sigreg_t_max: float = 3.0
    dense_vis_weight: float = 0.25  # V-JEPA 2.1 dense loss weight on visible context tokens
    sigreg_global_weight: float = 0.08
    sigreg_temporal_weight: float = 0.04


class ErrorAwareNumericEmbedding(nn.Module):
    """v0.8.1 Symlog + Multi-Scale Fourier Error-Aware Numeric Embedding (Astro-JEPA 2026)
    with 3x3x2 Spatiotemporal PSF-Tubelet Stem (MR-JEPA / V-JEPA 2.1).

    Compresses raw 9x9xL pixel cubes into 3x3 PSF-matched spatial patch tubelets x (L/2) time bins
    + 8 outer comparison-star tubelets (544 tokens vs 5,696 = 10.5x speedup & native 3x3 PSF awareness,
    immediately separating 1-pixel cosmic-ray RTS hot pixels from real 2D optical PSFs at Layer 0!),
    plus an explicit static-sky register embedding (EO-JEPA / MotionJEPA) and symlog+Fourier dynamic range!
    """

    def __init__(self, in_features: int, d_model: int, action_start_idx: int = 4, core_size: int = 9, patch_size: int = 3, t_stride: int = 2):
        super().__init__()
        self.in_features = in_features
        self.action_start_idx = min(action_start_idx, max(1, in_features - 1))
        self.core_size = core_size
        self.patch_size = patch_size
        self.t_stride = t_stride
        self.n_fourier = 4
        # Fourier frequencies for signed symlog flux (resolves both 3-sigma faint SNe & 100-sigma bright events)
        self.register_buffer("f_freqs", torch.tensor([0.5, 1.5, 4.0, 10.0], dtype=torch.float32), persistent=False)
        enc_in = in_features + 2 * self.n_fourier  # original (symlog on ch 0) + 8 Fourier harmonics on flux
        # 2D PSF-matched Conv stem on 9x9 core: local 3x3 PSF filters -> strided 3x3 PSF patch tubelet!
        self.core_psf_conv = nn.Sequential(
            nn.Conv2d(enc_in * t_stride, d_model, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=patch_size, stride=patch_size, bias=False),
        )
        # Outer comparison-star tubelet projection (t_stride frames concatenated)
        self.outer_proj = nn.Linear(enc_in * t_stride, d_model, bias=False)
        # Explicit static-sky / host-morphology summary branch (EO-JEPA static register)
        self.static_proj = nn.Sequential(
            nn.Linear(in_features, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        err_dim = max(1, in_features - self.action_start_idx)
        self.err_gate = nn.Sequential(
            nn.Linear(err_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.outer_emb = nn.Embedding(2, d_model)
        self.norm = RMSNorm(d_model)

    def _enrich_flux(self, tok: torch.Tensor) -> torch.Tensor:
        # Symlog compression on signed flux residual (ch 0) + multi-scale sinusoidal Fourier features
        fl = tok[..., 0:1]
        sym = torch.sign(fl) * torch.log1p(fl.abs())
        ang = sym * self.f_freqs.to(tok.dtype).view(1, 1, 1, -1)
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return torch.cat([sym, tok[..., 1:], fourier], dim=-1)

    def tokenize_meta(
        self,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        pred_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Downsample times/coords/is_outer/valid/pred_mask identically to the 3x3x2 PSF-tubelet grid."""
        B, L = times.shape
        ts = self.t_stride
        L_p = L // ts
        t_use = times[:, : L_p * ts].reshape(B, L_p, ts).mean(dim=-1)
        v_use = valid[:, : L_p * ts].reshape(B, L_p, ts).amax(dim=-1)

        cs, ps = self.core_size, self.patch_size
        s_core = cs * cs
        gp = cs // ps  # 3 -> 9 core PSF patches
        c_core = coords[:, :s_core, :].reshape(B, cs, cs, 2)
        c_core_p = c_core.reshape(B, gp, ps, gp, ps, 2).mean(dim=(2, 4)).reshape(B, gp * gp, 2)
        c_out = coords[:, s_core:, :]
        coords_p = torch.cat([c_core_p, c_out], dim=1)

        is_out_p = torch.zeros((B, gp * gp + c_out.shape[1]), device=coords.device, dtype=torch.bool)
        is_out_p[:, gp * gp :] = True

        pm_p = None
        if pred_mask is not None:
            pm_t = pred_mask[:, : L_p * ts, :].reshape(B, L_p, ts, -1).amax(dim=2)  # (B, L_p, S)
            pm_core = pm_t[:, :, :s_core].reshape(B, L_p, gp, ps, gp, ps).amax(dim=(3, 5)).reshape(B, L_p, gp * gp)
            pm_out = pm_t[:, :, s_core:]
            pm_p = torch.cat([pm_core, pm_out], dim=-1)
        return t_use, coords_p, is_out_p, v_use, pm_p

    def pool_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Pool telemetry actions (B, L, S, A) onto the 3x3x2 tubelet grid (B, L/2, 9+S_out, A)."""
        B, L, S, A = actions.shape
        ts, cs, ps = self.t_stride, self.core_size, self.patch_size
        L_p = L // ts
        s_core = cs * cs
        gp = cs // ps
        a_t = actions[:, : L_p * ts].reshape(B, L_p, ts, S, A).mean(dim=2)
        a_core = a_t[:, :, :s_core].reshape(B, L_p, gp, ps, gp, ps, A).mean(dim=(3, 5)).reshape(B, L_p, gp * gp, A)
        a_out = a_t[:, :, s_core:]
        return torch.cat([a_core, a_out], dim=2)

    def forward(self, tok: torch.Tensor, is_outer: torch.Tensor) -> torch.Tensor:
        # tok: (B, L, S, F) -> (B, L/2, 9 + S_out, d_model)
        B, L, S, F_dim = tok.shape
        ts, cs, ps = self.t_stride, self.core_size, self.patch_size
        L_p = L // ts
        s_core = cs * cs
        gp = cs // ps
        tok_e = self._enrich_flux(tok[:, : L_p * ts])  # (B, L_p*ts, S, E)
        E = tok_e.shape[-1]

        # 1. Core 9x9 -> 3x3 PSF-matched tubelets via 2D Conv stem
        core_e = tok_e[:, :, :s_core, :].reshape(B, L_p, ts, cs, cs, E).permute(0, 1, 2, 5, 3, 4).reshape(B * L_p, ts * E, cs, cs)
        h_core = self.core_psf_conv(core_e).flatten(2).transpose(1, 2).reshape(B, L_p, gp * gp, -1)

        # 2. Outer comparison-star tubelets
        out_e = tok_e[:, :, s_core:, :].reshape(B, L_p, ts, S - s_core, E).permute(0, 1, 3, 2, 4).reshape(B, L_p, S - s_core, ts * E)
        h_out = self.outer_proj(out_e)
        h = torch.cat([h_core, h_out], dim=2)  # (B, L_p, S_p, D)

        # 3. Error-aware precision gate (EANE) on pooled telemetry
        err_raw = tok[:, : L_p * ts, :, self.action_start_idx :]
        err_p = self.pool_actions(err_raw)
        gate = 0.5 + self.err_gate(err_p)

        # 4. Static-sky register bias (time-averaged spatial context, prevents slow-feature suppression)
        tok_pool_s = self.pool_actions(tok[:, : L_p * ts])
        static_bias = self.static_proj(tok_pool_s.mean(dim=1, keepdim=True))

        is_out_p = torch.zeros((B, gp * gp + (S - s_core)), device=tok.device, dtype=torch.long)
        is_out_p[:, gp * gp :] = 1
        outer_e = self.outer_emb(is_out_p).unsqueeze(1)
        return self.norm(h * gate + 0.25 * static_bias + outer_e)


class TelemetryActionPredictorBlock(nn.Module):
    """V-JEPA 2-AC factorized spatiotemporal predictor block with AdaLN-Zero telemetry conditioning."""

    def __init__(
        self,
        d_pred: int,
        action_dim: int,
        n_heads: int = 4,
        ffn_mult: float = 8.0 / 3.0,
        layer_idx: int = 1,
        dropout: float = 0.05,
        use_diff_attn: bool = True,
    ):
        super().__init__()
        self.st_block = SpatiotemporalLoopBlock(
            d_model=d_pred,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            layer_idx=layer_idx,
            dropout=dropout,
            use_diff_attn=use_diff_attn,
        )
        # AdaLN-Zero FiLM conditioning from telescope telemetry actions (gamma, beta, residual gate)
        self.act_mlp = nn.Sequential(
            nn.Linear(action_dim, d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, 3 * d_pred),
        )
        # Zero-init final projection so predictor starts as clean identity-conditioned transformer
        nn.init.zeros_(self.act_mlp[-1].weight)
        nn.init.zeros_(self.act_mlp[-1].bias)
        self.post_norm = RMSNorm(d_pred)
        self.post_ffn = SwiGLU(d_pred, ffn_mult=ffn_mult, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,  # (B, L, S, D)
        actions: torch.Tensor,  # (B, L, S, A) or (B, L, 1, A)
        t_rope: tuple[torch.Tensor, torch.Tensor],
        s_rope: tuple[torch.Tensor, torch.Tensor],
        t_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gamma, beta, alpha = self.act_mlp(actions).chunk(3, dim=-1)
        h_mod = h * (1.0 + gamma.clamp(-2.0, 2.0)) + beta
        h_st = self.st_block(h_mod, t_rope=t_rope, s_rope=s_rope, t_attn_mask=t_attn_mask)
        h = h + (1.0 + torch.tanh(alpha)) * (h_st - h_mod)
        return h + self.post_ffn(self.post_norm(h))


class SIGRegLoss(nn.Module):
    """LeJEPA Sketched Isotropic Gaussian Regularization (Epps-Pulley test, LeCun & Balestriero 2025).

    Projects N-point D-dim embeddings onto M random unit vectors on the sphere and matches the
    empirical characteristic function phi_hat(t) = mean(exp(i t u)) against the exact standard
    Gaussian characteristic function exp(-t^2 / 2) under Gaussian quadrature weights w(t) = exp(-t^2 / 2).
    """

    def __init__(self, n_slices: int = 64, n_t: int = 17, t_max: float = 3.0):
        super().__init__()
        self.n_slices = int(n_slices)
        t_grid = torch.linspace(0.0, float(t_max), int(n_t))
        # Trapezoidal integration weights multiplied by standard Gaussian weight exp(-t^2 / 2)
        dt = float(t_max) / max(int(n_t) - 1, 1)
        trap = torch.full_like(t_grid, dt)
        trap[0] *= 0.5
        trap[-1] *= 0.5
        # Symmetric integral over [-t_max, t_max]: double positive side (t=0 counted once)
        trap[1:] *= 2.0
        gauss_cf = torch.exp(-0.5 * t_grid.pow(2))
        self.register_buffer("t_grid", t_grid, persistent=False)
        self.register_buffer("gauss_cf", gauss_cf, persistent=False)
        self.register_buffer("weights", trap * gauss_cf, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute Epps-Pulley SIGReg scalar loss on z of shape (N, D) with N >= 4."""
        zf = z.float()
        if zf.ndim > 2:
            zf = zf.reshape(-1, zf.shape[-1])
        N, D = zf.shape
        if N < 4:
            return zf.new_zeros(())

        # Random unit-sphere sketch directions A: (D, M)
        A = torch.randn((D, self.n_slices), device=zf.device, dtype=torch.float32)
        A = F.normalize(A, dim=0, eps=1e-6)
        proj = zf @ A  # (N, M)

        # Characteristic function evaluated on t_grid: (N, M, K)
        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        cos_mean = torch.cos(angles).mean(dim=0)  # (M, K)
        sin_mean = torch.sin(angles).mean(dim=0)  # (M, K)

        # Squared distance |phi_hat(t) - exp(-t^2 / 2)|^2 integrated over t, averaged over slices
        err2 = (cos_mean - self.gauss_cf.view(1, -1)).pow(2) + sin_mean.pow(2)
        ep_stat = (err2 * self.weights.view(1, -1)).sum(dim=-1).mean()
        return ep_stat


class AstroJEPAEncoder(nn.Module):
    """V-JEPA 2.1 Multi-Depth Spatiotemporal Differential-Attention Encoder."""

    def __init__(self, cfg: AstroJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = ErrorAwareNumericEmbedding(cfg.token_features, cfg.d_model)
        rope_dim = (cfg.d_model // cfg.n_heads) // (2 if cfg.use_diff_attn else 1)
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.12, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=32.0)

        self.blocks = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=i + 1,
                    dropout=cfg.dropout,
                    use_diff_attn=cfg.use_diff_attn,
                )
                for i in range(cfg.n_enc_layers)
            ]
        )
        self.mid_idx = max(0, cfg.n_enc_layers // 2 - 1)
        self.mid_norm = RMSNorm(cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model)
        # Multi-depth latent projections (mid-layer PSF/local + final-layer orbit/global)
        self.mid_proj = nn.Linear(cfg.d_model, cfg.d_latent, bias=False)
        self.final_proj = nn.Linear(cfg.d_model, cfg.d_latent, bias=False)

    def forward(
        self,
        tok: torch.Tensor,  # (B, L, S, F)
        times: torch.Tensor,  # (B, L)
        coords: torch.Tensor,  # (B, S, 2)
        is_outer: torch.Tensor,  # (B, S)
        valid: torch.Tensor,  # (B, L)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(tok, is_outer)
        t_p, c_p, _, v_p, _ = self.embed.tokenize_meta(times, coords, is_outer, valid)
        B, L_p, S_p, _ = h.shape

        t_cos, t_sin = self.t_rope.compute_cos_sin(t_p)
        t_cos = t_cos.unsqueeze(1).expand(B, S_p, 1, L_p, -1).reshape(B * S_p, 1, L_p, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, S_p, 1, L_p, -1).reshape(B * S_p, 1, L_p, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(c_p)
        s_cos = s_cos.unsqueeze(1).expand(B, L_p, 1, S_p, -1).reshape(B * L_p, 1, S_p, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L_p, 1, S_p, -1).reshape(B * L_p, 1, S_p, -1)

        key_ok = v_p > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, S_p, L_p).reshape(B * S_p, 1, 1, L_p)

        h_mid = None
        for i, blk in enumerate(self.blocks):
            if self.cfg.grad_checkpoint and self.training and h.requires_grad:
                h = _grad_ckpt(blk, h, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
            if i == self.mid_idx:
                h_mid = h

        h_mid = self.mid_norm(h_mid if h_mid is not None else h)
        h_fin = self.final_norm(h)
        # Concatenate multi-depth latents -> (B, L, S, 2 * d_latent)
        z = torch.cat([self.mid_proj(h_mid), self.final_proj(h_fin)], dim=-1)
        return z, h_fin


@dataclass
class AstroJEPAOutput:
    loss: torch.Tensor
    pred_loss_masked: torch.Tensor
    pred_loss_visible: torch.Tensor
    sigreg_global: torch.Tensor
    sigreg_temporal: torch.Tensor
    z_pred: torch.Tensor  # (B, L, S, 2 * d_latent)
    z_target: torch.Tensor  # (B, L, S, 2 * d_latent)
    energy_map: torch.Tensor  # (B, L, S) per-token latent surprise ||z_pred - z_target||^2 / D
    enc_hidden: torch.Tensor  # (B, L, S, d_model)


class AstroJEPA(nn.Module):
    """AstroJEPA v0.8: V-JEPA 2.1 + V-JEPA 2-AC Telemetry Predictor + LeJEPA SIGReg."""

    def __init__(self, cfg: AstroJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.z_dim = 2 * cfg.d_latent
        self.context_encoder = AstroJEPAEncoder(cfg)
        if cfg.use_ema_target:
            self.target_encoder = copy.deepcopy(self.context_encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad = False
        else:
            self.target_encoder = None

        # Predictor projects context latents -> d_pred, mixes in mask queries + optional cross-sector ref
        self.ctx_to_pred = nn.Linear(self.z_dim, cfg.d_pred)
        self.ref_to_pred = nn.Linear(self.z_dim, cfg.d_pred)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, cfg.d_pred) * 0.02)
        self.ref_gate = nn.Parameter(torch.zeros(1))

        pred_rope_dim = (cfg.d_pred // cfg.pred_heads) // (2 if cfg.use_diff_attn else 1)
        self.pred_t_rope = ContinuousRoPE1D(dim=pred_rope_dim, min_period_days=0.12, max_period_days=60.0)
        self.pred_s_rope = SpatialRoPE2D(dim=pred_rope_dim, min_period_px=1.0, max_period_px=32.0)

        self.pred_blocks = nn.ModuleList(
            [
                TelemetryActionPredictorBlock(
                    d_pred=cfg.d_pred,
                    action_dim=cfg.action_dim,
                    n_heads=cfg.pred_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=i + 1,
                    dropout=cfg.dropout,
                    use_diff_attn=cfg.use_diff_attn,
                )
                for i in range(cfg.n_pred_layers)
            ]
        )
        self.pred_norm = RMSNorm(cfg.d_pred)
        self.pred_head = nn.Linear(cfg.d_pred, self.z_dim)
        self.sigreg = SIGRegLoss(
            n_slices=cfg.sigreg_slices,
            n_t=cfg.sigreg_n_t,
            t_max=cfg.sigreg_t_max,
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        if self.target_encoder is None:
            return
        for p_ema, p_ctx in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_ema.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def _extract_actions(self, tok: torch.Tensor) -> torch.Tensor:
        """Extract telescope telemetry action vector (B, L, S, action_dim) from token features."""
        F_dim = tok.shape[-1]
        a_dim = self.cfg.action_dim
        if F_dim >= 4 + a_dim:
            return tok[..., 4 : 4 + a_dim]
        avail = tok[..., 4:] if F_dim > 4 else tok
        if avail.shape[-1] < a_dim:
            pad = torch.zeros((*avail.shape[:-1], a_dim - avail.shape[-1]), device=tok.device, dtype=tok.dtype)
            return torch.cat([avail, pad], dim=-1)
        return avail[..., :a_dim]

    def forward(
        self,
        tok_full: torch.Tensor,  # (B, L, S, F) unmasked observations (for target encoder)
        times: torch.Tensor,  # (B, L)
        coords: torch.Tensor,  # (B, S, 2)
        is_outer: torch.Tensor,  # (B, S)
        valid: torch.Tensor,  # (B, L)
        pred_mask: torch.Tensor,  # (B, L, S) 1 on masked transient-scale target blocks
        tok_ctx: torch.Tensor | None = None,  # Optional pre-masked context tokens
        ref_tok: torch.Tensor | None = None,  # Optional cross-sector quiet reference tokens (B, L_r, S, F)
        ref_times: torch.Tensor | None = None,
        ref_valid: torch.Tensor | None = None,
    ) -> AstroJEPAOutput:
        B, L, S, _ = tok_full.shape
        pm_bool = pred_mask > 0.5
        if tok_ctx is None:
            tok_ctx = tok_full.clone()
            # Hide signed flux channel (ch 0) inside masked spatiotemporal target tubes
            tok_ctx = torch.where(
                pm_bool.unsqueeze(-1) & (torch.arange(tok_full.shape[-1], device=tok_full.device) == 0),
                torch.zeros_like(tok_ctx),
                tok_ctx,
            )

        # 1. Context encoder on masked input (gradient flows here!)
        z_ctx, h_fin = self.context_encoder(tok_ctx, times, coords, is_outer, valid)

        # 2. Target encoder on full unmasked input (no gradient — stop-grad / EMA teacher)
        tgt_enc = self.target_encoder if self.target_encoder is not None else self.context_encoder
        with torch.no_grad():
            z_tgt, _ = tgt_enc(tok_full, times, coords, is_outer, valid)

        # 3. Optional Cross-Sector Quiet Reference Conditioning (pooled spatial quiet baseline in latent space!)
        ref_bias = None
        if ref_tok is not None and ref_times is not None and ref_valid is not None:
            with torch.no_grad():
                z_ref, _ = tgt_enc(ref_tok, ref_times, coords, is_outer, ref_valid)
            _, _, _, rv_p, _ = self.context_encoder.embed.tokenize_meta(ref_times, coords, is_outer, ref_valid)
            rv = (rv_p > 0.5).to(z_ref.dtype).unsqueeze(-1).unsqueeze(-1)  # (B, L_rp, 1, 1)
            z_ref_mean = (z_ref * rv).sum(dim=1, keepdim=True) / rv.sum(dim=1, keepdim=True).clamp(min=1.0)
            ref_bias = torch.tanh(self.ref_gate) * self.ref_to_pred(z_ref_mean)  # (B, 1, S_p, d_pred)

        # 4. Telemetry-Action-Conditioned Predictor (V-JEPA 2-AC) on 3x3x2 PSF-tubelet grid!
        t_p, c_p, _, v_p, pm_p = self.context_encoder.embed.tokenize_meta(times, coords, is_outer, valid, pred_mask)
        B_p, L_p, S_p, _ = z_ctx.shape
        pm_p_bool = pm_p > 0.5

        p_in = self.ctx_to_pred(z_ctx)
        mask_q = self.mask_token.expand(B_p, L_p, S_p, -1)
        p = torch.where(pm_p_bool.unsqueeze(-1), mask_q, p_in)
        if ref_bias is not None:
            p = p + ref_bias

        actions = self.context_encoder.embed.pool_actions(self._extract_actions(tok_full))
        t_cos, t_sin = self.pred_t_rope.compute_cos_sin(t_p)
        t_cos = t_cos.unsqueeze(1).expand(B_p, S_p, 1, L_p, -1).reshape(B_p * S_p, 1, L_p, -1)
        t_sin = t_sin.unsqueeze(1).expand(B_p, S_p, 1, L_p, -1).reshape(B_p * S_p, 1, L_p, -1)
        s_cos, s_sin = self.pred_s_rope.compute_cos_sin(c_p)
        s_cos = s_cos.unsqueeze(1).expand(B_p, L_p, 1, S_p, -1).reshape(B_p * L_p, 1, S_p, -1)
        s_sin = s_sin.unsqueeze(1).expand(B_p, L_p, 1, S_p, -1).reshape(B_p * L_p, 1, S_p, -1)

        key_ok = v_p > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B_p, S_p, L_p).reshape(B_p * S_p, 1, 1, L_p)

        for blk in self.pred_blocks:
            if self.cfg.grad_checkpoint and self.training and p.requires_grad:
                p = _grad_ckpt(blk, p, actions, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                p = blk(p, actions, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        z_pred = self.pred_head(self.pred_norm(p))

        # 5. V-JEPA 2.1 Dense Predictive Loss (both masked target blocks + visible context tokens!)
        diff = z_pred.float() - z_tgt.detach().float()
        energy_map = diff.pow(2).mean(dim=-1)  # (B, L_p, S_p) calibrated latent surprise!
        tok_l1 = F.smooth_l1_loss(z_pred.float(), z_tgt.detach().float(), reduction="none", beta=0.5).mean(dim=-1)

        v_mask = (v_p > 0.5).float().unsqueeze(-1).expand(B_p, L_p, S_p)
        m_w = v_mask * pm_p_bool.float()
        vis_w = v_mask * (~pm_p_bool).float()
        pred_loss_masked = (tok_l1 * m_w).sum() / m_w.sum().clamp(min=1.0)
        pred_loss_visible = (tok_l1 * vis_w).sum() / vis_w.sum().clamp(min=1.0)

        # 6. Dual-Scale LeJEPA SIGReg:
        valid_flat = v_p.reshape(-1) > 0.5
        z_ctx_pool_s = z_ctx.mean(dim=2)  # (B_p, L_p, Z)
        z_valid_t = z_ctx_pool_s.reshape(B_p * L_p, self.z_dim)[valid_flat]
        if z_valid_t.shape[0] > 512:
            sel = torch.randperm(z_valid_t.shape[0], device=z_valid_t.device)[:512]
            z_valid_t = z_valid_t[sel]
        sigreg_global = self.sigreg(z_valid_t)

        temp_losses = []
        for b_i in range(min(B_p, 8)):
            vb = v_p[b_i] > 0.5
            if int(vb.sum().item()) >= 6:
                temp_losses.append(self.sigreg(z_ctx_pool_s[b_i, vb]))
        sigreg_temporal = torch.stack(temp_losses).mean() if temp_losses else z_pred.new_zeros(())

        loss = (
            pred_loss_masked
            + self.cfg.dense_vis_weight * pred_loss_visible
            + self.cfg.sigreg_global_weight * sigreg_global
            + self.cfg.sigreg_temporal_weight * sigreg_temporal
        )

        return AstroJEPAOutput(
            loss=loss,
            pred_loss_masked=pred_loss_masked.detach(),
            pred_loss_visible=pred_loss_visible.detach(),
            sigreg_global=sigreg_global.detach(),
            sigreg_temporal=sigreg_temporal.detach(),
            z_pred=z_pred,
            z_target=z_tgt,
            energy_map=energy_map,
            enc_hidden=h_fin,
        )

    def compute_sign_asymmetric_energy(
        self,
        tok_full: torch.Tensor,  # (B, L, S, F)
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        n_core: int = 81,
        ref_tok: torch.Tensor | None = None,
        ref_times: torch.Tensor | None = None,
        ref_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute sign-asymmetric latent surprise (E_+ vs E_-) masking the entire 9x9 core.

        Symmetric instrumental ripples (focus breathing, strap oscillations, Earthshine ramps)
        yield E_+ ≈ E_- (delta_E ≈ 0), while positive PSF transients spike cleanly on E_+ > E_-.
        """
        B, L, S, _ = tok_full.shape
        pm = torch.zeros((B, L, S), device=tok_full.device, dtype=tok_full.dtype)
        pm[:, :, :n_core] = valid.unsqueeze(-1)

        out_pos = self.forward(
            tok_full=tok_full,
            times=times,
            coords=coords,
            is_outer=is_outer,
            valid=valid,
            pred_mask=pm,
            ref_tok=ref_tok,
            ref_times=ref_times,
            ref_valid=ref_valid,
        )
        tok_neg = tok_full.clone()
        tok_neg[..., 0] = -tok_neg[..., 0]  # Flip signed flux only; telemetry actions stay identical!
        out_neg = self.forward(
            tok_full=tok_neg,
            times=times,
            coords=coords,
            is_outer=is_outer,
            valid=valid,
            pred_mask=pm,
            ref_tok=ref_tok,
            ref_times=ref_times,
            ref_valid=ref_valid,
        )
        n_core_p = (self.context_encoder.embed.core_size // self.context_encoder.embed.patch_size) ** 2
        e_pos = out_pos.energy_map[:, :, :n_core_p]
        e_neg = out_neg.energy_map[:, :, :n_core_p]
        return {
            "energy_pos": e_pos,
            "energy_neg": e_neg,
            "delta_energy": e_pos - e_neg,
            "enc_hidden_pos": out_pos.enc_hidden,
            "enc_hidden_neg": out_neg.enc_hidden,
            "z_pred_pos": out_pos.z_pred,
            "z_target_pos": out_pos.z_target,
        }


class AstroJEPATransientHead(nn.Module):
    """Downstream SN/KN detection + 3D localization + 8-class typing + physics head on top of AstroJEPA v0.8."""

    def __init__(
        self,
        jepa: AstroJEPA,
        d_head: int = 160,
        n_classes: int = 8,
        dropout: float = 0.10,
        logit_cap: float = 8.0,
    ):
        super().__init__()
        self.jepa = jepa
        self.logit_cap = float(logit_cap)
        # Per-tubelet fusion: [unmasked h_tgt_pos, h_tgt_pos - h_tgt_neg, signed z_res (2*d_latent), E_+, E_-, dE, Stream B (3), Stream C (3), Gaia (2)]
        in_dim = 2 * jepa.cfg.d_model + jepa.z_dim + 3 + 3 + 3 + 2
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
        )
        self.st_head = nn.Linear(d_head, 1)
        self.event_head = nn.Sequential(nn.Linear(d_head + 3, 64), nn.SiLU(), nn.Linear(64, 1))
        self.type_head = nn.Sequential(nn.Linear(d_head + 3, 64), nn.SiLU(), nn.Linear(64, n_classes))
        self.phys_head = nn.Sequential(nn.Linear(d_head + 3, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(
        self,
        tok_a: torch.Tensor,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        tok_b_core: torch.Tensor | None = None,
        tok_c_core: torch.Tensor | None = None,
        gaia_prior_core: torch.Tensor | None = None,
        n_core: int = 81,
    ) -> dict[str, torch.Tensor]:
        B = tok_a.shape[0]
        emb = self.jepa.context_encoder.embed
        n_core_p = (emb.core_size // emb.patch_size) ** 2
        asym = self.jepa.compute_sign_asymmetric_energy(
            tok_full=tok_a,
            times=times,
            coords=coords,
            is_outer=is_outer,
            valid=valid,
            n_core=n_core,
        )
        # v0.8.1 Bugfix: encode UNMASKED tok_a (+flux and -flux) through context_encoder so the head actually sees the 9x9 core flux!
        # (compute_sign_asymmetric_energy masks 100% of core flux in tok_ctx, so out_pos.enc_hidden was blind to the core!)
        tok_a_neg = tok_a.clone()
        tok_a_neg[..., 0] = -tok_a_neg[..., 0]
        _, h_unmasked_pos = self.jepa.context_encoder(tok_a, times, coords, is_outer, valid)
        _, h_unmasked_neg = self.jepa.context_encoder(tok_a_neg, times, coords, is_outer, valid)
        h_pos = h_unmasked_pos[:, :, :n_core_p, :]
        L_p = h_pos.shape[1]
        h_diff = h_pos - h_unmasked_neg[:, :, :n_core_p, :]
        z_res = asym["z_target_pos"][:, :, :n_core_p, :] - asym["z_pred_pos"][:, :, :n_core_p, :]
        e_feats = torch.stack([asym["energy_pos"], asym["energy_neg"], asym["delta_energy"]], dim=-1)

        def _pool_core(arr: torch.Tensor | None, ch: int) -> torch.Tensor:
            if arr is None:
                return torch.zeros((B, L_p, n_core_p, ch), device=tok_a.device, dtype=tok_a.dtype)
            ts, cs, ps = emb.t_stride, emb.core_size, emb.patch_size
            gp = cs // ps
            return arr[:, : L_p * ts].reshape(B, L_p, ts, gp, ps, gp, ps, ch).mean(dim=(2, 4, 6)).reshape(B, L_p, n_core_p, ch)

        tb_p = _pool_core(tok_b_core, 3)
        tc_p = _pool_core(tok_c_core, 3)
        if gaia_prior_core is None:
            gp_p = torch.zeros((B, L_p, n_core_p, 2), device=tok_a.device, dtype=tok_a.dtype)
        else:
            cs, ps = emb.core_size, emb.patch_size
            gp = cs // ps
            g_s = gaia_prior_core.reshape(B, gp, ps, gp, ps, 2).mean(dim=(2, 4)).reshape(B, n_core_p, 2)
            gp_p = g_s.unsqueeze(1).expand(B, L_p, n_core_p, 2)

        _, _, _, v_p, _ = emb.tokenize_meta(times, coords, is_outer, valid)
        h = self.fuse(torch.cat([h_pos, h_diff, z_res, e_feats, tb_p, tc_p, gp_p], dim=-1))
        st_logits = self.st_head(h).squeeze(-1)  # (B, L_p, n_core_p)
        key_ok = (v_p > 0.5).unsqueeze(-1).expand(B, L_p, n_core_p)
        st_masked = torch.where(key_ok, st_logits, torch.full_like(st_logits, -30.0))

        flat_st = st_masked.reshape(B, -1)
        st_max = flat_st.max(dim=1).values
        st_lse = torch.logsumexp(flat_st, dim=1) - float(np.log(max(L_p * n_core_p, 1)))
        de_max = torch.where(key_ok, asym["delta_energy"], torch.full_like(asym["delta_energy"], -30.0)).reshape(B, -1).max(dim=1).values
        att = torch.softmax(flat_st, dim=1)
        h_pool = torch.sum(h.reshape(B, L_p * n_core_p, -1) * att.unsqueeze(-1), dim=1)
        feat_pool = torch.cat([h_pool, st_max.unsqueeze(-1), st_lse.unsqueeze(-1), de_max.unsqueeze(-1)], dim=-1)

        raw_ev = self.event_head(feat_pool).squeeze(-1)
        return {
            "event_logit": self.logit_cap * torch.tanh(raw_ev / self.logit_cap),
            "st_logits": st_logits,
            "type_logits": self.type_head(feat_pool),
            "phys_params": self.phys_head(feat_pool),
            "delta_energy": asym["delta_energy"],
        }


def make_transient_scale_block_mask(
    times: torch.Tensor,  # (B, L)
    valid: torch.Tensor,  # (B, L)
    S: int,
    core_size: int = 9,
    min_days: float = 3.0,
    max_days: float = 15.0,
    full_col_prob: float = 0.25,
) -> torch.Tensor:
    """Generate v0.8 contiguous transient-scale (3-15 day) spatiotemporal block masks in the 9x9 core.

    Outer comparison-star tokens (S >= core_size^2) remain visible as physical context.
    """
    B, L = times.shape
    device = times.device
    pm = torch.zeros((B, L, S), device=device, dtype=torch.float32)
    t_np = times.detach().cpu().numpy()
    v_np = valid.detach().cpu().numpy()
    rng = np.random.default_rng()

    for b in range(B):
        vpos = np.where(v_np[b] > 0.5)[0]
        if len(vpos) < 8:
            continue
        t_min, t_max = float(t_np[b, vpos[0]]), float(t_np[b, vpos[-1]])
        full_col = rng.random() < full_col_prob
        n_blocks = 1 if full_col else int(rng.integers(1, 3))
        for _ in range(n_blocks):
            if full_col:
                t_sel = v_np[b] > 0.5
            else:
                span = float(rng.uniform(min_days, min(max_days, max(min_days + 0.5, t_max - t_min))))
                c_lo = t_min + 0.5 * span
                c_hi = max(c_lo + 0.1, t_max - 0.5 * span)
                center = float(rng.uniform(c_lo, c_hi))
                t_sel = (np.abs(t_np[b] - center) <= 0.5 * span) & (v_np[b] > 0.5)
            # 50% 5x5 tile (incl. nuclear-centered), 50% 3x3 fine PSF tile
            if rng.random() < 0.5:
                rad = 2
                cy, cx = (core_size // 2, core_size // 2) if rng.random() < 0.45 else (
                    int(rng.integers(1, core_size - 1)),
                    int(rng.integers(1, core_size - 1)),
                )
            else:
                rad = 1
                cy, cx = int(rng.integers(0, core_size)), int(rng.integers(0, core_size))
            s_idx = [
                ny * core_size + nx
                for dy in range(-rad, rad + 1)
                for dx in range(-rad, rad + 1)
                if 0 <= (ny := cy + dy) < core_size and 0 <= (nx := cx + dx) < core_size
            ]
            t_idx = np.where(t_sel)[0]
            if len(t_idx) > 0 and s_idx:
                pm[b, torch.as_tensor(t_idx, device=device)[:, None], torch.as_tensor(s_idx, device=device)[None, :]] = 1.0
    return pm


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
