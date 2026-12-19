"""AstroLoopCube: Factorized Spatiotemporal Looped Differential World Model on TESS FFI pixel cubes.

Operates directly on the 9x9 central search patch (81 pixels covering BOTH nuclear r=0"
and off-nuclear r up to ~94" around the host galaxy) plus 8 outer comparison-star & sky
reference tokens across the entire ~27.4-day TESS sector.

Each Looped Spatiotemporal Core step alternates:
  1. Temporal Differential Attention (with Continuous-Time RoPE + QK-Norm + Sandwich RMSNorm)
  2. Spatial Differential Attention (with 2D Spatial RoPE + QK-Norm + Sandwich RMSNorm)
  3. SwiGLU FFN (with Sandwich RMSNorm)

Trained via masked 3x3 x [2-8d] pixel-tube prediction with Ouro multi-step supervision and
sign-flip augmentation -> outputs a full calibrated 3D anomaly map Z(t, y, x) over the
entire galaxy footprint in one pass!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ..config import AstroLoopCubeConfig
from .blocks import (
    ContinuousRoPE1D,
    DifferentialAttention,
    InputInjectionAdapter,
    OuroExitGate,
    RMSNorm,
    SpatialRoPE2D,
    SwiGLU,
)


@dataclass
class LoopCubeOutput:
    """Outputs across all executed spatiotemporal loop iterations."""

    mu: torch.Tensor  # (B, L, S) predicted pixel flux mean
    log_sigma: torch.Tensor  # (B, L, S) predicted pixel flux log std
    mu_steps: list[torch.Tensor]  # list of K tensors (B, L, S)
    log_sigma_steps: list[torch.Tensor]  # list of K tensors (B, L, S)
    exit_probs: torch.Tensor  # (B, K) exit depth probabilities
    final_hidden: torch.Tensor  # (B, L, S, D)


class SpatiotemporalLoopBlock(nn.Module):
    """Factorized Time + Space Differential Transformer Block with Sandwich RMSNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: float = 8.0 / 3.0,
        layer_idx: int = 1,
        dropout: float = 0.1,
        use_diff_attn: bool = True,
    ):
        super().__init__()
        # Temporal branch (along L)
        self.t_norm_pre = RMSNorm(d_model)
        self.t_attn = DifferentialAttention(
            d_model=d_model, n_heads=n_heads, layer_idx=layer_idx, dropout=dropout, use_diff_attn=use_diff_attn
        )
        self.t_norm_post = RMSNorm(d_model)

        # Spatial branch (along S: 9x9 core pixels + 8 outer comparison stars/sky tokens)
        self.s_norm_pre = RMSNorm(d_model)
        self.s_attn = DifferentialAttention(
            d_model=d_model, n_heads=n_heads, layer_idx=layer_idx, dropout=dropout, use_diff_attn=use_diff_attn
        )
        self.s_norm_post = RMSNorm(d_model)

        # SwiGLU FFN
        self.ffn_norm_pre = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.ffn_norm_post = RMSNorm(d_model)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        t_rope: tuple[torch.Tensor, torch.Tensor],
        s_rope: tuple[torch.Tensor, torch.Tensor],
        t_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, S, D)
            t_rope: (cos, sin) shaped (B*S, 1, L, dim/2)
            s_rope: (cos, sin) shaped (B*L, 1, S, dim/2)
            t_attn_mask: (B*S, 1, 1, L) bool mask
        """
        B, L, S, D = x.shape

        # 1. Temporal Differential Attention: (B, L, S, D) -> (B*S, L, D)
        xt = self.t_norm_pre(x).transpose(1, 2).contiguous().view(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask)
        xt = xt.view(B, S, L, D).transpose(1, 2).contiguous()
        x = x + self.resid_drop(self.t_norm_post(xt))

        # 2. Spatial Differential Attention: (B, L, S, D) -> (B*L, S, D)
        xs = self.s_norm_pre(x).view(B * L, S, D)
        xs = self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None)
        xs = xs.view(B, L, S, D)
        x = x + self.resid_drop(self.s_norm_post(xs))

        # 3. SwiGLU FFN
        x = x + self.resid_drop(self.ffn_norm_post(self.ffn(self.ffn_norm_pre(x))))
        return x


class AstroLoopCube(nn.Module):
    """Factorized Spatiotemporal Looped Differential World Model for full TESS cutout cubes."""

    def __init__(self, cfg: AstroLoopCubeConfig, grad_checkpoint: bool = True):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = grad_checkpoint
        D = cfg.d_model

        # Input per (t, s): [4 token features + pred_mask + is_outer] = 6 -> D
        self.in_proj = nn.Sequential(
            nn.Linear(cfg.token_features + 2, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # Learnable spatial role embedding: 0 = core search pixel, 1 = outer reference token
        self.role_emb = nn.Embedding(2, D)

        rope_dim = (D // cfg.n_heads) // 2 if cfg.use_diff_attn else (D // cfg.n_heads)
        self.t_rope = ContinuousRoPE1D(
            dim=rope_dim,
            min_period_days=cfg.rope_min_period_days,
            max_period_days=cfg.rope_max_period_days,
        )
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=24.0)

        self.prelude = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=i + 1,
                    dropout=cfg.dropout,
                    use_diff_attn=cfg.use_diff_attn,
                )
                for i in range(cfg.n_prelude)
            ]
        )

        self.adapter = InputInjectionAdapter(d_model=D, max_loops=max(cfg.max_loops, 16))
        self.core = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=cfg.n_prelude + i + 1,
                    dropout=cfg.dropout,
                    use_diff_attn=cfg.use_diff_attn,
                )
                for i in range(cfg.n_core)
            ]
        )

        self.coda = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=cfg.n_prelude + cfg.n_core + i + 1,
                    dropout=cfg.dropout,
                    use_diff_attn=cfg.use_diff_attn,
                )
                for i in range(cfg.n_coda)
            ]
        )
        self.final_norm = RMSNorm(D)
        self.head = nn.Linear(D, 2)  # (mu, log_sigma) per pixel-time token
        self.exit_gate = OuroExitGate(D) if cfg.use_exit_gate else None

    def _decode_step(
        self,
        state: torch.Tensor,
        t_rope: tuple[torch.Tensor, torch.Tensor],
        s_rope: tuple[torch.Tensor, torch.Tensor],
        t_attn_mask: torch.Tensor | None,
        run_coda: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = state
        if run_coda:
            for blk in self.coda:
                h = blk(h, t_rope=t_rope, s_rope=s_rope, t_attn_mask=t_attn_mask)
        h = self.final_norm(h)
        raw = self.head(h)  # (B, L, S, 2)
        mu = raw[..., 0]
        log_sig = raw[..., 1].clamp(self.cfg.min_log_sigma, self.cfg.max_log_sigma)
        return mu, log_sig, h

    def forward(
        self,
        tok_in: torch.Tensor,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        pred_mask: torch.Tensor,
        n_loops: int | None = None,
        return_all_steps: bool = True,
    ) -> LoopCubeOutput:
        """
        Args:
            tok_in: (B, L, S, 4) normalized pixel/context cube with masked tube flux zeroed
            times: (B, L) elapsed days from sector start
            coords: (B, S, 2) pixel (dx, dy) relative to target_xy
            is_outer: (B, S) bool mask marking outer reference tokens
            valid: (B, L) float {0, 1} valid temporal bins
            pred_mask: (B, L, S) float {0, 1} masked spatiotemporal tube
        """
        B, L, S, _ = tok_in.shape
        K = int(n_loops if n_loops is not None else self.cfg.default_loops)

        # Precompute Temporal & Spatial RoPE expanded for factorized batches
        t_cos, t_sin = self.t_rope.compute_cos_sin(times)  # (B, 1, L, d/2)
        t_cos = t_cos.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)

        s_cos, s_sin = self.s_rope.compute_cos_sin(coords)  # (B, 1, S, d/2)
        s_cos = s_cos.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)

        key_ok = valid > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, S, L).reshape(B * S, 1, 1, L)

        outer_f = is_outer.to(tok_in.dtype).unsqueeze(1).expand(B, L, S)
        inp = torch.cat([tok_in, pred_mask.unsqueeze(-1), outer_f.unsqueeze(-1)], dim=-1)
        e = self.in_proj(inp) + self.role_emb(is_outer.long()).unsqueeze(1)

        for blk in self.prelude:
            if self.training and self.grad_checkpoint:
                e = grad_ckpt(blk, e, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                e = blk(e, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)

        state = e
        mu_steps: list[torch.Tensor] = []
        log_sigma_steps: list[torch.Tensor] = []
        hazards: list[torch.Tensor] = []
        final_h = e

        detach_before = K - self.cfg.t_bptt if (self.training and K > self.cfg.t_bptt) else 0
        valid_3d = valid.unsqueeze(-1).expand(B, L, S)

        for step in range(1, K + 1):
            if detach_before > 0 and step <= detach_before:
                with torch.no_grad():
                    state = self.adapter(state, e, step_idx=step)
                    for blk in self.core:
                        state = blk(state, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
                state = state.detach()
                continue

            state = self.adapter(state, e, step_idx=step)
            for blk in self.core:
                if self.training and self.grad_checkpoint:
                    state = grad_ckpt(blk, state, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
                else:
                    state = blk(state, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)

            if return_all_steps or step == K:
                # Ouro-style lightweight linear readout on intermediate steps; full Coda block on final step!
                mu_k, ls_k, h_k = self._decode_step(
                    state, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, run_coda=(step == K)
                )
                mu_steps.append(mu_k)
                log_sigma_steps.append(ls_k)
                final_h = h_k
                if self.exit_gate is not None:
                    hazards.append(self.exit_gate.step_hazard(h_k, mask=valid_3d))

        n_dec = len(mu_steps)
        if self.exit_gate is not None and hazards:
            exit_probs = OuroExitGate.hazards_to_probs(hazards)
        else:
            exit_probs = torch.zeros(B, n_dec, device=tok_in.device, dtype=tok_in.dtype)
            exit_probs[:, -1] = 1.0

        return LoopCubeOutput(
            mu=mu_steps[-1],
            log_sigma=log_sigma_steps[-1],
            mu_steps=mu_steps,
            log_sigma_steps=log_sigma_steps,
            exit_probs=exit_probs,
            final_hidden=final_h,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
