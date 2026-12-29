"""AstroLoop1D: Prelude-Core-Coda Looped Differential Transformer for 16-ch full-sector TESS light curves.

Combines:
  - Continuous-Time RoPE over physical BTJD elapsed days (handles downlink gaps & mixed cadences)
  - Differential Multi-Head Attention + QK-Norm (cancels common-mode thermal/Earthshine noise)
  - Huginn Prelude-Core-Coda recurrent depth with Input Injection & Sandwich RMSNorm
  - Ouro multi-step intermediate supervision + Adaptive Exit Gate (elastic test-time compute)
  - Heteroscedastic Gaussian (mu, log_sigma) head for calibrated anomaly z-scores
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..config import AstroLoop1DConfig
from .blocks import (
    ContinuousRoPE1D,
    InputInjectionAdapter,
    LoopTransformerBlock,
    OuroExitGate,
    RMSNorm,
)


@dataclass
class Loop1DOutput:
    """Outputs across all executed loop iterations k = 1..K."""

    mu: torch.Tensor  # (B, L, C_tgt) final-step (or exit-weighted) predicted mean
    log_sigma: torch.Tensor  # (B, L, C_tgt) final-step predicted log std
    mu_steps: list[torch.Tensor]  # list of K tensors (B, L, C_tgt)
    log_sigma_steps: list[torch.Tensor]  # list of K tensors (B, L, C_tgt)
    exit_probs: torch.Tensor  # (B, K) probability distribution over exit loop depth
    final_hidden: torch.Tensor  # (B, L, D)


class AstroLoop1D(nn.Module):
    """Looped Differential Transformer operating on full-sector 16-channel TESS sequences."""

    def __init__(self, cfg: AstroLoop1DConfig, n_target_channels: int = 5):
        super().__init__()
        self.cfg = cfg
        self.n_target_channels = n_target_channels
        D = cfg.d_model

        # Input projection: [16 channels + valid_mask + pred_mask] -> D
        self.in_proj = nn.Sequential(
            nn.Linear(cfg.n_channels + 2, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        # Continuous-Time RoPE on sub-head dim (head_dim // 2 if DiffAttn else head_dim)
        rope_dim = (D // cfg.n_heads) // 2 if cfg.use_diff_attn else (D // cfg.n_heads)
        self.rope = ContinuousRoPE1D(
            dim=rope_dim,
            min_period_days=cfg.rope_min_period_days,
            max_period_days=cfg.rope_max_period_days,
        )

        # 1. Prelude: non-recurrent input encoders
        self.prelude = nn.ModuleList(
            [
                LoopTransformerBlock(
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

        # 2. Recurrent Core: weight-tied blocks iterated r times with Input Injection
        self.adapter = InputInjectionAdapter(d_model=D, max_loops=max(cfg.max_loops, 16))
        self.core = nn.ModuleList(
            [
                LoopTransformerBlock(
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

        # 3. Coda: non-recurrent decoder + heteroscedastic Gaussian head + Ouro exit gate
        self.coda = nn.ModuleList(
            [
                LoopTransformerBlock(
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
        self.head = nn.Linear(D, 2 * n_target_channels)
        self.exit_gate = OuroExitGate(D) if cfg.use_exit_gate else None

    def _decode_step(
        self,
        state: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None,
        run_coda: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = state
        if run_coda:
            for blk in self.coda:
                h = blk(h, rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)
        h = self.final_norm(h)
        raw = self.head(h)
        mu, log_sig = raw.chunk(2, dim=-1)
        log_sig = log_sig.clamp(self.cfg.min_log_sigma, self.cfg.max_log_sigma)
        return mu, log_sig, h

    def forward(
        self,
        x_in: torch.Tensor,
        times: torch.Tensor,
        valid: torch.Tensor,
        pred_mask: torch.Tensor,
        n_loops: int | None = None,
        return_all_steps: bool = True,
    ) -> Loop1DOutput:
        """
        Args:
            x_in: (B, L, C) input channels with masked target spans zeroed
            times: (B, L) elapsed days from sector start
            valid: (B, L) float {0, 1} valid observation mask
            pred_mask: (B, L) float {0, 1} masked prediction span indicator
            n_loops: Number of recurrent core loops (defaults to cfg.default_loops)
            return_all_steps: If True, decode at every loop step (Ouro intermediate supervision)
        """
        B, L, _ = x_in.shape
        K = int(n_loops if n_loops is not None else self.cfg.default_loops)

        # Build key padding mask for SDPA: (B, 1, 1, L) bool where True = allowed to attend
        # Ensure at least one token is True per row so softmax never produces NaN
        key_ok = valid > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        attn_mask = key_ok.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)

        rope_cos_sin = self.rope.compute_cos_sin(times)

        inp = torch.cat([x_in, valid.unsqueeze(-1), pred_mask.unsqueeze(-1)], dim=-1)
        e = self.in_proj(inp)
        for blk in self.prelude:
            e = blk(e, rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)

        # Recurrent depth loop with Huginn Input Injection & optional Truncated BPTT
        state = e
        mu_steps: list[torch.Tensor] = []
        log_sigma_steps: list[torch.Tensor] = []
        hazards: list[torch.Tensor] = []
        final_h = e

        detach_before = K - self.cfg.t_bptt if (self.training and K > self.cfg.t_bptt) else 0

        for step in range(1, K + 1):
            if detach_before > 0 and step <= detach_before:
                with torch.no_grad():
                    state = self.adapter(state, e, step_idx=step)
                    for blk in self.core:
                        state = blk(state, rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)
                state = state.detach()
                continue

            state = self.adapter(state, e, step_idx=step)
            for blk in self.core:
                state = blk(state, rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)

            if return_all_steps or step == K:
                # Ouro-style lightweight linear readout on intermediate steps; full Coda on final step!
                mu_k, ls_k, h_k = self._decode_step(state, rope_cos_sin, attn_mask, run_coda=(step == K))
                mu_steps.append(mu_k)
                log_sigma_steps.append(ls_k)
                final_h = h_k
                if self.exit_gate is not None:
                    hazards.append(self.exit_gate.step_hazard(h_k, mask=valid))

        n_dec = len(mu_steps)
        if self.exit_gate is not None and hazards:
            exit_probs = OuroExitGate.hazards_to_probs(hazards)  # (B, n_dec)
        else:
            exit_probs = torch.zeros(B, n_dec, device=x_in.device, dtype=x_in.dtype)
            exit_probs[:, -1] = 1.0

        return Loop1DOutput(
            mu=mu_steps[-1],
            log_sigma=log_sigma_steps[-1],
            mu_steps=mu_steps,
            log_sigma_steps=log_sigma_steps,
            exit_probs=exit_probs,
            final_hidden=final_h,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
