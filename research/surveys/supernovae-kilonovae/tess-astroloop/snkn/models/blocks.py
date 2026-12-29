"""Core modern Transformer building blocks (2025-2026):
  - RMSNorm & Sandwich Normalization (Huginn recurrent-depth stability)
  - QK-Norm (eliminates attention logit explosion across deep loops)
  - Continuous-Time RoPE (1D elapsed days) & 2D Spatial RoPE (pixel dx, dy)
  - Differential Multi-Head Attention (Ye et al. 2024) fused with PyTorch SDPA
  - SwiGLU FFN
  - Input Injection Adapter (anchors recurrent hidden state to Prelude representation)
  - Ouro-style Adaptive Exit / Ponder Gate (with entropy-regularized depth distribution)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute norm in float32 for numerical stability under bfloat16 autocast
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, ffn_mult: float = 8.0 / 3.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(round((d_model * ffn_mult) / 32.0)) * 32
        hidden = max(hidden, 64)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


def _apply_rotary_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D rotary embedding to x of shape (B, H, L, D) with cos/sin (B, 1, L, D/2)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class ContinuousRoPE1D(nn.Module):
    """Continuous-Time Rotary Position Embedding over real physical elapsed days.

    Log-spaced angular frequencies span [min_period_days, max_period_days], allowing
    attention dot products to depend strictly on physical dt = t_a - t_b across
    irregular gaps and mixed TESS cadences (200s, 600s, 1800s).
    """

    def __init__(self, dim: int, min_period_days: float = 0.08, max_period_days: float = 60.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"ContinuousRoPE1D dim must be even, got {dim}")
        n_freq = dim // 2
        periods = torch.logspace(math.log10(min_period_days), math.log10(max_period_days), n_freq)
        inv_freq = (2.0 * math.pi) / periods  # rad / day
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def compute_cos_sin(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # times: (B, L) -> angles: (B, 1, L, dim/2)
        angles = times.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        return cos, sin

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return _apply_rotary_1d(x, cos.to(x.dtype), sin.to(x.dtype))


class SpatialRoPE2D(nn.Module):
    """2D Physical-Coordinate Rotary Position Embedding over pixel (dx, dy) offsets."""

    def __init__(self, dim: int, min_period_px: float = 1.0, max_period_px: float = 24.0):
        super().__init__()
        if dim % 4 != 0:
            raise ValueError(f"SpatialRoPE2D dim must be divisible by 4, got {dim}")
        n_freq = dim // 4
        periods = torch.logspace(math.log10(min_period_px), math.log10(max_period_px), n_freq)
        inv_freq = (2.0 * math.pi) / periods  # rad / pixel
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def compute_cos_sin(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # coords: (B, S, 2) -> [dx, dy]
        ang_x = coords[..., 0:1].float() * self.inv_freq.view(1, 1, -1)  # (B, S, dim/4)
        ang_y = coords[..., 1:2].float() * self.inv_freq.view(1, 1, -1)  # (B, S, dim/4)
        angles = torch.cat([ang_x, ang_y], dim=-1)  # (B, S, dim/2)
        return torch.cos(angles).unsqueeze(1), torch.sin(angles).unsqueeze(1)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return _apply_rotary_1d(x, cos.to(x.dtype), sin.to(x.dtype))


class DifferentialAttention(nn.Module):
    """Differential Multi-Head Attention (Ye et al. 2024) with QK-Norm and fused SDPA.

    Computes (softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V,
    physically canceling common-mode instrumental noise (camera thermal ripples,
    Earthshine gradients, scattered light) inside the attention mechanism.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int = 1,
        dropout: float = 0.0,
        use_diff_attn: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_diff_attn = use_diff_attn
        self.dropout = dropout

        if use_diff_attn:
            if self.head_dim % 2 != 0:
                raise ValueError(f"DifferentialAttention requires even head_dim, got {self.head_dim}")
            self.sub_dim = self.head_dim // 2
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            # QK-Norm per sub-head (stabilizes arbitrarily deep loops!)
            self.q1_norm = RMSNorm(self.sub_dim)
            self.q2_norm = RMSNorm(self.sub_dim)
            self.k1_norm = RMSNorm(self.sub_dim)
            self.k2_norm = RMSNorm(self.sub_dim)
            # Ye et al. (2024) reparameterized lambda
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * max(layer_idx - 1, 0))
            self.lambda_q1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
            self.lambda_k1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
            self.lambda_q2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
            self.lambda_k2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
            self.sub_norm = RMSNorm(self.head_dim)
        else:
            self.sub_dim = self.head_dim
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            rope_cos_sin: Optional (cos, sin) broadcastable to (B, 1, L, sub_dim/2)
            attn_mask: Optional boolean or additive mask broadcastable to (B, 1, L, L),
                       where True means ALLOWED to attend (PyTorch SDPA bool convention).
        """
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, hd)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0

        if self.use_diff_attn:
            q1, q2 = q.chunk(2, dim=-1)  # (B, H, L, sub_dim)
            k1, k2 = k.chunk(2, dim=-1)
            q1, q2 = self.q1_norm(q1), self.q2_norm(q2)
            k1, k2 = self.k1_norm(k1), self.k2_norm(k2)
            if rope_cos_sin is not None:
                cos, sin = rope_cos_sin
                cos, sin = cos.to(q1.dtype), sin.to(q1.dtype)
                q1 = _apply_rotary_1d(q1, cos, sin)
                q2 = _apply_rotary_1d(q2, cos, sin)
                k1 = _apply_rotary_1d(k1, cos, sin)
                k2 = _apply_rotary_1d(k2, cos, sin)

            # Hardware-fused Metal/CUDA SDPA for both attention branches!
            a1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=attn_mask, dropout_p=drop_p)
            a2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=attn_mask, dropout_p=drop_p)

            lam1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dtype=torch.float32))
            lam2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dtype=torch.float32))
            lam = (lam1 - lam2 + self.lambda_init).to(a1.dtype)

            out = self.sub_norm(a1 - lam * a2) * (1.0 - self.lambda_init)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
            if rope_cos_sin is not None:
                cos, sin = rope_cos_sin
                cos, sin = cos.to(q.dtype), sin.to(q.dtype)
                q = _apply_rotary_1d(q, cos, sin)
                k = _apply_rotary_1d(k, cos, sin)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)


class LoopTransformerBlock(nn.Module):
    """Sandwich-Normalized Differential Transformer Block (Huginn recurrent-depth stable).

    Sandwich norm applies RMSNorm both BEFORE and AFTER each sublayer inside the residual
    stream, bounding hidden-state variance even when looped 8-12+ times.
    """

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
        self.attn_norm_pre = RMSNorm(d_model)
        self.attn = DifferentialAttention(
            d_model=d_model,
            n_heads=n_heads,
            layer_idx=layer_idx,
            dropout=dropout,
            use_diff_attn=use_diff_attn,
        )
        self.attn_norm_post = RMSNorm(d_model)

        self.ffn_norm_pre = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.ffn_norm_post = RMSNorm(d_model)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.resid_drop(self.attn_norm_post(self.attn(self.attn_norm_pre(x), rope_cos_sin=rope_cos_sin, attn_mask=attn_mask)))
        x = x + self.resid_drop(self.ffn_norm_post(self.ffn(self.ffn_norm_pre(x))))
        return x


class InputInjectionAdapter(nn.Module):
    """Huginn-style Input Injection anchoring recurrent state s_{k-1} to Prelude embedding e.

    Uses a clean gated residual fusion + continuous loop-step encoding so the model can
    iterate arbitrarily many times without forgetting raw observational features.
    """

    def __init__(self, d_model: int, max_loops: int = 16):
        super().__init__()
        self.norm_s = RMSNorm(d_model)
        self.norm_e = RMSNorm(d_model)
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)
        self.step_emb = nn.Embedding(max_loops + 1, d_model)
        # Initialize fusion gate near small residual for smooth step-1 stability
        nn.init.normal_(self.step_emb.weight, std=0.02)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, state: torch.Tensor, prelude_emb: torch.Tensor, step_idx: int) -> torch.Tensor:
        step_clamped = min(step_idx, self.step_emb.num_embeddings - 1)
        se = self.step_emb.weight[step_clamped]
        cat = torch.cat([self.norm_s(state), self.norm_e(prelude_emb)], dim=-1)
        mixed = self.out_norm(self.fuse(cat))
        gate = torch.sigmoid(self.alpha)
        return gate * state + (1.0 - gate) * mixed + se


class OuroExitGate(nn.Module):
    """Ouro-style Adaptive Exit / Ponder Gate producing a proper probability distribution over loop depths.

    Prevents early-exit collapse during training via uniform-prior KL regularization, and
    enables elastic test-time compute (early exit on trivial quiet galaxies, deep loops on
    borderline transients/thermal ripples).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, 1)
        # Mild negative bias so early training explores deeper loops before specializing
        nn.init.constant_(self.proj.bias, -1.0)

    def step_hazard(self, hidden: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute scalar exit hazard h_k in (0, 1) per batch item from pooled hidden state.

        Args:
            hidden: (B, ..., D)
            mask: Optional float mask matching leading non-batch dims (B, ...)
        Returns:
            hazard: (B,) in (0, 1)
        """
        # Pool over all non-batch, non-channel dims
        B = hidden.shape[0]
        D = hidden.shape[-1]
        h_flat = hidden.reshape(B, -1, D)
        if mask is not None:
            m_flat = mask.reshape(B, -1, 1).to(h_flat.dtype)
            pooled = (h_flat * m_flat).sum(dim=1) / m_flat.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h_flat.mean(dim=1)
        logit = self.proj(self.norm(pooled)).squeeze(-1)
        return torch.sigmoid(logit)

    @staticmethod
    def hazards_to_probs(hazards: list[torch.Tensor]) -> torch.Tensor:
        """Convert list of K per-step hazards [(B,), ...] into normalized depth probs (B, K)."""
        K = len(hazards)
        if K == 1:
            return torch.ones(hazards[0].shape[0], 1, device=hazards[0].device, dtype=hazards[0].dtype)
        probs = []
        survival = torch.ones_like(hazards[0])
        for k in range(K - 1):
            pk = survival * hazards[k]
            probs.append(pk)
            survival = survival * (1.0 - hazards[k])
        probs.append(survival)  # Remaining probability mass exits at final step K
        return torch.stack(probs, dim=1)  # (B, K)
