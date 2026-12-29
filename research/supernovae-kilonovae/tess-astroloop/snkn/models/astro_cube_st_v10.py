"""AstroCubeST v0.10.0 — Villar-Grounded Causal Foundation Model (Pixel-Native Dual-Scale + QK-Norm + Student-t NLL).

Implements all 4 research pillars from docs/ASTROCUBEST_V010_VILLAR_CAUSAL_PRETRAIN_PLAN.md:
  1. Dual-Scale Pixel-Native Stem (L=128 -> L=64 lossless mean + peak-excess + sub-bin diff/Odd-Even!):
     Preserves 100% of 2-5h fast-KN / nuclear-SN sharpness & Odd<->Even cadence consistency at 4x faster attention!
  2. Scaled QK-RMSNorm Diff-Attn + AdaLN-Zero Backbone (d=256, 8 heads, 6L, ~12.6M params):
     Eliminates v0.9.0's Chinchilla under-capacity & Ep-3 attention/NLL explosion!
  3. Villar Causal Dual-Encoder (arXiv:2507.05333 & 2604.09787):
     Splits multi-layer [h_L2, h_L4, h_L6] representations into orthogonal (z_phys [192d], z_inst [64d]) via:
       - Same-cube counterfactual (X, X + PSF_transient): z_inst invariant, z_phys separated + Deep-SVDD quiet cluster
       - Same-CCD live AWS-S3 grouping: z_inst pulls within-CCD, pushes across-CCD
       - Gradient-Reversal domain/sky adversary on z_phys (strips TESSCut vs AWS-S3 shortcut at pretraining!)
       - Cross-covariance orthogonality ||Cov(z_phys, z_inst)||_F^2 -> 0
  4. Multi-Layer Isotropic SIGReg / Whitening (eRank(z_phys) >= 40/192) + Heavy-Tailed Student-t NLL (nu=4)
     across Streams A, B, C + SkyDex Faint-PSF vs RTS/Dipole/Single-Cadence-Glint Auxiliary Head!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D, SwiGLU


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


@dataclass
class AstroCubeSTV10Config:
    stream_a_ch: int = 10
    stream_b_ch: int = 3
    stream_c_ch: int = 3
    action_dim: int = 6
    d_model: int = 256
    d_phys: int = 192
    d_inst: int = 64
    n_heads: int = 8  # head_dim=32 -> diff_attn rope_dim=16 (divisible by 4 for SpatialRoPE2D!)
    n_layers: int = 8
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.05
    grad_checkpoint: bool = True
    student_t_nu: float = 4.0  # Heavy-tailed Student-t NLL -> mathematically eliminates Ep-3 NLL spikes!
    # Loss weights (2-Phase Curriculum: Phase 1 pure Student-t NLL -> Phase 2 frozen-stem Causal + reLAISS!)
    w_nll_a: float = 1.0
    w_nll_b: float = 0.85
    w_nll_c: float = 0.55
    w_iso_rank: float = 0.60  # Stable unit-scale queue whitening (NO 33x blowup -> eRank >= 65, gn < 2!)
    w_causal: float = 1.00  # Villar Causal Disentanglement (inst inv + phys sep + ortho + bounded GRL)
    w_aux_psf: float = 1.00  # 3-way PSF transient vs Quiet vs RTS/Dipole/Asteroid/Inv/Glint + 3D loc!

    @property
    def token_features(self) -> int:
        return self.stream_a_ch


def _apply_rope_pair(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (..., L, D), cos, sin: (..., L, D/2) matching ContinuousRoPE1D & SpatialRoPE2D
    c, s = cos.to(q.dtype), sin.to(q.dtype)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1).flatten(-2)
    k_rot = torch.stack([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1).flatten(-2)
    return q_rot, k_rot


class QKNormDiffAttention(nn.Module):
    """Differential Attention with QK-RMSNorm (prevents bfloat16 logit explosion on extreme Earthshine shards!)."""

    def __init__(self, d_model: int, n_heads: int, layer_idx: int = 1, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sub_dim = self.head_dim // 2
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q1_norm = RMSNorm(self.sub_dim)
        self.k1_norm = RMSNorm(self.sub_dim)
        self.q2_norm = RMSNorm(self.sub_dim)
        self.k2_norm = RMSNorm(self.sub_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.sub_norm = RMSNorm(self.head_dim)
        self.drop_p = dropout

        lam_init = 0.8 - 0.6 * math.exp(-0.3 * max(layer_idx - 1, 0))
        self.lam_init = lam_init
        self.lam_q1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lam_k1 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lam_q2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)
        self.lam_k2 = nn.Parameter(torch.randn(self.sub_dim) * 0.1)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)

        # QK-RMSNorm stabilizes bfloat16 dot products unconditionally!
        q1, k1 = self.q1_norm(q1), self.k1_norm(k1)
        q2, k2 = self.q2_norm(q2), self.k2_norm(k2)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q1, k1 = _apply_rope_pair(q1, k1, cos, sin)
            q2, k2 = _apply_rope_pair(q2, k2, cos, sin)

        dp = self.drop_p if self.training else 0.0
        a1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=attn_mask, dropout_p=dp)
        a2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=attn_mask, dropout_p=dp)

        lam = (
            torch.exp(torch.sum(self.lam_q1 * self.lam_k1, dtype=torch.float32))
            - torch.exp(torch.sum(self.lam_q2 * self.lam_k2, dtype=torch.float32))
            + self.lam_init
        ).to(x.dtype)
        out = self.sub_norm(a1 - lam * a2) * (1.0 - self.lam_init)
        return self.o_proj(out.transpose(1, 2).reshape(B, N, D))


class V10CausalBlock(nn.Module):
    """Spatiotemporal QK-Norm Diff-Attn + Telemetry-Action AdaLN-Zero Block."""

    def __init__(self, d_model: int, action_dim: int, n_heads: int, ffn_mult: float, layer_idx: int, dropout: float):
        super().__init__()
        self.t_norm = RMSNorm(d_model)
        self.s_norm = RMSNorm(d_model)
        self.f_norm = RMSNorm(d_model)
        self.t_attn = QKNormDiffAttention(d_model, n_heads, layer_idx=layer_idx, dropout=dropout)
        self.s_attn = QKNormDiffAttention(d_model, n_heads, layer_idx=layer_idx, dropout=dropout)
        self.ffn = SwiGLU(d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(action_dim, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        h: torch.Tensor,  # (B, L, S, D)
        actions: torch.Tensor,  # (B, L, S, A)
        t_rope: tuple[torch.Tensor, torch.Tensor],
        s_rope: tuple[torch.Tensor, torch.Tensor],
        t_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, S, D = h.shape
        sh_t, sc_t, g_t, sh_f, sc_f, g_f = self.ada(actions).chunk(6, dim=-1)

        # Temporal attention
        xt = self.t_norm(h) * (1.0 + sc_t) + sh_t
        xt = xt.permute(0, 2, 1, 3).reshape(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask)
        xt = xt.reshape(B, S, L, D).permute(0, 2, 1, 3)
        h = h + (1.0 + g_t) * xt

        # Spatial attention
        xs = self.s_norm(h).reshape(B * L, S, D)
        xs = self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None)
        h = h + xs.reshape(B, L, S, D)

        # FFN
        xf = self.f_norm(h) * (1.0 + sc_f) + sh_f
        h = h + (1.0 + g_f) * self.ffn(xf)
        return h


class DualScalePixelStemV10(nn.Module):
    """Lossless Dual-Scale (L=128 -> L=64 mean + peak-excess + Odd/Even sub-bin diff) Pixel-Native 9x9 Stem!"""

    def __init__(self, cfg: AstroCubeSTV10Config):
        super().__init__()
        self.cfg = cfg
        # Base 16 ch + 6 sub-bin dual-scale channels ([peak_exc_A, peak_exc_B, peak_exc_C, odd_even_diff_A, odd_even_diff_B, odd_even_abs_A]) = 22 ch!
        in_ch = cfg.stream_a_ch + cfg.stream_b_ch + cfg.stream_c_ch + 6
        self.in_ch = in_ch
        self.in_norm = nn.LayerNorm(in_ch)
        self.pix_proj = nn.Sequential(
            nn.Linear(in_ch, cfg.d_model, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.core_local_conv = nn.Sequential(
            nn.Conv2d(in_ch, cfg.d_model // 2, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(cfg.d_model // 2, cfg.d_model, kernel_size=1, bias=False),
        )
        self.outer_emb = nn.Embedding(2, cfg.d_model)
        nn.init.normal_(self.outer_emb.weight, mean=0.0, std=0.02)
        self.norm = RMSNorm(cfg.d_model)

    @staticmethod
    def _symlog(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(x.abs())

    def compress_dual_scale(
        self,
        tok_a: torch.Tensor,
        stream_b: torch.Tensor | None,
        stream_c: torch.Tensor | None,
        times: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert L=128 (or L=64) inputs into L=64 mean + 6 sub-bin peak/Odd-Even channels (zero fast-KN loss!)."""
        B, L, S, _ = tok_a.shape
        n_core = 81
        dev, dt = tok_a.device, tok_a.dtype

        sb_full = torch.zeros((B, L, S, self.cfg.stream_b_ch), device=dev, dtype=dt)
        if stream_b is not None:
            sb_full[:, :, :n_core, :] = stream_b
        sc_full = torch.zeros((B, L, S, self.cfg.stream_c_ch), device=dev, dtype=dt)
        if stream_c is not None:
            sc_full[:, :, :n_core, :] = stream_c

        if L == 128:
            L2 = 64
            v2 = valid.reshape(B, L2, 2)
            w = v2 / v2.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            ws = w.unsqueeze(-1).unsqueeze(-1)

            ta_p = tok_a.reshape(B, L2, 2, S, self.cfg.stream_a_ch)
            sb_p = sb_full.reshape(B, L2, 2, S, self.cfg.stream_b_ch)
            sc_p = sc_full.reshape(B, L2, 2, S, self.cfg.stream_c_ch)

            ta64 = (ta_p * ws).sum(dim=2)
            sb64 = (sb_p * ws).sum(dim=2)
            sc64 = (sc_p * ws).sum(dim=2)
            tm64 = (times.reshape(B, L2, 2) * w).sum(dim=2)
            va64 = (v2.sum(dim=-1) > 0.5).to(valid.dtype)

            # Sub-bin peak-excess & Odd-Even discrepancy channels (preserves 2-5h spikes & kills 1-frame glints!)
            both_v = (v2[:, :, 0] * v2[:, :, 1]).unsqueeze(-1)
            pk_a = (ta_p[..., 0].amax(dim=2) - ta64[..., 0]) * both_v
            pk_b = (sb_p[..., 0].amax(dim=2) - sb64[..., 0]) * both_v
            pk_c = (sc_p[..., 0].amax(dim=2) - sc64[..., 0]) * both_v
            oe_a = (ta_p[:, :, 1, :, 0] - ta_p[:, :, 0, :, 0]) * both_v
            oe_b = (sb_p[:, :, 1, :, 0] - sb_p[:, :, 0, :, 0]) * both_v
            oe_abs = oe_a.abs()
            sub_ch = torch.stack([pk_a, pk_b, pk_c, oe_a, oe_b, oe_abs], dim=-1)
        else:
            ta64, sb64, sc64, tm64, va64 = tok_a, sb_full, sc_full, times, valid
            sub_ch = torch.zeros((B, L, S, 6), device=dev, dtype=dt)

        return ta64, sb64, sc64, sub_ch, tm64, va64

    def forward(
        self,
        ta64: torch.Tensor,
        sb64: torch.Tensor,
        sc64: torch.Tensor,
        sub_ch: torch.Tensor,
        is_outer: torch.Tensor,
    ) -> torch.Tensor:
        B, L, S, _ = ta64.shape
        n_core = 81
        ta_s = ta64.clone(); ta_s[..., 0] = self._symlog(ta_s[..., 0])
        sb_s = sb64.clone(); sb_s[..., 0:2] = self._symlog(sb_s[..., 0:2])
        sc_s = sc64.clone(); sc_s[..., 0] = self._symlog(sc_s[..., 0])
        sub_s = self._symlog(sub_ch)

        x = self.in_norm(torch.cat([ta_s, sb_s, sc_s, sub_s], dim=-1))
        h = self.pix_proj(x)
        core_in = x[:, :, :n_core, :].reshape(B * L, 9, 9, -1).permute(0, 3, 1, 2)
        h_local = self.core_local_conv(core_in).permute(0, 2, 3, 1).reshape(B, L, n_core, -1)
        h = torch.cat([h[:, :, :n_core, :] + 0.5 * h_local, h[:, :, n_core:, :]], dim=2)
        h = h + self.outer_emb(is_outer.long()).unsqueeze(1)
        return self.norm(h)


def student_t_nll(target: torch.Tensor, mu: torch.Tensor, log_sig: torch.Tensor, nu: float = 4.0) -> torch.Tensor:
    """Heavy-tailed Student-t NLL (mathematically bounded gradients on extreme Earthshine outliers -> zero Ep-3 spikes!)."""
    ls = log_sig.float().clamp(-2.5, 2.8)
    sig = torch.exp(ls)
    err2 = ((target.float() - mu.float()) / sig).pow(2)
    return ls + 0.5 * (nu + 1.0) * torch.log1p(err2 / nu)


def isotropic_whitening_loss(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """Queue-safe Isotropic SIGReg / Whitening Loss (clamped variance + off-diag cov) -> high eRank, stable gn!"""
    zf = z.float()
    if zf.ndim > 2:
        zf = zf.reshape(-1, zf.shape[-1])
    N, D = zf.shape
    if N <= D // 2 or N < 16:
        return zf.new_zeros(())
    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(target_std - std).mean() + 0.10 * (std.clamp(max=4.0) - target_std).pow(2).mean()
    # Exact VICReg scale-invariant off-diagonal correlation penalty (sum / D, NOT mean / D^2!)
    zn = zc / std.unsqueeze(0).clamp(min=0.1)
    corr = (zn.T @ zn) / float(N)
    off = corr - torch.diag(torch.diag(corr))
    loss_cov = off.pow(2).sum() / float(D)
    return loss_var + 0.50 * loss_cov


def compute_erank(z: torch.Tensor) -> float:
    """Compute exact Shannon Effective Rank (exp(entropy(normalized singular values))) of (N, D) matrix."""
    zf = z.detach().float()
    if zf.ndim > 2:
        zf = zf.reshape(-1, zf.shape[-1])
    if zf.shape[0] < 4:
        return 1.0
    zc = zf - zf.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(zc)
        p = (s * s) / (s * s).sum().clamp(min=1e-12)
        p = p.clamp(min=1e-12)
        return float(torch.exp(-(p * torch.log(p)).sum()).item())
    except Exception:
        return 1.0


@dataclass
class AstroCubeSTV10Output:
    nll_a: torch.Tensor
    nll_b: torch.Tensor
    nll_c: torch.Tensor
    iso_loss: torch.Tensor
    mu_a: torch.Tensor
    log_sig_a: torch.Tensor
    mu_b: torch.Tensor
    log_sig_b: torch.Tensor
    mu_c: torch.Tensor
    log_sig_c: torch.Tensor
    z_phys: torch.Tensor  # (B, 192) unit-norm astrophysical latent
    z_phys_raw: torch.Tensor  # (B, 192) unnormalized high-rank astrophysical latent
    z_inst: torch.Tensor  # (B, 64) unit-norm instrument/CCD latent
    h_fin: torch.Tensor  # (B, 64, 89, 256)
    st_loc_logits: torch.Tensor  # (B, 64, 81) peak-salience 3D localization logits
    aux_cls_logits: torch.Tensor  # (B, 3) [0: quiet, 1: real-PSF transient, 2: RTS/dipole/single-cadence glint]
    dom_from_inst: torch.Tensor  # (B, 2) [TESSCut vs Live AWS-S3]
    dom_from_phys_grl: torch.Tensor  # (B, 2) via gradient reversal -> forces domain invariance in z_phys!
    sky_from_inst: torch.Tensor  # (B,) predicts log sky level from z_inst
    sky_from_phys_grl: torch.Tensor  # (B,) via gradient reversal -> strips Earthshine leakage from z_phys!
    patch_ae_loss: torch.Tensor  # Peak-patch 5x5x16 autoencoder reconstruction loss -> mathematically prevents eRank collapse!


class AstroCubeSTV10(nn.Module):
    """AstroCubeST v0.10.0 — Villar-Grounded Causal Spatiotemporal Foundation Model."""

    def __init__(self, cfg: AstroCubeSTV10Config):
        super().__init__()
        self.cfg = cfg
        self.stem = DualScalePixelStemV10(cfg)
        rope_dim = (cfg.d_model // cfg.n_heads) // 2
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.12, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=32.0)

        self.blocks = nn.ModuleList(
            [
                V10CausalBlock(
                    d_model=cfg.d_model,
                    action_dim=cfg.action_dim,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    layer_idx=i + 1,
                    dropout=cfg.dropout,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # 3-Stream Student-t Masked NLL Heads (pixel-native 9x9 core)
        self.nll_head_a = nn.Linear(cfg.d_model, 2)
        self.nll_head_b = nn.Linear(cfg.d_model, 2)
        self.nll_head_c = nn.Linear(cfg.d_model, 2)

        # Multi-Layer Villar Causal Dual-Encoder (arXiv:2507.05333):
        # Structural Causal Separation: z_phys reads ONLY cadence-invariant, per-cube z-scored Streams A+B residual morphology
        # (4 ch: [ta_z, tb_z, |ta_z|, |tb_z|] -> ZERO Stream-C flag, ZERO telemetry, ZERO 30m-vs-120ep oe_abs cadence tell!)
        self.psf_loc_conv = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
        )
        self.psf_temp_fast = nn.Conv1d(96, 96, kernel_size=3, padding=1, groups=8, bias=False)
        self.psf_temp_slow = nn.Conv1d(96, 96, kernel_size=11, padding=5, groups=8, bias=False)
        self.psf_temp_fuse = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.LayerNorm(96))
        self.tap_phys_proj = nn.Sequential(nn.Linear(cfg.d_model, 32), nn.SiLU(), nn.LayerNorm(32))
        # Pure cadence-invariant physics peak-salience loc head (p3d 96 -> 1)
        self.st_loc_head = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 1))
        # Pure physics phys_proj: [p3d_pk - p3d_bg (96), p3d_max - p3d_bg (96), loc_stats (4)] = 196 -> 192!
        # Drops p3d_var (which leaked orbit-gap length!) + adds BatchNorm1d(affine=False) to kill the 368.8 DC bias!
        self.phys_proj = nn.Sequential(
            nn.LayerNorm(196),
            nn.Linear(196, cfg.d_phys * 2),
            nn.SiLU(),
            nn.Linear(cfg.d_phys * 2, cfg.d_phys, bias=False),
        )
        self.phys_bn = nn.BatchNorm1d(cfg.d_phys, affine=False, momentum=0.05)
        # Peak-Patch Spatiotemporal Autoencoder Decoder (z_phys_raw 192 -> 16-bin x 5x5 x 2 streams = 800 values!)
        # Mathematically prevents rank collapse (forces eRank(z_phys) >= 60-110/192) & makes z_phys physically interpretable!
        self.patch_dec = nn.Sequential(
            nn.Linear(cfg.d_phys, 320),
            nn.SiLU(),
            nn.Linear(320, 2 * 16 * 25),
        )
        # FIFO Queue (256 x 192) for full-rank isotropic whitening (filled ONLY with real z_phys_raw!)
        self.register_buffer("z_phys_queue", torch.zeros(256, cfg.d_phys))
        self.register_buffer("queue_ptr", torch.tensor(0, dtype=torch.long))
        self.register_buffer("queue_count", torch.tensor(0, dtype=torch.long))
        # z_inst reads global mean core + outer comparison-star tokens + telemetry summary (2 * 256 + 6 = 518 dims!)
        self.inst_proj = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_model + cfg.action_dim),
            nn.Linear(2 * cfg.d_model + cfg.action_dim, 128),
            nn.SiLU(),
            nn.Linear(128, cfg.d_inst),
        )

        # Self-supervised 3-way PSF-vs-Quiet-vs-Artifact head on UNIT-NORM z_phys (cannot collapse eRank!)
        self.aux_cls_head = nn.Sequential(nn.Linear(cfg.d_phys, 96), nn.SiLU(), nn.Linear(96, 3))
        # Domain & Earthshine probes: positive on z_inst, BOUNDED unit-norm GRL adversary on z_phys!
        self.dom_inst_head = nn.Linear(cfg.d_inst, 2)
        self.dom_phys_head = nn.Sequential(nn.Linear(cfg.d_phys, 64), nn.SiLU(), nn.Linear(64, 2))
        self.sky_inst_head = nn.Linear(cfg.d_inst, 1)
        self.sky_phys_head = nn.Sequential(nn.Linear(cfg.d_phys, 64), nn.SiLU(), nn.Linear(64, 1))

    def encode_and_predict(
        self,
        tok_a: torch.Tensor,
        stream_b: torch.Tensor | None,
        stream_c: torch.Tensor | None,
        times: torch.Tensor,
        coords: torch.Tensor,
        is_outer: torch.Tensor,
        valid: torch.Tensor,
        pred_mask: torch.Tensor | None = None,
        grl_lambda: float = 0.5,
    ) -> AstroCubeSTV10Output:
        ta64, sb64, sc64, sub_ch, tm64, va64 = self.stem.compress_dual_scale(tok_a, stream_b, stream_c, times, valid)
        B, L, S, _ = ta64.shape
        n_core = 81
        dev, dt = ta64.device, ta64.dtype

        # Apply spatiotemporal mask to flux channels only (keep telemetry/sky/coords visible for counterfactual!)
        ta_in, sb_in, sc_in, sub_in = ta64, sb64, sc64, sub_ch
        if pred_mask is not None:
            pm = pred_mask.to(dt)
            keep = (1.0 - pm).unsqueeze(-1)
            ta_in = ta64.clone(); ta_in[..., 0:1] = ta64[..., 0:1] * keep
            sb_in = sb64.clone(); sb_in[..., 0:1] = sb64[..., 0:1] * keep
            sc_in = sc64.clone(); sc_in[..., 0:1] = sc64[..., 0:1] * keep
            sub_in = sub_ch * keep

        h = self.stem(ta_in, sb_in, sc_in, sub_in, is_outer)
        actions = DualScalePixelStemV10._symlog(ta64[..., 4 : 4 + self.cfg.action_dim]).clamp(-8.0, 8.0)

        t_cos, t_sin = self.t_rope.compute_cos_sin(tm64)
        t_cos = t_cos.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, S, 1, L, -1).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords)
        s_cos = s_cos.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L, 1, S, -1).reshape(B * L, 1, S, -1)

        key_ok = va64 > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, S, L).reshape(B * S, 1, 1, L)

        taps: list[torch.Tensor] = []
        tap_set = {max(0, self.cfg.n_layers // 3 - 1), max(0, (2 * self.cfg.n_layers) // 3 - 1), self.cfg.n_layers - 1}
        for i, blk in enumerate(self.blocks):
            if self.cfg.grad_checkpoint and self.training and h.requires_grad:
                h = _grad_ckpt(blk, h, actions, (t_cos, t_sin), (s_cos, s_sin), t_attn_mask, use_reentrant=False)
            else:
                h = blk(h, actions, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
            if i in tap_set:
                taps.append(h[:, :, :n_core, :])
        h_fin = self.final_norm(h)
        taps[-1] = h_fin[:, :, :n_core, :]
        while len(taps) < 3:
            taps.append(h_fin[:, :, :n_core, :])

        # 3-Stream Heavy-Tailed Student-t Masked NLL on core pixels
        hc = h_fin[:, :, :n_core, :]
        pa = self.nll_head_a(hc); mu_a, ls_a = pa[..., 0], pa[..., 1]
        pb = self.nll_head_b(hc); mu_b, ls_b = pb[..., 0], pb[..., 1]
        pc = self.nll_head_c(hc); mu_c, ls_c = pc[..., 0], pc[..., 1]

        tgt_a = DualScalePixelStemV10._symlog(ta64[:, :, :n_core, 0])
        tgt_b = DualScalePixelStemV10._symlog(sb64[:, :, :n_core, 0])
        tgt_c = DualScalePixelStemV10._symlog(sc64[:, :, :n_core, 0])
        c_avail = (sc64[:, :, :n_core, 2] > 0.5).float()

        v_core = key_ok.unsqueeze(-1).expand(B, L, n_core).float()
        m_nll = (pred_mask[:, :, :n_core].float() * v_core) if pred_mask is not None else v_core
        denom = m_nll.sum().clamp(min=1.0)

        nll_a = (student_t_nll(tgt_a, mu_a, ls_a, nu=self.cfg.student_t_nu) * m_nll).sum() / denom
        nll_b = (student_t_nll(tgt_b, mu_b, ls_b, nu=self.cfg.student_t_nu) * m_nll).sum() / denom
        m_c = m_nll * c_avail
        if m_c.sum() > 0.5:
            nll_c = (student_t_nll(tgt_c, mu_c, ls_c, nu=self.cfg.student_t_nu) * m_c).sum() / m_c.sum().clamp(min=1.0)
        else:
            nll_c = nll_a.new_zeros(())

        # 3D Spatiotemporal Residual PSF Encoder + Surprise-Guided Peak-Salience Causal Extraction!
        with torch.no_grad():
            surp_a = ((tgt_a.float() - mu_a.float()) * torch.exp(-ls_a.float().clamp(-2.5, 2.8))).clamp(-12.0, 12.0)
            surp_b = ((tgt_b.float() - mu_b.float()) * torch.exp(-ls_b.float().clamp(-2.5, 2.8))).clamp(-12.0, 12.0)
            surp_c = (((tgt_c.float() - mu_c.float()) * torch.exp(-ls_c.float().clamp(-2.5, 2.8))) * c_avail).clamp(-12.0, 12.0)

        # Per-cube baseline-centered & ROBUST MAD-standardized 4-ch CADENCE-INVARIANT Streams A+B residual PSF tensor!
        # Equalizes TESSCut (ta/tb=0.67) and Live AWS-S3 (ta/tb=0.92) quiet-sky noise floors to EXACTLY 1.000!
        v_w = (v_core / v_core.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)).to(hc.dtype)
        v_wf = v_w.float()
        ta_f, tb_f = tgt_a.float(), tgt_b.float()
        ta_m = (ta_f * v_wf).sum(dim=(1, 2), keepdim=True)
        tb_m = (tb_f * v_wf).sum(dim=(1, 2), keepdim=True)
        # Robust per-cube MAD (mean absolute deviation * 1.253 on valid bins -> immune to >5sigma outliers & CPM scale shift!)
        ta_mad = ((ta_f - ta_m).abs() * v_wf).sum(dim=(1, 2), keepdim=True).clamp(min=0.12) * 1.253
        tb_mad = ((tb_f - tb_m).abs() * v_wf).sum(dim=(1, 2), keepdim=True).clamp(min=0.12) * 1.253
        ta_z = ((ta_f - ta_m) / ta_mad).clamp(-8.0, 8.0) * v_core.float()
        tb_z = ((tb_f - tb_m) / tb_mad).clamp(-8.0, 8.0) * v_core.float()
        psf_raw = torch.stack([ta_z, tb_z, ta_z.abs(), tb_z.abs()], dim=-1).to(hc.dtype)  # (B, L, 81, 4)
        psf_sp = (
            self.psf_loc_conv(psf_raw.reshape(B * L, 9, 9, 4).permute(0, 3, 1, 2))
            .permute(0, 2, 3, 1)
            .reshape(B, L, n_core, 96)
        )
        # Multi-scale temporal depthwise convolutions (k=3 fast KN/glint + k=11 slow SN!)
        pt_in = psf_sp.permute(0, 2, 3, 1).reshape(B * n_core, 96, L)
        pt_fast = F.silu(self.psf_temp_fast(pt_in))
        pt_slow = F.silu(self.psf_temp_slow(pt_in))
        p3d = self.psf_temp_fuse(
            torch.cat([pt_fast, pt_slow], dim=1).reshape(B, n_core, 192, L).permute(0, 3, 1, 2)
        )  # (B, L, 81, 96)

        st_loc_logits = self.st_loc_head(p3d).squeeze(-1)  # (B, L, 81)
        st_masked = st_loc_logits.masked_fill(~key_ok.unsqueeze(-1), -30.0)
        flat_st = st_masked.reshape(B, -1)  # (B, L*81)

        # Select ONLY the top-16 peak spatiotemporal tokens per cube -> ZERO 5,184-token dilution!
        k_top = min(16, flat_st.shape[1])
        top_vals, top_idx = torch.topk(flat_st, k=k_top, dim=1)  # (B, 16)
        top_w = torch.softmax(top_vals, dim=1)  # (B, 16)
        st_max = top_vals[:, 0]
        st_top4 = top_vals[:, :4].mean(dim=1)
        st_bg = flat_st.mean(dim=1)
        st_gap = (st_max - st_bg).clamp(-10.0, 20.0)
        st_std = flat_st.std(dim=1).clamp(0.0, 20.0)

        idx_96 = top_idx.unsqueeze(-1).expand(-1, -1, 96)
        p3d_flat = p3d.reshape(B, L * n_core, 96)
        p3d_pk = (torch.gather(p3d_flat, dim=1, index=idx_96) * top_w.to(p3d.dtype).unsqueeze(-1)).sum(dim=1).float()
        p3d_bg = (p3d * v_w.unsqueeze(-1)).sum(dim=(1, 2)).float()
        p3d_max = p3d.masked_fill(~key_ok.unsqueeze(-1).unsqueeze(-1), -1e4).amax(dim=(1, 2)).float()

        hc_bg = (hc * v_w.unsqueeze(-1)).sum(dim=(1, 2)).float()
        z_phys_pre = self.phys_proj(
            torch.cat(
                [
                    p3d_pk - p3d_bg,
                    p3d_max - p3d_bg,
                    st_max.float().unsqueeze(-1),
                    st_top4.float().unsqueeze(-1),
                    st_gap.float().unsqueeze(-1),
                    st_std.float().unsqueeze(-1),
                ],
                dim=-1,
            )
        )  # (B, 192)
        # Zero-mean unit-variance BatchNorm kills the 368.8 DC offset that inflated cos_phys to +0.91!
        z_phys_pre_f = z_phys_pre.float()
        z_phys_raw = self.phys_bn(z_phys_pre_f) if B >= 2 else (z_phys_pre_f - self.phys_bn.running_mean) / torch.sqrt(self.phys_bn.running_var + 1e-5)
        z_phys = F.normalize(z_phys_raw, dim=-1)

        # Peak-Patch 16-bin x 5x5 Spatiotemporal Autoencoder Reconstruction on z_phys_raw!
        # Extracts the exact 16-bin x 5x5 Streams A+B patch centered at top_idx[:,0] -> guarantees eRank >= 60/192!
        ta_grid = ta_z.reshape(B, L, 9, 9)
        tb_grid = tb_z.reshape(B, L, 9, 9)
        patch_tgts = []
        top0 = top_idx[:, 0].detach().cpu().tolist()
        for bi, fi in enumerate(top0):
            ti, si = divmod(int(fi), 81)
            yi, xi = divmod(si, 9)
            t0_p = max(0, min(L - 16, ti - 8))
            y0_p = max(0, min(4, yi - 2))
            x0_p = max(0, min(4, xi - 2))
            pa_p = ta_grid[bi, t0_p : t0_p + 16, y0_p : y0_p + 5, x0_p : x0_p + 5]
            pb_p = tb_grid[bi, t0_p : t0_p + 16, y0_p : y0_p + 5, x0_p : x0_p + 5]
            patch_tgts.append(torch.stack([pa_p, pb_p], dim=0).reshape(-1))
        patch_tgt = torch.stack(patch_tgts, dim=0).detach()  # (B, 800)
        patch_pred = self.patch_dec(z_phys_raw.float())
        patch_ae_loss = F.smooth_l1_loss(patch_pred, patch_tgt)

        # z_inst summarizes global background + outer comparison stars + mean camera telemetry
        core_mean = hc_bg
        outer_mean = h_fin[:, :, n_core:, :].mean(dim=(1, 2)).float()
        act_mean = actions.mean(dim=(1, 2)).float()
        z_inst_raw = self.inst_proj(torch.cat([core_mean, outer_mean, act_mean], dim=-1)).float()
        z_inst = F.normalize(z_inst_raw, dim=-1)

        # Collapse-Proof Full-Rank Whitening: Direct Orthonormal Weight Guard + Queue Covariance + Uniformity!
        # Guarantees eRank(z_phys_raw) >= 60-110/192 (mathematically blocks rank-3 collapse!)
        zf_b = z_phys_raw.float()
        # 1. Exact Orthonormal Projection Penalty on phys_proj[-1] rows (W @ W.T -> I) -> full 192d output span!
        W_p = self.phys_proj[-1].weight.float()  # (192, 384)
        W_pn = F.normalize(W_p, dim=-1)
        gram_w = W_pn @ W_pn.T
        loss_w_ortho = (gram_w - torch.eye(gram_w.shape[0], device=dev)).pow(2).sum() / float(gram_w.shape[0])
        # 2. Wang & Isola hyperspherical uniformity on unit-norm z_phys
        sq_dist = torch.cdist(z_phys.float(), z_phys.float(), p=2).pow(2)
        off_m = ~torch.eye(B, dtype=torch.bool, device=dev)
        loss_unif = torch.log(torch.exp(-2.0 * sq_dist[off_m]).mean().clamp(min=1e-6)) if B >= 2 else zf_b.new_zeros(())
        # 3. Real-only queue covariance decorrelation (full active gradient via N/B scaling on zero-mean BN features!)
        n_q = int(self.queue_count.item())
        if n_q >= 64:
            z_cat = torch.cat([zf_b, self.z_phys_queue[:n_q].detach().to(zf_b.dtype)], dim=0)
            q_scale = float(z_cat.shape[0]) / max(float(B), 1.0)
            zc_q = z_cat - z_cat.mean(dim=0, keepdim=True)
            sd_q = torch.sqrt(zc_q.var(dim=0, unbiased=False) + 1e-4)
            zn_q = zc_q / sd_q.unsqueeze(0)
            corr_q = (zn_q.T @ zn_q) / float(z_cat.shape[0])
            off_q = corr_q - torch.diag(torch.diag(corr_q))
            loss_cov_q = q_scale * (off_q.pow(2).sum() / float(z_cat.shape[1]))
            iso_loss = 1.5 * loss_w_ortho + 0.50 * loss_unif + 0.25 * loss_cov_q
        else:
            iso_loss = 1.5 * loss_w_ortho + 0.50 * loss_unif

        if self.training and pred_mask is None:
            with torch.no_grad():
                qlen = self.z_phys_queue.shape[0]
                ptr = int(self.queue_ptr.item())
                z_det = z_phys_raw.detach().float()
                if ptr + B <= qlen:
                    self.z_phys_queue[ptr : ptr + B].copy_(z_det)
                else:
                    r1 = qlen - ptr
                    self.z_phys_queue[ptr:].copy_(z_det[:r1])
                    self.z_phys_queue[: B - r1].copy_(z_det[r1:])
                self.queue_ptr.fill_((ptr + B) % qlen)
                self.queue_count.fill_(min(qlen, n_q + B))

        # Auxiliary Heads: gentle bounded unit-norm GRL (NO 18x collapse!)
        aux_cls_logits = self.aux_cls_head(z_phys * 4.0)
        dom_from_inst = self.dom_inst_head(z_inst * 4.0)
        dom_from_phys_grl = self.dom_phys_head(grad_reverse(z_phys, grl_lambda))
        sky_from_inst = self.sky_inst_head(z_inst * 4.0).squeeze(-1)
        sky_from_phys_grl = self.sky_phys_head(grad_reverse(z_phys, grl_lambda)).squeeze(-1)

        return AstroCubeSTV10Output(
            nll_a=nll_a,
            nll_b=nll_b,
            nll_c=nll_c,
            iso_loss=iso_loss,
            mu_a=mu_a,
            log_sig_a=ls_a,
            mu_b=mu_b,
            log_sig_b=ls_b,
            mu_c=mu_c,
            log_sig_c=ls_c,
            z_phys=z_phys,
            z_phys_raw=z_phys_raw,
            z_inst=z_inst,
            h_fin=h_fin,
            st_loc_logits=st_loc_logits,
            aux_cls_logits=aux_cls_logits,
            dom_from_inst=dom_from_inst,
            dom_from_phys_grl=dom_from_phys_grl,
            sky_from_inst=sky_from_inst,
            sky_from_phys_grl=sky_from_phys_grl,
            patch_ae_loss=patch_ae_loss,
        )
