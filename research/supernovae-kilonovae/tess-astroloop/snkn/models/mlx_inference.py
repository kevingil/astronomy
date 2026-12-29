"""Modular Apple MLX (0.33+) Compiled Stage-2 Inference Engine for AstroCubeST v0.10.x.

Loads exact PyTorch `.pt` weights once at startup into `mx.bfloat16` compiled Metal graphs
(`mx.compile`, `mx.fast.scaled_dot_product_attention`, `mx.fast.rms_norm`), eliminating:
  - PyTorch MPS launch/dispatch overhead
  - Training-only dead compute inside inference passes (Peak-Patch AE Python `.tolist()` syncs,
    unused counterfactual causal branches)
  - Redundant GPU<->CPU copies (consumes zero-copy NumPy arrays directly from C++20 `libastro_fast`)

Encapsulated behind `maybe_convert_to_mlx(pt_model)` so callers (`DualArchitectureEnsembleDetector`)
stay backend-agnostic with automatic PyTorch fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as mnn
import numpy as np
import torch


def _t2m(t: torch.Tensor, dtype=mx.bfloat16) -> mx.array:
    return mx.array(t.detach().float().cpu().numpy()).astype(dtype)


def _t2m_f32(t: torch.Tensor) -> mx.array:
    return mx.array(t.detach().float().cpu().numpy()).astype(mx.float32)


def _symlog(x: mx.array) -> mx.array:
    return mx.sign(x) * mx.log1p(mx.abs(x))


def _apply_rope_pair(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    c = cos.astype(q.dtype)
    s = sin.astype(q.dtype)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_rot = mx.stack([q1 * c - q2 * s, q1 * s + q2 * c], axis=-1).reshape(q.shape)
    k_rot = mx.stack([k1 * c - k2 * s, k1 * s + k2 * c], axis=-1).reshape(k.shape)
    return q_rot, k_rot


def _copy_linear(pt_lin: torch.nn.Linear, dtype=mx.bfloat16) -> mnn.Linear:
    has_bias = pt_lin.bias is not None
    ml = mnn.Linear(pt_lin.in_features, pt_lin.out_features, bias=has_bias)
    ml.weight = _t2m(pt_lin.weight, dtype)
    if has_bias:
        ml.bias = _t2m(pt_lin.bias, dtype)
    return ml


class MLXFastLayerNorm(mnn.Module):
    """Exact float32-accumulated Metal LayerNorm via mx.fast.layer_norm (matches PyTorch autocast!)."""

    def __init__(self, weight: mx.array | None, bias: mx.array | None, eps: float = 1e-5):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.eps = float(eps)

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(x.dtype) if self.weight is not None else None
        b = self.bias.astype(x.dtype) if self.bias is not None else None
        return mx.fast.layer_norm(x, w, b, self.eps)


def _copy_layernorm(pt_ln: torch.nn.LayerNorm, dtype=mx.bfloat16) -> MLXFastLayerNorm:
    w = _t2m(pt_ln.weight, dtype) if pt_ln.elementwise_affine else None
    b = _t2m(pt_ln.bias, dtype) if pt_ln.elementwise_affine else None
    return MLXFastLayerNorm(w, b, eps=float(pt_ln.eps))


def _copy_conv2d(pt_conv: torch.nn.Conv2d, dtype=mx.bfloat16) -> mnn.Conv2d:
    has_bias = pt_conv.bias is not None
    kh, kw = pt_conv.kernel_size
    sh, sw = pt_conv.stride
    ph, pw = pt_conv.padding
    mc = mnn.Conv2d(
        pt_conv.in_channels,
        pt_conv.out_channels,
        kernel_size=(kh, kw),
        stride=(sh, sw),
        padding=(ph, pw),
        groups=pt_conv.groups,
        bias=has_bias,
    )
    # PyTorch (O, I/g, kH, kW) -> MLX NHWC (O, kH, kW, I/g)
    w = pt_conv.weight.detach().float().cpu().numpy().transpose(0, 2, 3, 1)
    mc.weight = mx.array(w).astype(dtype)
    if has_bias:
        mc.bias = _t2m(pt_conv.bias, dtype)
    return mc


def _copy_conv1d(pt_conv: torch.nn.Conv1d, dtype=mx.bfloat16) -> mnn.Conv1d:
    has_bias = pt_conv.bias is not None
    mc = mnn.Conv1d(
        pt_conv.in_channels,
        pt_conv.out_channels,
        kernel_size=pt_conv.kernel_size[0],
        stride=pt_conv.stride[0],
        padding=pt_conv.padding[0],
        groups=pt_conv.groups,
        bias=has_bias,
    )
    # PyTorch (O, I/g, K) -> MLX NLC (O, K, I/g)
    w = pt_conv.weight.detach().float().cpu().numpy().transpose(0, 2, 1)
    mc.weight = mx.array(w).astype(dtype)
    if has_bias:
        mc.bias = _t2m(pt_conv.bias, dtype)
    return mc


class MLXRMSNorm(mnn.Module):
    def __init__(self, weight: mx.array, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.eps = float(eps)

    @classmethod
    def from_torch(cls, pt_norm, dtype=mx.bfloat16) -> "MLXRMSNorm":
        return cls(_t2m(pt_norm.weight, dtype), eps=float(getattr(pt_norm, "eps", 1e-6)))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class MLXSwiGLU(mnn.Module):
    def __init__(self, w_gate_up: mnn.Linear, w_down: mnn.Linear):
        super().__init__()
        self.w_gate_up = w_gate_up
        self.w_down = w_down

    @classmethod
    def from_torch(cls, pt_ffn, dtype=mx.bfloat16) -> "MLXSwiGLU":
        return cls(_copy_linear(pt_ffn.w_gate_up, dtype), _copy_linear(pt_ffn.w_down, dtype))

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w_gate_up(x), 2, axis=-1)
        return self.w_down(mnn.silu(gate) * up)


class MLXContinuousRoPE1D:
    def __init__(self, inv_freq: mx.array):
        self.inv_freq = inv_freq  # (dim/2,) float32

    @classmethod
    def from_torch(cls, pt_rope) -> "MLXContinuousRoPE1D":
        return cls(_t2m_f32(pt_rope.inv_freq))

    def compute_cos_sin(self, times: mx.array) -> tuple[mx.array, mx.array]:
        angles = times.astype(mx.float32)[..., None] * self.inv_freq[None, None, :]
        return mx.cos(angles)[:, None, :, :], mx.sin(angles)[:, None, :, :]


class MLXSpatialRoPE2D:
    def __init__(self, inv_freq: mx.array):
        self.inv_freq = inv_freq  # (dim/4,) float32

    @classmethod
    def from_torch(cls, pt_rope) -> "MLXSpatialRoPE2D":
        return cls(_t2m_f32(pt_rope.inv_freq))

    def compute_cos_sin(self, coords: mx.array) -> tuple[mx.array, mx.array]:
        c_f = coords.astype(mx.float32)
        ang_x = c_f[..., 0:1] * self.inv_freq[None, None, :]
        ang_y = c_f[..., 1:2] * self.inv_freq[None, None, :]
        angles = mx.concatenate([ang_x, ang_y], axis=-1)
        return mx.cos(angles)[:, None, :, :], mx.sin(angles)[:, None, :, :]


class MLXQKNormDiffAttention(mnn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        qkv: mnn.Linear,
        q1_norm: MLXRMSNorm,
        k1_norm: MLXRMSNorm,
        q2_norm: MLXRMSNorm,
        k2_norm: MLXRMSNorm,
        o_proj: mnn.Linear,
        sub_norm: MLXRMSNorm,
        lam_scalar: float,
        out_scale: float,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sub_dim = self.head_dim // 2
        self.scale = 1.0 / math.sqrt(self.sub_dim)
        self.qkv = qkv
        self.q1_norm = q1_norm
        self.k1_norm = k1_norm
        self.q2_norm = q2_norm
        self.k2_norm = k2_norm
        self.o_proj = o_proj
        self.sub_norm = sub_norm
        # Precomputed constant scalar lambda at inference time!
        self.lam_scalar = float(lam_scalar)
        self.out_scale = float(out_scale)

    @classmethod
    def from_torch(cls, pt_attn, dtype=mx.bfloat16) -> "MLXQKNormDiffAttention":
        lam = float(
            (
                torch.exp(torch.sum(pt_attn.lam_q1.detach().float() * pt_attn.lam_k1.detach().float()))
                - torch.exp(torch.sum(pt_attn.lam_q2.detach().float() * pt_attn.lam_k2.detach().float()))
                + pt_attn.lam_init
            ).item()
        )
        return cls(
            d_model=int(pt_attn.d_model),
            n_heads=int(pt_attn.n_heads),
            qkv=_copy_linear(pt_attn.qkv, dtype),
            q1_norm=MLXRMSNorm.from_torch(pt_attn.q1_norm, dtype),
            k1_norm=MLXRMSNorm.from_torch(pt_attn.k1_norm, dtype),
            q2_norm=MLXRMSNorm.from_torch(pt_attn.q2_norm, dtype),
            k2_norm=MLXRMSNorm.from_torch(pt_attn.k2_norm, dtype),
            o_proj=_copy_linear(pt_attn.o_proj, dtype),
            sub_norm=MLXRMSNorm.from_torch(pt_attn.sub_norm, dtype),
            lam_scalar=lam,
            out_scale=1.0 - float(pt_attn.lam_init),
        )

    def __call__(
        self,
        x: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array] | None = None,
        attn_mask: mx.array | None = None,
    ) -> mx.array:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q1, q2 = mx.split(q, 2, axis=-1)
        k1, k2 = mx.split(k, 2, axis=-1)

        q1, k1 = self.q1_norm(q1), self.k1_norm(k1)
        q2, k2 = self.q2_norm(q2), self.k2_norm(k2)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q1, k1 = _apply_rope_pair(q1, k1, cos, sin)
            q2, k2 = _apply_rope_pair(q2, k2, cos, sin)

        a1 = mx.fast.scaled_dot_product_attention(q1, k1, v, scale=self.scale, mask=attn_mask)
        a2 = mx.fast.scaled_dot_product_attention(q2, k2, v, scale=self.scale, mask=attn_mask)

        out = self.sub_norm(a1 - mx.array(self.lam_scalar, dtype=x.dtype) * a2) * mx.array(self.out_scale, dtype=x.dtype)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, N, D))


class MLXV10CausalBlock(mnn.Module):
    def __init__(self, pt_blk, dtype=mx.bfloat16):
        super().__init__()
        self.t_norm = MLXRMSNorm.from_torch(pt_blk.t_norm, dtype)
        self.s_norm = MLXRMSNorm.from_torch(pt_blk.s_norm, dtype)
        self.f_norm = MLXRMSNorm.from_torch(pt_blk.f_norm, dtype)
        self.t_attn = MLXQKNormDiffAttention.from_torch(pt_blk.t_attn, dtype)
        self.s_attn = MLXQKNormDiffAttention.from_torch(pt_blk.s_attn, dtype)
        self.ffn = MLXSwiGLU.from_torch(pt_blk.ffn, dtype)
        self.ada_lin = _copy_linear(pt_blk.ada[1], dtype)

    def __call__(self, h: mx.array, actions: mx.array, t_rope, s_rope, t_attn_mask) -> mx.array:
        B, L, S, D = h.shape
        sh_t, sc_t, g_t, sh_f, sc_f, g_f = mx.split(self.ada_lin(mnn.silu(actions)), 6, axis=-1)

        one = mx.array(1.0, dtype=h.dtype)
        xt = self.t_norm(h) * (one + sc_t) + sh_t
        xt = xt.transpose(0, 2, 1, 3).reshape(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask)
        xt = xt.reshape(B, S, L, D).transpose(0, 2, 1, 3)
        h = h + (one + g_t) * xt

        xs = self.s_norm(h).reshape(B * L, S, D)
        xs = self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None)
        h = h + xs.reshape(B, L, S, D)

        xf = self.f_norm(h) * (one + sc_f) + sh_f
        return h + (one + g_f) * self.ffn(xf)


class MLXHeadBlock(mnn.Module):
    def __init__(self, pt_blk, dtype=mx.bfloat16):
        super().__init__()
        self.t_norm = MLXRMSNorm.from_torch(pt_blk.t_norm, dtype)
        self.s_norm = MLXRMSNorm.from_torch(pt_blk.s_norm, dtype)
        self.f_norm = MLXRMSNorm.from_torch(pt_blk.f_norm, dtype)
        self.t_attn = MLXQKNormDiffAttention.from_torch(pt_blk.t_attn, dtype)
        self.s_attn = MLXQKNormDiffAttention.from_torch(pt_blk.s_attn, dtype)
        self.ffn = MLXSwiGLU.from_torch(pt_blk.ffn, dtype)

    def __call__(self, h: mx.array, t_rope, s_rope, t_attn_mask) -> mx.array:
        B, L, S, D = h.shape
        xt = self.t_norm(h).transpose(0, 2, 1, 3).reshape(B * S, L, D)
        xt = self.t_attn(xt, rope_cos_sin=t_rope, attn_mask=t_attn_mask).reshape(B, S, L, D).transpose(0, 2, 1, 3)
        h = h + xt
        xs = self.s_norm(h).reshape(B * L, S, D)
        h = h + self.s_attn(xs, rope_cos_sin=s_rope, attn_mask=None).reshape(B, L, S, D)
        return h + self.ffn(self.f_norm(h))


class MLXDualScalePixelStemV10(mnn.Module):
    def __init__(self, pt_stem, dtype=mx.bfloat16):
        super().__init__()
        self.stream_a_ch = int(pt_stem.cfg.stream_a_ch)
        self.stream_b_ch = int(pt_stem.cfg.stream_b_ch)
        self.stream_c_ch = int(pt_stem.cfg.stream_c_ch)
        self.in_norm = _copy_layernorm(pt_stem.in_norm, dtype)
        self.pix_l0 = _copy_linear(pt_stem.pix_proj[0], dtype)
        self.pix_l1 = _copy_linear(pt_stem.pix_proj[2], dtype)
        self.conv0 = _copy_conv2d(pt_stem.core_local_conv[0], dtype)
        self.conv1 = _copy_conv2d(pt_stem.core_local_conv[2], dtype)
        self.outer_weight = _t2m(pt_stem.outer_emb.weight, dtype)  # (2, D)
        self.norm = MLXRMSNorm.from_torch(pt_stem.norm, dtype)

    def compress_dual_scale(
        self,
        tok_a: mx.array,
        stream_b: mx.array,
        stream_c: mx.array,
        times: mx.array,
        valid: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        B, L, S, _ = tok_a.shape
        n_core = 81
        dt = tok_a.dtype

        pad_s = S - n_core
        if pad_s > 0:
            sb_full = mx.concatenate([stream_b, mx.zeros((B, L, pad_s, self.stream_b_ch), dtype=dt)], axis=2)
            sc_full = mx.concatenate([stream_c, mx.zeros((B, L, pad_s, self.stream_c_ch), dtype=dt)], axis=2)
        else:
            sb_full = stream_b
            sc_full = stream_c

        if L == 128:
            L2 = 64
            v2 = valid.reshape(B, L2, 2).astype(mx.float32)
            w = v2 / mx.maximum(mx.sum(v2, axis=-1, keepdims=True), 1e-4)
            ws = w[:, :, :, None, None].astype(dt)

            ta_p = tok_a.reshape(B, L2, 2, S, self.stream_a_ch)
            sb_p = sb_full.reshape(B, L2, 2, S, self.stream_b_ch)
            sc_p = sc_full.reshape(B, L2, 2, S, self.stream_c_ch)

            ta64 = mx.sum(ta_p * ws, axis=2)
            sb64 = mx.sum(sb_p * ws, axis=2)
            sc64 = mx.sum(sc_p * ws, axis=2)
            tm64 = mx.sum(times.reshape(B, L2, 2).astype(mx.float32) * w, axis=2)
            va64 = (mx.sum(v2, axis=-1) > 0.5).astype(mx.float32)

            both_v = (v2[:, :, 0] * v2[:, :, 1])[:, :, None].astype(dt)
            pk_a = (mx.max(ta_p[..., 0], axis=2) - ta64[..., 0]) * both_v
            pk_b = (mx.max(sb_p[..., 0], axis=2) - sb64[..., 0]) * both_v
            pk_c = (mx.max(sc_p[..., 0], axis=2) - sc64[..., 0]) * both_v
            oe_a = (ta_p[:, :, 1, :, 0] - ta_p[:, :, 0, :, 0]) * both_v
            oe_b = (sb_p[:, :, 1, :, 0] - sb_p[:, :, 0, :, 0]) * both_v
            oe_abs = mx.abs(oe_a)
            sub_ch = mx.stack([pk_a, pk_b, pk_c, oe_a, oe_b, oe_abs], axis=-1)
        else:
            ta64, sb64, sc64, tm64, va64 = tok_a, sb_full, sc_full, times.astype(mx.float32), valid.astype(mx.float32)
            sub_ch = mx.zeros((B, L, S, 6), dtype=dt)

        return ta64, sb64, sc64, sub_ch, tm64, va64

    def __call__(self, ta64: mx.array, sb64: mx.array, sc64: mx.array, sub_ch: mx.array, is_outer: mx.array) -> mx.array:
        B, L, S, _ = ta64.shape
        n_core = 81
        ta_s = mx.concatenate([_symlog(ta64[..., 0:1]), ta64[..., 1:]], axis=-1)
        sb_s = mx.concatenate([_symlog(sb64[..., 0:2]), sb64[..., 2:]], axis=-1)
        sc_s = mx.concatenate([_symlog(sc64[..., 0:1]), sc64[..., 1:]], axis=-1)
        sub_s = _symlog(sub_ch)

        x = self.in_norm(mx.concatenate([ta_s, sb_s, sc_s, sub_s], axis=-1))
        h = self.pix_l1(mnn.silu(self.pix_l0(x)))

        # MLX Conv2d uses NHWC directly -> zero permute overhead!
        core_in = x[:, :, :n_core, :].reshape(B * L, 9, 9, -1)
        h_local = self.conv1(mnn.silu(self.conv0(core_in))).reshape(B, L, n_core, -1)
        h_core = h[:, :, :n_core, :] + mx.array(0.5, dtype=h.dtype) * h_local
        h = mx.concatenate([h_core, h[:, :, n_core:, :]], axis=2)

        outer_idx = is_outer.astype(mx.int32)
        h = h + self.outer_weight[outer_idx][:, None, :, :]
        return self.norm(h)


class MLXAstroCubeSTV10Backbone(mnn.Module):
    def __init__(self, pt_bb, dtype=mx.bfloat16, need_causal_head: bool = False):
        super().__init__()
        self.action_dim = int(pt_bb.cfg.action_dim)
        self.d_model = int(pt_bb.cfg.d_model)
        self.stem = MLXDualScalePixelStemV10(pt_bb.stem, dtype)
        self.t_rope = MLXContinuousRoPE1D.from_torch(pt_bb.t_rope)
        self.s_rope = MLXSpatialRoPE2D.from_torch(pt_bb.s_rope)
        self.blocks = [MLXV10CausalBlock(blk, dtype) for blk in pt_bb.blocks]
        self.final_norm = MLXRMSNorm.from_torch(pt_bb.final_norm, dtype)
        self.nll_head_a = _copy_linear(pt_bb.nll_head_a, dtype)
        self.nll_head_b = _copy_linear(pt_bb.nll_head_b, dtype)
        self.nll_head_c = _copy_linear(pt_bb.nll_head_c, dtype)

        self.need_causal_head = bool(need_causal_head)
        if need_causal_head:
            self.psf_c0 = _copy_conv2d(pt_bb.psf_loc_conv[0], dtype)
            self.psf_c1 = _copy_conv2d(pt_bb.psf_loc_conv[2], dtype)
            self.psf_temp_fast = _copy_conv1d(pt_bb.psf_temp_fast, dtype)
            self.psf_temp_slow = _copy_conv1d(pt_bb.psf_temp_slow, dtype)
            self.psf_fuse_l0 = _copy_linear(pt_bb.psf_temp_fuse[0], dtype)
            self.psf_fuse_ln = _copy_layernorm(pt_bb.psf_temp_fuse[2], dtype)
            self.st_loc_l0 = _copy_linear(pt_bb.st_loc_head[0], dtype)
            self.st_loc_l1 = _copy_linear(pt_bb.st_loc_head[2], dtype)
            self.phys_ln = _copy_layernorm(pt_bb.phys_proj[0], dtype)
            self.phys_l0 = _copy_linear(pt_bb.phys_proj[1], dtype)
            self.phys_l1 = _copy_linear(pt_bb.phys_proj[3], dtype)
            self.bn_mean = _t2m_f32(pt_bb.phys_bn.running_mean)
            self.bn_inv_std = mx.rsqrt(_t2m_f32(pt_bb.phys_bn.running_var) + 1e-5)
            self.aux_l0 = _copy_linear(pt_bb.aux_cls_head[0], dtype)
            self.aux_l1 = _copy_linear(pt_bb.aux_cls_head[2], dtype)

    def _run_transformer(
        self,
        ta64: mx.array,
        sb64: mx.array,
        sc64: mx.array,
        sub_ch: mx.array,
        tm64: mx.array,
        va64: mx.array,
        coords: mx.array,
        is_outer: mx.array,
        mask_core: bool,
    ) -> tuple[mx.array, mx.array]:
        B, L, S, _ = ta64.shape
        n_core = 81
        dt = ta64.dtype

        if mask_core:
            pm = mx.concatenate(
                [va64[:, :, None].astype(dt) * mx.ones((1, 1, n_core), dtype=dt), mx.zeros((B, L, S - n_core), dtype=dt)],
                axis=2,
            )
            keep = (mx.array(1.0, dtype=dt) - pm)[..., None]
            ta_in = mx.concatenate([ta64[..., 0:1] * keep, ta64[..., 1:]], axis=-1)
            sb_in = mx.concatenate([sb64[..., 0:1] * keep, sb64[..., 1:]], axis=-1)
            sc_in = mx.concatenate([sc64[..., 0:1] * keep, sc64[..., 1:]], axis=-1)
            sub_in = sub_ch * keep
        else:
            ta_in, sb_in, sc_in, sub_in = ta64, sb64, sc64, sub_ch

        h = self.stem(ta_in, sb_in, sc_in, sub_in, is_outer)
        actions = mx.clip(_symlog(ta64[..., 4 : 4 + self.action_dim]), -8.0, 8.0)

        t_cos, t_sin = self.t_rope.compute_cos_sin(tm64)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, S, 1, L, t_cos.shape[-1])).reshape(B * S, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, S, 1, L, t_sin.shape[-1])).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, S, s_cos.shape[-1])).reshape(B * L, 1, S, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, S, s_sin.shape[-1])).reshape(B * L, 1, S, -1)

        key_ok = va64 > 0.5
        any_ok = mx.any(key_ok, axis=1, keepdims=True)
        key_ok = mx.where(any_ok, key_ok, mx.ones_like(key_ok))
        # Additive float mask for mx.fast.scaled_dot_product_attention (0.0 for valid, -1e9 for invalid)
        t_mask = mx.where(key_ok, mx.array(0.0, dtype=dt), mx.array(-1e9, dtype=dt))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, S, 1, 1, L)).reshape(B * S, 1, 1, L)

        for blk in self.blocks:
            h = blk(h, actions, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        return self.final_norm(h), key_ok

    def compute_nll_surprise(self, h_fin: mx.array, ta64: mx.array, sb64: mx.array, sc64: mx.array, clip_surp: float):
        n_core = 81
        hc = h_fin[:, :, :n_core, :]
        pa = self.nll_head_a(hc).astype(mx.float32)
        pb = self.nll_head_b(hc).astype(mx.float32)
        pc = self.nll_head_c(hc).astype(mx.float32)
        mu_a, ls_a = pa[..., 0], mx.clip(pa[..., 1], -2.5, 2.8)
        mu_b, ls_b = pb[..., 0], mx.clip(pb[..., 1], -2.5, 2.8)
        mu_c, ls_c = pc[..., 0], mx.clip(pc[..., 1], -2.5, 2.8)

        tgt_a = _symlog(ta64[:, :, :n_core, 0].astype(mx.float32))
        tgt_b = _symlog(sb64[:, :, :n_core, 0].astype(mx.float32))
        tgt_c = _symlog(sc64[:, :, :n_core, 0].astype(mx.float32))
        c_ok = (sc64[:, :, :n_core, 2].astype(mx.float32) > 0.5).astype(mx.float32)

        surp_a = mx.clip((tgt_a - mu_a) * mx.exp(-ls_a), -clip_surp, clip_surp)
        surp_b = mx.clip((tgt_b - mu_b) * mx.exp(-ls_b), -clip_surp, clip_surp)
        surp_c = mx.clip(((tgt_c - mu_c) * mx.exp(-ls_c)) * c_ok, -clip_surp, clip_surp)
        return surp_a, surp_b, surp_c, ls_a, ls_b, ls_c, c_ok

    def compute_causal_physics(self, ta64: mx.array, sb64: mx.array, key_ok: mx.array, dt):
        """Pure inference-only Villar Causal branch (ZERO training-only Peak-Patch AE syncs!)."""
        B, L, _, _ = ta64.shape
        n_core = 81
        v_core = mx.broadcast_to(key_ok[:, :, None].astype(mx.float32), (B, L, n_core))
        v_wf = v_core / mx.maximum(mx.sum(v_core, axis=(1, 2), keepdims=True), 1.0)

        ta_f = _symlog(ta64[:, :, :n_core, 0].astype(mx.float32))
        tb_f = _symlog(sb64[:, :, :n_core, 0].astype(mx.float32))
        ta_m = mx.sum(ta_f * v_wf, axis=(1, 2), keepdims=True)
        tb_m = mx.sum(tb_f * v_wf, axis=(1, 2), keepdims=True)
        ta_mad = mx.maximum(mx.sum(mx.abs(ta_f - ta_m) * v_wf, axis=(1, 2), keepdims=True), 0.12) * 1.253
        tb_mad = mx.maximum(mx.sum(mx.abs(tb_f - tb_m) * v_wf, axis=(1, 2), keepdims=True), 0.12) * 1.253
        ta_z = mx.clip((ta_f - ta_m) / ta_mad, -8.0, 8.0) * v_core
        tb_z = mx.clip((tb_f - tb_m) / tb_mad, -8.0, 8.0) * v_core

        psf_raw = mx.stack([ta_z, tb_z, mx.abs(ta_z), mx.abs(tb_z)], axis=-1).astype(dt)
        psf_sp = mnn.silu(self.psf_c1(mnn.silu(self.psf_c0(psf_raw.reshape(B * L, 9, 9, 4))))).reshape(B, L, n_core, 96)

        # MLX Conv1d is NLC -> (B*81, L, 96) directly!
        pt_in = psf_sp.transpose(0, 2, 1, 3).reshape(B * n_core, L, 96)
        pt_fast = mnn.silu(self.psf_temp_fast(pt_in))
        pt_slow = mnn.silu(self.psf_temp_slow(pt_in))
        p3d_in = mx.concatenate([pt_fast, pt_slow], axis=-1).reshape(B, n_core, L, 192).transpose(0, 2, 1, 3)
        p3d = self.psf_fuse_ln(mnn.silu(self.psf_fuse_l0(p3d_in)))  # (B, L, 81, 96)

        st_loc = self.st_loc_l1(mnn.silu(self.st_loc_l0(p3d))).squeeze(-1)  # (B, L, 81)
        st_masked = mx.where(key_ok[:, :, None], st_loc, mx.array(-30.0, dtype=st_loc.dtype))
        flat_st = st_masked.reshape(B, -1).astype(mx.float32)  # (B, L*81)

        # Top-16 peak spatiotemporal selection via argpartition + sort on top-16
        k_top = min(16, flat_st.shape[1])
        top_part_idx = mx.argpartition(-flat_st, kth=k_top - 1, axis=1)[:, :k_top]
        top_part_vals = mx.take_along_axis(flat_st, top_part_idx, axis=1)
        ord_sub = mx.argsort(-top_part_vals, axis=1)
        top_idx = mx.take_along_axis(top_part_idx, ord_sub, axis=1)
        top_vals = mx.take_along_axis(top_part_vals, ord_sub, axis=1)

        top_w = mx.softmax(top_vals, axis=1)
        st_max = top_vals[:, 0]
        st_top4 = mx.mean(top_vals[:, :4], axis=1)
        st_bg = mx.mean(flat_st, axis=1)
        st_gap = mx.clip(st_max - st_bg, -10.0, 20.0)
        # Match PyTorch .std(dim=1) (unbiased ddof=1)
        st_std = mx.clip(mx.std(flat_st, axis=1, ddof=1), 0.0, 20.0)

        p3d_flat = p3d.reshape(B, L * n_core, 96).astype(mx.float32)
        p3d_top = mx.take_along_axis(p3d_flat, top_idx[:, :, None], axis=1)
        p3d_pk = mx.sum(p3d_top * top_w[:, :, None], axis=1)
        p3d_bg = mx.sum(p3d.astype(mx.float32) * v_wf[:, :, :, None], axis=(1, 2))
        p3d_m = mx.where(key_ok[:, :, None, None], p3d.astype(mx.float32), mx.array(-1e4, dtype=mx.float32))
        p3d_max = mx.max(p3d_m, axis=(1, 2))

        phys_in = mx.concatenate(
            [p3d_pk - p3d_bg, p3d_max - p3d_bg, st_max[:, None], st_top4[:, None], st_gap[:, None], st_std[:, None]],
            axis=-1,
        ).astype(dt)
        z_phys_pre = self.phys_l1(mnn.silu(self.phys_l0(self.phys_ln(phys_in)))).astype(mx.float32)
        # Eval mode BatchNorm1d uses frozen running_mean/running_var!
        z_phys_raw = (z_phys_pre - self.bn_mean) * self.bn_inv_std
        z_phys = z_phys_raw / mx.maximum(mx.linalg.norm(z_phys_raw, axis=-1, keepdims=True), 1e-12)
        aux_cls = self.aux_l1(mnn.silu(self.aux_l0((z_phys * 4.0).astype(dt)))).astype(mx.float32)
        return st_loc, z_phys, aux_cls


@dataclass
class MLXInferenceOutput:
    event_logit: np.ndarray  # (B,) float32
    st_logits: np.ndarray  # (B, 128, 81) float32
    type_probs: np.ndarray  # (B, 8) float32
    phys_params: np.ndarray  # (B, 3) float32
    relaiss_anomaly: np.ndarray  # (B,) float32


class MLXV0103SNKN(mnn.Module):
    """Compiled Apple MLX equivalent of AstroCubeSTSNKNV0103 (v0.10.3)."""

    def __init__(self, pt_model, dtype=mx.bfloat16):
        super().__init__()
        self.dt = dtype
        self.d_head = int(pt_model.d_head)
        self.logit_cap = float(pt_model.logit_cap)
        self.backbone = MLXAstroCubeSTV10Backbone(pt_model.backbone, dtype, need_causal_head=False)

        self.pre_norm = MLXRMSNorm.from_torch(pt_model.pre_proj[0], dtype)
        self.pre_lin = _copy_linear(pt_model.pre_proj[1], dtype)

        self.fuse_l0 = _copy_linear(pt_model.fuse_proj[0], dtype)
        self.fuse_norm = MLXRMSNorm.from_torch(pt_model.fuse_proj[1], dtype)
        self.fuse_l1 = _copy_linear(pt_model.fuse_proj[4], dtype)

        self.psf_c0 = _copy_conv2d(pt_model.core_psf_conv[0], dtype)
        self.psf_c1 = _copy_conv2d(pt_model.core_psf_conv[2], dtype)

        self.t_rope = MLXContinuousRoPE1D.from_torch(pt_model.t_rope)
        self.s_rope = MLXSpatialRoPE2D.from_torch(pt_model.s_rope)
        self.head_blocks = [MLXHeadBlock(blk, dtype) for blk in pt_model.head_blocks]
        self.head_norm = MLXRMSNorm.from_torch(pt_model.head_norm, dtype)

        self.st_head = _copy_linear(pt_model.st_head, dtype)
        self.pool_l0 = _copy_linear(pt_model.pool_head[0], dtype)
        self.pool_l1 = _copy_linear(pt_model.pool_head[2], dtype)
        self.type_l0 = _copy_linear(pt_model.type_head[0], dtype)
        self.type_l1 = _copy_linear(pt_model.type_head[2], dtype)
        self.phys_l0 = _copy_linear(pt_model.phys_head[0], dtype)
        self.phys_l1 = _copy_linear(pt_model.phys_head[2], dtype)

        mx.eval(self.parameters())
        self._compiled_fwd = mx.compile(self._forward_mx)

    def _forward_mx(
        self,
        tok_a: mx.array,
        tok_b: mx.array,
        times: mx.array,
        coords: mx.array,
        is_outer: mx.array,
        valid: mx.array,
        tok_c: mx.array,
        gaia_p: mx.array,
    ):
        B, L, S, _ = tok_a.shape
        n_core = 81
        dt = self.dt

        ta64, sb64, sc64, sub_ch, tm64, va64 = self.backbone.stem.compress_dual_scale(tok_a, tok_b, tok_c, times, valid)
        h_bb_64, _ = self.backbone._run_transformer(ta64, sb64, sc64, sub_ch, tm64, va64, coords, is_outer, mask_core=True)
        surp_a, surp_b, surp_c, ls_a, ls_b, ls_c, c_ok = self.backbone.compute_nll_surprise(h_bb_64, ta64, sb64, sc64, clip_surp=18.0)

        cf_core = mx.stack([surp_a, surp_b, surp_c, ls_a, ls_b, ls_c * c_ok], axis=-1).astype(dt)
        cf_64 = mx.concatenate([cf_core, mx.zeros((B, ta64.shape[1], S - n_core, 6), dtype=dt)], axis=2)

        if L == 128 and h_bb_64.shape[1] == 64:
            h_bb = mx.repeat(h_bb_64, 2, axis=1)
            cf_full = mx.repeat(cf_64, 2, axis=1)
        else:
            h_bb = h_bb_64
            cf_full = cf_64

        pad_s = S - n_core
        tok_b_full = mx.concatenate([tok_b, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        tok_c_full = mx.concatenate([tok_c, mx.zeros((B, L, pad_s, 3), dtype=dt)], axis=2)
        gp_core = mx.broadcast_to(gaia_p[:, None, :, :2], (B, L, n_core, 2))
        gaia_full = mx.concatenate([gp_core, mx.zeros((B, L, pad_s, 2), dtype=dt)], axis=2)
        outer_f = mx.broadcast_to(is_outer.astype(dt)[:, None, :, None], (B, L, S, 1))

        h_p = mnn.silu(self.pre_lin(self.pre_norm(h_bb)))
        h = self.fuse_l1(mnn.silu(self.fuse_norm(self.fuse_l0(
            mx.concatenate([h_p, cf_full, tok_a, tok_b_full, tok_c_full, gaia_full, outer_f], axis=-1)
        ))))

        hc_in = h[:, :, :n_core, :].reshape(B * L, 9, 9, self.d_head)
        hc_delta = self.psf_c1(mnn.silu(self.psf_c0(hc_in))).reshape(B, L, n_core, self.d_head)
        h = mx.concatenate([h[:, :, :n_core, :] + hc_delta, h[:, :, n_core:, :]], axis=2)

        t_cos, t_sin = self.t_rope.compute_cos_sin(times)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, S, 1, L, t_cos.shape[-1])).reshape(B * S, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, S, 1, L, t_sin.shape[-1])).reshape(B * S, 1, L, -1)
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, S, s_cos.shape[-1])).reshape(B * L, 1, S, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, S, s_sin.shape[-1])).reshape(B * L, 1, S, -1)

        key_ok = valid > 0.5
        any_ok = mx.any(key_ok, axis=1, keepdims=True)
        key_ok = mx.where(any_ok, key_ok, mx.ones_like(key_ok))
        t_mask = mx.where(key_ok, mx.array(0.0, dtype=dt), mx.array(-1e9, dtype=dt))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, S, 1, 1, L)).reshape(B * S, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        h = self.head_norm(h)

        h_core = h[:, :, :n_core, :]
        st_logits = self.st_head(h_core).squeeze(-1)  # (B, 128, 81)
        v_core = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        st_masked = mx.where(v_core, st_logits, mx.array(-30.0, dtype=dt))

        flat_l = st_masked.reshape(B, -1).astype(mx.float32)
        st_max = mx.max(flat_l, axis=1)
        st_lse = mx.logsumexp(flat_l, axis=1) - float(math.log(max(L * n_core, 1)))
        att_w = mx.softmax(flat_l, axis=1).astype(dt)
        h_pool = mx.sum(h_core.reshape(B, L * n_core, self.d_head) * att_w[:, :, None], axis=1)
        feat_pool = mx.concatenate([h_pool, st_max.astype(dt)[:, None], st_lse.astype(dt)[:, None]], axis=-1)

        raw_ev = self.pool_l1(mnn.silu(self.pool_l0(feat_pool))).squeeze(-1).astype(mx.float32)
        ev_logit = self.logit_cap * mx.tanh(raw_ev / self.logit_cap)
        type_probs = mx.softmax(self.type_l1(mnn.silu(self.type_l0(feat_pool))).astype(mx.float32), axis=-1)
        phys_p = self.phys_l1(mnn.silu(self.phys_l0(feat_pool))).astype(mx.float32)
        anom = mx.zeros((B,), dtype=mx.float32)
        return ev_logit, st_logits.astype(mx.float32), type_probs, phys_p, anom

    def infer_numpy(self, ta, tb, tm, co, io, va, tc, gp) -> MLXInferenceOutput:
        ev, st, tp, ph, an = self._compiled_fwd(
            mx.array(ta).astype(self.dt),
            mx.array(tb).astype(self.dt),
            mx.array(tm).astype(mx.float32),
            mx.array(co).astype(mx.float32),
            mx.array(io),
            mx.array(va).astype(mx.float32),
            mx.array(tc).astype(self.dt),
            mx.array(gp).astype(self.dt),
        )
        mx.eval(ev, st, tp, ph, an)
        return MLXInferenceOutput(
            event_logit=np.asarray(ev),
            st_logits=np.asarray(st),
            type_probs=np.asarray(tp),
            phys_params=np.asarray(ph),
            relaiss_anomaly=np.asarray(an),
        )


class MLXCausalGRPOV010(mnn.Module):
    """Compiled Apple MLX equivalent of CausalDisentangleWrapper(AstroCubeSTSNKNV010) (v0.10.2-CausalGRPO)."""

    def __init__(self, pt_wrapper, dtype=mx.bfloat16):
        super().__init__()
        self.dt = dtype
        base = pt_wrapper.base_model
        self.d_head = int(base.d_head)
        self.logit_cap = float(pt_wrapper.logit_cap)
        self.backbone = MLXAstroCubeSTV10Backbone(base.backbone, dtype, need_causal_head=True)

        self.pre_norm = MLXRMSNorm.from_torch(base.pre_proj[0], dtype)
        self.pre_lin = _copy_linear(base.pre_proj[1], dtype)
        self.fuse_l0 = _copy_linear(base.fuse_proj[0], dtype)
        self.fuse_norm = MLXRMSNorm.from_torch(base.fuse_proj[2], dtype)

        self.sp_c0 = _copy_conv2d(base.spatial_conv[0], dtype)
        self.sp_c1 = _copy_conv2d(base.spatial_conv[2], dtype)

        self.t_rope = MLXContinuousRoPE1D.from_torch(base.t_rope)
        self.s_rope = MLXSpatialRoPE2D.from_torch(base.s_rope)
        self.head_blocks = [MLXHeadBlock(blk, dtype) for blk in base.head_blocks]
        self.norm_out = MLXRMSNorm.from_torch(base.norm_out, dtype)

        self.st_head = _copy_linear(base.st_head, dtype)
        self.attn_pool = _copy_linear(base.attn_pool, dtype)

        self.zp_ln = _copy_layernorm(base.z_phys_proj[0], mx.float32)
        self.zp_lin = _copy_linear(base.z_phys_proj[1], mx.float32)

        self.ev_ln = _copy_layernorm(base.ev_head[0], dtype)
        self.ev_l0 = _copy_linear(base.ev_head[1], dtype)
        self.ev_l1 = _copy_linear(base.ev_head[3], dtype)

        self.tp_ln = _copy_layernorm(base.type_head[0], dtype)
        self.tp_l0 = _copy_linear(base.type_head[1], dtype)
        self.tp_l1 = _copy_linear(base.type_head[3], dtype)

        self.ph_ln = _copy_layernorm(base.phys_head[0], dtype)
        self.ph_l0 = _copy_linear(base.phys_head[1], dtype)
        self.ph_l1 = _copy_linear(base.phys_head[3], dtype)

        # CausalDisentangleWrapper residual physics head + reLAISS artifact bank (float32)
        self.c_ln = _copy_layernorm(pt_wrapper.phys_enc[0], mx.float32)
        self.c_l0 = _copy_linear(pt_wrapper.phys_enc[1], mx.float32)
        self.c_l1 = _copy_linear(pt_wrapper.phys_enc[3], mx.float32)
        self.c_delta = _copy_linear(pt_wrapper.phys_delta, mx.float32)
        self.bank_ready = int(pt_wrapper.bank_ready.item()) > 0
        self.artifact_bank_T = _t2m_f32(pt_wrapper.artifact_bank).T

        mx.eval(self.parameters())
        self._compiled_fwd = mx.compile(self._forward_mx)

    def _forward_mx(
        self,
        tok_a: mx.array,
        tok_b: mx.array,
        times: mx.array,
        coords: mx.array,
        is_outer: mx.array,
        valid: mx.array,
        tok_c: mx.array,
        gaia_p: mx.array,
    ):
        B, L_orig, S, _ = tok_a.shape
        n_core = 81
        dt = self.dt

        ta64, sb64, sc64, sub_ch, tm64, va64 = self.backbone.stem.compress_dual_scale(tok_a, tok_b, tok_c, times, valid)
        L = ta64.shape[1]

        # 1. Core-masked counterfactual pass (NLL surprise ONLY — zero dead causal/AE work!)
        h_cf, _ = self.backbone._run_transformer(ta64, sb64, sc64, sub_ch, tm64, va64, coords, is_outer, mask_core=True)
        surp_a, surp_b, surp_c, ls_a, ls_b, _, _ = self.backbone.compute_nll_surprise(h_cf, ta64, sb64, sc64, clip_surp=12.0)

        # 2. Unmasked backbone pass + pure inference-only Villar Causal branch!
        h_u, key_ok = self.backbone._run_transformer(ta64, sb64, sc64, sub_ch, tm64, va64, coords, is_outer, mask_core=False)
        bb_st_loc, bb_z_phys, bb_aux_cls = self.backbone.compute_causal_physics(ta64, sb64, key_ok, dt)

        h_core = h_u[:, :, :n_core, :]
        h_pre = self.pre_lin(self.pre_norm(h_core))
        skip_a = mx.clip(_symlog(ta64[:, :, :n_core, :]), -8.0, 8.0)
        skip_b = mx.clip(_symlog(sb64[:, :, :n_core, :]), -8.0, 8.0)
        skip_c = mx.clip(_symlog(sc64[:, :, :n_core, :]), -8.0, 8.0)
        skip_sub = mx.clip(_symlog(sub_ch[:, :, :n_core, :]), -8.0, 8.0)
        bb_loc = mx.clip(bb_st_loc, -12.0, 12.0).astype(dt)
        gp = mx.broadcast_to(gaia_p[:, None, :, :2], (B, L, n_core, 2))

        fused = mx.concatenate(
            [
                h_pre,
                surp_a.astype(dt)[..., None],
                surp_b.astype(dt)[..., None],
                surp_c.astype(dt)[..., None],
                ls_a.astype(dt)[..., None],
                ls_b.astype(dt)[..., None],
                bb_loc[..., None],
                skip_a,
                skip_b,
                skip_c,
                skip_sub,
                gp,
            ],
            axis=-1,
        )
        h = self.fuse_norm(mnn.silu(self.fuse_l0(fused)))
        hs = h.reshape(B * L, 9, 9, self.d_head)
        h = h + self.sp_c1(mnn.silu(self.sp_c0(hs))).reshape(B, L, n_core, self.d_head)

        t_cos, t_sin = self.t_rope.compute_cos_sin(tm64)
        t_cos = mx.broadcast_to(t_cos[:, None, :, :, :], (B, n_core, 1, L, t_cos.shape[-1])).reshape(B * n_core, 1, L, -1)
        t_sin = mx.broadcast_to(t_sin[:, None, :, :, :], (B, n_core, 1, L, t_sin.shape[-1])).reshape(B * n_core, 1, L, -1)
        coords_c = coords[:, :n_core, :]
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords_c)
        s_cos = mx.broadcast_to(s_cos[:, None, :, :, :], (B, L, 1, n_core, s_cos.shape[-1])).reshape(B * L, 1, n_core, -1)
        s_sin = mx.broadcast_to(s_sin[:, None, :, :, :], (B, L, 1, n_core, s_sin.shape[-1])).reshape(B * L, 1, n_core, -1)

        t_mask = mx.where(key_ok, mx.array(0.0, dtype=dt), mx.array(-1e9, dtype=dt))
        t_mask = mx.broadcast_to(t_mask[:, None, None, None, :], (B, n_core, 1, 1, L)).reshape(B * n_core, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, (t_cos, t_sin), (s_cos, s_sin), t_mask)
        h = self.norm_out(h)

        st_logits_64 = self.st_head(h).squeeze(-1)
        v_m = mx.broadcast_to(key_ok[:, :, None], (B, L, n_core))
        st_masked = mx.where(v_m, st_logits_64, mx.array(-30.0, dtype=dt))
        flat_st = st_masked.reshape(B, -1).astype(mx.float32)
        st_max = mx.max(flat_st, axis=1)
        st_lse = mx.logsumexp(flat_st, axis=1) - float(math.log(max(L * n_core, 1)))

        att_w = mx.where(v_m, self.attn_pool(h).squeeze(-1), mx.array(-30.0, dtype=dt)).reshape(B, -1).astype(mx.float32)
        att_p = mx.softmax(att_w, axis=-1).astype(dt)
        h_flat = h.reshape(B, L * n_core, self.d_head)
        h_att = mx.sum(h_flat * att_p[:, :, None], axis=1)
        h_max = mx.max(mx.where(v_m.reshape(B, L * n_core, 1), h_flat, mx.array(-1e4, dtype=dt)), axis=1)

        zp_feat = mnn.silu(self.zp_lin(self.zp_ln(bb_z_phys))).astype(dt)
        aux_feat = mx.clip(bb_aux_cls, -10.0, 10.0).astype(dt)
        feat_pool = mx.concatenate([h_att, h_max, st_max.astype(dt)[:, None], st_lse.astype(dt)[:, None], zp_feat, aux_feat], axis=-1)

        base_ev = self.ev_l1(mnn.silu(self.ev_l0(self.ev_ln(feat_pool)))).squeeze(-1).astype(mx.float32)
        type_probs = mx.softmax(self.tp_l1(mnn.silu(self.tp_l0(self.tp_ln(feat_pool)))).astype(mx.float32), axis=-1)
        phys_p = self.ph_l1(mnn.silu(self.ph_l0(self.ph_ln(feat_pool)))).astype(mx.float32)

        # CausalDisentangleWrapper residual head + reLAISS OOD anomaly
        fp_f = feat_pool.astype(mx.float32)
        zp_raw = self.c_l1(mnn.silu(self.c_l0(self.c_ln(fp_f))))
        zp_w = zp_raw / mx.maximum(mx.linalg.norm(zp_raw, axis=-1, keepdims=True), 1e-12)
        delta = self.c_delta(zp_w).squeeze(-1)
        ev_logit = self.logit_cap * mx.tanh((base_ev + delta) / self.logit_cap)

        if self.bank_ready:
            sim = zp_w @ self.artifact_bank_T
            anom = mx.clip(1.0 - mx.max(sim, axis=-1), 0.0, 2.0)
        else:
            anom = mx.zeros((B,), dtype=mx.float32)

        st_out = mx.repeat(st_logits_64, 2, axis=1) if (L_orig == 128 and L == 64) else st_logits_64
        return ev_logit, st_out.astype(mx.float32), type_probs, phys_p, anom

    def infer_numpy(self, ta, tb, tm, co, io, va, tc, gp) -> MLXInferenceOutput:
        ev, st, tp, ph, an = self._compiled_fwd(
            mx.array(ta).astype(self.dt),
            mx.array(tb).astype(self.dt),
            mx.array(tm).astype(mx.float32),
            mx.array(co).astype(mx.float32),
            mx.array(io),
            mx.array(va).astype(mx.float32),
            mx.array(tc).astype(self.dt),
            mx.array(gp).astype(self.dt),
        )
        mx.eval(ev, st, tp, ph, an)
        return MLXInferenceOutput(
            event_logit=np.asarray(ev),
            st_logits=np.asarray(st),
            type_probs=np.asarray(tp),
            phys_params=np.asarray(ph),
            relaiss_anomaly=np.asarray(an),
        )


def maybe_convert_to_mlx(pt_model: torch.nn.Module, dtype=mx.bfloat16) -> Any | None:
    """Convert a supported PyTorch AstroCubeST model to a compiled Apple MLX inference engine."""
    cls_name = type(pt_model).__name__
    if cls_name == "AstroCubeSTSNKNV0103":
        return MLXV0103SNKN(pt_model, dtype=dtype)
    if cls_name == "CausalDisentangleWrapper" and type(pt_model.base_model).__name__ == "AstroCubeSTSNKNV010":
        return MLXCausalGRPOV010(pt_model, dtype=dtype)
    return None
