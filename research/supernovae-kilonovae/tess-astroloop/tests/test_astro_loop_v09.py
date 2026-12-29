"""Unit tests for AstroLoop v0.9.0 Pixel-Native Multi-Stream Hybrid World Model & Stage-1 v7.0 FCN."""
from __future__ import annotations

import numpy as np
import torch

from snkn.models.astro_jepa import make_transient_scale_block_mask
from snkn.models.astro_loop_v09 import AstroLoopV09, AstroLoopV09Config, count_v09_parameters
from snkn.models.stage1_fcn import STAGE1_N_CHANNELS, Stage1FullCCDFCN, extract_stage1_feature_maps


def test_astro_loop_v09_forward_backward_pixel_native() -> None:
    cfg = AstroLoopV09Config(d_model=64, d_latent=32, n_heads=4, n_layers=2, grad_checkpoint=False, sigreg_slices=16)
    model = AstroLoopV09(cfg)
    assert count_v09_parameters(model) > 50_000

    B, L, S = 2, 16, 89
    tok_a = torch.randn(B, L, S, 10)
    sb = torch.randn(B, L, 81, 3)
    sc = torch.randn(B, L, 81, 3)
    sc[..., 2] = 1.0
    times = torch.linspace(0.0, 27.0, L).unsqueeze(0).expand(B, -1)
    coords = torch.randn(B, S, 2)
    is_outer = torch.zeros(B, S, dtype=torch.bool)
    is_outer[:, 81:] = True
    valid = torch.ones(B, L)
    pm = make_transient_scale_block_mask(times, valid, S=S, min_days=3.0, max_days=10.0)

    out = model(tok_a, sb, sc, times, coords, is_outer, valid, pred_mask=pm)
    assert out.mu_a.shape == (B, L, 81)
    assert out.mu_b.shape == (B, L, 81)
    assert out.mu_c.shape == (B, L, 81)
    assert out.psf_logits.shape == (B, L, 81)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    model.update_ema(0.99)
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert len(grads) > 10


def test_stage1_v70_fcn_shapes_and_features() -> None:
    rng = np.random.default_rng(7)
    fl = 100.0 + rng.normal(0, 1.5, (48, 25, 25)).astype(np.float32)
    t = np.linspace(1354.0, 1380.0, 48).astype(np.float64)
    feat, snr, tidx, dur, st = extract_stage1_feature_maps(fl, t)
    assert feat.shape == (STAGE1_N_CHANNELS, 25, 25)
    assert np.isfinite(feat).all()

    net = Stage1FullCCDFCN(hidden=32)
    logits = net(torch.from_numpy(feat[None]))
    assert logits.shape == (1, 25, 25)
    assert torch.isfinite(logits).all()
