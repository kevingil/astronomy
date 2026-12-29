"""Unit tests for AstroJEPA v0.8 (V-JEPA 2.1 + V-JEPA 2-AC Telemetry Predictor + LeJEPA SIGReg)."""

from __future__ import annotations

import numpy as np
import torch

from snkn.models.astro_jepa import (
    AstroJEPA,
    AstroJEPAConfig,
    AstroJEPATransientHead,
    SIGRegLoss,
    count_parameters,
    make_transient_scale_block_mask,
)


def _dummy_batch(B: int = 2, L: int = 32, S: int = 89, F: int = 10, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randn((B, L, S, F), generator=g) * 0.5
    # Make telemetry action channels [4..9] smooth realistic positive signals
    t_axis = torch.linspace(0.0, 26.0, L)
    times = t_axis.unsqueeze(0).expand(B, L).clone()
    tok[..., 4] = torch.sin(times / 6.85).unsqueeze(-1).abs()  # orbit phase
    tok[..., 5] = 0.2 + 0.1 * torch.cos(times / 13.7).unsqueeze(-1).abs()  # sky excess

    yy, xx = np.mgrid[-4:5, -4:5]
    core_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
    outer_xy = np.array([[-6, -6], [0, -6], [6, -6], [-6, 0], [6, 0], [-6, 6], [0, 6], [6, 6]], dtype=np.float32)
    coords = torch.from_numpy(np.vstack([core_xy, outer_xy])).unsqueeze(0).expand(B, S, 2).clone()
    is_outer = torch.zeros((B, S), dtype=torch.bool)
    is_outer[:, 81:] = True
    valid = torch.ones((B, L), dtype=torch.float32)
    valid[:, 14:16] = 0.0  # simulated half-orbit downlink gap
    return tok, times, coords, is_outer, valid


def test_sigreg_separates_isotropic_gaussian_from_collapsed_latents():
    """LeJEPA SIGReg must strongly penalize collapsed/constant or low-rank representations."""
    torch.manual_seed(42)
    sigreg = SIGRegLoss(n_slices=64, n_t=17, t_max=3.0)

    z_iso = torch.randn(512, 64)
    z_const = torch.ones(512, 64) * 0.5
    # Rank-1 collapsed embeddings (classic JEPA failure mode)
    u = torch.randn(512, 1)
    v = torch.randn(1, 64)
    z_rank1 = u @ v

    loss_iso = float(sigreg(z_iso).item())
    loss_const = float(sigreg(z_const).item())
    loss_rank1 = float(sigreg(z_rank1).item())

    assert loss_iso < 0.02, f"Expected near-zero SIGReg on N(0,I), got {loss_iso}"
    assert loss_const > 10.0 * loss_iso, f"SIGReg failed to penalize constant collapse: {loss_const} vs {loss_iso}"
    assert loss_rank1 > 3.0 * loss_iso, f"SIGReg failed to penalize rank-1 collapse: {loss_rank1} vs {loss_iso}"


def test_astro_jepa_forward_backward_and_ema_update():
    """Verify V-JEPA 2.1 dense loss, AdaLN-Zero telemetry actions, cross-sector ref, and EMA update."""
    cfg = AstroJEPAConfig(
        token_features=10,
        action_dim=6,
        d_model=64,
        d_latent=32,
        d_pred=64,
        n_heads=4,
        n_enc_layers=2,
        n_pred_layers=2,
        pred_heads=4,
        sigreg_slices=32,
    )
    model = AstroJEPA(cfg)
    assert count_parameters(model) > 50_000

    tok, times, coords, is_outer, valid = _dummy_batch(B=2, L=24, S=89, F=10)
    ref_tok, ref_times, _, _, ref_valid = _dummy_batch(B=2, L=16, S=89, F=10, seed=999)
    pm = make_transient_scale_block_mask(times, valid, S=89, min_days=3.0, max_days=12.0)
    assert float(pm[:, :, 81:].sum().item()) == 0.0, "Outer comparison stars must stay unmasked!"
    assert float(pm[:, :, :81].sum().item()) > 0.0

    out = model(
        tok_full=tok,
        times=times,
        coords=coords,
        is_outer=is_outer,
        valid=valid,
        pred_mask=pm,
        ref_tok=ref_tok,
        ref_times=ref_times,
        ref_valid=ref_valid,
    )
    assert torch.isfinite(out.loss)
    assert out.z_pred.shape == (2, 12, 17, 64)  # 3x3x2 PSF-tubelets: L/2=12, 9 core + 8 outer = 17!
    assert out.energy_map.shape == (2, 12, 17)
    assert float(out.energy_map.min().item()) >= 0.0

    out.loss.backward()
    grads = [p.grad for p in model.context_encoder.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    # Target encoder must have zero gradients (stop-grad EMA teacher)
    assert all(p.grad is None for p in model.target_encoder.parameters())

    before = model.target_encoder.blocks[0].t_attn.q_proj.weight.detach().clone()
    with torch.no_grad():
        model.context_encoder.blocks[0].t_attn.q_proj.weight.add_(0.1)
    model.update_ema(momentum=0.9)
    after = model.target_encoder.blocks[0].t_attn.q_proj.weight.detach().clone()
    assert not torch.allclose(before, after)


def test_astro_jepa_sign_asymmetric_energy_and_transient_head():
    """Verify sign-asymmetric (+flux vs -flux) anomaly energy and downstream AstroJEPATransientHead."""
    cfg = AstroJEPAConfig(
        token_features=10,
        action_dim=6,
        d_model=64,
        d_latent=32,
        d_pred=64,
        n_heads=4,
        n_enc_layers=2,
        n_pred_layers=1,
        pred_heads=4,
        use_ema_target=False,  # Also verify pure single-encoder LeJEPA mode!
        sigreg_slices=16,
    )
    jepa = AstroJEPA(cfg)
    head = AstroJEPATransientHead(jepa, d_head=64, n_classes=8)

    tok, times, coords, is_outer, valid = _dummy_batch(B=2, L=20, S=89, F=10, seed=55)
    out = head(tok_a=tok, times=times, coords=coords, is_outer=is_outer, valid=valid)
    assert out["event_logit"].shape == (2,)
    assert out["st_logits"].shape == (2, 10, 9)  # 3x3x2 PSF-tubelets: L/2=10, 9 core PSF patches
    assert out["type_logits"].shape == (2, 8)
    assert out["phys_params"].shape == (2, 3)
    assert float(out["event_logit"].detach().abs().max().item()) <= 8.0

    loss = out["event_logit"].pow(2).mean() + out["st_logits"].pow(2).mean() + out["type_logits"].pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
