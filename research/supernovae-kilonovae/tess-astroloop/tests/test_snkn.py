"""Comprehensive verification suite for snkn Looped Spatiotemporal Differential Transformers.

Tests:
  1. ContinuousRoPE1D & SpatialRoPE2D relative invariance
  2. DifferentialAttention + QK-Norm + Sandwich RMSNorm + OuroExitGate shapes & numerical stability
  3. AstroLoop1D & AstroLoopCube forward/backward with randomized loop depths & Truncated BPTT
  4. Strict sign-equivariance (sign=+1 vs sign=-1) of 16-ch and spatiotemporal cube feature extractors
  5. End-to-end synthetic TESS training + counterfactual detection of nuclear & off-nuclear kilonovae
     under camera thermal-focus ripples (confirming common-mode cancellation + transient recovery!)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from snkn.config import (
    AstroLoop1DConfig,
    AstroLoopCubeConfig,
    CubeFeatureConfig,
    SequenceFeatureConfig,
    TrainConfig,
)
from snkn.data.cube import CutoutCube
from snkn.data.dataset import ShardedCubeDataset, ShardedSequenceDataset
from snkn.data.features import extract_full_sector_sequence, extract_spatiotemporal_cube
from snkn.detect import AstroLoop1DDetector, AstroLoopCubeDetector
from snkn.models import AstroLoop1D, AstroLoopCube, ContinuousRoPE1D, SpatialRoPE2D
from snkn.physics import generate_kn_flux_curve, inject_stationary_transient, make_tess_epsf
from snkn.train import ouro_looped_loss, train_loop_model


def _make_synthetic_tess_cube(
    seed: int = 0,
    n_frames: int = 600,
    thermal_amp: float = 0.04,
    add_kn_mag: float | None = None,
    kn_offset_px: tuple[float, float] = (0.0, 0.0),
) -> CutoutCube:
    """Create a realistic synthetic 17x17 TESS cube with host galaxy, comparison stars, thermal ripple, and downlink gap."""
    rng = np.random.default_rng(seed)
    H, W = 17, 17
    tx, ty = 8.0, 8.0

    # Two TESS orbits separated by a 1.4-day downlink gap
    t1 = np.linspace(1500.0, 1512.8, n_frames // 2)
    t2 = np.linspace(1514.2, 1527.0, n_frames - n_frames // 2)
    t = np.concatenate([t1, t2])
    T = len(t)

    # Static scene: central galaxy + 4 bright comparison stars in outer ring
    static = np.full((H, W), 120.0, dtype=np.float32)
    static += 2500.0 * make_tess_epsf((H, W), tx, ty, sigma=0.9)
    comp_positions = [(2.5, 3.0, 6000.0), (14.0, 3.5, 5000.0), (3.0, 14.0, 4500.0), (13.5, 13.5, 5500.0)]
    for sx, sy, amp in comp_positions:
        static += amp * make_tess_epsf((H, W), sx, sy, sigma=0.85)

    # Shared camera thermal-focus breathing ripple (co-varies across host & all comparison stars!)
    t_rel = t - t[0]
    ripple = thermal_amp * (
        np.sin(2.0 * np.pi * t_rel / 9.5 + rng.uniform(0, 6.28))
        + 0.7 * np.exp(-np.minimum(np.abs(t_rel), np.abs(t_rel - 14.2)) / 1.8)
    )
    sky = 80.0 * np.exp(-t_rel / 6.0) + 15.0 * np.sin(2.0 * np.pi * t_rel / 13.5)

    flux = static[None, :, :] * (1.0 + ripple[:, None, None]) + sky[:, None, None]
    noise_std = np.sqrt(np.maximum(flux, 10.0) / 1400.0 + 4.0)
    flux = (flux + rng.normal(0.0, 1.0, size=flux.shape) * noise_std).astype(np.float32)
    flux_err = noise_std.astype(np.float32)

    if add_kn_mag is not None:
        lc_kn, _ = generate_kn_flux_curve(t, t0=1506.0, peak_mag=add_kn_mag, variant="gw170817", rng=rng)
        flux = inject_stationary_transient(
            flux, t, lc_kn, cx=tx + kn_offset_px[0], cy=ty + kn_offset_px[1], psf_sigma=0.85, rng=rng
        )

    return CutoutCube(
        cube_id=f"SYN_{seed}",
        time=t,
        flux=flux,
        flux_err=flux_err,
        quality=np.zeros(T, dtype=np.int32),
        target_xy=(tx, ty),
        ra=120.0,
        dec=-45.0,
        sector=35,
        camera=2,
        ccd=3,
        cadence_sec=1800.0,
    )


def test_continuous_and_spatial_rope_invariance():
    rope1d = ContinuousRoPE1D(dim=16)
    q = torch.randn(2, 4, 32, 16)
    k = torch.randn(2, 4, 32, 16)
    t = torch.linspace(0.0, 27.0, 32).unsqueeze(0).expand(2, -1)
    t_shifted = t + 1234.5

    c1, s1 = rope1d.compute_cos_sin(t)
    c2, s2 = rope1d.compute_cos_sin(t_shifted)
    dot1 = (rope1d(q, c1, s1) * rope1d(k, c1, s1)).sum(dim=-1)
    dot2 = (rope1d(q, c2, s2) * rope1d(k, c2, s2)).sum(dim=-1)
    # Dot product of q(t_i) . k(t_i) must be strictly shift-invariant!
    assert torch.allclose(dot1, dot2, atol=1e-4)

    rope2d = SpatialRoPE2D(dim=16)
    coords = torch.randn(2, 25, 2)
    coords_shifted = coords + torch.tensor([[[3.2, -1.7]]])
    q2 = torch.randn(2, 4, 25, 16)
    k2 = torch.randn(2, 4, 25, 16)
    cs1 = rope2d.compute_cos_sin(coords)
    cs2 = rope2d.compute_cos_sin(coords_shifted)
    d1 = torch.einsum("bhid,bhjd->bhij", rope2d(q2, *cs1), rope2d(k2, *cs1))
    d2 = torch.einsum("bhid,bhjd->bhij", rope2d(q2, *cs2), rope2d(k2, *cs2))
    assert torch.allclose(d1, d2, atol=1e-4)


def test_feature_extractors_strict_sign_equivariance():
    cube = _make_synthetic_tess_cube(seed=7)
    # Test v0.5.0 (16/4), v0.5.1 (18/6), AND v0.6.0 (24/10) instrument contracts!
    for n_ch in (16, 18, 24):
        s_cfg = SequenceFeatureConfig(n_time_bins=128, n_channels=n_ch)
        fp = extract_full_sector_sequence(cube, cfg=s_cfg, sign=+1)
        fm = extract_full_sector_sequence(cube, cfg=s_cfg, sign=-1)
        assert fp is not None and fm is not None
        assert fp["x"].shape == (128, n_ch)
        signed = [c for c in s_cfg.signed_channels if c < n_ch]
        unsigned = [c for c in range(n_ch) if c not in signed]
        assert np.allclose(fp["x"][:, signed], -fm["x"][:, signed], atol=1e-4)
        assert np.allclose(fp["x"][:, unsigned], fm["x"][:, unsigned], atol=1e-5)
        assert np.allclose(fp["mask"], fm["mask"])

    for n_feat in (4, 6, 10):
        c_cfg = CubeFeatureConfig(n_time_bins=64, core_size=9, n_outer_tokens=8, token_features=n_feat)
        cp = extract_spatiotemporal_cube(cube, cfg=c_cfg, sign=+1)
        cm = extract_spatiotemporal_cube(cube, cfg=c_cfg, sign=-1)
        assert cp is not None and cm is not None
        assert cp["tokens"].shape == (64, 89, n_feat)
        assert np.allclose(cp["tokens"][:, :, 0], -cm["tokens"][:, :, 0], atol=1e-4)
        assert np.allclose(cp["tokens"][:, :, 1:], cm["tokens"][:, :, 1:], atol=1e-5)


def test_astroloop_1d_and_cube_forward_backward_t_bptt():
    # 1. AstroLoop1D (v5.1 18-ch) with loops > t_bptt (exercises Truncated BPTT + Ouro multi-step loss)
    cfg1d = AstroLoop1DConfig(n_channels=18, d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=4, t_bptt=2)
    m1d = AstroLoop1D(cfg1d)
    B, L, C = 4, 64, 18
    x_in = torch.randn(B, L, C)
    times = torch.linspace(0, 27, L).unsqueeze(0).expand(B, -1)
    valid = torch.ones(B, L)
    pm = torch.zeros(B, L)
    pm[:, 20:32] = 1.0
    target = torch.randn(B, L, 5)

    out = m1d(x_in, times, valid, pm, n_loops=5, return_all_steps=True)
    assert len(out.mu_steps) == 2  # Only last t_bptt=2 steps decoded under truncated BPTT in train mode
    assert out.mu.shape == (B, L, 5)
    assert torch.allclose(out.exit_probs.sum(dim=1), torch.ones(B), atol=1e-5)
    loss, metrics = ouro_looped_loss(out.mu_steps, out.log_sigma_steps, out.exit_probs, target, pm)
    loss.backward()
    assert np.isfinite(metrics["loss"])
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m1d.parameters())

    # 2. AstroLoopCube (v5.1 6-feat)
    cfg_c = AstroLoopCubeConfig(token_features=6, d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=3, t_bptt=3)
    mc = AstroLoopCube(cfg_c)
    B, L, S = 2, 32, 89
    tok = torch.randn(B, L, S, 6)
    t_c = torch.linspace(0, 27, L).unsqueeze(0).expand(B, -1)
    coords = torch.randn(B, S, 2)
    is_out = torch.zeros(B, S, dtype=torch.bool)
    is_out[:, 81:] = True
    val_c = torch.ones(B, L)
    pm_c = torch.zeros(B, L, S)
    pm_c[:, 10:16, :9] = 1.0
    tgt_c = torch.randn(B, L, S)

    out_c = mc(tok, t_c, coords, is_out, val_c, pm_c, n_loops=3, return_all_steps=True)
    assert out_c.mu.shape == (B, L, S)
    assert len(out_c.mu_steps) == 3
    loss_c, metrics_c = ouro_looped_loss(out_c.mu_steps, out_c.log_sigma_steps, out_c.exit_probs, tgt_c, pm_c)
    loss_c.backward()
    assert np.isfinite(metrics_c["loss"])


def test_end_to_end_train_and_thermal_ripple_kilonova_recovery():
    """Verify AstroLoop1D learns to cancel thermal-focus ripples from comparison stars and recover a KN."""
    s_cfg = SequenceFeatureConfig(n_time_bins=96)
    xs, ts, ms = [], [], []
    for i in range(48):
        c = _make_synthetic_tess_cube(seed=100 + i, n_frames=400, thermal_amp=0.05)
        f = extract_full_sector_sequence(c, cfg=s_cfg, sign=1)
        assert f is not None
        xs.append(f["x"])
        ts.append(f["times"])
        ms.append(f["mask"])

    tcfg = TrainConfig(epochs=16, batch_size=16, lr=2.5e-3, use_bf16=False, loop_min=2, loop_max=3)
    ds = ShardedSequenceDataset.from_arrays(np.stack(xs), np.stack(ts), np.stack(ms), train_cfg=tcfg, seq_cfg=s_cfg)
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    mcfg = AstroLoop1DConfig(d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=3, t_bptt=3)
    model = AstroLoop1D(mcfg)
    summary = train_loop_model(model, loader, None, tcfg, device_str="cpu")
    assert summary["history"][-1]["train"]["nll_last"] < summary["history"][0]["train"]["nll_last"]

    det = AstroLoop1DDetector(model, seq_cfg=s_cfg, fast_loops=2, deep_loops=4, n_blocks=6)
    quiet_cube = _make_synthetic_tess_cube(seed=999, n_frames=400, thermal_amp=0.05, add_kn_mag=None)
    kn_cube = _make_synthetic_tess_cube(seed=999, n_frames=400, thermal_amp=0.05, add_kn_mag=14.5)

    ev_q = det.detect(quiet_cube, sign=1)
    ev_kn = det.detect(kn_cube, sign=1)
    sc_q = ev_q[0].score if ev_q else 0.0
    sc_kn = ev_kn[0].score if ev_kn else 0.0
    assert sc_kn > sc_q + 2.0, f"Expected KN score ({sc_kn:.2f}) >> quiet thermal ripple score ({sc_q:.2f})"


def test_end_to_end_astroloop_cube_off_nuclear_detection():
    """Verify AstroLoopCube detects an off-nuclear kilonova at ~55 arcsec (2.6 px from host center)."""
    c_cfg = CubeFeatureConfig(n_time_bins=48, core_size=9, n_outer_tokens=8)
    toks, ts, cs_arr, outs, ms = [], [], [], [], []
    for i in range(16):
        c = _make_synthetic_tess_cube(seed=200 + i, n_frames=300, thermal_amp=0.04)
        f = extract_spatiotemporal_cube(c, cfg=c_cfg, sign=1)
        assert f is not None
        toks.append(f["tokens"])
        ts.append(f["times"])
        cs_arr.append(f["coords"])
        outs.append(f["is_outer"])
        ms.append(f["mask"])

    tcfg = TrainConfig(epochs=4, batch_size=8, lr=2e-3, use_bf16=False, loop_min=2, loop_max=2)
    ds = ShardedCubeDataset.from_arrays(
        np.stack(toks), np.stack(ts), np.stack(cs_arr), np.stack(outs), np.stack(ms), core_size=9, train_cfg=tcfg
    )
    loader = DataLoader(ds, batch_size=8, shuffle=True)

    mcfg = AstroLoopCubeConfig(d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=2, t_bptt=2)
    model = AstroLoopCube(mcfg)
    train_loop_model(model, loader, None, tcfg, device_str="cpu")

    det = AstroLoopCubeDetector(model, cube_cfg=c_cfg, fast_loops=2, deep_loops=3, n_time_blocks=4)
    off_kn = _make_synthetic_tess_cube(seed=888, n_frames=300, thermal_amp=0.04, add_kn_mag=14.5, kn_offset_px=(2.5, -1.0))
    evs = det.detect(off_kn, sign=1)
    assert len(evs) >= 1
    # Verify detected offset is genuinely off-nuclear (~56" = hypot(2.5, -1.0)*21")
    assert evs[0].offset_arcsec >= 30.0, f"Expected off-nuclear detection >=30\", got {evs[0].offset_arcsec}\""


def test_discovery_hub_and_rate_limiter(tmp_path):
    """Verify SQLite WAL DiscoveryHub weighted claiming, crash recovery, reflections & rate limiter."""
    from snkn.hub import DiscoveryHub, TokenBucketRateLimiter

    lim = TokenBucketRateLimiter(rate_per_sec=200.0, burst=4)
    for _ in range(5):
        lim.acquire()
    assert lim.stats()["total_requests"] == 5

    hub = DiscoveryHub(tmp_path / "hub.db")
    rows = [
        {"cube_id": f"T1_{i}", "tier": "tier1_gw_o4", "ra": 10.0 + i, "dec": -20.0, "sector": 70, "priority": 100 - i}
        for i in range(4)
    ] + [
        {"cube_id": f"T2_{i}", "tier": "tier2_south_ztfblind", "ra": 50.0 + i, "dec": -45.0, "sector": 65, "priority": 50 - i}
        for i in range(4)
    ]
    assert hub.upsert_targets(rows) == 8
    assert hub.upsert_targets(rows) == 0  # Idempotent upsert
    batch = hub.claim_next_targets_weighted({"tier1_gw_o4": 0.6, "tier2_south_ztfblind": 0.4}, batch_size=5)
    assert len(batch) == 5
    assert hub.reset_stale_in_progress() == 5
    hub.mark_target_done("T1_0", 4.2, 6.8, 5.85, 42.0, "NOVEL_CANDIDATE")
    hub.record_detection(
        {
            "cube_id": "T1_0",
            "tier": "tier1_gw_o4",
            "ra": 10.0,
            "dec": -20.0,
            "sector": 70,
            "score_1d": 4.2,
            "score_3d": 6.8,
            "unified_score": 5.85,
            "is_novel": 1,
            "disposition": "NOVEL_CANDIDATE",
        }
    )
    hub.log_reflection("artifact_pointing_dipole", "obs1", "fix1", tier="tier1_gw_o4", cube_id="T1_0")
    hub.log_reflection("artifact_pointing_dipole", "obs2", "fix1", tier="tier1_gw_o4", cube_id="T1_1")
    hub.record_telemetry(44.2, 1.8, 1.15)
    summary = hub.get_summary()
    assert len(summary["tiers"]) == 2
    assert len(summary["detections"]) == 1
    assert summary["reflections"][0]["occurrences"] == 2
    hub.close()


def test_v061_dual_stream_snkn_and_superstamp_wcs():
    """Verify v0.6.1 Dual-Stream Stream-B sign equivariance, SNKN heads, and exact Phase 3 WCS slicing."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from scripts.run_phase3_untargeted_superstamp import slice_superstamp_to_tiles
    from snkn.data.features import extract_stream_b_1d, extract_stream_b_cube, prepare_difference_cube
    from snkn.models.snkn_head import AstroLoopSNKN1D, AstroLoopSNKNCube

    cube = _make_synthetic_tess_cube(seed=42, n_frames=360)
    cl_p = prepare_difference_cube(cube, sign=+1, apply_v5_cpm=True)
    cl_m = prepare_difference_cube(cube, sign=-1, apply_v5_cpm=True)
    assert cl_p is not None and cl_m is not None
    sb1_p = extract_stream_b_1d(cl_p, n_time_bins=128)
    sb1_m = extract_stream_b_1d(cl_m, n_time_bins=128)
    assert np.allclose(sb1_p[:, :7], -sb1_m[:, :7], atol=1e-4)
    assert np.allclose(sb1_p[:, 7:], sb1_m[:, 7:], atol=1e-5)

    sbc_p = extract_stream_b_cube(cl_p, n_time_bins=64, core_size=9)
    sbc_m = extract_stream_b_cube(cl_m, n_time_bins=64, core_size=9)
    assert np.allclose(sbc_p[:, :, :2], -sbc_m[:, :, :2], atol=1e-4)
    assert np.allclose(sbc_p[:, :, 2:], sbc_m[:, :, 2:], atol=1e-5)

    # Forward pass of AstroLoopSNKN1D & AstroLoopSNKNCube
    bb1 = AstroLoop1D(AstroLoop1DConfig(n_channels=24, d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=1, t_bptt=1))
    m1 = AstroLoopSNKN1D(bb1, d_head=64, n_heads=4, n_layers=1)
    out1 = m1(torch.randn(2, 64, 24), torch.randn(2, 64, 10), torch.linspace(0, 27, 64).unsqueeze(0).expand(2, -1), torch.ones(2, 64))
    assert out1.event_logit.shape == (2,) and out1.time_logits.shape == (2, 64) and out1.class_logits.shape == (2, 3)

    bbc = AstroLoopCube(AstroLoopCubeConfig(token_features=10, d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=1, t_bptt=1))
    mc = AstroLoopSNKNCube(bbc, d_head=64, n_heads=4, n_layers=1)
    outc = mc(
        torch.randn(2, 32, 89, 10),
        torch.randn(2, 32, 81, 3),
        torch.linspace(0, 27, 32).unsqueeze(0).expand(2, -1),
        torch.randn(2, 89, 2),
        torch.cat([torch.zeros(2, 81, dtype=torch.bool), torch.ones(2, 8, dtype=torch.bool)], dim=1),
        torch.ones(2, 32),
    )
    assert outc.event_logit.shape == (2,) and outc.st_logits.shape == (2, 32, 81)

    # Exact WCS preservation on a 51x51 (3x3 = 9 tiles) synthetic super-stamp
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = 51
    hdr["NAXIS2"] = 51
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = 26.0
    hdr["CRPIX2"] = 26.0
    hdr["CRVAL1"] = 120.0
    hdr["CRVAL2"] = -45.0
    hdr["CDELT1"] = -21.0 / 3600.0
    hdr["CDELT2"] = 21.0 / 3600.0
    parent_wcs = WCS(hdr)
    super_cube = CutoutCube(
        cube_id="P3_TEST",
        time=np.linspace(3000.0, 3025.0, 60),
        flux=np.full((60, 51, 51), 200.0, dtype=np.float32),
        flux_err=np.ones((60, 51, 51), dtype=np.float32),
        quality=np.zeros(60, dtype=np.int32),
        target_xy=(25.0, 25.0),
        ra=120.0,
        dec=-45.0,
        sector=90,
        meta={"wcs_hdr": hdr.tostring(sep="\n")},
    )
    tiles = slice_superstamp_to_tiles(super_cube, grid_n=3, base_id="P3_TEST", stride=17)
    assert len(tiles) == 9
    tiles_seamless = slice_superstamp_to_tiles(super_cube, grid_n=3, base_id="P3_SEAM", stride=9)
    assert len(tiles_seamless) == 25  # Seamless 100% 9x9 core coverage with zero dead zones!
    # Check tile r=2, c=1 pixel (5, 7) matches parent pixel (1*17 + 5, 2*17 + 7) to < 0.001 arcsec!
    t_r2c1 = [t for t, _, _ in tiles if t.cube_id == "P3_TEST_r2c1"][0]
    sub_wcs = WCS(fits.Header.fromstring(t_r2c1.meta["wcs_hdr"], sep="\n"))
    sep = sub_wcs.pixel_to_world(5.0, 7.0).separation(parent_wcs.pixel_to_world(22.0, 41.0)).arcsec
    assert sep < 1e-3, f"WCS tile slice drift {sep}\" >= 0.001\""


def test_v070_cross_sector_fast200s_and_gaia_priors():
    """Verify v0.7.0 core primitives: WCS cross-sector subtraction, 200s flare vs SBO zoom, and Gaia 2D spatial priors."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from snkn.data.cross_sector import build_cross_sector_reference, check_multi_sector_persistence
    from snkn.data.fast200s import extract_native_fast_zoom
    from snkn.data.spatial_priors import rasterize_gaia_spatial_priors

    # 1. Cross-sector WCS affine alignment with 90-deg roll + sub-pixel shift + flux scaling + bright Day-0 SN!
    rng = np.random.default_rng(70)
    H, W = 17, 17
    hdr_t = fits.Header(
        {
            "NAXIS": 2, "NAXIS1": W, "NAXIS2": H,
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": 9.0, "CRPIX2": 9.0, "CRVAL1": 120.0, "CRVAL2": -45.0,
            "CD1_1": -21.0 / 3600.0, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 21.0 / 3600.0,
        }
    )
    # Reference sector rotated 90 deg and shifted by (0.4, -0.3) px!
    hdr_r = fits.Header(
        {
            "NAXIS": 2, "NAXIS1": W, "NAXIS2": H,
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": 9.4, "CRPIX2": 8.7, "CRVAL1": 120.0, "CRVAL2": -45.0,
            "CD1_1": 0.0, "CD1_2": 21.0 / 3600.0, "CD2_1": 21.0 / 3600.0, "CD2_2": 0.0,
        }
    )
    wcs_t, wcs_r = WCS(hdr_t), WCS(hdr_r)
    star_sky = [wcs_t.pixel_to_world(x, y) for x, y in [(8.0, 8.0), (3.5, 4.0), (13.0, 4.5), (4.0, 13.0), (12.5, 12.5)]]
    amps = [2200.0, 5000.0, 4000.0, 3500.0, 4500.0]

    def _render_scene(wcs_obj, scale=1.0):
        img = np.full((H, W), 100.0, dtype=np.float32)
        for sc, a in zip(star_sky, amps):
            px, py = wcs_obj.world_to_pixel(sc)
            img += (a * scale) * make_tess_epsf((H, W), float(px), float(py), sigma=0.85)
        return img

    st_t = _render_scene(wcs_t, scale=1.0)
    st_r = _render_scene(wcs_r, scale=0.88)
    t_arr = np.linspace(3100.0, 3125.0, 80)
    # Inject a flat Day-0 bright SN (+120 e-/s across the ENTIRE sector -> within-sector median would erase 100%!)
    sn_psf = 120.0 * make_tess_epsf((H, W), 8.0, 8.0, sigma=0.85)
    fl_t = st_t[None] + sn_psf[None] + rng.normal(0, 1.5, (80, H, W)).astype(np.float32)
    fl_r = st_r[None] + rng.normal(0, 1.5, (80, H, W)).astype(np.float32)

    c_t = CutoutCube("T_S90", t_arr, fl_t, np.ones_like(fl_t), np.zeros(80, np.int32), (8.0, 8.0), 120.0, -45.0, 90, meta={"wcs_hdr": hdr_t.tostring(sep="\n")})
    c_r = CutoutCube("R_S64", t_arr - 700.0, fl_r, np.ones_like(fl_r), np.zeros(80, np.int32), (8.4, 7.7), 120.0, -45.0, 64, meta={"wcs_hdr": hdr_r.tostring(sep="\n")})
    xref = build_cross_sector_reference(c_t, c_r)
    assert xref is not None and xref.corr_static > 0.98
    # Cross-sector subtraction preserves the ENTIRE flat Day-0 supernova!
    assert float(np.median(xref.cross_diff_cube[:, 8, 8])) > 20.0
    # Quiet ref sector is NOT flagged as persistent variable
    pers_q = check_multi_sector_persistence(c_r, 120.0, -45.0, peak_flux_target_eps=30.0)
    assert pers_q["available"] and not pers_q["is_persistent_variable"]

    # 2. Native 200-second fast-zoom M-dwarf flare (FWHM ~ 12 min) vs Shock Breakout (FWHM ~ 3 hours)
    t200 = np.arange(3200.0, 3210.0, 200.0 / 86400.0)
    base200 = np.full((len(t200), H, W), 100.0, dtype=np.float32) + rng.normal(0, 1.0, (len(t200), H, W)).astype(np.float32)
    psf_c = make_tess_epsf((H, W), 8.0, 8.0, sigma=0.85)
    # Fast 10-min M-dwarf flare
    dt_f = (t200 - 3205.0) * 1440.0
    lc_flare = np.where(dt_f >= 0, 150.0 * np.exp(-dt_f / 12.0), 0.0)
    c_flare = CutoutCube("FL200", t200, base200 + lc_flare[:, None, None] * psf_c[None], np.ones_like(base200), np.zeros(len(t200), np.int32), (8.0, 8.0), 120.0, -45.0, 95)
    zf = extract_native_fast_zoom(c_flare, 3205.0, 8.0, 8.0)
    assert zf is not None and zf.is_fast_stellar_flare and not zf.is_shock_or_afterglow_timescale

    # 3-hour Shock Breakout flash
    lc_sbo = np.where(dt_f >= 0, 150.0 * (1.0 - np.exp(-dt_f / 40.0)) * np.exp(-dt_f / 180.0), 0.0)
    c_sbo = CutoutCube("SBO200", t200, base200 + lc_sbo[:, None, None] * psf_c[None], np.ones_like(base200), np.zeros(len(t200), np.int32), (8.0, 8.0), 120.0, -45.0, 95)
    zs = extract_native_fast_zoom(c_sbo, 3205.05, 8.0, 8.0)
    assert zs is not None and zs.is_shock_or_afterglow_timescale and not zs.is_fast_stellar_flare

    # 3. Gaia DR3 2D spatial prior rasterization
    gaia_mock = [
        {"RA_ICRS": 120.0, "DE_ICRS": -45.0, "Gmag": 12.5, "Plx": 2.4, "PM": 12.0, "VarFlag": "VARIABLE"},
    ]
    pmap = rasterize_gaia_spatial_priors(hdr_t.tostring(sep="\n"), gaia_mock, core_origin_xy=(4, 4), core_size=9)
    assert pmap.shape == (9, 9, 2)
    assert pmap[4, 4, 0] > 0.3 and pmap[4, 4, 1] > 0.95

    # 4. AstroLoopSNKNCubeV070 forward pass (with Stream C cross-sector + Gaia spatial priors + 8-class + physics heads)
    from snkn.models.v070_cube import AstroLoopSNKNCubeV070

    bbc = AstroLoopCube(AstroLoopCubeConfig(token_features=10, d_model=64, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=1, t_bptt=1))
    m70 = AstroLoopSNKNCubeV070(bbc, d_head=64, n_heads=4, n_layers=1)
    out70 = m70(
        torch.randn(2, 24, 89, 10),
        torch.randn(2, 24, 81, 3),
        torch.linspace(0, 27, 24).unsqueeze(0).expand(2, -1),
        torch.randn(2, 89, 2),
        torch.cat([torch.zeros(2, 81, dtype=torch.bool), torch.ones(2, 8, dtype=torch.bool)], dim=1),
        torch.ones(2, 24),
        tok_c_core=torch.randn(2, 24, 81, 3),
        gaia_prior_core=torch.from_numpy(pmap.reshape(81, 2)).unsqueeze(0).expand(2, -1, -1),
    )
    assert out70.event_logit.shape == (2,) and float(out70.event_logit.detach().abs().max().item()) <= 8.0
    assert out70.st_logits.shape == (2, 24, 81)
    assert out70.type_logits.shape == (2, 8)
    assert out70.phys_params.shape == (2, 3)


def test_independent_dia_verifier_synthetic_kn_and_svg(tmp_path):
    """Verify independent physics DIA verifier confirms injected KN, rejects quiet null, and renders SVG."""
    from scripts.verify_with_tessreduce import run_independent_dia_verification

    c_kn = _make_synthetic_tess_cube(seed=707, n_frames=360, thermal_amp=0.02, add_kn_mag=15.0)
    svg_kn = tmp_path / "syn_kn_dia.svg"
    res_kn = run_independent_dia_verification(c_kn, out_svg=svg_kn, label="SYN_KN")
    assert res_kn["dia_verdict"] == "DIA_CONFIRMED", f"Expected DIA_CONFIRMED on 15m KN, got {res_kn}"
    assert res_kn["peak_snr"] >= 8.0 and res_kn["psf_corr_5x5"] >= 0.70
    assert svg_kn.exists() and "<svg" in svg_kn.read_text()

    c_q = _make_synthetic_tess_cube(seed=707, n_frames=360, thermal_amp=0.02, add_kn_mag=None)
    res_q = run_independent_dia_verification(c_q, label="SYN_QUIET")
    assert res_q["dia_verdict"] == "DIA_REJECTED", f"Expected DIA_REJECTED on quiet cube, got {res_q}"


def test_v071_fast200s_tensor_and_neural_branch():
    """Verify native 200s zoom tensor sign equivariance, post-orbit-gap timer, and AstroFast200sNet."""
    from snkn.data.fast200s import extract_fast200s_tensor
    from snkn.models.fast200s_net import AstroFast200sNet
    from snkn.physics import make_tess_epsf

    rng = np.random.default_rng(4242)
    # Build synthetic native 200s cube with a 0.25-day half-orbit downlink gap right before t=3204.7!
    t1 = np.arange(3200.0, 3204.45, 200.0 / 86400.0)
    t2 = np.arange(3204.70, 3210.0, 200.0 / 86400.0)
    t_all = np.concatenate([t1, t2])
    H, W = 17, 17
    fl = np.full((len(t_all), H, W), 120.0, dtype=np.float32) + rng.normal(0, 1.0, (len(t_all), H, W)).astype(np.float32)
    psf = make_tess_epsf((H, W), 8.0, 8.0, sigma=0.85)
    dt_m = (t_all - 3205.0) * 1440.0
    fl += np.where(dt_m >= 0, 120.0 * (1.0 - np.exp(-dt_m / 30.0)) * np.exp(-dt_m / 180.0), 0.0)[:, None, None] * psf[None]
    cube = CutoutCube("SBO_FAST", t_all, fl, np.ones_like(fl), np.zeros(len(t_all), np.int32), (8.0, 8.0), 120.0, -45.0, 95)

    fp = extract_fast200s_tensor(cube, 3205.05, 8.0, 8.0, n_bins=256, sign=1)
    fm = extract_fast200s_tensor(cube, 3205.05, 8.0, 8.0, n_bins=256, sign=-1)
    assert fp is not None and fm is not None
    assert fp["x"].shape == (256, 32)
    # Strict sign equivariance: 5x5 pixel channels (0..24) flip sign; context/gap channels (25..31) are invariant!
    assert np.allclose(fp["x"][:, :25], -fm["x"][:, :25], atol=1e-4)
    assert np.allclose(fp["x"][:, 25:], fm["x"][:, 25:], atol=1e-5)
    # Post-orbit-gap timer channel (ch 28) is active (>0.5) right after the 0.25d gap!
    assert float(fp["x"][:, 28].max()) > 0.5

    net = AstroFast200sNet(in_channels=32, d_model=64, n_heads=4, n_layers=2)
    x_t = torch.from_numpy(np.stack([fp["x"], fm["x"]]))
    t_t = torch.from_numpy(np.stack([fp["times"], fm["times"]]))
    m_t = torch.from_numpy(np.stack([fp["mask"], fm["mask"]]))
    out = net(x_t, t_t, m_t)
    assert out.sbo_event_logit.shape == (2,) and float(out.sbo_event_logit.detach().abs().max().item()) <= 8.0
    assert out.class_logits.shape == (2, 4) and out.morph_pred.shape == (2, 3) and out.time_logits.shape == (2, 256)
    loss = out.sbo_event_logit.pow(2).mean() + out.class_logits.pow(2).mean() + out.morph_pred.pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_gaiadr4_epoch_rv_companion_analysis():
    """Verify Gaia DR4 epoch-RV companion check separates true orbital RV signals from flat noise."""
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from skydex_catalog_closure import analyze_epoch_rvs

    rng = np.random.default_rng(7)
    t = 2457000.0 + np.sort(rng.uniform(0.0, 1800.0, size=40))
    err = np.full(40, 2.5)
    p_orb, t0 = 23.75, 2457005.0
    # Circular orbit with RV max at phase 0.75 (transit quadrature): -sin(2*pi*(t-t0)/P)
    rv_sig = -12.0 - 9.0 * np.sin(2.0 * np.pi * (t - t0) / p_orb) + rng.normal(0.0, 2.5, size=40)
    res_sig = analyze_epoch_rvs(t, rv_sig, err, period_days=p_orb, t0_bjd=t0, n_perm=400, seed=1)
    assert res_sig["rv_variable_3sigma"] is True
    assert 6.5 < res_sig["orbit_fold"]["K_kms"] < 11.5
    assert abs(res_sig["orbit_fold"]["phase_rv_max"] - 0.75) < 0.08
    assert res_sig["orbit_fold"]["p_perm"] < 0.01

    rv_flat = -12.0 + rng.normal(0.0, 2.5, size=40)
    res_flat = analyze_epoch_rvs(t, rv_flat, err, period_days=p_orb, t0_bjd=t0, n_perm=400, seed=2)
    assert res_flat["rv_variable_3sigma"] is False
    assert res_flat["orbit_fold"]["p_perm"] > 0.05
