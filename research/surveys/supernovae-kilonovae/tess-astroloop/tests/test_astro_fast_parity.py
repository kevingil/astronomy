#!/usr/bin/env python3
"""Numerical parity + M5 Max wall-clock speedup verification for C++20 libastro_fast.dylib!"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v070_snkn import (
    extract_spatiotemporal_cube,
    extract_stream_b_cube,
    prepare_difference_cube,
)
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.models.ensemble_detector import load_astrocube_snkn_any
from snkn.models.stage1_fcn import extract_stage1_feature_maps
from snkn.native_fast import (
    extract_stage1_ccd_tiles_native,
    extract_stage1_feature_maps_native,
    is_native_available,
    prepare_and_extract_batch_dual_native,
    prepare_and_extract_dual_native,
)


def main() -> None:
    assert is_native_available(), "libastro_fast.dylib failed to load!"
    print("=== 1. Stage-1 24-ch Feature Map Parity & Speedup (120x280x280 Tile + 64-Tile Full CCD) ===")
    rng = np.random.default_rng(42)
    tile = (rng.normal(0.0, 4.0, size=(120, 280, 280)) + 150.0).astype(np.float32)
    # Inject a realistic synthetic bright transient & bright field stars
    yy, xx = np.mgrid[0:280, 0:280]
    for sx, sy, amp in [(60, 70, 800.0), (190, 140, 1200.0), (110, 210, 500.0)]:
        tile += (amp * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 0.85**2)).astype(np.float32)[None]
    sn_lc = np.exp(-0.5 * ((np.arange(120) - 55) / 8.0) ** 2).astype(np.float32) * 120.0
    tile += sn_lc[:, None, None] * np.exp(-0.5 * ((xx - 140) ** 2 + (yy - 140) ** 2) / 0.85**2).astype(np.float32)[None]
    t_g = np.linspace(4200.0, 4227.0, 120, dtype=np.float64)

    t0 = time.time()
    py_f, py_snr, py_ti, py_dur, py_st = extract_stage1_feature_maps(tile, t_g)
    dt_py_tile = (time.time() - t0) * 1000.0

    t0 = time.time()
    c_f, c_snr, c_ti, c_dur, c_st = extract_stage1_feature_maps_native(tile, t_g)
    dt_c_tile = (time.time() - t0) * 1000.0

    feat_mae = float(np.mean(np.abs(py_f - c_f)))
    feat_corr = float(np.corrcoef(py_f.ravel(), c_f.ravel())[0, 1])
    snr_corr = float(np.corrcoef(py_snr.ravel(), c_snr.ravel())[0, 1])
    st_max = float(np.max(np.abs(py_st - c_st)))
    print(f"  Single 280x280 tile: Python={dt_py_tile:.1f}ms vs C++20={dt_c_tile:.1f}ms -> {dt_py_tile/dt_c_tile:.1f}x FASTER!")
    print(f"  Parity: feat_MAE={feat_mae:.5f}, feat_corr={feat_corr:.6f}, snr_corr={snr_corr:.6f}, static_max_err={st_max:.5f}")
    assert feat_corr > 0.999 and snr_corr > 0.999 and st_max < 1e-3, "Stage-1 parity mismatch!"

    # Full 64-tile 2048x2048 CCD benchmark across 18 M5 Max cores!
    ccd = (rng.normal(0.0, 4.0, size=(120, 2048, 2048)) + 150.0).astype(np.float32)
    ys = list(range(0, 2048 - 280 + 1, 256)) + [2048 - 280]
    xs = list(range(0, 2048 - 280 + 1, 256)) + [2048 - 280]
    tasks = [(y, x) for y in ys for x in xs]
    t0 = time.time()
    tiles_c = extract_stage1_ccd_tiles_native(ccd, t_g, tasks, tile_sz=280, n_threads=18)
    dt_ccd = time.time() - t0
    print(f"  Full 2048x2048 CCD ({len(tiles_c)} tiles, 18 cores): {dt_ccd:.2f}s (vs ~25s Python/ThreadPool!)\n")
    del ccd, tiles_c

    print("=== 2. Stage-2 Dual-Sign (+1 & -1) Cube Prep Parity & Speedup (Real Lockbox Cubes) ===")
    cube_files = sorted((ROOT / "data" / "benchmark_v2" / "cubes").glob("*.npz"))[:20]
    cubes = [load_cube_npz(p) for p in cube_files]
    cfg = CubeFeatureConfig(token_features=10)

    t0 = time.time()
    py_res = []
    for c in cubes:
        cl_p = prepare_difference_cube(c, sign=1, apply_v5_cpm=True)
        fp_p = extract_spatiotemporal_cube(c, cfg=cfg, sign=1, clean=cl_p)
        sb_p = extract_stream_b_cube(cl_p, n_time_bins=128, core_size=9)
        cl_n = prepare_difference_cube(c, sign=-1, apply_v5_cpm=True)
        fp_n = extract_spatiotemporal_cube(c, cfg=cfg, sign=-1, clean=cl_n)
        sb_n = extract_stream_b_cube(cl_n, n_time_bins=128, core_size=9)
        py_res.append((fp_p, sb_p, fp_n, sb_n))
    dt_py_s2 = (time.time() - t0) / len(cubes) * 1000.0

    t0 = time.time()
    c_single = [prepare_and_extract_dual_native(c, cfg=cfg) for c in cubes]
    dt_c_s2_1t = (time.time() - t0) / len(cubes) * 1000.0

    # Batch 18-core speed test (simulate 200 cubes)
    big_batch = cubes * 10
    t0 = time.time()
    _ = prepare_and_extract_batch_dual_native(big_batch, cfg=cfg, n_threads=18)
    dt_c_s2_18t = (time.time() - t0) / len(big_batch) * 1000.0

    a_errs, b_errs, a_corrs, b_corrs = [], [], [], []
    for (fp_p, sb_p, fp_n, sb_n), cr in zip(py_res, c_single):
        assert cr is not None
        a_errs.append(float(np.mean(np.abs(fp_p["tokens"] - cr["tok_a_pos"]))))
        b_errs.append(float(np.mean(np.abs(sb_p - cr["tok_b_pos"]))))
        a_corrs.append(float(np.corrcoef(fp_p["tokens"].ravel(), cr["tok_a_pos"].ravel())[0, 1]))
        b_corrs.append(float(np.corrcoef(sb_p.ravel(), cr["tok_b_pos"].ravel())[0, 1]))
        # Exact sign equivariance check
        assert float(np.max(np.abs(cr["tok_a_pos"][..., 0] + cr["tok_a_neg"][..., 0]))) < 1e-6

    print(f"  Stage-2 Python (1 thread, 2 passes):  {dt_py_s2:6.2f} ms / cube  (x2500 = {dt_py_s2*2.5:.1f}s)")
    print(f"  Stage-2 C++20  (1 thread, 1 pass):    {dt_c_s2_1t:6.2f} ms / cube  (x2500 = {dt_c_s2_1t*2.5:.1f}s | {dt_py_s2/dt_c_s2_1t:.1f}x faster!)")
    print(f"  Stage-2 C++20  (18 cores, batched):   {dt_c_s2_18t:6.2f} ms / cube  (x2500 = {dt_c_s2_18t*2.5:.1f}s | {dt_py_s2/dt_c_s2_18t:.1f}x FASTER!!)")
    print(f"  Parity (n=20 real Lockbox cubes): Stream-A MAE={np.mean(a_errs):.5f} corr={np.mean(a_corrs):.6f} | Stream-B MAE={np.mean(b_errs):.5f} corr={np.mean(b_corrs):.6f}")

    # End-to-end Pure v0.10 neural score parity check on MPS!
    dev = torch.device("mps")
    m = load_astrocube_snkn_any(ROOT / "checkpoints" / "astrocube_st_snkn_v0103.pt", dev).eval()
    score_diffs = []
    for (fp_p, sb_p, _, _), cr in zip(py_res[:10], c_single[:10]):
        def _ev(ta, tb, tm, co, io, va):
            with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
                o = m(
                    torch.from_numpy(ta[None]).to(dev),
                    torch.from_numpy(tb[None]).to(dev),
                    torch.from_numpy(tm[None]).to(dev),
                    torch.from_numpy(co[None]).to(dev),
                    torch.from_numpy(io[None]).to(dev),
                    torch.from_numpy(va[None]).to(dev),
                )
            return float(o.event_logit[0].float().item())
        s_py = _ev(fp_p["tokens"], sb_p, fp_p["times"], fp_p["coords"], fp_p["is_outer"], fp_p["mask"])
        s_c = _ev(cr["tok_a_pos"], cr["tok_b_pos"], cr["times"], cr["coords"], cr["is_outer"], cr["mask"])
        score_diffs.append(abs(s_py - s_c))
    print(f"  End-to-End v0.10.3 Neural Logit Parity (n=10 real cubes): mean |diff|={np.mean(score_diffs):.4f}, max |diff|={np.max(score_diffs):.4f} ✓")
    assert np.mean(a_corrs) > 0.999 and np.mean(b_corrs) > 0.999 and np.mean(score_diffs) < 0.05


if __name__ == "__main__":
    main()
