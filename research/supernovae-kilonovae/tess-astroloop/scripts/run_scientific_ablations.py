#!/usr/bin/env python3
"""Scientific Diagnostics & Controlled Ablation Suite for AstroLoop v0.5.1 -> v0.6.0.

Directly tests every hypothesis in Astra's peer-review critique BEFORE full 100k v0.6.0 training:
  1. Frozen Cross-Version Eval Set (1,024 held-out cubes, identical target & deterministic masks)
  2. Clean Unconfounded K-Sweep (K = 1, 2, 4, 6, 8 with identical run_coda=True) on Frozen NLL & Lockbox-v2
  3. Publication-Grade Lockbox-Bench v2 Evaluation (N, 1%/0.5%/2% FAR, 95% Wilson CIs, PR-AUC,
     Recall vs Magnitude, and head-to-head Classical CPM-GLRT Baseline)
  4. Controlled 3-Seed Recurrent vs Non-Recurrent Ablation (Compute-Matched & Param-Matched):
       - AstroLoop-Uniform (2 pre + 2 core x K=4 + 2 coda, 12 eff layers, uniform Ouro loss)
       - AstroLoop-Ramp    (1 pre + 2 core x K=5 + 1 coda, 12 eff layers, ramp loss w_k ~ k^2)
       - AstroFlat-Compute (5 pre + 2 core x K=1 + 5 coda, 12 unique layers, matched FLOPs!)
       - AstroFlat-Param   (2 pre + 2 core x K=1 + 2 coda,  6 unique layers, matched params!)
     Evaluated across 3 random seeds on Frozen NLL AND Lockbox-v2 (both pure-NN lin_weight=0.0 & hybrid 0.45).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import AstroLoop1DConfig, CubeFeatureConfig, SequenceFeatureConfig, TrainConfig
from snkn.data.dataset import ShardedCubeDataset, ShardedSequenceDataset
from snkn.detect import (
    AstroLoop1DDetector,
    AstroLoopCubeDetector,
    AstroLoopUnifiedDetector,
    ClassicalGLRTDetector,
)
from snkn.memory import check_memory_guard, configure_mps_memory_cap, format_memory_status
from snkn.models import AstroLoop1D, AstroLoopCube
from snkn.train import load_checkpoint, masked_gaussian_nll, select_device, train_loop_model


def get_frozen_eval_shards() -> tuple[list[Path], list[Path], list[Path]]:
    """Deterministically partition v0.5.1 shards into disjoint (ablation_train, frozen_eval_seq, frozen_eval_cube)."""
    base = ROOT / "data" / "pretrain_shards_v51"
    seq_all = sorted(base.rglob("*seq_shard_*.npz"))
    cube_all = sorted(base.rglob("*cube_shard_*.npz"))
    # Last 4 shards (~1,024 cubes) reserved strictly as Frozen Cross-Version Eval Set!
    frozen_seq = seq_all[-4:]
    frozen_cube = cube_all[-2:]  # ~512 cubes for fast Cube frozen eval
    # First 40 shards (~10,240 cubes) strictly disjoint for controlled 3-seed ablations!
    train_seq = seq_all[:40]
    out_dir = ROOT / "data" / "frozen_eval_v060"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "frozen_seq_shards": [str(p.relative_to(ROOT)) for p in frozen_seq],
        "frozen_cube_shards": [str(p.relative_to(ROOT)) for p in frozen_cube],
        "ablation_train_seq_shards": [str(p.relative_to(ROOT)) for p in train_seq],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return train_seq, frozen_seq, frozen_cube


@torch.no_grad()
def eval_1d_frozen_k_sweep(
    model: AstroLoop1D,
    val_loader: DataLoader,
    device: torch.device,
    k_values: list[int],
) -> dict[str, dict[str, float]]:
    """Unconfounded K-sweep on Frozen Eval Set: EVERY K runs full coda (return_all_steps=False)."""
    model.eval()
    use_bf16 = device.type in ("mps", "cuda")
    out_map: dict[str, dict[str, float]] = {}
    for k in k_values:
        nll_5ch_sum = 0.0
        nll_ch0_sum = 0.0
        n_samp = 0
        t0 = time.time()
        for batch in val_loader:
            x_in = batch["x_in"].to(device)
            # Slice or zero-pad if model expects different channel count
            c_mod = model.cfg.n_channels
            if x_in.shape[-1] > c_mod:
                x_in = x_in[..., :c_mod]
            elif x_in.shape[-1] < c_mod:
                pad = torch.zeros((*x_in.shape[:-1], c_mod - x_in.shape[-1]), device=device, dtype=x_in.dtype)
                x_in = torch.cat([x_in, pad], dim=-1)
            times = batch["times"].to(device)
            valid = batch["valid"].to(device)
            pmask = batch["pred_mask"].to(device)
            target = batch["target"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                res = model(x_in=x_in, times=times, valid=valid, pred_mask=pmask, n_loops=k, return_all_steps=False)
            nll_5 = masked_gaussian_nll(res.mu, res.log_sigma, target, pmask)
            nll_0 = masked_gaussian_nll(res.mu[..., :1], res.log_sigma[..., :1], target[..., :1], pmask)
            B = x_in.shape[0]
            nll_5ch_sum += float(nll_5.sum().item())
            nll_ch0_sum += float(nll_0.sum().item())
            n_samp += B
        out_map[f"K={k}"] = {
            "nll_5ch": round(nll_5ch_sum / max(n_samp, 1), 5),
            "nll_ch0": round(nll_ch0_sum / max(n_samp, 1), 5),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return out_map


@torch.no_grad()
def eval_cube_frozen_k_sweep(
    model: AstroLoopCube,
    val_loader: DataLoader,
    device: torch.device,
    k_values: list[int],
) -> dict[str, dict[str, float]]:
    """Unconfounded Cube K-sweep on Frozen Eval Set (every K runs full coda)."""
    model.eval()
    use_bf16 = device.type in ("mps", "cuda")
    out_map: dict[str, dict[str, float]] = {}
    for k in k_values:
        nll_sum = 0.0
        n_samp = 0
        t0 = time.time()
        for batch in val_loader:
            tok_in = batch["tok_in"].to(device)
            f_mod = model.cfg.token_features
            if tok_in.shape[-1] > f_mod:
                tok_in = tok_in[..., :f_mod]
            elif tok_in.shape[-1] < f_mod:
                pad = torch.zeros((*tok_in.shape[:-1], f_mod - tok_in.shape[-1]), device=device, dtype=tok_in.dtype)
                tok_in = torch.cat([tok_in, pad], dim=-1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                res = model(
                    tok_in=tok_in,
                    times=batch["times"].to(device),
                    coords=batch["coords"].to(device),
                    is_outer=batch["is_outer"].to(device),
                    valid=batch["valid"].to(device),
                    pred_mask=batch["pred_mask"].to(device),
                    n_loops=k,
                    return_all_steps=False,
                )
            nll = masked_gaussian_nll(res.mu, res.log_sigma, batch["target_flux"].to(device), batch["pred_mask"].to(device))
            B = tok_in.shape[0]
            nll_sum += float(nll.sum().item())
            n_samp += B
        out_map[f"K={k}"] = {
            "nll_cube": round(nll_sum / max(n_samp, 1), 5),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return out_map


def run_baselines_and_ksweep(out_path: Path, device_str: str) -> dict[str, Any]:
    device = select_device(device_str)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    _, frozen_seq_shards, frozen_cube_shards = get_frozen_eval_shards()
    seq_ds = ShardedSequenceDataset(frozen_seq_shards, seq_cfg=SequenceFeatureConfig(n_channels=18), is_train=False)
    seq_loader = DataLoader(seq_ds, batch_size=64, shuffle=False, num_workers=0)
    cube_ds = ShardedCubeDataset(frozen_cube_shards, target_features=6, is_train=False)
    cube_loader = DataLoader(cube_ds, batch_size=16, shuffle=False, num_workers=0)

    print(
        f"=== Phase 1: Frozen Eval + Unconfounded K-Sweep + Classical GLRT Baseline ===\n"
        f"Frozen Eval: {len(seq_ds)} 1D cubes, {len(cube_ds)} 3D cubes | Device: {device} | {format_memory_status()}",
        flush=True,
    )

    trials = build_benchmark_v2_trials(
        manifest_path=ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        cube_cache_dir=ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    print(f"Loaded Sealed Lockbox-Bench v2: {len(trials)} unseen trials.", flush=True)

    results: dict[str, Any] = {
        "frozen_eval_n_1d": len(seq_ds),
        "frozen_eval_n_cube": len(cube_ds),
        "lockbox_n_trials": len(trials),
    }

    # 1. Pure Classical CPM-GLRT Baseline (Zero Neural Network!)
    print("\n[1/4] Evaluating Classical CPM-GLRT Baseline (zero NN) on Lockbox-Bench v2...", flush=True)
    glrt_det = ClassicalGLRTDetector(ring_pen=0.25, use_30m_vetoes=True)
    results["classical_glrt_lockbox"] = evaluate_detector(glrt_det, trials)
    r = results["classical_glrt_lockbox"]
    print(
        f"  GLRT Baseline: RealSN={r['real_sn_recall_far01']:.3f} {r['real_sn_ci95']} | Bright={r['real_sn_bright_le17p5']:.3f} "
        f"| KN_Nuc={r['kn_nuc_recall_far01']:.3f} {r['kn_nuc_ci95']} | PR-AUC(SN)={r['pr_auc']['real_sn']:.3f} | {r['elapsed_sec']}s",
        flush=True,
    )

    # 2. AstroLoop1D v0.5.1 (50k max) — Unconfounded K=1,2,4,6,8 Sweep on Frozen Eval & Lockbox-v2!
    print("\n[2/4] Loading AstroLoop1D v0.5.1 (50k max) for Unconfounded K=1..8 Sweep...", flush=True)
    m1d = load_checkpoint(ROOT / "checkpoints" / "loop_1d_max_v51_50k.pt", device_str=device_str)
    results["v051_1d_frozen_k_sweep"] = eval_1d_frozen_k_sweep(m1d, seq_loader, device, [1, 2, 4, 6, 8])
    print("  1D Frozen K-Sweep (all run_coda=True):", json.dumps(results["v051_1d_frozen_k_sweep"]), flush=True)

    results["v051_1d_lockbox_k_sweep"] = {}
    for k in [1, 2, 4, 6, 8]:
        det_hyb = AstroLoop1DDetector(m1d, fast_loops=k, deep_loops=k, lin_weight=0.45)
        det_hyb.version = f"v0.5.1_K{k}_hyb"
        rk = evaluate_detector(det_hyb, trials)
        results["v051_1d_lockbox_k_sweep"][f"K={k}"] = rk
        print(
            f"  1D Lockbox (K={k}, hyb): RealSN={rk['real_sn_recall_far01']:.3f} {rk['real_sn_ci95']} "
            f"| Bright={rk['real_sn_bright_le17p5']:.3f} | KN_Nuc={rk['kn_nuc_recall_far01']:.3f} | PR-AUC(SN)={rk['pr_auc']['real_sn']:.3f}",
            flush=True,
        )

    # Also evaluate Pure-NN 1D (lin_weight=0.0, K=1 vs K=6) so linear blend can't mask NN & loop effect!
    results["v051_1d_lockbox_pure_nn"] = {}
    for k in [1, 6]:
        det_nn = AstroLoop1DDetector(m1d, fast_loops=k, deep_loops=k, lin_weight=0.0)
        det_nn.version = f"v0.5.1_K{k}_pure_nn"
        rk = evaluate_detector(det_nn, trials)
        results["v051_1d_lockbox_pure_nn"][f"K={k}"] = rk
        print(
            f"  1D Lockbox (K={k}, PURE NN): RealSN={rk['real_sn_recall_far01']:.3f} {rk['real_sn_ci95']} "
            f"| KN_Nuc={rk['kn_nuc_recall_far01']:.3f} | PR-AUC(SN)={rk['pr_auc']['real_sn']:.3f}",
            flush=True,
        )

    # 3. AstroLoopCube v0.5.1 (50k large) — Unconfounded K=1,2,4,5,8 Frozen Sweep + Unified Lockbox!
    print("\n[3/4] Loading AstroLoopCube v0.5.1 (50k large) for Unconfounded K=1..8 Frozen Sweep...", flush=True)
    mcube = load_checkpoint(ROOT / "checkpoints" / "loop_cube_large_v51_50k.pt", device_str=device_str)
    results["v051_cube_frozen_k_sweep"] = eval_cube_frozen_k_sweep(mcube, cube_loader, device, [1, 2, 4, 5, 8])
    print("  Cube Frozen K-Sweep (all run_coda=True):", json.dumps(results["v051_cube_frozen_k_sweep"]), flush=True)

    print("\n[4/4] Evaluating AstroLoopUnified v0.5.1 (50k, 1D K=6 + Cube K=5 dual-track) on Lockbox-v2...", flush=True)
    det_1d_best = AstroLoop1DDetector(m1d, fast_loops=4, deep_loops=6, lin_weight=0.45)
    det_cube_best = AstroLoopCubeDetector(mcube, fast_loops=4, deep_loops=5, dual_track_slow=True)
    det_unif = AstroLoopUnifiedDetector(det_1d_best, det_cube_best, cube_scale=0.65)
    results["v051_unified_lockbox"] = evaluate_detector(det_unif, trials)
    ru = results["v051_unified_lockbox"]
    print(
        f"  Unified v0.5.1: RealSN={ru['real_sn_recall_far01']:.3f} {ru['real_sn_ci95']} | Bright={ru['real_sn_bright_le17p5']:.3f} "
        f"| KN_Nuc={ru['kn_nuc_recall_far01']:.3f} {ru['kn_nuc_ci95']} | KN_Off={ru['kn_off_recall_far01']:.3f} {ru['kn_off_ci95']} "
        f"| PR-AUC(SN)={ru['pr_auc']['real_sn']:.3f}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing["phase1_baselines_and_ksweep"] = results
    out_path.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved Phase 1 diagnostics -> {out_path}", flush=True)

    del m1d, mcube
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return results


def run_recurrent_ablation(out_path: Path, device_str: str, seeds: list[int], epochs: int = 10) -> dict[str, Any]:
    """Controlled 3-seed Recurrent vs Non-Recurrent (Compute- & Param-Matched) 1D Ablation."""
    device = select_device(device_str)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    train_shards, frozen_seq_shards, _ = get_frozen_eval_shards()
    seq_cfg = SequenceFeatureConfig(n_channels=18)
    val_ds = ShardedSequenceDataset(frozen_seq_shards, seq_cfg=seq_cfg, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    trials = build_benchmark_v2_trials(
        manifest_path=ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        cube_cache_dir=ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )

    variants = [
        {
            "name": "AstroLoop-Uniform",
            "desc": "Current looped arch: 2 pre + 2 core x K=4 + 2 coda (12 eff layers), uniform Ouro loss",
            "model_cfg": AstroLoop1DConfig(n_channels=18, d_model=192, n_heads=6, n_prelude=2, n_core=2, n_coda=2, default_loops=4, max_loops=8, t_bptt=4),
            "randomize_loops": True,
            "loop_min": 2,
            "loop_max": 6,
            "step_loss_mode": "uniform",
            "step_loss_weight": 0.35,
            "exit_kl_weight": 0.05,
            "eval_k": 4,
            "k_sweep": [1, 2, 4, 6],
        },
        {
            "name": "AstroLoop-Ramp",
            "desc": "Lighter prelude/coda + ramp loss: 1 pre + 2 core x K=5 + 1 coda (12 eff layers), w_k ~ k^2",
            "model_cfg": AstroLoop1DConfig(n_channels=18, d_model=192, n_heads=6, n_prelude=1, n_core=2, n_coda=1, default_loops=5, max_loops=8, t_bptt=5),
            "randomize_loops": True,
            "loop_min": 2,
            "loop_max": 6,
            "step_loss_mode": "ramp",
            "step_loss_weight": 0.25,
            "exit_kl_weight": 0.0,
            "eval_k": 5,
            "k_sweep": [1, 2, 5, 8],
        },
        {
            "name": "AstroFlat-Compute",
            "desc": "Non-recurrent compute-matched: 5 pre + 2 core x K=1 + 5 coda (12 unique layers, exact FLOPs!)",
            "model_cfg": AstroLoop1DConfig(n_channels=18, d_model=192, n_heads=6, n_prelude=5, n_core=2, n_coda=5, default_loops=1, max_loops=1, t_bptt=1, use_exit_gate=False),
            "randomize_loops": False,
            "loop_min": 1,
            "loop_max": 1,
            "step_loss_mode": "uniform",
            "step_loss_weight": 0.0,
            "exit_kl_weight": 0.0,
            "eval_k": 1,
            "k_sweep": [1],
        },
        {
            "name": "AstroFlat-Param",
            "desc": "Non-recurrent param-matched: 2 pre + 2 core x K=1 + 2 coda (6 unique layers, same params as Loop!)",
            "model_cfg": AstroLoop1DConfig(n_channels=18, d_model=192, n_heads=6, n_prelude=2, n_core=2, n_coda=2, default_loops=1, max_loops=1, t_bptt=1, use_exit_gate=False),
            "randomize_loops": False,
            "loop_min": 1,
            "loop_max": 1,
            "step_loss_mode": "uniform",
            "step_loss_weight": 0.0,
            "exit_kl_weight": 0.0,
            "eval_k": 1,
            "k_sweep": [1],
        },
    ]

    print(
        f"\n=== Phase 2: Controlled {len(seeds)}-Seed Recurrent vs Non-Recurrent Ablation ===\n"
        f"Train shards: {len(train_shards)} (~10,240 cubes) | Frozen Eval: {len(val_ds)} cubes | Epochs: {epochs} | Seeds: {seeds}",
        flush=True,
    )

    # Load train dataset ONCE in RAM (only ~110 MB!) and reuse cleanly across all 12 runs!
    base_train_ds = ShardedSequenceDataset(train_shards, seq_cfg=seq_cfg, is_train=True)
    ablation_runs: dict[str, Any] = {}

    for v in variants:
        vname = v["name"]
        seed_records = []
        for seed in seeds:
            print(f"\n--- [{vname} | seed={seed}] ---", flush=True)
            tcfg = TrainConfig(
                epochs=epochs,
                batch_size=64,
                lr=6e-4,
                min_lr=1e-5,
                seed=seed,
                randomize_loops=v["randomize_loops"],
                loop_min=v["loop_min"],
                loop_max=v["loop_max"],
                step_loss_mode=v["step_loss_mode"],
                step_loss_weight=v["step_loss_weight"],
                exit_kl_weight=v["exit_kl_weight"],
            )
            g = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(base_train_ds, batch_size=64, shuffle=True, num_workers=0, generator=g, drop_last=True)
            model = AstroLoop1D(v["model_cfg"])
            n_params = model.count_parameters()
            ckpt_p = ROOT / "runs" / "ablations" / f"{vname}_s{seed}.pt"
            t0 = time.time()
            tr_out = train_loop_model(model, train_loader, val_loader, tcfg, save_path=ckpt_p, device_str=device_str, mps_mem_fraction=0.68)
            train_sec = round(time.time() - t0, 1)

            # Load best EMA checkpoint for clean unconfounded evaluation
            ema_m = load_checkpoint(ckpt_p, device_str=device_str)
            k_res = eval_1d_frozen_k_sweep(ema_m, val_loader, device, v["k_sweep"])
            k_def = f"K={v['eval_k']}"
            nll_k1 = k_res["K=1"]["nll_ch0"]
            nll_def = k_res[k_def]["nll_ch0"]
            true_loop_gain = round(nll_k1 - nll_def, 5)

            # Evaluate Lockbox-v2 BOTH pure-NN (lin_weight=0.0) AND hybrid (lin_weight=0.45)!
            det_pure = AstroLoop1DDetector(ema_m, fast_loops=v["eval_k"], deep_loops=v["eval_k"], lin_weight=0.0)
            lb_pure = evaluate_detector(det_pure, trials)
            det_hyb = AstroLoop1DDetector(ema_m, fast_loops=v["eval_k"], deep_loops=v["eval_k"], lin_weight=0.45)
            lb_hyb = evaluate_detector(det_hyb, trials)

            rec = {
                "seed": seed,
                "params": n_params,
                "train_sec": train_sec,
                "frozen_k_sweep": k_res,
                "frozen_nll_5ch": k_res[k_def]["nll_5ch"],
                "frozen_nll_ch0": nll_def,
                "true_loop_gain_ch0": true_loop_gain,
                "lockbox_pure_nn": {
                    "real_sn": lb_pure["real_sn_recall_far01"],
                    "real_sn_bright": lb_pure["real_sn_bright_le17p5"],
                    "kn_nuc": lb_pure["kn_nuc_recall_far01"],
                    "pr_auc_sn": lb_pure["pr_auc"]["real_sn"],
                    "pr_auc_kn": lb_pure["pr_auc"]["kn_nuc"],
                },
                "lockbox_hybrid": {
                    "real_sn": lb_hyb["real_sn_recall_far01"],
                    "real_sn_bright": lb_hyb["real_sn_bright_le17p5"],
                    "kn_nuc": lb_hyb["kn_nuc_recall_far01"],
                    "pr_auc_sn": lb_hyb["pr_auc"]["real_sn"],
                    "pr_auc_kn": lb_hyb["pr_auc"]["kn_nuc"],
                },
            }
            seed_records.append(rec)
            print(
                f"  => [{vname} s={seed}] params={n_params:,} | {train_sec}s | Frozen ch0={nll_def:.4f} (K1->K{v['eval_k']} gain={true_loop_gain:+.4f}) "
                f"| PureNN RealSN={lb_pure['real_sn_recall_far01']:.3f} KN={lb_pure['kn_nuc_recall_far01']:.3f} "
                f"| Hyb RealSN={lb_hyb['real_sn_recall_far01']:.3f} KN={lb_hyb['kn_nuc_recall_far01']:.3f}",
                flush=True,
            )

            del model, ema_m
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            check_memory_guard(min_avail_gb=9.0, hard_abort_gb=5.5, tag=f"abl_{vname}_{seed}")

        def _agg(vals: list[float]) -> dict[str, float]:
            a = np.array(vals, dtype=np.float64)
            return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1) if len(a) > 1 else 0.0), 4)}

        ablation_runs[vname] = {
            "desc": v["desc"],
            "params": seed_records[0]["params"],
            "eval_k": v["eval_k"],
            "summary": {
                "train_sec": _agg([r["train_sec"] for r in seed_records]),
                "frozen_nll_5ch": _agg([r["frozen_nll_5ch"] for r in seed_records]),
                "frozen_nll_ch0": _agg([r["frozen_nll_ch0"] for r in seed_records]),
                "true_loop_gain_ch0": _agg([r["true_loop_gain_ch0"] for r in seed_records]),
                "pure_nn_real_sn": _agg([r["lockbox_pure_nn"]["real_sn"] for r in seed_records]),
                "pure_nn_kn_nuc": _agg([r["lockbox_pure_nn"]["kn_nuc"] for r in seed_records]),
                "pure_nn_pr_auc_sn": _agg([r["lockbox_pure_nn"]["pr_auc_sn"] for r in seed_records]),
                "hybrid_real_sn": _agg([r["lockbox_hybrid"]["real_sn"] for r in seed_records]),
                "hybrid_kn_nuc": _agg([r["lockbox_hybrid"]["kn_nuc"] for r in seed_records]),
                "hybrid_pr_auc_sn": _agg([r["lockbox_hybrid"]["pr_auc_sn"] for r in seed_records]),
            },
            "seeds": seed_records,
        }
        # Incrementally persist after every variant so zero work is ever lost!
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(out_path.read_text()) if out_path.exists() else {}
        existing["phase2_recurrent_ablation"] = ablation_runs
        out_path.write_text(json.dumps(existing, indent=2))

    print(f"\n=== Phase 2 Complete -> {out_path} ===", flush=True)
    return ablation_runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["baselines_and_ksweep", "recurrent_ablation", "all"], default="all")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "scientific_ablations_v060.json")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.phase in ("baselines_and_ksweep", "all"):
        run_baselines_and_ksweep(args.out, args.device)
    if args.phase in ("recurrent_ablation", "all"):
        run_recurrent_ablation(args.out, args.device, seeds=seeds, epochs=args.epochs)


if __name__ == "__main__":
    main()
