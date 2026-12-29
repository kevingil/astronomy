#!/usr/bin/env python3
"""Train AstroLoop1D or AstroLoopCube on preprocessed TESS shards (Apple M5 Max MPS / CUDA).

Examples:
  .venv/bin/python scripts/train_model.py --arch loop_1d --preset large --epochs 40 --batch-size 128
  .venv/bin/python scripts/train_model.py --arch loop_cube --preset base --epochs 30 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.config import AstroLoop1DConfig, AstroLoopCubeConfig, TrainConfig
from snkn.data.dataset import ShardedCubeDataset, ShardedSequenceDataset
from snkn.models import AstroLoop1D, AstroLoopCube
from snkn.train import train_loop_model


def _warm_start_expand_state_dict(model: AstroLoop1D | AstroLoopCube, ckpt_sd: dict) -> int:
    """Load checkpoint weights, zero-expanding input projection columns when upgrading v0.5.1 -> v0.6.0!"""
    import torch

    model_sd = model.state_dict()
    expanded = 0
    new_sd = {}
    for k, v_cur in model_sd.items():
        if k not in ckpt_sd:
            new_sd[k] = v_cur
            continue
        v_old = ckpt_sd[k]
        if v_old.shape == v_cur.shape:
            new_sd[k] = v_old
        elif v_old.ndim == 2 and v_cur.ndim == 2 and v_old.shape[0] == v_cur.shape[0] and v_cur.shape[1] > v_old.shape[1]:
            w = torch.zeros_like(v_cur)
            w[:, : v_old.shape[1]] = v_old
            new_sd[k] = w
            expanded += 1
            print(f"  [warm-start] Zero-expanded input projection '{k}': {tuple(v_old.shape)} -> {tuple(v_cur.shape)}", flush=True)
        else:
            print(f"  [warm-start] Skipping mismatched key '{k}': ckpt={tuple(v_old.shape)} vs model={tuple(v_cur.shape)}", flush=True)
            new_sd[k] = v_cur
    model.load_state_dict(new_sd, strict=True)
    return expanded


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Looped Spatiotemporal Differential Transformer (v0.6.0).")
    ap.add_argument("--arch", choices=["loop_1d", "loop_cube"], default="loop_1d")
    ap.add_argument("--preset", choices=["small", "base", "large", "max", "flat_max", "flat_large"], default="base")
    ap.add_argument("--shard-dir", type=Path, default=ROOT / "data" / "pretrain_shards_v51")
    ap.add_argument("--extra-shard-dirs", type=Path, nargs="*", default=[], help="Additional shard dirs (e.g. v0.6.0 Cycles 5-8 harvest)")
    ap.add_argument("--target-feat", type=int, default=0, help="Explicit input feature dim (e.g. 24 for 1D v0.6.0, 10 for Cube v0.6.0; 0=auto)")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--loop-min", type=int, default=2)
    ap.add_argument("--loop-max", type=int, default=6)
    ap.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch val & checkpoint interval")
    ap.add_argument("--mps-frac", type=float, default=0.65, help="MPS per-process memory fraction cap (up to 0.78)")
    ap.add_argument("--val-pure-dir", type=Path, default=None, help="Hold out every 10th shard from this dir ONLY for apples-to-apples cross-rung val NLL")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--resume", type=Path, default=None, help="Initialize/warm-start weights from existing checkpoint")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    pattern = "*cube_shard_*.npz" if args.arch == "loop_cube" else "*seq_shard_*.npz"
    all_dirs = [args.shard_dir] + list(args.extra_shard_dirs)
    shards = sorted(
        p
        for d in all_dirs
        if d.exists()
        for p in d.rglob(pattern)
        if not p.name.startswith(".tmp_")
    )
    if not shards:
        raise FileNotFoundError(f"No shards matching {pattern} in {all_dirs}. Run scripts/ingest_tess_corpus.py first.")

    # Auto-detect max feature dim across all shards (supports mixing v0.5.1 18/6 & v0.6.0 24/10 shards!)
    import numpy as np
    detected_feat = int(args.target_feat)
    for sp in (shards[0], shards[-1]):
        with np.load(sp, allow_pickle=False) as d0:
            sh = d0["tokens"].shape[3] if args.arch == "loop_cube" else d0["x"].shape[2]
            detected_feat = max(detected_feat, int(sh))

    # Stratified shard-disjoint validation split (apples-to-apples pure v0.6.0 val when --val-pure-dir is set!)
    if args.val_pure_dir is not None and args.val_pure_dir.exists():
        pure_shards = sorted(p for p in args.val_pure_dir.rglob(pattern) if not p.name.startswith(".tmp_"))
        val_shards = [s for i, s in enumerate(pure_shards) if (i + 1) % 20 == 0]  # ~5% pure v0.6.0 (~2,800 cubes!)
        val_set = set(val_shards)
        train_shards = [s for s in shards if s not in val_set]
    elif len(shards) > 1:
        val_shards = [s for i, s in enumerate(shards) if (i + 1) % 10 == 0]
        if not val_shards:
            val_shards = [shards[-1]]
        val_set = set(val_shards)
        train_shards = [s for s in shards if s not in val_set]
    else:
        train_shards, val_shards = shards, []

    tcfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_bf16=not args.no_bf16,
        loop_min=args.loop_min,
        loop_max=args.loop_max,
        eval_every_steps=args.eval_every_steps,
    )

    if args.arch == "loop_cube":
        mcfg = AstroLoopCubeConfig.preset(args.preset, token_features=detected_feat)
        if mcfg.max_loops == 1:
            tcfg.randomize_loops, tcfg.loop_min, tcfg.loop_max = False, 1, 1
            tcfg.step_loss_weight, tcfg.exit_kl_weight = 0.0, 0.0
        model = AstroLoopCube(mcfg)
        train_ds = ShardedCubeDataset(train_shards, core_size=mcfg.core_size, train_cfg=tcfg, is_train=True, target_features=detected_feat)
        val_ds = ShardedCubeDataset(val_shards, core_size=mcfg.core_size, train_cfg=tcfg, is_train=False, target_features=detected_feat) if val_shards else None
    else:
        from snkn.config import SequenceFeatureConfig
        scfg = SequenceFeatureConfig(n_channels=detected_feat)
        mcfg = AstroLoop1DConfig.preset(args.preset, n_channels=detected_feat)
        if mcfg.max_loops == 1:
            tcfg.randomize_loops, tcfg.loop_min, tcfg.loop_max = False, 1, 1
            tcfg.step_loss_weight, tcfg.exit_kl_weight = 0.0, 0.0
        model = AstroLoop1D(mcfg)
        train_ds = ShardedSequenceDataset(train_shards, train_cfg=tcfg, seq_cfg=scfg, is_train=True)
        val_ds = ShardedSequenceDataset(val_shards, train_cfg=tcfg, seq_cfg=scfg, is_train=False) if val_shards else None

    if args.resume is not None and args.resume.exists():
        import torch
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        _warm_start_expand_state_dict(model, ckpt["state_dict"])
        print(f"Initialized model weights from {args.resume}", flush=True)

    print(f"Loaded {len(train_ds)} train samples ({len(train_shards)} shards) and {len(val_ds) if val_ds else 0} val samples (feat={detected_feat}).", flush=True)
    train_loader = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=len(train_ds) >= tcfg.batch_size)
    val_loader = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False) if val_ds else None

    save_path = args.save or (ROOT / "checkpoints" / f"{args.arch}_{args.preset}_v060.pt")
    summary = train_loop_model(
        model, train_loader, val_loader, tcfg, save_path=save_path, device_str=args.device, mps_mem_fraction=args.mps_frac
    )

    out_json = save_path.with_suffix(".summary.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved best checkpoint -> {save_path} (summary -> {out_json})")


if __name__ == "__main__":
    main()
