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


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Looped Spatiotemporal Differential Transformer.")
    ap.add_argument("--arch", choices=["loop_1d", "loop_cube"], default="loop_1d")
    ap.add_argument("--preset", choices=["small", "base", "large", "max"], default="base")
    ap.add_argument("--shard-dir", type=Path, default=ROOT / "data" / "pretrain_shards_v51")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--loop-min", type=int, default=2)
    ap.add_argument("--loop-max", type=int, default=6)
    ap.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch val & checkpoint interval")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--resume", type=Path, default=None, help="Initialize weights from existing checkpoint")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    pattern = "*cube_shard_*.npz" if args.arch == "loop_cube" else "*seq_shard_*.npz"
    shards = sorted(p for p in args.shard_dir.rglob(pattern) if not p.name.startswith(".tmp_"))
    if not shards:
        raise FileNotFoundError(f"No shards matching {pattern} in {args.shard_dir}. Run scripts/ingest_tess_corpus.py first.")

    # Auto-detect feature dimensions from first shard (supports both v5.0 16-ch/4-feat and v5.1 18-ch/6-feat!)
    import numpy as np
    with np.load(shards[0], allow_pickle=False) as d0:
        if args.arch == "loop_cube":
            detected_feat = int(d0["tokens"].shape[3])
        else:
            detected_feat = int(d0["x"].shape[2])

    # Stratified shard-disjoint validation split (every 10th shard so val spans both superstamps & galaxies!)
    if len(shards) > 1:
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
        model = AstroLoopCube(mcfg)
        train_ds = ShardedCubeDataset(train_shards, core_size=mcfg.core_size, train_cfg=tcfg, is_train=True)
        val_ds = ShardedCubeDataset(val_shards, core_size=mcfg.core_size, train_cfg=tcfg, is_train=False) if val_shards else None
    else:
        mcfg = AstroLoop1DConfig.preset(args.preset, n_channels=detected_feat)
        model = AstroLoop1D(mcfg)
        train_ds = ShardedSequenceDataset(train_shards, train_cfg=tcfg, is_train=True)
        val_ds = ShardedSequenceDataset(val_shards, train_cfg=tcfg, is_train=False) if val_shards else None

    if args.resume is not None and args.resume.exists():
        import torch
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Initialized model weights from {args.resume}", flush=True)

    print(f"Loaded {len(train_ds)} train samples ({len(train_shards)} shards) and {len(val_ds) if val_ds else 0} val samples.")
    train_loader = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=len(train_ds) >= tcfg.batch_size)
    val_loader = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False) if val_ds else None

    save_path = args.save or (ROOT / "checkpoints" / f"{args.arch}_{args.preset}.pt")
    summary = train_loop_model(model, train_loader, val_loader, tcfg, save_path=save_path, device_str=args.device)

    out_json = save_path.with_suffix(".summary.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved best checkpoint -> {save_path} (summary -> {out_json})")


if __name__ == "__main__":
    main()
