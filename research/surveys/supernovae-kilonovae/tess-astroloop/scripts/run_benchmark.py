#!/usr/bin/env python3
"""Evaluate a trained AstroLoop1D or AstroLoopCube checkpoint on Benchmark v2 (including loop-depth scaling!)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.detect import AstroLoop1DDetector, AstroLoopCubeDetector
from snkn.models import AstroLoopCube
from snkn.train import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate AstroLoop checkpoint on Dev-Bench v2 or Lockbox-Bench v2.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, default=ROOT / "data" / "benchmark_v2")
    ap.add_argument("--split", choices=["dev", "lockbox"], default="dev")
    ap.add_argument("--loops", type=str, default="2,4,6", help="Comma-separated test-time loop counts to sweep")
    ap.add_argument("--lin-weight", type=float, default=0.45, help="Linear comp-star ridge blend for AstroLoop1D")
    ap.add_argument("--save-json", type=Path, default=None, help="Optional path to save evaluation JSON")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint, device_str=args.device)
    trials = build_benchmark_v2_trials(
        manifest_path=args.bench_dir / "benchmark_v2_manifest.json",
        cube_cache_dir=args.bench_dir / "cubes",
        split=args.split,
    )
    print(f"Loaded {len(trials)} Benchmark v2 ({args.split}) trials.", flush=True)

    loop_counts = [int(x.strip()) for x in args.loops.split(",") if x.strip()]
    results = []
    for k in loop_counts:
        if isinstance(model, AstroLoopCube):
            det = AstroLoopCubeDetector(model, fast_loops=k, deep_loops=k)
        else:
            det = AstroLoop1DDetector(model, fast_loops=k, deep_loops=k, lin_weight=args.lin_weight)
        det.version = f"loops_{k}"
        res = evaluate_detector(det, trials)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(results, indent=2))
        print(f"Saved results -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
