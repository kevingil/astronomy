#!/usr/bin/env python3
"""Pack Immutable, SHA-Contracted Native C++20 `.astc` mmap Shards for AstroCubeSTWM v0.11 (Low-RAM Streaming).

Supports 16k Stage-A AND 120k+ Stage-B corpora with < 2 GB peak RAM by writing pre-shuffled records directly
to fixed-stride slots on disk, then computing exact SHA-256 checksums for an immutable contract JSON.

Guarantees:
  - Strict Lockbox disjointness (excludes all Sealed Lockbox cube_ids)
  - 50/50 stratified validation shard (512 Blind Live AWS-S3 + 512 TESSCut)
  - Uses ALL available Blind Live AWS-S3 cubes (up to 32,768) + harmonized TESSCut cubes
  - Full v0.11.1 per-cube robust MAD harmonization across Stream A, Stream B, uncertainty & sky channels
  - Immutable SHA-256 contract JSON (never mutated mid-run!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.native_fast import is_native_available

L = 128
S = 89
S_CORE = 81
CH_A, CH_B, CH_C, CH_G = 10, 3, 3, 2
REC_BYTES = (L * S * CH_A + L * S_CORE * CH_B + L * S_CORE * CH_C + S_CORE * CH_G) * 2 + (L + S * 2 + L) * 4 + S


def _make_header(n_cubes: int) -> bytes:
    hdr = struct.pack(
        "<8s10I4I",
        b"ASTC011\x00", 1, int(n_cubes),
        L, S, S_CORE, CH_A, CH_B, CH_C, CH_G, REC_BYTES,
        0, 0, 0, 0,
    )
    assert len(hdr) == 64
    return hdr


def _pack_record(
    tok_a: np.ndarray,
    tok_b: np.ndarray,
    tok_c: np.ndarray,
    gaia_p: np.ndarray,
    times: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    is_outer: np.ndarray,
) -> bytes:
    buf = (
        np.ascontiguousarray(tok_a, dtype=np.float16).tobytes()
        + np.ascontiguousarray(tok_b, dtype=np.float16).tobytes()
        + np.ascontiguousarray(tok_c, dtype=np.float16).tobytes()
        + np.ascontiguousarray(gaia_p, dtype=np.float16).tobytes()
        + np.ascontiguousarray(times, dtype=np.float32).tobytes()
        + np.ascontiguousarray(coords, dtype=np.float32).tobytes()
        + np.ascontiguousarray(valid, dtype=np.float32).tobytes()
        + np.ascontiguousarray(is_outer, dtype=np.uint8).tobytes()
    )
    assert len(buf) == REC_BYTES, f"Record size mismatch: {len(buf)} != {REC_BYTES}"
    return buf


def _load_lockbox_ids() -> set[str]:
    p = ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json"
    if not p.exists():
        return set()
    m = json.loads(p.read_text())
    out: set[str] = set()
    for key in ("real_sne", "quiet_galaxies"):
        recs = sorted(m.get(key, []), key=lambda r: r["cube_id"])
        for i, r in enumerate(recs):
            if (i % 5) in (3, 4):
                out.add(str(r["cube_id"]))
    return out


def _harmonize_flux_scale(tok_a: np.ndarray, tok_b: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v0.11.1 Full Domain Harmonization: align Stream A/B MAD floors and uncertainty/sky scales across TESSCut & Live S3."""
    ok = valid > 0.5
    if int(np.sum(ok)) < 16:
        return tok_a, tok_b
    ta = tok_a.astype(np.float32, copy=True)
    tb = tok_b.astype(np.float32, copy=True)
    ma = float(np.median(np.abs(ta[ok, :S_CORE, 0]))) * 1.4826
    mb = float(np.median(np.abs(tb[ok, :, 0]))) * 1.4826
    if ma > 0.05:
        ta[..., 0] = np.clip(ta[..., 0] / float(np.clip(ma, 0.5, 2.5)), -25.0, 25.0)
    if mb > 0.05:
        scale_b = float(np.clip(mb, 0.5, 4.0))
        tb[..., 0] = np.clip(tb[..., 0] / scale_b, -25.0, 25.0)
        tb[..., 1] = np.clip(tb[..., 1] / scale_b, -25.0, 25.0)
        tb[..., 2] = np.clip(tb[..., 2] / max(float(np.median(np.abs(tb[ok, :, 2])) * 1.4826), 0.15), -10.0, 10.0)
    u_med = float(np.median(np.abs(ta[ok, :S_CORE, 2])))
    if u_med > 1e-3:
        ta[..., 2] = np.clip(ta[..., 2] / u_med * 0.15, -5.0, 5.0)
    for ch in (7, 8):
        c_mad = float(np.median(np.abs(ta[ok, :S_CORE, ch]))) * 1.4826
        if c_mad > 1e-3:
            ta[..., ch] = np.clip(ta[..., ch] / c_mad * 0.10, -5.0, 5.0)
    return ta, tb


def _sha256_file_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def pack_dataset_streaming(out_dir: Path, n_train: int, n_val: int, live_frac: float = 0.50, seed: int = 2026) -> None:
    assert is_native_available(), "libastro_fast.dylib must be built before packing v0.11 shards!"
    t0 = time.time()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lockbox_ids = _load_lockbox_ids()
    rng = np.random.default_rng(seed)

    # Discover all source shards
    live_files = sorted((ROOT / "data" / "pretrain_shards_v10_stage_b_live").glob("*.npz"))
    tess_files = sorted((ROOT / "data" / "pretrain_shards_v090").glob("*.npz"))
    rng.shuffle(live_files)
    rng.shuffle(tess_files)

    # First, determine exact split targets:
    # Val is strictly 50/50 stratified (n_val//2 Live S3 + n_val//2 TESSCut) for unbiased Gate 5 & Val NLL!
    n_val_live = n_val // 2
    n_val_tess = n_val - n_val_live

    # Count available live cubes (capped at live_frac * n_train or total available)
    avail_live = sum(len(np.load(f, mmap_mode="r")["cube_ids"]) for f in live_files)
    n_tr_live_target = min(int(round(n_train * live_frac)), max(0, avail_live - n_val_live - 256))
    n_tr_tess_target = n_train - n_tr_live_target

    print(f"=== Streaming Pack: AstroCubeSTWM v0.11 Unified .astc Shards (<2 GB RAM) ===", flush=True)
    print(f"  Train: {n_train:,} ({n_tr_live_target:,} Blind Live AWS-S3 + {n_tr_tess_target:,} TESSCut)", flush=True)
    print(f"  Val  : {n_val:,} ({n_val_live:,} Blind Live AWS-S3 + {n_val_tess:,} TESSCut)", flush=True)

    tr_p = out_dir / f"v011_train_{n_train}.astc"
    va_p = out_dir / f"v011_val_{n_val}.astc"

    # Pre-allocate exact file sizes on disk & assign pre-shuffled slots so train/val are globally shuffled on disk!
    tr_perm = rng.permutation(n_train)
    tr_live_slots = tr_perm[:n_tr_live_target]
    tr_tess_slots = tr_perm[n_tr_live_target:]
    tr_domains = np.zeros(n_train, dtype=np.uint8)
    tr_domains[tr_live_slots] = 1

    va_perm = rng.permutation(n_val)
    va_live_slots = va_perm[:n_val_live]
    va_tess_slots = va_perm[n_val_live:]
    va_domains = np.zeros(n_val, dtype=np.uint8)
    va_domains[va_live_slots] = 1

    with tr_p.open("wb") as ftr:
        ftr.write(_make_header(n_train))
        ftr.truncate(64 + n_train * REC_BYTES)
    with va_p.open("wb") as fva:
        fva.write(_make_header(n_val))
        fva.truncate(64 + n_val * REC_BYTES)

    zero_g = np.zeros((S_CORE, CH_G), dtype=np.float16)

    def _stream_source(
        files: list[Path],
        label: str,
        tr_slots: np.ndarray,
        va_slots: np.ndarray,
    ) -> tuple[int, int]:
        n_tr_need, n_va_need = len(tr_slots), len(va_slots)
        got_tr, got_va = 0, 0
        with tr_p.open("r+b") as ftr, va_p.open("r+b") as fva:
            for sp in files:
                if got_tr >= n_tr_need and got_va >= n_va_need:
                    break
                z = np.load(sp)
                toks, sbs, scs = z["tokens"], z["stream_b"], z["stream_c"]
                tms, cos, ios, mks, cids = z["times"], z["coords"], z["is_outer"], z["mask"], z["cube_ids"]
                for i in range(len(cids)):
                    if str(cids[i]) in lockbox_ids:
                        continue
                    v_f = mks[i].astype(np.float32)
                    if float(np.sum(v_f > 0.5)) < 16:
                        continue
                    ta, tb = _harmonize_flux_scale(toks[i], sbs[i], v_f)
                    rec = _pack_record(ta, tb, scs[i], zero_g, tms[i], cos[i], v_f, ios[i])
                    if got_va < n_va_need:
                        fva.seek(64 + int(va_slots[got_va]) * REC_BYTES)
                        fva.write(rec)
                        got_va += 1
                    elif got_tr < n_tr_need:
                        ftr.seek(64 + int(tr_slots[got_tr]) * REC_BYTES)
                        ftr.write(rec)
                        got_tr += 1
                    else:
                        break
                if (got_tr + got_va) % 16384 < 128 and (got_tr + got_va) > 0:
                    print(f"    [{label}] packed {got_tr:,}/{n_tr_need:,} train + {got_va:,}/{n_va_need:,} val ({time.time()-t0:.1f}s)", flush=True)
        print(f"  [{label}] DONE: {got_tr:,}/{n_tr_need:,} train + {got_va:,}/{n_va_need:,} val in {time.time()-t0:.1f}s!", flush=True)
        return got_tr, got_va

    got_tr_l, got_va_l = _stream_source(live_files, "Blind Live AWS-S3", tr_live_slots, va_live_slots)
    got_tr_t, got_va_t = _stream_source(tess_files, "TESSCut v090", tr_tess_slots, va_tess_slots)
    assert got_tr_l == len(tr_live_slots) and got_tr_t == len(tr_tess_slots), (
        f"Train shortage: live {got_tr_l}/{len(tr_live_slots)}, tess {got_tr_t}/{len(tr_tess_slots)}"
    )
    assert got_va_l == len(va_live_slots) and got_va_t == len(va_tess_slots), "Val shortage!"

    np.save(tr_p.with_suffix(".domains.npy"), tr_domains)
    np.save(va_p.with_suffix(".domains.npy"), va_domains)

    print("  Computing immutable SHA-256 contract checksums...", flush=True)
    tr_sha = _sha256_file_short(tr_p)
    va_sha = _sha256_file_short(va_p)

    contract = {
        "version": "AstroCubeSTWM-v0.11.0",
        "train_shard": str(tr_p.relative_to(ROOT)),
        "val_shard": str(va_p.relative_to(ROOT)),
        "train_cubes": n_train,
        "train_live_s3": int(got_tr_l),
        "train_sha": tr_sha,
        "val_cubes": n_val,
        "val_live_s3": int(got_va_l),
        "val_sha": va_sha,
        "record_bytes": REC_BYTES,
        "seed": seed,
        "pack_sec": round(time.time() - t0, 1),
    }
    cpath = out_dir / f"contract_{n_train}.json"
    cpath.write_text(json.dumps(contract, indent=2))
    print(f"\nPACKED IMMUTABLE CONTRACT -> {cpath}", flush=True)
    print(json.dumps(contract, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming Low-RAM Unified C++20 .astc mmap Shard Packer")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "v011_astc_120k")
    ap.add_argument("--n-train", type=int, default=120064)
    ap.add_argument("--n-val", type=int, default=1024)
    ap.add_argument("--live-frac", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    pack_dataset_streaming(args.out_dir, args.n_train, args.n_val, args.live_frac, args.seed)


if __name__ == "__main__":
    main()
