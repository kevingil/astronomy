"""Hard, code-enforced Experiment Contract & Resume Verification Gate for AstroCubeST training.

Prevents silent mid-run drift across server restarts or manual resumes:
  1. Pins exact train_shards & val_shards lists + SHA-256 manifest hash (ZERO train/val split shift!).
  2. Pins exact model architecture (d_model, n_heads, n_layers, seq_len), corpus size, & total steps.
  3. Enforces strict semantic versioning:
       - Base pretrains MUST be v0.X.0 (patch == 0)
       - Post-training / fine-tunes MUST be v0.X.Y (Y >= 1) matching their base pretrain major.minor!
  4. Refuses to resume (raises RuntimeError) on ANY contract mismatch unless explicitly overridden by a
     brand-new run directory (never mutating an in-progress run's contract!).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SEMVER_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def validate_model_version(version: str, kind: str, base_version: str | None = None) -> None:
    """Enforce Kevin's versioning contract: pretrains v0.X.0; post-training/fine-tunes v0.X.Y (same base X)."""
    m = SEMVER_RE.match(version)
    if not m:
        raise ValueError(f"Contract violation: version '{version}' must match 'vMAJOR.MINOR.PATCH' (e.g. v0.9.0)")
    maj, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if kind == "pretrain":
        if patch != 0:
            raise ValueError(f"Contract violation: base pretrain version '{version}' MUST have patch=0 (e.g. v{maj}.{minor}.0)")
    elif kind == "finetune":
        if patch == 0:
            raise ValueError(f"Contract violation: fine-tune/post-train version '{version}' MUST have patch >= 1 (e.g. v{maj}.{minor}.1)")
        if base_version is not None:
            mb = SEMVER_RE.match(base_version)
            if not mb:
                raise ValueError(f"Contract violation: invalid base_version '{base_version}'")
            if (int(mb.group(1)), int(mb.group(2))) != (maj, minor):
                raise ValueError(
                    f"Contract violation: fine-tune '{version}' does NOT match base pretrain '{base_version}' "
                    f"(expected v{mb.group(1)}.{mb.group(2)}.Y)"
                )
    else:
        raise ValueError(f"Unknown run kind '{kind}' (expected 'pretrain' or 'finetune')")


def compute_shard_manifest_hash(train_shards: list[str], val_shards: list[str]) -> str:
    payload = json.dumps({"train": train_shards, "val": val_shards}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_experiment_contract(
    *,
    model_name: str,
    version: str,
    kind: str,
    base_version: str | None,
    model_cfg: dict[str, Any],
    train_shards: list[Path],
    val_shards: list[Path],
    n_train_cubes: int,
    n_val_cubes: int,
    seq_len: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
) -> dict[str, Any]:
    validate_model_version(version, kind=kind, base_version=base_version)
    tr_names = [p.name for p in train_shards]
    va_names = [p.name for p in val_shards]
    overlap = set(tr_names) & set(va_names)
    if overlap:
        raise RuntimeError(f"Contract violation: train/val shard overlap detected ({len(overlap)} files, e.g. {sorted(overlap)[:3]})!")
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_name,
        "version": version,
        "kind": kind,
        "base_version": base_version,
        "model_cfg": model_cfg,
        "seq_len": int(seq_len),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "eff_batch": int(batch_size * grad_accum),
        "lr": float(lr),
        "n_train_cubes": int(n_train_cubes),
        "n_val_cubes": int(n_val_cubes),
        "n_train_shards": len(tr_names),
        "n_val_shards": len(va_names),
        "train_shards": tr_names,
        "val_shards": va_names,
        "manifest_hash": compute_shard_manifest_hash(tr_names, va_names),
    }


def save_or_verify_contract(out_dir: Path, proposed: dict[str, Any], is_resume: bool) -> dict[str, Any]:
    """Save immutable contract on fresh run, or strictly verify zero drift on resume."""
    c_path = out_dir / "experiment_contract.json"
    if not is_resume:
        if c_path.exists():
            existing = json.loads(c_path.read_text())
            if existing.get("manifest_hash") != proposed.get("manifest_hash") or existing.get("version") != proposed.get("version"):
                raise RuntimeError(
                    f"Contract violation: {c_path} already exists for {existing.get('version')} "
                    f"(hash={existing.get('manifest_hash')}, n_train={existing.get('n_train_cubes')}). "
                    f"Use a new --out-dir for a new run, or pass --resume-ckpt to resume the exact same contract!"
                )
        c_path.write_text(json.dumps(proposed, indent=2))
        return proposed

    if not c_path.exists():
        raise RuntimeError(f"Contract violation: --resume-ckpt requested but {c_path} is missing! Refusing unverified resume.")

    locked = json.loads(c_path.read_text())
    mismatches: list[str] = []
    for k in ("model_name", "version", "seq_len", "epochs", "eff_batch", "n_train_cubes", "n_val_cubes", "manifest_hash"):
        if locked.get(k) != proposed.get(k):
            mismatches.append(f"  - {k}: locked={locked.get(k)!r} vs proposed={proposed.get(k)!r}")
    for ck in ("d_model", "d_latent", "n_heads", "n_layers", "use_diff_attn"):
        if locked.get("model_cfg", {}).get(ck) != proposed.get("model_cfg", {}).get(ck):
            mismatches.append(
                f"  - model_cfg.{ck}: locked={locked.get('model_cfg', {}).get(ck)!r} vs proposed={proposed.get('model_cfg', {}).get(ck)!r}"
            )
    if mismatches:
        raise RuntimeError(
            "EXPERIMENT CONTRACT VIOLATION ON RESUME — REFUSING TO START!\n"
            + "\n".join(mismatches)
            + "\nFix CLI args to match locked experiment_contract.json, or start a clean new run in a new --out-dir."
        )
    return locked


def resolve_shards_from_contract(data_dir: Path, contract_path: Path) -> tuple[list[Path], list[Path]]:
    """Load exact pinned train_shards & val_shards from an existing experiment_contract.json."""
    locked = json.loads(contract_path.read_text())
    tr = [data_dir / name for name in locked["train_shards"]]
    va = [data_dir / name for name in locked["val_shards"]]
    missing = [p.name for p in tr + va if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Contract shards missing in {data_dir}: {missing[:5]} ({len(missing)} total)")
    return tr, va
