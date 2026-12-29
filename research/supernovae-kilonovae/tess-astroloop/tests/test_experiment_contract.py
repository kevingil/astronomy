"""Unit tests for hard Experiment Contract & Resume Verification Gate (`snkn/experiment_contract.py`)."""

from __future__ import annotations

from pathlib import Path
import pytest

from snkn.experiment_contract import (
    build_experiment_contract,
    resolve_shards_from_contract,
    save_or_verify_contract,
    validate_model_version,
)


def test_version_contract_enforcement() -> None:
    validate_model_version("v0.9.0", kind="pretrain")
    validate_model_version("v0.9.1", kind="finetune", base_version="v0.9.0")
    with pytest.raises(ValueError, match="patch=0"):
        validate_model_version("v0.9.1", kind="pretrain")
    with pytest.raises(ValueError, match="patch >= 1"):
        validate_model_version("v0.9.0", kind="finetune", base_version="v0.9.0")
    with pytest.raises(ValueError, match="does NOT match base pretrain"):
        validate_model_version("v0.7.3", kind="finetune", base_version="v0.6.0")


def test_resume_blocks_dataset_and_arch_drift(tmp_path: Path) -> None:
    tr = [tmp_path / f"shard_{i:04d}.npz" for i in range(8)]
    va = [tmp_path / f"shard_{i:04d}.npz" for i in range(8, 10)]
    for p in tr + va:
        p.write_bytes(b"ok")

    base_cfg = {"d_model": 192, "d_latent": 96, "n_heads": 6, "n_layers": 6, "use_diff_attn": True}
    c0 = build_experiment_contract(
        model_name="AstroCubeST",
        version="v0.9.0",
        kind="pretrain",
        base_version=None,
        model_cfg=base_cfg,
        train_shards=tr,
        val_shards=va,
        n_train_cubes=80000,
        n_val_cubes=1024,
        seq_len=64,
        epochs=6,
        batch_size=16,
        grad_accum=2,
        lr=3.5e-4,
    )
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    save_or_verify_contract(out_dir, c0, is_resume=False)

    # Exact resume passes!
    save_or_verify_contract(out_dir, c0, is_resume=True)
    r_tr, r_va = resolve_shards_from_contract(tmp_path, out_dir / "experiment_contract.json")
    assert len(r_tr) == 8 and len(r_va) == 2

    # 80k -> 120k shard drift on resume MUST FAIL!
    tr_120 = tr + [tmp_path / "shard_0010.npz"]
    c_drift = build_experiment_contract(
        model_name="AstroCubeST",
        version="v0.9.0",
        kind="pretrain",
        base_version=None,
        model_cfg=base_cfg,
        train_shards=tr_120,
        val_shards=va,
        n_train_cubes=120000,
        n_val_cubes=1024,
        seq_len=64,
        epochs=6,
        batch_size=16,
        grad_accum=2,
        lr=3.5e-4,
    )
    with pytest.raises(RuntimeError, match="CONTRACT VIOLATION ON RESUME"):
        save_or_verify_contract(out_dir, c_drift, is_resume=True)

    # Silent d_model shrink on resume MUST FAIL!
    c_shrink = dict(c0)
    c_shrink["model_cfg"] = {**base_cfg, "d_model": 128}
    with pytest.raises(RuntimeError, match="model_cfg.d_model"):
        save_or_verify_contract(out_dir, c_shrink, is_resume=True)
