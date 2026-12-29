"""High-throughput training engine for AstroLoop1D and AstroLoopCube on Apple M5 Max (MPS) & CUDA.

Implements:
  - Masked Heteroscedastic Gaussian NLL loss
  - Ouro multi-step intermediate supervision across loop depths + uniform-prior KL exit-gate regularization
  - Huginn randomized loop-depth sampling & Truncated BPTT
  - Cosine schedule with linear warmup, AdamW, gradient clipping, EMA weights, bfloat16 autocast
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import AstroLoop1DConfig, AstroLoopCubeConfig, TrainConfig
from .memory import check_memory_guard, configure_mps_memory_cap, format_memory_status, get_memory_stats
from .models import AstroLoop1D, AstroLoopCube


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def masked_gaussian_nll(
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample masked heteroscedastic Gaussian NLL: shape (B,)."""
    # Compute in float32 for precision under bf16 autocast
    mu_f = mu.float()
    ls_f = log_sigma.float()
    tgt_f = target.float()
    inv_var = torch.exp(-2.0 * ls_f)
    nll = 0.5 * ((tgt_f - mu_f).pow(2) * inv_var + 2.0 * ls_f)  # same shape as mu

    # Broadcast mask (and optional environmental weight) if target has trailing channel dim
    m = mask.float()
    if weight is not None:
        m = m * weight.float()
    while m.ndim < nll.ndim:
        m = m.unsqueeze(-1)
    m = m.expand_as(nll)

    B = nll.shape[0]
    nll_flat = (nll * m).reshape(B, -1).sum(dim=1)
    den_flat = m.reshape(B, -1).sum(dim=1).clamp(min=1.0)
    return nll_flat / den_flat


def ouro_looped_loss(
    mu_steps: list[torch.Tensor],
    log_sigma_steps: list[torch.Tensor],
    exit_probs: torch.Tensor,
    target: torch.Tensor,
    pred_mask: torch.Tensor,
    step_loss_weight: float = 0.35,
    exit_kl_weight: float = 0.05,
    loss_weight: torch.Tensor | None = None,
    step_loss_mode: str = "uniform",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Ouro multi-step objective across loop depths k = 1..K.

    step_loss_mode='uniform': Original Ouro Stage I (equal intermediate supervision + uniform exit KL).
    step_loss_mode='ramp': Final-step dominant + quadratic depth ramp (w_k ~ k^2), letting early loops
      build latent representations and later loops specialize in iterative residual refinement!
    """
    K = len(mu_steps)
    step_nlls = torch.stack(
        [masked_gaussian_nll(mu_steps[k], log_sigma_steps[k], target, pred_mask, weight=loss_weight) for k in range(K)],
        dim=1,
    )  # (B, K)

    p = exit_probs.float().clamp(min=1e-6)
    p = p / p.sum(dim=1, keepdim=True)

    if step_loss_mode == "ramp":
        # Final-step primary loss + gentle quadratic ramp on earlier steps (no Loop-1 short-circuit penalty!)
        w_k = torch.linspace(1.0, float(K), K, device=step_nlls.device).pow(2)
        w_k = w_k / w_k.sum()
        ramp_nll = (step_nlls * w_k.unsqueeze(0)).sum(dim=1).mean()
        final_nll = step_nlls[:, -1].mean()
        kl_uniform = torch.zeros((), device=step_nlls.device)
        total = final_nll + step_loss_weight * ramp_nll
    else:
        # 1. Exit-weighted expected NLL
        weighted_nll = (p * step_nlls).sum(dim=1).mean()
        # 2. Uniform intermediate supervision (forces every loop depth to stay calibrated)
        mean_step_nll = step_nlls.mean()
        # 3. KL(p || Uniform(K)) prevents early-exit collapse (Ouro Stage I)
        if K > 1:
            kl_uniform = (p * (torch.log(p) + math.log(K))).sum(dim=1).mean()
        else:
            kl_uniform = torch.zeros((), device=step_nlls.device)
        total = weighted_nll + step_loss_weight * mean_step_nll + exit_kl_weight * kl_uniform

    metrics = {
        "loss": float(total.detach().item()),
        "nll_first": float(step_nlls[:, 0].mean().detach().item()),
        "nll_last": float(step_nlls[:, -1].mean().detach().item()),
        "nll_gain": float((step_nlls[:, 0] - step_nlls[:, -1]).mean().detach().item()),
        "kl_exit": float(kl_uniform.detach().item()),
    }
    return total, metrics


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name or "lambda" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def _cosine_lr(step: int, total_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return lr * (step + 1) / max(warmup_steps, 1)
    prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, pm in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)


def train_loop_model(
    model: AstroLoop1D | AstroLoopCube,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    train_cfg: TrainConfig,
    save_path: Path | None = None,
    device_str: str = "auto",
    mps_mem_fraction: float = 0.65,
) -> dict[str, Any]:
    """Train AstroLoop1D or AstroLoopCube with Ouro multi-step loss and Huginn depth randomization."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = select_device(device_str)
    if device.type == "mps":
        # Cap Metal wired memory pool (default 65% on 64 GB M5 Max -> ~41 GB max, leaving headroom for OS & CPU sweep!)
        configure_mps_memory_cap(min(max(float(mps_mem_fraction), 0.25), 0.78))
    is_cube = isinstance(model, AstroLoopCube)
    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()

    optimizer = _build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    total_steps = max(len(train_loader) * train_cfg.epochs, 1)
    warmup_steps = int(total_steps * train_cfg.warmup_frac)
    rng = np.random.default_rng(train_cfg.seed)

    use_autocast = train_cfg.use_bf16 and device.type in ("mps", "cuda")
    autocast_dtype = torch.bfloat16

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    global_step = 0
    t_start = time.time()

    print(
        f"Training {model.__class__.__name__} ({model.count_parameters():,} params) on {device} "
        f"[bf16={use_autocast}, epochs={train_cfg.epochs}, batches/ep={len(train_loader)}] | {format_memory_status()}",
        flush=True,
    )

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        ep_metrics = {"loss": 0.0, "nll_first": 0.0, "nll_last": 0.0, "nll_gain": 0.0, "kl_exit": 0.0}
        n_batches = 0
        t_ep = time.time()

        for batch in train_loader:
            lr_now = _cosine_lr(global_step, total_steps, train_cfg.lr, train_cfg.min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Huginn-style randomized loop depth sampling per batch
            if train_cfg.randomize_loops:
                n_loops = int(rng.integers(train_cfg.loop_min, train_cfg.loop_max + 1))
            else:
                n_loops = model.cfg.default_loops

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
                if is_cube:
                    out = model(
                        tok_in=batch["tok_in"].to(device),
                        times=batch["times"].to(device),
                        coords=batch["coords"].to(device),
                        is_outer=batch["is_outer"].to(device),
                        valid=batch["valid"].to(device),
                        pred_mask=batch["pred_mask"].to(device),
                        n_loops=n_loops,
                        return_all_steps=True,
                    )
                    target = batch["target_flux"].to(device)
                    pmask = batch["pred_mask"].to(device)
                else:
                    out = model(
                        x_in=batch["x_in"].to(device),
                        times=batch["times"].to(device),
                        valid=batch["valid"].to(device),
                        pred_mask=batch["pred_mask"].to(device),
                        n_loops=n_loops,
                        return_all_steps=True,
                    )
                    target = batch["target"].to(device)
                    pmask = batch["pred_mask"].to(device)

                lw = batch["loss_weight"].to(device) if "loss_weight" in batch else None
                loss, m = ouro_looped_loss(
                    out.mu_steps,
                    out.log_sigma_steps,
                    out.exit_probs,
                    target,
                    pmask,
                    step_loss_weight=train_cfg.step_loss_weight,
                    exit_kl_weight=train_cfg.exit_kl_weight,
                    loss_weight=lw,
                    step_loss_mode=train_cfg.step_loss_mode,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            _update_ema(ema_model, model, decay=train_cfg.ema_decay)

            for k in ep_metrics:
                ep_metrics[k] += m[k]
            n_batches += 1
            global_step += 1

            # Periodic Metal cache hygiene + OS OOM safety guard every 40 steps
            if device.type == "mps" and global_step % 40 == 0:
                torch.mps.empty_cache()
                check_memory_guard(min_avail_gb=9.0, hard_abort_gb=5.5, tag=f"train_step_{global_step}")

            # Optional mid-epoch validation & checkpointing for huge 50k runs
            if (
                train_cfg.eval_every_steps > 0
                and global_step % train_cfg.eval_every_steps == 0
                and save_path is not None
            ):
                mid_val = (
                    evaluate_validation_loss(ema_model, val_loader, device, use_autocast=use_autocast)
                    if (val_loader is not None and len(val_loader) > 0)
                    else {}
                )
                mid_score = mid_val["nll_last"] if mid_val else (ep_metrics["nll_last"] / max(n_batches, 1))
                if mid_score < best_val:
                    best_val = mid_score
                    save_checkpoint(
                        ema_model,
                        save_path,
                        extra={"epoch": epoch, "global_step": global_step, "best_val_nll": best_val, "history": history},
                    )
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.with_suffix(".progress.json").write_text(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "best_val_nll": best_val,
                            "mid_val": {k: round(v, 5) for k, v in mid_val.items()},
                            "train_running_nll": round(ep_metrics["nll_last"] / max(n_batches, 1), 5),
                            "elapsed_sec": round(time.time() - t_start, 1),
                        },
                        indent=2,
                    )
                )
                if device.type == "mps":
                    torch.mps.empty_cache()
                model.train()
                print(
                    f"    [step {global_step}/{total_steps} | ep {epoch}] train_nll={ep_metrics['nll_last']/n_batches:.4f}"
                    + (f" | val_nll={mid_val['nll_last']:.4f} (gain={mid_val['nll_gain']:+.4f})" if mid_val else ""),
                    flush=True,
                )

        for k in ep_metrics:
            ep_metrics[k] /= max(n_batches, 1)

        # Validation pass using EMA model at default_loops
        val_info: dict[str, float] = {}
        if val_loader is not None and len(val_loader) > 0:
            val_info = evaluate_validation_loss(ema_model, val_loader, device, use_autocast=use_autocast)
            score_cmp = val_info["nll_last"]
        else:
            score_cmp = ep_metrics["nll_last"]

        rec = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "train": {k: round(v, 5) for k, v in ep_metrics.items()},
            "val": {k: round(v, 5) for k, v in val_info.items()},
            "sec": round(time.time() - t_ep, 2),
        }
        history.append(rec)

        if device.type == "mps":
            torch.mps.empty_cache()
        mem_now = check_memory_guard(min_avail_gb=9.0, hard_abort_gb=5.5, tag=f"epoch_{epoch}")
        rec["mem"] = mem_now

        if save_path is not None and score_cmp < best_val:
            best_val = score_cmp
            save_checkpoint(ema_model, save_path, extra={"epoch": epoch, "best_val_nll": best_val, "history": history})
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.with_suffix(".progress.json").write_text(
                json.dumps({"epoch": epoch, "best_val_nll": best_val, "latest": rec, "mem": mem_now}, indent=2)
            )

        if epoch == 1 or epoch % max(1, train_cfg.epochs // 10) == 0 or epoch == train_cfg.epochs:
            val_str = f" | val_nll={val_info['nll_last']:.4f} (loop_gain={val_info['nll_gain']:+.4f})" if val_info else ""
            print(
                f"  Epoch {epoch:03d}/{train_cfg.epochs} | train_loss={ep_metrics['loss']:.4f} "
                f"nll_1={ep_metrics['nll_first']:.4f} -> nll_K={ep_metrics['nll_last']:.4f}{val_str} "
                f"({rec['sec']:.1f}s) | {format_memory_status(mem_now)}",
                flush=True,
            )

    # Restore best EMA weights if saved
    if save_path is not None and not save_path.exists():
        save_checkpoint(ema_model, save_path, extra={"epoch": train_cfg.epochs, "best_val_nll": best_val, "history": history})

    return {
        "best_val_nll": best_val,
        "elapsed_sec": round(time.time() - t_start, 2),
        "n_params": model.count_parameters(),
        "device": str(device),
        "history": history,
    }


@torch.no_grad()
def evaluate_validation_loss(
    model: AstroLoop1D | AstroLoopCube,
    val_loader: DataLoader,
    device: torch.device,
    n_loops: int | None = None,
    use_autocast: bool = False,
) -> dict[str, float]:
    model.eval()
    is_cube = isinstance(model, AstroLoopCube)
    totals = {"nll_first": 0.0, "nll_last": 0.0, "nll_gain": 0.0}
    n_b = 0
    for batch in val_loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            if is_cube:
                out = model(
                    tok_in=batch["tok_in"].to(device),
                    times=batch["times"].to(device),
                    coords=batch["coords"].to(device),
                    is_outer=batch["is_outer"].to(device),
                    valid=batch["valid"].to(device),
                    pred_mask=batch["pred_mask"].to(device),
                    n_loops=n_loops,
                    return_all_steps=True,
                )
                target = batch["target_flux"].to(device)
                pmask = batch["pred_mask"].to(device)
            else:
                out = model(
                    x_in=batch["x_in"].to(device),
                    times=batch["times"].to(device),
                    valid=batch["valid"].to(device),
                    pred_mask=batch["pred_mask"].to(device),
                    n_loops=n_loops,
                    return_all_steps=True,
                )
                target = batch["target"].to(device)
                pmask = batch["pred_mask"].to(device)
            _, m = ouro_looped_loss(out.mu_steps, out.log_sigma_steps, out.exit_probs, target, pmask)
        for k in totals:
            totals[k] += m[k]
        n_b += 1
    return {k: v / max(n_b, 1) for k, v in totals.items()}


def save_checkpoint(model: AstroLoop1D | AstroLoopCube, path: Path, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = "loop_cube" if isinstance(model, AstroLoopCube) else "loop_1d"
    payload = {
        "kind": kind,
        "cfg": dataclasses.asdict(model.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    if isinstance(model, AstroLoop1D):
        payload["n_target_channels"] = model.n_target_channels
    torch.save(payload, path)


def load_checkpoint(path: Path, device_str: str = "auto") -> AstroLoop1D | AstroLoopCube:
    device = select_device(device_str)
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d["kind"] == "loop_cube":
        cfg = AstroLoopCubeConfig(**d["cfg"])
        model: AstroLoop1D | AstroLoopCube = AstroLoopCube(cfg)
    else:
        cfg = AstroLoop1DConfig(**d["cfg"])
        model = AstroLoop1D(cfg, n_target_channels=int(d.get("n_target_channels", 5)))
    model.load_state_dict(d["state_dict"])
    return model.to(device).eval()
