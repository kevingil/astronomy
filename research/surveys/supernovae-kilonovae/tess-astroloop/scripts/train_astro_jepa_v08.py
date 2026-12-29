#!/usr/bin/env python3
"""Pretrain AstroJEPA v0.8.0: V-JEPA 2.1 + V-JEPA 2-AC Telemetry World Model + LeJEPA SIGReg.

Trains directly on existing v0.6.0/v0.5.1 TESS 3D pixel-cube shards (up to 106k+ cubes) with:
  1. V-JEPA 2.1 Dense + Multi-Depth Latent Prediction (mid + final encoder layers)
  2. V-JEPA 2-AC Telemetry-as-Actions Predictor (AdaLN-Zero conditioned on TESS camera telemetry)
  3. LeJEPA Dual-Scale SIGReg (global batch + within-cube temporal Epps-Pulley Gaussianity)
  4. Transient-Scale Contiguous Block Masking (3-15 day spatiotemporal holes)
  5. Optional Sign-Asymmetric (+flux vs -flux) Contrastive Tail Calibration on injected PSF transients
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_jepa import (
    AstroJEPA,
    AstroJEPAConfig,
    count_parameters,
    make_transient_scale_block_mask,
)


def discover_cube_shards(roots: list[Path]) -> list[Path]:
    shards: list[Path] = []
    for r in roots:
        if r.exists():
            shards.extend(sorted(r.rglob("*cube*.npz")))
    return shards


class AstroJEPACubeDataset(Dataset):
    """RAM-efficient float16 sharded cube dataset for AstroJEPA v0.8 pretraining."""

    def __init__(self, shard_paths: list[Path], max_cubes: int = 0, is_train: bool = True, core_size: int = 9):
        self.is_train = is_train
        self.core_size = core_size
        counts: list[int] = []
        chosen: list[tuple[Path, int]] = []
        L_dim, S_dim, F_dim = 64, 89, 10
        total = 0
        for p in sorted(shard_paths):
            with np.load(p, allow_pickle=False) as d:
                sh = d["tokens"].shape
                n = int(sh[0])
                L_dim, S_dim = int(sh[1]), int(sh[2])
                F_dim = max(F_dim, int(sh[3]))
            take = n if max_cubes <= 0 else min(n, max_cubes - total)
            if take <= 0:
                break
            chosen.append((p, take))
            counts.append(take)
            total += take
            if max_cubes > 0 and total >= max_cubes:
                break

        self.tokens = np.zeros((total, L_dim, S_dim, F_dim), dtype=np.float16)
        self.times = np.empty((total, L_dim), dtype=np.float32)
        self.coords = np.empty((total, S_dim, 2), dtype=np.float16)
        self.is_outer = np.empty((total, S_dim), dtype=np.bool_)
        self.mask = np.empty((total, L_dim), dtype=np.uint8)
        off = 0
        for p, take in chosen:
            with np.load(p, allow_pickle=False) as d:
                arr = d["tokens"][:take]
                self.tokens[off : off + take, :, :, : arr.shape[3]] = arr
                self.times[off : off + take] = d["times"][:take]
                self.coords[off : off + take] = d["coords"][:take]
                self.is_outer[off : off + take] = d["is_outer"][:take]
                self.mask[off : off + take] = d["mask"][:take]
            off += take
        self.token_features = F_dim

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tok = self.tokens[idx].astype(np.float32).copy()
        times = self.times[idx].astype(np.float32).copy()
        coords = self.coords[idx].astype(np.float32).copy()
        is_outer = self.is_outer[idx].copy()
        valid = self.mask[idx].astype(np.float32).copy()
        L, S, _ = tok.shape
        cs = self.core_size
        s_core = cs * cs

        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx + 2026)
        # Strict sign-flip augmentation on signed flux residual (ch 0)
        if self.is_train and rng.random() < 0.5:
            tok[:, :, 0] *= -1.0
        # 4-way 90-degree spatial rotation augmentation on the 9x9 core
        if self.is_train and rng.random() < 0.5:
            k_rot = int(rng.integers(1, 4))
            core = tok[:, :s_core, :].reshape(L, cs, cs, -1)
            tok[:, :s_core, :] = np.rot90(core, k=k_rot, axes=(1, 2)).reshape(L, s_core, -1)
            for _ in range(k_rot):
                coords = np.stack([-coords[:, 1], coords[:, 0]], axis=1)

        return {
            "tok_full": torch.from_numpy(tok),
            "times": torch.from_numpy(times),
            "coords": torch.from_numpy(coords),
            "is_outer": torch.from_numpy(is_outer),
            "valid": torch.from_numpy(valid),
        }


def inject_synthetic_psf_batch(
    tok_full: torch.Tensor,
    times: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    n_core: int = 81,
    amp_min: float = 3.5,
    amp_max: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inject realistic positive 2D Gaussian PSF transient light curves into a cloned batch (for tail calibration)."""
    B, L, S, _ = tok_full.shape
    dev = tok_full.device
    out = tok_full.clone()
    # Random PSF center inside inner 7x7 of the 9x9 core
    cx = torch.empty((B, 1), device=dev).uniform_(-3.0, 3.0)
    cy = torch.empty((B, 1), device=dev).uniform_(-3.0, 3.0)
    dx = coords[:, :n_core, 0] - cx
    dy = coords[:, :n_core, 1] - cy
    psf = torch.exp(-0.5 * (dx.pow(2) + dy.pow(2)) / (0.85**2))  # (B, n_core)

    # Fast-rise exponential-decay transient (SN / KN timescales 2-14 d)
    t_min = times.min(dim=1, keepdim=True).values
    t_max = times.max(dim=1, keepdim=True).values
    t0 = t_min + torch.empty((B, 1), device=dev).uniform_(0.15, 0.70) * (t_max - t_min).clamp(min=5.0)
    t_rise = torch.empty((B, 1), device=dev).uniform_(0.5, 4.0)
    t_fade = torch.empty((B, 1), device=dev).uniform_(2.0, 14.0)
    dt_p = (times - t0).clamp(min=0.0)
    lc = (1.0 - torch.exp(-dt_p / t_rise)) * torch.exp(-dt_p / t_fade)
    lc = lc / lc.max(dim=1, keepdim=True).values.clamp(min=1e-4)
    lc = lc * (valid > 0.5).float()
    amp = torch.empty((B, 1, 1), device=dev).uniform_(amp_min, amp_max)
    pulse = amp * lc.unsqueeze(-1) * psf.unsqueeze(1)  # (B, L, n_core)
    out[:, :, :n_core, 0] = out[:, :, :n_core, 0] + pulse
    return out, (pulse > 0.35 * amp).float()


@torch.no_grad()
def evaluate_zero_shot_auroc(model: AstroJEPA, val_loader: DataLoader, device: torch.device, max_batches: int = 8) -> dict:
    """Measure zero-shot latent surprise separation (quiet vs injected PSF transient) via sign-asymmetric delta_E."""
    model.eval()
    quiet_scores, inj_scores = [], []
    val_losses = []
    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        tok = batch["tok_full"].to(device)
        times = batch["times"].to(device)
        coords = batch["coords"].to(device)
        is_outer = batch["is_outer"].to(device)
        valid = batch["valid"].to(device)
        pm = make_transient_scale_block_mask(times, valid, S=tok.shape[2], min_days=3.0, max_days=14.0)
        out = model(tok, times, coords, is_outer, valid, pm)
        val_losses.append(float(out.loss.item()))

        q_asym = model.compute_sign_asymmetric_energy(tok, times, coords, is_outer, valid)
        q_de = q_asym["delta_energy"].reshape(tok.shape[0], -1).max(dim=1).values
        quiet_scores.extend(q_de.cpu().tolist())

        tok_inj, _ = inject_synthetic_psf_batch(tok, times, coords, valid, amp_min=4.0, amp_max=8.0)
        i_asym = model.compute_sign_asymmetric_energy(tok_inj, times, coords, is_outer, valid)
        i_de = i_asym["delta_energy"].reshape(tok.shape[0], -1).max(dim=1).values
        inj_scores.extend(i_de.cpu().tolist())

    # Simple Mann-Whitney AUROC without external deps
    q_arr = np.asarray(quiet_scores, dtype=np.float64)
    i_arr = np.asarray(inj_scores, dtype=np.float64)
    auroc = float(np.mean(i_arr[:, None] > q_arr[None, :]) + 0.5 * np.mean(i_arr[:, None] == q_arr[None, :]))
    return {
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "zs_auroc": round(auroc, 4),
        "quiet_de_med": round(float(np.median(q_arr)), 4),
        "inj_de_med": round(float(np.median(i_arr)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain AstroJEPA v0.8.0 (V-JEPA 2.1 + LeJEPA SIGReg + Telemetry Actions)")
    ap.add_argument("--data-dirs", nargs="+", default=["data/pretrain_shards_v060", "data/pretrain_shards_v51"])
    ap.add_argument("--out-dir", type=str, default="runs/astro_jepa_v08")
    ap.add_argument("--max-cubes", type=int, default=50000, help="0 = all shards (~106k cubes)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation micro-steps (keeps MPS RAM <10 GB)")
    ap.add_argument("--mps-frac", type=float, default=0.58, help="Strict MPS memory cap fraction")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--d-latent", type=int, default=128)
    ap.add_argument("--d-pred", type=int, default=160)
    ap.add_argument("--n-enc-layers", type=int, default=6)
    ap.add_argument("--n-pred-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--no-ema", action="store_true", help="Pure single-encoder LeJEPA mode (ablation)")
    ap.add_argument("--asym-weight", type=float, default=0.10, help="Sign-asymmetric tail calibration loss weight")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (4 train steps)")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.65))
    use_bf16 = device.type in ("mps", "cuda")

    shard_roots = [ROOT / d for d in args.data_dirs]
    shards = discover_cube_shards(shard_roots)
    if not shards:
        raise FileNotFoundError(f"No *cube*.npz shards found under {shard_roots}")

    n_val_shards = max(1, min(12, len(shards) // 20))
    val_shards = shards[-n_val_shards:]
    train_shards = shards[:-n_val_shards] if len(shards) > 1 else shards

    print(f"[AstroJEPA v0.8] Loading shards (train={len(train_shards)}, val={len(val_shards)}, max_cubes={args.max_cubes})...", flush=True)
    ds_train = AstroJEPACubeDataset(train_shards, max_cubes=args.max_cubes, is_train=True)
    ds_val = AstroJEPACubeDataset(val_shards, max_cubes=min(2048, max(32, args.max_cubes // 10 if args.max_cubes else 2048)), is_train=False)

    cfg = AstroJEPAConfig(
        token_features=ds_train.token_features,
        action_dim=max(1, min(6, ds_train.token_features - 4)),
        d_model=args.d_model,
        d_latent=args.d_latent,
        d_pred=args.d_pred,
        n_heads=args.n_heads,
        n_enc_layers=args.n_enc_layers,
        n_pred_layers=args.n_pred_layers,
        pred_heads=4,
        use_ema_target=not args.no_ema,
    )
    model = AstroJEPA(cfg).to(device)
    n_params = count_parameters(model)
    print(f"[AstroJEPA v0.8] device={device} | cubes={len(ds_train):,} train / {len(ds_val):,} val | params={n_params/1e6:.2f}M | EMA={cfg.use_ema_target}", flush=True)

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=len(ds_train) >= args.batch_size)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    accum = max(1, int(args.grad_accum))
    total_steps = max(1, (args.epochs * (4 if args.smoke else len(train_loader))) // accum)
    warmup = max(1, int(0.08 * total_steps))
    step = 0
    best_auroc = -1.0
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_pm, ep_pv, ep_sg, ep_st, ep_asym = [], [], [], [], [], []
        for bi, batch in enumerate(train_loader):
            if args.smoke and bi >= 4:
                break

            tok = batch["tok_full"].to(device)
            times = batch["times"].to(device)
            coords = batch["coords"].to(device)
            is_outer = batch["is_outer"].to(device)
            valid = batch["valid"].to(device)
            pm = make_transient_scale_block_mask(times, valid, S=tok.shape[2], min_days=3.0, max_days=15.0)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(tok, times, coords, is_outer, valid, pm)
                loss = out.loss

            # Periodic sign-asymmetric contrastive tail calibration (on micro-slice to keep MPS RAM low!)
            asym_val = 0.0
            if args.asym_weight > 0 and ((bi + 1) % (4 * accum) == 0):
                k_a = min(tok.shape[0], 8)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    tok_a = tok[:k_a]
                    t_a, c_a, o_a, v_a = times[:k_a], coords[:k_a], is_outer[:k_a], valid[:k_a]
                    tok_inj, pulse_mask = inject_synthetic_psf_batch(tok_a, t_a, c_a, v_a)
                    # Pool pulse_mask (B, L, 81) onto the 3x3x2 PSF-tubelet grid (B, L/2, 9)
                    emb = model.context_encoder.embed
                    L_p = tok_a.shape[1] // emb.t_stride
                    gp = emb.core_size // emb.patch_size
                    pm_p = pulse_mask[:, : L_p * emb.t_stride].reshape(k_a, L_p, emb.t_stride, gp, emb.patch_size, gp, emb.patch_size).amax(dim=(2, 4, 6)).reshape(k_a, L_p, gp * gp)
                    asym_q = model.compute_sign_asymmetric_energy(tok_a, t_a, c_a, o_a, v_a)
                    asym_p = model.compute_sign_asymmetric_energy(tok_inj, t_a, c_a, o_a, v_a)
                    q_pen = asym_q["delta_energy"].float().pow(2).mean()
                    p_peak = (asym_p["delta_energy"].float() * pm_p).sum(dim=(1, 2)) / pm_p.sum(dim=(1, 2)).clamp(min=1.0)
                    p_margin = F.softplus(0.5 - p_peak).mean()
                    l_asym = q_pen + p_margin
                    loss = loss + args.asym_weight * l_asym
                asym_val = float(l_asym.detach().item())

            (loss / float(accum)).backward()

            if ((bi + 1) % accum == 0) or (bi + 1 == len(train_loader)):
                step += 1
                if step <= warmup:
                    lr_now = args.lr * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema_m = 0.994 + 0.005 * min(1.0, step / max(1, total_steps))
                model.update_ema(momentum=ema_m)
                if step % 25 == 0 or step == 5:
                    elapsed = time.time() - t_start
                    sps = step / max(elapsed, 1e-3)
                    eta_min = (total_steps - step) / max(sps, 1e-6) / 60.0
                    prog_rec = {
                        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "status": "training",
                        "epoch": ep,
                        "total_epochs": args.epochs,
                        "step": step,
                        "total_steps": total_steps,
                        "pct": round(100.0 * step / max(total_steps, 1), 1),
                        "n_train_cubes": len(ds_train),
                        "n_params_m": round(n_params / 1e6, 2),
                        "steps_per_sec": round(sps, 2),
                        "eta_min": round(eta_min, 1),
                        "loss": round(float(loss.detach()), 4),
                        "pred_masked": round(float(out.pred_loss_masked), 4),
                        "pred_visible": round(float(out.pred_loss_visible), 4),
                        "sigreg_global": round(float(out.sigreg_global), 4),
                        "sigreg_temporal": round(float(out.sigreg_temporal), 4),
                        "lr": round(lr_now, 6),
                        "mem": format_memory_status(),
                    }
                    (out_dir / "live_progress.json").write_text(json.dumps(prog_rec, indent=2))
                    print(
                        f"  [Ep {ep:02d} step {step}/{total_steps} ({prog_rec['pct']}% | ETA {eta_min:.1f}m | {sps:.2f} st/s)] "
                        f"loss={prog_rec['loss']:.4f} mask={prog_rec['pred_masked']:.4f} sigG={prog_rec['sigreg_global']:.4f} | {prog_rec['mem']}",
                        flush=True,
                    )
                    if step % 100 == 0 or step == 5:
                        import subprocess
                        subprocess.run([sys.executable, str(ROOT / "scripts" / "render_training_dashboard.py")], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            ep_loss.append(float(loss.detach().item()))
            ep_pm.append(float(out.pred_loss_masked.item()))
            ep_pv.append(float(out.pred_loss_visible.item()))
            ep_sg.append(float(out.sigreg_global.item()))
            ep_st.append(float(out.sigreg_temporal.item()))
            if asym_val > 0:
                ep_asym.append(asym_val)

        if device.type == "mps":
            torch.mps.empty_cache()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            val_metrics = evaluate_zero_shot_auroc(model, val_loader, device, max_batches=2 if args.smoke else 12)
        if device.type == "mps":
            torch.mps.empty_cache()
        rec = {
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "epoch": ep,
            "step": step,
            "elapsed_s": round(time.time() - t_start, 1),
            "train_loss": round(float(np.mean(ep_loss)), 5),
            "pred_masked": round(float(np.mean(ep_pm)), 5),
            "pred_visible": round(float(np.mean(ep_pv)), 5),
            "sigreg_global": round(float(np.mean(ep_sg)), 5),
            "sigreg_temporal": round(float(np.mean(ep_st)), 5),
            "asym_loss": round(float(np.mean(ep_asym)), 5) if ep_asym else 0.0,
            **val_metrics,
        }
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={rec['train_loss']:.4f} (mask={rec['pred_masked']:.4f}, vis={rec['pred_visible']:.4f}, "
            f"sigG={rec['sigreg_global']:.4f}, sigT={rec['sigreg_temporal']:.4f}) | val={rec['val_loss']:.4f} | "
            f"ZS-AUROC={rec['zs_auroc']:.4f} (dE quiet={rec['quiet_de_med']:.4f} vs inj={rec['inj_de_med']:.4f})",
            flush=True,
        )

        ckpt = {"cfg": cfg.__dict__, "model": model.state_dict(), "epoch": ep, "metrics": rec}
        torch.save(ckpt, out_dir / "astro_jepa_v08_latest.pt")
        if rec["zs_auroc"] >= best_auroc:
            best_auroc = rec["zs_auroc"]
            torch.save(ckpt, out_dir / "astro_jepa_v08_best.pt")

    print(f"[AstroJEPA v0.8] Finished -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
