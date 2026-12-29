#!/usr/bin/env python3
"""Pretrain AstroCubeST v0.9.0: Pixel-Native 9x9 Multi-Stream (A+B+C) Spatiotemporal World Model.

Official model family: AstroCubeST (base) / AstroCubeST-SNKN (fine-tuned) / AstroCubeST-Stage1 (Full-CCD FCN).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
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

from snkn.experiment_contract import (
    build_experiment_contract,
    resolve_shards_from_contract,
    save_or_verify_contract,
)
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st import AstroCubeSTV09, AstroCubeSTV09Config, count_astrocube_st_parameters
from snkn.models.astro_jepa import make_transient_scale_block_mask


class MultiStreamV09Dataset(Dataset):
    """RAM-efficient float16 multi-stream (A+B+C) sharded dataset with D4 dihedral & sign-flip augmentation."""

    def __init__(self, shard_paths: list[Path], max_cubes: int = 0, is_train: bool = True, seq_len: int = 64):
        self.is_train = is_train
        self.seq_len = seq_len
        chosen: list[tuple[Path, int]] = []
        total = 0
        for p in sorted(shard_paths):
            with np.load(p, allow_pickle=False) as d:
                n = int(d["tokens"].shape[0])
            take = n if max_cubes <= 0 else min(n, max_cubes - total)
            if take <= 0:
                break
            chosen.append((p, take))
            total += take
            if max_cubes > 0 and total >= max_cubes:
                break

        self.tokens = np.empty((total, seq_len, 89, 10), dtype=np.float16)
        self.stream_b = np.zeros((total, seq_len, 81, 3), dtype=np.float16)
        self.stream_c = np.zeros((total, seq_len, 81, 3), dtype=np.float16)
        self.times = np.empty((total, seq_len), dtype=np.float32)
        self.coords = np.empty((total, 89, 2), dtype=np.float16)
        self.is_outer = np.empty((total, 89), dtype=np.bool_)
        self.mask = np.empty((total, seq_len), dtype=np.uint8)

        off = 0
        for p, take in chosen:
            with np.load(p, allow_pickle=False) as d:
                L_src = d["tokens"].shape[1]
                stride = max(1, L_src // seq_len)
                idx_t = np.arange(0, L_src, stride)[:seq_len]
                self.tokens[off : off + take] = d["tokens"][:take, idx_t]
                if "stream_b" in d.files:
                    self.stream_b[off : off + take] = d["stream_b"][:take, idx_t]
                if "stream_c" in d.files:
                    self.stream_c[off : off + take] = d["stream_c"][:take, idx_t]
                self.times[off : off + take] = d["times"][:take, idx_t]
                self.coords[off : off + take] = d["coords"][:take]
                self.is_outer[off : off + take] = d["is_outer"][:take]
                self.mask[off : off + take] = d["mask"][:take, idx_t]
            off += take

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ta = self.tokens[idx].astype(np.float32).copy()
        sb = self.stream_b[idx].astype(np.float32).copy()
        sc = self.stream_c[idx].astype(np.float32).copy()
        tm = self.times[idx].astype(np.float32).copy()
        co = self.coords[idx].astype(np.float32).copy()
        io = self.is_outer[idx].copy()
        mk = self.mask[idx].astype(np.float32).copy()
        L = ta.shape[0]
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx + 9001)

        if self.is_train and rng.random() < 0.5:
            ta[:, :, 0] *= -1.0
            sb[:, :, 0:2] *= -1.0
            sc[:, :, 0] *= -1.0
        if self.is_train and rng.random() < 0.5:
            k_rot = int(rng.integers(1, 4))
            ta[:, :81, :] = np.rot90(ta[:, :81, :].reshape(L, 9, 9, -1), k=k_rot, axes=(1, 2)).reshape(L, 81, -1).copy()
            sb = np.rot90(sb.reshape(L, 9, 9, 3), k=k_rot, axes=(1, 2)).reshape(L, 81, 3).copy()
            sc = np.rot90(sc.reshape(L, 9, 9, 3), k=k_rot, axes=(1, 2)).reshape(L, 81, 3).copy()
            for _ in range(k_rot):
                co = np.stack([-co[:, 1], co[:, 0]], axis=1)
        if self.is_train and rng.random() < 0.25:
            sc.fill(0.0)

        return {
            "tok_a": torch.from_numpy(ta),
            "stream_b": torch.from_numpy(sb),
            "stream_c": torch.from_numpy(sc),
            "times": torch.from_numpy(tm),
            "coords": torch.from_numpy(co),
            "is_outer": torch.from_numpy(io),
            "valid": torch.from_numpy(mk),
        }


def inject_faint_psf_and_rts_batch(
    tok_a: torch.Tensor,
    stream_b: torch.Tensor,
    stream_c: torch.Tensor,
    times: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matched contrastive micro-batch: 50% faint 1.4-6.5 sigma 2D PSFs, 50% 1-px Cosmic-Ray RTS steps."""
    B, L, S, _ = tok_a.shape
    dev = tok_a.device
    ta_o, sb_o, sc_o = tok_a.clone(), stream_b.clone(), stream_c.clone()
    tgt_psf = torch.zeros((B, L, 81), device=dev, dtype=torch.float32)

    half = max(1, B // 2)
    cx = torch.empty((half, 1), device=dev).uniform_(-3.0, 3.0)
    cy = torch.empty((half, 1), device=dev).uniform_(-3.0, 3.0)
    dx = coords[:half, :81, 0] - cx
    dy = coords[:half, :81, 1] - cy
    psf = torch.exp(-0.5 * (dx.pow(2) + dy.pow(2)) / (0.85**2))
    t_min = times[:half].min(dim=1, keepdim=True).values
    t_max = times[:half].max(dim=1, keepdim=True).values
    t0 = t_min + torch.empty((half, 1), device=dev).uniform_(0.10, 0.75) * (t_max - t_min).clamp(min=5.0)
    t_rise = torch.empty((half, 1), device=dev).uniform_(0.6, 6.0)
    t_fade = torch.empty((half, 1), device=dev).uniform_(2.5, 22.0)
    dt_p = (times[:half] - t0).clamp(min=0.0)
    lc = (1.0 - torch.exp(-dt_p / t_rise)) * torch.exp(-dt_p / t_fade)
    lc = lc / lc.max(dim=1, keepdim=True).values.clamp(min=1e-4)
    lc = lc * (valid[:half] > 0.5).float()

    amp_b = torch.empty((half, 1, 1), device=dev).uniform_(1.4, 6.5)
    pulse_b = amp_b * lc.unsqueeze(-1) * psf.unsqueeze(1)
    cpm_att = torch.empty((half, 1, 1), device=dev).uniform_(0.35, 0.85)
    ta_o[:half, :, :81, 0] += pulse_b * cpm_att
    sb_o[:half, :, :, 0] += pulse_b
    sb_o[:half, :, :, 1] += pulse_b
    c_has = (sc_o[:half, :, :, 2] > 0.5).float()
    sc_o[:half, :, :, 0] += pulse_b * c_has
    tgt_psf[:half] = (pulse_b > 0.35 * amp_b).float()

    if B > half:
        # Hard negatives covering ALL 3 top sky false-alarm families (Reflection #44 + RTS):
        #   - 1-pixel Cosmic-Ray RTS step jumps
        #   - Sub-pixel pointing dipoles (+pixel adjacent to -pixel!)
        #   - Inverted negative flux dips (sign-asymmetric calibration!)
        for bi in range(B - half):
            b_i = half + bi
            mode = bi % 3
            if mode == 0:
                # 1-pixel Cosmic-Ray RTS hot-pixel step jump
                ti_s = int(torch.randint(max(2, L // 5), max(4, (4 * L) // 5), (1,)).item())
                px_i = int(torch.randint(0, 81, (1,)).item())
                amp_r = float(torch.empty(1).uniform_(2.5, 25.0).item())
                ta_o[b_i, ti_s:, px_i, 0] += amp_r
                sb_o[b_i, ti_s:, px_i, 0] += amp_r
                sb_o[b_i, ti_s:, px_i, 1] += amp_r
                if float(sc_o[b_i, 0, px_i, 2].item()) > 0.5:
                    sc_o[b_i, ti_s:, px_i, 0] += amp_r
            elif mode == 1:
                # Pointing dipole (+amp at pixel p, -amp at adjacent pixel p+1!)
                ti_s = int(torch.randint(max(2, L // 5), max(4, (4 * L) // 5), (1,)).item())
                row_i = int(torch.randint(1, 8, (1,)).item())
                col_i = int(torch.randint(1, 7, (1,)).item())
                p1 = row_i * 9 + col_i
                p2 = row_i * 9 + (col_i + 1)
                amp_d = float(torch.empty(1).uniform_(2.0, 12.0).item())
                ta_o[b_i, ti_s:, p1, 0] += amp_d
                ta_o[b_i, ti_s:, p2, 0] -= amp_d
                sb_o[b_i, ti_s:, p1, 0] += amp_d
                sb_o[b_i, ti_s:, p2, 0] -= amp_d
            else:
                # Sign-inverted negative 2D PSF dip (enforces positive-vs-negative sign asymmetry!)
                src_i = bi % half
                neg_p = -pulse_b[src_i]
                ta_o[b_i, :, :81, 0] += neg_p * 0.7
                sb_o[b_i, :, :, 0] += neg_p
                sb_o[b_i, :, :, 1] += neg_p
    return ta_o, sb_o, sc_o, tgt_psf


@torch.no_grad()
def evaluate_v09_val(model: AstroCubeSTV09, val_loader: DataLoader, device: torch.device, max_batches: int = 8) -> dict:
    model.eval()
    # Deterministic validation mask seed so Epoch-to-Epoch val_nll & PSF-vs-RTS AUROC are 100% apples-to-apples!
    cpu_rng = torch.get_rng_state()
    torch.manual_seed(4242)
    nll_as, nll_bs, nll_cs = [], [], []
    zs_q, zs_p, z_collect, h_collect = [], [], [], []
    for bi, b in enumerate(val_loader):
        if bi >= max_batches:
            break
        ta, sb, sc = b["tok_a"].to(device), b["stream_b"].to(device), b["stream_c"].to(device)
        tm, co, io, va = b["times"].to(device), b["coords"].to(device), b["is_outer"].to(device), b["valid"].to(device)
        pm = make_transient_scale_block_mask(tm, va, S=ta.shape[2], min_days=3.0, max_days=14.0)
        out = model(ta, sb, sc, tm, co, io, va, pred_mask=pm)
        nll_as.append(float(out.nll_a.item()))
        nll_bs.append(float(out.nll_b.item()))
        nll_cs.append(float(out.nll_c.item()))
        if bi < 2:
            z_collect.append(out.z_ctx[:, ::4, :81, :].reshape(-1, model.z_dim).float().cpu())
            h_collect.append(out.h_fin[:, ::4, :81, :].reshape(-1, model.cfg.d_model).float().cpu())

        ta_c, sb_c, sc_c, _ = inject_faint_psf_and_rts_batch(ta, sb, sc, tm, co, va)
        out_c = model(ta_c, sb_c, sc_c, tm, co, io, va, pred_mask=None)
        vm_c = (va > 0.5).unsqueeze(-1).expand_as(out_c.psf_logits)
        pl_valid = out_c.psf_logits.masked_fill(~vm_c, -30.0)
        half = max(1, ta.shape[0] // 2)
        zs_p.extend(pl_valid[:half].amax(dim=(1, 2)).float().cpu().tolist())
        zs_q.extend(pl_valid[half:].amax(dim=(1, 2)).float().cpu().tolist())
    torch.set_rng_state(cpu_rng)

    def _erank(chunks: list[torch.Tensor]) -> float:
        if not chunks:
            return 0.0
        Z = torch.cat(chunks, dim=0)
        Zc = Z - Z.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(Zc)
        p_sv = (sv.pow(2) / sv.pow(2).sum().clamp(min=1e-9)).clamp(min=1e-12)
        return float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())

    erank_z = _erank(z_collect)
    erank_h = _erank(h_collect)
    pa, na = np.array(zs_p), np.array(zs_q)
    auroc = float(np.mean(pa[:, None] > na[None, :]) + 0.5 * np.mean(pa[:, None] == na[None, :])) if len(pa) and len(na) else 0.5
    return {
        "val_nll_a": round(float(np.mean(nll_as)), 4),
        "val_nll_b": round(float(np.mean(nll_bs)), 4),
        "val_nll_c": round(float(np.mean(nll_cs)), 4),
        "val_faint_psf_vs_rts_auroc": round(auroc, 4),
        "erank": round(erank_h, 1),
        "erank_z": round(erank_z, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain AstroCubeST Pixel-Native Multi-Stream Spatiotemporal World Model")
    ap.add_argument("--version", type=str, default="v0.9.0", help="Strict semver base pretrain version (v0.X.0)")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "pretrain_shards_v090")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "astro_cube_st_v09")
    ap.add_argument("--max-cubes", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--save-every-steps", type=int, default=500, help="Mid-epoch optimizer+model checkpoint interval")
    ap.add_argument("--mps-frac", type=float, default=0.72)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Resume weights, optimizer, & exact pinned contract")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if (args.device == "auto" and torch.backends.mps.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.78))
    use_bf16 = device.type in ("mps", "cuda")

    is_resume = args.resume_ckpt is not None
    contract_path = args.out_dir / "experiment_contract.json"
    if is_resume and contract_path.exists():
        # Pin exact original train/val shards from contract (IMPOSSIBLE for new disk shards to contaminate resume!)
        tr_shards, va_shards = resolve_shards_from_contract(args.data_dir, contract_path)
    else:
        shards = sorted(args.data_dir.glob("*.npz"))
        if not shards:
            raise FileNotFoundError(f"No v0.9.0 multi-stream shards in {args.data_dir}")
        if args.max_cubes > 0:
            # Cap shard list deterministically to match max_cubes BEFORE splitting train/val!
            n_keep = max(2, int(math.ceil(args.max_cubes / 128.0)))
            shards = shards[:n_keep]
        n_val = max(1, min(8, len(shards) // 15))
        tr_shards = shards[:-n_val] if len(shards) > 1 else shards
        va_shards = shards[-n_val:]

    ds_tr = MultiStreamV09Dataset(tr_shards, max_cubes=0, is_train=True, seq_len=args.seq_len)
    ds_va = MultiStreamV09Dataset(va_shards, max_cubes=min(1024, max(32, len(ds_tr) // 10)), is_train=False, seq_len=args.seq_len)

    cfg = AstroCubeSTV09Config(d_model=args.d_model, d_latent=args.d_model // 2, n_heads=args.n_heads, n_layers=args.n_layers)
    start_ep = 1
    opt_state_to_load = None
    step_resume = 0
    best_score = -1e9
    if is_resume:
        assert args.resume_ckpt is not None and args.resume_ckpt.exists(), f"Missing resume checkpoint: {args.resume_ckpt}"
        ck_r = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        cfg = AstroCubeSTV09Config(**ck_r["cfg"])
        model = AstroCubeSTV09(cfg).to(device)
        model.load_state_dict(ck_r["model"], strict=True)
        opt_state_to_load = ck_r.get("optimizer")
        step_resume = int(ck_r.get("step", 0))
        best_score = float(ck_r.get("best_score", -1e9))
        start_ep = int(ck_r.get("epoch", 0)) + (0 if ck_r.get("mid_epoch", False) else 1)
    else:
        model = AstroCubeSTV09(cfg).to(device)

    proposed_contract = build_experiment_contract(
        model_name="AstroCubeST",
        version=args.version,
        kind="pretrain",
        base_version=None,
        model_cfg=cfg.__dict__,
        train_shards=tr_shards,
        val_shards=va_shards,
        n_train_cubes=len(ds_tr),
        n_val_cubes=len(ds_va),
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
    )
    if not args.smoke:
        locked_contract = save_or_verify_contract(args.out_dir, proposed_contract, is_resume=is_resume)
        print(f"[CONTRACT VERIFIED] {locked_contract['model_name']} {locked_contract['version']} | hash={locked_contract['manifest_hash']} | train={locked_contract['n_train_cubes']:,} val={locked_contract['n_val_cubes']:,} | d={cfg.d_model} h={cfg.n_heads} L={cfg.n_layers}", flush=True)
    if is_resume:
        print(f"[AstroCubeST {args.version}] RESUMED from {args.resume_ckpt.name} (opt_restored={opt_state_to_load is not None}) -> Ep {start_ep}/{args.epochs}!", flush=True)
    print(f"[AstroCubeST {args.version}] device={device} | cubes={len(ds_tr):,} train / {len(ds_va):,} val | params={count_astrocube_st_parameters(model)/1e6:.2f}M", flush=True)

    tr_dl = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=len(ds_tr) >= args.batch_size)
    va_dl = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.04, betas=(0.9, 0.95))
    if opt_state_to_load is not None:
        opt.load_state_dict(opt_state_to_load)
    accum = max(1, args.grad_accum)
    steps_per_ep = max(1, (4 if args.smoke else len(tr_dl)) // accum)
    tot_steps = max(1, args.epochs * steps_per_ep)
    warmup = max(1, int(0.08 * tot_steps))
    step = step_resume if step_resume > 0 else (start_ep - 1) * steps_per_ep
    step_start = step
    t0 = time.time()
    last_mem_str = ""
    manifest_hash = str(proposed_contract.get("manifest_hash", ""))

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for bi, b in enumerate(tr_dl):
            if args.smoke and bi >= 4:
                break
            ta, sb, sc = b["tok_a"].to(device), b["stream_b"].to(device), b["stream_c"].to(device)
            tm, co, io, va = b["times"].to(device), b["coords"].to(device), b["is_outer"].to(device), b["valid"].to(device)
            pm = make_transient_scale_block_mask(tm, va, S=ta.shape[2], min_days=3.0, max_days=15.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                do_jepa = (bi % 2 == 0)
                out = model(ta, sb, sc, tm, co, io, va, pred_mask=pm, compute_jepa=do_jepa)
                loss = out.loss + (model.cfg.w_jepa * out.jepa_loss if do_jepa else 0.0)
            if (bi + 1) % accum == 0:
                k_c = min(ta.shape[0], 8)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ta_c, sb_c, sc_c, tgt_c = inject_faint_psf_and_rts_batch(ta[:k_c], sb[:k_c], sc[:k_c], tm[:k_c], co[:k_c], va[:k_c])
                    out_c = model(ta_c, sb_c, sc_c, tm[:k_c], co[:k_c], io[:k_c], va[:k_c], pred_mask=None, compute_jepa=False)
                    bce_c = F.binary_cross_entropy_with_logits(out_c.psf_logits.float(), tgt_c, reduction="none")
                    pw = 1.0 + 14.0 * tgt_c
                    vm_c = (va[:k_c] > 0.5).float().unsqueeze(-1).expand_as(bce_c)
                    l_psf = (bce_c * pw * vm_c).sum() / vm_c.sum().clamp(min=1.0)
                    loss = loss + 0.18 * l_psf
            (loss / float(accum)).backward()

            if ((bi + 1) % accum == 0) or (bi + 1 == len(tr_dl)):
                step += 1
                lr_base = args.lr * (step / warmup) if step <= warmup else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, tot_steps - warmup))))
                # Smooth 50-step AdamW re-warmup when resuming from a checkpoint!
                if step_start > 0 and (step - step_start) <= 50:
                    lr_now = lr_base * ((step - step_start) / 50.0)
                else:
                    lr_now = lr_base
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
                opt.step()
                opt.zero_grad(set_to_none=True)
                model.update_ema(0.994 + 0.005 * min(1.0, step / max(1, tot_steps)))
                if device.type == "mps" and step % 40 == 0:
                    torch.mps.empty_cache()
                # Per-step lightweight JSONL stream + live_progress.json so WebSocket dashboard updates on EVERY step!
                el = time.time() - t0
                sps = max(step - step_start, 1) / max(el, 1e-3)
                eta_m = (tot_steps - step) / max(sps, 1e-6) / 60.0
                rec_step = {
                    "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "manifest_hash": manifest_hash,
                    "ep": ep,
                    "step": step,
                    "tot": tot_steps,
                    "pct": round(100 * step / tot_steps, 2),
                    "sps": round(sps, 3),
                    "eta_min": round(eta_m, 1),
                    "loss": round(float(loss.detach()), 4),
                    "nllA": round(float(out.nll_a), 4),
                    "nllB": round(float(out.nll_b), 4),
                    "nllC": round(float(out.nll_c), 4),
                    "gn": round(gn, 4),
                }
                with (args.out_dir / "step_stream.jsonl").open("a") as sf:
                    sf.write(json.dumps(rec_step) + "\n")
                if step % 10 == 0 or step == 1 or step == 4 or not last_mem_str:
                    last_mem_str = format_memory_status()
                rec_p = {
                    "utc": rec_step["utc"],
                    "status": "training",
                    "model": f"AstroCubeST {args.version}",
                    "n_train_cubes": len(ds_tr),
                    "epoch": ep,
                    "total_epochs": args.epochs,
                    "step": step,
                    "total_steps": tot_steps,
                    "pct": rec_step["pct"],
                    "steps_per_sec": rec_step["sps"],
                    "eta_min": rec_step["eta_min"],
                    "loss": rec_step["loss"],
                    "nll_a": rec_step["nllA"],
                    "nll_b": rec_step["nllB"],
                    "nll_c": rec_step["nllC"],
                    "grad_norm": rec_step["gn"],
                    "mem": last_mem_str,
                }
                tmp_prog = args.out_dir / "live_progress.json.tmp"
                tmp_prog.write_text(json.dumps(rec_p, indent=2))
                tmp_prog.replace(args.out_dir / "live_progress.json")
                if step % 25 == 0 or step == 4:
                    print(f"  [AstroCubeST v0.9 Ep {ep:02d} step {step}/{tot_steps} ({rec_p['pct']}% | {sps:.2f} st/s | ETA {eta_m:.1f}m)] loss={rec_p['loss']:.4f} nllA={rec_p['nll_a']:.3f} nllB={rec_p['nll_b']:.3f} nllC={rec_p['nll_c']:.3f} gn={gn:.3f} | {rec_p['mem']}", flush=True)

                # Mid-epoch full optimizer+model checkpoint every --save-every-steps (restart loses <=15 min, ZERO AdamW shock!)
                if not args.smoke and args.save_every_steps > 0 and step % args.save_every_steps == 0:
                    ck_mid = {
                        "model_name": f"AstroCubeST {args.version}",
                        "cfg": cfg.__dict__,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "epoch": ep,
                        "step": step,
                        "best_score": best_score,
                        "mid_epoch": True,
                    }
                    torch.save(ck_mid, args.out_dir / "astrocube_st_v09_step_latest.pt")

        if device.type == "mps":
            torch.mps.empty_cache()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            vm = evaluate_v09_val(model, va_dl, device, max_batches=2 if args.smoke else 8)
        rec = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "epoch": ep, "step": step, **vm}
        with (args.out_dir / "train_log.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[AstroCubeST {args.version} Ep {ep:02d}/{args.epochs}] nllA={vm['val_nll_a']:.4f} nllB={vm['val_nll_b']:.4f} nllC={vm['val_nll_c']:.4f} | PSF-vs-RTS AUROC={vm['val_faint_psf_vs_rts_auroc']:.4f} | eRank_h={vm['erank']:.1f}/{cfg.d_model}", flush=True)
        ck = {
            "model_name": f"AstroCubeST {args.version}",
            "cfg": cfg.__dict__,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": ep,
            "step": step,
            "best_score": best_score,
            "mid_epoch": False,
            "metrics": rec,
        }
        torch.save(ck, args.out_dir / "astrocube_st_v09_latest.pt")
        sc_ep = -(vm["val_nll_a"] + vm["val_nll_b"] + 0.5 * vm["val_nll_c"])
        if sc_ep > best_score:
            best_score = sc_ep
            ck["best_score"] = best_score
            torch.save(ck, args.out_dir / "astrocube_st_v09_best.pt")


if __name__ == "__main__":
    main()
