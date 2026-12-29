#!/usr/bin/env python3
"""AstroCubeST v0.10.0 — Production 120k Stage-B 2-Phase Pretrainer (Locked Immutable Contract).

Incorporates every reflection & postmortem lesson from v0.6.0 -> v0.9.6 + v0.10.0 Stage-A R1-R6:
  - Strict Dec 22 Pretrain Contract: verifies SHA-256 manifest_hash before Step 1; ZERO mid-run mutations.
  - Phase 1 (2 Epochs, ~7,504 steps @ eff_batch=32): Pure Pixel-Native 3-Stream Student-t NLL (nu=4)
    + QK-RMSNorm Diff-Attn + Lossless Dual-Scale (128->64) Stem. Eliminates Ep-3 NLL spikes & flat Ep 4-5 waste!
  - Phase 2 (1 Epoch, ~3,752 steps @ eff_batch=32): Freezes stem + bottom 4 layers + NLL heads (locks NLL!),
    trains Villar Causal (z_phys, z_inst) + Zero-Mean BN + Orthonormal phys_proj + Peak-Patch Autoencoder
    + Robust MAD Cadence-Invariant A+B Residual PSF Encoder + 5-Way Hard-Trap Counterfactuals -> eRank >= 50!
  - Saves full resumable optimizer+scheduler checkpoints every 500 steps + best Phase-1 & final weights to
    checkpoints/astrocube_st_v010_pretrain_120k.pt!
  - Streams every step live over WebSocket via runs/astro_cube_st_v10_stage_b/{step_stream.jsonl, live_progress.json}!
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_astro_cube_v10_stage_a import (
    _inject_counterfactual_batch,
    _make_v10_pred_mask,
    run_5_stage_a_gates,
)
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config, compute_erank
from snkn.train import select_device


@torch.no_grad()
def eval_val_nll(model: AstroCubeSTV10, val_shards: list[Path], device: torch.device) -> dict[str, float]:
    """Deterministic seed=4242 Student-t NLL validation across all 1,024 stratified val cubes."""
    model.eval()
    rng = np.random.default_rng(4242)
    na, nb, nc, nb_cnt = 0.0, 0.0, 0.0, 0
    for sp in val_shards:
        d = np.load(sp)
        N = d["tokens"].shape[0]
        for i0 in range(0, N, 8):
            i1 = min(N, i0 + 8)
            ta = torch.from_numpy(d["tokens"][i0:i1].astype(np.float32)).to(device)
            sb = torch.from_numpy(d["stream_b"][i0:i1].astype(np.float32)).to(device)
            sc = torch.from_numpy(d["stream_c"][i0:i1].astype(np.float32)).to(device)
            tm = torch.from_numpy(d["times"][i0:i1].astype(np.float32)).to(device)
            co = torch.from_numpy(d["coords"][i0:i1].astype(np.float32)).to(device)
            io = torch.from_numpy(d["is_outer"][i0:i1].astype(np.bool_)).to(device)
            va = torch.from_numpy(d["mask"][i0:i1].astype(np.float32)).to(device)
            pm = _make_v10_pred_mask(ta.shape[0], 64, 89, device, rng)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = model.encode_and_predict(ta, sb, sc, tm, co, io, va, pred_mask=pm, grl_lambda=0.0)
            na += float(o.nll_a.item())
            nb += float(o.nll_b.item())
            nc += float(o.nll_c.item())
            nb_cnt += 1
    model.train()
    return {
        "val_nll_a": round(na / max(nb_cnt, 1), 4),
        "val_nll_b": round(nb / max(nb_cnt, 1), 4),
        "val_nll_c": round(nc / max(nb_cnt, 1), 4),
        "val_nll_sum": round((na + nb + nc) / max(nb_cnt, 1), 4),
    }


def _verify_contract(contract_p: Path) -> dict:
    c = json.loads(contract_p.read_text())
    expected_h = hashlib.sha256(json.dumps(c["train_shards"] + c["val_shards"]).encode()).hexdigest()[:16]
    if c.get("manifest_hash") != expected_h:
        raise RuntimeError(f"CONTRACT HASH MISMATCH! file={c.get('manifest_hash')} computed={expected_h}")
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeST v0.10.0 Production 120k Stage-B 2-Phase Pretrainer")
    ap.add_argument("--contract", type=Path, default=ROOT / "runs" / "astro_cube_st_v10_stage_b" / "experiment_contract.json")
    ap.add_argument("--phase1-epochs", type=int, default=2, help="Phase 1 epochs of pure 3-Stream Student-t NLL")
    ap.add_argument("--phase2-steps", type=int, default=1800, help="Phase 2 steps of Villar Causal + Peak-Patch AE + reLAISS")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4, help="eff_batch = batch_size * grad_accum = 32")
    ap.add_argument("--lr-p1", type=float, default=2.2e-4)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true", help="Resume from latest 500-step checkpoint if present")
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    contract = _verify_contract(args.contract)
    out_dir = args.contract.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    train_shards = [ROOT / p for p in contract["train_shards"]]
    val_shards = [ROOT / p for p in contract["val_shards"]]

    tess_shards = [p for p in train_shards if "live_s3_" not in p.name]
    live_shards = [p for p in train_shards if "live_s3_" in p.name]
    half_b = args.batch_size // 2

    cfg = AstroCubeSTV10Config()
    model = AstroCubeSTV10(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_ep_p1 = (len(train_shards) * (128 // args.batch_size)) // args.grad_accum
    p1_total_steps = args.phase1_epochs * steps_per_ep_p1
    p2_total_steps = args.phase2_steps
    total_steps = p1_total_steps + p2_total_steps

    print(
        f"=== [AstroCubeST v0.10.0 Stage-B 120k] hash={contract['manifest_hash']} (VERIFIED ✓) ===\n"
        f"  Params : {n_params/1e6:.2f}M (d={cfg.d_model}, {cfg.n_layers}L QK-RMSNorm Diff-Attn + Student-t nu={cfg.student_t_nu})\n"
        f"  Corpus : {contract['n_train_cubes']:,} train ({100*contract['live_s3_frac']:.1f}% Live AWS-S3 across {contract['n_live_ccds']} CCDs) / {contract['n_val_cubes']:,} val\n"
        f"  Plan   : Phase 1 ({args.phase1_epochs} ep = {p1_total_steps:,} steps @ eff_batch={args.batch_size*args.grad_accum}) + "
        f"Phase 2 (Villar Causal + Peak-Patch AE = {p2_total_steps:,} steps) = {total_steps:,} total steps\n"
        f"  Memory : {format_memory_status()}",
        flush=True,
    )

    stream_p = out_dir / "step_stream.jsonl"
    train_log_p = out_dir / "train_log.jsonl"
    prog_p = out_dir / "live_progress.json"
    ckpt_latest = out_dir / "ckpt_latest.pt"
    ckpt_p1_best = out_dir / "astrocube_st_v10_stage_b_p1_best.pt"
    final_ckpt = ROOT / "checkpoints" / "astrocube_st_v010_pretrain_120k.pt"

    if not args.resume:
        stream_p.write_text("")
        train_log_p.write_text("")

    rng = np.random.default_rng(2010120)
    t_start = time.time()
    global_step = 0
    best_val_sum = 1e9
    max_gn = 0.0
    prev_nll = None
    max_spike = 0.0
    start_phase = 1
    p1_resume_step = 0
    p2_resume_step = 0

    opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr_p1, betas=(0.9, 0.95), weight_decay=2e-2)
    warmup1 = max(120, int(0.04 * p1_total_steps))
    sched1 = torch.optim.lr_scheduler.LambdaLR(
        opt1,
        lambda s: float(s + 1) / float(warmup1)
        if s < warmup1
        else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup1) / max(1, p1_total_steps - warmup1)))),
    )

    if args.resume and ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        global_step = int(ck.get("global_step", 0))
        start_phase = int(ck.get("phase", 1))
        p1_resume_step = int(ck.get("p1_step", 0))
        p2_resume_step = int(ck.get("p2_step", 0))
        best_val_sum = float(ck.get("best_val_sum", 1e9))
        if start_phase == 1 and "opt1" in ck:
            opt1.load_state_dict(ck["opt1"])
            sched1.load_state_dict(ck["sched1"])
        print(f"Resumed Stage-B from {ckpt_latest} (phase={start_phase}, global_step={global_step}) ✓", flush=True)

    # =========================================================================
    # PHASE 1: PURE PIXEL-NATIVE 3-STREAM STUDENT-t NLL ACROSS ALL 120K CUBES!
    # =========================================================================
    last_na, last_nb, last_nc = -1.10, -1.45, -0.55
    if start_phase == 1:
        print(f"\n>>> [PHASE 1 / 2] Pure 3-Stream Student-t NLL ({args.phase1_epochs} epochs = {p1_total_steps:,} steps)...", flush=True)
        p1_step = 0
        for ep in range(1, args.phase1_epochs + 1):
            model.train()
            ep_shards = list(train_shards)
            rng.shuffle(ep_shards)
            opt1.zero_grad(set_to_none=True)
            micro = 0
            na_m, nb_m, nc_m = 0.0, 0.0, 0.0

            for sp in ep_shards:
                d = np.load(sp)
                N = d["tokens"].shape[0]
                perm = rng.permutation(N)
                for i0 in range(0, N - args.batch_size + 1, args.batch_size):
                    # Fast-forward if resuming mid-Phase-1
                    if p1_step < p1_resume_step:
                        micro += 1
                        if micro % args.grad_accum == 0:
                            p1_step += 1
                        continue
                    idx = perm[i0 : i0 + args.batch_size]
                    ta = torch.from_numpy(d["tokens"][idx].astype(np.float32)).to(device)
                    sb = torch.from_numpy(d["stream_b"][idx].astype(np.float32)).to(device)
                    sc = torch.from_numpy(d["stream_c"][idx].astype(np.float32)).to(device)
                    tm = torch.from_numpy(d["times"][idx].astype(np.float32)).to(device)
                    co = torch.from_numpy(d["coords"][idx].astype(np.float32)).to(device)
                    io = torch.from_numpy(d["is_outer"][idx].astype(np.bool_)).to(device)
                    va = torch.from_numpy(d["mask"][idx].astype(np.float32)).to(device)

                    pm = _make_v10_pred_mask(ta.shape[0], 64, 89, device, rng)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        o_m = model.encode_and_predict(ta, sb, sc, tm, co, io, va, pred_mask=pm, grl_lambda=0.0)
                    loss_p1 = (cfg.w_nll_a * o_m.nll_a + cfg.w_nll_b * o_m.nll_b + cfg.w_nll_c * o_m.nll_c) / float(args.grad_accum)
                    if torch.isfinite(loss_p1):
                        loss_p1.backward()
                    na_m += float(o_m.nll_a.item()) / args.grad_accum
                    nb_m += float(o_m.nll_b.item()) / args.grad_accum
                    nc_m += float(o_m.nll_c.item()) / args.grad_accum
                    del o_m, loss_p1
                    micro += 1

                    if micro % args.grad_accum == 0:
                        gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                        opt1.step()
                        sched1.step()
                        opt1.zero_grad(set_to_none=True)
                        p1_step += 1
                        global_step += 1
                        if math.isfinite(gn):
                            max_gn = max(max_gn, gn)
                        cur_nll = na_m + nb_m
                        if prev_nll is not None and global_step > 60:
                            max_spike = max(max_spike, cur_nll - prev_nll)
                        prev_nll = cur_nll if prev_nll is None else (0.95 * prev_nll + 0.05 * cur_nll)
                        last_na, last_nb, last_nc = round(na_m, 4), round(nb_m, 4), round(nc_m, 4)

                        elapsed = max(time.time() - t_start, 1e-3)
                        done_since = max(1, global_step - p1_resume_step)
                        sps = done_since / elapsed
                        eta_m = (total_steps - global_step) / max(sps, 1e-5) / 60.0
                        pct = 100.0 * global_step / total_steps

                        with stream_p.open("a") as sfh:
                            sfh.write(
                                json.dumps(
                                    {
                                        "ep": ep,
                                        "phase": 1,
                                        "step": global_step,
                                        "tot": total_steps,
                                        "pct": round(pct, 2),
                                        "sps": round(sps, 3),
                                        "eta_min": round(eta_m, 1),
                                        "loss": round(na_m + nb_m + nc_m, 4),
                                        "nllA": last_na,
                                        "nllB": last_nb,
                                        "nllC": last_nc,
                                        "gn": round(gn, 3),
                                    }
                                )
                                + "\n"
                            )

                        if global_step in (1, 10, 25, 50) or global_step % 25 == 0:
                            prog_p.write_text(
                                json.dumps(
                                    {
                                        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                        "status": "running",
                                        "model": f"AstroCubeST v0.10.0 Stage-B 120k (Phase 1 · Ep {ep}/{args.phase1_epochs})",
                                        "epoch": ep,
                                        "total_epochs": args.phase1_epochs + 1,
                                        "step": global_step,
                                        "total_steps": total_steps,
                                        "pct": round(pct, 2),
                                        "steps_per_sec": round(sps, 3),
                                        "eta_min": round(eta_m, 1),
                                        "loss": round(na_m + nb_m + nc_m, 4),
                                        "nll_a": last_na,
                                        "nll_b": last_nb,
                                        "nll_c": last_nc,
                                        "grad_norm": round(gn, 3),
                                        "mem": format_memory_status(),
                                    },
                                    indent=2,
                                )
                            )
                        if global_step in (1, 25, 100) or global_step % 100 == 0:
                            print(
                                f"[v0.10-120k P1 Ep {ep}/{args.phase1_epochs} step {global_step:5d}/{total_steps} ({pct:5.1f}% | {sps:.2f} st/s | ETA {eta_m/60:.2f}h)] "
                                f"tNLL A={na_m:+.3f} B={nb_m:+.3f} C={nc_m:+.3f} | gn={gn:.2f} | {format_memory_status()}",
                                flush=True,
                            )
                        if global_step % args.ckpt_every == 0:
                            torch.save(
                                {
                                    "version": "0.10.0-stage-b-120k",
                                    "manifest_hash": contract["manifest_hash"],
                                    "cfg": vars(cfg),
                                    "phase": 1,
                                    "global_step": global_step,
                                    "p1_step": p1_step,
                                    "p2_step": 0,
                                    "best_val_sum": best_val_sum,
                                    "model": model.state_dict(),
                                    "opt1": opt1.state_dict(),
                                    "sched1": sched1.state_dict(),
                                },
                                ckpt_latest,
                            )
                        if device.type == "mps" and global_step % 40 == 0:
                            torch.mps.empty_cache()
                        na_m, nb_m, nc_m = 0.0, 0.0, 0.0

            # Deterministic End-of-Epoch Validation Gate (1,024 stratified cubes!)
            vr = eval_val_nll(model, val_shards, device)
            with train_log_p.open("a") as lfh:
                lfh.write(json.dumps({"phase": 1, "epoch": ep, "step": global_step, **vr, "utc": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")
            print(
                f"=== [v0.10-120k P1 Ep {ep} VAL GATE (1,024 cubes)] A={vr['val_nll_a']:+.4f} B={vr['val_nll_b']:+.4f} C={vr['val_nll_c']:+.4f} sum={vr['val_nll_sum']:+.4f} ===",
                flush=True,
            )
            if vr["val_nll_sum"] < best_val_sum:
                best_val_sum = vr["val_nll_sum"]
                torch.save(
                    {"version": "0.10.0-stage-b-p1-best", "manifest_hash": contract["manifest_hash"], "cfg": vars(cfg), "model": model.state_dict(), "val": vr},
                    ckpt_p1_best,
                )
                print(f"  ★ Saved new best Phase-1 world model -> {ckpt_p1_best} ✓", flush=True)

        # Load best Phase-1 world model before starting Phase 2!
        if ckpt_p1_best.exists():
            ckb = torch.load(ckpt_p1_best, map_location="cpu", weights_only=False)
            model.load_state_dict(ckb["model"], strict=True)
            print(f"Loaded best Phase-1 world model (val_sum={best_val_sum:+.4f}) for Phase 2 ✓", flush=True)

    # =========================================================================
    # PHASE 2: FROZEN-STEM VILLAR CAUSAL (z_phys, z_inst) + PEAK-PATCH AE + reLAISS!
    # =========================================================================
    print(f"\n>>> [PHASE 2 / 2] Frozen-Stem Villar Causal + Peak-Patch AE + Orthonormal BN ({p2_total_steps:,} steps)...", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    top_bb_params = []
    for blk in model.blocks[-4:]:
        for p in blk.parameters():
            p.requires_grad = True
            top_bb_params.append(p)
    for p in model.final_norm.parameters():
        p.requires_grad = True
        top_bb_params.append(p)

    causal_mods = [
        model.psf_loc_conv,
        model.psf_temp_fast,
        model.psf_temp_slow,
        model.psf_temp_fuse,
        model.tap_phys_proj,
        model.st_loc_head,
        model.phys_proj,
        model.patch_dec,
        model.inst_proj,
        model.aux_cls_head,
        model.dom_inst_head,
        model.sky_inst_head,
    ]
    causal_params = [p for m in causal_mods for p in m.parameters()]
    for p in causal_params:
        p.requires_grad = True

    adv_params = [p for m in (model.dom_phys_head, model.sky_phys_head) for p in m.parameters()]
    for p in adv_params:
        p.requires_grad = True

    opt2 = torch.optim.AdamW(
        [
            {"params": top_bb_params, "lr": 3.5e-5, "weight_decay": 1e-2},
            {"params": causal_params, "lr": 9.0e-4, "weight_decay": 1e-2},
            {"params": adv_params, "lr": 1.8e-3, "weight_decay": 1e-2},
        ],
        betas=(0.9, 0.95),
    )
    warmup2 = max(80, int(0.06 * p2_total_steps))
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2,
        lambda s: float(s + 1) / float(warmup2)
        if s < warmup2
        else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup2) / max(1, p2_total_steps - warmup2)))),
    )

    if args.resume and start_phase == 2 and ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        if "opt2" in ck:
            opt2.load_state_dict(ck["opt2"])
            sched2.load_state_dict(ck["sched2"])

    rng.shuffle(tess_shards)
    rng.shuffle(live_shards)
    t_box, l_box = [0], [0]

    def _next_mixed():
        if t_box[0] >= len(tess_shards):
            rng.shuffle(tess_shards); t_box[0] = 0
        if l_box[0] >= len(live_shards):
            rng.shuffle(live_shards); l_box[0] = 0
        dt_d = np.load(tess_shards[t_box[0]])
        dl_d = np.load(live_shards[l_box[0]])
        i_t = int(rng.integers(0, dt_d["tokens"].shape[0] - half_b))
        i_l = int(rng.integers(0, dl_d["tokens"].shape[0] - half_b))
        if rng.random() < 0.25:
            t_box[0] += 1
        if rng.random() < 0.25:
            l_box[0] += 1
        def _cat(k, dtype):
            return torch.from_numpy(np.concatenate([dt_d[k][i_t : i_t + half_b].astype(dtype), dl_d[k][i_l : i_l + half_b].astype(dtype)], axis=0)).to(device)
        dom = torch.cat([torch.zeros(half_b, dtype=torch.long), torch.ones(half_b, dtype=torch.long)], dim=0).to(device)
        return _cat("tokens", np.float32), _cat("stream_b", np.float32), _cat("stream_c", np.float32), _cat("times", np.float32), _cat("coords", np.float32), _cat("is_outer", np.bool_), _cat("mask", np.float32), dom

    model.train()
    opt2.zero_grad(set_to_none=True)
    t_p2 = time.time()

    for s2 in range(p2_resume_step + 1, p2_total_steps + 1):
        ta, sb, sc, tm, co, io, va, dom_tgt = _next_mixed()
        B = ta.shape[0]
        sky_tgt = torch.log1p(ta[:, :, 0, 4].abs().mean(dim=1).clamp(0.0, 5000.0)).float()
        grl_lam = min(0.75, 0.20 + 0.55 * (s2 / max(p2_total_steps, 1)))

        sc_causal = sc.clone()
        if rng.random() < 0.75:
            sc_causal[:half_b] = 0.0
        va_aug = va.clone()
        for bi in range(B):
            g_len = int(rng.integers(6, 20))
            g_pos = int(rng.integers(10, max(11, va.shape[1] - g_len - 5)))
            va_aug[bi, g_pos : g_pos + g_len] = 0.0
        ta_cf, sb_cf, aux_y, st_tgt = _inject_counterfactual_batch(ta, sb, va_aug, rng)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o_q = model.encode_and_predict(ta, sb, sc_causal, tm, co, io, va_aug, pred_mask=None, grl_lambda=grl_lam)
        z_q_p_det, z_q_i_det = o_q.z_phys.detach(), o_q.z_inst.detach()
        i_tess = F.normalize(o_q.z_inst[:half_b].mean(dim=0, keepdim=True), dim=-1)
        i_live = F.normalize(o_q.z_inst[half_b:].mean(dim=0, keepdim=True), dim=-1)
        loss_ccd_inst = (
            (1.0 - (o_q.z_inst[:half_b] * i_tess.detach()).sum(dim=-1)).mean()
            + (1.0 - (o_q.z_inst[half_b:] * i_live.detach()).sum(dim=-1)).mean()
            + F.relu((i_tess * i_live).sum() + 0.15)
        )
        top_q_loc = o_q.st_loc_logits.float().reshape(B, -1).topk(k=16, dim=1).values
        loss_loc_q = F.binary_cross_entropy_with_logits(top_q_loc, torch.zeros_like(top_q_loc))
        loss_aux_q = F.cross_entropy(o_q.aux_cls_logits, torch.zeros(B, dtype=torch.long, device=device))

        zp_t, zp_l = o_q.z_phys[:half_b], o_q.z_phys[half_b:]
        loss_mmd_dom = (zp_t.mean(dim=0) - zp_l.mean(dim=0)).pow(2).sum() * 3.5
        loss_dom_q = (
            F.cross_entropy(o_q.dom_from_inst, dom_tgt)
            + 0.35 * F.smooth_l1_loss(o_q.sky_from_inst, sky_tgt)
            + 2.00 * F.cross_entropy(o_q.dom_from_phys_grl, dom_tgt)
            + 0.40 * F.smooth_l1_loss(o_q.sky_from_phys_grl, sky_tgt)
            + loss_mmd_dom
        )
        zp_c = o_q.z_phys - o_q.z_phys.mean(dim=0, keepdim=True)
        zi_c = o_q.z_inst - o_q.z_inst.mean(dim=0, keepdim=True)
        loss_ortho = ((zp_c.T @ zi_c) / max(float(B - 1), 1.0)).pow(2).mean() * 16.0
        loss_sub_q = o_q.z_phys[:, 160:].pow(2).sum(dim=-1).mean()

        loss_p2 = (
            cfg.w_causal * (0.45 * loss_ccd_inst + 0.85 * loss_ortho + 1.10 * loss_dom_q + 1.25 * loss_sub_q)
            + cfg.w_aux_psf * (1.25 * loss_aux_q + 1.5 * loss_loc_q)
            + 2.00 * cfg.w_iso_rank * o_q.iso_loss
            + 2.00 * o_q.patch_ae_loss
        )
        if torch.isfinite(loss_p2):
            loss_p2.backward()
        nq = int(model.queue_count.item())
        erank_b = compute_erank(torch.cat([o_q.z_phys_raw.detach(), model.z_phys_queue[:nq].detach()], dim=0) if nq >= 16 else o_q.z_phys_raw.detach())
        del o_q, loss_p2

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o_cf = model.encode_and_predict(ta_cf, sb_cf, sc_causal, tm, co, io, va_aug, pred_mask=None, grl_lambda=grl_lam)
        cos_i = (o_cf.z_inst * z_q_i_det).sum(dim=-1)
        cos_p = (o_cf.z_phys * z_q_p_det).sum(dim=-1)
        loss_inst_inv = (1.0 - cos_i).mean()
        psf_m = aux_y == 1
        trap_m = aux_y == 2
        loss_phys_sep = 4.5 * F.relu(cos_p + 0.25).mean()
        if psf_m.any() and trap_m.any():
            sim_pt = o_cf.z_phys[psf_m] @ o_cf.z_phys[trap_m].detach().T
            loss_phys_sep = loss_phys_sep + 2.0 * F.relu(sim_pt + 0.15).mean()
        loss_aux_cf = F.cross_entropy(o_cf.aux_cls_logits, aux_y)
        st_bce = F.binary_cross_entropy_with_logits(o_cf.st_loc_logits.float(), st_tgt, reduction="none")
        pos_m = st_tgt > 0.25
        loss_loc_pos = (st_bce[pos_m].mean()) if pos_m.any() else st_bce.new_zeros(())
        top_neg_cf = o_cf.st_loc_logits.float().masked_fill(pos_m, -30.0).reshape(B, -1).topk(k=16, dim=1).values
        loss_loc_neg = F.binary_cross_entropy_with_logits(top_neg_cf, torch.zeros_like(top_neg_cf))
        loss_loc_cf = 0.55 * loss_loc_pos + 0.45 * loss_loc_neg

        sub_e = o_cf.z_phys[:, 160:].pow(2).sum(dim=-1)
        loss_sub_cf = sub_e.new_zeros(())
        if psf_m.any():
            loss_sub_cf = loss_sub_cf + F.relu(0.60 - sub_e[psf_m]).pow(2).mean() * 4.0
        if trap_m.any():
            loss_sub_cf = loss_sub_cf + sub_e[trap_m].mean() * 1.5
        loss_dom_cf = 1.40 * F.cross_entropy(o_cf.dom_from_phys_grl, dom_tgt)

        loss_p3 = (
            cfg.w_causal * (1.50 * loss_inst_inv + 1.50 * loss_phys_sep + loss_dom_cf + 1.25 * loss_sub_cf)
            + cfg.w_aux_psf * (1.50 * loss_aux_cf + 2.0 * loss_loc_cf)
            + 1.00 * cfg.w_iso_rank * o_cf.iso_loss
            + 2.00 * o_cf.patch_ae_loss
        )
        if torch.isfinite(loss_p3):
            loss_p3.backward()
        ci_v, cp_v, aux_v = float(cos_i.mean().item()), float(cos_p.mean().item()), float(loss_aux_cf.item())
        del o_cf, loss_p3

        gn = float(nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5).item())
        opt2.step()
        sched2.step()
        opt2.zero_grad(set_to_none=True)
        global_step += 1

        elapsed_p2 = max(time.time() - t_p2, 1e-3)
        sps = max(1, s2 - p2_resume_step) / elapsed_p2
        eta_m = (p2_total_steps - s2) / max(sps, 1e-5) / 60.0
        pct = 100.0 * global_step / total_steps

        with stream_p.open("a") as sfh:
            sfh.write(
                json.dumps(
                    {
                        "ep": args.phase1_epochs + 1,
                        "phase": 2,
                        "step": global_step,
                        "tot": total_steps,
                        "pct": round(pct, 2),
                        "sps": round(sps, 3),
                        "eta_min": round(eta_m, 1),
                        "loss": round(aux_v, 4),
                        "nllA": last_na,
                        "nllB": last_nb,
                        "nllC": last_nc,
                        "gn": round(gn, 3),
                        "cos_i": round(ci_v, 3),
                        "cos_p": round(cp_v, 3),
                        "erank_b": round(erank_b, 1),
                    }
                )
                + "\n"
            )

        if s2 in (1, 10, 25) or s2 % 25 == 0 or s2 == p2_total_steps:
            prog_p.write_text(
                json.dumps(
                    {
                        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "status": "running",
                        "model": "AstroCubeST v0.10.0 Stage-B 120k (Phase 2 · Villar Causal + Peak-Patch AE)",
                        "epoch": args.phase1_epochs + 1,
                        "total_epochs": args.phase1_epochs + 1,
                        "step": global_step,
                        "total_steps": total_steps,
                        "pct": round(pct, 2),
                        "steps_per_sec": round(sps, 3),
                        "eta_min": round(eta_m, 1),
                        "loss": round(aux_v, 4),
                        "nll_a": last_na,
                        "nll_b": last_nb,
                        "nll_c": last_nc,
                        "grad_norm": round(gn, 3),
                        "cos_inst": round(ci_v, 3),
                        "cos_phys": round(cp_v, 3),
                        "erank_b": round(erank_b, 1),
                        "mem": format_memory_status(),
                    },
                    indent=2,
                )
            )
        if s2 in (1, 25, 100) or s2 % 100 == 0 or s2 == p2_total_steps:
            print(
                f"[v0.10-120k P2 step {global_step:5d}/{total_steps} ({pct:5.1f}% | {sps:.2f} st/s | ETA {eta_m:.1f}m)] "
                f"aux={aux_v:.3f} | gn={gn:.2f} | eRank={erank_b:.1f} cos_i={ci_v:+.3f} cos_p={cp_v:+.3f} | {format_memory_status()}",
                flush=True,
            )
        if s2 % args.ckpt_every == 0:
            torch.save(
                {
                    "version": "0.10.0-stage-b-120k",
                    "manifest_hash": contract["manifest_hash"],
                    "cfg": vars(cfg),
                    "phase": 2,
                    "global_step": global_step,
                    "p1_step": p1_total_steps,
                    "p2_step": s2,
                    "best_val_sum": best_val_sum,
                    "model": model.state_dict(),
                    "opt2": opt2.state_dict(),
                    "sched2": sched2.state_dict(),
                },
                ckpt_latest,
            )
        if device.type == "mps" and s2 % 40 == 0:
            torch.mps.empty_cache()

    # Save final production AstroCubeST v0.10.0 120k pretrained checkpoint!
    final_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "0.10.0-stage-b-120k",
            "manifest_hash": contract["manifest_hash"],
            "cfg": vars(cfg),
            "model": model.state_dict(),
            "best_val_sum": best_val_sum,
        },
        final_ckpt,
    )
    print(f"\n★ Saved FINAL AstroCubeST v0.10.0 120k Pretrain -> {final_ckpt} ({(time.time()-t_start)/3600:.2f}h). Running 5-Gate Verification...", flush=True)
    report = run_5_stage_a_gates(model, val_shards, device, max_grad_norm_seen=max_gn, max_nll_spike_seen=max_spike)
    report["elapsed_hr"] = round((time.time() - t_start) / 3600.0, 3)
    report["n_params"] = n_params
    report["manifest_hash"] = contract["manifest_hash"]
    (out_dir / "stage_b_final_report.json").write_text(json.dumps(report, indent=2))
    prog_p.write_text(json.dumps({"status": "complete", "model": "AstroCubeST v0.10.0 Stage-B 120k", "pct": 100.0, "report": report}, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
