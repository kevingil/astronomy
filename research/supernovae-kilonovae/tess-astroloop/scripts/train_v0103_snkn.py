#!/usr/bin/env python3
"""Train AstroCubeST-SNKN v0.10.3 — Full-Resolution S=89 L=128 Standalone Detector on 120k p1_best!

Explicitly designed to beat v0.7.3 (79.2% RealSN @ 1% All-Neg FAR) STANDALONE and retire v0.7.x permanently:
  - Backbone: 120k AstroCubeST v0.10.0 Phase-1 Best World Model (val_nll_b = -2.131, zero Phase-2 NLL regression)
  - Head: Full S=89 (81 core + 8 outer reference stars) x L=128 3-layer d=160 QK-RMSNorm Diff-Attn + 3x3 PSF conv
          + st_logits-guided softmax pooling + 8.0*tanh soft logit cap (zero sign-blind aux_cls pollution!)
  - Data: Clean Lockbox-disjoint v0.7.3 pool upgraded with ALL 72 auto-harvested live-FFI SNe (4 spatial crops +
          explicit sign=-1 inverted hard negatives) + RTS traps + quiet galaxies + KNe/SNe (NO uncurated live pairs!)
  - Recipe: 2 frozen warmup + 12 unfrozen top-2 epochs (14 total), OneCycleLR, weighted focal + tail cap + 3D loc +
            8-class + physics regression, saving best val checkpoint + live progress JSON for http://127.0.0.1:8787/
  - Gate: Full 864-trial Sealed Lockbox (CleanNeg + All-Neg 1% FAR + Shifted +2,+3px) + 29-CCD Live AWS-S3 eval!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _to_dev, build_within_ccd_causal_groups
from scripts.train_v070_snkn import (
    AstroLoopSNKNCubeV070Detector,
    V070SidecarStore,
    _load_v070_training_sources,
)
from scripts.train_v072_snkn import (
    V072DihedralDataset as V072Dataset,
    build_v072_translation_equivariant_samples,
)
from scripts.train_v073_snkn import (
    inject_cosmic_ray_rts_hot_pixel,
    load_lockbox_disjoint_harvested_sne,
)
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config
from snkn.models.v0103_snkn import AstroCubeSTSNKNV0103
from snkn.train import select_device


def _write_progress(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


@torch.no_grad()
def _eval_val(model: nn.Module, va_loader: DataLoader, device: torch.device) -> tuple[float, float, float, float, float]:
    model.eval()
    pos_sc, neg_sc = [], []
    cls_ok, cls_tot = 0, 0
    for batch in va_loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            out = model(
                batch["tok_a"].to(device),
                batch["tok_b"].to(device),
                batch["times"].to(device),
                batch["coords"].to(device),
                batch["is_outer"].to(device),
                batch["valid"].to(device),
                tok_c_core=batch["tok_c"].to(device),
                gaia_prior_core=batch["gaia_p"].to(device),
            )
        sc = out.event_logit.float().cpu().numpy()
        lbl = batch["label"].numpy()
        pos_sc.extend(sc[lbl > 0.5].tolist())
        neg_sc.extend(sc[lbl < 0.5].tolist())
        pred_c = out.type_logits.float().argmax(dim=-1).cpu().numpy()
        cls_ok += int(np.sum(pred_c == batch["type_cls"].numpy()))
        cls_tot += len(pred_c)
    pa, na = np.array(pos_sc, dtype=np.float64), np.array(neg_sc, dtype=np.float64)
    th01 = float(np.quantile(na, 0.99)) if len(na) else 0.0
    th02 = float(np.quantile(na, 0.98)) if len(na) else 0.0
    rec01 = float(np.mean(pa > th01)) if len(pa) else 0.0
    rec02 = float(np.mean(pa > th02)) if len(pa) else 0.0
    sep = float(np.median(pa) - np.median(na)) if (len(pa) and len(na)) else 0.0
    acc8 = float(cls_ok / max(cls_tot, 1))
    return rec01, rec02, th01, sep, acc8


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AstroCubeST-SNKN v0.10.3 Standalone Detector on 120k p1_best")
    ap.add_argument(
        "--pretrain-ckpt",
        type=Path,
        default=ROOT / "runs" / "astro_cube_st_v10_stage_b" / "astrocube_st_v10_stage_b_p1_best.pt",
    )
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v0103.pt")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--warmup-frozen-ep", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    prog_path = ROOT / "runs" / "v0103_snkn_progress.json"
    t_run0 = time.time()

    # 1. Build/Load upgraded Lockbox-disjoint training cache with ALL 72 real harvested live-FFI SNe!
    sidecars = V070SidecarStore()
    if args.cache_path.exists():
        samples = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
        print(f"Loaded cached v0.10.3 samples ({len(samples):,} cubes) <- {args.cache_path.name}", flush=True)
    else:
        real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
        harv_sne = load_lockbox_disjoint_harvested_sne()
        real_sne_all = real_sne + harv_sne
        rng = np.random.default_rng(20103)
        rts_negs = [(inject_cosmic_ray_rts_hot_pixel(c, rng), 0) for c in quiet_gals]
        hard_negs_all = hard_negs + rts_negs
        print(
            f"[v0.10.3 Pool] {len(real_sne_all)} real SNe ({len(real_sne)} dev + {len(harv_sne)} live-FFI harvested!) | "
            f"{len(quiet_gals)} quiet gals | {len(hard_negs_all)} hard negs",
            flush=True,
        )
        samples = build_v072_translation_equivariant_samples(real_sne_all, quiet_gals, hard_negs_all, sidecars, seed=20103)
        torch.save(samples, args.cache_path)
        print(f"Cached {len(samples):,} samples -> {args.cache_path.name}!", flush=True)

    rng_sp = np.random.default_rng(20103)
    perm = rng_sp.permutation(len(samples))
    n_val = max(240, int(0.10 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]
    print(f"Split: {len(tr_rows):,} train / {len(val_rows):,} val cubes (strictly Lockbox-disjoint!)", flush=True)

    tr_loader = DataLoader(V072Dataset(tr_rows, is_train=True, stream_c_dropout=0.35), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=args.batch_size, shuffle=False)

    # 2. Load 120k Phase-1 Best World Model (val_nll_b = -2.131!) + full S=89 L=128 v0.10.3 head
    ck_pre = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
    bb_cfg = AstroCubeSTV10Config(**ck_pre["cfg"])
    bb_cfg.grad_checkpoint = True
    bb = AstroCubeSTV10(bb_cfg)
    bb.load_state_dict(ck_pre["model"], strict=True)
    head_cfg = {"d_head": 160, "n_heads": 4, "n_head_layers": 3, "n_classes": 8, "dropout": 0.10, "logit_cap": 8.0}
    model = AstroCubeSTSNKNV0103(bb, **head_cfg, grad_checkpoint=True).to(device)
    print(
        f"[AstroCubeST-SNKN v0.10.3] Loaded 120k p1_best ({args.pretrain_ckpt.name}, hash={ck_pre.get('manifest_hash')}) | "
        f"total params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | {format_memory_status()}",
        flush=True,
    )

    accum = max(1, int(args.grad_accum))
    steps_per_ep = max(1, len(tr_loader) // accum)
    total_opt_steps = args.epochs * steps_per_ep
    global_step = 0

    def _make_opt_sched(ep_start: int, unfrozen: bool):
        if not unfrozen:
            model.freeze_backbone(unfreeze_last_layers=0)
            opt_ = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.02)
            rem_steps = max(1, args.warmup_frozen_ep * steps_per_ep)
            sch_ = torch.optim.lr_scheduler.OneCycleLR(opt_, max_lr=args.lr, total_steps=rem_steps, pct_start=0.25)
        else:
            model.freeze_backbone(unfreeze_last_layers=2)
            bb_ids = {id(p) for p in model.backbone.parameters()}
            bb_p = [p for p in model.parameters() if p.requires_grad and id(p) in bb_ids]
            hd_p = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
            opt_ = torch.optim.AdamW(
                [
                    {"params": bb_p, "lr": args.lr * 0.20, "weight_decay": 0.02},
                    {"params": hd_p, "lr": args.lr, "weight_decay": 0.02},
                ]
            )
            rem_steps = max(1, (args.epochs - ep_start + 1) * steps_per_ep)
            sch_ = torch.optim.lr_scheduler.OneCycleLR(
                opt_, max_lr=[args.lr * 0.20, args.lr], total_steps=rem_steps, pct_start=0.12
            )
        return opt_, sch_

    opt, sched = _make_opt_sched(1, unfrozen=False)
    best_metric = -1.0
    best_state = None
    history = []

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_frozen_ep + 1:
            opt, sched = _make_opt_sched(ep, unfrozen=True)
            n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  [Ep {ep}] Unfroze top-2 120k p1_best layers + NLL heads ({n_tr/1e6:.2f}M trainable)!", flush=True)

        ep_t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss, n_b, n_skip = 0.0, 0, 0

        for b_i, batch in enumerate(tr_loader):
            lbl = batch["label"].to(device)
            wt = batch["weight"].to(device)
            st_tgt = batch["st_target"].to(device)
            h_loc = batch["has_loc"].to(device)
            tcls = batch["type_cls"].to(device)
            phys = batch["phys"].to(device)
            h_phys = batch["has_phys"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                out = model(
                    batch["tok_a"].to(device),
                    batch["tok_b"].to(device),
                    batch["times"].to(device),
                    batch["coords"].to(device),
                    batch["is_outer"].to(device),
                    batch["valid"].to(device),
                    tok_c_core=batch["tok_c"].to(device),
                    gaia_prior_core=batch["gaia_p"].to(device),
                )
            ev_logit = out.event_logit.float()
            st_logits = out.st_logits.float()
            type_logits = out.type_logits.float()
            phys_pred = out.phys_params.float()

            bce = F.binary_cross_entropy_with_logits(ev_logit, lbl, reduction="none")
            pt = torch.exp(-bce.clamp(max=20.0))
            focal = ((1.0 - pt).clamp(min=1e-6) ** 1.5) * bce
            loss_ev = (focal * wt).sum() / wt.sum().clamp(min=1e-4)
            neg_m = (lbl < 0.5).float()
            tail_pen = (F.relu(ev_logit + 0.25).pow(2) * neg_m * wt).sum() / (neg_m * wt).sum().clamp(min=1.0)
            st_bce = F.binary_cross_entropy_with_logits(st_logits, st_tgt, reduction="none").mean(dim=(1, 2))
            loss_loc = (st_bce * h_loc).sum() / h_loc.sum().clamp(min=1.0)
            loss_cls = (F.cross_entropy(type_logits, tcls, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-4)
            loss_ph = (F.smooth_l1_loss(phys_pred, phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
            loss = 2.0 * loss_ev + 0.40 * tail_pen + 1.4 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph

            if not torch.isfinite(loss):
                n_skip += 1
                continue
            (loss / float(accum)).backward()
            tr_loss += float(loss.item())
            n_b += 1

            if ((b_i + 1) % accum == 0) or (b_i + 1 == len(tr_loader)):
                gn = nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                if torch.isfinite(gn):
                    opt.step()
                    if sched._step_count < sched.total_steps:
                        sched.step()
                    global_step += 1
                else:
                    n_skip += 1
                opt.zero_grad(set_to_none=True)

                if global_step % 25 == 0:
                    elapsed = time.time() - t_run0
                    rate = global_step / max(elapsed, 1.0)
                    eta_s = max(0.0, (total_opt_steps - global_step) / max(rate, 1e-4))
                    _write_progress(
                        prog_path,
                        {
                            "status": "running",
                            "model": "AstroCubeST-SNKN v0.10.3 (Full S=89 L=128 on 120k p1_best)",
                            "epoch": ep,
                            "total_epochs": args.epochs,
                            "step": global_step,
                            "total_steps": total_opt_steps,
                            "pct": round(100.0 * global_step / max(total_opt_steps, 1), 1),
                            "loss": round(tr_loss / max(n_b, 1), 4),
                            "eta_min": round(eta_s / 60.0, 1),
                            "best_val_rec01": round(best_metric, 4) if best_metric >= 0 else None,
                            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                    )
                if device.type == "mps" and (b_i + 1) % (accum * 25) == 0:
                    torch.mps.empty_cache()

        rec01, rec02, th01, sep, acc8 = _eval_val(model, va_loader, device)
        ep_sec = round(time.time() - ep_t0, 1)
        score_sel = 0.65 * rec01 + 0.35 * rec02 + 0.015 * sep
        rec = {
            "epoch": ep,
            "loss": round(tr_loss / max(n_b, 1), 4),
            "val_rec01": round(rec01, 4),
            "val_rec02": round(rec02, 4),
            "val_th01": round(th01, 3),
            "val_sep": round(sep, 3),
            "val_acc8": round(acc8, 4),
            "sec": ep_sec,
            "skipped": n_skip,
        }
        history.append(rec)
        star = ""
        if score_sel > best_metric:
            best_metric = score_sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " ★ BEST"
        print(
            f"  [v0.10.3-SNKN Ep {ep:02d}/{args.epochs}] loss={rec['loss']:.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}, sep={sep:.2f}) | "
            f"8-cls={100*acc8:.1f}% | {ep_sec}s | {format_memory_status()}{star}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    torch.save(
        {
            "version": "0.10.3-snkn",
            "arch": "AstroCubeSTSNKNV0103",
            "pretrain_ckpt": str(args.pretrain_ckpt),
            "manifest_hash": ck_pre.get("manifest_hash"),
            "backbone_cfg": vars(bb_cfg),
            "head_cfg": head_cfg,
            "state_dict": model.state_dict(),
            "history": history,
        },
        args.out_ckpt,
    )
    print(f"Saved BEST AstroCubeST-SNKN v0.10.3 -> {args.out_ckpt}. Running Full 864-Trial Sealed Lockbox + Live Gate...", flush=True)

    # 3. Full 864-Trial Sealed Lockbox + All-Neg 1% FAR + Shifted (+2,+3px) + Held-Out 29-CCD Live AWS-S3!
    model.eval()
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    det = AstroLoopSNKNCubeV070Detector(model, sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det, trials)

    # Also compute exact All-Neg 1% FAR (neg_clean + neg_inv + ast + flare) apples-to-apples!
    sc_by_cat: dict[str, list[float]] = {}
    for t in trials:
        cands = det.detect(t.cube, sign=t.sign)
        sc = float(cands[0].score) if cands else -10.0
        sc_by_cat.setdefault(t.category, []).append(sc)
    all_neg = np.array(
        sc_by_cat.get("neg_clean", []) + sc_by_cat.get("neg_inv", []) + sc_by_cat.get("neg_asteroid", []) + sc_by_cat.get("neg_flare", []),
        dtype=np.float64,
    )
    th01_allneg = float(np.quantile(all_neg, 0.99))
    rsn_allneg = float(np.mean(np.array(sc_by_cat.get("real_sn", [])) > th01_allneg))
    kno_allneg = float(np.mean(np.array(sc_by_cat.get("inj_kn_off", [])) > th01_allneg))
    sno_allneg = float(np.mean(np.array(sc_by_cat.get("inj_sn_off", [])) > th01_allneg))
    knn_allneg = float(np.mean(np.array(sc_by_cat.get("inj_kn_nuc", [])) > th01_allneg))
    inv_allneg = float(np.mean(np.array(sc_by_cat.get("neg_inv", [])) > th01_allneg))
    ast_rej_an = 1.0 - float(np.mean(np.array(sc_by_cat.get("neg_asteroid", [])) > th01_allneg))
    fl_rej_an = 1.0 - float(np.mean(np.array(sc_by_cat.get("neg_flare", [])) > th01_allneg))

    # Shifted (+2, +3 px) Real SN test
    sn_trials = [t for t in trials if t.category == "real_sn"]
    sh_hits, sh_bright, n_bright = 0, 0, 0
    for t in sn_trials:
        c_sh = dataclasses.replace(t.cube, target_xy=(t.cube.target_xy[0] + 2.0, t.cube.target_xy[1] + 3.0))
        cands = det.detect(c_sh, sign=t.sign)
        sc = float(cands[0].score) if cands else -10.0
        is_b = (t.true_mag is not None and t.true_mag <= 17.5)
        if is_b:
            n_bright += 1
        if sc > th01_allneg:
            sh_hits += 1
            if is_b:
                sh_bright += 1

    # Held-out 29-CCD Live AWS-S3 Paired & Exotic AUROC (same seed=20102 as eval_v0102_ensemble.py!)
    _, _, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=640, seed=20102)
    def _score_live(rows):
        dl_l = DataLoader(V072Dataset(rows, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
        arr = []
        with torch.no_grad():
            for b in dl_l:
                b = _to_dev(b, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    o = model(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                arr.append(o.event_logit.float().cpu().numpy())
        return np.concatenate(arr)
    l_neg, l_pos, l_exo = _score_live(ho_negs), _score_live(ho_pos), _score_live(ho_exo)
    live_auc = float(np.mean(l_pos[:, None] > l_neg[None, :]) + 0.5 * np.mean(l_pos[:, None] == l_neg[None, :]))
    exo_auc = float(np.mean(l_exo[:, None] > l_neg[None, :]) + 0.5 * np.mean(l_exo[:, None] == l_neg[None, :]))

    print(
        f"\n★ v0.10.3-SNKN STANDALONE LOCKBOX (864 trials):\n"
        f"  CleanNeg 1% FAR (th={r_lb['thresh_far01']:.3f}): RealSN={100*r_lb['real_sn_recall_far01']:.1f}% | "
        f"Bright={100*r_lb['real_sn_bright_le17p5']:.1f}% | KN_Nuc={100*r_lb['kn_nuc_recall_far01']:.1f}% | "
        f"KN_Off={100*r_lb['kn_off_recall_far01']:.1f}% | SN_Off={100*r_lb['sn_off_recall_far01']:.1f}% | "
        f"PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={100*r_lb['asteroid_rej']:.1f}% | InvNull={100*r_lb['inv_null_far01']:.1f}%\n"
        f"  All-Neg  1% FAR (th={th01_allneg:.3f}): RealSN={100*rsn_allneg:.1f}% | KN_Nuc={100*knn_allneg:.1f}% | "
        f"KN_Off={100*kno_allneg:.1f}% | SN_Off={100*sno_allneg:.1f}% | AstRej={100*ast_rej_an:.1f}% | FlRej={100*fl_rej_an:.1f}% | InvNull={100*inv_allneg:.1f}%\n"
        f"  Shifted (+2,+3px) Real SNe: ALL={sh_hits}/{len(sn_trials)} ({100*sh_hits/max(len(sn_trials),1):.1f}%) | "
        f"Bright={sh_bright}/{n_bright} ({100*sh_bright/max(n_bright,1):.1f}%)\n"
        f"  Held-Out 29-CCD Live AWS-S3: Paired AUROC={live_auc:.4f} | Exotic AUROC={exo_auc:.4f}",
        flush=True,
    )

    out_j = ROOT / "runs" / "v0103_snkn_lockbox_eval.json"
    out_j.write_text(
        json.dumps(
            {
                "version": "0.10.3-snkn",
                "history": history,
                "lockbox_v0103": r_lb,
                "lockbox_allneg": {
                    "th01_all_neg": round(th01_allneg, 4),
                    "real_sn_allneg": round(rsn_allneg, 4),
                    "kn_nuc_allneg": round(knn_allneg, 4),
                    "kn_off_allneg": round(kno_allneg, 4),
                    "sn_off_allneg": round(sno_allneg, 4),
                    "ast_rej": round(ast_rej_an, 4),
                    "flare_rej": round(fl_rej_an, 4),
                    "inv_null": round(inv_allneg, 4),
                },
                "shifted_real_sn_2_3px": {
                    "caught": sh_hits,
                    "total": len(sn_trials),
                    "bright_caught": sh_bright,
                    "bright_total": n_bright,
                },
                "live_29ccd": {"paired_auroc": round(live_auc, 4), "exotic_auroc": round(exo_auc, 4)},
            },
            indent=2,
        )
    )
    _write_progress(
        prog_path,
        {
            "status": "done",
            "model": "AstroCubeST-SNKN v0.10.3 (Full S=89 L=128 on 120k p1_best)",
            "epoch": args.epochs,
            "total_epochs": args.epochs,
            "step": global_step,
            "total_steps": global_step,
            "pct": 100.0,
            "real_sn_allneg": round(rsn_allneg, 4),
            "kn_off_allneg": round(kno_allneg, 4),
            "live_paired_auroc": round(live_auc, 4),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    print(f"Saved {out_j} ✓", flush=True)


if __name__ == "__main__":
    main()
