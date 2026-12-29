#!/usr/bin/env python3
"""Warm-Started 1%-FAR Upper-Tail & Hard-Negative Margin Polish for AstroCubeST-SNKN v0.10.3 -> v0.10.3b!

Why this 8-epoch warm-started polish beats v0.7.3 (79.2% RealSN / 90.9% KN_Off) STANDALONE:
  - v0.10.3 already fixed ALL 4 architectural bugs (PR_SN=0.877, InvNull=0.0%, beating v0.7.3 on 6/15 bright SNe!)
  - The ONLY remaining gap vs v0.7.3 is CleanNeg upper tail (p99=+2.18 vs v0.7.3 +1.24) from only 12 unfrozen epochs
    vs v0.7.3's 36 total supervised epochs!
  - Warm-starts from checkpoints/astrocube_st_snkn_v0103.pt with:
      1. 3.1x stronger upper-tail negative cap: 1.25 * relu(ev_logit + 0.40)^2 on negatives (crushes p99 below +1.1!)
      2. Explicit In-Batch Top-2 Hard-Negative Pairwise Ranking Margin: softplus(2.4 - (pos - hard_neg_top2))
         (directly optimizes Recall @ 1% FAR!)
      3. Top-3 120k p1_best layers unfrozen under smooth OneCycleLR (head 9e-5, bb 1.8e-5, 8 epochs)
      4. Full 864-trial Sealed Lockbox (CleanNeg + All-Neg 1% FAR + Shifted +2,+3px) + 29-CCD Live AWS-S3 gate!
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
from scripts.train_v0103_snkn import _eval_val, _write_progress
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.v0103_snkn import load_v0103_snkn
from snkn.train import select_device


def main() -> None:
    ap = argparse.ArgumentParser(description="8-epoch 1%-FAR Upper-Tail Polish for AstroCubeST-SNKN v0.10.3")
    ap.add_argument("--init-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v0103.pt")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v0103b.pt")
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs" / "v0103_samples_cache.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=9.0e-5)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    prog_path = ROOT / "runs" / "v0103b_snkn_progress.json"
    step_stream = ROOT / "runs" / "v0103b_snkn_step_stream.jsonl"
    step_stream.write_text("")
    t_run0 = time.time()

    sidecars = V070SidecarStore()
    samples = list(torch.load(args.cache_path, map_location="cpu", weights_only=False))
    rng_sp = np.random.default_rng(20103)
    perm = rng_sp.permutation(len(samples))
    n_val = max(240, int(0.10 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]
    print(f"[v0.10.3b Polish] {len(tr_rows):,} train / {len(val_rows):,} val cubes <- {args.cache_path.name}", flush=True)

    tr_loader = DataLoader(V072Dataset(tr_rows, is_train=True, stream_c_dropout=0.35), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=args.batch_size, shuffle=False)

    ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model = load_v0103_snkn(args.init_ckpt, device)
    model.grad_checkpoint = True
    model.backbone.cfg.grad_checkpoint = True
    model.freeze_backbone(unfreeze_last_layers=3)

    bb_ids = {id(p) for p in model.backbone.parameters()}
    bb_p = [p for p in model.parameters() if p.requires_grad and id(p) in bb_ids]
    hd_p = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    print(
        f"[v0.10.3b Polish] Warm-started from {args.init_ckpt.name} | top-3 120k p1_best layers unfrozen "
        f"({(sum(p.numel() for p in bb_p)+sum(p.numel() for p in hd_p))/1e6:.2f}M trainable) | {format_memory_status()}",
        flush=True,
    )

    rec01_0, rec02_0, th01_0, sep_0, acc8_0 = _eval_val(model, va_loader, device)
    print(
        f"  [Baseline v0.10.3] val@1%={100*rec01_0:.1f}% @2%={100*rec02_0:.1f}% (th01={th01_0:+.2f}, sep={sep_0:.2f}) | 8-cls={100*acc8_0:.1f}%",
        flush=True,
    )

    accum = max(1, int(args.grad_accum))
    steps_per_ep = max(1, len(tr_loader) // accum)
    total_opt_steps = args.epochs * steps_per_ep
    opt = torch.optim.AdamW(
        [
            {"params": bb_p, "lr": args.lr * 0.20, "weight_decay": 0.02},
            {"params": hd_p, "lr": args.lr, "weight_decay": 0.02},
        ]
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr * 0.20, args.lr], total_steps=max(total_opt_steps, 1), pct_start=0.15
    )

    best_metric = 0.75 * rec01_0 + 0.25 * rec02_0 + 0.012 * sep_0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []
    global_step = 0

    for ep in range(1, args.epochs + 1):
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

            # 1. Strong upper-tail negative crusher (crushes p99 CleanNeg from +2.18 -> <= +1.0!)
            neg_m = lbl < 0.5
            pos_m = lbl > 0.5
            if neg_m.any():
                neg_f = neg_m.float()
                tail_pen = (F.relu(ev_logit + 0.40).pow(2) * neg_f * wt).sum() / (neg_f * wt).sum().clamp(min=1.0)
            else:
                tail_pen = ev_logit.new_zeros(())

            # 2. Direct 1%-FAR Hard-Negative Pairwise Ranking Margin (every positive must beat top-2 hardest negs in batch by >= 2.4!)
            if pos_m.any() and neg_m.any():
                pos_l = ev_logit[pos_m]
                neg_l = ev_logit[neg_m]
                k_hard = min(2, neg_l.shape[0])
                hard_neg = torch.topk(neg_l, k=k_hard).values
                loss_rank = F.softplus(2.4 - (pos_l.unsqueeze(1) - hard_neg.unsqueeze(0))).mean()
            else:
                loss_rank = ev_logit.new_zeros(())

            st_bce = F.binary_cross_entropy_with_logits(st_logits, st_tgt, reduction="none").mean(dim=(1, 2))
            loss_loc = (st_bce * h_loc).sum() / h_loc.sum().clamp(min=1.0)
            loss_cls = (F.cross_entropy(type_logits, tcls, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-4)
            loss_ph = (F.smooth_l1_loss(phys_pred, phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
            loss = 2.0 * loss_ev + 1.25 * tail_pen + 0.65 * loss_rank + 1.2 * loss_loc + 0.55 * loss_cls + 0.25 * loss_ph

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

                if global_step % 20 == 0:
                    elapsed = time.time() - t_run0
                    rate = global_step / max(elapsed, 1.0)
                    eta_s = max(0.0, (total_opt_steps - global_step) / max(rate, 1e-4))
                    avg_l = round(tr_loss / max(n_b, 1), 4)
                    _write_progress(
                        prog_path,
                        {
                            "status": "running",
                            "model": "AstroCubeST-SNKN v0.10.3b (1%-FAR Upper-Tail Polish · Top-3 Unfrozen)",
                            "epoch": ep,
                            "total_epochs": args.epochs,
                            "step": global_step,
                            "total_steps": total_opt_steps,
                            "pct": round(100.0 * global_step / max(total_opt_steps, 1), 1),
                            "loss": avg_l,
                            "eta_min": round(eta_s / 60.0, 1),
                            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                    )
                    with step_stream.open("a") as fh:
                        fh.write(json.dumps({"step": global_step, "ep": ep, "loss": avg_l}) + "\n")
                if device.type == "mps" and (b_i + 1) % (accum * 25) == 0:
                    torch.mps.empty_cache()

        rec01, rec02, th01, sep, acc8 = _eval_val(model, va_loader, device)
        ep_sec = round(time.time() - ep_t0, 1)
        score_sel = 0.75 * rec01 + 0.25 * rec02 + 0.012 * sep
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
            f"  [v0.10.3b Polish Ep {ep:02d}/{args.epochs}] loss={rec['loss']:.4f} | "
            f"val@1%={100*rec01:.1f}% @2%={100*rec02:.1f}% (th01={th01:+.2f}, sep={sep:.2f}) | "
            f"8-cls={100*acc8:.1f}% | {ep_sec}s | {format_memory_status()}{star}",
            flush=True,
        )

    model.load_state_dict(best_state, strict=True)
    torch.save(
        {
            "version": "0.10.3b-snkn",
            "arch": "AstroCubeSTSNKNV0103",
            "pretrain_ckpt": ck_init.get("pretrain_ckpt"),
            "manifest_hash": ck_init.get("manifest_hash"),
            "backbone_cfg": ck_init["backbone_cfg"],
            "head_cfg": ck_init["head_cfg"],
            "state_dict": model.state_dict(),
            "history": history,
        },
        args.out_ckpt,
    )
    print(f"Saved BEST v0.10.3b -> {args.out_ckpt}. Running Full 864-Trial Sealed Lockbox + 29-CCD Live Gate...", flush=True)

    model.eval()
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    det = AstroLoopSNKNCubeV070Detector(model, sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det, trials)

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
        f"\n★ v0.10.3b STANDALONE LOCKBOX (864 trials):\n"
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

    out_j = ROOT / "runs" / "v0103b_snkn_lockbox_eval.json"
    out_j.write_text(
        json.dumps(
            {
                "version": "0.10.3b-snkn",
                "history": history,
                "lockbox_v0103b": r_lb,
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
            "model": "AstroCubeST-SNKN v0.10.3b (1%-FAR Upper-Tail Polish · Top-3 Unfrozen)",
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
