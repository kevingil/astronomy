#!/usr/bin/env python3
"""Train AstroCubeST-SNKN v0.10.1 (Fine-Tune on 120k v0.10.0 World Model) + Immediately Evaluate on Sealed Lockbox!

Uses:
  - 120k pretrained AstroCubeST v0.10.0 (checkpoints/astrocube_st_v010_pretrain_120k.pt)
  - Full v073_samples_cache.pt + ALL 68+ Lockbox-disjoint auto-harvested live-FFI SNe + 1:1 Paired Live AWS-S3 Hard Negs
  - 2-Stage fine-tune: 2 warmup head-only epochs -> 6 unfrozen top-2 + Causal head epochs (with hard-margin RLVR weighting)
  - Evaluates standalone v0.10.1 on ALL 864 Sealed Lockbox trials + Held-Out Live AWS-S3 paired cubes -> ready for v0.10.2 Causal-GRPO!
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _to_dev, build_within_ccd_causal_groups
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st_v10 import AstroCubeSTV10, AstroCubeSTV10Config
from snkn.models.v010_snkn import AstroCubeSTSNKNV010
from snkn.train import select_device


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AstroCubeST-SNKN v0.10.1 on 120k v0.10.0 Pretrain")
    ap.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_v010_pretrain_120k.pt")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v0101.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--warmup-frozen-ep", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    ck_pre = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
    bb_cfg = AstroCubeSTV10Config(**ck_pre["cfg"])
    bb = AstroCubeSTV10(bb_cfg)
    bb.load_state_dict(ck_pre["model"], strict=True)
    head_cfg = {"d_head": 128, "n_head_layers": 2, "n_classes": 8}
    model = AstroCubeSTSNKNV010(bb, **head_cfg).to(device)
    print(
        f"[AstroCubeST-SNKN v0.10.1] Loaded 120k v0.10.0 pretrain ({args.pretrain_ckpt.name}, hash={ck_pre.get('manifest_hash')}) | "
        f"total params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | {format_memory_status()}",
        flush=True,
    )

    sidecars = V070SidecarStore()
    base_samples = list(torch.load(ROOT / "runs" / "v073_samples_cache.pt", map_location="cpu", weights_only=False))
    ccd_groups, real_live_pos, ho_negs, ho_pos, ho_exo = build_within_ccd_causal_groups(sidecars, max_live_fp=640, seed=20101)
    live_pairs_flat = [s for pairs in ccd_groups.values() for pair in pairs for s in pair]
    train_samples = base_samples + real_live_pos + live_pairs_flat
    print(
        f"Training corpus: {len(base_samples)} base + {len(real_live_pos)} real live SNe + {len(live_pairs_flat)} paired live AWS-S3 = {len(train_samples):,} cubes!",
        flush=True,
    )

    dl = DataLoader(V072Dataset(train_samples, is_train=True, stream_c_dropout=0.25), batch_size=args.batch_size, shuffle=True, drop_last=True)
    ho_neg_dl = DataLoader(V072Dataset(ho_negs, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_pos_dl = DataLoader(V072Dataset(ho_pos, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_exo_dl = DataLoader(V072Dataset(ho_exo, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False) if ho_exo else None

    @torch.no_grad()
    def _eval_live():
        model.eval()
        def _sc(loader):
            arr = []
            for b in loader:
                b = _to_dev(b, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    o = model(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                arr.append(o.event_logit.float().cpu().numpy())
            return np.concatenate(arr)
        ns, ps = _sc(ho_neg_dl), _sc(ho_pos_dl)
        auc = float(np.mean(ps[:, None] > ns[None, :]) + 0.5 * np.mean(ps[:, None] == ns[None, :]))
        exo = 0.0
        if ho_exo_dl is not None:
            es = _sc(ho_exo_dl)
            exo = float(np.mean(es[:, None] > ns[None, :]) + 0.5 * np.mean(es[:, None] == ns[None, :]))
        return auc, exo

    model.freeze_backbone(unfreeze_last_layers=0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-2)

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_frozen_ep + 1:
            model.freeze_backbone(unfreeze_last_layers=2)
            bb_ids = {id(p) for p in model.backbone.parameters()}
            bb_p = [p for p in model.parameters() if p.requires_grad and id(p) in bb_ids]
            hd_p = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
            opt = torch.optim.AdamW(
                [{"params": bb_p, "lr": args.lr * 0.15, "weight_decay": 1e-2}, {"params": hd_p, "lr": args.lr * 0.65, "weight_decay": 1e-2}]
            )
            print(f"  [Ep {ep}] Unfroze top 2 v0.10.0 backbone layers + Causal PSF head!", flush=True)

        t0 = time.time()
        model.train()
        tot_l, n_b = 0.0, 0
        for step_i, b in enumerate(dl, 1):
            b = _to_dev(b, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = model(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            bce = F.binary_cross_entropy_with_logits(o.event_logit, b["label"], reduction="none")
            p_ev = torch.sigmoid(o.event_logit)
            pt = torch.where(b["label"] > 0.5, p_ev, 1.0 - p_ev)
            l_ev = (((1.0 - pt).pow(1.5)) * bce * b["weight"]).mean()
            # Upper-tail negative cap + hard-margin loss
            neg_m = b["label"] < 0.5
            l_tail = F.relu(o.event_logit[neg_m] - 0.30).pow(2).mean() if neg_m.any() else l_ev.new_zeros(())
            st_b = F.binary_cross_entropy_with_logits(o.st_logits.float(), b["st_target"], reduction="none")
            st_m = b["valid"].unsqueeze(-1).expand_as(st_b)
            t_m = ((b["label"] < 0.5) | (b["has_loc"] > 0.5)).float()
            l_loc = (((st_b * (1.0 + 25.0 * b["st_target"]) * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_m).mean()
            l_cls = F.cross_entropy(o.type_logits.float(), b["type_cls"], label_smoothing=0.05)
            loss = l_ev + 0.25 * l_tail + 0.55 * l_loc + 0.25 * l_cls
            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                tot_l += float(loss.item())
                n_b += 1
            if device.type == "mps" and step_i % 60 == 0:
                torch.mps.empty_cache()

        live_auc, exo_auc = _eval_live()
        print(
            f"  [v0.10.1-SNKN Ep {ep:02d}/{args.epochs}] loss={tot_l/max(n_b,1):.4f} | "
            f"Held-Out Live Paired AUROC={live_auc:.4f} | Exo AUROC={exo_auc:.4f} | {time.time()-t0:.1f}s | {format_memory_status()}",
            flush=True,
        )

    torch.save(
        {
            "version": "0.10.1-snkn",
            "arch": "AstroCubeSTSNKNV010",
            "backbone_cfg": vars(bb_cfg),
            "head_cfg": head_cfg,
            "state_dict": model.state_dict(),
        },
        args.out_ckpt,
    )
    print(f"Saved AstroCubeST-SNKN v0.10.1 -> {args.out_ckpt}. Running 864-Trial Sealed Lockbox Gate...", flush=True)

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    det = AstroLoopSNKNCubeV070Detector(model.eval(), sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det, trials)
    print(
        f"v0.10.1-SNKN Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )
    out_j = ROOT / "runs" / "v0101_snkn_lockbox_eval.json"
    out_j.write_text(json.dumps({"version": "0.10.1-snkn", "live_paired_auroc": live_auc, "live_exotic_auroc": exo_auc, "lockbox_v0101": r_lb}, indent=2))
    print(f"Saved {out_j} ✓", flush=True)


if __name__ == "__main__":
    main()
