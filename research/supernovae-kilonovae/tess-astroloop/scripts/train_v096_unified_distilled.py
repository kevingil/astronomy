#!/usr/bin/env python3
"""Train AstroCubeST-SNKN v0.9.6: Unified Dual-Scale (L=128 + L=64) Distilled Causal-GRPO + Multi-Layer reLAISS!

Unifies the Dual-Architecture Ensemble (0.75*v0.7.3 + 0.25*v0.9.5-CausalGRPO) into ONE single fast model
on top of our 120k-pretrained AstroCubeST v0.9.0 backbone:
  Stage 1 (Ensemble Knowledge Distillation, 6 epochs):
    - Precomputes exact calibrated teacher targets (z_ens, type_probs_ens) from v0.7.3 + v0.9.5-CausalGRPO
      on all Lockbox-disjoint training samples (v073_samples_cache.pt + 110 real live SNe).
    - Trains AstroCubeSTSNKNV096 (native L=128 3L Diff-Attn head + upsampled L=64 v0.9.0 multi-layer taps)
      with Teacher Huber Logit Distillation + Soft-KL Typing + Ground-Truth Focal BCE + 3D Localization!
  Stage 2 (Within-CCD Causal-GRPO + Villar Exotic Zoo + Multi-Layer reLAISS Bank, 3 epochs):
    - Unfreezes top 2 v0.9.0 backbone layers & runs Within-CCD Scoring-Rule GRPO + Multi-Layer Causal
      (z_phys, z_inst) Disentanglement + Deep-SVDD Compact Negative Cluster + Odd<->Even Consistency
      with interleaved teacher-distilled replay!
  Promotion Gate:
    - Evaluates Held-Out Live AWS-S3 (FP, TP, Paired AUROC, Exotic AUROC, Multi-Layer reLAISS AUROC)
      AND all 864 Sealed Lockbox trials (both Clean+Inv AND All-Neg 1% FAR)!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_causal_grpo_rlvr import _collate_samples, _to_dev, build_within_ccd_causal_groups
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st import AstroCubeSTV09, AstroCubeSTV09Config
from snkn.models.causal_grpo_head import (
    causal_disentanglement_loss,
    load_causal_grpo_model,
    scoring_rule_grpo_group_loss,
)
from snkn.models.v096_unified_distilled import AstroCubeSTSNKNV096
from snkn.train import select_device


class DistillDataset(Dataset):
    """Wraps V072Dataset and attaches precomputed (teacher_z_ens, teacher_type_probs) targets."""

    def __init__(self, samples: list[dict], t_ev: np.ndarray, t_prob: np.ndarray, is_train: bool = True):
        self.base = V072Dataset(samples, is_train=is_train, stream_c_dropout=(0.25 if is_train else 0.0))
        self.t_ev = t_ev.astype(np.float32)
        self.t_prob = t_prob.astype(np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        d = self.base[idx]
        d["teacher_ev"] = torch.tensor(self.t_ev[idx], dtype=torch.float32)
        d["teacher_prob"] = torch.from_numpy(self.t_prob[idx])
        return d


@torch.no_grad()
def precompute_teacher_targets(
    samples: list[dict],
    m73: nn.Module,
    m95: nn.Module,
    cal: dict,
    device: torch.device,
    w73: float = 0.75,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact calibrated Dual-Ensemble teacher logits & 8-class probs in ~35s on MPS!"""
    t0 = time.time()
    dl = DataLoader(V072Dataset(samples, is_train=False, stream_c_dropout=0.0), batch_size=batch_size, shuffle=False)
    mu73, sd73 = float(cal["mu73"]), max(float(cal["sd73"]), 1e-4)
    mu95, sd95 = float(cal["mu92"]), max(float(cal["sd92"]), 1e-4)
    evs, probs = [], []
    m73.eval(); m95.eval()
    for b in dl:
        b = _to_dev(b, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            o7 = m73(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            o9 = m95(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
        z7 = (o7.event_logit.float() - mu73) / sd73
        z9 = (o9.event_logit.float() - mu95) / sd95
        # Scale standardized ensemble score cleanly into student logit space (centered near 0 at 1% FAR!)
        z_ens = (w73 * z7 + (1.0 - w73) * z9).clamp(-6.0, 7.5)
        p_ens = w73 * torch.softmax(o7.type_logits.float(), dim=-1) + (1.0 - w73) * torch.softmax(o9.type_logits.float(), dim=-1)
        evs.append(z_ens.cpu().numpy())
        probs.append(p_ens.cpu().numpy())
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[Teacher Distillation Cache] Computed {len(samples)} calibrated Dual-Ensemble targets in {time.time()-t0:.1f}s!", flush=True)
    return np.concatenate(evs, axis=0), np.concatenate(probs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Unified Dual-Scale Distilled Causal-GRPO AstroCubeST-SNKN v0.9.6")
    ap.add_argument("--backbone-ckpt", type=Path, default=ROOT / "runs" / "astro_cube_st_v09" / "astrocube_st_v09_best.pt")
    ap.add_argument("--t73-ckpt", type=Path, default=ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt")
    ap.add_argument("--t95-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v095_causal_grpo.pt")
    ap.add_argument("--ens-eval-json", type=Path, default=ROOT / "runs" / "v073_v095_hybrid_ensemble_eval.json")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v096_unified.pt")
    ap.add_argument("--distill-epochs", type=int, default=6)
    ap.add_argument("--grpo-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    sidecars = V070SidecarStore()
    base_samples = list(torch.load(ROOT / "runs" / "v073_samples_cache.pt", map_location="cpu", weights_only=False))
    ccd_groups, real_live_pos, ho_negs, ho_pos, ho_exotic = build_within_ccd_causal_groups(sidecars, max_live_fp=480, seed=2096)

    all_distill = base_samples + real_live_pos
    rng = np.random.default_rng(2096)

    # Precompute (or load cached) calibrated Dual-Ensemble teacher targets & free teachers immediately!
    cal = json.loads(args.ens_eval_json.read_text())["calibration"]
    ho_neg_dl = DataLoader(V072Dataset(ho_negs, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_pos_dl = DataLoader(V072Dataset(ho_pos, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_exo_dl = DataLoader(V072Dataset(ho_exotic, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False) if ho_exotic else None

    cache_p = ROOT / "runs" / "v096_teacher_cache.npz"
    if cache_p.exists():
        cd = np.load(cache_p)
        if len(cd["t_ev"]) == len(all_distill):
            t_ev, t_prob = cd["t_ev"], cd["t_prob"]
            t_live_auc = float(cd["t_live_auc"])
            t_exo_auc = float(cd["t_exo_auc"])
            print(f"[Teacher Distillation Cache] Loaded {len(t_ev)} cached targets (Teacher Live AUC={t_live_auc:.4f}, Exo={t_exo_auc:.4f})!", flush=True)
        else:
            cache_p.unlink(missing_ok=True)

    if not cache_p.exists():
        m73 = load_v070_cube(args.t73_ckpt, device)
        m95 = load_causal_grpo_model(args.t95_ckpt, device)
        t_ev, t_prob = precompute_teacher_targets(all_distill, m73, m95, cal, device, w73=0.75)

        @torch.no_grad()
        def _eval_teacher_live() -> tuple[float, float]:
            mu73, sd73 = float(cal["mu73"]), max(float(cal["sd73"]), 1e-4)
            mu95, sd95 = float(cal["mu92"]), max(float(cal["sd92"]), 1e-4)
            def _sc(dl):
                out = []
                for b in dl:
                    b = _to_dev(b, device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        o7 = m73(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                        o9 = m95(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                    z = 0.75 * ((o7.event_logit.float() - mu73) / sd73) + 0.25 * ((o9.event_logit.float() - mu95) / sd95)
                    out.append(z.cpu().numpy())
                return np.concatenate(out)
            ns, ps = _sc(ho_neg_dl), _sc(ho_pos_dl)
            auc = float(np.mean(ps[:, None] > ns[None, :]) + 0.5 * np.mean(ps[:, None] == ns[None, :]))
            exo = 0.0
            if ho_exo_dl is not None:
                es = _sc(ho_exo_dl)
                exo = float(np.mean(es[:, None] > ns[None, :]) + 0.5 * np.mean(es[:, None] == ns[None, :]))
            return auc, exo

        t_live_auc, t_exo_auc = _eval_teacher_live()
        np.savez_compressed(cache_p, t_ev=t_ev, t_prob=t_prob, t_live_auc=t_live_auc, t_exo_auc=t_exo_auc)
        print(f"[Dual-Ensemble Teacher on Held-Out Live AWS-S3] Paired AUROC={t_live_auc:.4f} | Exotic AUROC={t_exo_auc:.4f} (cached!)", flush=True)
        del m73, m95
        if device.type == "mps":
            torch.mps.empty_cache()

    # Initialize Unified Dual-Scale AstroCubeST-SNKN v0.9.6 from 120k pretrained v0.9.0 backbone!
    ck_bb = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    bb_cfg = AstroCubeSTV09Config(**ck_bb["cfg"])
    bb_cfg.grad_checkpoint = True
    bb = AstroCubeSTV09(bb_cfg)
    bb.load_state_dict(ck_bb["model"], strict=False)
    head_cfg = dict(d_head=160, n_heads=4, n_layers=3, n_classes=8, d_latent=64, bank_size=256, dropout=0.10, logit_cap=8.0)
    student = AstroCubeSTSNKNV096(bb, **head_cfg).to(device)
    student.freeze_backbone(unfreeze_last_layers=0)
    n_tot = sum(p.numel() for p in student.parameters())
    n_tr = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[AstroCubeST-SNKN v0.9.6 Unified] total={n_tot/1e6:.2f}M params | Stage-1 trainable={n_tr/1e6:.2f}M", flush=True)

    # Split 10% validation from distill pool
    perm = rng.permutation(len(all_distill))
    n_va = max(250, int(0.10 * len(all_distill)))
    va_i, tr_i = perm[:n_va], perm[n_va:]
    tr_dl = DataLoader(DistillDataset([all_distill[i] for i in tr_i], t_ev[tr_i], t_prob[tr_i], is_train=True), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_dl = DataLoader(DistillDataset([all_distill[i] for i in va_i], t_ev[va_i], t_prob[va_i], is_train=False), batch_size=args.batch_size, shuffle=False)

    @torch.no_grad()
    def _eval_student_val_and_live() -> dict[str, float]:
        student.eval()
        vp, vn = [], []
        for b in va_dl:
            b = _to_dev(b, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = student(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            ev = o.event_logit.float().cpu().numpy()
            lb = b["label"].cpu().numpy()
            for s_v, l_v in zip(ev, lb):
                (vp if l_v > 0.5 else vn).append(float(s_v))
        vpa, vna = np.array(vp), np.array(vn)
        th02 = float(np.quantile(vna, 0.98))
        rec02 = float(np.mean(vpa >= th02))

        def _sc(dl):
            ls = []
            for b in dl:
                b = _to_dev(b, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    o = student(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                ls.append(o.event_logit.float().cpu().numpy())
            return np.concatenate(ls)
        ns, ps = _sc(ho_neg_dl), _sc(ho_pos_dl)
        live_auc = float(np.mean(ps[:, None] > ns[None, :]) + 0.5 * np.mean(ps[:, None] == ns[None, :]))
        exo_auc = 0.0
        if ho_exo_dl is not None:
            es = _sc(ho_exo_dl)
            exo_auc = float(np.mean(es[:, None] > ns[None, :]) + 0.5 * np.mean(es[:, None] == ns[None, :]))
        return {
            "val_rec02": rec02,
            "val_th02": th02,
            "live_fp": float(np.mean(ns >= th02)),
            "live_tp": float(np.mean(ps >= th02)),
            "live_auc": live_auc,
            "exo_auc": exo_auc,
        }

    # === STAGE 1: Ensemble Knowledge Distillation (Head Warmup on Native L=128 + L=64 v0.9.0) ===
    opt1 = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=5.0e-4, weight_decay=1e-2)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.distill_epochs, eta_min=5e-5)

    for ep in range(1, args.distill_epochs + 1):
        t0 = time.time()
        student.train()
        tot_l, n_b = 0.0, 0
        for b_i, b in enumerate(tr_dl):
            b = _to_dev(b, device)
            opt1.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = student(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            ev = o.event_logit.float()
            lbl = b["label"]
            bce = F.binary_cross_entropy_with_logits(ev, lbl, reduction="none")
            p_s = torch.sigmoid(ev)
            pt = torch.where(lbl > 0.5, p_s, 1.0 - p_s)
            loss_ev = (((1.0 - pt).pow(1.5)) * bce * b["weight"]).mean()
            loss_tail = (F.relu(ev - 0.35).pow(2) * (1.0 - lbl)).mean()
            # Ensemble Teacher Logit + 8-Class Soft Distillation!
            loss_kd_ev = F.smooth_l1_loss(ev, b["teacher_ev"])
            log_p_st = F.log_softmax(o.type_logits.float(), dim=-1)
            loss_kd_cls = -(b["teacher_prob"] * log_p_st).sum(dim=-1).mean()
            # Native L=128 3D Spatiotemporal Localization + Physics Regression
            st_bce = F.binary_cross_entropy_with_logits(o.st_logits.float(), b["st_target"], reduction="none")
            pos_w = 1.0 + 25.0 * b["st_target"]
            st_m = b["valid"].unsqueeze(-1).expand_as(st_bce)
            t_ms = ((lbl < 0.5) | (b["has_loc"] > 0.5)).float()
            loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_ms).mean()
            loss_cls = F.cross_entropy(o.type_logits.float(), b["type_cls"], label_smoothing=0.04)
            loss_phys = (F.smooth_l1_loss(o.phys_params.float(), b["phys"], reduction="none").mean(dim=-1) * b["has_phys"]).mean()

            loss = loss_ev + 0.30 * loss_tail + 0.65 * loss_kd_ev + 0.35 * loss_kd_cls + 0.70 * loss_loc + 0.25 * loss_cls + 0.15 * loss_phys
            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                opt1.step()
                tot_l += float(loss.item())
                n_b += 1
            if device.type == "mps" and (b_i + 1) % 60 == 0:
                torch.mps.empty_cache()
        sched1.step()
        m = _eval_student_val_and_live()
        print(
            f"  [v0.9.6 Stage-1 Distill Ep {ep:02d}/{args.distill_epochs}] loss={tot_l/max(n_b,1):.4f} | "
            f"val_rec@2%={100*m['val_rec02']:.1f}% (th={m['val_th02']:+.2f}) | "
            f"Live FP={100*m['live_fp']:.1f}% TP={100*m['live_tp']:.1f}% | Paired AUROC={m['live_auc']:.4f} | Exo={m['exo_auc']:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )

    # Snapshot Stage-1 student as KL reference for Stage-2 Causal-GRPO!
    ref_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    ref_bb = AstroCubeSTV09(bb_cfg)
    ref_model = AstroCubeSTSNKNV096(ref_bb, **head_cfg).to(device)
    ref_model.load_state_dict(ref_sd, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # === STAGE 2: Within-CCD Causal-GRPO + Villar Exotic Zoo + Multi-Layer reLAISS + Odd<->Even ===
    student.freeze_backbone(unfreeze_last_layers=2)
    opt2 = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=4.5e-5, weight_decay=1e-2)
    ccd_keys = [k for k, v in ccd_groups.items() if len(v) >= 2]
    anc_dl = DataLoader(DistillDataset([all_distill[i] for i in tr_i], t_ev[tr_i], t_prob[tr_i], is_train=True), batch_size=args.batch_size, shuffle=True, drop_last=True)

    for ep in range(1, args.grpo_epochs + 1):
        t0 = time.time()
        student.train()
        grpo_batches = []
        for ck in ccd_keys:
            pairs = list(ccd_groups[ck])
            rng.shuffle(pairs)
            for i in range(0, len(pairs), 4):
                chunk = pairs[i : i + 4]
                if len(chunk) >= 2:
                    grpo_batches.append(chunk)
        rng.shuffle(grpo_batches)

        anc_iter = iter(anc_dl)
        tot_l, ci_acc, cp_acc, ns_ep = 0.0, 0.0, 0.0, 0
        for step_i, pchunk in enumerate(grpo_batches):
            opt2.zero_grad(set_to_none=True)
            P = len(pchunk)
            bg = _to_dev(_collate_samples([p[0] for p in pchunk] + [p[1] for p in pchunk], is_train=True), device)

            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                ref_ev = ref_model(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], bg["valid"], tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"]).event_logit.float()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = student(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], bg["valid"], tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"])

            loss_grpo = scoring_rule_grpo_group_loss(o.event_logit, ref_ev, bg["label"], o.type_logits.float(), bg["type_cls"], lambda_kl=0.50)
            loss_causal, cdiag = causal_disentanglement_loss(o.z_phys[:P], o.z_inst[:P], o.z_phys[P:], o.z_inst[P:])
            st_bce = F.binary_cross_entropy_with_logits(o.st_logits.float(), bg["st_target"], reduction="none")
            st_m = bg["valid"].unsqueeze(-1).expand_as(st_bce)
            t_ms = ((bg["label"] < 0.5) | (bg["has_loc"] > 0.5)).float()
            loss_loc = (((st_bce * (1.0 + 25.0 * bg["st_target"]) * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_ms).mean()

            loss_ccd = loss_grpo + 0.45 * loss_causal + 0.55 * loss_loc
            if torch.isfinite(loss_ccd):
                loss_ccd.backward()
                tot_l += float(loss_ccd.item()); ci_acc += cdiag["cos_inst"]; cp_acc += cdiag["cos_phys"]; ns_ep += 1
            del o, loss_grpo, loss_causal, loss_loc, loss_ccd

            # Single-graph stop-gradient Odd<->Even cadence consistency
            if step_i % 2 == 0:
                L_t = bg["valid"].shape[1]
                even_m = torch.zeros(L_t, device=device, dtype=bg["valid"].dtype); even_m[0::2] = 1.0
                va_ev, va_od = bg["valid"] * even_m.unsqueeze(0), bg["valid"] * (1.0 - even_m).unsqueeze(0)
                va_g, va_r = (va_ev, va_od) if (step_i % 4 == 0) else (va_od, va_ev)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ev_r = student(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], va_r, tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"]).event_logit.float()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ev_g = student(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], va_g, tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"]).event_logit.float()
                loss_oe = 0.20 * ((ev_g[P:] - ev_r[P:]).pow(2).mean() + 0.5 * F.relu(ev_g[:P] - 0.30).pow(2).mean())
                if torch.isfinite(loss_oe):
                    loss_oe.backward()
                del ev_g, ev_r, loss_oe

            nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
            opt2.step()

            # Interleaved Teacher-Distilled Lockbox Anchor Replay (2 steps)
            for _ in range(2):
                try:
                    ba = next(anc_iter)
                except StopIteration:
                    anc_iter = iter(anc_dl)
                    ba = next(anc_iter)
                ba = _to_dev(ba, device)
                opt2.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ra = ref_model(ba["tok_a"], ba["tok_b"], ba["times"], ba["coords"], ba["is_outer"], ba["valid"], tok_c_core=ba["tok_c"], gaia_prior_core=ba["gaia_p"]).event_logit.float()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    oa = student(ba["tok_a"], ba["tok_b"], ba["times"], ba["coords"], ba["is_outer"], ba["valid"], tok_c_core=ba["tok_c"], gaia_prior_core=ba["gaia_p"])
                ev_a = oa.event_logit.float()
                bce_a = F.binary_cross_entropy_with_logits(ev_a, ba["label"], reduction="none")
                p_a = torch.sigmoid(ev_a)
                pt_a = torch.where(ba["label"] > 0.5, p_a, 1.0 - p_a)
                l_ev = (((1.0 - pt_a).pow(1.5)) * bce_a * ba["weight"]).mean()
                l_kd = F.smooth_l1_loss(ev_a, ba["teacher_ev"])
                l_kl = F.mse_loss(ev_a, ra)
                st_a = F.binary_cross_entropy_with_logits(oa.st_logits.float(), ba["st_target"], reduction="none")
                st_ma = ba["valid"].unsqueeze(-1).expand_as(st_a)
                t_ma = ((ba["label"] < 0.5) | (ba["has_loc"] > 0.5)).float()
                l_loc = (((st_a * (1.0 + 25.0 * ba["st_target"]) * st_ma).sum(dim=(1, 2)) / st_ma.sum(dim=(1, 2)).clamp(min=1.0)) * t_ma).mean()
                l_anc = l_ev + 0.55 * l_kd + 0.55 * l_loc + 0.45 * l_kl
                if torch.isfinite(l_anc):
                    l_anc.backward()
                    nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                    opt2.step()

            if device.type == "mps" and (step_i + 1) % 30 == 0:
                torch.mps.empty_cache()

        m = _eval_student_val_and_live()
        print(
            f"  [v0.9.6 Stage-2 CausalGRPO Ep {ep:02d}/{args.grpo_epochs}] loss={tot_l/max(ns_ep,1):.4f} | "
            f"cos_i={ci_acc/max(ns_ep,1):+.3f} cos_p={cp_acc/max(ns_ep,1):+.3f} | "
            f"val_rec@2%={100*m['val_rec02']:.1f}% | Live FP={100*m['live_fp']:.1f}% TP={100*m['live_tp']:.1f}% | "
            f"Paired AUROC={m['live_auc']:.4f} | Exo={m['exo_auc']:.4f} | {time.time()-t0:.1f}s | {format_memory_status()}",
            flush=True,
        )

    # Populate Multi-Layer reLAISS 256-vector z_phys artifact prototype bank!
    student.eval()
    all_neg_tr = [p[0] for pairs in ccd_groups.values() for p in pairs]
    bank_dl = DataLoader(V072Dataset(all_neg_tr[:320], is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    zb_l = []
    with torch.no_grad():
        for b in bank_dl:
            b = _to_dev(b, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = student(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            zb_l.append(o.z_phys.float().cpu())
    if zb_l:
        zb = torch.cat(zb_l, dim=0)
        idx_b = np.linspace(0, len(zb) - 1, min(256, len(zb)), dtype=int)
        bt = F.normalize(zb[idx_b], dim=-1)
        if len(bt) < 256:
            bt = torch.cat([bt, bt[: 256 - len(bt)]], dim=0)
        student.artifact_bank.copy_(bt.to(device))
        student.bank_ready.fill_(1)

    @torch.no_grad()
    def _anom(dl):
        out_a = []
        for b in dl:
            b = _to_dev(b, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = student(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            out_a.append(o.relaiss_anomaly.float().cpu().numpy())
        return np.concatenate(out_a)

    an_neg, an_pos = _anom(ho_neg_dl), _anom(ho_pos_dl)
    rel_auc = float(np.mean(an_pos[:, None] > an_neg[None, :]) + 0.5 * np.mean(an_pos[:, None] == an_neg[None, :]))
    rel_exo = 0.0
    if ho_exo_dl is not None:
        an_exo = _anom(ho_exo_dl)
        rel_exo = float(np.mean(an_exo[:, None] > an_neg[None, :]) + 0.5 * np.mean(an_exo[:, None] == an_neg[None, :]))
    print(f"[Multi-Layer reLAISS Bank] Live Pos AUROC={rel_auc:.4f} | Exotic(LFBOT/Precursor) AUROC={rel_exo:.4f}", flush=True)

    torch.save(
        {
            "version": "0.9.6-unified-causal-grpo",
            "arch": "AstroCubeSTSNKNV096",
            "backbone_cfg": ck_bb["cfg"],
            "head_cfg": head_cfg,
            "state_dict": student.state_dict(),
        },
        args.out_ckpt,
    )
    print(f"Saved Unified v0.9.6 -> {args.out_ckpt}. Running full 864-trial Sealed Lockbox gate...", flush=True)

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    det = AstroLoopSNKNCubeV070Detector(student.eval(), sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det, trials)
    print(
        f"v0.9.6-Unified Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )

    # Also compute All-Neg 1% FAR metrics directly so we can compare apples-to-apples with Dual Ensemble!
    sc_all, cats, mags = [], [], []
    for tr in trials:
        sgn = -1 if tr.category == "neg_inv" else 1
        ev = det.detect(tr.cube, sign=sgn)
        sc_all.append(float(ev[0].score) if ev else -10.0)
        cats.append(tr.category)
        mags.append(float(tr.true_mag) if tr.true_mag is not None else 99.0)
    sc_all, cats, mags = np.array(sc_all), np.array(cats), np.array(mags)
    neg_all = (cats == "neg_clean") | (cats == "neg_inv") | (cats == "neg_asteroid") | (cats == "neg_flare")
    th_all = float(np.quantile(sc_all[neg_all], 0.99))
    all_neg_row = {
        "th01_all_neg": round(th_all, 4),
        "real_sn_allneg": round(float(np.mean(sc_all[cats == "real_sn"] >= th_all)), 4),
        "bright_sn_allneg": round(float(np.mean(sc_all[(cats == "real_sn") & (mags <= 17.5)] >= th_all)), 4),
        "kn_nuc_allneg": round(float(np.mean(sc_all[cats == "inj_kn_nuc"] >= th_all)), 4),
        "kn_off_allneg": round(float(np.mean(sc_all[cats == "inj_kn_off"] >= th_all)), 4),
        "sn_off_allneg": round(float(np.mean(sc_all[cats == "inj_sn_off"] >= th_all)), 4),
        "ast_rej": round(float(np.mean(sc_all[cats == "neg_asteroid"] < th_all)), 4),
        "flare_rej": round(float(np.mean(sc_all[cats == "neg_flare"] < th_all)), 4),
        "inv_null": round(float(np.mean(sc_all[cats == "neg_inv"] >= th_all)), 4),
    }
    print(
        f"v0.9.6-Unified All-Neg 1% FAR (th={th_all:+.2f}): RealSN={100*all_neg_row['real_sn_allneg']:.1f}% | "
        f"Bright={100*all_neg_row['bright_sn_allneg']:.1f}% | KN_Nuc={100*all_neg_row['kn_nuc_allneg']:.1f}% | "
        f"KN_Off={100*all_neg_row['kn_off_allneg']:.1f}% | SN_Off={100*all_neg_row['sn_off_allneg']:.1f}% | "
        f"Ast={100*all_neg_row['ast_rej']:.1f}% | Fl={100*all_neg_row['flare_rej']:.1f}% | Inv={100*all_neg_row['inv_null']:.1f}%",
        flush=True,
    )

    m_fin = _eval_student_val_and_live()
    out_p = ROOT / "runs" / "v096_unified_distilled_eval.json"
    out_p.write_text(
        json.dumps(
            {
                "version": "0.9.6-unified-causal-grpo",
                "teacher_live": {"paired_auc": t_live_auc, "exo_auc": t_exo_auc},
                "student_live": {**m_fin, "relaiss_auc": rel_auc, "relaiss_exo_auc": rel_exo},
                "lockbox_v096": r_lb,
                "lockbox_allneg": all_neg_row,
            },
            indent=2,
        )
    )
    print(f"Saved {out_p} ✓", flush=True)


if __name__ == "__main__":
    main()
