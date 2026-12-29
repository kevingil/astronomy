#!/usr/bin/env python3
"""Causal Physics-vs-Instrument Disentanglement + Within-CCD Scoring-Rule GRPO + reLAISS RLVR Trainer!

Supports BOTH model families (zero new pretraining required!):
  --family v07  : v0.7.3      -> v0.7.5-CausalGRPO (checkpoints/astroloop_snkn_cube_v075_causal_grpo.pt)
  --family v09  : v0.9.4-RLVR -> v0.9.5-CausalGRPO (checkpoints/astrocube_st_snkn_v095_causal_grpo.pt)

Combines 4 research-grounded methods from V. Ashley Villar (2024-2026), 2026 RL, and SkyDex kilonovae-in-tess:
  1. Causal Disentanglement (Villar et al., arXiv:2507.05333):
     Orthogonal (z_phys, z_inst) latents via live CCD observational triplets so event_logit depends ONLY on z_phys.
  2. Within-CCD Scoring-Rule GRPO + Villar Weighted Hierarchical Cross-Entropy (arXiv:2312.02266):
     Groups candidates from the SAME live CCD (6 live AWS-S3 FPs + 6 1:1 paired counterfactual injections)
     so CCD-wide Earthshine/focus shifts cancel automatically inside the group advantage!
  3. Villar Exotic Physics-Emulator Curriculum (arXiv:2402.05871, 2607.20599, 2607.07819, 2612.25341):
     Trains across Kilonovae (blue/red viewing angles), Fast LFBOTs / Orphan GRB Afterglows,
     Double-Peaked Binary-Merger Precursors (SN 2023zkd style), and Slow/Half-Sector SNe Ia/II!
  4. @SinatrasC Odd<->Even Cadence Consistency + reLAISS (arXiv:2507.13449) Artifact Prototype Bank:
     Enforces odd/even temporal consistency and builds a 256-vector z_phys artifact bank for OOD discovery!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_astro_cube_st_v092_snkn import load_v092_snkn
from scripts.train_rlvr_policy_v093 import _is_near_lockbox, _load_lockbox_sky_coords
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset, _extract_v072_shifted_sample
from scripts.train_v073_snkn import load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import CubeFeatureConfig
from snkn.data.cube import load_cube_npz
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.causal_grpo_head import (
    CausalDisentangleWrapper,
    causal_disentanglement_loss,
    infer_pool_dim,
    scoring_rule_grpo_group_loss,
)
from snkn.physics import estimate_local_psf_sigma, generate_kn_flux_curve, generate_sn_flux_curve, inject_stationary_transient
from snkn.train import select_device

CCD_TAG_RE = re.compile(r"FFI_(S\d+_\d-\d)_")


def _generate_villar_exotic_lc(
    times: np.ndarray,
    tmin: float,
    tmax: float,
    kind: str,
    mag: float,
    rng: np.random.Generator,
    zp: float = 20.44,
) -> tuple[np.ndarray, float, int, tuple[float, float, float]]:
    """Sample from Ashley Villar's rare-transient zoo: KN (blue/red), LFBOT/Orphan-GRB, Precursor-Merger, SN Ia/II."""
    peak_flux = float(10.0 ** (-0.4 * (mag - zp)))
    span = max(tmax - tmin, 6.0)

    if kind == "kn":
        tp = float(rng.uniform(tmin + 1.5, tmax - 2.5))
        lc, tp = generate_kn_flux_curve(times, tp, peak_mag=mag, variant="gw170817", rng=rng)
        return lc, tp, 4, (1.0, 3.8, mag)

    if kind == "lfbot_grb":
        # Fast rise (0.25-1.1d) + power-law decay (1.5-4.5d): LFBOT / orphan GRB afterglow / 200-s SBO
        tp = float(rng.uniform(tmin + 1.2, tmax - 2.0))
        t_rise = float(rng.uniform(0.25, 1.1))
        t_fade = float(rng.uniform(1.5, 4.5))
        dt = times - tp
        lc = np.where(
            dt < 0.0,
            peak_flux * np.exp(-0.5 * (dt / max(t_rise, 0.15)) ** 2),
            peak_flux * np.power(1.0 + np.maximum(dt, 0.0) / max(t_fade, 0.5), -1.6),
        ).astype(np.float32)
        return lc, tp, 4, (t_rise, t_fade, mag)

    if kind == "precursor_merger":
        # Villar arXiv:2607.20599 / SN 2023zkd double-peaked binary-merger precursor + main explosion!
        tp_main = float(rng.uniform(tmin + 0.55 * span, tmax - 1.5))
        tp_prec = tp_main - float(rng.uniform(5.0, 11.0))
        prec_amp = peak_flux * float(rng.uniform(0.22, 0.45))
        prec = prec_amp * np.exp(-0.5 * ((times - tp_prec) / float(rng.uniform(1.5, 3.0))) ** 2)
        dt = times - tp_main
        main = np.where(
            dt < 0.0,
            peak_flux * np.exp(-0.5 * (dt / 3.2) ** 2),
            peak_flux * np.exp(-dt / 9.5),
        )
        return (prec + main).astype(np.float32), tp_main, 2, (3.2, 9.5, mag)

    # Slow / half-sector SN Ia or SN II
    tp = float(rng.uniform(tmin - 4.0, tmax + 2.0))
    sub = "sn_ia" if rng.random() < 0.55 else "sn_ii"
    lc, tp = generate_sn_flux_curve(times, tp, peak_mag=mag, subtype=sub, rng=rng)
    cls_i = 1 if sub == "sn_ia" else 2
    return lc, tp, cls_i, (10.0, 22.0, mag)


def build_within_ccd_causal_groups(
    sidecars: V070SidecarStore,
    max_live_fp: int = 480,
    seed: int = 2095,
) -> tuple[dict[str, list[tuple[dict, dict]]], list[dict], list[dict], list[dict], list[dict]]:
    """Build strictly Lockbox-disjoint within-CCD paired (live_fp, live_fp+Villar_transient) groups!

    Returns:
      ccd_groups: {ccd_id: [(s_neg, s_pos), ...]} for Within-CCD GRPO + Causal Disentanglement
      real_live_pos: real Lockbox-disjoint live harvested SNe
      ho_negs, ho_pos: held-out paired live AWS-S3 FP vs paired SN/KN
      ho_exotic: held-out unseen exotic LFBOT/Precursor transients for reLAISS OOD anomaly eval!
    """
    rlvr_log = ROOT / "runs" / "rlvr_live_rewards.jsonl"
    by_cid: dict[str, dict] = {}
    for ln in rlvr_log.read_text().splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            cid = str(r.get("cube_id", ""))
            if not cid:
                continue
            prev = by_cid.get(cid)
            if prev is None or r.get("stage") == "stage4_forensic_oracle":
                by_cid[cid] = r
        except Exception:
            continue

    lb_coords = _load_lockbox_sky_coords()
    cube_cfg = CubeFeatureConfig(token_features=10)
    rng = np.random.default_rng(seed)

    s4 = sorted(
        [r for r in by_cid.values() if float(r.get("label", 0.0)) < 0.5 and r.get("stage") == "stage4_forensic_oracle"],
        key=lambda r: float(r.get("score_3d", 0.0)),
        reverse=True,
    )
    s3 = sorted(
        [r for r in by_cid.values() if float(r.get("label", 0.0)) < 0.5 and r.get("stage") != "stage4_forensic_oracle"],
        key=lambda r: float(r.get("score_3d", 0.0)),
        reverse=True,
    )
    fp_rows = s4[: min(len(s4), max_live_fp // 2)] + s3[: max(0, max_live_fp - min(len(s4), max_live_fp // 2))]

    perm = rng.permutation(len(fp_rows))
    ho_set = set(perm[: max(60, int(0.18 * len(fp_rows)))].tolist())

    ccd_groups: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    ho_negs, ho_pos, ho_exotic = [], [], []
    kinds = ["kn", "lfbot_grb", "sn", "sn", "precursor_merger", "kn", "sn", "lfbot_grb"]

    for idx_r, r in enumerate(fp_rows):
        cp = r.get("cube_path") or f"data/rlvr_live_feedback/{r['cube_id']}.npz"
        p = ROOT / cp
        if not p.exists() or _is_near_lockbox(float(r.get("ra", 0.0)), float(r.get("dec", 0.0)), lb_coords):
            continue
        c = load_cube_npz(p)
        if c is None or len(c.time) < 35:
            continue

        s_neg = _extract_v072_shifted_sample(c, 0, 0, 1, 0.0, 0, None, None, None, None, 2.0, cube_cfg, sidecars)
        if s_neg is None:
            continue

        t_good = c.time[(c.quality == 0) & np.isfinite(c.time)]
        if len(t_good) < 30:
            continue
        tmin, tmax = float(t_good[0]), float(t_good[-1])
        psf_s = estimate_local_psf_sigma(np.nanmedian(c.flux, axis=0))
        cx = float(rng.uniform(5.2, 11.8))
        cy = float(rng.uniform(5.2, 11.8))
        mag = float(rng.uniform(16.0, 18.6))
        kind = kinds[idx_r % len(kinds)]
        lc, tp, cls_i, phys_i = _generate_villar_exotic_lc(c.time, tmin, tmax, kind, mag, rng)
        c_pos = dataclasses.replace(c, flux=inject_stationary_transient(c.flux, c.time, lc, cx, cy, psf_sigma=psf_s, rng=rng))
        s_pos = _extract_v072_shifted_sample(c_pos, 0, 0, 1, 1.0, cls_i, tp, cx, cy, phys_i, 2.2, cube_cfg, sidecars)
        if s_pos is None:
            continue

        if idx_r in ho_set:
            ho_negs.append(s_neg)
            ho_pos.append(s_pos)
            if kind in ("lfbot_grb", "precursor_merger"):
                ho_exotic.append(s_pos)
        else:
            m_ccd = CCD_TAG_RE.search(str(r["cube_id"]))
            ccd_id = m_ccd.group(1) if m_ccd else "S_MISC"
            ccd_groups[ccd_id].append((s_neg, s_pos))

    real_live_pos: list[dict] = []
    for item in load_lockbox_disjoint_harvested_sne():
        c = item["cube"]
        if _is_near_lockbox(float(c.ra), float(c.dec), lb_coords):
            continue
        tx0, ty0 = float(c.target_xy[0]), float(c.target_xy[1])
        for dx, dy in [(0, 0), (2, -1)]:
            s = _extract_v072_shifted_sample(c, dx, dy, 1, 1.0, item["cls_id"], item["tpeak"], tx0, ty0, item["phys"], 3.0, cube_cfg, sidecars)
            if s is not None:
                real_live_pos.append(s)

    n_pairs = sum(len(v) for v in ccd_groups.values())
    print(
        f"[Causal-GRPO Groups] {len(ccd_groups)} live CCDs, {n_pairs} paired live cubes + {len(real_live_pos)} real live SNe | "
        f"Held-out: {len(ho_negs)} live FPs, {len(ho_pos)} paired pos ({len(ho_exotic)} exotic LFBOT/Precursor)!",
        flush=True,
    )
    return dict(ccd_groups), real_live_pos, ho_negs, ho_pos, ho_exotic


def _collate_samples(samples: list[dict], is_train: bool = True) -> dict[str, torch.Tensor]:
    ds = V072Dataset(samples, is_train=is_train, stream_c_dropout=(0.25 if is_train else 0.0))
    items = [ds[i] for i in range(len(ds))]
    return {k: torch.stack([it[k] for it in items], dim=0) for k in items[0].keys()}


def _to_dev(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal Disentanglement + Within-CCD Scoring-Rule GRPO + reLAISS RLVR")
    ap.add_argument("--family", choices=["v07", "v09", "v010", "v0103", "v0104"], required=True)
    ap.add_argument("--ref-ckpt", type=Path, default=None)
    ap.add_argument("--out-ckpt", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-live-fp", type=int, default=480, help="Max live AWS-S3 FPs to pair into within-CCD GRPO groups")
    ap.add_argument("--group-pairs", type=int, default=4, help="Pairs per within-CCD GRPO group (batch=2*group_pairs)")
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--lambda-kl", type=float, default=0.45)
    ap.add_argument("--lambda-causal", type=float, default=0.35)
    ap.add_argument("--lambda-oe", type=float, default=0.20)
    ap.add_argument("--ver-tag", type=str, default="", help="Optional explicit version tag (e.g. 0.7.6-causal-grpo)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional explicit eval JSON output path")
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    if args.ref_ckpt is None:
        args.ref_ckpt = (
            ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt"
            if args.family == "v07"
            else (
                ROOT / "checkpoints" / "astrocube_st_snkn_v0101.pt"
                if args.family == "v010"
                else ROOT / "checkpoints" / "astrocube_st_snkn_v094_rlvr.pt"
            )
        )
    if args.out_ckpt is None:
        args.out_ckpt = (
            ROOT / "checkpoints" / "astroloop_snkn_cube_v075_causal_grpo.pt"
            if args.family == "v07"
            else (
                ROOT / "checkpoints" / "astrocube_st_snkn_v0102_causal_grpo.pt"
                if args.family == "v010"
                else ROOT / "checkpoints" / "astrocube_st_snkn_v095_causal_grpo.pt"
            )
        )

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(0.68)

    sidecars = V070SidecarStore()
    ccd_groups, real_live_pos, ho_negs, ho_pos, ho_exotic = build_within_ccd_causal_groups(sidecars, max_live_fp=args.max_live_fp)
    base_samples = list(torch.load(ROOT / "runs" / "v073_samples_cache.pt", map_location="cpu", weights_only=False))
    rng = np.random.default_rng(2095 if args.family == "v09" else 2075)
    anc_pool = [base_samples[i] for i in rng.choice(len(base_samples), size=min(len(base_samples), 2400), replace=False)] + real_live_pos

    ck_ref = torch.load(args.ref_ckpt, map_location="cpu", weights_only=False)
    if args.family == "v0104":
        from snkn.models.v0104_snkn import load_v0104_snkn

        ref_base = load_v0104_snkn(args.ref_ckpt, device)
        pol_base = load_v0104_snkn(args.ref_ckpt, device)
        pol_base.grad_checkpoint = True
        pol_base.backbone.cfg.grad_checkpoint = True
        pol_base.freeze_backbone(unfreeze_last_layers=2)
        eval_th = 0.650
    elif args.family == "v0103":
        from snkn.models.v0103_snkn import load_v0103_snkn

        ref_base = load_v0103_snkn(args.ref_ckpt, device)
        pol_base = load_v0103_snkn(args.ref_ckpt, device)
        pol_base.grad_checkpoint = True
        pol_base.backbone.cfg.grad_checkpoint = True
        pol_base.freeze_backbone(unfreeze_last_layers=2)
        eval_th = 0.650
    elif args.family == "v010":
        from snkn.models.v010_snkn import load_v010_snkn

        ref_base = load_v010_snkn(args.ref_ckpt, device)
        pol_base = load_v010_snkn(args.ref_ckpt, device)
        pol_base.backbone.cfg.grad_checkpoint = True
        pol_base.freeze_backbone(unfreeze_last_layers=2)
        eval_th = 0.650
    elif args.family == "v09":
        ref_base = load_v092_snkn(args.ref_ckpt, device)
        pol_base = load_v092_snkn(args.ref_ckpt, device)
        pol_base.backbone.cfg.grad_checkpoint = True
        pol_base.freeze_backbone(unfreeze_last_layers=2)
        eval_th = 0.647
    else:
        ref_base = load_v070_cube(args.ref_ckpt, device)
        pol_base = load_v070_cube(args.ref_ckpt, device)
        pol_base.freeze_backbone(unfreeze_coda_layers=1)
        eval_th = 0.650

    for p in ref_base.parameters():
        p.requires_grad = False
    ref_base.eval()

    d_pool = infer_pool_dim(pol_base)
    policy = CausalDisentangleWrapper(pol_base, d_pool=d_pool, d_latent=64, bank_size=256).to(device)

    # Higher LR for fresh Causal/reLAISS heads, conservative LR for pretrained base weights
    head_params = list(policy.phys_enc.parameters()) + list(policy.inst_enc.parameters()) + list(policy.phys_delta.parameters())
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in policy.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.lr * 8.0, "weight_decay": 1e-2},
        ]
    )

    ho_neg_dl = DataLoader(V072Dataset(ho_negs, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_pos_dl = DataLoader(V072Dataset(ho_pos, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    ho_exo_dl = DataLoader(V072Dataset(ho_exotic, is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False) if ho_exotic else None

    def _eval_live(mdl: nn.Module) -> dict[str, float]:
        mdl.eval()

        def _run_dl(dl):
            ls, zs = [], []
            with torch.no_grad():
                for b in dl:
                    b = _to_dev(b, device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        o = mdl(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                    ls.append(o.event_logit.float().cpu().numpy())
                    if hasattr(o, "z_phys"):
                        zs.append(o.z_phys.float().cpu().numpy())
            return np.concatenate(ls), (np.concatenate(zs, axis=0) if zs else None)

        ns, nz = _run_dl(ho_neg_dl)
        ps, pz = _run_dl(ho_pos_dl)
        auc = float(np.mean(ps[:, None] > ns[None, :]) + 0.5 * np.mean(ps[:, None] == ns[None, :]))
        exo_auc = 0.0
        if ho_exo_dl is not None:
            es, _ = _run_dl(ho_exo_dl)
            exo_auc = float(np.mean(es[:, None] > ns[None, :]) + 0.5 * np.mean(es[:, None] == ns[None, :]))
        return {
            "fp": float(np.mean(ns >= eval_th)),
            "tp": float(np.mean(ps >= eval_th)),
            "auc": auc,
            "exo_auc": exo_auc,
        }

    pre = _eval_live(ref_base)
    print(
        f"[Baseline {args.family} on Held-Out Live AWS-S3] FP={100*pre['fp']:.1f}% | TP={100*pre['tp']:.1f}% | "
        f"Paired AUROC={pre['auc']:.4f} | Exotic(LFBOT/Precursor) AUROC={pre['exo_auc']:.4f}",
        flush=True,
    )

    ccd_keys = [k for k, v in ccd_groups.items() if len(v) >= 2]
    anc_loader = DataLoader(V072Dataset(anc_pool, is_train=True, stream_c_dropout=0.25), batch_size=8, shuffle=True, drop_last=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        policy.train()
        # Build within-CCD batches (preserving same-CCD grouping for GRPO + Causal Triplets!)
        grpo_batches: list[list[tuple[dict, dict]]] = []
        for ck in ccd_keys:
            pairs = list(ccd_groups[ck])
            rng.shuffle(pairs)
            for i in range(0, len(pairs), args.group_pairs):
                chunk = pairs[i : i + args.group_pairs]
                if len(chunk) >= 2:
                    grpo_batches.append(chunk)
        rng.shuffle(grpo_batches)

        anc_iter = iter(anc_loader)
        tot_l, cos_i_acc, cos_p_acc, n_steps = 0.0, 0.0, 0.0, 0

        for step_i, pair_chunk in enumerate(grpo_batches):
            opt.zero_grad(set_to_none=True)
            negs_c = [p[0] for p in pair_chunk]
            pos_c = [p[1] for p in pair_chunk]
            P = len(pair_chunk)
            bg = _to_dev(_collate_samples(negs_c + pos_c, is_train=True), device)

            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                ref_ev = ref_base(
                    bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], bg["valid"],
                    tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"],
                ).event_logit.float()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                out = policy(
                    bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], bg["valid"],
                    tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"],
                )

            # 1. Within-CCD Scoring-Rule GRPO + Villar Hierarchical Taxonomy Loss
            loss_grpo = scoring_rule_grpo_group_loss(
                out.event_logit, ref_ev, bg["label"], out.type_logits.float(), bg["type_cls"], lambda_kl=args.lambda_kl
            )

            # 2. Causal (z_phys, z_inst) Disentanglement on exact same-cube pairs & same-CCD group!
            loss_causal, cdiag = causal_disentanglement_loss(
                out.z_phys[:P], out.z_inst[:P], out.z_phys[P:], out.z_inst[P:]
            )

            # 3. 3D Spatiotemporal Localization Loss
            st_bce = F.binary_cross_entropy_with_logits(out.st_logits.float(), bg["st_target"], reduction="none")
            pos_w = 1.0 + 25.0 * bg["st_target"]
            st_m = bg["valid"].unsqueeze(-1).expand_as(st_bce)
            t_mask_s = ((bg["label"] < 0.5) | (bg["has_loc"] > 0.5)).float()
            loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_mask_s).mean()

            loss_ccd = loss_grpo + args.lambda_causal * loss_causal + 0.55 * loss_loc
            if torch.isfinite(loss_ccd):
                loss_ccd.backward()
                tot_l += float(loss_ccd.item())
                cos_i_acc += cdiag["cos_inst"]
                cos_p_acc += cdiag["cos_phys"]
                n_steps += 1
            del out, loss_grpo, loss_causal, loss_loc, loss_ccd

            # 4. @SinatrasC Odd<->Even Cadence Consistency Loss (separate graph -> 1/3 peak MPS VRAM!)
            if args.lambda_oe > 0.0 and (step_i % 2 == 0):
                L_t = bg["valid"].shape[1]
                even_m = torch.zeros(L_t, device=device, dtype=bg["valid"].dtype)
                even_m[0::2] = 1.0
                odd_m = 1.0 - even_m
                va_ev = bg["valid"] * even_m.unsqueeze(0)
                va_od = bg["valid"] * odd_m.unsqueeze(0)
                # Alternate stop-gradient symmetry (only ONE forward graph live in MPS VRAM at any instant!)
                va_grad, va_ref = (va_ev, va_od) if (step_i % 4 == 0) else (va_od, va_ev)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ev_ref_oe = policy(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], va_ref, tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"]).event_logit.float()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ev_cur_oe = policy(bg["tok_a"], bg["tok_b"], bg["times"], bg["coords"], bg["is_outer"], va_grad, tok_c_core=bg["tok_c"], gaia_prior_core=bg["gaia_p"]).event_logit.float()
                pos_cons = (ev_cur_oe[P:] - ev_ref_oe[P:]).pow(2).mean()
                neg_both = F.relu(ev_cur_oe[:P] - 0.30).pow(2).mean()
                loss_oe = args.lambda_oe * (pos_cons + 0.5 * neg_both)
                if torch.isfinite(loss_oe):
                    loss_oe.backward()
                del ev_cur_oe, ev_ref_oe, loss_oe

            nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
            opt.step()

            # Interleaved Lockbox-Anchor Replay step (preserves full Sealed Lockbox recall & calibration!)
            for _ in range(2):
                try:
                    ba = next(anc_iter)
                except StopIteration:
                    anc_iter = iter(anc_loader)
                    ba = next(anc_iter)
                ba = _to_dev(ba, device)
                opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    ref_a = ref_base(ba["tok_a"], ba["tok_b"], ba["times"], ba["coords"], ba["is_outer"], ba["valid"], tok_c_core=ba["tok_c"], gaia_prior_core=ba["gaia_p"]).event_logit.float()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    oa = policy(ba["tok_a"], ba["tok_b"], ba["times"], ba["coords"], ba["is_outer"], ba["valid"], tok_c_core=ba["tok_c"], gaia_prior_core=ba["gaia_p"])
                bce_a = F.binary_cross_entropy_with_logits(oa.event_logit, ba["label"], reduction="none")
                p_a = torch.sigmoid(oa.event_logit)
                pt_a = torch.where(ba["label"] > 0.5, p_a, 1.0 - p_a)
                l_ev_a = (((1.0 - pt_a).pow(1.5)) * bce_a * ba["weight"]).mean()
                l_kl_a = F.mse_loss(oa.event_logit, ref_a)
                st_a = F.binary_cross_entropy_with_logits(oa.st_logits.float(), ba["st_target"], reduction="none")
                st_ma = ba["valid"].unsqueeze(-1).expand_as(st_a)
                t_ma = ((ba["label"] < 0.5) | (ba["has_loc"] > 0.5)).float()
                l_loc_a = (((st_a * (1.0 + 25.0 * ba["st_target"]) * st_ma).sum(dim=(1, 2)) / st_ma.sum(dim=(1, 2)).clamp(min=1.0)) * t_ma).mean()
                l_cls_a = F.cross_entropy(oa.type_logits.float(), ba["type_cls"], label_smoothing=0.05)
                l_anc = l_ev_a + 0.55 * l_loc_a + 0.25 * l_cls_a + args.lambda_kl * l_kl_a
                if torch.isfinite(l_anc):
                    l_anc.backward()
                    nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                    opt.step()

            if device.type == "mps" and (step_i + 1) % 30 == 0:
                torch.mps.empty_cache()

        post = _eval_live(policy)
        print(
            f"  [Causal-GRPO {args.family} Ep {ep:02d}/{args.epochs}] loss={tot_l/max(n_steps,1):.4f} | "
            f"cos_inst={cos_i_acc/max(n_steps,1):+.3f} cos_phys={cos_p_acc/max(n_steps,1):+.3f} | "
            f"Live FP={100*post['fp']:.1f}% (was {100*pre['fp']:.1f}%) | Live TP={100*post['tp']:.1f}% | "
            f"Paired AUROC={post['auc']:.4f} (was {pre['auc']:.4f}) | Exo AUROC={post['exo_auc']:.4f} | "
            f"{time.time()-t0:.1f}s | {format_memory_status()}",
            flush=True,
        )

    # Populate Villar reLAISS 256-vector z_phys artifact prototype bank from live AWS-S3 FPs!
    policy.eval()
    all_neg_tr = [p[0] for pairs in ccd_groups.values() for p in pairs]
    bank_dl = DataLoader(V072Dataset(all_neg_tr[:320], is_train=False, stream_c_dropout=0.0), batch_size=8, shuffle=False)
    z_bank_list = []
    with torch.no_grad():
        for b in bank_dl:
            b = _to_dev(b, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                o = policy(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
            z_bank_list.append(o.z_phys.float().cpu())
    if z_bank_list:
        zb = torch.cat(z_bank_list, dim=0)
        idx_b = np.linspace(0, len(zb) - 1, min(256, len(zb)), dtype=int)
        bank_t = F.normalize(zb[idx_b], dim=-1)
        if len(bank_t) < 256:
            bank_t = torch.cat([bank_t, bank_t[: 256 - len(bank_t)]], dim=0)
        policy.artifact_bank.copy_(bank_t.to(device))
        policy.bank_ready.fill_(1)

    # Evaluate reLAISS OOD Anomaly AUROC on held-out Exotic (LFBOT/Precursor) vs Live FPs!
    def _anom_scores(dl):
        out_a = []
        with torch.no_grad():
            for b in dl:
                b = _to_dev(b, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    o = policy(b["tok_a"], b["tok_b"], b["times"], b["coords"], b["is_outer"], b["valid"], tok_c_core=b["tok_c"], gaia_prior_core=b["gaia_p"])
                out_a.append(o.relaiss_anomaly.float().cpu().numpy())
        return np.concatenate(out_a)

    an_neg = _anom_scores(ho_neg_dl)
    an_pos = _anom_scores(ho_pos_dl)
    relaiss_auc = float(np.mean(an_pos[:, None] > an_neg[None, :]) + 0.5 * np.mean(an_pos[:, None] == an_neg[None, :]))
    relaiss_exo_auc = 0.0
    if ho_exo_dl is not None:
        an_exo = _anom_scores(ho_exo_dl)
        relaiss_exo_auc = float(np.mean(an_exo[:, None] > an_neg[None, :]) + 0.5 * np.mean(an_exo[:, None] == an_neg[None, :]))
    print(f"[reLAISS z_phys OOD Anomaly Bank] Live Pos AUROC={relaiss_auc:.4f} | Exotic(LFBOT/Precursor) AUROC={relaiss_exo_auc:.4f}", flush=True)

    ver_tag = args.ver_tag.strip() or (
        "0.10.5-causal-grpo"
        if args.family == "v0104"
        else (
            "0.10.4-causal-grpo"
            if args.family == "v0103"
            else ("0.10.2-causal-grpo" if args.family == "v010" else ("0.9.5-causal-grpo" if args.family == "v09" else "0.7.5-causal-grpo"))
        )
    )
    arch_tag = (
        "CausalGRPO_V0104"
        if args.family == "v0104"
        else (
            "CausalGRPO_V0103"
            if args.family == "v0103"
            else ("CausalGRPO_V010" if args.family == "v010" else ("CausalGRPO_V09" if args.family == "v09" else "CausalGRPO_V07"))
        )
    )
    torch.save(
        {
            "version": ver_tag,
            "arch": arch_tag,
            "backbone_cfg": ck_ref["backbone_cfg"],
            "head_cfg": ck_ref["head_cfg"],
            "d_pool": d_pool,
            "d_latent": 64,
            "bank_size": 256,
            "state_dict": policy.state_dict(),
        },
        args.out_ckpt,
    )
    print(f"Saved {ver_tag} -> {args.out_ckpt}. Running full 864-trial Sealed Lockbox gate...", flush=True)

    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    det = AstroLoopSNKNCubeV070Detector(policy.eval(), sidecars=sidecars, device=device, sign_contrast=0.35)
    r_lb = evaluate_detector(det, trials)
    print(
        f"{ver_tag} Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )

    out_json = args.out_json or (ROOT / "runs" / (f"v095_causal_grpo_eval.json" if args.family == "v09" else f"v075_causal_grpo_eval.json"))
    out_json.write_text(
        json.dumps(
            {
                "version": ver_tag,
                "live_paired": {
                    "pre_fp": pre["fp"], "pre_tp": pre["tp"], "pre_auc": pre["auc"], "pre_exo_auc": pre["exo_auc"],
                    "post_fp": post["fp"], "post_tp": post["tp"], "post_auc": post["auc"], "post_exo_auc": post["exo_auc"],
                    "relaiss_auc": relaiss_auc, "relaiss_exo_auc": relaiss_exo_auc,
                },
                f"lockbox_{ver_tag.replace('.', '').replace('-', '_')}": r_lb,
                "lockbox": r_lb,
            },
            indent=2,
        )
    )
    print(f"Saved {out_json} ✓", flush=True)


if __name__ == "__main__":
    main()
