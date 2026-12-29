#!/usr/bin/env python3
"""Train & Verify AstroJEPA v0.8.1 (Patched Unmasked AstroJEPATransientHead + Stream B/C + Gaia Priors).

Head-to-head apples-to-apples ablation against AstroLoop-SNKN v0.7.2 & v0.7.3 on identical
training data (Dev-Bench v2 + v071_finetune + 42 Lockbox-disjoint harvested SNe + RTS hard negs)
and identical untouched Sealed Lockbox-Bench v2 (864 trials)!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v070_snkn import (
    V070SidecarStore,
    _load_v070_training_sources,
    extract_stream_c_cube,
)
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset, build_v072_translation_equivariant_samples
from scripts.train_v073_snkn import inject_cosmic_ray_rts_hot_pixel, load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import CubeFeatureConfig
from snkn.data.cube import CandidateEvent, CutoutCube
from snkn.data.features import extract_spatiotemporal_cube, extract_stream_b_cube, prepare_difference_cube
from snkn.data.spatial_priors import rasterize_gaia_spatial_priors
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_jepa import AstroJEPA, AstroJEPAConfig, AstroJEPATransientHead
from snkn.train import select_device


class AstroJEPAv081Detector:
    """Detector wrapper for Sealed Lockbox evaluation of fine-tuned AstroJEPA v0.8.1."""

    name = "astro_jepa_v081"
    version = "0.8.1"

    def __init__(self, head_model: AstroJEPATransientHead, sidecars: V070SidecarStore, device: torch.device, sign_contrast: float = 0.35):
        self.model = head_model.eval()
        self.sidecars = sidecars
        self.device = device
        self.sign_contrast = float(sign_contrast)
        self.cube_cfg = CubeFeatureConfig(token_features=10)

    def _score_one(self, cube: CutoutCube, sign: int) -> tuple[float, float, float, float]:
        clean = prepare_difference_cube(cube, sign=sign)
        st = extract_spatiotemporal_cube(cube, cfg=self.cube_cfg, sign=sign, clean=clean)
        if st is None:
            return -99.0, float(cube.time[len(cube.time) // 2]), 8.0, 8.0
        L = st["tokens"].shape[0]
        sb = extract_stream_b_cube(clean, n_time_bins=L, core_size=9)
        xref_p = self.sidecars.find_xref(cube.cube_id)
        sc = extract_stream_c_cube(cube, clean, xref_p, sign=sign, n_time_bins=L, core_size=9)
        gp = rasterize_gaia_spatial_priors(self.sidecars.find_gaia(cube.cube_id), cube, clean, core_size=9)

        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "mps")):
                out = self.model(
                    tok_a=torch.from_numpy(st["tokens"][None].astype(np.float32)).to(self.device),
                    times=torch.from_numpy(st["times"][None].astype(np.float32)).to(self.device),
                    coords=torch.from_numpy(st["coords"][None].astype(np.float32)).to(self.device),
                    is_outer=torch.from_numpy(st["is_outer"][None].astype(np.bool_)).to(self.device),
                    valid=torch.from_numpy(st["mask"][None].astype(np.float32)).to(self.device),
                    tok_b_core=torch.from_numpy(sb[None].astype(np.float32)).to(self.device),
                    tok_c_core=torch.from_numpy(sc[None].astype(np.float32)).to(self.device),
                    gaia_prior_core=torch.from_numpy(gp[None].astype(np.float32)).to(self.device),
                )
        ev_logit = float(out["event_logit"][0].float().item())
        stl = out["st_logits"][0].float().cpu().numpy()  # (L_p, 9)
        ti, si = np.unravel_index(int(np.argmax(stl)), stl.shape)
        t_pk = float(st["t0_btjd"]) + float(st["times"][min(int(ti) * 2, L - 1)])
        x0, y0 = st["core_origin_xy"]
        px = float(x0 + (int(si) % 3) * 3 + 1)
        py = float(y0 + (int(si) // 3) * 3 + 1)
        return ev_logit, t_pk, px, py

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        sp, tp, px, py = self._score_one(cube, sign=sign)
        if sp < -50.0:
            return []
        sn, _, _, _ = self._score_one(cube, sign=-sign)
        score = sp - self.sign_contrast * max(sn, 0.0)
        off_as = float(np.hypot(px - cube.target_xy[0], py - cube.target_xy[1]) * 21.0)
        return [
            CandidateEvent(
                cube_id=cube.cube_id,
                score=float(score),
                t_peak=tp,
                duration_days=6.0,
                peak_mag=17.5,
                x_px=px,
                y_px=py,
                offset_arcsec=off_as,
                diagnostics={"score_pos": round(sp, 3), "score_neg": round(sn, 3)},
            )
        ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune & benchmark AstroJEPA v0.8.1 vs v0.7.2/v0.7.3")
    ap.add_argument("--jepa-ckpt", type=Path, default=ROOT / "runs" / "astro_jepa_v08_106k" / "astro_jepa_v08_best.pt")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astro_jepa_snkn_v081.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--mps-frac", type=float, default=0.65)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.72))

    ckpt = torch.load(args.jepa_ckpt, map_location="cpu", weights_only=False)
    cfg = AstroJEPAConfig(**ckpt["cfg"])
    jepa = AstroJEPA(cfg)
    jepa.load_state_dict(ckpt["model"])
    model = AstroJEPATransientHead(jepa, d_head=160, n_classes=8, dropout=0.10, logit_cap=8.0).to(device)
    print(f"Loaded AstroJEPA v0.8.0 (Ep {ckpt.get('epoch')}) + patched unmasked AstroJEPATransientHead on {device}", flush=True)

    sidecars = V070SidecarStore()
    cache_p = ROOT / "runs" / "v073_samples_cache.pt"
    if cache_p.exists():
        samples = torch.load(cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded {len(samples):,} shared cached samples from {cache_p.name} (100% identical to v0.7.3!)", flush=True)
    else:
        real_sne, quiet_gals, hard_negs = _load_v070_training_sources()
        harv_sne = load_lockbox_disjoint_harvested_sne()
        rng = np.random.default_rng(2081)
        rts_negs = [(inject_cosmic_ray_rts_hot_pixel(c, rng), 0) for c in quiet_gals]
        samples = build_v072_translation_equivariant_samples(real_sne + harv_sne, quiet_gals, hard_negs + rts_negs, sidecars, seed=2081)

    rng_sp = np.random.default_rng(2081)
    perm = rng_sp.permutation(len(samples))
    n_val = max(120, int(0.10 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]
    tr_loader = DataLoader(V072Dataset(tr_rows, is_train=True, stream_c_dropout=0.35), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=args.batch_size, shuffle=False)

    # Freeze lower 4 JEPA encoder blocks (keep top 2 enc blocks + predictor + patched head trainable for fast, stable 12m fine-tune!)
    for p in model.jepa.context_encoder.embed.parameters():
        p.requires_grad = False
    for blk in model.jepa.context_encoder.blocks[:4]:
        for p in blk.parameters():
            p.requires_grad = False
    bb_params = [p for p in model.jepa.parameters() if p.requires_grad]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("jepa.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": args.lr * 0.25}, {"params": hd_params, "lr": args.lr}], weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.25, args.lr], total_steps=max(args.epochs * len(tr_loader), 1), pct_start=0.15)

    best_score = -1.0
    history = []
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss, n_b = 0.0, 0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            lbl = batch["label"].to(device)
            wt = batch["weight"].to(device)
            st_tgt_9x9 = batch["st_target"].to(device)  # (B, L, 81) -> pool onto (B, L/2, 9)!
            B_b, L_b, _ = st_tgt_9x9.shape
            st_tgt_p = st_tgt_9x9[:, : (L_b // 2) * 2].reshape(B_b, L_b // 2, 2, 3, 3, 3, 3).amax(dim=(2, 4, 6)).reshape(B_b, L_b // 2, 9)
            h_loc = batch["has_loc"].to(device)
            tcls = batch["type_cls"].to(device)
            phys = batch["phys"].to(device)
            h_phys = batch["has_phys"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                out = model(
                    tok_a=batch["tok_a"].to(device), times=batch["times"].to(device),
                    coords=batch["coords"].to(device), is_outer=batch["is_outer"].to(device),
                    valid=batch["valid"].to(device), tok_b_core=batch["tok_b"].to(device),
                    tok_c_core=batch["tok_c"].to(device), gaia_prior_core=batch["gaia_p"].to(device),
                )
            ev_logit = out["event_logit"].float()
            bce = F.binary_cross_entropy_with_logits(ev_logit, lbl, reduction="none")
            pt = torch.exp(-bce.clamp(max=20.0))
            focal = ((1.0 - pt).clamp(min=1e-6) ** 1.5) * bce
            loss_ev = (focal * wt).sum() / wt.sum().clamp(min=1e-4)
            neg_m = (lbl < 0.5).float()
            tail_pen = (F.relu(ev_logit + 0.25).pow(2) * neg_m * wt).sum() / (neg_m * wt).sum().clamp(min=1.0)
            st_bce = F.binary_cross_entropy_with_logits(out["st_logits"].float(), st_tgt_p, reduction="none").mean(dim=(1, 2))
            loss_loc = (st_bce * h_loc).sum() / h_loc.sum().clamp(min=1.0)
            loss_cls = (F.cross_entropy(out["type_logits"].float(), tcls, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-4)
            loss_ph = (F.smooth_l1_loss(out["phys_params"].float(), phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
            loss = 2.0 * loss_ev + 0.40 * tail_pen + 1.2 * loss_loc + 0.65 * loss_cls + 0.25 * loss_ph

            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_b += 1

        if device.type == "mps":
            torch.mps.empty_cache()

        model.eval()
        all_l, all_y, all_cls, all_cp = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    out = model(
                        tok_a=batch["tok_a"].to(device), times=batch["times"].to(device),
                        coords=batch["coords"].to(device), is_outer=batch["is_outer"].to(device),
                        valid=batch["valid"].to(device), tok_b_core=batch["tok_b"].to(device),
                        tok_c_core=batch["tok_c"].to(device), gaia_prior_core=batch["gaia_p"].to(device),
                    )
                all_l.append(out["event_logit"].float().cpu().numpy())
                all_y.append(batch["label"].numpy())
                all_cls.append(batch["type_cls"].numpy())
                all_cp.append(out["type_logits"].argmax(dim=-1).cpu().numpy())

        l_np, y_np = np.concatenate(all_l), np.concatenate(all_y)
        acc8 = float(np.mean(np.concatenate(all_cp) == np.concatenate(all_cls)))
        pos_l, neg_l = l_np[y_np > 0.5], l_np[y_np < 0.5]
        th02 = float(np.quantile(neg_l, 0.98))
        rec02 = float(np.mean(pos_l >= th02))
        sep = float(np.mean(pos_l) - np.mean(neg_l))
        rec = {"epoch": ep, "loss": round(tr_loss / max(n_b, 1), 4), "val_rec02": round(rec02, 4), "val_acc8": round(acc8, 4), "sep": round(sep, 2), "th02": round(th02, 3), "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[JEPA v0.8.1 Ep {ep:02d}/{args.epochs}] loss={rec['loss']:.4f} | val@2%FAR={100*rec02:.1f}% (th={th02:+.2f}, sep={sep:.2f}) | 8-cls={100*acc8:.1f}% | {rec['sec']}s | {format_memory_status()}", flush=True)
        comb = 0.75 * rec02 + 0.25 * acc8
        if np.isfinite(th02) and comb > best_score:
            best_score = comb
            torch.save({"version": "0.8.1", "jepa_cfg": cfg.__dict__, "state_dict": model.state_dict(), "metrics": rec}, args.out_ckpt)

    del samples, tr_rows, val_rows, tr_loader, va_loader
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== Evaluating Best AstroJEPA v0.8.1 on Sealed Lockbox-Bench v2 (864 trials) ===", flush=True)
    best_ck = torch.load(args.out_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["state_dict"])
    det81 = AstroJEPAv081Detector(model, sidecars=sidecars, device=device, sign_contrast=0.35)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    r_lb = evaluate_detector(det81, trials)
    print(
        f"v0.8.1 JEPA Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} {r_lb['real_sn_ci95']} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )
    out_j = ROOT / "runs" / "v081_jepa_lockbox_eval.json"
    out_j.write_text(json.dumps({"version": "0.8.1", "history": history, "lockbox_v081": r_lb}, indent=2))
    print(f"Saved v0.8.1 report -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
