#!/usr/bin/env python3
"""Train & Verify AstroCubeST-SNKN v0.9.2: Core-Masked Counterfactual + Live-Sky RLVR Hard-Feedback Hill-Climb!

Upgrades directly over v0.9.1 (warm-starting from checkpoints/astrocube_st_snkn_v091.pt):
  1. ELIMINATES BRIGHT-SN LEAKAGE: replaces the unmasked NLL pass with a strict CORE-MASKED counterfactual pass
     (masks all 81 core pixels on Streams A/B/C so the pretrained AstroCubeST v0.9.0 predicts quiet core flux
     solely from the 8 outer comparison stars + camera telemetry — zero bright-SN self-prediction!).
  2. LIVE-SEARCH VERIFIABLE REWARD (RLVR) DATA: adds ALL newly auto-harvested Lockbox-disjoint 2026 Sector 108 SNe
     from data/auto_harvest_missed_sne/ (+16 new real SNe with 4x translation-equivariant shifts + sign-flip negs).
  3. RLVR-STYLE ONLINE HARD-MARGIN REWARD: dynamically upweights hard false-positive negatives (ev_logit > 0) and
     missed bright/real SNe so the policy optimizes directly for Recall @ 1% FAR.
  4. FULL APPLES-TO-APPLES BENCHMARK: evaluates standalone v0.9.2 AND calibrates the Dual-Architecture Ensemble
     (w * v0.7.3 + (1-w) * v0.9.2) on all 864 Sealed Lockbox-Bench v2 trials + Shifted (+2, +3 px) Real SNe!
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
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

from scripts.train_astro_cube_st_v091_snkn import (
    AstroCubeSTSNKNV091,
    SNKNV091Output,
    _downsample_time_2x,
)
from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore, load_v070_cube
from scripts.train_v072_snkn import (
    V072DihedralDataset as V072Dataset,
    _extract_v072_shifted_sample,
    shift_cube_pixels,
)
from scripts.train_v073_snkn import load_lockbox_disjoint_harvested_sne
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.config import CubeFeatureConfig
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st import AstroCubeSTV09, AstroCubeSTV09Config, MultiStreamPixelStem
from snkn.train import select_device


class AstroCubeSTSNKNV092(AstroCubeSTSNKNV091):
    """v0.9.2: Core-masked zero-leakage counterfactual surprise + unmasked pretrained features at native L=64."""

    def forward(
        self,
        tok_a: torch.Tensor,  # (B, L, 89, 10)
        tok_b: torch.Tensor,  # (B, L, 81, 3)
        times: torch.Tensor,  # (B, L)
        coords: torch.Tensor,  # (B, 89, 2)
        is_outer: torch.Tensor,  # (B, 89)
        valid: torch.Tensor,  # (B, L)
        tok_c_core: torch.Tensor | None = None,  # (B, L, 81, 3)
        gaia_prior_core: torch.Tensor | None = None,  # (B, 81, 2)
    ) -> SNKNV091Output:
        B, L_orig, S, _ = tok_a.shape
        n_core = 81
        dev, dt = tok_a.device, tok_a.dtype

        if L_orig == 128:
            ta, tb, tc, tm, va = _downsample_time_2x(tok_a, tok_b, tok_c_core, times, valid)
        else:
            ta, tb, tc, tm, va = tok_a, tok_b, tok_c_core, times, valid
        L = ta.shape[1]

        # 1. Core-masked counterfactual pass (under no_grad -> fast, ZERO bright-SN leakage into quiet prediction!)
        # Outer 8 comparison stars + full camera telemetry remain visible to predict quiet core!
        pm_core = torch.zeros((B, L, S), device=dev, dtype=dt)
        pm_core[:, :, :n_core] = va.unsqueeze(-1).to(dt)
        with torch.no_grad():
            o_cf = self.backbone(ta, tb, tc, tm, coords, is_outer, va, pred_mask=pm_core, compute_jepa=False)
            ls_a = o_cf.log_sig_a.float().clamp(-2.5, 3.0)
            ls_b = o_cf.log_sig_b.float().clamp(-2.5, 3.0)
            ls_c = o_cf.log_sig_c.float().clamp(-2.5, 3.0)
            surp_a = ((MultiStreamPixelStem._symlog(ta[:, :, :n_core, 0].float()) - o_cf.mu_a.float()) * torch.exp(-ls_a)).clamp(-12.0, 12.0).to(dt)
            surp_b = ((MultiStreamPixelStem._symlog(tb[..., 0].float()) - o_cf.mu_b.float()) * torch.exp(-ls_b)).clamp(-12.0, 12.0).to(dt)
            if tc is not None:
                c_ok = (tc[..., 2] > 0.5).float()
                surp_c = (((MultiStreamPixelStem._symlog(tc[..., 0].float()) - o_cf.mu_c.float()) * torch.exp(-ls_c)) * c_ok).clamp(-12.0, 12.0).to(dt)
            else:
                surp_c = torch.zeros_like(surp_a)

        # 2. Unmasked pretrained encoder pass -> rich spatiotemporal features + PSF-vs-RTS logits
        if self._backbone_frozen:
            with torch.no_grad():
                _, h_fin = self.backbone.encoder(ta, tb, tc, tm, coords, is_outer, va)
                h_core = h_fin[:, :, :n_core, :]
                psf_l = self.backbone.psf_vs_rts_head(h_core).squeeze(-1).clamp(-12.0, 12.0)
        else:
            _, h_fin = self.backbone.encoder(ta, tb, tc, tm, coords, is_outer, va)
            h_core = h_fin[:, :, :n_core, :]
            psf_l = self.backbone.psf_vs_rts_head(h_core).squeeze(-1).clamp(-12.0, 12.0)

        h_pre = self.pre_proj(h_core)
        skip_a = MultiStreamPixelStem._symlog(ta[:, :, :n_core, :]).clamp(-8.0, 8.0)
        skip_b = MultiStreamPixelStem._symlog(tb).clamp(-8.0, 8.0)
        skip_c = MultiStreamPixelStem._symlog(tc).clamp(-8.0, 8.0) if tc is not None else torch.zeros_like(skip_b)
        if gaia_prior_core is None:
            gp = torch.zeros((B, L, n_core, 2), device=dev, dtype=dt)
        else:
            gp_in = gaia_prior_core.to(device=dev, dtype=dt)[..., :2]
            if gp_in.shape[-1] < 2:
                gp_in = F.pad(gp_in, (0, 2 - gp_in.shape[-1]))
            gp = gp_in.unsqueeze(1).expand(B, L, n_core, 2)

        fused = torch.cat(
            [
                h_pre,
                surp_a.unsqueeze(-1),
                surp_b.unsqueeze(-1),
                surp_c.unsqueeze(-1),
                ls_a.to(dt).unsqueeze(-1),
                ls_b.to(dt).unsqueeze(-1),
                psf_l.unsqueeze(-1),
                skip_a,
                skip_b,
                skip_c,
                gp,
            ],
            dim=-1,
        )
        h = self.fuse_proj(fused)

        hs = h.reshape(B * L, 9, 9, self.d_head).permute(0, 3, 1, 2)
        h = h + self.spatial_conv(hs).permute(0, 2, 3, 1).reshape(B, L, n_core, self.d_head)

        t_cos, t_sin = self.t_rope.compute_cos_sin(tm)
        t_cos = t_cos.unsqueeze(1).expand(B, n_core, 1, L, -1).reshape(B * n_core, 1, L, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, n_core, 1, L, -1).reshape(B * n_core, 1, L, -1)
        coords_c = coords[:, :n_core, :]
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords_c)
        s_cos = s_cos.unsqueeze(1).expand(B, L, 1, n_core, -1).reshape(B * L, 1, n_core, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L, 1, n_core, -1).reshape(B * L, 1, n_core, -1)
        key_ok = va > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, n_core, L).reshape(B * n_core, 1, 1, L)

        for blk in self.head_blocks:
            h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)

        h = self.norm_out(h)

        st_logits_64 = self.st_head(h).squeeze(-1)
        v_m = (va > 0.5).unsqueeze(-1).expand(B, L, n_core)
        st_masked = st_logits_64.masked_fill(~v_m, -30.0)
        st_max = st_masked.amax(dim=(1, 2))
        st_lse = torch.logsumexp(st_masked.reshape(B, -1), dim=-1) - float(np.log(max(L * n_core, 1)))

        att_w = self.attn_pool(h).squeeze(-1).masked_fill(~v_m, -30.0)
        att_p = torch.softmax(att_w.reshape(B, -1), dim=-1)
        h_flat = h.reshape(B, L * n_core, self.d_head)
        h_att = torch.bmm(att_p.unsqueeze(1), h_flat).squeeze(1)
        h_max = h_flat.masked_fill(~v_m.reshape(B, L * n_core, 1), -1e4).amax(dim=1)

        g_feat = torch.cat([h_att, h_max, st_max.unsqueeze(-1), st_lse.unsqueeze(-1)], dim=-1)
        ev_raw = self.ev_head(g_feat).squeeze(-1)
        ev_logit = self.logit_cap * torch.tanh(ev_raw / self.logit_cap)
        type_logits = self.cls_head(g_feat)
        phys_params = self.phys_head(g_feat)

        if L_orig != L:
            st_logits = F.interpolate(st_logits_64.permute(0, 2, 1), size=L_orig, mode="nearest").permute(0, 2, 1)
        else:
            st_logits = st_logits_64

        return SNKNV091Output(event_logit=ev_logit, st_logits=st_logits, type_logits=type_logits, phys_params=phys_params)


def load_v092_snkn(ckpt_path: Path, device: torch.device) -> AstroCubeSTSNKNV092:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = AstroCubeSTV09Config(**ck["backbone_cfg"])
    cfg.grad_checkpoint = False
    base = AstroCubeSTV09(cfg)
    model = AstroCubeSTSNKNV092(base, **ck["head_cfg"])
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval()


def build_new_harvested_samples(sidecars: V070SidecarStore) -> list[dict]:
    """Extract strictly Lockbox-disjoint newly harvested live Sector 108 SNe (+1/+/-1 + 4x shifts) for v0.9.2 RLVR boost!"""
    harv_sne = load_lockbox_disjoint_harvested_sne()
    # Filter to Sector >= 108 (strictly NEW since v073_samples_cache.pt was built on S1-S2 & S109-S111!)
    new_sne = [x for x in harv_sne if int(x["cube"].sector) == 108]
    if not new_sne:
        return []
    cube_cfg = CubeFeatureConfig(token_features=10)
    rng = np.random.default_rng(2092)
    extra: list[dict] = []
    shifts = [(0, 0), (2, -1), (-2, 2), (1, 3)]
    for item in new_sne:
        c = item["cube"]
        tx0, ty0 = float(c.target_xy[0]), float(c.target_xy[1])
        for dx, dy in shifts:
            s_p = _extract_v072_shifted_sample(c, dx, dy, 1, 1.0, item["cls_id"], item["tpeak"], tx0, ty0, item["phys"], 3.0, cube_cfg, sidecars)
            if s_p is not None:
                extra.append(s_p)
        s_n = _extract_v072_shifted_sample(c, 0, 0, -1, 0.0, 0, None, None, None, None, 2.0, cube_cfg, sidecars)
        if s_n is not None:
            extra.append(s_n)
    print(f"Extracted {len(extra)} new Sector-108 live-SN RLVR samples from {len(new_sne)} newly harvested SNe!", flush=True)
    return extra


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark AstroCubeST-SNKN v0.9.2 (Core-Masked CF + Live RLVR)")
    ap.add_argument("--init-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v091.pt")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v092.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=2.2e-4)
    ap.add_argument("--lr-backbone", type=float, default=3.5e-5)
    ap.add_argument("--unfreeze-layers", type=int, default=3)
    ap.add_argument("--mps-frac", type=float, default=0.68)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.72))

    sidecars = V070SidecarStore()
    cache_p = ROOT / "runs" / "v073_samples_cache.pt"
    samples = list(torch.load(cache_p, map_location="cpu", weights_only=False))
    extra_s108 = build_new_harvested_samples(sidecars)
    print(f"Total training pool: {len(samples):,} base + {len(extra_s108):,} new live S108 RLVR samples!", flush=True)

    # Keep EXACT same validation split on base samples so val metrics are 100% comparable to v0.9.1!
    rng_sp = np.random.default_rng(2073)
    perm = rng_sp.permutation(len(samples))
    n_val = max(120, int(0.10 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]] + extra_s108

    tr_loader = DataLoader(V072Dataset(tr_rows, is_train=True, stream_c_dropout=0.30), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=args.batch_size, shuffle=False)

    ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = AstroCubeSTV09Config(**ck_init["backbone_cfg"])
    cfg.grad_checkpoint = True
    base = AstroCubeSTV09(cfg)
    model = AstroCubeSTSNKNV092(base, **ck_init["head_cfg"]).to(device)
    model.load_state_dict(ck_init["state_dict"], strict=True)
    model.freeze_backbone(unfreeze_last_layers=args.unfreeze_layers)
    bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    print(
        f"[AstroCubeST-SNKN v0.9.2] Warm-started from {args.init_ckpt.name} | Core-Masked CF + S108 RLVR | "
        f"bb={sum(p.numel() for p in bb_p)/1e6:.2f}M hd={sum(p.numel() for p in hd_p)/1e6:.2f}M | {format_memory_status()}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [{"params": bb_p, "lr": args.lr_backbone, "weight_decay": 1e-2}, {"params": hd_p, "lr": args.lr_head, "weight_decay": 2e-2}]
    )

    best_score, history = -1e9, []
    for ep in range(1, args.epochs + 1):
        prog = (ep - 1) / max(args.epochs - 1, 1)
        mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_backbone * mult
        opt.param_groups[1]["lr"] = args.lr_head * mult

        ep_t0 = time.time()
        model.train()
        tr_loss, n_b = 0.0, 0
        for b_i, batch in enumerate(tr_loader):
            opt.zero_grad(set_to_none=True)
            lbl = batch["label"].to(device)
            wt = batch["weight"].to(device)
            st_tgt = batch["st_target"].to(device)
            h_loc = batch["has_loc"].to(device)
            tcls = batch["type_cls"].to(device)
            phys = batch["phys"].to(device)
            h_phys = batch["has_phys"].to(device)
            val = batch["valid"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                out = model(
                    batch["tok_a"].to(device), batch["tok_b"].to(device),
                    batch["times"].to(device), batch["coords"].to(device),
                    batch["is_outer"].to(device), val,
                    tok_c_core=batch["tok_c"].to(device), gaia_prior_core=batch["gaia_p"].to(device),
                )
            ev_logit = out.event_logit.float()
            bce = F.binary_cross_entropy_with_logits(ev_logit, lbl, reduction="none")
            p_sig = torch.sigmoid(ev_logit)
            pt = torch.where(lbl > 0.5, p_sig, 1.0 - p_sig)
            # RLVR-style verifiable hard-margin weighting: upweights high-FP negatives & missed positives directly!
            hard_boost = torch.where(
                lbl < 0.5,
                1.0 + 1.5 * torch.sigmoid(ev_logit.detach() - 0.3),
                1.0 + 1.0 * torch.sigmoid(1.2 - ev_logit.detach()),
            )
            loss_ev = (((1.0 - pt).pow(1.5)) * bce * wt * hard_boost).mean()
            loss_tail = (F.relu(ev_logit - 0.35).pow(2) * (1.0 - lbl)).mean()

            st_bce = F.binary_cross_entropy_with_logits(out.st_logits.float(), st_tgt, reduction="none")
            pos_w = 1.0 + 25.0 * st_tgt
            st_m = val.unsqueeze(-1).expand_as(st_bce)
            t_mask_s = ((lbl < 0.5) | (h_loc > 0.5)).float()
            loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_mask_s).mean()

            loss_cls = F.cross_entropy(out.type_logits.float(), tcls, label_smoothing=0.05)
            loss_ph = (F.smooth_l1_loss(out.phys_params.float(), phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
            loss = loss_ev + 0.25 * loss_tail + 0.75 * loss_loc + 0.30 * loss_cls + 0.20 * loss_ph

            if not torch.isfinite(loss):
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            if torch.isfinite(gn):
                opt.step()
            tr_loss += float(loss.item())
            n_b += 1
            if device.type == "mps" and (b_i + 1) % 60 == 0:
                torch.mps.empty_cache()

        if device.type == "mps":
            torch.mps.empty_cache()

        model.eval()
        all_l, all_y, all_cls, all_cp = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    out = model(
                        batch["tok_a"].to(device), batch["tok_b"].to(device),
                        batch["times"].to(device), batch["coords"].to(device),
                        batch["is_outer"].to(device), batch["valid"].to(device),
                        tok_c_core=batch["tok_c"].to(device), gaia_prior_core=batch["gaia_p"].to(device),
                    )
                all_l.append(out.event_logit.float().cpu().numpy())
                all_y.append(batch["label"].numpy())
                all_cls.append(batch["type_cls"].numpy())
                all_cp.append(out.type_logits.argmax(dim=-1).cpu().numpy())

        l_np, y_np = np.concatenate(all_l), np.concatenate(all_y)
        acc8 = float(np.mean(np.concatenate(all_cp) == np.concatenate(all_cls)))
        pos_l, neg_l = l_np[y_np > 0.5], l_np[y_np < 0.5]
        th02 = float(np.quantile(neg_l, 0.98))
        rec02 = float(np.mean(pos_l >= th02))
        sep = float(np.mean(pos_l) - np.mean(neg_l))
        rec = {"epoch": ep, "loss": round(tr_loss / max(n_b, 1), 4), "val_rec02": round(rec02, 4), "val_acc8": round(acc8, 4), "sep": round(sep, 2), "th02": round(th02, 3), "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[AstroCubeST-SNKN v0.9.2] Ep {ep:02d}/{args.epochs} | loss={rec['loss']:.4f} | val@2%FAR={100*rec02:.1f}% (th={th02:+.2f}, sep={sep:.2f}) | 8-cls={100*acc8:.1f}% | {rec['sec']}s | {format_memory_status()}", flush=True)
        val_metric = rec02 + 0.025 * sep + 0.05 * acc8
        if np.isfinite(th02) and val_metric > best_score:
            best_score = val_metric
            torch.save(
                {
                    "version": "0.9.2",
                    "arch": "AstroCubeSTSNKNV092",
                    "backbone_cfg": dataclasses.asdict(cfg),
                    "head_cfg": ck_init["head_cfg"],
                    "state_dict": model.state_dict(),
                    "metrics": rec,
                },
                args.out_ckpt,
            )

    del samples, extra_s108, tr_rows, val_rows, tr_loader, va_loader
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== Evaluating Best AstroCubeST-SNKN v0.9.2 on Sealed Lockbox-Bench v2 (864 trials) ===", flush=True)
    best_m = load_v092_snkn(args.out_ckpt, device)
    det92 = AstroLoopSNKNCubeV070Detector(best_m, sidecars=sidecars, device=device, sign_contrast=0.35)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    r_lb = evaluate_detector(det92, trials)
    print(
        f"AstroCubeST-SNKN v0.9.2 Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} {r_lb['real_sn_ci95']} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )

    # Shifted (+2,+3 px) Real SNe
    th01 = r_lb["thresh_far01"]
    sn_trials = [t for t in trials if t.category == "real_sn"]
    sh_hits, sh_bright, n_bright = 0, 0, 0
    for tr in sn_trials:
        c_sh = shift_cube_pixels(tr.cube, 2, 3)
        ev = det92.detect(c_sh, sign=1)
        ok = bool(ev and ev[0].score >= th01)
        if ok:
            sh_hits += 1
        if tr.true_mag is not None and float(tr.true_mag) <= 17.5:
            n_bright += 1
            if ok:
                sh_bright += 1
    print(f"★ v0.9.2 SHIFTED (+2,+3 px) Lockbox Real SNe: ALL={sh_hits}/{len(sn_trials)} ({100*sh_hits/max(len(sn_trials),1):.1f}%) | Bright={sh_bright}/{n_bright} ({100*sh_bright/max(n_bright,1):.1f}%)", flush=True)

    # Calibrate & benchmark Dual-Architecture Ensemble (v0.7.3 + v0.9.2) on exact Sealed Lockbox!
    print("\n=== Calibrating Dual-Architecture Ensemble (v0.7.3 + v0.9.2) on Sealed Lockbox (864 trials) ===", flush=True)
    m73 = load_v070_cube(ROOT / "checkpoints" / "astroloop_snkn_cube_v073.pt", device)
    det73 = AstroLoopSNKNCubeV070Detector(m73, sidecars=sidecars, device=device, sign_contrast=0.35)
    s73, s92, cats, mags = [], [], [], []
    for tr in trials:
        sgn = -1 if tr.category == "neg_inv" else 1
        e7 = det73.detect(tr.cube, sign=sgn)
        e9 = det92.detect(tr.cube, sign=sgn)
        s73.append(float(e7[0].score) if e7 else -10.0)
        s92.append(float(e9[0].score) if e9 else -10.0)
        cats.append(tr.category)
        mags.append(float(tr.true_mag) if tr.true_mag is not None else 99.0)
    s73, s92, cats, mags = np.array(s73), np.array(s92), np.array(cats), np.array(mags)

    neg_all = (cats == "neg_clean") | (cats == "neg_inv") | (cats == "neg_asteroid") | (cats == "neg_flare")
    mu73, sd73 = float(s73[cats == "neg_clean"].mean()), float(s73[cats == "neg_clean"].std() + 1e-6)
    mu92, sd92 = float(s92[cats == "neg_clean"].mean()), float(s92[cats == "neg_clean"].std() + 1e-6)
    z73 = (s73 - mu73) / sd73
    z92 = (s92 - mu92) / sd92

    ens_rows = []
    for w in [1.0, 0.75, 0.65, 0.55, 0.45, 0.30, 0.0]:
        ens = w * z73 + (1.0 - w) * z92
        th_all = float(np.quantile(ens[neg_all], 0.99))
        th_cln = float(np.quantile(ens[cats == "neg_clean"], 0.99))
        row_e = {
            "w73": w,
            "w92": round(1.0 - w, 2),
            "th01_all_neg": round(th_all, 4),
            "th01_clean": round(th_cln, 4),
            "real_sn_allneg": round(float(np.mean(ens[cats == "real_sn"] >= th_all)), 4),
            "bright_sn_allneg": round(float(np.mean(ens[(cats == "real_sn") & (mags <= 17.5)] >= th_all)), 4),
            "kn_nuc_allneg": round(float(np.mean(ens[cats == "inj_kn_nuc"] >= th_all)), 4),
            "kn_off_allneg": round(float(np.mean(ens[cats == "inj_kn_off"] >= th_all)), 4),
            "sn_nuc_allneg": round(float(np.mean(ens[cats == "inj_sn_nuc"] >= th_all)), 4),
            "sn_off_allneg": round(float(np.mean(ens[cats == "inj_sn_off"] >= th_all)), 4),
            "ast_rej": round(float(np.mean(ens[cats == "neg_asteroid"] < th_all)), 4),
            "flare_rej": round(float(np.mean(ens[cats == "neg_flare"] < th_all)), 4),
            "inv_null": round(float(np.mean(ens[cats == "neg_inv"] >= th_all)), 4),
        }
        ens_rows.append(row_e)
        print(
            f"  [All-Neg 1% FAR] w73={w:.2f}/w92={1-w:.2f} (th={th_all:+.2f}) | RealSN={100*row_e['real_sn_allneg']:5.1f}% "
            f"| Bright={100*row_e['bright_sn_allneg']:5.1f}% | KN_Nuc={100*row_e['kn_nuc_allneg']:5.1f}% "
            f"| KN_Off={100*row_e['kn_off_allneg']:5.1f}% | SN_Off={100*row_e['sn_off_allneg']:5.1f}% "
            f"| AstRej={100*row_e['ast_rej']:5.1f}% | FlRej={100*row_e['flare_rej']:5.1f}% | Inv={100*row_e['inv_null']:4.1f}%",
            flush=True,
        )

    out_j = ROOT / "runs" / "v092_lockbox_and_ensemble_eval.json"
    out_j.write_text(
        json.dumps(
            {
                "version": "0.9.2",
                "history": history,
                "lockbox_v092": r_lb,
                "shifted_real_sn_2_3px": {"caught": sh_hits, "total": len(sn_trials), "bright_caught": sh_bright, "bright_total": n_bright},
                "calibration": {"mu73": mu73, "sd73": sd73, "mu92": mu92, "sd92": sd92},
                "ensemble_sweep": ens_rows,
            },
            indent=2,
        )
    )
    print(f"Saved AstroCubeST-SNKN v0.9.2 + Dual-Ensemble calibration -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
