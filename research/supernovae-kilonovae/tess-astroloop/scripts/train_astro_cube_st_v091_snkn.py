#!/usr/bin/env python3
"""Train & Verify AstroCubeST-SNKN v0.9.1: Supervised Transient Hunter built on Pretrained AstroCubeST v0.9.0.

Single-pass native L=64 architecture (~3x faster training & live discovery, zero RoPE extrapolation):
  - Pretrained AstroCubeST v0.9.0 Pixel-Native 9x9 Multi-Stream (A+B+C) Encoder (120k real TESS cubes)
  - Direct pretrained pixel-native NLL residuals (A/B/C) + calibrated log-sigma + Faint-PSF vs RTS logits
  - Direct symlog-compressed 3-stream skip connections (Stream A + B + C) + Gaia DR4 2D priors
  - Local 3x3 PSF spatial conv + 2-layer Global 27-day Spatiotemporal Differential-Attention Head
  - Exact v0.7.0/v0.7.3 proven 2-stage training recipe:
      * Stage A (Ep 1-3, backbone frozen under no_grad): 668 steps/ep @ lr=4e-4 (~90-120s/ep!)
      * Stage B (Ep 4-10, top-2 backbone layers unfrozen): 668 steps/ep cosine decay (bb=4e-5, head=2.5e-4)
      * Pos-weighted (1 + 25*st_tgt) 3D localization loss + focal BCE + upper-tail margin penalty

Evaluates strictly apples-to-apples against AstroCubeST-SNKN v0.7.3 on Sealed Lockbox-Bench v2 (864 trials)
+ Shifted (+2, +3 px = 76") Real TESS SNe!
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v070_snkn import AstroLoopSNKNCubeV070Detector, V070SidecarStore
from scripts.train_v072_snkn import V072DihedralDataset as V072Dataset, shift_cube_pixels
from snkn.benchmark import build_benchmark_v2_trials, evaluate_detector
from snkn.memory import configure_mps_memory_cap, format_memory_status
from snkn.models.astro_cube_st import AstroCubeSTV09, AstroCubeSTV09Config, MultiStreamPixelStem
from snkn.models.blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D
from snkn.models.loop_cube import SpatiotemporalLoopBlock
from snkn.train import select_device


@dataclass
class SNKNV091Output:
    event_logit: torch.Tensor
    st_logits: torch.Tensor
    type_logits: torch.Tensor
    phys_params: torch.Tensor


def _downsample_time_2x(
    tok_a: torch.Tensor,
    tok_b: torch.Tensor,
    tok_c: torch.Tensor | None,
    times: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Valid-weighted 2x temporal bin pooling (L=128 -> L=64 matching AstroCubeST v0.9.0 native pretrain cadence!)."""
    B, L, S, Fa = tok_a.shape
    L2 = L // 2
    v = valid[:, : 2 * L2].reshape(B, L2, 2)
    v_sum = v.sum(dim=2).clamp(min=1e-4)
    w = v / v_sum.unsqueeze(-1)
    v2 = (v.amax(dim=2) > 0.5).to(valid.dtype)
    t2 = (times[:, : 2 * L2].reshape(B, L2, 2) * w).sum(dim=2)
    w4 = w.unsqueeze(-1).unsqueeze(-1)
    ta2 = (tok_a[:, : 2 * L2].reshape(B, L2, 2, S, Fa) * w4).sum(dim=2)
    tb2 = (tok_b[:, : 2 * L2].reshape(B, L2, 2, tok_b.shape[2], tok_b.shape[3]) * w4).sum(dim=2)
    tc2 = None
    if tok_c is not None:
        tc2 = (tok_c[:, : 2 * L2].reshape(B, L2, 2, tok_c.shape[2], tok_c.shape[3]) * w4).sum(dim=2)
    return ta2, tb2, tc2, t2, v2


class AstroCubeSTSNKNV091(nn.Module):
    """Single-pass fine-tuned transient detector built on pretrained AstroCubeST v0.9.0."""

    def __init__(
        self,
        pretrained: AstroCubeSTV09,
        d_head: int = 160,
        n_head_layers: int = 2,
        n_heads: int = 4,
        n_classes: int = 8,
        dropout: float = 0.12,
        logit_cap: float = 8.0,
    ):
        super().__init__()
        self.backbone = pretrained
        for p in self.backbone.teacher.parameters():
            p.requires_grad = False
        self.d_head = d_head
        self.n_head_layers = n_head_layers
        self.n_heads = n_heads
        self.n_classes = n_classes
        self.logit_cap = float(logit_cap)
        self._backbone_frozen = False

        self.pre_proj = nn.Sequential(RMSNorm(pretrained.cfg.d_model), nn.Linear(pretrained.cfg.d_model, 64, bias=False), nn.SiLU())
        # Per-(t, y, x): 64 pre_h + 3 surp (A/B/C) + 2 log_sig (A/B) + 1 psf_l + 10 symlog(A) + 3 symlog(B) + 3 symlog(C) + 2 gaia = 88
        in_d = 64 + 3 + 2 + 1 + 10 + 3 + 3 + 2
        self.fuse_proj = nn.Sequential(
            nn.Linear(in_d, d_head, bias=False),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head, bias=False),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(d_head, d_head, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GroupNorm(8, d_head),
            nn.SiLU(),
            nn.Conv2d(d_head, d_head, kernel_size=1, bias=False),
        )
        rope_dim = (d_head // n_heads) // 2
        self.t_rope = ContinuousRoPE1D(dim=rope_dim, min_period_days=0.15, max_period_days=60.0)
        self.s_rope = SpatialRoPE2D(dim=rope_dim, min_period_px=1.0, max_period_px=24.0)
        self.head_blocks = nn.ModuleList(
            [
                SpatiotemporalLoopBlock(
                    d_model=d_head,
                    n_heads=n_heads,
                    ffn_mult=8.0 / 3.0,
                    layer_idx=i + 1,
                    dropout=dropout,
                    use_diff_attn=True,
                )
                for i in range(n_head_layers)
            ]
        )
        self.norm_out = RMSNorm(d_head)
        self.st_head = nn.Linear(d_head, 1)
        self.attn_pool = nn.Linear(d_head, 1)
        self.ev_head = nn.Sequential(nn.Linear(d_head * 2 + 2, d_head), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_head, 1))
        self.cls_head = nn.Sequential(nn.Linear(d_head * 2 + 2, d_head), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_head, n_classes))
        self.phys_head = nn.Sequential(nn.Linear(d_head * 2 + 2, d_head // 2), nn.SiLU(), nn.Linear(d_head // 2, 3))

    def freeze_backbone(self, unfreeze_last_layers: int = 0) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self._backbone_frozen = unfreeze_last_layers <= 0
        if unfreeze_last_layers > 0:
            n_l = len(self.backbone.encoder.blocks)
            for i in range(max(0, n_l - unfreeze_last_layers), n_l):
                for p in self.backbone.encoder.blocks[i].parameters():
                    p.requires_grad = True
            for m in (
                self.backbone.encoder.final_norm,
                self.backbone.nll_head_a,
                self.backbone.nll_head_b,
                self.backbone.nll_head_c,
                self.backbone.psf_vs_rts_head,
            ):
                for p in m.parameters():
                    p.requires_grad = True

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

        # Single fast native L=64 pass through pretrained AstroCubeST v0.9.0 encoder!
        if self._backbone_frozen:
            with torch.no_grad():
                _, h_fin = self.backbone.encoder(ta, tb, tc, tm, coords, is_outer, va)
                h_core = h_fin[:, :, :n_core, :]
                pa = self.backbone.nll_head_a(h_core)
                pb = self.backbone.nll_head_b(h_core)
                pc = self.backbone.nll_head_c(h_core)
                psf_l = self.backbone.psf_vs_rts_head(h_core).squeeze(-1).clamp(-12.0, 12.0)
        else:
            _, h_fin = self.backbone.encoder(ta, tb, tc, tm, coords, is_outer, va)
            h_core = h_fin[:, :, :n_core, :]
            pa = self.backbone.nll_head_a(h_core)
            pb = self.backbone.nll_head_b(h_core)
            pc = self.backbone.nll_head_c(h_core)
            psf_l = self.backbone.psf_vs_rts_head(h_core).squeeze(-1).clamp(-12.0, 12.0)

        ls_a = pa[..., 1].float().clamp(-2.5, 3.0)
        ls_b = pb[..., 1].float().clamp(-2.5, 3.0)
        ls_c = pc[..., 1].float().clamp(-2.5, 3.0)
        surp_a = ((MultiStreamPixelStem._symlog(ta[:, :, :n_core, 0].float()) - pa[..., 0].float()) * torch.exp(-ls_a)).clamp(-12.0, 12.0).to(dt)
        surp_b = ((MultiStreamPixelStem._symlog(tb[..., 0].float()) - pb[..., 0].float()) * torch.exp(-ls_b)).clamp(-12.0, 12.0).to(dt)
        if tc is not None:
            c_ok = (tc[..., 2] > 0.5).float()
            surp_c = (((MultiStreamPixelStem._symlog(tc[..., 0].float()) - pc[..., 0].float()) * torch.exp(-ls_c)) * c_ok).clamp(-12.0, 12.0).to(dt)
        else:
            surp_c = torch.zeros_like(surp_a)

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

        # Local 3x3 PSF spatial refinement
        hs = h.reshape(B * L, 9, 9, self.d_head).permute(0, 3, 1, 2)
        h = h + self.spatial_conv(hs).permute(0, 2, 3, 1).reshape(B, L, n_core, self.d_head)

        # Global 27-day + 9x9 Spatiotemporal Differential-Attention blocks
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

        st_logits_64 = self.st_head(h).squeeze(-1)  # (B, L, 81)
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


def load_v091_snkn(ckpt_path: Path, device: torch.device) -> AstroCubeSTSNKNV091:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = AstroCubeSTV09Config(**ck["backbone_cfg"])
    cfg.grad_checkpoint = False
    base = AstroCubeSTV09(cfg)
    model = AstroCubeSTSNKNV091(base, **ck["head_cfg"])
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune & benchmark AstroCubeST-SNKN v0.9.1 from pretrained AstroCubeST v0.9.0")
    ap.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "runs" / "astro_cube_st_v09" / "astrocube_st_v09_best.pt")
    ap.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "astrocube_st_snkn_v091.pt")
    ap.add_argument("--epochs-warmup", type=int, default=3)
    ap.add_argument("--epochs-joint", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=4.0e-4)
    ap.add_argument("--lr-backbone", type=float, default=4.0e-5)
    ap.add_argument("--unfreeze-layers", type=int, default=2)
    ap.add_argument("--mps-frac", type=float, default=0.68)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    device = select_device(args.device)
    if device.type == "mps":
        configure_mps_memory_cap(min(max(args.mps_frac, 0.30), 0.72))

    cache_p = ROOT / "runs" / "v073_samples_cache.pt"
    samples = torch.load(cache_p, map_location="cpu", weights_only=False)
    print(f"Loaded {len(samples):,} identical Lockbox-disjoint samples from {cache_p.name}!", flush=True)

    rng_sp = np.random.default_rng(2073)
    perm = rng_sp.permutation(len(samples))
    n_val = max(120, int(0.10 * len(samples)))
    val_rows = [samples[i] for i in perm[:n_val]]
    tr_rows = [samples[i] for i in perm[n_val:]]

    tr_loader = DataLoader(V072Dataset(tr_rows, is_train=True, stream_c_dropout=0.30), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(V072Dataset(val_rows, is_train=False, stream_c_dropout=0.0), batch_size=args.batch_size, shuffle=False)

    ck_pre = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
    cfg = AstroCubeSTV09Config(**ck_pre["cfg"])
    cfg.grad_checkpoint = True
    pre = AstroCubeSTV09(cfg)
    pre.load_state_dict(ck_pre["model"], strict=True)
    model = AstroCubeSTSNKNV091(pre, d_head=160, n_head_layers=2, n_heads=4, n_classes=8, dropout=0.12, logit_cap=8.0).to(device)

    total_ep = args.epochs_warmup + args.epochs_joint
    best_score, history = -1e9, []
    opt = None

    for ep in range(1, total_ep + 1):
        if ep == 1:
            model.freeze_backbone(unfreeze_last_layers=0)
            hp = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(hp, lr=args.lr_head, weight_decay=2e-2)
            print(f"[AstroCubeST-SNKN v0.9.1 Stage A Warmup Ep 1..{args.epochs_warmup}] Backbone frozen (no_grad) | trainable={sum(p.numel() for p in hp)/1e6:.2f}M | steps/ep={len(tr_loader)} | {format_memory_status()}", flush=True)
        elif ep == args.epochs_warmup + 1:
            model.freeze_backbone(unfreeze_last_layers=args.unfreeze_layers)
            bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
            hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
            opt = torch.optim.AdamW(
                [{"params": bb_p, "lr": args.lr_backbone, "weight_decay": 1e-2}, {"params": hd_p, "lr": args.lr_head * 0.6, "weight_decay": 2e-2}]
            )
            print(f"[AstroCubeST-SNKN v0.9.1 Stage B Joint Ep {ep}..{total_ep}] Unfroze top-{args.unfreeze_layers} backbone layers | bb={sum(p.numel() for p in bb_p)/1e6:.2f}M hd={sum(p.numel() for p in hd_p)/1e6:.2f}M", flush=True)

        assert opt is not None
        if ep > args.epochs_warmup:
            prog = (ep - args.epochs_warmup - 1) / max(args.epochs_joint - 1, 1)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = args.lr_backbone * mult
            opt.param_groups[1]["lr"] = args.lr_head * 0.6 * mult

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
            loss_ev = (((1.0 - pt).pow(1.5)) * bce * wt).mean()
            loss_tail = (F.relu(ev_logit - 0.5).pow(2) * (1.0 - lbl)).mean()

            # Exact v0.7.0 pos-weighted 3D localization loss (1 + 25*st_tgt -> prevents st_logits=-6.9 collapse!)
            st_bce = F.binary_cross_entropy_with_logits(out.st_logits.float(), st_tgt, reduction="none")
            pos_w = 1.0 + 25.0 * st_tgt
            st_m = val.unsqueeze(-1).expand_as(st_bce)
            t_mask_s = ((lbl < 0.5) | (h_loc > 0.5)).float()
            loss_loc = (((st_bce * pos_w * st_m).sum(dim=(1, 2)) / st_m.sum(dim=(1, 2)).clamp(min=1.0)) * t_mask_s).mean()

            loss_cls = F.cross_entropy(out.type_logits.float(), tcls, label_smoothing=0.05)
            loss_ph = (F.smooth_l1_loss(out.phys_params.float(), phys, reduction="none").mean(dim=-1) * h_phys).sum() / h_phys.sum().clamp(min=1.0)
            loss = loss_ev + 0.15 * loss_tail + 0.75 * loss_loc + 0.30 * loss_cls + 0.20 * loss_ph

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
        print(f"[AstroCubeST-SNKN v0.9.1] Ep {ep:02d}/{total_ep} | loss={rec['loss']:.4f} | val@2%FAR={100*rec02:.1f}% (th={th02:+.2f}, sep={sep:.2f}) | 8-cls={100*acc8:.1f}% | {rec['sec']}s | {format_memory_status()}", flush=True)
        val_metric = rec02 + 0.025 * sep + 0.05 * acc8
        if np.isfinite(th02) and val_metric > best_score:
            best_score = val_metric
            torch.save(
                {
                    "version": "0.9.1",
                    "arch": "AstroCubeSTSNKNV091",
                    "backbone_cfg": dataclasses.asdict(cfg),
                    "head_cfg": {
                        "d_head": model.d_head,
                        "n_head_layers": model.n_head_layers,
                        "n_heads": model.n_heads,
                        "n_classes": model.n_classes,
                        "logit_cap": model.logit_cap,
                    },
                    "state_dict": model.state_dict(),
                    "metrics": rec,
                },
                args.out_ckpt,
            )

    del samples, tr_rows, val_rows, tr_loader, va_loader
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== Evaluating Best AstroCubeST-SNKN v0.9.1 on Sealed Lockbox-Bench v2 (864 trials) ===", flush=True)
    best_m = load_v091_snkn(args.out_ckpt, device)
    det91 = AstroLoopSNKNCubeV070Detector(best_m, sidecars=V070SidecarStore(), device=device, sign_contrast=0.35)
    trials = build_benchmark_v2_trials(
        ROOT / "data" / "benchmark_v2" / "benchmark_v2_manifest.json",
        ROOT / "data" / "benchmark_v2" / "cubes",
        split="lockbox",
    )
    r_lb = evaluate_detector(det91, trials)
    print(
        f"AstroCubeST-SNKN v0.9.1 Lockbox (864 trials): th01={r_lb['thresh_far01']:.3f} | RealSN={r_lb['real_sn_recall_far01']:.3f} {r_lb['real_sn_ci95']} "
        f"| Bright={r_lb['real_sn_bright_le17p5']:.3f} | KN_Nuc={r_lb['kn_nuc_recall_far01']:.3f} | KN_Off={r_lb['kn_off_recall_far01']:.3f} "
        f"| SN_Nuc={r_lb['sn_nuc_recall_far01']:.3f} | SN_Off={r_lb['sn_off_recall_far01']:.3f} "
        f"| PR_SN={r_lb['pr_auc']['real_sn']:.3f} | AstRej={r_lb['asteroid_rej']:.3f} | FlRej={r_lb['flare_rej']:.3f} | InvNull={r_lb['inv_null_far01']:.3f}",
        flush=True,
    )

    th01 = r_lb["thresh_far01"]
    sn_trials = [t for t in trials if t.category == "real_sn"]
    sh_hits, sh_bright, n_bright = 0, 0, 0
    for tr in sn_trials:
        c_sh = shift_cube_pixels(tr.cube, 2, 3)
        ev = det91.detect(c_sh, sign=1)
        ok = bool(ev and ev[0].score >= th01)
        if ok:
            sh_hits += 1
        if tr.true_mag is not None and float(tr.true_mag) <= 17.5:
            n_bright += 1
            if ok:
                sh_bright += 1
    print(f"★ v0.9.1 SHIFTED (+2,+3 px) Lockbox Real SNe: ALL={sh_hits}/{len(sn_trials)} ({100*sh_hits/max(len(sn_trials),1):.1f}%) | Bright={sh_bright}/{n_bright} ({100*sh_bright/max(n_bright,1):.1f}%)", flush=True)

    out_j = ROOT / "runs" / "v091_lockbox_and_shift_eval.json"
    out_j.write_text(json.dumps({"version": "0.9.1", "history": history, "lockbox_v091": r_lb, "shifted_real_sn_2_3px": {"caught": sh_hits, "total": len(sn_trials), "bright_caught": sh_bright, "bright_total": n_bright}}, indent=2))
    print(f"Saved AstroCubeST-SNKN v0.9.1 report -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
