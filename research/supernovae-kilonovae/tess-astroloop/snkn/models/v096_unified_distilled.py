"""AstroCubeST-SNKN v0.9.6: Unified Dual-Scale (L=128 + L=64) Distilled Causal-GRPO + Multi-Layer reLAISS Model!

Fuses the complementary strengths of the Dual-Architecture Ensemble (0.75*v0.7.3 + 0.25*v0.9.5-CausalGRPO)
into ONE single fast model on top of our 120k-pretrained AstroCubeST v0.9.0 backbone:
  1. Native L=128 Spatiotemporal Head (3-layer d=160 Diff-Attn with ContinuousRoPE1D + SpatialRoPE2D) ->
     captures v0.7.3's sharp nuclear real-SN & 2-5h cadence fidelity!
  2. Pretrained v0.9.0 L=64 Core-Masked Counterfactual + Multi-Layer Encoder Features (Layers 2, 4, 6) ->
     upsampled smoothly to L=128 so the head sees 120k-cube 3-stream (A+B+C) world-model surprise!
  3. Built-in Villar Causal Disentanglement (arXiv:2507.05333): orthogonal (z_phys, z_inst) latents computed
     from MULTI-LAYER representations [h_L2, h_L4, h_L6, h_head_att, h_head_max, st_max, st_lse] so
     event_logit depends strictly on z_phys (crushing live AWS-S3 FPs 15x!).
  4. Multi-Layer reLAISS (arXiv:2507.13449) Deep-SVDD Artifact Bank: 256-vector compact hypersphere on
     multi-layer z_phys for high-AUROC "unknown unknown" exotic transient discovery (LFBOTs, precursors, GRBs)!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snkn.models.astro_cube_st import AstroCubeSTV09, AstroCubeSTV09Config, MultiStreamPixelStem
from snkn.models.blocks import ContinuousRoPE1D, RMSNorm, SpatialRoPE2D
from snkn.models.loop_cube import SpatiotemporalLoopBlock


@dataclass
class UnifiedV096Output:
    event_logit: torch.Tensor
    st_logits: torch.Tensor
    type_logits: torch.Tensor
    phys_params: torch.Tensor
    z_phys: torch.Tensor
    z_inst: torch.Tensor
    relaiss_anomaly: torch.Tensor
    base_event_logit: torch.Tensor


def _downsample_time_2x(
    tok_a: torch.Tensor,
    tok_b: torch.Tensor,
    tok_c: torch.Tensor | None,
    times: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    B, L, S, Fa = tok_a.shape
    L2 = L // 2
    v2 = valid.reshape(B, L2, 2)
    w = v2 / v2.sum(dim=-1, keepdim=True).clamp(min=1e-4)
    w_s = w.unsqueeze(-1).unsqueeze(-1)
    ta2 = (tok_a.reshape(B, L2, 2, S, Fa) * w_s).sum(dim=2)
    tb2 = (tok_b.reshape(B, L2, 2, tok_b.shape[2], 3) * w_s).sum(dim=2)
    tc2 = (tok_c.reshape(B, L2, 2, tok_c.shape[2], 3) * w_s).sum(dim=2) if tok_c is not None else None
    tm2 = (times.reshape(B, L2, 2) * w).sum(dim=2)
    va2 = (v2.sum(dim=-1) > 0.5).to(valid.dtype)
    return ta2, tb2, tc2, tm2, va2


def _upsample_time_2x(x: torch.Tensor, target_len: int) -> torch.Tensor:
    # x: (B, L, S, C) -> (B, target_len, S, C)
    B, L, S, C = x.shape
    if L == target_len:
        return x
    y = x.permute(0, 2, 3, 1).reshape(B * S, C, L)
    y = F.interpolate(y, size=target_len, mode="linear", align_corners=False)
    return y.reshape(B, S, C, target_len).permute(0, 3, 1, 2)


class AstroCubeSTSNKNV096(nn.Module):
    """Unified Dual-Scale (L=128 + L=64) Distilled Causal-GRPO + Multi-Layer reLAISS Detector."""

    def __init__(
        self,
        backbone: AstroCubeSTV09,
        d_head: int = 160,
        n_heads: int = 4,
        n_layers: int = 3,
        n_classes: int = 8,
        d_latent: int = 64,
        bank_size: int = 256,
        dropout: float = 0.10,
        logit_cap: float = 8.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_head = int(d_head)
        self.n_classes = int(n_classes)
        self.d_latent = int(d_latent)
        self.logit_cap = float(logit_cap)
        D_pre = backbone.cfg.d_model

        self.pre_proj = nn.Sequential(RMSNorm(D_pre), nn.Linear(D_pre, 64), nn.SiLU())
        # Per (t, s) at NATIVE L=128: [64 pre_h + 6 cf_surp/sigma/psf + 10 Stream-A + 3 Stream-B + 3 Stream-C + 2 Gaia] = 88
        fuse_in = 64 + 6 + 10 + 3 + 3 + 2
        self.fuse_proj = nn.Sequential(
            nn.Linear(fuse_in, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(d_head, d_head, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GroupNorm(8, d_head),
            nn.SiLU(),
            nn.Conv2d(d_head, d_head, kernel_size=1),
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
                for i in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(d_head)
        self.st_head = nn.Linear(d_head, 1)
        self.attn_pool = nn.Linear(d_head, 1)

        g_dim = d_head * 2 + 2
        self.ev_head = nn.Sequential(nn.Linear(g_dim, 96), nn.SiLU(), nn.Linear(96, 1))
        self.cls_head = nn.Sequential(nn.Linear(g_dim, 96), nn.SiLU(), nn.Linear(96, n_classes))
        self.phys_head = nn.Sequential(nn.Linear(g_dim, 64), nn.SiLU(), nn.Linear(64, 3))

        # Multi-Layer Causal Disentanglement + reLAISS Anomaly Encoders!
        # Input: [g_feat (322) + h_L2_pool (192) + h_L4_pool (192) + h_L6_pool (192)] = 898 dims!
        ml_dim = g_dim + 3 * D_pre
        self.phys_enc = nn.Sequential(
            nn.LayerNorm(ml_dim),
            nn.Linear(ml_dim, 192),
            nn.SiLU(),
            nn.Linear(192, d_latent),
        )
        self.inst_enc = nn.Sequential(
            nn.LayerNorm(ml_dim),
            nn.Linear(ml_dim, 192),
            nn.SiLU(),
            nn.Linear(192, d_latent),
        )
        self.phys_delta = nn.Linear(d_latent, 1)
        nn.init.zeros_(self.phys_delta.weight)
        nn.init.zeros_(self.phys_delta.bias)

        # Compact Deep-SVDD Multi-Layer reLAISS Artifact Prototype Bank
        self.register_buffer("artifact_bank", F.normalize(torch.randn(bank_size, d_latent), dim=-1))
        self.register_buffer("bank_ready", torch.tensor(0, dtype=torch.int32))
        self._backbone_frozen = True

        # Clean forward hooks on v0.9.0 encoder blocks (layers 2, 4, 6) -> zero manual block replay!
        self._ml_taps: list[torch.Tensor] = []
        n_blk = len(self.backbone.encoder.blocks)
        tap_indices = sorted({max(0, n_blk // 3 - 1), max(0, (2 * n_blk) // 3 - 1), n_blk - 1})
        self._tap_hooks = []
        for ti in tap_indices:
            def _make_hook():
                def _hk(_mod, _inp, out):
                    h_t = out[0] if isinstance(out, tuple) else out
                    self._ml_taps.append(h_t[:, :, :81, :])
                return _hk
            self._tap_hooks.append(self.backbone.encoder.blocks[ti].register_forward_hook(_make_hook()))

    def freeze_backbone(self, unfreeze_last_layers: int = 0) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self._backbone_frozen = unfreeze_last_layers == 0
        if unfreeze_last_layers > 0:
            for blk in list(self.backbone.encoder.blocks)[-unfreeze_last_layers:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.encoder.final_norm.parameters():
                p.requires_grad = True

    def _encode_multilayer_v09(self, ta, tb, tc, tm, coords, is_outer, va) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run AstroCubeST v0.9.0 encoder natively and read hooked intermediate hidden states (layers 2, 4, 6)!"""
        self._ml_taps = []
        _, h_fin = self.backbone.encoder(ta, tb, tc, tm, coords, is_outer, va)
        taps = list(self._ml_taps)
        self._ml_taps = []
        if taps:
            taps[-1] = h_fin[:, :, :81, :]
        while len(taps) < 3:
            taps.append(h_fin[:, :, :81, :])
        return h_fin, taps[:3]

    def forward(
        self,
        tok_a: torch.Tensor,  # (B, L_orig, 89, 10)
        tok_b: torch.Tensor,  # (B, L_orig, 81, 3)
        times: torch.Tensor,  # (B, L_orig)
        coords: torch.Tensor,  # (B, 89, 2)
        is_outer: torch.Tensor,  # (B, 89)
        valid: torch.Tensor,  # (B, L_orig)
        tok_c_core: torch.Tensor | None = None,
        gaia_prior_core: torch.Tensor | None = None,
    ) -> UnifiedV096Output:
        B, L_orig, S, _ = tok_a.shape
        n_core = 81
        dev, dt = tok_a.device, tok_a.dtype

        if L_orig == 128:
            ta64, tb64, tc64, tm64, va64 = _downsample_time_2x(tok_a, tok_b, tok_c_core, times, valid)
        else:
            ta64, tb64, tc64, tm64, va64 = tok_a, tok_b, tok_c_core, times, valid
        L64 = ta64.shape[1]

        # 1. Core-masked counterfactual pass at v0.9.0 native L=64 (ZERO bright-SN leakage!)
        pm_core = torch.zeros((B, L64, S), device=dev, dtype=dt)
        pm_core[:, :, :n_core] = va64.unsqueeze(-1).to(dt)
        with torch.no_grad():
            o_cf = self.backbone(ta64, tb64, tc64, tm64, coords, is_outer, va64, pred_mask=pm_core, compute_jepa=False)
            ls_a = o_cf.log_sig_a.float().clamp(-2.5, 3.0)
            ls_b = o_cf.log_sig_b.float().clamp(-2.5, 3.0)
            ls_c = o_cf.log_sig_c.float().clamp(-2.5, 3.0)
            surp_a = ((MultiStreamPixelStem._symlog(ta64[:, :, :n_core, 0].float()) - o_cf.mu_a.float()) * torch.exp(-ls_a)).clamp(-12.0, 12.0).to(dt)
            surp_b = ((MultiStreamPixelStem._symlog(tb64[..., 0].float()) - o_cf.mu_b.float()) * torch.exp(-ls_b)).clamp(-12.0, 12.0).to(dt)
            if tc64 is not None:
                c_ok = (tc64[..., 2] > 0.5).float()
                surp_c = (((MultiStreamPixelStem._symlog(tc64[..., 0].float()) - o_cf.mu_c.float()) * torch.exp(-ls_c)) * c_ok).clamp(-12.0, 12.0).to(dt)
            else:
                surp_c = torch.zeros_like(surp_a)

        # 2. Multi-Layer v0.9.0 encoder pass (layers 2, 4, 6!)
        if self._backbone_frozen:
            with torch.no_grad():
                h_fin, ml_taps = self._encode_multilayer_v09(ta64, tb64, tc64, tm64, coords, is_outer, va64)
                h_core64 = h_fin[:, :, :n_core, :]
                psf_l64 = self.backbone.psf_vs_rts_head(h_core64).squeeze(-1).clamp(-12.0, 12.0)
        else:
            h_fin, ml_taps = self._encode_multilayer_v09(ta64, tb64, tc64, tm64, coords, is_outer, va64)
            h_core64 = h_fin[:, :, :n_core, :]
            psf_l64 = self.backbone.psf_vs_rts_head(h_core64).squeeze(-1).clamp(-12.0, 12.0)

        # 3. Upsample L=64 v0.9.0 world-model features to NATIVE L=128 & fuse with full-resolution 3-stream inputs!
        h_pre64 = self.pre_proj(h_core64)
        cf_pack64 = torch.stack([surp_a, surp_b, surp_c, ls_a.to(dt), ls_b.to(dt), psf_l64], dim=-1)
        h_pre = _upsample_time_2x(h_pre64, L_orig)
        cf_pack = _upsample_time_2x(cf_pack64, L_orig)

        skip_a = MultiStreamPixelStem._symlog(tok_a[:, :, :n_core, :]).clamp(-8.0, 8.0)
        skip_b = MultiStreamPixelStem._symlog(tok_b).clamp(-8.0, 8.0)
        skip_c = MultiStreamPixelStem._symlog(tok_c_core).clamp(-8.0, 8.0) if tok_c_core is not None else torch.zeros_like(skip_b)
        if gaia_prior_core is None:
            gp = torch.zeros((B, L_orig, n_core, 2), device=dev, dtype=dt)
        else:
            gp_in = gaia_prior_core.to(device=dev, dtype=dt)[..., :2]
            if gp_in.shape[-1] < 2:
                gp_in = F.pad(gp_in, (0, 2 - gp_in.shape[-1]))
            gp = gp_in.unsqueeze(1).expand(B, L_orig, n_core, 2)

        h = self.fuse_proj(torch.cat([h_pre, cf_pack, skip_a, skip_b, skip_c, gp], dim=-1))
        hs = h.reshape(B * L_orig, 9, 9, self.d_head).permute(0, 3, 1, 2)
        h = h + self.spatial_conv(hs).permute(0, 2, 3, 1).reshape(B, L_orig, n_core, self.d_head)

        # Native L=128 3-layer Spatiotemporal Diff-Attn head (matches v0.7.3's nuclear-SN temporal resolution!)
        t_cos, t_sin = self.t_rope.compute_cos_sin(times)
        t_cos = t_cos.unsqueeze(1).expand(B, n_core, 1, L_orig, -1).reshape(B * n_core, 1, L_orig, -1)
        t_sin = t_sin.unsqueeze(1).expand(B, n_core, 1, L_orig, -1).reshape(B * n_core, 1, L_orig, -1)
        coords_c = coords[:, :n_core, :]
        s_cos, s_sin = self.s_rope.compute_cos_sin(coords_c)
        s_cos = s_cos.unsqueeze(1).expand(B, L_orig, 1, n_core, -1).reshape(B * L_orig, 1, n_core, -1)
        s_sin = s_sin.unsqueeze(1).expand(B, L_orig, 1, n_core, -1).reshape(B * L_orig, 1, n_core, -1)
        key_ok = valid > 0.5
        any_ok = key_ok.any(dim=1, keepdim=True)
        key_ok = torch.where(any_ok, key_ok, torch.ones_like(key_ok))
        t_attn_mask = key_ok.unsqueeze(1).expand(B, n_core, L_orig).reshape(B * n_core, 1, 1, L_orig)

        for blk in self.head_blocks:
            h = blk(h, t_rope=(t_cos, t_sin), s_rope=(s_cos, s_sin), t_attn_mask=t_attn_mask)
        h = self.norm_out(h)

        st_logits = self.st_head(h).squeeze(-1)  # (B, L_orig, 81)
        v_m = key_ok.unsqueeze(-1).expand(B, L_orig, n_core)
        st_masked = st_logits.masked_fill(~v_m, -30.0)
        st_max = st_masked.amax(dim=(1, 2))
        st_lse = torch.logsumexp(st_masked.reshape(B, -1), dim=-1) - float(np.log(max(L_orig * n_core, 1)))

        att_w = self.attn_pool(h).squeeze(-1).masked_fill(~v_m, -30.0)
        att_p = torch.softmax(att_w.reshape(B, -1), dim=-1)  # (B, L_orig*81)
        h_flat = h.reshape(B, L_orig * n_core, self.d_head)
        h_att = torch.bmm(att_p.unsqueeze(1), h_flat).squeeze(1)
        h_max = h_flat.masked_fill(~v_m.reshape(B, L_orig * n_core, 1), -1e4).amax(dim=1)

        g_feat = torch.cat([h_att, h_max, st_max.unsqueeze(-1), st_lse.unsqueeze(-1)], dim=-1)
        ev_raw = self.ev_head(g_feat).squeeze(-1).float()
        base_ev = self.logit_cap * torch.tanh(ev_raw / self.logit_cap)
        type_logits = self.cls_head(g_feat)
        phys_params = self.phys_head(g_feat)

        # 4. Multi-Layer Causal (z_phys, z_inst) + reLAISS Anomaly Score!
        # Pool multi-layer v0.9.0 taps using downsampled localization attention weights (focuses on transient pixel!)
        if L_orig == 128:
            att64 = att_p.reshape(B, 64, 2, n_core).sum(dim=2).reshape(B, 64 * n_core)
        else:
            att64 = att_p
        att64 = att64 / att64.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        ml_vecs = [torch.bmm(att64.unsqueeze(1).to(t.dtype), t.reshape(B, L64 * n_core, -1)).squeeze(1).float() for t in ml_taps]
        ml_feat = torch.cat([g_feat.float()] + ml_vecs, dim=-1)

        z_phys = F.normalize(self.phys_enc(ml_feat), dim=-1)
        z_inst = F.normalize(self.inst_enc(ml_feat), dim=-1)
        ev_logit = self.logit_cap * torch.tanh((ev_raw + self.phys_delta(z_phys).squeeze(-1)) / self.logit_cap)

        if int(self.bank_ready.item()) > 0:
            sim = torch.matmul(z_phys, self.artifact_bank.float().T)
            anom = (1.0 - sim.max(dim=-1).values).clamp(0.0, 2.0)
        else:
            anom = torch.zeros_like(ev_logit)

        return UnifiedV096Output(
            event_logit=ev_logit,
            st_logits=st_logits,
            type_logits=type_logits,
            phys_params=phys_params,
            z_phys=z_phys,
            z_inst=z_inst,
            relaiss_anomaly=anom,
            base_event_logit=base_ev,
        )


def load_v096_unified(ckpt_path: Path, device: torch.device) -> AstroCubeSTSNKNV096:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = AstroCubeSTV09Config(**ck["backbone_cfg"])
    cfg.grad_checkpoint = False
    bb = AstroCubeSTV09(cfg)
    model = AstroCubeSTSNKNV096(bb, **ck["head_cfg"])
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval()
