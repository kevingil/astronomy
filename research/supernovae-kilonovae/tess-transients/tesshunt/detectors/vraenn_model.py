"""Villar et al. (2020, arXiv:2010.11194; 2021, arXiv:2103.12102) VRAENN + Isolation Forest
adapted for TESS spatial-multivariate difference-image cubes.

Instead of 6 LSST color bands, each TESS cutout yields 5 spatial-diagnostic channels:
  [0] central ePSF flux (monopole signal at host galaxy)
  [1] 1-pixel annulus flux (moving-asteroid / extended halo diagnostic)
  [2] 2-3 pixel outer ring flux (scattered-light / strap residual diagnostic)
  [3] x-dipole PSF gradient (pointing jitter / offset flare diagnostic)
  [4] y-dipole PSF gradient

Uses Villar's phase-conditioned repeat-layer GRU Variational Autoencoder + Isolation Forest
trained strictly unsupervised on quiet/nuisance TESS cubes (zero transient labels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

from ..models import make_tess_epsf


def extract_spatial_multivariate_channels(
    t_g: np.ndarray,
    resid_s: np.ndarray,
    active: np.ndarray,
    tx: float,
    ty: float,
    psf_sigma: float,
    t_center: float,
    half_window_days: float = 8.0,
    n_grid: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 5-channel spatial-diagnostic time series on a phase grid around t_center.

    Returns:
      X: (n_grid, 5) standardized channel array (zero-filled in gaps)
      phases: (n_grid,) phase in days relative to t_center normalized by half_window_days
      mask: (n_grid,) 1.0 where valid TESS observations exist, 0.0 in downlink/glint gaps
    """
    T, H, W = resid_s.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx = xx - tx
    dy = yy - ty
    rr = np.hypot(dx, dy)

    # Channel 0: ePSF monopole
    psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma, oversample=3).astype(np.float64)
    p_norm = max(float(np.sum(psf**2)), 1e-9)
    ch0 = np.einsum("thw,hw->t", resid_s, psf) / p_norm

    # Channel 1: 1-pixel inner annulus (1.1 <= r <= 2.4)
    m_ann1 = (rr >= 1.1) & (rr <= 2.4)
    ch1 = np.mean(resid_s[:, m_ann1], axis=1) if np.any(m_ann1) else np.zeros(T)

    # Channel 2: 2-3 pixel outer ring (2.5 <= r <= 4.2)
    m_ann2 = (rr >= 2.5) & (rr <= 4.2)
    ch2 = np.mean(resid_s[:, m_ann2], axis=1) if np.any(m_ann2) else np.zeros(T)

    # Channels 3, 4: x & y dipole gradients (orthogonal to monopole PSF!)
    dip_x = dx * psf
    dip_y = dy * psf
    dx_norm = max(float(np.sum(dip_x**2)), 1e-9)
    dy_norm = max(float(np.sum(dip_y**2)), 1e-9)
    ch3 = np.einsum("thw,hw->t", resid_s, dip_x) / dx_norm
    ch4 = np.einsum("thw,hw->t", resid_s, dip_y) / dy_norm

    raw = np.stack([ch0, ch1, ch2, ch3, ch4], axis=1)  # (T, 5)
    # Robust standardization per channel using quiet active frames
    med = np.median(raw[active], axis=0)
    mad = np.median(np.abs(raw[active] - med[None, :]), axis=0) * 1.4826 + 1e-6
    std_raw = np.clip((raw - med[None, :]) / mad[None, :], -25.0, 25.0)

    # Bin onto uniform phase grid [-half_window_days, +half_window_days] around t_center
    edges = np.linspace(t_center - half_window_days, t_center + half_window_days, n_grid + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    phases = (centers - t_center) / half_window_days

    X = np.zeros((n_grid, 5), dtype=np.float32)
    mask = np.zeros(n_grid, dtype=np.float32)

    t_act = t_g[active]
    r_act = std_raw[active]
    b_idx = np.searchsorted(edges, t_act, side="right") - 1
    in_rng = (b_idx >= 0) & (b_idx < n_grid)
    if np.any(in_rng):
        bi = b_idx[in_rng]
        ri = r_act[in_rng]
        counts = np.bincount(bi, minlength=n_grid).astype(np.float64)
        for c in range(5):
            sums = np.bincount(bi, weights=ri[:, c], minlength=n_grid)
            ok = counts > 0
            X[ok, c] = (sums[ok] / counts[ok]).astype(np.float32)
        mask[counts > 0] = 1.0

    return X, phases.astype(np.float32), mask


class SpatialVRAENN(nn.Module):
    """Phase-conditioned Variational Recurrent Autoencoder (Villar et al. 2020/2021)."""

    def __init__(self, n_channels: int = 5, hidden_dim: int = 24, latent_dim: int = 8):
        super().__init__()
        self.n_channels = n_channels
        self.latent_dim = latent_dim
        # Encoder takes [channels, phase, mask]
        self.enc_gru = nn.GRU(n_channels + 2, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        # Decoder takes repeated latent vector z concatenated with explicit phase phi_i (Villar+2020)
        self.dec_gru = nn.GRU(latent_dim + 1, hidden_dim, num_layers=1, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, n_channels)

    def encode(self, x: torch.Tensor, phase: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, C), phase: (B, L), mask: (B, L)
        inp = torch.cat([x * mask.unsqueeze(-1), phase.unsqueeze(-1), mask.unsqueeze(-1)], dim=-1)
        out, _ = self.enc_gru(inp)
        # Masked mean pooling over valid timestamps
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.fc_mu(pooled), self.fc_logvar(pooled).clamp(-6.0, 2.0)

    def decode(self, z: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        L = phase.shape[1]
        z_rep = z.unsqueeze(1).expand(-1, L, -1)
        dec_in = torch.cat([z_rep, phase.unsqueeze(-1)], dim=-1)
        dec_out, _ = self.dec_gru(dec_in)
        return self.fc_out(dec_out)

    def forward(
        self, x: torch.Tensor, phase: torch.Tensor, mask: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, phase, mask)
        if deterministic or not self.training:
            z = mu
        else:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        recon = self.decode(z, phase)
        return recon, mu, logvar


class VRAENNAnomalyScorer:
    """Unsupervised VRAENN + Isolation Forest trained strictly on quiet/nuisance TESS cutouts."""

    def __init__(self, latent_dim: int = 8, hidden_dim: int = 24, seed: int = 42):
        torch.manual_seed(seed)
        self.model = SpatialVRAENN(n_channels=5, hidden_dim=hidden_dim, latent_dim=latent_dim)
        self.iforest: IsolationForest | None = None
        self.recon_med: float = 0.0
        self.recon_mad: float = 1.0
        self.if_med: float = 0.0
        self.if_mad: float = 1.0
        self.seed = seed

    def fit(self, X_list: list[np.ndarray], phase_list: list[np.ndarray], mask_list: list[np.ndarray], epochs: int = 35) -> None:
        torch.manual_seed(self.seed)
        X_t = torch.tensor(np.stack(X_list), dtype=torch.float32)
        P_t = torch.tensor(np.stack(phase_list), dtype=torch.float32)
        M_t = torch.tensor(np.stack(mask_list), dtype=torch.float32)

        opt = torch.optim.Adam(self.model.parameters(), lr=3e-3, weight_decay=1e-4)
        self.model.train()
        N = X_t.shape[0]
        bs = min(64, max(8, N // 4))
        for ep in range(epochs):
            perm = torch.randperm(N)
            beta_kl = min(0.05, 0.05 * (ep + 1) / 15.0)
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                xb, pb, mb = X_t[idx], P_t[idx], M_t[idx]
                recon, mu, logvar = self.model(xb, pb, mb, deterministic=False)
                # Masked MSE reconstruction loss (focusing equally across all 5 spatial channels)
                err = ((recon - xb) ** 2) * mb.unsqueeze(-1)
                rec_loss = err.sum() / (mb.sum() * 5.0).clamp(min=1.0)
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = rec_loss + beta_kl * kl
                opt.zero_grad()
                loss.backward()
                opt.step()

        # Fit Isolation Forest on latent encodings mu + positive central excess feature
        self.model.eval()
        with torch.no_grad():
            recon, mu, _ = self.model(X_t, P_t, M_t, deterministic=True)
            feats, rec_scores = self._compute_raw_scores(X_t, recon, mu, P_t, M_t)

        self.iforest = IsolationForest(n_estimators=200, random_state=self.seed, contamination="auto")
        self.iforest.fit(feats)
        if_raw = -self.iforest.decision_function(feats)  # higher = more anomalous

        self.recon_med = float(np.median(rec_scores))
        self.recon_mad = float(np.median(np.abs(rec_scores - self.recon_med))) * 1.4826 + 1e-4
        self.if_med = float(np.median(if_raw))
        self.if_mad = float(np.median(np.abs(if_raw - self.if_med))) * 1.4826 + 1e-4

    @staticmethod
    def _compute_raw_scores(
        X_t: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, P_t: torch.Tensor, M_t: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute latent feature vector and central-monopole positive reconstruction excess."""
        # Positive reconstruction residual in Channel 0 (central ePSF) near burst core (|phase| <= 0.65)
        # minus outer-ring residual so diffuse scattered light doesn't score high!
        core_m = M_t * (P_t.abs() <= 0.65).float()
        diff0 = torch.relu(X_t[:, :, 0] - recon[:, :, 0])  # positive excess only!
        diff_out = (X_t[:, :, 2] - recon[:, :, 2]).abs()
        pos_excess = ((diff0 - 0.5 * diff_out) * core_m).sum(dim=1) / core_m.sum(dim=1).clamp(min=1.0)
        # Also ratio of channel-0 energy to channel-1/3/4 energy (monopole purity in latent space)
        ch0_pos = (torch.relu(X_t[:, :, 0]) * core_m).sum(dim=1) / core_m.sum(dim=1).clamp(min=1.0)
        ch1_abs = (X_t[:, :, 1].abs() * core_m).sum(dim=1) / core_m.sum(dim=1).clamp(min=1.0)
        dip_abs = ((X_t[:, :, 3].abs() + X_t[:, :, 4].abs()) * core_m).sum(dim=1) / (2.0 * core_m.sum(dim=1).clamp(min=1.0))

        mu_np = mu.cpu().numpy()
        aux = np.stack([ch0_pos.cpu().numpy(), ch1_abs.cpu().numpy(), dip_abs.cpu().numpy()], axis=1)
        feats = np.concatenate([mu_np, aux], axis=1)
        return feats, pos_excess.cpu().numpy()

    def score(self, X: np.ndarray, phase: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        """Score a single (L, 5) spatial-multivariate window."""
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(X[None, :, :], dtype=torch.float32)
            pt = torch.tensor(phase[None, :], dtype=torch.float32)
            mt = torch.tensor(mask[None, :], dtype=torch.float32)
            recon, mu, _ = self.model(xt, pt, mt, deterministic=True)
            feats, rec_scores = self._compute_raw_scores(xt, recon, mu, pt, mt)
        z_rec = float((rec_scores[0] - self.recon_med) / self.recon_mad)
        if self.iforest is not None:
            if_raw = float(-self.iforest.decision_function(feats)[0])
            z_if = float((if_raw - self.if_med) / self.if_mad)
        else:
            z_if = 0.0
        return {"z_recon": z_rec, "z_iforest": z_if, "z_combined": 0.65 * z_rec + 0.35 * z_if}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "iforest": self.iforest,
                "recon_med": self.recon_med,
                "recon_mad": self.recon_mad,
                "if_med": self.if_med,
                "if_mad": self.if_mad,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "VRAENNAnomalyScorer":
        d = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls()
        obj.model.load_state_dict(d["state_dict"])
        obj.iforest = d["iforest"]
        obj.recon_med = float(d["recon_med"])
        obj.recon_mad = float(d["recon_mad"])
        obj.if_med = float(d["if_med"])
        obj.if_mad = float(d["if_mad"])
        return obj
