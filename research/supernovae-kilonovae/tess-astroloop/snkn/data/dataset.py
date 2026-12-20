"""Sharded PyTorch Datasets with physics-aware contiguous block/tube masking and sign-flip augmentation.

Designed for Apple Silicon unified memory (64 GB): pre-loads float16 shards cleanly into
contiguous RAM tensors for zero-I/O training at tens of thousands of cubes per epoch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import SequenceFeatureConfig, TrainConfig


class ShardedSequenceDataset(Dataset):
    """Pretraining dataset for AstroLoop1D with contiguous multi-day span masking + sign-flip augmentation."""

    def __init__(
        self,
        shard_paths: list[Path],
        train_cfg: TrainConfig | None = None,
        seq_cfg: SequenceFeatureConfig | None = None,
        is_train: bool = True,
    ):
        self.train_cfg = train_cfg or TrainConfig()
        self.seq_cfg = seq_cfg or SequenceFeatureConfig()
        self.is_train = is_train

        # Two-pass pre-allocation eliminates the 2x np.concatenate peak RAM spike at 50k+ scale!
        # Supports seamlessly mixing v0.5.1 (18-ch) & v0.6.0 (24-ch) shards via clean zero-padding on trailing channels.
        sorted_paths = sorted(shard_paths)
        counts: list[int] = []
        L_dim, C_dim = 256, self.seq_cfg.n_channels
        for p in sorted_paths:
            with np.load(p, allow_pickle=False) as d:
                sh = d["x"].shape
                counts.append(int(sh[0]))
                L_dim = int(sh[1])
                C_dim = max(C_dim, int(sh[2]))
        total_n = sum(counts)
        self.x = np.zeros((total_n, L_dim, C_dim), dtype=np.float16)
        self.times = np.empty((total_n, L_dim), dtype=np.float32)
        self.mask = np.empty((total_n, L_dim), dtype=np.uint8)
        off = 0
        for p, n in zip(sorted_paths, counts):
            with np.load(p, allow_pickle=False) as d:
                arr_x = d["x"]
                self.x[off : off + n, :, : arr_x.shape[2]] = arr_x
                self.times[off : off + n] = d["times"]
                self.mask[off : off + n] = d["mask"]
            off += n
        self.n_channels = C_dim
        self.signed_idx = np.array([c for c in self.seq_cfg.signed_channels if c < self.n_channels], dtype=np.int64)
        self.target_idx = np.array(self.train_cfg.target_channels, dtype=np.int64)

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        times: np.ndarray,
        mask: np.ndarray,
        train_cfg: TrainConfig | None = None,
        seq_cfg: SequenceFeatureConfig | None = None,
        is_train: bool = True,
    ) -> "ShardedSequenceDataset":
        obj = cls([], train_cfg=train_cfg, seq_cfg=seq_cfg, is_train=is_train)
        obj.x = x.astype(np.float16)
        obj.times = times.astype(np.float32)
        obj.mask = mask.astype(np.uint8)
        return obj

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = self.x[idx].astype(np.float32).copy()  # (L, C)
        times = self.times[idx].astype(np.float32).copy()  # (L,)
        valid = self.mask[idx].astype(np.float32).copy()  # (L,)
        L, C = x.shape

        # Deterministic rng for validation, random for training
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx + 1337)

        # 1. Strict sign-flip augmentation (±1) on all flux-signed channels
        if self.is_train and self.train_cfg.sign_flip_aug and rng.random() < 0.5:
            x[:, self.signed_idx] *= -1.0

        # 2. Hybrid masking on target channels ONLY (leaving comparison-star & sky channels visible!):
        #    - 35% of training samples: FULL-SECTOR target masking (forces pure cross-star/sky prediction ->
        #      eliminates interpolation leakage on 15-27d slow supernovae!)
        #    - 65% of training samples: contiguous multi-day span masking (1.5-8d, optimal for fast KNe!)
        pred_mask = np.zeros(L, dtype=np.float32)
        valid_pos = np.where(valid > 0.5)[0]
        if len(valid_pos) >= 12:
            if self.is_train and rng.random() < 0.35:
                pred_mask[valid > 0.5] = 1.0
            else:
                t_min, t_max = float(times[valid_pos[0]]), float(times[valid_pos[-1]])
                for _ in range(self.train_cfg.n_mask_spans):
                    span_d = float(rng.uniform(self.train_cfg.mask_span_min_days, self.train_cfg.mask_span_max_days))
                    center_d = float(rng.uniform(t_min + 0.5 * span_d, max(t_min + 0.5 * span_d + 0.1, t_max - 0.5 * span_d)))
                    in_span = (np.abs(times - center_d) <= 0.5 * span_d) & (valid > 0.5)
                    pred_mask[in_span] = 1.0

        # Fallback if masking missed valid tokens
        if np.sum(pred_mask) < 4 and len(valid_pos) >= 4:
            mid = len(valid_pos) // 2
            pred_mask[valid_pos[max(0, mid - 4) : min(len(valid_pos), mid + 4)]] = 1.0

        target = x[:, self.target_idx].copy()  # (L, C_tgt)
        x_in = x.copy()
        # Zero out masked target channels in model input while preserving comparison-star & sky channels!
        m_bool = pred_mask > 0.5
        for c in self.target_idx:
            x_in[m_bool, c] = 0.0

        # v5.1 mild environmental loss weight: [0.45, 1.0] downweighting extreme orbit-edge / Earthshine spikes
        # while still letting heteroscedastic log_sigma learn calibrated high uncertainty on bad epochs!
        loss_w = np.ones(L, dtype=np.float32)
        if self.train_cfg.env_loss_reweight and C >= 16:
            orb_p = np.clip(x[:, 15], 0.0, 1.0)
            sky_e = np.clip(x[:, 16], 0.0, 2.0) if C >= 17 else 0.0
            loss_w = np.clip(1.0 / (1.0 + 0.55 * orb_p + 0.45 * np.maximum(sky_e - 0.35, 0.0)), 0.45, 1.0).astype(
                np.float32
            )

        return {
            "x_in": torch.from_numpy(x_in),  # (L, C)
            "target": torch.from_numpy(target),  # (L, C_tgt)
            "times": torch.from_numpy(times),  # (L,)
            "valid": torch.from_numpy(valid),  # (L,)
            "pred_mask": torch.from_numpy(pred_mask),  # (L,)
            "loss_weight": torch.from_numpy(loss_w),  # (L,)
        }


class ShardedCubeDataset(Dataset):
    """Pretraining dataset for AstroLoopCube with 3x3 x [2-8d] spatiotemporal pixel-tube masking."""

    def __init__(
        self,
        shard_paths: list[Path],
        core_size: int = 9,
        train_cfg: TrainConfig | None = None,
        is_train: bool = True,
        target_features: int = 10,
    ):
        self.core_size = core_size
        self.train_cfg = train_cfg or TrainConfig()
        self.is_train = is_train

        # Two-pass pre-allocation eliminates the 2x (~14 GB) np.concatenate peak RAM spike at 50k+ scale!
        # Supports seamlessly mixing v0.5.1 (6-feat) & v0.6.0 (10-feat) shards via zero-padding on trailing channels.
        sorted_paths = sorted(shard_paths)
        counts: list[int] = []
        L_dim, S_dim, F_dim = 128, 89, target_features
        for p in sorted_paths:
            with np.load(p, allow_pickle=False) as d:
                sh = d["tokens"].shape
                counts.append(int(sh[0]))
                L_dim, S_dim = int(sh[1]), int(sh[2])
                F_dim = max(F_dim, int(sh[3]))
        total_n = sum(counts)
        self.tokens = np.zeros((total_n, L_dim, S_dim, F_dim), dtype=np.float16)
        self.times = np.empty((total_n, L_dim), dtype=np.float32)
        self.coords = np.empty((total_n, S_dim, 2), dtype=np.float16)
        self.is_outer = np.empty((total_n, S_dim), dtype=np.bool_)
        self.mask = np.empty((total_n, L_dim), dtype=np.uint8)
        off = 0
        for p, n in zip(sorted_paths, counts):
            with np.load(p, allow_pickle=False) as d:
                arr_t = d["tokens"]
                self.tokens[off : off + n, :, :, : arr_t.shape[3]] = arr_t
                self.times[off : off + n] = d["times"]
                self.coords[off : off + n] = d["coords"]
                self.is_outer[off : off + n] = d["is_outer"]
                self.mask[off : off + n] = d["mask"]
            off += n
        self.token_features = F_dim

    @classmethod
    def from_arrays(
        cls,
        tokens: np.ndarray,
        times: np.ndarray,
        coords: np.ndarray,
        is_outer: np.ndarray,
        mask: np.ndarray,
        core_size: int = 9,
        train_cfg: TrainConfig | None = None,
        is_train: bool = True,
    ) -> "ShardedCubeDataset":
        obj = cls([], core_size=core_size, train_cfg=train_cfg, is_train=is_train)
        obj.tokens = tokens.astype(np.float16)
        obj.times = times.astype(np.float32)
        obj.coords = coords.astype(np.float16)
        obj.is_outer = is_outer.astype(np.bool_)
        obj.mask = mask.astype(np.uint8)
        return obj

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tok = self.tokens[idx].astype(np.float32).copy()  # (L, S, 4)
        times = self.times[idx].astype(np.float32).copy()  # (L,)
        coords = self.coords[idx].astype(np.float32).copy()  # (S, 2)
        is_outer = self.is_outer[idx].copy()  # (S,)
        valid = self.mask[idx].astype(np.float32).copy()  # (L,)
        L, S, _ = tok.shape
        cs = self.core_size
        S_core = cs * cs

        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx + 7919)

        # 1. Strict sign-flip augmentation on channel 0 (signed residual flux)
        if self.is_train and self.train_cfg.sign_flip_aug and rng.random() < 0.5:
            tok[:, :, 0] *= -1.0

        # 2. Random spatial 90-degree rotation / flip on core grid (4x-8x spatial data augmentation!)
        if self.is_train and rng.random() < 0.5:
            k_rot = int(rng.integers(1, 4))
            core_tok = tok[:, :S_core, :].reshape(L, cs, cs, -1)
            core_tok = np.rot90(core_tok, k=k_rot, axes=(1, 2)).copy()
            tok[:, :S_core, :] = core_tok.reshape(L, S_core, -1)
            # Rotate coordinates consistently
            for _ in range(k_rot):
                coords = np.stack([-coords[:, 1], coords[:, 0]], axis=1)

        # 3. v5.1 Multi-Scale Hybrid Spatiotemporal Masking inside the 9x9 core (outer comparison stars stay visible!):
        #    - Temporal: 35% full-sector pixel-column masking (zero SN interpolation leakage!) + 65% [1.5-8d] tubes
        #    - Spatial:  50% 5x5 tile (incl. nuclear-centered [2:7, 2:7] so 5x5 inference is 100% in-distribution
        #                with zero nuclear PSF boundary leakage!) + 50% 3x3 fine-grained tile!
        pred_mask = np.zeros((L, S), dtype=np.float32)
        valid_pos = np.where(valid > 0.5)[0]
        if len(valid_pos) >= 8:
            full_col = self.is_train and (rng.random() < 0.35)
            t_min, t_max = float(times[valid_pos[0]]), float(times[valid_pos[-1]])
            n_spans = 1 if full_col else self.train_cfg.n_mask_spans
            for _ in range(n_spans):
                if full_col:
                    t_sel = valid > 0.5
                else:
                    span_d = float(rng.uniform(self.train_cfg.mask_span_min_days, self.train_cfg.mask_span_max_days))
                    center_d = float(rng.uniform(t_min + 0.5 * span_d, max(t_min + 0.5 * span_d + 0.1, t_max - 0.5 * span_d)))
                    t_sel = (np.abs(times - center_d) <= 0.5 * span_d) & (valid > 0.5)
                use_5x5 = self.train_cfg.cube_multiscale_mask and (rng.random() < 0.5)
                if use_5x5:
                    rad = 2
                    if rng.random() < 0.40:
                        cy, cx = cs // 2, cs // 2  # Nuclear-centered 5x5 tile!
                    else:
                        cy = int(rng.integers(1, max(2, cs - 1)))
                        cx = int(rng.integers(1, max(2, cs - 1)))
                else:
                    rad = 1
                    cy = int(rng.integers(0, cs))
                    cx = int(rng.integers(0, cs))
                s_indices = []
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < cs and 0 <= nx < cs:
                            s_indices.append(ny * cs + nx)
                pred_mask[np.ix_(t_sel, s_indices)] = 1.0

        if np.sum(pred_mask) < 4 and len(valid_pos) >= 4:
            mid = len(valid_pos) // 2
            center_pix = (cs // 2) * cs + (cs // 2)
            pred_mask[valid_pos[max(0, mid - 2) : min(len(valid_pos), mid + 2)], center_pix] = 1.0

        target_flux = tok[:, :, 0].copy()  # (L, S)
        tok_in = tok.copy()
        tok_in[pred_mask > 0.5, 0] = 0.0  # Hide flux inside masked spatiotemporal tube

        # v5.1 mild environmental loss weight broadcast over (L, S)
        F = tok.shape[2]
        loss_w = np.ones((L, S), dtype=np.float32)
        if self.train_cfg.env_loss_reweight and F >= 5:
            orb_p = np.clip(tok[:, 0, 4], 0.0, 1.0)
            sky_e = np.clip(tok[:, 0, 5], 0.0, 2.0) if F >= 6 else 0.0
            w_t = np.clip(1.0 / (1.0 + 0.55 * orb_p + 0.45 * np.maximum(sky_e - 0.35, 0.0)), 0.45, 1.0).astype(
                np.float32
            )
            loss_w = np.broadcast_to(w_t[:, None], (L, S)).copy()

        return {
            "tok_in": torch.from_numpy(tok_in),  # (L, S, F)
            "target_flux": torch.from_numpy(target_flux),  # (L, S)
            "times": torch.from_numpy(times),  # (L,)
            "coords": torch.from_numpy(coords),  # (S, 2)
            "is_outer": torch.from_numpy(is_outer),  # (S,)
            "valid": torch.from_numpy(valid),  # (L,)
            "pred_mask": torch.from_numpy(pred_mask),  # (L, S)
            "loss_weight": torch.from_numpy(loss_w),  # (L, S)
        }
