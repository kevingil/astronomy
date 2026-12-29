"""Configuration dataclasses for AstroLoop1D, AstroLoopCube, data ingestion, and training."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SequenceFeatureConfig:
    """Configuration for v0.6.0 24-channel (backward-compatible with v0.5.1 18-ch & v0.5.0 16-ch) sequence extraction."""

    n_time_bins: int = 256  # Full ~27.4d TESS sector at ~2.57h resolution
    sector_span_days: float = 28.0
    n_comp_stars: int = 4  # Brightest quiet off-target comparison stars
    comp_r_min_px: float = 3.5
    comp_r_max_px: float = 7.5
    clip_sigma: float = 25.0
    # v0.5.0 (16 ch): 5 target spatial + 6 comp-star/focus + 4 sky/pointing + 1 orbit_prox
    # v0.5.1 (18 ch): + ch16 unsigned sky_excess_log (Earthshine) + ch17 unsigned host_static_log
    # v0.6.0 (24 ch): + ch18 signed psf_width_ts + ch19 signed d_shift_dt + ch20 unsigned sky_dt_log
    #                 + ch21 unsigned qual_event_prox + ch22 unsigned sector_edge_prox + ch23 unsigned det_geom
    n_channels: int = 24
    # Indices of flux-signed channels that negate under sign=-1 (unsigned channels stay invariant!)
    signed_channels: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 18, 19)


@dataclass
class CubeFeatureConfig:
    """Configuration for Factorized Spatiotemporal Cube extraction (AstroLoopCube v0.6.0)."""

    n_time_bins: int = 128  # Full ~27.4d sector at ~5.1h resolution (or 256 for high-res)
    sector_span_days: float = 28.0
    core_size: int = 9  # 9x9 central search patch = +/- 4.5 px (~94" radius, covers nuclear + off-nuclear to 74"+)
    n_outer_tokens: int = 8  # Compressed outer comparison-star & sky reference tokens
    clip_sigma: float = 25.0
    # v0.5.0 (4 feats): [norm_flux, flux_err_norm, static_log_flux, valid_mask]
    # v0.5.1 (6 feats): + [orbit_prox, sky_excess_log] (unsigned environmental context)
    # v0.6.0 (10 feats): + [sky_dt_log, qual_event_prox, sector_edge_prox, det_geom] (unsigned instrument context)
    token_features: int = 10


@dataclass
class AstroLoop1DConfig:
    """Prelude-Core-Coda Looped Differential Transformer for full-sector TESS light curves."""

    n_channels: int = 24
    d_model: int = 192
    n_heads: int = 6  # head_dim = 32 -> DiffAttn sub-head dim = 16 (even for RoPE)
    ffn_mult: float = 8.0 / 3.0  # SwiGLU hidden dim
    n_prelude: int = 2
    n_core: int = 2
    n_coda: int = 2
    default_loops: int = 4  # Executed core depth = 2 * 4 = 8 (+ 2 prelude + 2 coda = 12 layers)
    max_loops: int = 8  # Test-time elastic compute up to 20 effective layers
    t_bptt: int = 4  # Backprop through last t_bptt loops during training
    dropout: float = 0.1
    rope_min_period_days: float = 0.08  # ~2h fast timescale
    rope_max_period_days: float = 60.0  # Multi-orbit / sector ramp timescale
    use_diff_attn: bool = True
    use_exit_gate: bool = True
    min_log_sigma: float = -3.5
    max_log_sigma: float = 3.5

    @classmethod
    def preset(cls, name: str, n_channels: int = 24) -> "AstroLoop1DConfig":
        if name == "small":
            return cls(n_channels=n_channels, d_model=128, n_heads=4, n_prelude=1, n_core=2, n_coda=1, default_loops=4, max_loops=8)
        if name == "base":
            return cls(n_channels=n_channels, d_model=192, n_heads=6, n_prelude=2, n_core=2, n_coda=2, default_loops=4, max_loops=8)
        if name == "large":
            return cls(n_channels=n_channels, d_model=256, n_heads=8, n_prelude=2, n_core=3, n_coda=2, default_loops=6, max_loops=10)
        if name == "max":
            return cls(n_channels=n_channels, d_model=384, n_heads=12, n_prelude=2, n_core=3, n_coda=2, default_loops=6, max_loops=12)
        if name == "flat_max":
            # v0.6.0 3-seed ablation winner: 8 unique Differential Transformer layers (K=1, ~14.6M params, ~2.5x faster!)
            return cls(
                n_channels=n_channels,
                d_model=384,
                n_heads=12,
                n_prelude=3,
                n_core=2,
                n_coda=3,
                default_loops=1,
                max_loops=1,
                t_bptt=1,
                use_exit_gate=False,
            )
        raise ValueError(f"Unknown AstroLoop1D preset: {name}")


@dataclass
class AstroLoopCubeConfig:
    """Factorized Spatiotemporal Looped Differential World Model on 9x9 pixel core + outer context."""

    token_features: int = 10
    core_size: int = 9
    n_outer_tokens: int = 8
    d_model: int = 128
    n_heads: int = 4  # head_dim = 32 -> DiffAttn sub-head dim = 16 (divisible by 4 for 2D RoPE)
    ffn_mult: float = 8.0 / 3.0
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    default_loops: int = 4  # 1 prelude + 2*4 core + 1 coda = 10 spatiotemporal blocks (20 attn ops!)
    max_loops: int = 8
    t_bptt: int = 4
    dropout: float = 0.1
    rope_min_period_days: float = 0.15
    rope_max_period_days: float = 60.0
    use_diff_attn: bool = True
    use_exit_gate: bool = True
    min_log_sigma: float = -3.5
    max_log_sigma: float = 3.5

    @classmethod
    def preset(cls, name: str, token_features: int = 10) -> "AstroLoopCubeConfig":
        if name == "small":
            return cls(token_features=token_features, d_model=96, n_heads=4, n_prelude=1, n_core=1, n_coda=1, default_loops=4, max_loops=8)
        if name == "base":
            return cls(token_features=token_features, d_model=128, n_heads=4, n_prelude=1, n_core=2, n_coda=1, default_loops=4, max_loops=8)
        if name == "large":
            return cls(token_features=token_features, d_model=192, n_heads=6, n_prelude=2, n_core=2, n_coda=1, default_loops=5, max_loops=10)
        if name == "max":
            return cls(token_features=token_features, d_model=256, n_heads=8, n_prelude=2, n_core=2, n_coda=2, default_loops=6, max_loops=10)
        if name == "flat_large":
            # v0.6.0 3-seed ablation winner: 6 unique Factorized Spatiotemporal Diff-Transformer blocks (K=1, ~3.7M params, ~2.2x faster!)
            return cls(
                token_features=token_features,
                d_model=192,
                n_heads=6,
                n_prelude=2,
                n_core=2,
                n_coda=2,
                default_loops=1,
                max_loops=1,
                t_bptt=1,
                use_exit_gate=False,
            )
        raise ValueError(f"Unknown AstroLoopCube preset: {name}")


@dataclass
class TrainConfig:
    """Training hyperparameters optimized for Apple Silicon M5 Max (64 GB unified memory)."""

    epochs: int = 40
    batch_size: int = 64
    lr: float = 6e-4
    min_lr: float = 1e-5
    weight_decay: float = 2e-2
    warmup_frac: float = 0.08
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    use_bf16: bool = True  # Native bfloat16 autocast on M5 Max MPS / modern CUDA
    num_workers: int = 0  # Unified memory / pre-loaded shards -> 0 avoids macOS fork overhead
    seed: int = 2026
    # Contiguous block masking parameters (forces long-range + cross-star prediction!)
    mask_span_min_days: float = 1.5
    mask_span_max_days: float = 8.0
    n_mask_spans: int = 2
    cube_multiscale_mask: bool = True  # v5.1: mix 3x3 + 5x5 (incl. nuclear-centered) spatial masks
    env_loss_reweight: bool = True  # v5.1: mild [0.45, 1.0] soft downweight on extreme orbit-edge/Earthshine frames
    eval_every_steps: int = 0  # Optional mid-epoch val + checkpoint interval for large 50k runs
    sign_flip_aug: bool = True  # Enforces strict sign=±1 equivariance for inverted-null calibration
    # Ouro multi-step & adaptive exit gate loss weights
    step_loss_weight: float = 0.35
    exit_kl_weight: float = 0.05
    step_loss_mode: str = "uniform"  # "uniform" (Ouro Stage I) or "ramp" (final-dominant quadratic depth ramp)
    randomize_loops: bool = True
    loop_min: int = 2
    loop_max: int = 6
    target_channels: tuple[int, ...] = field(default_factory=lambda: (0, 1, 2, 3, 4))
