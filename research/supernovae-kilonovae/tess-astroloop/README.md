# Supernovae & Kilonovae Discovery: Looped Spatiotemporal Differential Transformers (`snkn`)

Next-generation neural transient discovery pipeline for archival NASA TESS Full-Frame Images (FFIs), engineered to scale to tens of thousands of unlabeled TESS cutouts on Apple Silicon (M5 Max, 64 GB unified memory) and eliminate the remaining camera thermal-focus ripples, per-orbit ramps, and off-nuclear blind spots.

## Why Looped Spatiotemporal Differential Transformers?

Drawing on 2024–2026 Transformer advances — **Huginn** (*Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*), **Ouro** (Looped Language Models with entropy-regularized adaptive exit gates), and **Differential Attention** (Ye et al. 2024) — this package implements two unified architectures:

1. **`AstroLoop1D`** (`snkn/models/loop_1d.py`) — **Full-Sector 16-Channel Looped Differential Transformer**
   - Ingests the **full 27.4-day two-orbit TESS sector** (`L = 256`, ~2.5 h bins) with 16 physics-informed channels:
     - 5 local target spatial basis channels (`monopole`, `1-px annulus`, `2–3 px ring`, `x/y dipoles`)
     - 6 **comparison-star & camera-focus sensors** (top-4 brightest quiet field stars `dF/F`, median field-star flux, and ring-minus-core PSF-width breathing proxy)
     - 5 **sky / pointing / orbit-boundary channels** (outer sky median, x/y Earthshine gradients, field-star static-gradient drift proxy, and orbit-boundary proximity)
2. **`AstroLoopCube`** (`snkn/models/loop_cube.py`) — **Factorized Spatiotemporal Looped World Model**
   - Operates directly on the **`9×9` central pixel patch** (`81` spatial tokens covering both nuclear `0"` and off-nuclear transients out to `~84"`, including `SN 2020tld`-class offsets!) plus **8 outer comparison-star & sky reference tokens**.
   - Alternates **Temporal Differential Attention** (with **Continuous-Time RoPE** in physical elapsed days) and **Spatial Differential Attention** (with **2D Spatial RoPE** in physical pixel offsets) inside a weight-tied **Prelude → Looped Core × $r$ → Coda** stack.

### Modern Architectural Stack (`snkn/models/blocks.py`)
- **Prelude–Core–Coda with Input Injection (Huginn):** Unique prelude/coda layers wrap a shared recurrent core; each loop step re-injects the anchored prelude embedding so iterative systematics subtraction never drifts away from the raw TESS measurements.
- **Sandwich RMSNorm + QK-Norm:** Bounds hidden norms and attention logits across arbitrary loop depths ($r = 1 \dots 12+$).
- **Differential Attention fused with PyTorch SDPA:** $(\text{softmax}(Q_1 K_1^\top/\sqrt{d}) - \lambda\,\text{softmax}(Q_2 K_2^\top/\sqrt{d}))V$ performs learned common-mode cancellation (suppressing camera-wide thermal ripples & Earthshine) at native Metal FlashAttention speed.
- **Ouro Multi-Step Supervision & Adaptive Exit Gate:** Supervises heteroscedastic Gaussian NLL $(\hat{\mu}, \log \hat{\sigma})$ at *every* loop step with uniform-prior KL regularization to prevent early-exit collapse — unlocking **2-stage elastic test-time compute** (`fast_loops=2` to scan thousands of galaxies, automatically escalating to `deep_loops=6–8` on borderline candidates).
- **Contiguous Block/Tube Masking + Strict `sign = ±1` Augmentation:** Masks 1.5–8 day contiguous spans (and `3×3` PSF tubes) while leaving comparison stars visible, preventing trivial local interpolation of smooth supernovae and guaranteeing unbiased inverted-flux null (`sign = -1`) calibration.

## Quick Start (Apple Silicon M5 Max)

### 1. Run Unit & End-to-End Verification Tests
```bash
cd research/supernovae-kilonovae
.venv/bin/pytest -v
```

### 2. Scale Up Data Ingestion (Super-Stamp Tiling + Scaled Benchmark v2)
One `119×119` TESSCut super-stamp yields up to **49 real non-overlapping `17×17` TESS cutouts** (~20–40× faster than single-target queries), automatically enforcing a `0.08°` leakage-exclusion cone around every Benchmark v2 galaxy and supernova:
```bash
# Build Benchmark v2 (up to 200 real Fausnaugh+2023 TESS SNe + 250 quiet GLADE+ galaxies)
.venv/bin/python scripts/ingest_tess_corpus.py --mode benchmark --max-sne 200 --max-galaxies 250 --workers 8

# Build Large-Scale Pretraining Shards (250 super-stamps -> ~10,000-12,000 real TESS cubes; 1000 -> ~45,000+)
.venv/bin/python scripts/ingest_tess_corpus.py --mode pretrain --n-superstamps 250 --workers 8
```

### 3. Train on Apple M5 Max (`mps` + `bfloat16`)
```bash
# Train AstroLoop1D (large preset: ~4.5M unique params, effective depth 14-26 layers via looping)
.venv/bin/python scripts/train_model.py --arch loop_1d --preset large --epochs 40 --batch-size 128

# Train AstroLoopCube (unified nuclear + off-nuclear 9x9 spatiotemporal world model)
.venv/bin/python scripts/train_model.py --arch loop_cube --preset base --epochs 30 --batch-size 16
```

### 4. Evaluate on Dev-Bench v2 / Sealed Lockbox-Bench v2 (with Test-Time Loop Scaling)
```bash
.venv/bin/python scripts/run_benchmark.py --checkpoint checkpoints/loop_1d_large.pt --split dev --loops 2,4,6,8
```
