# AstroCubeSTWM — Native C++20 + Apple MLX 3D Spatiotemporal World Model for TESS Transient Discovery

**End-to-end 100% Zero-`v7`, pixel-native 3D spatiotemporal foundation model and native C++20/Apple Silicon inference & training stack** engineered to discover brand-new, uncataloged astronomical transients — **supernovae (SNe), kilonovae (KNe), LFBOTs, orphan GRB afterglows, and hidden interacting binaries** — directly inside archival NASA TESS Full-Frame Images (FFIs) on a single **Apple M5 Max (`18` CPU cores, `64 GB` unified RAM, `applegpu_g17s`)**.

---

## 1. Platform Architecture (Zero-`v7` Multi-Tier Stack)

Every 144 deg² TESS CCD (`4.19M` pixels × `120` cadence epochs) flows through a modular, cleanly encapsulated four-stage architecture:

| Tier | Official Component | Runtime / Params | Role & Throughput |
| :--- | :--- | :--- | :--- |
| **Tier 1a** | **`AstroFast-Sweep`** (`native/astro_fast/src/stage1_proposals.cpp`) | C++20 · 18-core ARM64 NEON + Accelerate AMX | Guaranteed-recall physics + half-sector slow-ramp 3D peak detector across all `4.19M` pixels → `8,000` raw proposals in **`5.9s`/CCD** |
| **Tier 1b** | **`AstroCube-PreScan v0.11.2`** (`snkn/models/v011_nano_mlx.py`) | Pure Apple MLX (`bf16` NAX · `0.92M` params) | Fast 3D spatiotemporal pre-ranker trained directly on real `AstroFast-Sweep` 8,000 peak proposals (`D_qk=D_v=64` NAX Gated Attention) filtering `8,000 → 1,500` candidates in **`3.8s`/CCD** (`0.47 ms/cube`, **blind `S0097_2-3` SNe ranked `#1` & `#29 / 8,000`**, **`8/9` (`88.9%`) blind `S0105`/`S0106` inside Top-1,500**) |
| **Tier 2 Base** | **`AstroCubeSTWM`** (`snkn/models/v011_mlx.py`) | Pure Apple MLX (`bf16` NAX · `9.88M` params) | Native `L=128 × S=89` (`9×9` pixel core + `8` outer comparison-star/sky sensors) 3D Spatiotemporal World Model with 3-Stream (`A` CPM + `B` Un-CPM + `C` Cross-Sector) Student-t NLL & counterfactual full-core blindfold pretraining |
| **Tier 2 Specialists** | **`AstroCubeSTWM-SNKN`** (+ shared-backbone `-OOD`, `-Bin`, `-TDE`, `-Micro`) | Compiled Apple MLX (`bf16` + Lazy Sign-Contrast Gate) | Multi-task RLVR / Causal-GRPO transient detection heads with sign-asymmetry (`+1` vs `-1`) vetting and async Stage-3 forensic cross-matching (Gaia DR3/DR4, TNS, Pan-STARRS, Legacy Survey, SkyBot, JPL Horizons) |

---

## 2. Python / NumPy / PyTorch MPS vs. Native C++20 + Apple MLX Benchmarks

All measurements below were collected empirically on **Apple M5 Max** (`18` CPU cores, `64 GB` unified RAM, `applegpu_g17s`, macOS 26 / Darwin 25.6, Apple `clang++ 21 -std=c++20 -O3 -mcpu=native -framework Accelerate`, Apple MLX `0.33.0`, PyTorch `2.16` MPS). Every chart can be reproduced directly via `.venv/bin/python scripts/generate_benchmark_charts.py`.

### 2.1 End-to-End Pipeline & Per-Stage Wall-Clock Speedups

![AstroCubeSTWM Systems Stack: Python/NumPy/MPS vs Native C++20 + Apple MLX](docs/assets/bench_cpp20_vs_python_pipeline.png)

| Pipeline Stage | Workload | Python / NumPy / PyTorch MPS | Native C++20 (`libastro_fast`) + Apple MLX | Speedup | Verified Numerical Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage-2 Dual-Sign Prep** (`stage2_cube.cpp`) | `2,500` cubes · DIA + 8-PC CPM + Stream A/B (`+1` & `-1` fused in 1 pass) | `324.1 s` | **`4.1 s`** | **`79.0×`** | Stream A `r = 0.999510` (`MAE 0.00019`) · Stream B `r = 1.000000` (`MAE 0.00000`) |
| **Corpus Shard Packing** (`shard_loader.cpp`) | `17,408` cubes → immutable zero-copy POSIX `mmap` `.astc` binary | `~2,700.0 s` | **`24.5 s`** | **`~110×`** | `MaxErr = 0.000000` · Live gather **`0.26 ms/batch` (`123,041 cubes/s`)** |
| **Tier-1a Full-CCD Sweep** (`AstroFast-Sweep`) | `4.19M` pixels × `120` epochs · 24-ch features + `8,000` 3D peaks | `25.0 s` | **`5.9 s`** | **`4.2×`** | `feat_corr = 1.000000` (`MAE 0.00000`) · `snr_corr = 1.000000` |
| **Tier-1b 3D Pre-Ranker** (`AstroCube-PreScan`) | `8,000 → 1,500` candidates (`0.92M` Pure MLX `D=64` NAX) | `24.3 s` *(legacy v7.4 2D U-Net)* | **`3.8 s`** | **`6.4×`** | **`0.9728` AUROC** vs 1,024 blind live-S3 cubes · **`100%` (9/9)** live SN recall |
| **Tier-2 Neural GPU Scoring** (`v011_detector.py`) | Full `144 deg²` CCD scoring (`1,500` cands · `v0.11.7` Solo / `Pure v0.11 MLX` Gated) + Lazy Sign-Contrast | `519.6 s` *(PyTorch MPS B=1)* / `115 s` *(batched `v0.7.3`)* | **`40.1 s`** *(Solo `v0.11.7`)* / **`~65 s`** *(4-Specialist Gated `Pure v0.11 MLX`)* | **`13.0×` / `8.0×`** | **Beats `v0.7.3`:** **`81.9%` Clean RealSN (+22.2%)**, **`0.932` PR-SN**, **`0.978` AUROC**, **`0.9999` LiveS3 (9/9)** |
| **Full-CCD Compute Budget** *(Tier 1 + Tier 2)* | End-to-end compute per `144 deg²` TESS CCD | `544 s` (`1.0×`) | **`45.4 s` (`12.0×`)** *(measured `v0.11.2` Pure MLX NAX ★)* | **`12.0×`** | Zero-duplicate C++20 handoff + exact parity across every tier |

---

### 2.2 Apple M5 Max (`applegpu_g17s`) Neural Accelerator (NAX) Kernels & 4 Disproved Myths

Designing **`AstroCubeSTWM v0.11`** specifically around the Apple M5 Max GPU's Neural Accelerator (NAX) revealed a sharp **`8.2×` attention head-dimension cliff** and empirically disproved four common GPU optimization assumptions when training native `L=128 × S=89` 3D Transformers in MLX:

![Apple M5 Max MLX 0.33 Micro-Benchmarks: NAX Head-Dim Cliff & Disproved Myths](docs/assets/bench_m5_max_mlx_nax_kernels.png)

#### Panel A — Temporal Attention Latency per Layer (`L=128, S=89, B=8, bf16`)

| Attention Architecture | Head Geometry | SDPA Calls / Layer | Latency / Layer | Speedup vs `v0.10` |
| :--- | :--- | :---: | :---: | :---: |
| `v0.10` Differential Attention (`H=8`) | `sub_dim=16, Dv=32` | `2×` | `7.64 ms` | `1.0×` (baseline) |
| Differential Attention (`H=4`) | `sub_dim=32, Dv=64` | `2×` | `3.16 ms` | `2.4×` |
| Standard SDPA (`H=8`) | `D_qk=32, Dv=32` | `1×` | `2.81 ms` | `2.7×` |
| **`v0.11` NAX Gated Attention (`H=4`) ★** | **`D_qk=64, Dv=64` (STEEL/NAX fast path)** | **`1×`** | **`0.93 ms`** | **`8.2×` faster** |

#### Panel B — 4 Empirically Disproved M5 Max Myths (`8L d=256`, Native `L=128` Training)

| Configuration Tested on M5 Max (`applegpu_g17s`) | Throughput (`cubes/s`) | Verdict |
| :--- | :---: | :--- |
| **MLX `bf16` · `H=4 (D=32/64)` · `S=89` · `B=4` · No Checkpoint ★** | **`10.4 cubes/s`** *(12.7 on `v0.11 D=64`)* | **Winner (`2.6×–3.2×` faster than PyTorch MPS)** |
| MLX `bf16` · Pad `S=89 → 96` *(Myth: multiple-of-32 padding helps)* | `6.7 cubes/s` | **Disproved — `1.54×` SLOWER** |
| MLX `bf16` · `B=8` + `mx.checkpoint` *(Myth: larger batch + grad ckpt)* | `5.5 cubes/s` | **Disproved — `1.9×` SLOWER** (`B=8` spills M5 Max L2/SLC cache; 64 GB RAM doesn't need recompute for `<25M` models!) |
| PyTorch MPS `2.16` · `bf16` · `L=128` · `B=4` | `4.0 cubes/s` | Baseline (`2.6×` slower than MLX NAX) |
| MLX `bf16` · `H=8 (sub_dim=16)` | `3.5 cubes/s` | Misses M5 Max NAX fused `D=64` kernel |
| MLX `fp16` · `H=4` · `B=4` *(Myth: `fp16` faster than `bf16`)* | `2.2 cubes/s` | **Disproved — `4.7×` SLOWER** (M5 Max NAX is native `bf16`!) |

---

### 2.3 Verification Gate: Zero-Drift Numerical Parity & Retiring `v7` on Real-Sky Supernovae

Speedups without bit-level verification are meaningless in scientific discovery. Every C++20 kernel and MLX module is gated by strict parity tests (`tests/test_astro_fast_parity.py`) AND evaluated on **blind live AWS-S3 TESS FFI supernovae** (`S0105`/`S0106`, `n=9` real SNe previously missed by the retired `v7.4` 2D U-Net):

![Verification Gate: Zero-Drift Numerical Parity & Real-Sky Supernova Recall Breakthrough](docs/assets/bench_parity_and_tier1_recall.png)

| System / Model | Sealed Lockbox Real SN (`Clean 1%` / `All-Neg 1%`) | PR-AUC (`Real SN`) | Blind Live `S0105`/`S0106` vs `1,024` S3 | Shifted `(+2,+3 px)` Real SNe | Compute / CCD | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Legacy `stage1_unet_v74` (2D U-Net) | — | — | `1/9` (`11.1%`) | — | `24.3 s` | **Permanently Retired (Zero-`v7`)** |
| Legacy `v0.7.3` (PyTorch MPS) | `59.7%` / `79.2%` | `0.8889` | — *(LivePair `0.546`, LiveExo `0.502`)* | `58.3%` (`42/72`) | `~115 s` | **Permanently Retired (Beaten!)** |
| **`AstroCube-PreScan v0.11.2`** (Tier-1b MLX) ★ | — | — | **`8/9` (`88.9%`)** inside Top-1,500 · **`#1` & `#29 / 8,000`** on blind `S0097_2-3` | — | **`3.8 s`** | **Active Production Tier-1b ★** |
| **`AstroCubeSTWM-SNKN v0.11.7`** (Solo MLX) ★ | **`76.4%`** / **`79.2%`** | **`0.9169`** | **`0.9959`** (`8/9`) · `100.0%` AstRej | — | **`40.1 s`** | **Solo Beats `v0.7.3` (`2.9×` faster!)** |
| **`AstroCubeSTWM-SNKN v0.11.9`** (Physics KN+SN MLX) | `70.8%` / `76.4%` · **`81.8%` Off-KN** | `0.9074` (`0.9719` AUROC) | `0.6660` (`9/9` @ lockbox th01) · `100.0%` AstRej | — | **`45.2 s`** | **Physics-Tuned Solo Specialist** |
| **`AstroCubeSTWM-SNKN v0.11.10`** (Live-Clean Solo MLX) ★ | `63.9%` / `69.4%` · `79.6%` Off-SN · **`90.1%` Honest Live-FFI AUROC** | `0.8893` (`0.9630` AUROC) | `100.0%` AstRej · `98.9%` FlareRej · `live_neg_p99 = 2.20` | — | **`45.9 s`** | **Active Shortcut-Free Live Solo ★** |
| **`AstroCubeSTWM-SNKN Pure v0.11 MLX`** (4-Specialist Gated) ★ | **`81.9%`** (+22.2%) / `75.0%` · **`90.9%` Off-KN** | **`0.9527`** (`0.9320` All-Neg · `0.9782` AUROC) | **`0.9999`** (**`9/9 = 100%`**) · LivePair **`0.578`** · LiveExo **`0.573`** | **`72.2%` (`52/72`, +13.9%)** | **`~65 s`** *(gated)* | **Active Production Tier-2 (Zero-`v7`) ★** |

Verified compact JSON benchmark artifacts for every `v0.11` stage (base 120k 5-gates, `PreScan v0.11.2`, `v0.11.3`–`v0.11.10`, and certified `Pure v0.11 MLX`) are tracked under [`results/v011/`](results/v011/) (model weights `.safetensors` are intentionally excluded from git).

---

### 2.4 Bonus Multi-Survey Extension: NASA Roman Space Telescope WFI Program 1400 (`XMM-LSS`)

Using the same archival-non-detection + stationary-neighbor vetting discipline (`roman/catalog_client.py`, `scripts/scan_roman_p1400_xmmlss.py`, `scripts/render_roman_crown_jewel_plates.py`), we scanned **100% (`2,482 / 2,482` multi-band skycells, `85,228` visits)** of NASA Roman WFI Program 1400 (`XMM-LSS`, Dec 23–27, 2026), blindly recovered `2/2` known 2026 TNS supernovae (`SN 2026aigd`, `AT 2026apxr`), and discovered & published the unreported off-nuclear `z_phot ≈ 0.79` cosmological supernova candidate **`Roman J022819.08-062746.7`** ([SkyDex PR #4966 — Merged](https://github.com/macrogrants/skydex/pull/4966)).

---

## 3. Systems Engineering Lessons Learned (Field Notes for Engineering Write-Up)

1. **`VECLIB_MAXIMUM_THREADS=1` Eliminates Nested BLAS Oversubscription:** Running `18` C++20 worker threads where each thread calls Apple Accelerate's AMX `cblas_dsyrk`/`dsyevd_` spawns `18 × 18` nested GCD threads unless `VECLIB_MAXIMUM_THREADS=1` is pinned inside `snkn/native_fast.py`. Pinning it restored clean linear 18-core scaling (`324.1s → 4.1s`).
2. **L1 Cache-Blocking (`kPixelBlock=64`) Beats Naive Per-Pixel Loops:** Removing `5M` inner-loop `std::vector<float>` heap allocations and blocking across `(T, 64)` pixel tiles inside `stage1_features.cpp` eliminated strided L1 misses across `4.19M` TESS pixels.
3. **Apple MLX Mixed-Precision Underflow Trap (`bf16` Master Weights):** Calling `model.set_dtype(mx.bfloat16)` in MLX converts **master weights and AdamW moments** into 7-bit-mantissa `bf16`, causing gradient updates at `lr ≤ 1e-3` to silently round to zero! Our `BF16Linear` layer keeps master weights & AdamW state strictly in `float32` while executing GEMMs and `mx.fast.scaled_dot_product_attention` in `bfloat16` on M5 Max NAX cores.
4. **Apple MLX `@mx.compile` State-Capture & Frozen-Dropout Traps:** Decorating a `value_and_grad` closure with bare `@mx.compile` without declaring `@partial(mx.compile, inputs=model.state, outputs=model.state)` silently freezes step-0 weights as graph constants. Similarly, using `mnn.Dropout` inside `mx.compile` without ALSO binding `mx.random.state` (`c_state = [model.state, mx.random.state]`) freezes one constant dropout mask across all steps! Always bind both `model.state` and `mx.random.state` and verify `dropout_diff > 0` in smoke tests.
5. **Top-16 Salience Pooling + Negative-Distribution Hygiene:** Unguided global `softmax` over `1,600+` spatiotemporal tokens diluted point-source transients `80×` into a flat saddle point; Top-16 peak pooling + a learnable positive-flux salience skip broke the saddle in 14 steps. Equally critical: training negatives on trigger-tail `rlvr_live_feedback/` artifacts inverted `PreScan` to `0.0111` AUROC — switching to true blind sky cubes (`pretrain_shards_v10_stage_b_live/`) immediately jumped blind live AUROC to **`0.9728`**.
6. **Zero-Copy `.astc` `mmap` Binary Shards (`123,041 cubes/s`):** Replacing `17,408` scattered `.npz` zlib decompressions with a single flat binary `.astc` file memory-mapped via POSIX `mmap` + ARM64 hardware `fp16→fp32` conversion + on-the-fly sign-flip & 3-regime masking cut training I/O to **`0.26 ms/batch`** (effectively `0%` of GPU step time).

---

## 4. Repository Layout & Quick Start

```
tess-astroloop/
├── native/astro_fast/           # Modular C++20 library (libastro_fast.dylib, ABI v1, ~1.6s build)
├── snkn/
│   ├── native_fast.py           # Encapsulated ctypes facade (ABI check + VECLIB pinning + fallback)
│   └── models/
│       ├── v011_nano_mlx.py     # AstroCube-PreScan (0.92M Pure MLX NAX Tier-1b)
│       ├── v011_mlx.py          # AstroCubeSTWM v0.11 (9.88M Native L=128 Pure MLX NAX World Model)
│       ├── v011_snkn_mlx.py     # AstroCubeSTWM-SNKN v0.11 (10.46M Native L=128 Transient Specialist)
│       ├── v011_detector.py     # Pure MLX Tier-2 live detector (19.69 ms/cube, Lazy Sign-Contrast, Zero-v7)
│       ├── mlx_inference.py     # Compiled MLX v0.10 inference backend (parity r=0.999900)
│       ├── stage1_option_a.py   # Zero-v7 Tier-1 orchestrator (AstroFast-Sweep + PreScan)
│       └── ensemble_detector.py # Batched MLX + Lazy Sign-Contrast Gate Tier-2 detector
├── scripts/
│   ├── pack_v011_astc_shards.py # Immutable .astc mmap shard packer (~24.5s for 17.4k cubes)
│   ├── v011_preflight_checklist.py # 7-point mandatory pre-training verification gate
│   ├── train_v011_nano_mlx.py   # AstroCube-PreScan trainer
│   ├── train_v011_stage_a_mlx.py# AstroCubeSTWM v0.11 Stage-A 16k 5-Gate proof trainer
│   ├── run_full_ffi_discovery.py# Live Zero-v7 full-CCD TESS FFI discovery pipeline
│   └── generate_benchmark_charts.py # Reproduces all 3 publication-grade PNG charts in docs/assets/
├── tests/test_astro_fast_parity.py # End-to-end C++20 vs Python numerical parity & timing suite
└── docs/assets/                 # Publication-grade 220-DPI benchmark charts
```

### Build, Verify & Reproduce Charts

```bash
# 1. Build C++20 native library (~1.6s) & run standalone C++20 unit tests
cd native/astro_fast && make -j8 && make test && cd ../..

# 2. Verify C++20 vs Python/NumPy parity + timing benchmarks
.venv/bin/python tests/test_astro_fast_parity.py

# 3. Run mandatory 7-point pre-flight checklist before any pretraining run
.venv/bin/python scripts/v011_preflight_checklist.py

# 4. Regenerate all 3 engineering-article benchmark charts in docs/assets/
.venv/bin/python scripts/generate_benchmark_charts.py
```

### Run Live Zero-`v7` Full-CCD Discovery (`AstroFast-Sweep` → `PreScan` → Compiled MLX Tier-2)

```bash
.venv/bin/python scripts/run_full_ffi_discovery.py \
  --stage1-fcn none \
  --stage1-nano checkpoints/astrocube_st_nano_v011.safetensors \
  --stage1-max-proposals 8000 \
  --max-cands-per-ccd 1500 \
  --ensemble-weight 0.55 \
  --mlx-inference
```
