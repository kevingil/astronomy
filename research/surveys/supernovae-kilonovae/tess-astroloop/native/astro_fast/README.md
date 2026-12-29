# `astro_fast` — Modular C++20 Native Astronomy Acceleration Library

High-throughput, zero-GIL native C++20 library for Apple Silicon (`ARM64 NEON` + `Apple Accelerate` AMX BLAS/LAPACK) powering `AstroCubeST` live TESS FFI discovery and dataset preprocessing.

## Architecture & Encapsulation

```
native/astro_fast/
├── include/astro_fast.h       # Versioned extern "C" ABI (ASTRO_FAST_ABI_VERSION = 1)
├── src/
│   ├── stats_simd.hpp         # O(N) QuickSelect quantiles, median/MAD, NEON 3×3 ePSF conv, 2D grad
│   ├── linalg_small.hpp       # Cholesky SPD solver + Apple Accelerate AMX top-k exact SVD
│   ├── stage1_features.cpp    # L1-cache-blocked 24-ch Stage-1 feature extractor + 18-core CCD batch pool
│   ├── stage1_proposals.cpp   # Option A Tier-1a guaranteed-recall C++20 physics + slow-ramp proposal generator
│   ├── stage2_cube.cpp        # Fused dual-sign (+1 & -1 in 1 pass) Stage-2 DIA + CPM + Stream A/B
│   ├── shard_loader.cpp       # Zero-copy POSIX mmap .astc binary shard loader (123k cubes/s + v0.11 masking)
│   └── c_api.cpp              # Thin extern "C" boundary delegating to C++20 modules
├── tests/test_native_unit.cpp # Standalone C++20 unit test suite
└── Makefile                   # ~1.6s incremental build via Apple clang++ 21 (-std=c++20 -O3 -mcpu=native)
```

Python callers interact strictly through the encapsulated facade [`snkn/native_fast.py`](../../snkn/native_fast.py), which checks `astro_fast_abi_version()` at load time and falls back cleanly to Python/NumPy when `libastro_fast.dylib` is absent or `ASTRO_DISABLE_NATIVE=1`.

## Build & Verify

```bash
cd native/astro_fast
make -j8          # Builds build/libastro_fast.dylib (~1.6s)
make test         # Builds and runs C++20 unit tests
make debug        # Debug build with -O1 -g -fsanitize=address,undefined

cd ../..
.venv/bin/python tests/test_astro_fast_parity.py
```

## Compiler Note (macOS 26 / Darwin 25.6)

Apple `clang++ 21` (`-std=c++20 -O3 -mcpu=native -framework Accelerate`) is used as the primary compiler because Zig `0.14.1`'s bundled `libc++` headers conflict with Xcode 26 SDK `<cmath>` and Darwin 25.6 linker symbols. `clang++` produces native M5 Max ARM64 NEON + AMX codegen in `~1.6s` with zero warnings.

## Verified Benchmarks (Apple M5 Max, 18 CPU Cores)

![Python/NumPy/MPS vs Native C++20 + Apple MLX Pipeline Speedups](../../docs/assets/bench_cpp20_vs_python_pipeline.png)

| Kernel / Module | Python / NumPy | `libastro_fast.dylib` (C++20) | Speedup | Verified Parity |
| :--- | :---: | :---: | :---: | :--- |
| `stage2_cube.cpp` (2,500 dual-sign DIA + 8-PC CPM cubes) | `324.1 s` | **`4.1 s`** | **`79.0×`** | Stream A `r=0.999510` · Stream B `r=1.000000` |
| `shard_loader.cpp` (17,408 cubes → `.astc` POSIX `mmap`) | `~2,700 s` | **`24.5 s`** (`0.26 ms/batch`) | **`~110×`** | `MaxErr = 0.000000` (`123,041 cubes/s`) |
| `stage1_proposals.cpp` (`AstroFast-Sweep`, 4.19M px × 120 ep) | `25.0 s` | **`5.9 s`** | **`4.2×`** | `feat_corr = 1.000000` · `snr_corr = 1.000000` |

See the main [AstroCubeSTWM README](../../README.md) for the full M5 Max Apple MLX Neural Accelerator (NAX) micro-benchmarks, disproved myths, and live supernova recall verification charts.
