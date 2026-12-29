"""Encapsulated zero-copy Python facade for native C++20 libastro_fast.dylib.

Provides drop-in native accelerations with automatic Python fallback:
  - Stage-1 24-ch tile & full-CCD 18-core batch feature extractor
  - Stage-2 dual-sign (+1 & -1 in ONE shared pass!) cube prep + Stream A/B extractor & 18-core batch pool
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

from .config import CubeFeatureConfig
from .data.cube import CutoutCube

_ROOT = Path(__file__).resolve().parents[1]
_LIB_CANDIDATES = (
    _ROOT / "native" / "astro_fast" / "build" / "libastro_fast.dylib",
    _ROOT / "native" / "astro_fast" / "zig-out" / "lib" / "libastro_fast.dylib",
)
_EXPECTED_ABI = 1


class _AstroStage1Proposal(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("t_peak_idx", ctypes.c_int32),
        ("dur_d", ctypes.c_float),
        ("peak_snr", ctypes.c_float),
        ("ramp_snr", ctypes.c_float),
        ("score", ctypes.c_float),
        ("odd_even", ctypes.c_float),
        ("psf_vs_raw", ctypes.c_float),
        ("frac_amp", ctypes.c_float),
        ("st5_eps", ctypes.c_float),
    ]


class _AstroStage2CubeIn(ctypes.Structure):
    _fields_ = [
        ("time", ctypes.POINTER(ctypes.c_double)),
        ("flux", ctypes.POINTER(ctypes.c_float)),
        ("flux_err", ctypes.POINTER(ctypes.c_float)),
        ("quality", ctypes.POINTER(ctypes.c_int32)),
        ("T_raw", ctypes.c_int32),
        ("H", ctypes.c_int32),
        ("W", ctypes.c_int32),
        ("tx", ctypes.c_float),
        ("ty", ctypes.c_float),
        ("camera", ctypes.c_int32),
        ("has_ccd_xy", ctypes.c_int32),
        ("ccd_col", ctypes.c_float),
        ("ccd_row", ctypes.c_float),
        ("apply_v5_cpm", ctypes.c_int32),
        ("n_time_bins", ctypes.c_int32),
        ("core_size", ctypes.c_int32),
        ("token_features", ctypes.c_int32),
        ("sector_span_days", ctypes.c_float),
        ("clip_sigma_a", ctypes.c_float),
        ("clip_sigma_b", ctypes.c_float),
    ]


class _AstroStage2CubeOut(ctypes.Structure):
    _fields_ = [
        ("tok_a_pos", ctypes.POINTER(ctypes.c_float)),
        ("tok_a_neg", ctypes.POINTER(ctypes.c_float)),
        ("tok_b_pos", ctypes.POINTER(ctypes.c_float)),
        ("tok_b_neg", ctypes.POINTER(ctypes.c_float)),
        ("times_bin", ctypes.POINTER(ctypes.c_float)),
        ("coords", ctypes.POINTER(ctypes.c_float)),
        ("is_outer", ctypes.POINTER(ctypes.c_uint8)),
        ("mask", ctypes.POINTER(ctypes.c_float)),
        ("deshifted_3x3_lc", ctypes.POINTER(ctypes.c_float)),
        ("t0_btjd", ctypes.c_double),
        ("psf_sigma", ctypes.c_float),
        ("core_x0", ctypes.c_int32),
        ("core_y0", ctypes.c_int32),
        ("peak_flux_3x3_eps", ctypes.c_float),
        ("ok", ctypes.c_int32),
    ]


class _NativeAstroFast:
    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        if os.environ.get("ASTRO_DISABLE_NATIVE", "0") == "1":
            return
        # Prevent Apple Accelerate internal GCD thread pools from oversubscribing our C++20 worker pool
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        for cand in _LIB_CANDIDATES:
            if cand.exists():
                try:
                    lib = ctypes.CDLL(str(cand))
                    lib.astro_fast_abi_version.restype = ctypes.c_int32
                    if int(lib.astro_fast_abi_version()) != _EXPECTED_ABI:
                        continue
                    self._bind(lib)
                    self.lib = lib
                    break
                except OSError:
                    continue

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        f32_p = ctypes.POINTER(ctypes.c_float)
        f64_p = ctypes.POINTER(ctypes.c_double)
        i32_p = ctypes.POINTER(ctypes.c_int32)

        lib.astro_fast_stage1_features.argtypes = [
            f32_p, f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            f32_p, f32_p, i32_p, f32_p, f32_p,
        ]
        lib.astro_fast_stage1_features.restype = ctypes.c_int32

        lib.astro_fast_stage1_ccd_tiles_batch.argtypes = [
            f32_p, f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32_p, i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            f32_p, f32_p, i32_p, f32_p, f32_p,
        ]
        lib.astro_fast_stage1_ccd_tiles_batch.restype = ctypes.c_int32

        lib.astro_fast_stage2_extract_dual.argtypes = [
            ctypes.POINTER(_AstroStage2CubeIn),
            ctypes.POINTER(_AstroStage2CubeOut),
        ]
        lib.astro_fast_stage2_extract_dual.restype = ctypes.c_int32

        lib.astro_fast_stage2_batch_dual.argtypes = [
            ctypes.POINTER(_AstroStage2CubeIn),
            ctypes.POINTER(_AstroStage2CubeOut),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.astro_fast_stage2_batch_dual.restype = ctypes.c_int32

        if hasattr(lib, "astro_fast_stage1_proposals_ccd"):
            lib.astro_fast_stage1_proposals_ccd.argtypes = [
                f32_p, f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.POINTER(_AstroStage1Proposal), i32_p,
            ]
            lib.astro_fast_stage1_proposals_ccd.restype = ctypes.c_int32

        if hasattr(lib, "astro_fast_shard_open"):
            u8_p = ctypes.POINTER(ctypes.c_uint8)
            lib.astro_fast_shard_open.argtypes = [ctypes.c_char_p]
            lib.astro_fast_shard_open.restype = ctypes.c_void_p
            lib.astro_fast_shard_close.argtypes = [ctypes.c_void_p]
            lib.astro_fast_shard_close.restype = None
            lib.astro_fast_shard_count.argtypes = [ctypes.c_void_p]
            lib.astro_fast_shard_count.restype = ctypes.c_int32
            lib.astro_fast_shard_gather_batch.argtypes = [
                ctypes.c_void_p, i32_p, ctypes.c_int32, ctypes.c_uint64,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
                f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, u8_p, f32_p,
            ]
            lib.astro_fast_shard_gather_batch.restype = ctypes.c_int32


_NATIVE = _NativeAstroFast()


def is_native_available() -> bool:
    return _NATIVE.lib is not None


def extract_stage1_feature_maps_native(
    sub_flux: np.ndarray,
    t_good: np.ndarray,
    already_deshifted: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if _NATIVE.lib is None:
        raise RuntimeError("libastro_fast.dylib not available")
    fl = np.ascontiguousarray(sub_flux, dtype=np.float32)
    tg = np.ascontiguousarray(t_good, dtype=np.float64)
    T, H, W = fl.shape

    out_feat = np.empty((24, H, W), dtype=np.float32)
    out_bsnr = np.empty((H, W), dtype=np.float32)
    out_btidx = np.empty((H, W), dtype=np.int32)
    out_bdur = np.empty((H, W), dtype=np.float32)
    out_static = np.empty((H, W), dtype=np.float32)

    rc = _NATIVE.lib.astro_fast_stage1_features(
        fl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, H, W, 1 if already_deshifted else 0,
        out_feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_bsnr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_btidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_bdur.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_static.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"astro_fast_stage1_features failed with rc={rc}")
    return out_feat, out_bsnr, out_btidx, out_bdur, out_static


def extract_stage1_ccd_tiles_native(
    f_good: np.ndarray,
    t_good: np.ndarray,
    tasks: list[tuple[int, int]],
    tile_sz: int = 280,
    n_threads: int = 0,
) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run all 64 full-CCD Stage-1 tiles in a single GIL-free multi-threaded C++20 call."""
    if _NATIVE.lib is None:
        raise RuntimeError("libastro_fast.dylib not available")
    fl = np.ascontiguousarray(f_good, dtype=np.float32)
    tg = np.ascontiguousarray(t_good, dtype=np.float64)
    T, H_full, W_full = fl.shape
    n_tiles = len(tasks)
    y0s = np.ascontiguousarray([t[0] for t in tasks], dtype=np.int32)
    x0s = np.ascontiguousarray([t[1] for t in tasks], dtype=np.int32)

    feats_all = np.empty((n_tiles, 24, tile_sz, tile_sz), dtype=np.float32)
    bsnr_all = np.empty((n_tiles, tile_sz, tile_sz), dtype=np.float32)
    btidx_all = np.empty((n_tiles, tile_sz, tile_sz), dtype=np.int32)
    bdur_all = np.empty((n_tiles, tile_sz, tile_sz), dtype=np.float32)
    static_all = np.empty((n_tiles, tile_sz, tile_sz), dtype=np.float32)

    rc = _NATIVE.lib.astro_fast_stage1_ccd_tiles_batch(
        fl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, H_full, W_full,
        y0s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        x0s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_tiles, tile_sz, int(n_threads),
        feats_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bsnr_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        btidx_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bdur_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        static_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"astro_fast_stage1_ccd_tiles_batch failed with rc={rc}")
    return [
        (tasks[i][0], tasks[i][1], feats_all[i], bsnr_all[i], btidx_all[i], bdur_all[i], static_all[i])
        for i in range(n_tiles)
    ]


def generate_stage1_proposals_native(
    f_good: np.ndarray,
    t_good: np.ndarray,
    tile_sz: int = 280,
    stride: int = 256,
    margin: int = 12,
    max_proposals: int = 8000,
    n_threads: int = 16,
) -> list[dict[str, Any]]:
    """Option A Tier-1a: Guaranteed-recall C++20 full-CCD physics proposal generator (replaces legacy v7 U-Net!)."""
    if _NATIVE.lib is None or not hasattr(_NATIVE.lib, "astro_fast_stage1_proposals_ccd"):
        raise RuntimeError("libastro_fast proposal generator not available")
    fl = np.ascontiguousarray(f_good, dtype=np.float32)
    tg = np.ascontiguousarray(t_good, dtype=np.float64)
    T, H_full, W_full = fl.shape
    buf = (_AstroStage1Proposal * max_proposals)()
    out_cnt = ctypes.c_int32(0)
    rc = _NATIVE.lib.astro_fast_stage1_proposals_ccd(
        fl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, H_full, W_full, int(tile_sz), int(stride), int(margin), int(max_proposals), int(n_threads),
        buf, ctypes.byref(out_cnt),
    )
    if rc != 0:
        raise RuntimeError(f"astro_fast_stage1_proposals_ccd failed with rc={rc}")
    n_got = int(out_cnt.value)
    props: list[dict[str, Any]] = []
    for i in range(n_got):
        p = buf[i]
        ti = max(0, min(T - 1, int(p.t_peak_idx)))
        props.append(
            {
                "col": float(p.col),
                "row": float(p.row),
                "t_peak": round(float(tg[ti]), 4),
                "dur_d": float(p.dur_d),
                "s1_snr": round(float(p.peak_snr), 2),
                "s1_ramp_snr": round(float(p.ramp_snr), 2),
                "s1_rank": round(float(p.score), 3),
                "s1_odd_even": round(float(p.odd_even), 3),
                "s1_psf_vs_raw": round(float(p.psf_vs_raw), 3),
                "s1_frac_amp": round(float(p.frac_amp), 4),
                "st5_eps": round(float(p.st5_eps), 1),
            }
        )
    return props


def _pack_stage2_cube(
    cube: CutoutCube,
    cfg: CubeFeatureConfig,
    apply_v5_cpm: bool,
) -> tuple[_AstroStage2CubeIn, _AstroStage2CubeOut, dict[str, Any]]:
    t_arr = np.ascontiguousarray(cube.time, dtype=np.float64)
    f_arr = np.ascontiguousarray(cube.flux, dtype=np.float32)
    fe_arr = np.ascontiguousarray(cube.flux_err, dtype=np.float32)
    q_arr = np.ascontiguousarray(cube.quality, dtype=np.int32)
    T_raw, H, W = f_arr.shape

    L = cfg.n_time_bins
    cs = cfg.core_size
    S_core = cs * cs
    S = S_core + cfg.n_outer_tokens
    F = cfg.token_features

    tok_a_pos = np.empty((L, S, F), dtype=np.float32)
    tok_a_neg = np.empty((L, S, F), dtype=np.float32)
    tok_b_pos = np.empty((L, S_core, 3), dtype=np.float32)
    tok_b_neg = np.empty((L, S_core, 3), dtype=np.float32)
    times_bin = np.empty((L,), dtype=np.float32)
    coords = np.empty((S, 2), dtype=np.float32)
    is_outer = np.empty((S,), dtype=np.uint8)
    mask = np.empty((L,), dtype=np.float32)

    meta = cube.meta if isinstance(cube.meta, dict) else {}
    ccd_col = meta.get("ccd_col")
    ccd_row = meta.get("ccd_row")
    has_ccd = 1 if (ccd_col is not None and ccd_row is not None) else 0

    cin = _AstroStage2CubeIn(
        time=t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flux=f_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        flux_err=fe_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        quality=q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        T_raw=T_raw, H=H, W=W,
        tx=float(cube.target_xy[0]), ty=float(cube.target_xy[1]),
        camera=int(cube.camera),
        has_ccd_xy=has_ccd,
        ccd_col=float(ccd_col) if has_ccd else 0.0,
        ccd_row=float(ccd_row) if has_ccd else 0.0,
        apply_v5_cpm=1 if apply_v5_cpm else 0,
        n_time_bins=L, core_size=cs, token_features=F,
        sector_span_days=float(cfg.sector_span_days),
        clip_sigma_a=float(cfg.clip_sigma),
        clip_sigma_b=40.0,
    )
    cout = _AstroStage2CubeOut(
        tok_a_pos=tok_a_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tok_a_neg=tok_a_neg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tok_b_pos=tok_b_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tok_b_neg=tok_b_neg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        times_bin=times_bin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        coords=coords.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        is_outer=is_outer.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mask=mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        deshifted_3x3_lc=None,
        t0_btjd=0.0, psf_sigma=0.85, core_x0=0, core_y0=0, peak_flux_3x3_eps=0.0, ok=0,
    )
    # Keep references alive for the duration of the C call
    keep = {
        "_refs": (t_arr, f_arr, fe_arr, q_arr),
        "tok_a_pos": tok_a_pos,
        "tok_a_neg": tok_a_neg,
        "tok_b_pos": tok_b_pos,
        "tok_b_neg": tok_b_neg,
        "times": times_bin,
        "coords": coords,
        "is_outer": is_outer,
        "mask": mask,
    }
    return cin, cout, keep


def _finalize_stage2_out(cout: _AstroStage2CubeOut, keep: dict[str, Any]) -> dict[str, Any] | None:
    if cout.ok != 1:
        return None
    return {
        "tok_a_pos": keep["tok_a_pos"],
        "tok_a_neg": keep["tok_a_neg"],
        "tok_b_pos": keep["tok_b_pos"],
        "tok_b_neg": keep["tok_b_neg"],
        "times": keep["times"],
        "coords": keep["coords"],
        "is_outer": keep["is_outer"].astype(bool),
        "mask": keep["mask"],
        "t0_btjd": float(cout.t0_btjd),
        "psf_sigma": float(cout.psf_sigma),
        "core_origin_xy": (int(cout.core_x0), int(cout.core_y0)),
        "peak_flux_3x3_eps": float(cout.peak_flux_3x3_eps),
    }


def prepare_and_extract_dual_native(
    cube: CutoutCube,
    cfg: CubeFeatureConfig | None = None,
    apply_v5_cpm: bool = True,
) -> dict[str, Any] | None:
    """Single-pass native C++20 dual-sign (+1 and -1) Stage-2 extractor."""
    if _NATIVE.lib is None:
        raise RuntimeError("libastro_fast.dylib not available")
    cfg = cfg or CubeFeatureConfig(token_features=10)
    cin, cout, keep = _pack_stage2_cube(cube, cfg, apply_v5_cpm)
    _NATIVE.lib.astro_fast_stage2_extract_dual(ctypes.byref(cin), ctypes.byref(cout))
    return _finalize_stage2_out(cout, keep)


def prepare_and_extract_batch_dual_native(
    cubes: list[CutoutCube],
    cfg: CubeFeatureConfig | None = None,
    apply_v5_cpm: bool = True,
    n_threads: int = 0,
) -> list[dict[str, Any] | None]:
    """Multi-threaded GIL-free C++20 dual-sign batch extractor across all CPU cores."""
    if _NATIVE.lib is None:
        raise RuntimeError("libastro_fast.dylib not available")
    n = len(cubes)
    if n == 0:
        return []
    cfg = cfg or CubeFeatureConfig(token_features=10)
    in_arr = (_AstroStage2CubeIn * n)()
    out_arr = (_AstroStage2CubeOut * n)()
    keeps = []
    for i, c in enumerate(cubes):
        ci, co, kp = _pack_stage2_cube(c, cfg, apply_v5_cpm)
        in_arr[i] = ci
        out_arr[i] = co
        keeps.append(kp)
    _NATIVE.lib.astro_fast_stage2_batch_dual(in_arr, out_arr, n, int(n_threads))
    return [_finalize_stage2_out(out_arr[i], keeps[i]) for i in range(n)]


class NativeMmapShardReader:
    """Zero-copy POSIX mmap flat binary shard reader for v0.11.0 MLX L=128 training."""

    def __init__(self, shard_path: str | Path, L: int = 128, S: int = 89, S_core: int = 81):
        if _NATIVE.lib is None or not hasattr(_NATIVE.lib, "astro_fast_shard_open"):
            raise RuntimeError("libastro_fast shard loader not available")
        self._lib = _NATIVE.lib
        self._handle = self._lib.astro_fast_shard_open(str(shard_path).encode("utf-8"))
        if not self._handle:
            raise OSError(f"Failed to open native shard: {shard_path}")
        self.n_cubes = int(self._lib.astro_fast_shard_count(self._handle))
        self.L = int(L)
        self.S = int(S)
        self.S_core = int(S_core)

    def gather_batch(
        self,
        indices: np.ndarray,
        seed: int = 42,
        p_sign_flip: float = 0.5,
        p_full_core_mask: float = 0.30,
        p_block_mask: float = 0.35,
        n_threads: int = 8,
    ) -> dict[str, np.ndarray]:
        idx = np.ascontiguousarray(indices, dtype=np.int32)
        B = len(idx)
        tok_a = np.empty((B, self.L, self.S, 10), dtype=np.float32)
        tok_b = np.empty((B, self.L, self.S_core, 3), dtype=np.float32)
        tok_c = np.empty((B, self.L, self.S_core, 3), dtype=np.float32)
        gaia_p = np.empty((B, self.S_core, 2), dtype=np.float32)
        times = np.empty((B, self.L), dtype=np.float32)
        coords = np.empty((B, self.S, 2), dtype=np.float32)
        valid = np.empty((B, self.L), dtype=np.float32)
        is_outer = np.empty((B, self.S), dtype=np.uint8)
        pred_mask = np.empty((B, self.L, self.S), dtype=np.float32)

        rc = self._lib.astro_fast_shard_gather_batch(
            self._handle,
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B, ctypes.c_uint64(seed),
            float(p_sign_flip), float(p_full_core_mask), float(p_block_mask), int(n_threads),
            tok_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tok_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tok_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gaia_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            times.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            coords.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            valid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            is_outer.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pred_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"astro_fast_shard_gather_batch failed with rc={rc}")
        return {
            "tok_a": tok_a, "tok_b": tok_b, "tok_c": tok_c, "gaia_p": gaia_p,
            "times": times, "coords": coords, "valid": valid,
            "is_outer": is_outer.astype(bool), "pred_mask": pred_mask,
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.astro_fast_shard_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
