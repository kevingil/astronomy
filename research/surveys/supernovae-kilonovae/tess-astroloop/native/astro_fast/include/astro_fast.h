#ifndef ASTRO_FAST_H
#define ASTRO_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASTRO_FAST_ABI_VERSION 1
#define ASTRO_FAST_STAGE1_CHANNELS 24

/* Returns ASTRO_FAST_ABI_VERSION for runtime ABI validation. */
int32_t astro_fast_abi_version(void);

/* Stage-1 24-channel Dual-Stream tile feature extractor (exact match to stage1_fcn.py).
 *
 * Inputs:
 *   flux_thw:   (T, H, W) float32 contiguous row-major tile flux
 *   t_good:     (T,) float64 timestamps (BTJD)
 *   T, H, W:    dimensions (T >= 8, H >= 7, W >= 7)
 *   already_deshifted: 0 = full sky/deshift/6-SVD cleaning, 1 = pre-cleaned input
 *
 * Outputs (caller-allocated contiguous buffers):
 *   out_feat:       (24, H, W) float32
 *   out_best_snr:   (H, W) float32
 *   out_best_tidx:  (H, W) int32 (index into original t_good)
 *   out_best_dur:   (H, W) float32
 *   out_static_img: (H, W) float32
 *
 * Returns 0 on success, non-zero error code on invalid input.
 */
int32_t astro_fast_stage1_features(
    const float* flux_thw,
    const double* t_good,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t already_deshifted,
    float* out_feat,
    float* out_best_snr,
    int32_t* out_best_tidx,
    float* out_best_dur,
    float* out_static_img
);

/* Multi-threaded Stage-1 tile batch extractor over a full (T, H_full, W_full) CCD!
 * Extracts N tiles at (y0[i], x0[i]) of size (tile_sz x tile_sz) across n_threads CPU cores.
 */
int32_t astro_fast_stage1_ccd_tiles_batch(
    const float* ccd_flux_thw,
    const double* t_good,
    int32_t T,
    int32_t H_full,
    int32_t W_full,
    const int32_t* tile_y0,
    const int32_t* tile_x0,
    int32_t n_tiles,
    int32_t tile_sz,
    int32_t n_threads,
    float* out_feats_all,       /* (n_tiles, 24, tile_sz, tile_sz) */
    float* out_best_snr_all,    /* (n_tiles, tile_sz, tile_sz) */
    int32_t* out_best_tidx_all, /* (n_tiles, tile_sz, tile_sz) */
    float* out_best_dur_all,    /* (n_tiles, tile_sz, tile_sz) */
    float* out_static_all       /* (n_tiles, tile_sz, tile_sz) */
);

/* Stage-2 Dual-Sign (+1 AND -1 in ONE single pass!) Fused Cube Preprocessor & Feature Extractor.
 *
 * Performs exact cadence binning (<=30m), sky saturation drop, planar sky subtraction,
 * 2nd-order Taylor deshift, 8-PC quiet-pixel SVD CPM, 2nd deshift pass, and extracts:
 *   - Stream A spatiotemporal tokens (L=128, S=89, F=10) for BOTH sign=+1 and sign=-1
 *   - Stream B un-CPM diff-noise-normalized 9x9 core (L=128, 81, 3) for BOTH sign=+1 and sign=-1
 *   - Metadata: times(128), coords(89,2), is_outer(89), mask(128), core_origin_xy(2), t0_btjd, psf_sigma, peak_flux_3x3
 *
 * Returns 0 on success, 1 if cube has insufficient valid frames/bins, <0 on error.
 */
typedef struct {
    const double* time;        /* (T_raw,) BTJD */
    const float* flux;         /* (T_raw, H, W) e-/s */
    const float* flux_err;     /* (T_raw, H, W) e-/s */
    const int32_t* quality;    /* (T_raw,) TESS quality bitmask */
    int32_t T_raw;
    int32_t H;
    int32_t W;
    float tx;
    float ty;
    int32_t camera;
    int32_t has_ccd_xy;
    float ccd_col;
    float ccd_row;
    int32_t apply_v5_cpm;      /* 1 = full quiet-CPM + deshift */
    int32_t n_time_bins;       /* 128 */
    int32_t core_size;         /* 9 */
    int32_t token_features;    /* 10 */
    float sector_span_days;    /* 27.5 */
    float clip_sigma_a;        /* 25.0 */
    float clip_sigma_b;        /* 40.0 */
} AstroStage2CubeIn;

typedef struct {
    float* tok_a_pos;          /* (L, 89, 10) */
    float* tok_a_neg;          /* (L, 89, 10) */
    float* tok_b_pos;          /* (L, 81, 3) */
    float* tok_b_neg;          /* (L, 81, 3) */
    float* times_bin;          /* (L,) */
    float* coords;             /* (89, 2) */
    uint8_t* is_outer;         /* (89,) */
    float* mask;               /* (L,) */
    float* deshifted_3x3_lc;   /* optional (L,) or NULL; here we fill scalar peak_flux_3x3 */
    double t0_btjd;
    float psf_sigma;
    int32_t core_x0;
    int32_t core_y0;
    float peak_flux_3x3_eps;   /* p95 - p15 of 3x3 deshifted aperture at target (tx, ty) */
    int32_t ok;                /* 1 if valid, 0 if rejected */
} AstroStage2CubeOut;

int32_t astro_fast_stage2_extract_dual(
    const AstroStage2CubeIn* in,
    AstroStage2CubeOut* out
);

/* Multi-threaded Stage-2 batch dual-sign extractor across n_threads CPU cores! */
int32_t astro_fast_stage2_batch_dual(
    const AstroStage2CubeIn* inputs,
    AstroStage2CubeOut* outputs,
    int32_t n_cubes,
    int32_t n_threads
);

/* Option A Tier-1a: Guaranteed-Recall C++20 Full-CCD Physics Proposal Generator (replaces legacy v7 U-Net!). */
typedef struct {
    float col;
    float row;
    int32_t t_peak_idx;
    float dur_d;
    float peak_snr;
    float ramp_snr;
    float score;
    float odd_even;
    float psf_vs_raw;
    float frac_amp;
    float st5_eps;
} AstroStage1Proposal;

int32_t astro_fast_stage1_proposals_ccd(
    const float* ccd_flux_thw,
    const double* t_good,
    int32_t T,
    int32_t H_full,
    int32_t W_full,
    int32_t tile_sz,
    int32_t stride,
    int32_t margin,
    int32_t max_proposals,
    int32_t n_threads,
    AstroStage1Proposal* out_props,
    int32_t* out_count
);

/* Zero-copy mmap flat binary shard loader for v0.11.0 MLX L=128 training (fp16 -> fp32 + on-the-fly masking). */
void* astro_fast_shard_open(const char* path);
void astro_fast_shard_close(void* handle);
int32_t astro_fast_shard_count(const void* handle);
int32_t astro_fast_shard_gather_batch(
    const void* handle,
    const int32_t* indices,
    int32_t B,
    uint64_t seed,
    float p_sign_flip,
    float p_full_core_mask,
    float p_block_mask,
    int32_t n_threads,
    float* out_tok_a,
    float* out_tok_b,
    float* out_tok_c,
    float* out_gaia,
    float* out_times,
    float* out_coords,
    float* out_valid,
    uint8_t* out_outer,
    float* out_pred_mask
);

#ifdef __cplusplus
}
#endif

#endif /* ASTRO_FAST_H */
