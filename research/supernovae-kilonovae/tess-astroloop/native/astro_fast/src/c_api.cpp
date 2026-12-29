#include "astro_fast.h"

namespace astro_fast::stage1 {
int32_t extract_features_tile(
    const float* flux_thw,
    const double* t_good,
    int32_t T0,
    int32_t H,
    int32_t W,
    int32_t already_deshifted,
    float* out_feat,
    float* out_best_snr,
    int32_t* out_best_tidx,
    float* out_best_dur,
    float* out_static_img
);
int32_t extract_ccd_tiles_batch(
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
    float* out_feats_all,
    float* out_best_snr_all,
    int32_t* out_best_tidx_all,
    float* out_best_dur_all,
    float* out_static_all
);
}  // namespace astro_fast::stage1

namespace astro_fast::stage2 {
int32_t extract_cube_dual(const AstroStage2CubeIn* in, AstroStage2CubeOut* out);
int32_t extract_batch_dual(
    const AstroStage2CubeIn* inputs,
    AstroStage2CubeOut* outputs,
    int32_t n_cubes,
    int32_t n_threads
);
}  // namespace astro_fast::stage2

namespace astro_fast::proposals {
int32_t generate_ccd_proposals(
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
}  // namespace astro_fast::proposals

namespace astro_fast::shard {
void* open_shard(const char* path);
void close_shard(void* handle);
int32_t shard_count(const void* handle);
int32_t gather_batch(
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
}  // namespace astro_fast::shard

extern "C" {

int32_t astro_fast_abi_version(void) {
    return ASTRO_FAST_ABI_VERSION;
}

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
) {
    return astro_fast::stage1::extract_features_tile(
        flux_thw, t_good, T, H, W, already_deshifted,
        out_feat, out_best_snr, out_best_tidx, out_best_dur, out_static_img
    );
}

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
    float* out_feats_all,
    float* out_best_snr_all,
    int32_t* out_best_tidx_all,
    float* out_best_dur_all,
    float* out_static_all
) {
    return astro_fast::stage1::extract_ccd_tiles_batch(
        ccd_flux_thw, t_good, T, H_full, W_full, tile_y0, tile_x0,
        n_tiles, tile_sz, n_threads,
        out_feats_all, out_best_snr_all, out_best_tidx_all, out_best_dur_all, out_static_all
    );
}

int32_t astro_fast_stage2_extract_dual(
    const AstroStage2CubeIn* in,
    AstroStage2CubeOut* out
) {
    return astro_fast::stage2::extract_cube_dual(in, out);
}

int32_t astro_fast_stage2_batch_dual(
    const AstroStage2CubeIn* inputs,
    AstroStage2CubeOut* outputs,
    int32_t n_cubes,
    int32_t n_threads
) {
    return astro_fast::stage2::extract_batch_dual(inputs, outputs, n_cubes, n_threads);
}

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
) {
    return astro_fast::proposals::generate_ccd_proposals(
        ccd_flux_thw, t_good, T, H_full, W_full, tile_sz, stride, margin,
        max_proposals, n_threads, out_props, out_count
    );
}

void* astro_fast_shard_open(const char* path) {
    return astro_fast::shard::open_shard(path);
}

void astro_fast_shard_close(void* handle) {
    astro_fast::shard::close_shard(handle);
}

int32_t astro_fast_shard_count(const void* handle) {
    return astro_fast::shard::shard_count(handle);
}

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
) {
    return astro_fast::shard::gather_batch(
        handle, indices, B, seed, p_sign_flip, p_full_core_mask, p_block_mask, n_threads,
        out_tok_a, out_tok_b, out_tok_c, out_gaia, out_times, out_coords, out_valid, out_outer, out_pred_mask
    );
}

}  // extern "C"
