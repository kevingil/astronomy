#include "astro_fast.h"
#include "linalg_small.hpp"
#include "stats_simd.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void test_stats_and_linalg() {
    std::vector<double> v = {10.0, 2.0, 8.0, 4.0, 6.0};
    assert(std::abs(astro_fast::stats::median_inplace(v.data(), 5) - 6.0) < 1e-12);

    // Cholesky SPD solve
    double A[4] = {4.0, 1.0, 1.0, 3.0};
    double B[2] = {1.0, 2.0};
    assert(astro_fast::linalg::solve_spd(A, 2, B, 1));
    assert(std::abs(B[0] - 1.0 / 11.0) < 1e-9);
    assert(std::abs(B[1] - 7.0 / 11.0) < 1e-9);

    // SVD orthonormality
    std::vector<double> X(12 * 6);
    for (int r = 0; r < 12; ++r)
        for (int c = 0; c < 6; ++c)
            X[r * 6 + c] = std::sin(0.3 * r + 0.7 * c) + 0.2 * std::cos(r * c);
    std::vector<double> U;
    int K = astro_fast::linalg::top_k_left_singular_vectors(X.data(), 12, 6, 4, 1e-4, U);
    assert(K == 4);
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            double dot = 0.0;
            for (int r = 0; r < 12; ++r) dot += U[r * K + i] * U[r * K + j];
            assert(std::abs(dot - (i == j ? 1.0 : 0.0)) < 1e-7);
        }
    }
}

static void test_stage2_sign_equivariance() {
    const int T = 64, H = 17, W = 17;
    std::vector<double> tm(T);
    std::vector<float> fl(T * H * W, 100.0f), fe(T * H * W, 2.0f);
    std::vector<int32_t> q(T, 0);
    for (int t = 0; t < T; ++t) {
        tm[t] = 2000.0 + t * (27.0 / T);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float base = 100.0f + 50.0f * std::exp(-((x - 3) * (x - 3) + (y - 3) * (y - 3)) / 2.0f);
                float sn = (t > 25 && t < 45) ? 40.0f * std::exp(-((x - 8) * (x - 8) + (y - 8) * (y - 8)) / 1.5f) : 0.0f;
                float noise = 0.5f * std::sin(13.7f * t + 3.1f * x + 5.9f * y);
                fl[t * H * W + y * W + x] = base + sn + noise;
            }
        }
    }

    AstroStage2CubeIn in{};
    in.time = tm.data();
    in.flux = fl.data();
    in.flux_err = fe.data();
    in.quality = q.data();
    in.T_raw = T; in.H = H; in.W = W;
    in.tx = 8.0f; in.ty = 8.0f;
    in.camera = 2; in.has_ccd_xy = 1; in.ccd_col = 500.0f; in.ccd_row = 600.0f;
    in.apply_v5_cpm = 1; in.n_time_bins = 128; in.core_size = 9; in.token_features = 10;
    in.sector_span_days = 27.5f; in.clip_sigma_a = 25.0f; in.clip_sigma_b = 40.0f;

    std::vector<float> tap(128 * 89 * 10), tan(128 * 89 * 10);
    std::vector<float> tbp(128 * 81 * 3), tbn(128 * 81 * 3);
    std::vector<float> tbin(128), coords(89 * 2), mask(128);
    std::vector<uint8_t> is_out(89);

    AstroStage2CubeOut out{};
    out.tok_a_pos = tap.data(); out.tok_a_neg = tan.data();
    out.tok_b_pos = tbp.data(); out.tok_b_neg = tbn.data();
    out.times_bin = tbin.data(); out.coords = coords.data();
    out.is_outer = is_out.data(); out.mask = mask.data();

    int rc = astro_fast_stage2_extract_dual(&in, &out);
    assert(rc == 0 && out.ok == 1);
    for (int l = 0; l < 128; ++l) {
        for (int s = 0; s < 89; ++s) {
            const size_t base = (static_cast<size_t>(l) * 89 + s) * 10;
            assert(std::abs(tap[base + 0] + tan[base + 0]) < 1e-6f);
            for (int f = 1; f < 10; ++f) assert(tap[base + f] == tan[base + f]);
        }
    }
    assert(out.peak_flux_3x3_eps > 20.0f);
}

int main() {
    assert(astro_fast_abi_version() == ASTRO_FAST_ABI_VERSION);
    test_stats_and_linalg();
    test_stage2_sign_equivariance();
    std::printf("ALL NATIVE C++20 UNIT TESTS PASSED ✓\n");
    return 0;
}
