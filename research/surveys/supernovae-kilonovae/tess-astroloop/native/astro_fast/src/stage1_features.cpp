#include "astro_fast.h"
#include "linalg_small.hpp"
#include "stats_simd.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace astro_fast::stage1 {

using namespace astro_fast::stats;
using namespace astro_fast::linalg;

namespace {

/* Bilinear upsampling matching scipy.ndimage.zoom(..., order=1) edge-aligned coordinates. */
void bilinear_zoom_frame(
    const float* coarse,
    int bh,
    int bw,
    int H,
    int W,
    float* out_hw
) {
    const float sy = (H > 1 && bh > 1) ? static_cast<float>(bh - 1) / static_cast<float>(H - 1) : 0.0f;
    const float sx = (W > 1 && bw > 1) ? static_cast<float>(bw - 1) / static_cast<float>(W - 1) : 0.0f;
    for (int y = 0; y < H; ++y) {
        const float fy = y * sy;
        const int y0 = std::min(static_cast<int>(fy), bh - 1);
        const int y1 = std::min(y0 + 1, bh - 1);
        const float wy = fy - static_cast<float>(y0);
        const float* r0 = coarse + y0 * bw;
        const float* r1 = coarse + y1 * bw;
        float* dst = out_hw + y * W;
        for (int x = 0; x < W; ++x) {
            const float fx = x * sx;
            const int x0 = std::min(static_cast<int>(fx), bw - 1);
            const int x1 = std::min(x0 + 1, bw - 1);
            const float wx = fx - static_cast<float>(x0);
            const float top = r0[x0] + wx * (r0[x1] - r0[x0]);
            const float bot = r1[x0] + wx * (r1[x1] - r1[x0]);
            dst[x] = top + wy * (bot - top);
        }
    }
}

/* Gather B consecutive pixels [p0, p0+B) across all T frames into contiguous L1-resident (B x T) block.
 * Turns 313 KB strided reads (L1/L2/TLB misses) into sequential 256-byte cache-line streams!
 */
constexpr int kPixelBlock = 64;

inline void gather_pixel_block(
    const float* cube,
    int T,
    int HW,
    int p0,
    int B,
    float* dst_bt  // (B, T)
) {
    for (int t = 0; t < T; ++t) {
        const float* row = cube + static_cast<size_t>(t) * HW + p0;
        for (int b = 0; b < B; ++b) {
            dst_bt[b * T + t] = row[b];
        }
    }
}

struct PixelCubeStats {
    std::vector<float> med;
    std::vector<float> q15;
    std::vector<float> q85;
    std::vector<float> p97;
};

/* Fused L1-cache-blocked first-difference noise map + temporal quantiles (q15, med, q85, opt p97).
 * Single contiguous pass over (T, HW) cube with zero inner-loop allocations!
 */
void compute_cube_noise_and_quantiles(
    const float* cube,
    int T,
    int HW,
    float noise_floor,
    bool need_p97,
    float* out_noise,
    PixelCubeStats& st
) {
    st.med.resize(HW);
    st.q15.resize(HW);
    st.q85.resize(HW);
    if (need_p97) st.p97.resize(HW);

    const int Tm1 = std::max(T - 1, 1);
    const float diff_scale = 1.4826f / std::sqrt(2.0f);
    std::vector<float> blk(static_cast<size_t>(kPixelBlock) * T);
    std::vector<float> diff_buf(Tm1);
    std::vector<float> scratch(Tm1);

    for (int p0 = 0; p0 < HW; p0 += kPixelBlock) {
        const int B = std::min(kPixelBlock, HW - p0);
        gather_pixel_block(cube, T, HW, p0, B, blk.data());

        for (int b = 0; b < B; ++b) {
            const int p = p0 + b;
            float* col = blk.data() + static_cast<size_t>(b) * T;

            if (T < 2) {
                out_noise[p] = noise_floor;
            } else {
                for (int t = 0; t < T - 1; ++t) diff_buf[t] = col[t + 1] - col[t];
                float med_d = 0.0f, mad_d = 0.0f;
                median_and_mad_f32(diff_buf.data(), T - 1, scratch.data(), med_d, mad_d);
                out_noise[p] = std::max((mad_d / 1.4826f) * diff_scale, noise_floor);
            }

            std::sort(col, col + T);
            auto q_at = [&](float q_pct) -> float {
                const float pos = (q_pct * 0.01f) * static_cast<float>(T - 1);
                const int lo = static_cast<int>(std::floor(pos));
                const int hi = std::min(lo + 1, T - 1);
                return col[lo] + (pos - static_cast<float>(lo)) * (col[hi] - col[lo]);
            };
            st.q15[p] = q_at(15.0f);
            st.med[p] = q_at(50.0f);
            st.q85[p] = q_at(85.0f);
            if (need_p97) st.p97[p] = q_at(97.0f);
        }
    }
}

void boxcar_max_cube(
    const float* cube,
    const float* base_hw,
    float sign,
    int T,
    int HW,
    int w_n,
    const float* noise_hw,
    const std::vector<uint8_t>& bad_win,
    bool mask_bad,
    float* out_snr,
    int32_t* out_tidx  // optional
) {
    const float inv_w = 1.0f / static_cast<float>(w_n);
    const float sqrt_eff = std::sqrt(std::min(static_cast<float>(w_n), 8.0f));
    const int n_win = T - w_n + 1;
    const int half_w = w_n / 2;

    std::vector<float> best_val(HW, -1e9f);
    std::vector<int32_t> best_ti(HW, half_w);
    std::vector<float> win_sum(HW, 0.0f);

    // Initialize first window [0, w_n)
    for (int t = 0; t < w_n; ++t) {
        const float* row = cube + static_cast<size_t>(t) * HW;
        for (int p = 0; p < HW; ++p) win_sum[p] += row[p];
    }

    for (int i = 0; i < n_win; ++i) {
        if (!mask_bad || !bad_win[i]) {
            const int ti = i + half_w;
            for (int p = 0; p < HW; ++p) {
                const float mean_v = sign * (win_sum[p] * inv_w - base_hw[p]);
                if (mean_v > best_val[p]) {
                    best_val[p] = mean_v;
                    best_ti[p] = ti;
                }
            }
        }
        if (i + 1 < n_win) {
            const float* r_sub = cube + static_cast<size_t>(i) * HW;
            const float* r_add = cube + static_cast<size_t>(i + w_n) * HW;
            int p = 0;
#if ASTRO_HAS_NEON
            for (; p + 4 <= HW; p += 4) {
                float32x4_t vs = vld1q_f32(win_sum.data() + p);
                float32x4_t va = vld1q_f32(r_add + p);
                float32x4_t vr = vld1q_f32(r_sub + p);
                vst1q_f32(win_sum.data() + p, vaddq_f32(vsubq_f32(vs, vr), va));
            }
#endif
            for (; p < HW; ++p) win_sum[p] += r_add[p] - r_sub[p];
        }
    }

    for (int p = 0; p < HW; ++p) {
        out_snr[p] = best_val[p] * sqrt_eff / noise_hw[p];
        if (out_tidx) out_tidx[p] = best_ti[p];
    }
}

}  // namespace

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
) {
    if (!flux_thw || !t_good || !out_feat || !out_best_snr || !out_best_tidx || !out_best_dur || !out_static_img) {
        return -1;
    }
    if (T0 < 6 || H < 7 || W < 7) return -2;

    const int HW = H * W;
    std::vector<float> fl(static_cast<size_t>(T0) * HW);
    for (size_t i = 0; i < fl.size(); ++i) {
        const float v = flux_thw[i];
        fl[i] = std::isfinite(v) ? v : 0.0f;
    }

    std::vector<int32_t> t_orig_idx(T0);
    std::vector<double> t_cur(T0);
    for (int t = 0; t < T0; ++t) {
        t_orig_idx[t] = t;
        t_cur[t] = t_good[t];
    }

    int T = T0;
    std::vector<float> des_a;
    std::vector<float> des_b;
    std::vector<float> tile_sky_ts;
    std::vector<float> static_img(HW, 0.0f);

    if (!already_deshifted) {
        std::vector<float> fsub;
        if (H >= 48 && W >= 48) {
            const int bh = H / 16;
            const int bw = W / 16;
            const int n_blk = bh * bw;
            std::vector<float> coarse(static_cast<size_t>(T0) * n_blk);
            std::vector<float> sky_pf(T0);
            std::vector<float> blk_buf(256);
            std::vector<float> c_buf(n_blk);

            for (int t = 0; t < T0; ++t) {
                const float* fr = fl.data() + static_cast<size_t>(t) * HW;
                for (int by = 0; by < bh; ++by) {
                    for (int bx = 0; bx < bw; ++bx) {
                        int idx = 0;
                        for (int dy = 0; dy < 16; ++dy) {
                            const float* r = fr + (by * 16 + dy) * W + bx * 16;
                            for (int dx = 0; dx < 16; ++dx) blk_buf[idx++] = r[dx];
                        }
                        const float m = median_inplace_f32(blk_buf.data(), 256);
                        coarse[static_cast<size_t>(t) * n_blk + by * bw + bx] = m;
                        c_buf[by * bw + bx] = m;
                    }
                }
                sky_pf[t] = median_inplace_f32(c_buf.data(), n_blk);
            }

            float sky_med = 0.0f, sky_mad = 0.0f;
            std::vector<float> sc_sky(T0);
            median_and_mad_f32(sky_pf.data(), T0, sc_sky.data(), sky_med, sky_mad);
            sky_mad += 1e-3f;
            const float sky_lim = std::max(10.0f * sky_mad, 400.0f);

            std::vector<int> keep_t;
            keep_t.reserve(T0);
            for (int t = 0; t < T0; ++t) {
                if (std::abs(sky_pf[t] - sky_med) < sky_lim) keep_t.push_back(t);
            }
            if (static_cast<int>(keep_t.size()) < 24) {
                keep_t.resize(T0);
                for (int t = 0; t < T0; ++t) keep_t[t] = t;
            }

            T = static_cast<int>(keep_t.size());
            std::vector<double> t_new(T);
            std::vector<int32_t> idx_new(T);
            tile_sky_ts.resize(T);
            fsub.resize(static_cast<size_t>(T) * HW);
            std::vector<float> bg_fr(HW);

            for (int ti = 0; ti < T; ++ti) {
                const int src_t = keep_t[ti];
                t_new[ti] = t_cur[src_t];
                idx_new[ti] = t_orig_idx[src_t];
                tile_sky_ts[ti] = sky_pf[src_t];
                bilinear_zoom_frame(coarse.data() + static_cast<size_t>(src_t) * n_blk, bh, bw, H, W, bg_fr.data());
                const float* fr = fl.data() + static_cast<size_t>(src_t) * HW;
                float* dst = fsub.data() + static_cast<size_t>(ti) * HW;
                for (int p = 0; p < HW; ++p) dst[p] = fr[p] - bg_fr[p];
            }
            t_cur.swap(t_new);
            t_orig_idx.swap(idx_new);
        } else {
            // Small cutout path (e.g. 17x17 crops)
            const double cy0 = H * 0.5;
            const double cx0 = W * 0.5;
            const double r_min = std::max(3.5, std::min(H, W) * 0.25);
            std::vector<int> outer_idx;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    if (std::hypot(x - cx0, y - cy0) >= r_min) outer_idx.push_back(y * W + x);
                }
            }
            if (static_cast<int>(outer_idx.size()) < 16) {
                outer_idx.resize(HW);
                for (int p = 0; p < HW; ++p) outer_idx[p] = p;
            }
            std::vector<float> st_raw(HW);
            std::vector<float> col(T0);
            for (int p = 0; p < HW; ++p) {
                for (int t = 0; t < T0; ++t) col[t] = fl[static_cast<size_t>(t) * HW + p];
                st_raw[p] = median_inplace_f32(col.data(), T0);
            }
            std::vector<float> out_vals(outer_idx.size());
            for (size_t i = 0; i < outer_idx.size(); ++i) out_vals[i] = st_raw[outer_idx[i]];
            const float p55 = percentile_inplace_f32(out_vals.data(), static_cast<int>(out_vals.size()), 55.0f);
            std::vector<int> sky_idx;
            for (int p : outer_idx) {
                if (st_raw[p] <= p55) sky_idx.push_back(p);
            }
            if (static_cast<int>(sky_idx.size()) < 8) sky_idx = outer_idx;

            std::vector<float> sky_pf(T0);
            std::vector<float> sk_buf(sky_idx.size());
            for (int t = 0; t < T0; ++t) {
                const float* fr = fl.data() + static_cast<size_t>(t) * HW;
                for (size_t i = 0; i < sky_idx.size(); ++i) sk_buf[i] = fr[sky_idx[i]];
                sky_pf[t] = median_inplace_f32(sk_buf.data(), static_cast<int>(sky_idx.size()));
            }
            float sky_med = 0.0f, sky_mad = 0.0f;
            std::vector<float> sc_sky(T0);
            median_and_mad_f32(sky_pf.data(), T0, sc_sky.data(), sky_med, sky_mad);
            sky_mad += 1e-3f;
            const float sky_lim = std::max(10.0f * sky_mad, 400.0f);

            std::vector<int> keep_t;
            for (int t = 0; t < T0; ++t) {
                if (std::abs(sky_pf[t] - sky_med) < sky_lim) keep_t.push_back(t);
            }
            if (static_cast<int>(keep_t.size()) < 24) {
                keep_t.resize(T0);
                for (int t = 0; t < T0; ++t) keep_t[t] = t;
            }
            T = static_cast<int>(keep_t.size());

            // 3x3 normal equations for planar sky fit on sky_idx
            const double inv_hx = 1.0 / std::max(W * 0.5, 1.0);
            const double inv_hy = 1.0 / std::max(H * 0.5, 1.0);
            const int Ns = static_cast<int>(sky_idx.size());
            double AtA[9] = {0};
            std::vector<double> At(3 * Ns);
            for (int i = 0; i < Ns; ++i) {
                const int y = sky_idx[i] / W;
                const int x = sky_idx[i] % W;
                const double a0 = 1.0;
                const double a1 = (x - cx0) * inv_hx;
                const double a2 = (y - cy0) * inv_hy;
                At[0 * Ns + i] = a0;
                At[1 * Ns + i] = a1;
                At[2 * Ns + i] = a2;
                const double v[3] = {a0, a1, a2};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) AtA[r * 3 + c] += v[r] * v[c];
            }
            AtA[0] += 1e-9; AtA[4] += 1e-9; AtA[8] += 1e-9;
            std::vector<double> pinv_A = At;  // (3, Ns)
            solve_spd(AtA, 3, pinv_A.data(), Ns);

            std::vector<double> t_new(T);
            std::vector<int32_t> idx_new(T);
            tile_sky_ts.resize(T);
            fsub.resize(static_cast<size_t>(T) * HW);
            for (int ti = 0; ti < T; ++ti) {
                const int src_t = keep_t[ti];
                t_new[ti] = t_cur[src_t];
                idx_new[ti] = t_orig_idx[src_t];
                tile_sky_ts[ti] = sky_pf[src_t];
                const float* fr = fl.data() + static_cast<size_t>(src_t) * HW;
                double c0 = 0.0, c1 = 0.0, c2 = 0.0;
                for (int i = 0; i < Ns; ++i) {
                    const double fv = fr[sky_idx[i]];
                    c0 += pinv_A[0 * Ns + i] * fv;
                    c1 += pinv_A[1 * Ns + i] * fv;
                    c2 += pinv_A[2 * Ns + i] * fv;
                }
                float* dst = fsub.data() + static_cast<size_t>(ti) * HW;
                for (int y = 0; y < H; ++y) {
                    const double sy_v = (y - cy0) * inv_hy;
                    for (int x = 0; x < W; ++x) {
                        const double sx_v = (x - cx0) * inv_hx;
                        dst[y * W + x] = static_cast<float>(fr[y * W + x] - (c0 + c1 * sx_v + c2 * sy_v));
                    }
                }
            }
            t_cur.swap(t_new);
            t_orig_idx.swap(idx_new);
        }

        // Static median image (L1-cache-blocked gather!) & raw_diff
        {
            std::vector<float> blk(static_cast<size_t>(kPixelBlock) * T);
            for (int p0 = 0; p0 < HW; p0 += kPixelBlock) {
                const int B = std::min(kPixelBlock, HW - p0);
                gather_pixel_block(fsub.data(), T, HW, p0, B, blk.data());
                for (int b = 0; b < B; ++b) {
                    static_img[p0 + b] = median_inplace_f32(blk.data() + static_cast<size_t>(b) * T, T);
                }
            }
        }
        std::vector<float> raw_diff(static_cast<size_t>(T) * HW);
        for (int t = 0; t < T; ++t) {
            const float* fs = fsub.data() + static_cast<size_t>(t) * HW;
            float* rd = raw_diff.data() + static_cast<size_t>(t) * HW;
            for (int p = 0; p < HW; ++p) rd[p] = fs[p] - static_img[p];
        }

        // 2. Stream B (des_b): 2nd-order Taylor sub-pixel deshifting
        std::vector<double> st_d(HW), gx(HW), gy(HW), gxx(HW), gyy(HW), gxy(HW), tmp_g(HW);
        for (int p = 0; p < HW; ++p) st_d[p] = static_img[p];
        gradient_2d(st_d.data(), H, W, gy.data(), gx.data());
        gradient_2d(gx.data(), H, W, gxy.data(), gxx.data());
        gradient_2d(gy.data(), H, W, gyy.data(), tmp_g.data());

        std::vector<int> om_idx;
        if (H >= 48 && W >= 48) {
            for (int y = 2; y < H - 2; ++y) {
                for (int x = 2; x < W - 2; ++x) {
                    const float sv = static_img[y * W + x];
                    if (sv > 40.0f && sv < 25000.0f) om_idx.push_back(y * W + x);
                }
            }
        } else {
            const double cy0 = H * 0.5, cx0 = W * 0.5;
            for (int y = 1; y < H - 1; ++y) {
                for (int x = 1; x < W - 1; ++x) {
                    if (std::hypot(x - cx0, y - cy0) >= 2.8) om_idx.push_back(y * W + x);
                }
            }
        }

        des_b = raw_diff;
        if (static_cast<int>(om_idx.size()) >= 12) {
            if (om_idx.size() > 1200) {
                const size_t step = om_idx.size() / 1200;
                std::vector<int> sub;
                sub.reserve(1250);
                for (size_t i = 0; i < om_idx.size(); i += step) sub.push_back(om_idx[i]);
                om_idx.swap(sub);
            }
            const int No = static_cast<int>(om_idx.size());
            double gram[25] = {0};
            std::vector<double> GtW(5 * No);
            for (int i = 0; i < No; ++i) {
                const int p = om_idx[i];
                const double w = 1.0 / (std::max(std::abs(static_cast<double>(static_img[p])), 25.0) + 50.0);
                const double g[5] = {gx[p], gy[p], 0.5 * gxx[p], 0.5 * gyy[p], gxy[p]};
                for (int r = 0; r < 5; ++r) {
                    GtW[r * No + i] = g[r] * w;
                    for (int c = 0; c < 5; ++c) gram[r * 5 + c] += g[r] * w * g[c];
                }
            }
            const double reg[5] = {1e-2, 1e-2, 0.25, 0.25, 0.25};
            for (int r = 0; r < 5; ++r) gram[r * 5 + r] += reg[r];
            std::vector<double> proj = GtW;
            if (solve_spd(gram, 5, proj.data(), No)) {
                std::vector<float> gx_f(HW), gy_f(HW), gxx_f(HW), gyy_f(HW), gxy_f(HW);
                for (int p = 0; p < HW; ++p) {
                    gx_f[p] = static_cast<float>(gx[p]);
                    gy_f[p] = static_cast<float>(gy[p]);
                    gxx_f[p] = static_cast<float>(0.5 * gxx[p]);
                    gyy_f[p] = static_cast<float>(0.5 * gyy[p]);
                    gxy_f[p] = static_cast<float>(gxy[p]);
                }
                for (int t = 0; t < T; ++t) {
                    const float* rd = raw_diff.data() + static_cast<size_t>(t) * HW;
                    double sh[5] = {0};
                    for (int i = 0; i < No; ++i) {
                        const double rv = rd[om_idx[i]];
                        for (int r = 0; r < 5; ++r) sh[r] += proj[r * No + i] * rv;
                    }
                    const float s0 = static_cast<float>(sh[0]);
                    const float s1 = static_cast<float>(sh[1]);
                    const float s2 = static_cast<float>(sh[2]);
                    const float s3 = static_cast<float>(sh[3]);
                    const float s4 = static_cast<float>(sh[4]);
                    float* db = des_b.data() + static_cast<size_t>(t) * HW;
                    for (int p = 0; p < HW; ++p) {
                        db[p] = rd[p] - s0 * gx_f[p] - s1 * gy_f[p] - s2 * gxx_f[p] - s3 * gyy_f[p] - s4 * gxy_f[p];
                    }
                }
            }
        }

        // 2b. Global tile-wide thermal/focus/glint storm frame rejection
        if (H >= 48 && W >= 48 && T >= 32) {
            std::vector<float> q92(T);
            std::vector<float> sub_buf;
            sub_buf.reserve(((H - 4) / 2 + 1) * ((W - 4) / 2 + 1));
            for (int t = 0; t < T; ++t) {
                sub_buf.clear();
                const float* db = des_b.data() + static_cast<size_t>(t) * HW;
                for (int y = 2; y < H - 2; y += 2) {
                    for (int x = 2; x < W - 2; x += 2) sub_buf.push_back(std::abs(db[y * W + x]));
                }
                q92[t] = percentile_inplace_f32(sub_buf.data(), static_cast<int>(sub_buf.size()), 92.0f);
            }
            float q_med = 0.0f, q_mad = 0.0f;
            std::vector<float> sc_q(T);
            median_and_mad_f32(q92.data(), T, sc_q.data(), q_med, q_mad);
            q_mad += 1e-3f;
            const float q_lim = std::max(3.5f * q_med, q_med + 6.0f * q_mad);
            std::vector<int> keep_g;
            keep_g.reserve(T);
            for (int t = 0; t < T; ++t) {
                if (q92[t] <= q_lim) keep_g.push_back(t);
            }
            if (static_cast<int>(keep_g.size()) >= 24 && static_cast<int>(keep_g.size()) < T) {
                const int Tn = static_cast<int>(keep_g.size());
                std::vector<float> db_new(static_cast<size_t>(Tn) * HW);
                std::vector<double> t_new(Tn);
                std::vector<int32_t> idx_new(Tn);
                std::vector<float> sky_new(Tn);
                for (int ti = 0; ti < Tn; ++ti) {
                    const int s = keep_g[ti];
                    std::memcpy(db_new.data() + static_cast<size_t>(ti) * HW, des_b.data() + static_cast<size_t>(s) * HW, sizeof(float) * HW);
                    t_new[ti] = t_cur[s];
                    idx_new[ti] = t_orig_idx[s];
                    sky_new[ti] = tile_sky_ts[s];
                }
                des_b.swap(db_new);
                t_cur.swap(t_new);
                t_orig_idx.swap(idx_new);
                tile_sky_ts.swap(sky_new);
                T = Tn;
            }
        }

        // 3. Stream A (des_a): Fast Tile-Wide Quiet-Pixel 6-SVD Common-Mode Projection
        std::vector<int> ref_idx;
        if (H >= 48 && W >= 48) {
            const int st_stride = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(HW) / 500.0)));
            for (int y = 2; y < H - 2; y += st_stride) {
                for (int x = 2; x < W - 2; x += st_stride) ref_idx.push_back(y * W + x);
            }
        } else {
            const double cy0 = H * 0.5, cx0 = W * 0.5;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    if (std::hypot(x - cx0, y - cy0) >= 3.2) ref_idx.push_back(y * W + x);
            if (static_cast<int>(ref_idx.size()) < 24) {
                ref_idx.clear();
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x)
                        if (std::hypot(x - cx0, y - cy0) >= 2.5) ref_idx.push_back(y * W + x);
            }
        }

        const int Nr = static_cast<int>(ref_idx.size());
        std::vector<double> vr(Nr), vr_sc(Nr);
        std::vector<double> col_d(T), sc_d(T);
        for (int i = 0; i < Nr; ++i) {
            const int p = ref_idx[i];
            for (int t = 0; t < T; ++t) col_d[t] = des_b[static_cast<size_t>(t) * HW + p];
            double md = 0.0, mad = 0.0;
            median_and_mad(col_d.data(), T, sc_d.data(), md, mad);
            const double pnoi = std::sqrt(std::max(std::abs(static_cast<double>(static_img[p])), 0.0) + 30.0);
            vr[i] = (mad + 1e-4) / std::max(pnoi, 1.0);
            vr_sc[i] = vr[i];
        }
        const double vr_med = median_inplace(vr_sc.data(), Nr);
        const double vr_lim = std::max(3.0 * vr_med, 1e-3);
        std::vector<int> qk_idx;
        for (int i = 0; i < Nr; ++i) {
            if (vr[i] <= vr_lim) qk_idx.push_back(ref_idx[i]);
        }
        if (static_cast<int>(qk_idx.size()) < 16) qk_idx = ref_idx;

        const int Nq = static_cast<int>(qk_idx.size());
        std::vector<double> Xq(static_cast<size_t>(T) * Nq);
        for (int j = 0; j < Nq; ++j) {
            const int p = qk_idx[j];
            for (int t = 0; t < T; ++t) col_d[t] = des_b[static_cast<size_t>(t) * HW + p];
            double md = 0.0, mad = 0.0;
            median_and_mad(col_d.data(), T, sc_d.data(), md, mad);
            const double inv_s = 1.0 / (mad + 1e-3);
            for (int t = 0; t < T; ++t) {
                Xq[static_cast<size_t>(t) * Nq + j] = std::clamp((col_d[t] - md) * inv_s, -12.0, 12.0);
            }
        }

        const int k_svd = std::min({6, T - 10, Nq});
        std::vector<double> B_mat;
        const int K = (k_svd >= 1) ? top_k_left_singular_vectors(Xq.data(), T, Nq, k_svd, 1e-3, B_mat) : 0;

        des_a = des_b;
        if (K > 0) {
            std::vector<float> Bm(static_cast<size_t>(T) * K);
            for (size_t i = 0; i < Bm.size(); ++i) Bm[i] = static_cast<float>(B_mat[i]);
            // W_k = (Bm^T @ Y) / 1.22 -> (K, HW)
            std::vector<float> Wk(static_cast<size_t>(K) * HW, 0.0f);
            const float inv_122 = 1.0f / 1.22f;
            for (int t = 0; t < T; ++t) {
                const float* yt = des_b.data() + static_cast<size_t>(t) * HW;
                for (int k = 0; k < K; ++k) {
                    const float btk = Bm[t * K + k] * inv_122;
                    float* wk = Wk.data() + static_cast<size_t>(k) * HW;
                    int p = 0;
#if ASTRO_HAS_NEON
                    float32x4_t vb = vdupq_n_f32(btk);
                    for (; p + 4 <= HW; p += 4) {
                        vst1q_f32(wk + p, vmlaq_f32(vld1q_f32(wk + p), vb, vld1q_f32(yt + p)));
                    }
#endif
                    for (; p < HW; ++p) wk[p] += btk * yt[p];
                }
            }
            for (int t = 0; t < T; ++t) {
                float* dt = des_a.data() + static_cast<size_t>(t) * HW;
                for (int k = 0; k < K; ++k) {
                    const float btk = Bm[t * K + k];
                    const float* wk = Wk.data() + static_cast<size_t>(k) * HW;
                    int p = 0;
#if ASTRO_HAS_NEON
                    float32x4_t vb = vdupq_n_f32(btk);
                    for (; p + 4 <= HW; p += 4) {
                        vst1q_f32(dt + p, vmlsq_f32(vld1q_f32(dt + p), vb, vld1q_f32(wk + p)));
                    }
#endif
                    for (; p < HW; ++p) dt[p] -= btk * wk[p];
                }
            }
        }
    } else {
        des_a = fl;
        des_b = fl;
        tile_sky_ts.assign(T, 0.0f);
    }

    // 4. Positive 3x3 ePSF Matched Filter on Stream A & Stream B (NEON SIMD!)
    std::vector<float> mf_a(static_cast<size_t>(T) * HW);
    std::vector<float> mf_b(static_cast<size_t>(T) * HW);
    conv3x3_epsf_cube(des_a.data(), T, H, W, mf_a.data());
    conv3x3_epsf_cube(des_b.data(), T, H, W, mf_b.data());

    // Cadence dt_med & post-orbit-gap frame flags
    double dt_med = 0.25;
    if (T >= 2) {
        std::vector<double> dts(T - 1);
        for (int t = 0; t < T - 1; ++t) dts[t] = t_cur[t + 1] - t_cur[t];
        dt_med = std::max(median_inplace(dts.data(), T - 1), 0.02);
    }
    std::vector<uint8_t> post_gap(T, 0);
    std::vector<int> gap_idx;
    for (int t = 0; t < T - 1; ++t) {
        if (t_cur[t + 1] - t_cur[t] >= 0.18) {
            gap_idx.push_back(t);
            const double t_after = t_cur[t + 1];
            for (int k = 0; k < T; ++k) {
                const double dt_a = t_cur[k] - t_after;
                if (dt_a >= -0.02 && dt_a <= 0.55) post_gap[k] = 1;
            }
        }
    }
    int n_not_pg = 0;
    for (int t = 0; t < T; ++t) n_not_pg += (post_gap[t] == 0);
    if (T >= 10 && n_not_pg < 16) std::fill(post_gap.begin(), post_gap.end(), 0);

    auto make_bad_win = [&](int w_n) -> std::vector<uint8_t> {
        const int nw = T - w_n + 1;
        std::vector<uint8_t> bw(nw, 0);
        int n_bad = 0;
        for (int i = 0; i < nw; ++i) {
            const int c = std::clamp(i + w_n / 2, 0, T - 1);
            bw[i] = post_gap[c];
            n_bad += bw[i];
        }
        if (n_bad == nw) std::fill(bw.begin(), bw.end(), 0);
        return bw;
    };
    auto win_len = [&](double dur_d) -> int {
        return std::max(3, std::min(T - 2, static_cast<int>(std::llround(dur_d / dt_med))));
    };

    // Fused L1-cache-blocked noise maps + temporal quantiles
    std::vector<float> n_mfa(HW), n_mfb(HW), n_raw(HW);
    PixelCubeStats st_a, st_b, st_r;
    compute_cube_noise_and_quantiles(mf_a.data(), T, HW, 0.35f, true, n_mfa.data(), st_a);
    compute_cube_noise_and_quantiles(mf_b.data(), T, HW, 0.40f, false, n_mfb.data(), st_b);
    compute_cube_noise_and_quantiles(des_a.data(), T, HW, 0.60f, false, n_raw.data(), st_r);

    const int w1p5 = win_len(1.5), w4 = win_len(4.0), w10 = win_len(10.0), w18 = win_len(18.0);
    const auto bw1p5 = make_bad_win(w1p5);
    const auto bw4 = make_bad_win(w4);
    const std::vector<uint8_t> bw_empty;

    std::vector<float> mfa_1p5(HW), mfa_4(HW), mfa_10(HW), mfa_18(HW), mfa_neg4(HW), mfa_neg10(HW);
    std::vector<float> mfb_4(HW), mfb_10(HW), mfb_18(HW), mfb_neg10(HW);
    std::vector<float> raw_4(HW), raw_10(HW);
    std::vector<int32_t> ti_1p5(HW), ti_4(HW), ti_10(HW), ti_18(HW), ti_b10(HW);

    boxcar_max_cube(mf_a.data(), st_a.med.data(), +1.0f, T, HW, w1p5, n_mfa.data(), bw1p5, true, mfa_1p5.data(), ti_1p5.data());
    boxcar_max_cube(mf_a.data(), st_a.med.data(), +1.0f, T, HW, w4, n_mfa.data(), bw4, true, mfa_4.data(), ti_4.data());
    boxcar_max_cube(mf_a.data(), st_a.q15.data(), +1.0f, T, HW, w10, n_mfa.data(), bw_empty, false, mfa_10.data(), ti_10.data());
    boxcar_max_cube(mf_a.data(), st_a.q15.data(), +1.0f, T, HW, w18, n_mfa.data(), bw_empty, false, mfa_18.data(), ti_18.data());
    boxcar_max_cube(mf_a.data(), st_a.med.data(), -1.0f, T, HW, w4, n_mfa.data(), bw4, true, mfa_neg4.data(), nullptr);
    boxcar_max_cube(mf_a.data(), st_a.q85.data(), -1.0f, T, HW, w10, n_mfa.data(), bw_empty, false, mfa_neg10.data(), nullptr);

    boxcar_max_cube(mf_b.data(), st_b.med.data(), +1.0f, T, HW, w4, n_mfb.data(), bw4, true, mfb_4.data(), nullptr);
    boxcar_max_cube(mf_b.data(), st_b.q15.data(), +1.0f, T, HW, w10, n_mfb.data(), bw_empty, false, mfb_10.data(), ti_b10.data());
    boxcar_max_cube(mf_b.data(), st_b.q15.data(), +1.0f, T, HW, w18, n_mfb.data(), bw_empty, false, mfb_18.data(), nullptr);
    boxcar_max_cube(mf_b.data(), st_b.q85.data(), -1.0f, T, HW, w10, n_mfb.data(), bw_empty, false, mfb_neg10.data(), nullptr);

    boxcar_max_cube(des_a.data(), st_r.med.data(), +1.0f, T, HW, w4, n_raw.data(), bw4, true, raw_4.data(), nullptr);
    boxcar_max_cube(des_a.data(), st_r.q15.data(), +1.0f, T, HW, w10, n_raw.data(), bw_empty, false, raw_10.data(), nullptr);

    // Winning timescale & peak frame
    std::vector<int32_t> best_tidx_cur(HW, 0);
    for (int p = 0; p < HW; ++p) {
        float bs = 0.0f;
        int32_t bt = 0;
        float bd = 10.0f;
        auto upd = [&](float dur_d, float sm, int32_t ti, float sc) {
            const float sa = sm / sc;
            if (sa > bs) { bs = sa; bt = ti; bd = dur_d; }
        };
        upd(1.5f, mfa_1p5[p], ti_1p5[p], 1.30f);
        upd(4.0f, mfa_4[p], ti_4[p], 1.05f);
        upd(10.0f, mfa_10[p], ti_10[p], 1.00f);
        upd(18.0f, mfa_18[p], ti_18[p], 1.05f);
        upd(10.0f, mfb_10[p], ti_b10[p], 1.25f);
        out_best_snr[p] = bs;
        best_tidx_cur[p] = std::clamp(bt, 0, T - 1);
        out_best_tidx[p] = t_orig_idx[best_tidx_cur[p]];
        out_best_dur[p] = bd;
    }

    // Schmitt hysteresis + Odd<->Even + Earthshine sky correlation (fused per-pixel!)
    const int k_sm = std::min(7, std::max(3, T / 12));
    const int n_sm = T - k_sm + 1;
    std::vector<float> n_hyst(HW, 0.0f);
    std::vector<float> odd_even(HW, 1.0f);
    std::vector<float> r_sky(HW, 0.0f);

    // Precompute centered sky time series
    std::vector<float> sky_c(T, 0.0f);
    float sky_std = 0.0f;
    {
        std::vector<float> sc_tmp = tile_sky_ts;
        const float sm = median_inplace_f32(sc_tmp.data(), T);
        double var_s = 0.0;
        for (int t = 0; t < T; ++t) {
            sky_c[t] = tile_sky_ts[t] - sm;
            var_s += static_cast<double>(sky_c[t]) * sky_c[t];
        }
        sky_std = static_cast<float>(std::sqrt(var_s / static_cast<double>(T)));
    }

    // Precompute column median time series for Ch 23 CCD strap correlation
    std::vector<float> col_c(static_cast<size_t>(T) * W, 0.0f);
    std::vector<float> col_std(W, 1e-5f);
    {
        std::vector<float> col_med(static_cast<size_t>(T) * W);
        std::vector<float> y_buf(H);
        for (int t = 0; t < T; ++t) {
            const float* db = des_b.data() + static_cast<size_t>(t) * HW;
            for (int x = 0; x < W; ++x) {
                for (int y = 0; y < H; ++y) y_buf[y] = db[y * W + x];
                col_med[static_cast<size_t>(t) * W + x] = median_inplace_f32(y_buf.data(), H);
            }
        }
        std::vector<float> t_buf(T);
        for (int x = 0; x < W; ++x) {
            for (int t = 0; t < T; ++t) t_buf[t] = col_med[static_cast<size_t>(t) * W + x];
            const float cm = median_inplace_f32(t_buf.data(), T);
            double vs = 0.0;
            for (int t = 0; t < T; ++t) {
                const float cv = col_med[static_cast<size_t>(t) * W + x] - cm;
                col_c[static_cast<size_t>(t) * W + x] = cv;
                vs += static_cast<double>(cv) * cv;
            }
            col_std[x] = static_cast<float>(std::sqrt(vs / static_cast<double>(T))) + 1e-5f;
        }
    }

    std::vector<float> r_col_strap(HW, 0.0f);
    std::vector<float> sm_buf(std::max(n_sm, 1));
    std::vector<float> sm_sort(std::max(n_sm, 1));
    std::vector<float> ev_buf((T + 1) / 2), od_buf(T / 2);
    std::vector<float> db_scratch(T);
    std::vector<float> blk_mfa(static_cast<size_t>(kPixelBlock) * T);
    std::vector<float> blk_mfb(static_cast<size_t>(kPixelBlock) * T);
    std::vector<float> blk_desb(static_cast<size_t>(kPixelBlock) * T);

    for (int p0 = 0; p0 < HW; p0 += kPixelBlock) {
        const int B = std::min(kPixelBlock, HW - p0);
        gather_pixel_block(mf_a.data(), T, HW, p0, B, blk_mfa.data());
        if (sky_std > 1.0f) gather_pixel_block(mf_b.data(), T, HW, p0, B, blk_mfb.data());
        gather_pixel_block(des_b.data(), T, HW, p0, B, blk_desb.data());

        for (int b = 0; b < B; ++b) {
            const int p = p0 + b;
            const float* mfa_p = blk_mfa.data() + static_cast<size_t>(b) * T;
            const float* desb_p = blk_desb.data() + static_cast<size_t>(b) * T;

            // 1. Schmitt hysteresis on mf_a
            if (n_sm >= 2) {
                float run = 0.0f;
                for (int t = 0; t < k_sm; ++t) run += mfa_p[t];
                const float inv_k = 1.0f / static_cast<float>(k_sm);
                for (int i = 0; i < n_sm; ++i) {
                    sm_buf[i] = run * inv_k;
                    sm_sort[i] = sm_buf[i];
                    if (i + 1 < n_sm) run += mfa_p[i + k_sm] - mfa_p[i];
                }
                std::sort(sm_sort.begin(), sm_sort.end());
                auto qs = [&](float q_pct) -> float {
                    const float pos = (q_pct * 0.01f) * static_cast<float>(n_sm - 1);
                    const int lo = static_cast<int>(std::floor(pos));
                    const int hi = std::min(lo + 1, n_sm - 1);
                    return sm_sort[lo] + (pos - static_cast<float>(lo)) * (sm_sort[hi] - sm_sort[lo]);
                };
                const float hi_d = qs(92.0f), lo_d = qs(10.0f);
                const float mid_d = 0.5f * (hi_d + lo_d);
                const float band_d = 0.22f * std::max(hi_d - lo_d, 1e-3f);
                const float hi_th = mid_d + band_d;
                const float lo_th = mid_d - band_d;
                int8_t st = 0;
                float nh = 0.0f;
                for (int i = 0; i < n_sm; ++i) {
                    const float v = sm_buf[i];
                    const bool go_hi = (v >= hi_th) && (st != 1);
                    const bool go_lo = (v <= lo_th) && (st != -1);
                    if (st != 0 && (go_hi || go_lo)) nh += 1.0f;
                    if (go_hi) st = 1;
                    else if (go_lo) st = -1;
                }
                n_hyst[p] = nh;
            }

            // 2. Odd<->Even 92nd percentile agreement (Ch 20)
            if (T >= 8) {
                const float q15a = st_a.q15[p];
                int ne = 0, no = 0;
                for (int t = 0; t < T; ++t) {
                    const float vp = mfa_p[t] - q15a;
                    if ((t & 1) == 0) ev_buf[ne++] = vp;
                    else od_buf[no++] = vp;
                }
                const float ep92 = percentile_inplace_f32(ev_buf.data(), ne, 92.0f);
                const float op92 = percentile_inplace_f32(od_buf.data(), no, 92.0f);
                const float hi_oe = std::max(std::max(ep92, op92), n_mfa[p] * 0.5f);
                const float lo_oe = std::min(ep92, op92);
                odd_even[p] = std::clamp(lo_oe / hi_oe, -1.0f, 1.0f);
            }

            // 3. Earthshine sky correlation (Ch 18) & CCD strap correlation (Ch 23)
            const int x = p % W;
            if (sky_std > 1.0f) {
                const float* mfb_p = blk_mfb.data() + static_cast<size_t>(b) * T;
                const float mb_med = st_b.med[p];
                double dc_var = 0.0, dc_sky = 0.0;
                for (int t = 0; t < T; ++t) {
                    const double dc = static_cast<double>(mfb_p[t] - mb_med);
                    dc_var += dc * dc;
                    dc_sky += dc * static_cast<double>(sky_c[t]);
                }
                const double d_std = std::sqrt(dc_var / static_cast<double>(T)) + 1e-5;
                r_sky[p] = std::clamp(static_cast<float>((dc_sky / static_cast<double>(T)) / (d_std * sky_std)), -1.0f, 1.0f);
            }

            // Ch 23: |corr(des_b[:, y, x], col_median[:, x])|
            std::memcpy(db_scratch.data(), desb_p, sizeof(float) * T);
            const float db_med = median_inplace_f32(db_scratch.data(), T);
            double db_var = 0.0, db_cc = 0.0;
            for (int t = 0; t < T; ++t) {
                const double d = static_cast<double>(desb_p[t] - db_med);
                db_var += d * d;
                db_cc += d * static_cast<double>(col_c[static_cast<size_t>(t) * W + x]);
            }
            const double db_std = std::sqrt(db_var / static_cast<double>(T)) + 1e-5;
            r_col_strap[p] = std::clamp(static_cast<float>(std::abs((db_cc / static_cast<double>(T)) / (db_std * col_std[x]))), 0.0f, 1.0f);
        }
    }

    // 3x3 max filter for monopole_ratio (Ch 21) & 9x9 uniform filter for crowding (Ch 22)
    std::vector<float> neg_max_ab(HW);
    for (int p = 0; p < HW; ++p) neg_max_ab[p] = std::max(mfa_neg4[p], mfa_neg10[p]);

    const double t_start = t_cur[0], t_end = t_cur[T - 1];
    auto ch_ptr = [&](int c) -> float* { return out_feat + static_cast<size_t>(c) * HW; };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int p = y * W + x;
            out_static_img[p] = static_img[p];

            // 3x3 max of neg_max_ab (nearest-edge clamped)
            float nd3 = -1e9f;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = std::clamp(y + dy, 0, H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(x + dx, 0, W - 1);
                    nd3 = std::max(nd3, neg_max_ab[yy * W + xx]);
                }
            }

            // 9x9 uniform filter of max(static_img, 0)
            float crowd_sum = 0.0f;
            for (int dy = -4; dy <= 4; ++dy) {
                const int yy = std::clamp(y + dy, 0, H - 1);
                for (int dx = -4; dx <= 4; ++dx) {
                    const int xx = std::clamp(x + dx, 0, W - 1);
                    crowd_sum += std::max(static_img[yy * W + xx], 0.0f);
                }
            }
            const float crowd_9x9 = crowd_sum / 81.0f;

            const double t_pk = t_cur[best_tidx_cur[p]];
            const float edge_d = static_cast<float>(std::min(t_pk - t_start, t_end - t_pk));
            float gap_d = 10.0f;
            for (int gi : gap_idx) {
                gap_d = std::min(gap_d, static_cast<float>(std::abs(t_pk - t_cur[gi + 1])));
            }

            const float psf_vs_raw = std::log((std::max(mfa_4[p], mfa_10[p]) + 1.0f) / (std::max(raw_4[p], raw_10[p]) + 1.0f));
            const float asym_a = std::max(mfa_4[p] - 0.70f * mfa_neg4[p], mfa_10[p] - 0.70f * mfa_neg10[p]);
            const float pk_q15 = std::max(st_a.p97[p] - st_a.q15[p], 0.0f);
            const float st_pos = std::max(static_img[p], 0.0f);
            const float frac_amp = pk_q15 / std::max(st_pos, 20.0f);
            const float mono = std::log((std::max(mfa_4[p], mfa_10[p]) + 1.5f) / (nd3 + 1.5f));

            auto clean_f = [](float v) -> float {
                if (std::isnan(v)) return 0.0f;
                if (std::isinf(v)) return (v > 0.0f) ? 5.0f : -5.0f;
                return v;
            };

            ch_ptr(0)[p] = clean_f(symlog_f32(std::clamp(mfa_1p5[p], -20.0f, 200.0f)));
            ch_ptr(1)[p] = clean_f(symlog_f32(std::clamp(mfa_4[p], -20.0f, 200.0f)));
            ch_ptr(2)[p] = clean_f(symlog_f32(std::clamp(mfa_10[p], -20.0f, 200.0f)));
            ch_ptr(3)[p] = clean_f(symlog_f32(std::clamp(mfa_18[p], -20.0f, 200.0f)));
            ch_ptr(4)[p] = clean_f(symlog_f32(std::clamp(mfa_neg4[p], -20.0f, 200.0f)));
            ch_ptr(5)[p] = clean_f(symlog_f32(std::clamp(mfa_neg10[p], -20.0f, 200.0f)));
            ch_ptr(6)[p] = clean_f(symlog_f32(std::clamp(mfb_4[p], -20.0f, 200.0f)));
            ch_ptr(7)[p] = clean_f(symlog_f32(std::clamp(mfb_10[p], -20.0f, 200.0f)));
            ch_ptr(8)[p] = clean_f(symlog_f32(std::clamp(mfb_18[p], -20.0f, 200.0f)));
            ch_ptr(9)[p] = clean_f(symlog_f32(std::clamp(mfb_neg10[p], -20.0f, 200.0f)));
            ch_ptr(10)[p] = clean_f(symlog_f32(std::clamp(raw_4[p], -20.0f, 200.0f)));
            ch_ptr(11)[p] = clean_f(symlog_f32(std::clamp(raw_10[p], -20.0f, 200.0f)));
            ch_ptr(12)[p] = clean_f(std::clamp(psf_vs_raw, -3.0f, 3.0f));
            ch_ptr(13)[p] = clean_f(symlog_f32(std::clamp(asym_a, -50.0f, 200.0f)));
            ch_ptr(14)[p] = clean_f(std::log1p(std::clamp(pk_q15, 0.0f, 1e5f)));
            ch_ptr(15)[p] = clean_f(std::log1p(std::clamp(25.0f * frac_amp, 0.0f, 1e4f)));
            ch_ptr(16)[p] = clean_f(std::log1p(std::clamp(st_pos, 0.0f, 1e6f)) / 10.0f);
            ch_ptr(17)[p] = clean_f(std::clamp(n_hyst[p] / 8.0f, 0.0f, 3.0f));
            ch_ptr(18)[p] = clean_f(std::abs(r_sky[p]));
            ch_ptr(19)[p] = clean_f(std::clamp(std::min(edge_d, gap_d) / 3.0f, 0.0f, 2.0f));
            ch_ptr(20)[p] = clean_f(odd_even[p]);
            ch_ptr(21)[p] = clean_f(std::clamp(mono, -3.0f, 3.0f));
            ch_ptr(22)[p] = clean_f(std::log1p(std::clamp(crowd_9x9, 0.0f, 1e6f)) / 10.0f);
            ch_ptr(23)[p] = clean_f(r_col_strap[p]);
        }
    }
    return 0;
}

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
) {
    if (!ccd_flux_thw || !t_good || !tile_y0 || !tile_x0 || n_tiles <= 0 || tile_sz < 7) return -1;
    const int hw_tile = tile_sz * tile_sz;
    const size_t full_plane = static_cast<size_t>(H_full) * static_cast<size_t>(W_full);
    const int n_wk = std::max(1, std::min(static_cast<int>(n_threads > 0 ? n_threads : std::thread::hardware_concurrency()), static_cast<int>(n_tiles)));

    std::atomic<int32_t> next_i{0};
    std::atomic<int32_t> err_flag{0};

    auto worker = [&]() {
        std::vector<float> sub_tile(static_cast<size_t>(T) * hw_tile);
        while (true) {
            const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_tiles) break;
            const int y0 = tile_y0[i];
            const int x0 = tile_x0[i];
            if (y0 < 0 || x0 < 0 || y0 + tile_sz > H_full || x0 + tile_sz > W_full) {
                err_flag.store(-3, std::memory_order_relaxed);
                continue;
            }
            for (int t = 0; t < T; ++t) {
                const float* fr = ccd_flux_thw + static_cast<size_t>(t) * full_plane;
                float* dst = sub_tile.data() + static_cast<size_t>(t) * hw_tile;
                for (int dy = 0; dy < tile_sz; ++dy) {
                    std::memcpy(dst + dy * tile_sz, fr + static_cast<size_t>(y0 + dy) * W_full + x0, sizeof(float) * tile_sz);
                }
            }
            const int32_t rc = extract_features_tile(
                sub_tile.data(),
                t_good,
                T,
                tile_sz,
                tile_sz,
                0,
                out_feats_all + static_cast<size_t>(i) * ASTRO_FAST_STAGE1_CHANNELS * hw_tile,
                out_best_snr_all + static_cast<size_t>(i) * hw_tile,
                out_best_tidx_all + static_cast<size_t>(i) * hw_tile,
                out_best_dur_all + static_cast<size_t>(i) * hw_tile,
                out_static_all + static_cast<size_t>(i) * hw_tile
            );
            if (rc != 0) err_flag.store(rc, std::memory_order_relaxed);
        }
    };

    if (n_wk == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_wk);
        for (int w = 0; w < n_wk; ++w) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }
    return err_flag.load();
}

}  // namespace astro_fast::stage1
