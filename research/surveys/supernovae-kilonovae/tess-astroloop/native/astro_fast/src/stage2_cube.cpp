#include "astro_fast.h"
#include "linalg_small.hpp"
#include "stats_simd.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace astro_fast::stage2 {

using namespace astro_fast::stats;
using namespace astro_fast::linalg;

namespace {

float estimate_psf_sigma(const float* static_img, int H, int W) {
    if (H < 7 || W < 7) return 0.85f;
    const int HW = H * W;
    std::vector<float> buf(HW);
    int n_fin = 0;
    for (int p = 0; p < HW; ++p) {
        if (std::isfinite(static_img[p])) buf[n_fin++] = static_img[p];
    }
    const float bg = (n_fin > 0) ? median_inplace_f32(buf.data(), n_fin) : 0.0f;

    float max_v = -1e9f;
    int cy = -1, cx = -1;
    for (int y = 2; y < H - 2; ++y) {
        for (int x = 2; x < W - 2; ++x) {
            const float v = std::isfinite(static_img[y * W + x]) ? (static_img[y * W + x] - bg) : 0.0f;
            if (v > max_v) { max_v = v; cy = y; cx = x; }
        }
    }
    if (max_v <= 20.0f || cy < 0) return 0.85f;

    double patch[25];
    double tot = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const float raw = static_img[(cy + dy) * W + (cx + dx)];
            const double pv = std::max(0.0, static_cast<double>(std::isfinite(raw) ? (raw - bg) : 0.0f));
            patch[(dy + 2) * 5 + (dx + 2)] = pv;
            tot += pv;
        }
    }
    if (tot <= 1e-6) return 0.85f;
    double mx = 0.0, my = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const double pv = patch[(dy + 2) * 5 + (dx + 2)];
            mx += pv * dx;
            my += pv * dy;
        }
    }
    mx /= tot;
    my /= tot;
    double var = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const double pv = patch[(dy + 2) * 5 + (dx + 2)];
            var += pv * ((dx - mx) * (dx - mx) + (dy - my) * (dy - my));
        }
    }
    var /= tot;
    const float sig = static_cast<float>(std::sqrt(std::max(var * 0.5, 0.25)));
    return std::clamp(sig, 0.65f, 1.25f);
}

void make_tess_epsf_2d(int H, int W, double cx, double cy, double sigma, int oversample, std::vector<double>& out) {
    out.assign(static_cast<size_t>(H) * W, 0.0);
    const double s2_core = 2.0 * sigma * sigma;
    const double s2_wing = 2.0 * (2.1 * sigma) * (2.1 * sigma);
    std::vector<double> offs(oversample);
    for (int i = 0; i < oversample; ++i) {
        offs[i] = (static_cast<double>(i) + 0.5) / static_cast<double>(oversample) - 0.5;
    }
    double sum = 0.0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double v = 0.0;
            for (double oy : offs) {
                const double dy2 = (y + oy - cy) * (y + oy - cy);
                for (double ox : offs) {
                    const double r2 = dy2 + (x + ox - cx) * (x + ox - cx);
                    v += 0.88 * std::exp(-r2 / s2_core) + 0.12 * std::exp(-r2 / s2_wing);
                }
            }
            out[y * W + x] = v;
            sum += v;
        }
    }
    const double inv_s = 1.0 / std::max(sum, 1e-12);
    for (double& v : out) v *= inv_s;
}

void robust_standardize(const double* src, int T, double clip_sigma, double* out) {
    std::vector<double> sc(T);
    double med = 0.0, mad = 0.0;
    median_and_mad(src, T, sc.data(), med, mad);
    const double inv_m = 1.0 / (mad + 1e-5);
    for (int t = 0; t < T; ++t) {
        out[t] = std::clamp((src[t] - med) * inv_m, -clip_sigma, clip_sigma);
    }
}

}  // namespace

int32_t extract_cube_dual(const AstroStage2CubeIn* in, AstroStage2CubeOut* out) {
    if (!in || !out || !in->time || !in->flux || !in->flux_err || !in->quality) return -1;
    out->ok = 0;

    const int T_raw = in->T_raw;
    const int H = in->H;
    const int W = in->W;
    const int HW = H * W;
    const int L = in->n_time_bins;
    const int cs = in->core_size;
    const int S_core = cs * cs;
    const int n_out = 8;
    const int S = S_core + n_out;
    const int F = in->token_features;
    if (T_raw < 20 || H < cs || W < cs || L < 16 || F < 4) return 1;

    // 1. Filter valid finite frames & sort by time (exact match to bin_cube_to_cadence)
    std::vector<int> good_raw;
    good_raw.reserve(T_raw);
    for (int t = 0; t < T_raw; ++t) {
        if (in->quality[t] != 0 || !std::isfinite(in->time[t])) continue;
        const float* fr = in->flux + static_cast<size_t>(t) * HW;
        bool all_fin = true;
        for (int p = 0; p < HW; ++p) {
            if (!std::isfinite(fr[p])) { all_fin = false; break; }
        }
        if (all_fin) good_raw.push_back(t);
    }
    if (static_cast<int>(good_raw.size()) < 20) return 1;

    std::sort(good_raw.begin(), good_raw.end(), [&](int a, int b) { return in->time[a] < in->time[b]; });
    const int Tg0 = static_cast<int>(good_raw.size());

    // Cadence check & optional <=30m binning
    const double target_dt = 1.0 / 48.0;
    std::vector<double> dts;
    dts.reserve(Tg0);
    for (int i = 0; i < Tg0 - 1; ++i) {
        const double d = in->time[good_raw[i + 1]] - in->time[good_raw[i]];
        if (d > 0.0 && d < 0.2) dts.push_back(d);
    }
    const double med_dt = dts.empty() ? target_dt : median_inplace(dts.data(), static_cast<int>(dts.size()));

    std::vector<double> t_g;
    std::vector<float> f_g;
    std::vector<float> fe_g;

    if (med_dt >= 0.8 * target_dt) {
        t_g.resize(Tg0);
        f_g.resize(static_cast<size_t>(Tg0) * HW);
        fe_g.resize(static_cast<size_t>(Tg0) * HW);
        for (int i = 0; i < Tg0; ++i) {
            const int s = good_raw[i];
            t_g[i] = in->time[s];
            std::memcpy(f_g.data() + static_cast<size_t>(i) * HW, in->flux + static_cast<size_t>(s) * HW, sizeof(float) * HW);
            const float* es = in->flux_err + static_cast<size_t>(s) * HW;
            float* ed = fe_g.data() + static_cast<size_t>(i) * HW;
            for (int p = 0; p < HW; ++p) ed[p] = (std::isfinite(es[p]) && es[p] > 0.0f) ? es[p] : 1.0f;
        }
    } else {
        const double t0_raw = in->time[good_raw[0]];
        std::vector<int64_t> bidx(Tg0);
        for (int i = 0; i < Tg0; ++i) {
            bidx[i] = static_cast<int64_t>(std::floor((in->time[good_raw[i]] - t0_raw) / target_dt));
        }
        int i = 0;
        while (i < Tg0) {
            int j = i + 1;
            while (j < Tg0 && bidx[j] == bidx[i]) ++j;
            const int cnt = j - i;
            double t_sum = 0.0;
            std::vector<double> fs(HW, 0.0), vs(HW, 0.0);
            for (int k = i; k < j; ++k) {
                const int s = good_raw[k];
                t_sum += in->time[s];
                const float* fr = in->flux + static_cast<size_t>(s) * HW;
                const float* er = in->flux_err + static_cast<size_t>(s) * HW;
                for (int p = 0; p < HW; ++p) {
                    fs[p] += fr[p];
                    const double ev = (std::isfinite(er[p]) && er[p] > 0.0f) ? er[p] : 1.0;
                    vs[p] += ev * ev;
                }
            }
            const double inv_c = 1.0 / static_cast<double>(cnt);
            t_g.push_back(t_sum * inv_c);
            const size_t off = f_g.size();
            f_g.resize(off + HW);
            fe_g.resize(off + HW);
            for (int p = 0; p < HW; ++p) {
                f_g[off + p] = static_cast<float>(fs[p] * inv_c);
                fe_g[off + p] = static_cast<float>(std::sqrt(vs[p]) * inv_c);
            }
            i = j;
        }
    }

    int T = static_cast<int>(t_g.size());
    if (T < 30) return 1;

    // 2. Sky mask & saturation frame drop
    const double tx = in->tx;
    const double ty = in->ty;
    const double r_outer_min = std::max(3.5, std::min(H, W) * 0.25);
    std::vector<int> outer_idx;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (std::hypot(x - tx, y - ty) >= r_outer_min) outer_idx.push_back(y * W + x);
    if (static_cast<int>(outer_idx.size()) < 16) {
        outer_idx.resize(HW);
        for (int p = 0; p < HW; ++p) outer_idx[p] = p;
    }

    std::vector<float> static_raw(HW);
    {
        std::vector<float> col(T);
        for (int p = 0; p < HW; ++p) {
            for (int t = 0; t < T; ++t) col[t] = f_g[static_cast<size_t>(t) * HW + p];
            static_raw[p] = median_inplace_f32(col.data(), T);
        }
    }
    std::vector<float> out_v(outer_idx.size());
    for (size_t i = 0; i < outer_idx.size(); ++i) out_v[i] = static_raw[outer_idx[i]];
    const float sky_th = percentile_inplace_f32(out_v.data(), static_cast<int>(out_v.size()), 55.0f);

    std::vector<int> sky_idx;
    for (int p : outer_idx) if (static_raw[p] <= sky_th) sky_idx.push_back(p);
    if (static_cast<int>(sky_idx.size()) < 8) sky_idx = outer_idx;

    std::vector<double> sky_pf(T);
    std::vector<float> sk_b(sky_idx.size());
    for (int t = 0; t < T; ++t) {
        const float* fr = f_g.data() + static_cast<size_t>(t) * HW;
        for (size_t i = 0; i < sky_idx.size(); ++i) sk_b[i] = fr[sky_idx[i]];
        sky_pf[t] = median_inplace_f32(sk_b.data(), static_cast<int>(sky_idx.size()));
    }
    std::vector<double> sc_sky(T);
    double sky_med = 0.0, sky_mad = 0.0;
    median_and_mad(sky_pf.data(), T, sc_sky.data(), sky_med, sky_mad);
    sky_mad += 1e-3;
    const double sky_lim = std::max(10.0 * sky_mad, 400.0);

    std::vector<int> keep_t;
    keep_t.reserve(T);
    for (int t = 0; t < T; ++t) {
        if (std::isfinite(sky_pf[t]) && std::abs(sky_pf[t] - sky_med) < sky_lim) keep_t.push_back(t);
    }
    if (static_cast<int>(keep_t.size()) < 25) {
        keep_t.clear();
        for (int t = 0; t < T; ++t) if (std::isfinite(sky_pf[t])) keep_t.push_back(t);
    }
    T = static_cast<int>(keep_t.size());
    if (T < 25) return 1;

    // 3. Planar sky fit on sky_idx
    const double inv_hx = 1.0 / std::max(W * 0.5, 1.0);
    const double inv_hy = 1.0 / std::max(H * 0.5, 1.0);
    const int Ns = static_cast<int>(sky_idx.size());
    double AtA[9] = {0};
    std::vector<double> pinv_A(3 * Ns);
    for (int i = 0; i < Ns; ++i) {
        const int y = sky_idx[i] / W;
        const int x = sky_idx[i] % W;
        const double v[3] = {1.0, (x - tx) * inv_hx, (y - ty) * inv_hy};
        for (int r = 0; r < 3; ++r) {
            pinv_A[r * Ns + i] = v[r];
            for (int c = 0; c < 3; ++c) AtA[r * 3 + c] += v[r] * v[c];
        }
    }
    AtA[0] += 1e-9; AtA[4] += 1e-9; AtA[8] += 1e-9;
    solve_spd(AtA, 3, pinv_A.data(), Ns);

    std::vector<double> t_cur(T);
    std::vector<float> f_sub(static_cast<size_t>(T) * HW);
    std::vector<float> err_cur(static_cast<size_t>(T) * HW);
    std::vector<double> c0_v(T), c1_v(T), c2_v(T);

    for (int ti = 0; ti < T; ++ti) {
        const int s = keep_t[ti];
        t_cur[ti] = t_g[s];
        const float* fr = f_g.data() + static_cast<size_t>(s) * HW;
        std::memcpy(err_cur.data() + static_cast<size_t>(ti) * HW, fe_g.data() + static_cast<size_t>(s) * HW, sizeof(float) * HW);
        double c0 = 0.0, c1 = 0.0, c2 = 0.0;
        for (int i = 0; i < Ns; ++i) {
            const double fv = fr[sky_idx[i]];
            c0 += pinv_A[0 * Ns + i] * fv;
            c1 += pinv_A[1 * Ns + i] * fv;
            c2 += pinv_A[2 * Ns + i] * fv;
        }
        c0_v[ti] = c0; c1_v[ti] = c1; c2_v[ti] = c2;
        float* dst = f_sub.data() + static_cast<size_t>(ti) * HW;
        for (int y = 0; y < H; ++y) {
            const double sy_v = (y - ty) * inv_hy;
            for (int x = 0; x < W; ++x) {
                const double sx_v = (x - tx) * inv_hx;
                dst[y * W + x] = static_cast<float>(fr[y * W + x] - (c0 + c1 * sx_v + c2 * sy_v));
            }
        }
    }

    // Static image & raw_diff
    std::vector<float> static_img(HW);
    {
        std::vector<float> col(T);
        for (int p = 0; p < HW; ++p) {
            for (int t = 0; t < T; ++t) col[t] = f_sub[static_cast<size_t>(t) * HW + p];
            static_img[p] = median_inplace_f32(col.data(), T);
        }
    }
    std::vector<double> raw_diff(static_cast<size_t>(T) * HW);
    for (int t = 0; t < T; ++t) {
        const float* fs = f_sub.data() + static_cast<size_t>(t) * HW;
        double* rd = raw_diff.data() + static_cast<size_t>(t) * HW;
        for (int p = 0; p < HW; ++p) rd[p] = static_cast<double>(fs[p] - static_img[p]);
    }

    // 4. v5.0 Quiet-CPM + 2nd-Order Taylor Deshifting (COMPUTED ONCE FOR BOTH sign=+1 AND sign=-1!)
    std::vector<double> diff = raw_diff;
    std::vector<double> deshifted = raw_diff;
    std::vector<double> shift_x(T, 0.0), shift_y(T, 0.0);

    if (in->apply_v5_cpm) {
        std::vector<double> st_d(HW), gx(HW), gy(HW), gxx(HW), gyy(HW), gxy(HW), tmp_g(HW);
        for (int p = 0; p < HW; ++p) st_d[p] = static_img[p];
        gradient_2d(st_d.data(), H, W, gy.data(), gx.data());
        gradient_2d(gx.data(), H, W, gxy.data(), gxx.data());
        gradient_2d(gy.data(), H, W, gyy.data(), tmp_g.data());

        std::vector<int> og_idx;
        for (int y = 1; y < H - 1; ++y)
            for (int x = 1; x < W - 1; ++x)
                if (std::hypot(x - tx, y - ty) >= 2.8) og_idx.push_back(y * W + x);
        if (static_cast<int>(og_idx.size()) < 16) {
            og_idx.resize(HW);
            for (int p = 0; p < HW; ++p) og_idx[p] = p;
        }
        const int No = static_cast<int>(og_idx.size());
        double gram[25] = {0};
        std::vector<double> proj_g(5 * No);
        for (int i = 0; i < No; ++i) {
            const int p = og_idx[i];
            const double w = 1.0 / (std::max(std::abs(static_cast<double>(static_img[p])), 25.0) + 50.0);
            const double g[5] = {gx[p], gy[p], 0.5 * gxx[p], 0.5 * gyy[p], gxy[p]};
            for (int r = 0; r < 5; ++r) {
                proj_g[r * No + i] = g[r] * w;
                for (int c = 0; c < 5; ++c) gram[r * 5 + c] += g[r] * w * g[c];
            }
        }
        const double reg[5] = {1e-2, 1e-2, 0.25, 0.25, 0.25};
        for (int r = 0; r < 5; ++r) gram[r * 5 + r] += reg[r];
        const bool ok_g = solve_spd(gram, 5, proj_g.data(), No);

        auto apply_deshift = [&](const std::vector<double>& src_cube, std::vector<double>& dst_cube, bool accum_shift) {
            if (!ok_g) { dst_cube = src_cube; return; }
            dst_cube.resize(src_cube.size());
            for (int t = 0; t < T; ++t) {
                const double* r = src_cube.data() + static_cast<size_t>(t) * HW;
                double sh[5] = {0};
                for (int i = 0; i < No; ++i) {
                    const double rv = r[og_idx[i]];
                    for (int k = 0; k < 5; ++k) sh[k] += proj_g[k * No + i] * rv;
                }
                if (accum_shift) { shift_x[t] += sh[0]; shift_y[t] += sh[1]; }
                else { shift_x[t] = sh[0]; shift_y[t] = sh[1]; }
                double* d = dst_cube.data() + static_cast<size_t>(t) * HW;
                for (int p = 0; p < HW; ++p) {
                    d[p] = r[p] - sh[0] * gx[p] - sh[1] * gy[p] - sh[2] * (0.5 * gxx[p]) - sh[3] * (0.5 * gyy[p]) - sh[4] * gxy[p];
                }
            }
        };

        // Pass 1: 2nd-order deshift -> deshifted
        apply_deshift(raw_diff, deshifted, false);

        // Quiet-pixel 8-SVD CPM on outer ring r >= 3.2
        std::vector<int> ref_idx;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (std::hypot(x - tx, y - ty) >= 3.2) ref_idx.push_back(y * W + x);
        if (static_cast<int>(ref_idx.size()) < 24) {
            ref_idx.clear();
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    if (std::hypot(x - tx, y - ty) >= 2.5) ref_idx.push_back(y * W + x);
        }

        const int Nr = static_cast<int>(ref_idx.size());
        std::vector<double> vr(Nr), vr_sc(Nr), col_d(T), sc_d(T);
        for (int i = 0; i < Nr; ++i) {
            const int p = ref_idx[i];
            for (int t = 0; t < T; ++t) col_d[t] = deshifted[static_cast<size_t>(t) * HW + p];
            double md = 0.0, mad = 0.0;
            median_and_mad(col_d.data(), T, sc_d.data(), md, mad);
            const double pnoi = std::sqrt(std::max(std::abs(static_cast<double>(static_img[p])), 0.0) + 30.0);
            vr[i] = (mad + 1e-4) / std::max(pnoi, 1.0);
            vr_sc[i] = vr[i];
        }
        const double vr_med = median_inplace(vr_sc.data(), Nr);
        const double vr_lim = std::max(3.0 * vr_med, 1e-3);
        std::vector<int> qk_idx;
        for (int i = 0; i < Nr; ++i) if (vr[i] <= vr_lim) qk_idx.push_back(ref_idx[i]);
        if (static_cast<int>(qk_idx.size()) < 16) qk_idx = ref_idx;

        const int Nq = static_cast<int>(qk_idx.size());
        std::vector<double> Xqn(static_cast<size_t>(T) * Nq);
        for (int j = 0; j < Nq; ++j) {
            const int p = qk_idx[j];
            for (int t = 0; t < T; ++t) col_d[t] = deshifted[static_cast<size_t>(t) * HW + p];
            double md = 0.0, mad = 0.0;
            median_and_mad(col_d.data(), T, sc_d.data(), md, mad);
            const double inv_s = 1.0 / (mad + 1e-3);
            for (int t = 0; t < T; ++t) {
                Xqn[static_cast<size_t>(t) * Nq + j] = std::clamp((col_d[t] - md) * inv_s, -12.0, 12.0);
            }
        }

        const int k_svd = std::min({8, T - 10, Nq});
        std::vector<double> B_mat;
        const int K = (k_svd >= 1) ? top_k_left_singular_vectors(Xqn.data(), T, Nq, k_svd, 1e-3, B_mat) : 0;

        std::vector<double> resid = deshifted;
        if (K > 0) {
            const double inv_115 = 1.0 / 1.15;
            std::vector<double> Wk(static_cast<size_t>(K) * HW, 0.0);
            for (int t = 0; t < T; ++t) {
                const double* yt = deshifted.data() + static_cast<size_t>(t) * HW;
                for (int k = 0; k < K; ++k) {
                    const double btk = B_mat[t * K + k] * inv_115;
                    double* wk = Wk.data() + static_cast<size_t>(k) * HW;
                    for (int p = 0; p < HW; ++p) wk[p] += btk * yt[p];
                }
            }
            for (int t = 0; t < T; ++t) {
                double* dt = resid.data() + static_cast<size_t>(t) * HW;
                for (int k = 0; k < K; ++k) {
                    const double btk = B_mat[t * K + k];
                    const double* wk = Wk.data() + static_cast<size_t>(k) * HW;
                    for (int p = 0; p < HW; ++p) dt[p] -= btk * wk[p];
                }
            }
        }
        // Pass 2: light 2nd-order deshift on resid -> diff
        apply_deshift(resid, diff, true);
    }

    // 5. Unsigned instrument telemetry (100% sign-invariant!)
    const float psf_sigma = estimate_psf_sigma(static_img.data(), H, W);
    std::vector<double> sky_ts(T);
    {
        std::vector<double> tmp = c0_v;
        const double med_c0 = median_inplace(tmp.data(), T);
        for (int t = 0; t < T; ++t) sky_ts[t] = c0_v[t] - med_c0;
    }

    // Orbit proximity: cadence-adaptive gap threshold so T=8643 TESScut keeps exact 0.18d
    // while strided live FFI cubes (dt_med ~ 0.07-0.22d) only flag true downlink gaps (>= 2.5*dt_med)!
    std::vector<double> orbit_prox(T, 0.0);
    {
        double dt_med_orb = 0.01;
        if (T >= 3) {
            std::vector<double> dts(T - 1);
            for (int i = 0; i < T - 1; ++i) dts[i] = t_cur[i + 1] - t_cur[i];
            dt_med_orb = std::max(median_inplace(dts.data(), T - 1), 1e-4);
        }
        const double gap_thresh = std::max(0.18, 2.5 * dt_med_orb);
        int s = 0;
        for (int i = 1; i <= T; ++i) {
            if (i == T || (t_cur[i] - t_cur[i - 1] >= gap_thresh)) {
                const double t_lo = t_cur[s], t_hi = t_cur[i - 1];
                for (int k = s; k < i; ++k) {
                    orbit_prox[k] = std::exp(-std::min(t_cur[k] - t_lo, t_hi - t_cur[k]) / 1.5);
                }
                s = i;
            }
        }
    }
    std::vector<double> edge_prox(T, 0.0), sky_dt_log(T, 0.0), qual_prox(T, 0.0);
    for (int t = 0; t < T; ++t) {
        edge_prox[t] = std::exp(-std::min(t_cur[t] - t_cur[0], t_cur[T - 1] - t_cur[t]) / 2.0);
    }
    if (T >= 2) {
        for (int t = 1; t < T; ++t) {
            const double dts_i = std::max(t_cur[t] - t_cur[t - 1], 1.0 / 48.0);
            sky_dt_log[t] = std::clamp(std::log1p(std::abs(c0_v[t] - c0_v[t - 1]) / dts_i) / 6.0, 0.0, 2.0);
        }
        sky_dt_log[0] = sky_dt_log[1];
    }
    {
        std::vector<double> t_q;
        for (int i = 0; i < T_raw; ++i) {
            if ((in->quality[i] & (4 | 16 | 32 | 128 | 2048)) != 0 && std::isfinite(in->time[i])) t_q.push_back(in->time[i]);
        }
        if (!t_q.empty()) {
            std::sort(t_q.begin(), t_q.end());
            for (int t = 0; t < T; ++t) {
                auto it = std::lower_bound(t_q.begin(), t_q.end(), t_cur[t]);
                double d_min = 999.0;
                if (it != t_q.end()) d_min = std::min(d_min, std::abs(*it - t_cur[t]));
                if (it != t_q.begin()) d_min = std::min(d_min, std::abs(t_cur[t] - *(it - 1)));
                qual_prox[t] = std::exp(-d_min / 0.5);
            }
        }
    }
    const double cam_n = (in->camera > 0) ? (std::clamp(static_cast<double>(in->camera), 1.0, 4.0) - 1.0) / 3.0 : 0.0;
    double det_geom = 0.4 * cam_n;
    if (in->has_ccd_xy) {
        const double r_cam = std::clamp(std::hypot(in->ccd_col - 1068.0, in->ccd_row - 1024.0) / 1480.0, 0.0, 1.2);
        const double mod_c = std::fmod(std::fmod(static_cast<double>(in->ccd_col) - 44.0, 128.0) + 128.0, 128.0);
        const double strap_d = std::abs(mod_c - 64.0);
        const double strap_p = std::exp(-(64.0 - strap_d) / 10.0);
        det_geom = 0.4 * cam_n + 0.4 * r_cam + 0.2 * strap_p;
    }

    // 6. Stream A spatiotemporal tokens (L, 89, 10) for sign=+1 -> exact negation for sign=-1!
    const int half = cs / 2;
    const int cx_i = std::clamp(static_cast<int>(std::llround(tx)), half, W - half - 1);
    const int cy_i = std::clamp(static_cast<int>(std::llround(ty)), half, H - half - 1);
    const int x0 = cx_i - half;
    const int y0 = cy_i - half;

    std::vector<double> flux_all(static_cast<size_t>(T) * S, 0.0);
    std::vector<double> err_all(static_cast<size_t>(T) * S, 1.0);
    std::vector<float> st_all(S, 0.0f);

    // Core 81 pixels
    std::vector<double> col_c(T), sc_c(T);
    for (int dy = 0; dy < cs; ++dy) {
        for (int dx = 0; dx < cs; ++dx) {
            const int s_idx = dy * cs + dx;
            const int p = (y0 + dy) * W + (x0 + dx);
            for (int t = 0; t < T; ++t) col_c[t] = diff[static_cast<size_t>(t) * HW + p];
            double md = 0.0, mad = 0.0;
            median_and_mad(col_c.data(), T, sc_c.data(), md, mad);
            const double scale = mad + 1e-4;
            const double inv_s = 1.0 / scale;
            // Self-calibrate per-pixel error scale if raw HDU1 proxy error is unscaled (>3x empirical MAD)
            std::vector<double> ec_tmp(T);
            for (int t = 0; t < T; ++t) ec_tmp[t] = static_cast<double>(err_cur[static_cast<size_t>(t) * HW + p]);
            const double err_med = median_inplace(ec_tmp.data(), T);
            const double err_inv_s = (err_med > 3.0 * scale) ? (1.0 / std::max(err_med, 1e-4)) : inv_s;
            for (int t = 0; t < T; ++t) {
                flux_all[static_cast<size_t>(t) * S + s_idx] = std::clamp((col_c[t] - md) * inv_s, -static_cast<double>(in->clip_sigma_a), static_cast<double>(in->clip_sigma_a));
                err_all[static_cast<size_t>(t) * S + s_idx] = std::clamp(static_cast<double>(err_cur[static_cast<size_t>(t) * HW + p]) * err_inv_s, 0.0, 10.0);
            }
            st_all[s_idx] = static_cast<float>(std::log1p(std::max(static_img[p], 0.0f)) / 10.0);
            out->coords[s_idx * 2 + 0] = static_cast<float>((x0 + dx) - cx_i);
            out->coords[s_idx * 2 + 1] = static_cast<float>((y0 + dy) - cy_i);
            out->is_outer[s_idx] = 0;
        }
    }

    // Outer 8 reference tokens (4 brightest comparison stars + sky + shift_x + shift_y + focus)
    std::vector<float> work_st(HW, -1e9f);
    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            const double r = std::hypot(x - tx, y - ty);
            if (r >= static_cast<double>(half) + 0.5 && r <= 7.8 && std::isfinite(static_img[y * W + x])) {
                work_st[y * W + x] = static_img[y * W + x];
            }
        }
    }
    struct Star { int x, y; float val; };
    std::vector<Star> stars;
    for (int k = 0; k < 4; ++k) {
        int best_p = -1;
        float bv = 15.0f;
        for (int p = 0; p < HW; ++p) if (work_st[p] > bv) { bv = work_st[p]; best_p = p; }
        if (best_p < 0) break;
        const int sy = best_p / W, sx = best_p % W;
        stars.push_back({sx, sy, bv});
        for (int dy = std::max(0, sy - 2); dy < std::min(H, sy + 3); ++dy)
            for (int dx = std::max(0, sx - 2); dx < std::min(W, sx + 3); ++dx) work_st[dy * W + dx] = -1e9f;
    }

    for (int k = 0; k < 8; ++k) {
        out->is_outer[S_core + k] = 1;
        out->coords[(S_core + k) * 2 + 0] = 0.0f;
        out->coords[(S_core + k) * 2 + 1] = 0.0f;
    }
    std::vector<std::vector<double>> focus_list;
    std::vector<double> s_psf, lc_s(T), lc_std(T);
    for (size_t k = 0; k < stars.size(); ++k) {
        const auto& st = stars[k];
        make_tess_epsf_2d(H, W, st.x, st.y, psf_sigma, 2, s_psf);
        double sn2 = 0.0;
        for (double v : s_psf) sn2 += v * v;
        const double inv_sn2 = 1.0 / std::max(sn2, 1e-9);
        for (int t = 0; t < T; ++t) {
            const double* rd = raw_diff.data() + static_cast<size_t>(t) * HW;
            double acc = 0.0;
            for (int p = 0; p < HW; ++p) acc += rd[p] * s_psf[p];
            lc_s[t] = acc * inv_sn2;
        }
        robust_standardize(lc_s.data(), T, in->clip_sigma_a, lc_std.data());
        for (int t = 0; t < T; ++t) flux_all[static_cast<size_t>(t) * S + S_core + k] = lc_std[t];
        st_all[S_core + k] = static_cast<float>(std::log1p(std::max(st.val, 0.0f)) / 10.0);
        out->coords[(S_core + k) * 2 + 0] = static_cast<float>(st.x - cx_i);
        out->coords[(S_core + k) * 2 + 1] = static_cast<float>(st.y - cy_i);

        std::vector<int> ring_p;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double r = std::hypot(x - st.x, y - st.y);
                if (r >= 1.3 && r <= 2.6) ring_p.push_back(y * W + x);
            }
        if (!ring_p.empty()) {
            const double denom = std::max(static_cast<double>(st.val), 20.0);
            std::vector<double> f_ts(T);
            for (int t = 0; t < T; ++t) {
                const double* rd = raw_diff.data() + static_cast<size_t>(t) * HW;
                double rm = 0.0;
                for (int p : ring_p) rm += rd[p];
                f_ts[t] = (rm / static_cast<double>(ring_p.size())) / denom - 0.25 * lc_s[t] / denom;
            }
            focus_list.push_back(std::move(f_ts));
        }
    }

    auto set_outer_ts = [&](int k, const double* arr) {
        robust_standardize(arr, T, in->clip_sigma_a, lc_std.data());
        for (int t = 0; t < T; ++t) flux_all[static_cast<size_t>(t) * S + S_core + k] = lc_std[t];
    };
    set_outer_ts(4, sky_ts.data());
    set_outer_ts(5, shift_x.data());
    set_outer_ts(6, shift_y.data());
    if (!focus_list.empty()) {
        std::vector<double> f_med(T), fb(focus_list.size());
        for (int t = 0; t < T; ++t) {
            for (size_t j = 0; j < focus_list.size(); ++j) fb[j] = focus_list[j][t];
            f_med[t] = median_inplace(fb.data(), static_cast<int>(fb.size()));
        }
        set_outer_ts(7, f_med.data());
    }
    out->coords[(S_core + 4) * 2 + 0] = 0.0f;  out->coords[(S_core + 4) * 2 + 1] = 0.0f;
    out->coords[(S_core + 5) * 2 + 0] = 6.0f;  out->coords[(S_core + 5) * 2 + 1] = 0.0f;
    out->coords[(S_core + 6) * 2 + 0] = 0.0f;  out->coords[(S_core + 6) * 2 + 1] = 6.0f;
    out->coords[(S_core + 7) * 2 + 0] = -6.0f; out->coords[(S_core + 7) * 2 + 1] = -6.0f;

    // Bin Stream A to L=128
    const double t0 = t_cur[0];
    const double t_span = std::max(static_cast<double>(in->sector_span_days), (t_cur[T - 1] - t0) + 1e-3);
    const double inv_edge_step = static_cast<double>(L) / t_span;

    std::vector<int> b_idx(T);
    std::vector<int> counts(L, 0);
    std::vector<double> t_sums(L, 0.0);
    for (int t = 0; t < T; ++t) {
        const double tr = t_cur[t] - t0;
        int bi = static_cast<int>(std::floor(tr * inv_edge_step));
        bi = std::clamp(bi, 0, L - 1);
        b_idx[t] = bi;
        counts[bi] += 1;
        t_sums[bi] += tr;
    }
    int n_ok = 0;
    for (int l = 0; l < L; ++l) n_ok += (counts[l] > 0);
    if (n_ok < 20) return 1;

    std::vector<double> sky_exc_log(T, 0.0);
    {
        std::vector<double> tmp = c0_v;
        const double p10 = percentile_inplace(tmp.data(), T, 10.0);
        for (int t = 0; t < T; ++t) {
            sky_exc_log[t] = std::clamp(std::log1p(std::max(c0_v[t] - p10, 0.0)) / 6.0, 0.0, 2.0);
        }
    }

    std::vector<double> f_sum(static_cast<size_t>(L) * S, 0.0);
    std::vector<double> e_sum(static_cast<size_t>(L) * S, 0.0);
    std::vector<double> orb_s(L, 0.0), sky_s(L, 0.0), sdt_s(L, 0.0), qp_s(L, 0.0), ep_s(L, 0.0);
    for (int t = 0; t < T; ++t) {
        const int bi = b_idx[t];
        const double* ft = flux_all.data() + static_cast<size_t>(t) * S;
        const double* et = err_all.data() + static_cast<size_t>(t) * S;
        double* fd = f_sum.data() + static_cast<size_t>(bi) * S;
        double* ed = e_sum.data() + static_cast<size_t>(bi) * S;
        for (int s = 0; s < S; ++s) { fd[s] += ft[s]; ed[s] += et[s]; }
        orb_s[bi] += std::clamp(orbit_prox[t], 0.0, 1.0);
        sky_s[bi] += sky_exc_log[t];
        sdt_s[bi] += sky_dt_log[t];
        qp_s[bi] += qual_prox[t];
        ep_s[bi] += edge_prox[t];
    }

    const size_t tok_sz = static_cast<size_t>(L) * S * F;
    std::memset(out->tok_a_pos, 0, sizeof(float) * tok_sz);
    std::memset(out->tok_a_neg, 0, sizeof(float) * tok_sz);

    for (int l = 0; l < L; ++l) {
        const bool ok = counts[l] > 0;
        out->mask[l] = ok ? 1.0f : 0.0f;
        out->times_bin[l] = ok ? static_cast<float>(t_sums[l] / counts[l])
                               : static_cast<float>((static_cast<double>(l) + 0.5) * t_span / static_cast<double>(L));
        const double inv_c = ok ? (1.0 / static_cast<double>(counts[l])) : 0.0;
        const float f4 = ok ? static_cast<float>(orb_s[l] * inv_c) : 0.0f;
        const float f5 = ok ? static_cast<float>(sky_s[l] * inv_c) : 0.0f;
        const float f6 = ok ? static_cast<float>(sdt_s[l] * inv_c) : 0.0f;
        const float f7 = ok ? static_cast<float>(qp_s[l] * inv_c) : 0.0f;
        const float f8 = ok ? static_cast<float>(ep_s[l] * inv_c) : 0.0f;
        const float f9 = ok ? static_cast<float>(det_geom) : 0.0f;

        for (int s = 0; s < S; ++s) {
            float* tp = out->tok_a_pos + (static_cast<size_t>(l) * S + s) * F;
            float* tn = out->tok_a_neg + (static_cast<size_t>(l) * S + s) * F;
            const float f0 = ok ? static_cast<float>(f_sum[static_cast<size_t>(l) * S + s] * inv_c) : 0.0f;
            const float f1 = ok ? static_cast<float>(e_sum[static_cast<size_t>(l) * S + s] * inv_c) : 0.0f;
            const float f2 = st_all[s];
            const float f3 = ok ? 1.0f : 0.0f;

            tp[0] = f0;  tn[0] = -f0;  // EXACT sign=-1 equivariance!
            tp[1] = f1;  tn[1] = f1;
            tp[2] = f2;  tn[2] = f2;
            tp[3] = f3;  tn[3] = f3;
            if (F >= 5) { tp[4] = f4; tn[4] = f4; }
            if (F >= 6) { tp[5] = f5; tn[5] = f5; }
            if (F >= 7) { tp[6] = f6; tn[6] = f6; }
            if (F >= 8) { tp[7] = f7; tn[7] = f7; }
            if (F >= 9) { tp[8] = f8; tn[8] = f8; }
            if (F >= 10) { tp[9] = f9; tn[9] = f9; }
        }
    }

    // 7. Stream B (L, 81, 3): Un-CPM diff-noise-normalized 9x9 core for BOTH sign=+1 and sign=-1!
    const double span_b = std::max(t_cur[T - 1] - t0, 1.0);
    std::vector<int> b_idx_b(T), cnt_b(L, 0);
    for (int t = 0; t < T; ++t) {
        const int bi = std::clamp(static_cast<int>(((t_cur[t] - t0) / span_b) * L), 0, L - 1);
        b_idx_b[t] = bi;
        cnt_b[bi] += 1;
    }
    std::vector<int> ok_bins;
    for (int l = 0; l < L; ++l) if (cnt_b[l] > 0) ok_bins.push_back(l);

    std::vector<double> d_bin(static_cast<size_t>(L) * S_core, 0.0);
    std::vector<double> r_bin(static_cast<size_t>(L) * S_core, 0.0);
    for (int t = 0; t < T; ++t) {
        const int bi = b_idx_b[t];
        const double* dt_fr = deshifted.data() + static_cast<size_t>(t) * HW;
        const double* rt_fr = raw_diff.data() + static_cast<size_t>(t) * HW;
        double* db = d_bin.data() + static_cast<size_t>(bi) * S_core;
        double* rb = r_bin.data() + static_cast<size_t>(bi) * S_core;
        for (int dy = 0; dy < cs; ++dy) {
            for (int dx = 0; dx < cs; ++dx) {
                const int s_i = dy * cs + dx;
                const int p = (y0 + dy) * W + (x0 + dx);
                db[s_i] += dt_fr[p];
                rb[s_i] += rt_fr[p];
            }
        }
    }
    for (int l : ok_bins) {
        const double inv_c = 1.0 / static_cast<double>(cnt_b[l]);
        for (int s = 0; s < S_core; ++s) {
            d_bin[static_cast<size_t>(l) * S_core + s] *= inv_c;
            r_bin[static_cast<size_t>(l) * S_core + s] *= inv_c;
        }
    }

    const size_t sb_sz = static_cast<size_t>(L) * S_core * 3;
    std::memset(out->tok_b_pos, 0, sizeof(float) * sb_sz);
    std::memset(out->tok_b_neg, 0, sizeof(float) * sb_sz);

    const int M = static_cast<int>(ok_bins.size());
    if (M >= 6) {
        std::vector<double> dv(M), rv(M), dd(M - 1), sc_m(M);
        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        for (int s = 0; s < S_core; ++s) {
            for (int i = 0; i < M; ++i) {
                dv[i] = d_bin[static_cast<size_t>(ok_bins[i]) * S_core + s];
                rv[i] = r_bin[static_cast<size_t>(ok_bins[i]) * S_core + s];
            }
            double med_d = 0.0, mad_d = 0.0;
            median_and_mad(dv.data(), M, sc_m.data(), med_d, mad_d);
            mad_d += 1e-3;
            for (int i = 0; i < M - 1; ++i) dd[i] = dv[i + 1] - dv[i];
            double med_dd = 0.0, mad_dd = 0.0;
            median_and_mad(dd.data(), M - 1, sc_m.data(), med_dd, mad_dd);
            const double sig_d = std::max(mad_dd * inv_sqrt2, 1e-2);
            const double inv_sd = 1.0 / sig_d;
            double med_r = 0.0, mad_r = 0.0;
            median_and_mad(rv.data(), M, sc_m.data(), med_r, mad_r);

            const float excess = static_cast<float>(std::clamp((mad_d / sig_d) - 1.0, 0.0, 10.0) / 5.0);
            for (int l = 0; l < L; ++l) {
                out->tok_b_pos[(static_cast<size_t>(l) * S_core + s) * 3 + 2] = excess;
                out->tok_b_neg[(static_cast<size_t>(l) * S_core + s) * 3 + 2] = excess;
            }
            for (int i = 0; i < M; ++i) {
                const int l = ok_bins[i];
                const float v0 = static_cast<float>(std::clamp((dv[i] - med_d) * inv_sd, -static_cast<double>(in->clip_sigma_b), static_cast<double>(in->clip_sigma_b)));
                const float v1 = static_cast<float>(std::clamp((rv[i] - med_r) * inv_sd, -static_cast<double>(in->clip_sigma_b), static_cast<double>(in->clip_sigma_b)));
                float* bp = out->tok_b_pos + (static_cast<size_t>(l) * S_core + s) * 3;
                float* bn = out->tok_b_neg + (static_cast<size_t>(l) * S_core + s) * 3;
                bp[0] = v0;  bn[0] = -v0;
                bp[1] = v1;  bn[1] = -v1;
            }
        }
    }

    // 8. Peak 3x3 deshifted aperture flux at (tx, ty)
    const int ix = std::clamp(static_cast<int>(std::llround(tx)), 1, W - 2);
    const int iy = std::clamp(static_cast<int>(std::llround(ty)), 1, H - 2);
    std::vector<double> f3(T);
    for (int t = 0; t < T; ++t) {
        const double* dt_fr = deshifted.data() + static_cast<size_t>(t) * HW;
        double acc = 0.0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) acc += dt_fr[(iy + dy) * W + (ix + dx)];
        f3[t] = acc;
    }
    std::vector<double> f3_a = f3, f3_b = f3;
    const double p95 = percentile_inplace(f3_a.data(), T, 95.0);
    const double p15 = percentile_inplace(f3_b.data(), T, 15.0);

    out->t0_btjd = t0;
    out->psf_sigma = psf_sigma;
    out->core_x0 = x0;
    out->core_y0 = y0;
    out->peak_flux_3x3_eps = static_cast<float>(std::max(p95 - p15, 1e-2));
    out->ok = 1;
    return 0;
}

int32_t extract_batch_dual(
    const AstroStage2CubeIn* inputs,
    AstroStage2CubeOut* outputs,
    int32_t n_cubes,
    int32_t n_threads
) {
    if (!inputs || !outputs || n_cubes <= 0) return -1;
    const int n_wk = std::max(1, std::min(static_cast<int>(n_threads > 0 ? n_threads : std::thread::hardware_concurrency()), static_cast<int>(n_cubes)));
    std::atomic<int32_t> next_i{0};

    auto worker = [&]() {
        while (true) {
            const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_cubes) break;
            extract_cube_dual(&inputs[i], &outputs[i]);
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
    return 0;
}

}  // namespace astro_fast::stage2
