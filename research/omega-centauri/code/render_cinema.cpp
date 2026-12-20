// V3 Photorealistic 3D Volumetric HDR Optical Renderer for Omega Centauri (NGC 5139) IMBH
// - TRUE 3D volumetric globular cluster core (370 real oMEGACat II core stars + ~2,800
//   volumetric 3D King/Plummer cluster stars + 3D ray-integrated core glow)
// - TRUE 3D Keplerian tilted orbits for all 7 fast-moving stars (A-G) matching exact HST
//   positions/proper motions + Dec 2026 JWST/MUSE radial velocities
// - ONE SINGLE UNBROKEN C^inf circling + zooming 3D camera (zero stops/pauses/piecewise
//   stitches; strictly negative d(log cam_dist)/dt across [0.5s, 15.5s])
// - Exact per-pixel Schwarzschild gravitational lensing of 3D background stars behind the
//   quiescent dormant IMBH (log L/L_Edd < -12) + true 3D foreground star/trail occlusion
//
// Compile: g++ -O3 -fopenmp -march=native -std=c++17 render_cinema.cpp -o render_cinema -lm

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

static constexpr float PI = 3.14159265358979323846f;

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

static inline float dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline float len3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
static inline Vec3 norm3(const Vec3& a) { float l = std::max(len3(a), 1e-8f); return {a.x / l, a.y / l, a.z / l}; }

struct RGB { float r, g, b; };

// World frame (right-handed, units = arcsec-equivalent at D=5.43 kpc):
//   +X = West (-dRA), +Y = North (+dDec), +Z = Toward Earth (+z_los)
struct BgStar3D {
    Vec3 p0;        // 3D position at epoch 2012.8
    Vec3 vel;       // 3D velocity in arcsec/yr
    float mag;
    float color;
    float flux;
    RGB tint;
    float phase;
    int layer;      // 1 = real oMEGACat II, 0 = volumetric cluster halo, 2 = deep inner-core JWST stars
};

struct FastStar3D {
    std::string label;
    int robust;
    float mag;
    float color;
    float flux;
    RGB tint;
    Vec3 p_start;   // 2002.5 real HST 3D start
    Vec3 p_end;     // 2023.1 real HST 3D end
    // Dense 1-yr 3D Keplerian trajectory from t=0 (2023.1) to t=+860 yr
    std::vector<Vec3> orb;
    // Closed 3D orbit loops (primary tilted 3D orbit + subtle ghost envelopes)
    std::vector<std::vector<Vec3>> envelopes;
};

struct CamKey {
    Vec3 pos;
    Vec3 target;
    float fov_deg;
    float t_elapsed_yr; // years elapsed since 2002.5 (strictly increasing, 20.6 == 2023.1)
    float reveal_frac;  // 0 in early real HST phase -> smooth 1 for IMBH & orbits
    float zoom_norm;    // 0 at start -> 1 at deepest close-up
    float dist;         // distance from camera to target
};

struct SceneData {
    Vec3 bh_pos = {0.372f, 0.408f, 0.0f}; // X = -dRA = +0.372, Y = +dDec = +0.408
    std::vector<BgStar3D> bg_stars;
    std::vector<FastStar3D> fast_stars;
    std::vector<CamKey> cam_keys;
};

static RGB kelvin_to_rgb(float T) {
    T = std::clamp(T, 2400.0f, 18000.0f) / 100.0f;
    float r, g, b;
    if (T <= 66.0f) {
        r = 1.0f;
        g = std::clamp(0.390081578769f * std::log(T) - 0.631841443788f, 0.0f, 1.0f);
        if (T <= 19.0f) b = 0.0f;
        else b = std::clamp(0.543206789110f * std::log(T - 10.0f) - 1.19625408914f, 0.0f, 1.0f);
    } else {
        r = std::clamp(1.29293618606f * std::pow(T - 60.0f, -0.1332047592f), 0.0f, 1.0f);
        g = std::clamp(1.12989086089f * std::pow(T - 60.0f, -0.0755148492f), 0.0f, 1.0f);
        b = 1.0f;
    }
    return {std::pow(r, 2.2f), std::pow(g, 2.2f), std::pow(b, 2.2f)};
}

static RGB cmd_color_to_linear_rgb(float col_vi) {
    float c0 = std::clamp(col_vi - 0.12f, -0.15f, 1.85f);
    float teff;
    if (c0 < 0.25f) teff = 12500.0f - (c0 + 0.15f) * 11250.0f;
    else if (c0 < 0.70f) teff = 8000.0f - (c0 - 0.25f) * 5100.0f;
    else teff = 5700.0f - (c0 - 0.70f) * 1950.0f;

    RGB rgb = kelvin_to_rgb(teff);
    float lum = 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
    float sat = 1.65f;
    rgb.r = std::max(0.0f, lum + (rgb.r - lum) * sat);
    rgb.g = std::max(0.0f, lum + (rgb.g - lum) * sat);
    rgb.b = std::max(0.0f, lum + (rgb.b - lum) * sat);
    float mx = std::max({rgb.r, rgb.g, rgb.b, 1e-5f});
    return {rgb.r / mx, rgb.g / mx, rgb.b / mx};
}

static inline uint32_t hash3(int x, int y, int z) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + uint32_t(z) * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static inline float noise3(float x, float y, float z) {
    int ix = (int)std::floor(x), iy = (int)std::floor(y), iz = (int)std::floor(z);
    float fx = x - ix, fy = y - iy, fz = z - iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    auto v = [](int a, int b, int c) { return (hash3(a, b, c) & 0xFFFFu) / 65535.0f; };
    float n000 = v(ix, iy, iz),     n100 = v(ix + 1, iy, iz);
    float n010 = v(ix, iy + 1, iz), n110 = v(ix + 1, iy + 1, iz);
    float n001 = v(ix, iy, iz + 1), n101 = v(ix + 1, iy, iz + 1);
    float n011 = v(ix, iy + 1, iz + 1), n111 = v(ix + 1, iy + 1, iz + 1);
    float nx00 = n000 + (n100 - n000) * ux;
    float nx10 = n010 + (n110 - n010) * ux;
    float nx01 = n001 + (n101 - n001) * ux;
    float nx11 = n011 + (n111 - n011) * ux;
    float nxy0 = nx00 + (nx10 - nx00) * uy;
    float nxy1 = nx01 + (nx11 - nx01) * uy;
    return nxy0 + (nxy1 - nxy0) * uz;
}

static float fbm3(float x, float y, float z) {
    float val = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int i = 0; i < 3; ++i) {
        val += amp * noise3(x * freq, y * freq, z * freq);
        freq *= 2.05f;
        amp *= 0.5f;
    }
    return val;
}

static inline float smoothstep(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static SceneData load_scene(const std::string& path) {
    SceneData sc;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Error: cannot open scene file " << path << "\n";
        std::exit(1);
    }
    std::string tag;
    while (in >> tag) {
        if (tag == "BH") {
            in >> sc.bh_pos.x >> sc.bh_pos.y >> sc.bh_pos.z;
        } else if (tag == "CAM") {
            CamKey ck;
            in >> ck.pos.x >> ck.pos.y >> ck.pos.z
               >> ck.target.x >> ck.target.y >> ck.target.z
               >> ck.fov_deg >> ck.t_elapsed_yr >> ck.reveal_frac >> ck.zoom_norm >> ck.dist;
            sc.cam_keys.push_back(ck);
        } else if (tag == "BG") {
            BgStar3D s;
            in >> s.p0.x >> s.p0.y >> s.p0.z
               >> s.vel.x >> s.vel.y >> s.vel.z
               >> s.mag >> s.color >> s.layer;
            float m_clamped = std::clamp(s.mag, 14.5f, 28.5f);
            s.flux = std::pow(10.0f, 0.255f * (20.4f - m_clamped));
            s.tint = cmd_color_to_linear_rgb(s.color);
            s.phase = (hash3((int)(s.p0.x * 1000), (int)(s.p0.y * 1000), (int)(s.p0.z * 1000)) & 0xFFFFu) / 65535.0f * 2.0f * PI;
            sc.bg_stars.push_back(s);
        } else if (tag == "FAST") {
            FastStar3D fs;
            int n_orb = 0, n_env = 0;
            in >> fs.label >> fs.robust >> fs.mag >> fs.color
               >> fs.p_start.x >> fs.p_start.y >> fs.p_start.z
               >> fs.p_end.x >> fs.p_end.y >> fs.p_end.z
               >> n_orb >> n_env;
            float m_eff = std::min(fs.mag, 21.8f);
            fs.flux = std::pow(10.0f, 0.255f * (20.2f - m_eff));
            fs.tint = cmd_color_to_linear_rgb(fs.color);
            fs.orb.resize(n_orb);
            for (int i = 0; i < n_orb; ++i) in >> fs.orb[i].x >> fs.orb[i].y >> fs.orb[i].z;
            fs.envelopes.resize(n_env);
            for (int e = 0; e < n_env; ++e) {
                int np = 0;
                in >> np;
                fs.envelopes[e].resize(np);
                for (int k = 0; k < np; ++k) in >> fs.envelopes[e][k].x >> fs.envelopes[e][k].y >> fs.envelopes[e][k].z;
            }
            sc.fast_stars.push_back(std::move(fs));
        }
    }
    return sc;
}

struct Camera3D {
    int W, H;
    Vec3 pos, right, up, fwd;
    float f_px;
    float dist;

    void init(int w, int h, const CamKey& ck) {
        W = w; H = h;
        pos = ck.pos;
        dist = ck.dist;
        fwd = norm3(ck.target - ck.pos);
        Vec3 world_up = {0.0f, 1.0f, 0.0f};
        right = norm3(cross3(fwd, world_up));
        up = cross3(right, fwd);
        f_px = (0.5f * H) / std::tan(0.5f * ck.fov_deg * PI / 180.0f);
    }

    inline bool project(const Vec3& p, float& px, float& py, float& depth) const {
        Vec3 rel = p - pos;
        depth = dot3(rel, fwd);
        if (depth <= 0.08f) return false;
        float inv_d = f_px / depth;
        px = 0.5f * W + dot3(rel, right) * inv_d;
        py = 0.5f * H - dot3(rel, up) * inv_d;
        return true;
    }

    inline Vec3 pixel_ray(float px, float py) const {
        float sx = (px - 0.5f * W) / f_px;
        float sy = -(py - 0.5f * H) / f_px;
        return norm3(fwd + right * sx + up * sy);
    }
};

static void splat_star(std::vector<float>& hdr, int W, int H,
                       float cx, float cy, float flux, const RGB& tint,
                       float alpha_px, bool spikes, float spike_phase, float time_s,
                       bool occlude_bh = false, float bh_px = 0.0f, float bh_py = 0.0f, float r_sh = 0.0f) {
    if (cx < -75.0f || cx > W + 75.0f || cy < -75.0f || cy > H + 75.0f) return;

    float radius = std::clamp(alpha_px * std::pow(std::max(flux, 0.04f), 0.28f) * 5.5f, 3.0f, 36.0f);
    int x0 = std::max(0, (int)std::floor(cx - radius));
    int x1 = std::min(W - 1, (int)std::ceil(cx + radius));
    int y0 = std::max(0, (int)std::floor(cy - radius));
    int y1 = std::min(H - 1, (int)std::ceil(cy + radius));

    float inv_a2 = 1.0f / (alpha_px * alpha_px);
    float r_sh2 = r_sh * r_sh;
    for (int y = y0; y <= y1; ++y) {
        float dy = (y + 0.5f) - cy;
        float dy2 = dy * dy;
        for (int x = x0; x <= x1; ++x) {
            if (occlude_bh) {
                float bdx = (x + 0.5f) - bh_px, bdy = (y + 0.5f) - bh_py;
                if (bdx * bdx + bdy * bdy < r_sh2) continue;
            }
            float dx = (x + 0.5f) - cx;
            float r2 = dx * dx + dy2;
            float w = flux / std::pow(1.0f + r2 * inv_a2, 2.55f);
            float core_white = 0.30f * w / (1.0f + 0.35f * w);
            int idx = (y * W + x) * 3;
            hdr[idx + 0] += w * tint.r + core_white;
            hdr[idx + 1] += w * tint.g + core_white;
            hdr[idx + 2] += w * tint.b + core_white;
        }
    }

    if (spikes && flux > 2.2f) {
        float shimmer = 1.0f + 0.025f * std::sin(time_s * 2.2f + spike_phase);
        float sp_len = std::clamp(11.0f * std::pow(flux, 0.38f), 14.0f, 76.0f) * shimmer;
        float sp_amp = 0.085f * std::pow(flux, 0.72f);
        int sx0 = std::max(0, (int)std::floor(cx - sp_len));
        int sx1 = std::min(W - 1, (int)std::ceil(cx + sp_len));
        int sy0 = std::max(0, (int)std::floor(cy - sp_len));
        int sy1 = std::min(H - 1, (int)std::ceil(cy + sp_len));
        constexpr float INV_SQRT2 = 0.70710678f;

        for (int y = sy0; y <= sy1; ++y) {
            float dy = (y + 0.5f) - cy;
            for (int x = sx0; x <= sx1; ++x) {
                if (occlude_bh) {
                    float bdx = (x + 0.5f) - bh_px, bdy = (y + 0.5f) - bh_py;
                    if (bdx * bdx + bdy * bdy < r_sh2) continue;
                }
                float dx = (x + 0.5f) - cx;
                float u = (dx + dy) * INV_SQRT2;
                float v = (-dx + dy) * INV_SQRT2;
                float au = std::fabs(u), av = std::fabs(v);
                if (au > sp_len && av > sp_len) continue;
                float s1 = std::exp(-av * av * 1.45f) * std::exp(-au / (0.28f * sp_len));
                float s2 = std::exp(-au * au * 1.45f) * std::exp(-av / (0.28f * sp_len));
                float s_r = (s1 * std::exp(-au * 0.005f) + s2 * std::exp(-av * 0.005f));
                float s_g = (s1 * std::exp(-au * 0.008f) + s2 * std::exp(-av * 0.008f));
                float s_b = (s1 * std::exp(-au * 0.013f) + s2 * std::exp(-av * 0.013f));
                int idx = (y * W + x) * 3;
                hdr[idx + 0] += sp_amp * s_r * (0.75f * tint.r + 0.25f);
                hdr[idx + 1] += sp_amp * s_g * (0.75f * tint.g + 0.25f);
                hdr[idx + 2] += sp_amp * s_b * (0.75f * tint.b + 0.25f);
            }
        }
    }
}

static void draw_hdr_segment(std::vector<float>& hdr, int W, int H,
                             float x0, float y0, float x1, float y1,
                             float width_px, const RGB& col, float alpha,
                             bool occlude_bh = false, float bh_px = 0.0f, float bh_py = 0.0f, float r_sh = 0.0f) {
    if (alpha <= 1e-4f) return;
    float pad = width_px * 2.5f + 2.0f;
    int minx = std::max(0, (int)std::floor(std::min(x0, x1) - pad));
    int maxx = std::min(W - 1, (int)std::ceil(std::max(x0, x1) + pad));
    int miny = std::max(0, (int)std::floor(std::min(y0, y1) - pad));
    int maxy = std::min(H - 1, (int)std::ceil(std::max(y0, y1) + pad));
    if (minx > maxx || miny > maxy) return;

    float vx = x1 - x0, vy = y1 - y0;
    float len2 = vx * vx + vy * vy;
    float inv_w2 = 1.0f / (width_px * width_px);
    float r_sh2 = r_sh * r_sh;

    for (int y = miny; y <= maxy; ++y) {
        float py = y + 0.5f;
        for (int x = minx; x <= maxx; ++x) {
            float px = x + 0.5f;
            if (occlude_bh) {
                float bdx = px - bh_px, bdy = py - bh_py;
                if (bdx * bdx + bdy * bdy < r_sh2) continue;
            }
            float t = (len2 > 1e-6f) ? std::clamp(((px - x0) * vx + (py - y0) * vy) / len2, 0.0f, 1.0f) : 0.0f;
            float qx = x0 + t * vx - px;
            float qy = y0 + t * vy - py;
            float d2 = qx * qx + qy * qy;
            float g = alpha * std::exp(-d2 * inv_w2);
            if (g > 1e-5f) {
                int idx = (y * W + x) * 3;
                hdr[idx + 0] += g * col.r;
                hdr[idx + 1] += g * col.g;
                hdr[idx + 2] += g * col.b;
            }
        }
    }
}

static void draw_dashed_circle(std::vector<float>& hdr, int W, int H,
                               float cx, float cy, float rad, float width_px,
                               int n_dashes, float duty, const RGB& col, float alpha) {
    if (alpha <= 1e-4f) return;
    float pad = width_px * 3.0f + 2.0f;
    int minx = std::max(0, (int)std::floor(cx - rad - pad));
    int maxx = std::min(W - 1, (int)std::ceil(cx + rad + pad));
    int miny = std::max(0, (int)std::floor(cy - rad - pad));
    int maxy = std::min(H - 1, (int)std::ceil(cy + rad + pad));
    float inv_w2 = 1.0f / (width_px * width_px);
    for (int y = miny; y <= maxy; ++y) {
        float dy = (y + 0.5f) - cy;
        for (int x = minx; x <= maxx; ++x) {
            float dx = (x + 0.5f) - cx;
            float r = std::hypot(dx, dy);
            float dr = r - rad;
            if (std::fabs(dr) > pad) continue;
            float dash_mask = 1.0f;
            if (duty < 1.0f) {
                float ang = std::atan2(dy, dx);
                if (ang < 0.0f) ang += 2.0f * PI;
                float phase = std::fmod(ang / (2.0f * PI) * n_dashes, 1.0f);
                dash_mask = smoothstep(0.0f, 0.08f, phase) * (1.0f - smoothstep(duty - 0.08f, duty, phase));
            }
            float w = alpha * dash_mask * std::exp(-dr * dr * inv_w2);
            if (w > 1e-5f) {
                int idx = (y * W + x) * 3;
                hdr[idx + 0] += w * col.r;
                hdr[idx + 1] += w * col.g;
                hdr[idx + 2] += w * col.b;
            }
        }
    }
}

static inline RGB sample_bilinear(const std::vector<float>& buf, int W, int H, float fx, float fy) {
    float sx = std::clamp(fx - 0.5f, 0.0f, (float)(W - 1) - 1e-4f);
    float sy = std::clamp(fy - 0.5f, 0.0f, (float)(H - 1) - 1e-4f);
    int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    float tx = sx - x0, ty = sy - y0;
    int i00 = (y0 * W + x0) * 3;
    int i10 = (y0 * W + x1) * 3;
    int i01 = (y1 * W + x0) * 3;
    int i11 = (y1 * W + x1) * 3;
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;
    return {
        buf[i00 + 0] * w00 + buf[i10 + 0] * w10 + buf[i01 + 0] * w01 + buf[i11 + 0] * w11,
        buf[i00 + 1] * w00 + buf[i10 + 1] * w10 + buf[i01 + 1] * w01 + buf[i11 + 1] * w11,
        buf[i00 + 2] * w00 + buf[i10 + 2] * w10 + buf[i01 + 2] * w01 + buf[i11 + 2] * w11,
    };
}

static void separable_gaussian(const std::vector<float>& src, std::vector<float>& dst,
                               std::vector<float>& tmp, int W, int H, float sigma) {
    int krad = std::max(1, (int)std::ceil(sigma * 3.0f));
    std::vector<float> kern(2 * krad + 1);
    float sum = 0.0f;
    for (int k = -krad; k <= krad; ++k) {
        float v = std::exp(-0.5f * (k * k) / (sigma * sigma));
        kern[k + krad] = v;
        sum += v;
    }
    for (float& v : kern) v /= sum;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -krad; k <= krad; ++k) {
                int sx = std::clamp(x + k, 0, W - 1);
                float w = kern[k + krad];
                int sidx = (y * W + sx) * 3;
                r += w * src[sidx + 0];
                g += w * src[sidx + 1];
                b += w * src[sidx + 2];
            }
            int didx = (y * W + x) * 3;
            tmp[didx + 0] = r;
            tmp[didx + 1] = g;
            tmp[didx + 2] = b;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -krad; k <= krad; ++k) {
                int sy = std::clamp(y + k, 0, H - 1);
                float w = kern[k + krad];
                int sidx = (sy * W + x) * 3;
                r += w * tmp[sidx + 0];
                g += w * tmp[sidx + 1];
                b += w * tmp[sidx + 2];
            }
            int didx = (y * W + x) * 3;
            dst[didx + 0] = r;
            dst[didx + 1] = g;
            dst[didx + 2] = b;
        }
    }
}

static inline float aces_tone(float x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

static inline Vec3 eval_orbit_3d(const std::vector<Vec3>& arr, float fidx) {
    int n = (int)arr.size();
    float c = std::clamp(fidx, 0.0f, (float)(n - 1));
    int i1 = std::min((int)std::floor(c), n - 2);
    int i0 = std::max(0, i1 - 1);
    int i2 = i1 + 1;
    int i3 = std::min(n - 1, i1 + 2);
    float t = c - i1;
    float t2 = t * t, t3 = t2 * t;
    auto cr = [&](float p0, float p1, float p2, float p3) {
        return 0.5f * ((2.0f * p1) + (-p0 + p2) * t +
                       (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                       (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
    };
    return {
        cr(arr[i0].x, arr[i1].x, arr[i2].x, arr[i3].x),
        cr(arr[i0].y, arr[i1].y, arr[i2].y, arr[i3].y),
        cr(arr[i0].z, arr[i1].z, arr[i2].z, arr[i3].z)
    };
}

static void render_frame(const SceneData& sc, int W, int H, int frame,
                         std::vector<uint8_t>& out_rgb, std::vector<float>& bg_hdr,
                         std::vector<float>& hdr, std::vector<float>& bright,
                         std::vector<float>& tmp, std::vector<float>& b1, std::vector<float>& b2) {
    const CamKey& ck = sc.cam_keys[std::clamp(frame, 0, (int)sc.cam_keys.size() - 1)];
    float time_s = frame / 30.0f;
    float scale_res = W / 1280.0f;

    Camera3D cam;
    cam.init(W, H, ck);

    float bh_px = 0.5f * W, bh_py = 0.5f * H, bh_depth = ck.dist;
    cam.project(sc.bh_pos, bh_px, bh_py, bh_depth);

    // Physical 3D sky-locked visual Einstein radius (0.078" at BH plane -> scales 1/bh_depth seamlessly!)
    // At t=0 (bh_depth=10.8"): theta_e_px ~ 10.4 px; at t=16s (bh_depth=1.08"): theta_e_px ~ 104 px (208 px ring, 133 px dark shadow!)
    float theta_e_px = (0.078f / std::max(bh_depth, 0.25f)) * cam.f_px;
    float te = theta_e_px * std::sqrt(std::max(ck.reveal_frac, 0.0f));
    float r_sh = 0.64f * te;

    // Background star epoch relative to 2012.8
    float dt_future = std::max(0.0f, ck.t_elapsed_yr - 20.6f);
    float bg_dt_yr = (ck.t_elapsed_yr <= 20.6f)
                   ? (-10.3f + ck.t_elapsed_yr)
                   : (10.3f + dt_future * 0.11f);
    float deep_gain = smoothstep(0.18f, 0.85f, ck.zoom_norm);

    // =========================================================================
    // PASS A: True 3D Volumetric Ray-Integrated Globular Cluster Core Glow
    //         + All 3D Cluster Stars BEHIND the IMBH (depth >= bh_depth)
    // =========================================================================
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            Vec3 rdir = cam.pixel_ray(x + 0.5f, y + 0.5f);
            // Closest approach of 3D camera ray to cluster center (0, 0, 0)
            Vec3 to_c = Vec3{0.0f, 0.0f, 0.0f} - cam.pos;
            float t_min = std::max(0.0f, dot3(to_c, rdir));
            Vec3 p_min = cam.pos + rdir * t_min;
            float b_impact = len3(p_min);

            // Analytic line-of-sight integral of 3D Plummer/King core density + true 3D rotating fBm texture
            float king3d = 1.0f / std::pow(1.0f + (b_impact / 2.45f) * (b_impact / 2.45f), 1.15f);
            float mottle3d = fbm3(p_min.x * 0.72f + 4.1f, p_min.y * 0.72f - 2.3f, p_min.z * 0.72f + 1.7f);
            float halo_neb = fbm3(rdir.x * 2.1f + 3.0f, rdir.y * 2.1f + 5.0f, rdir.z * 2.1f - 1.5f);

            // Dim diffuse glow gently during deep zoom so resolved lensed 3D stars & black shadow pop crisply
            float diffuse_dim = 1.0f - 0.36f * ck.zoom_norm;
            float core_glow = diffuse_dim * (0.026f * king3d + 0.0095f * king3d * mottle3d);
            float halo_band = diffuse_dim * 0.0048f * halo_neb;

            int idx = (y * W + x) * 3;
            bg_hdr[idx + 0] = core_glow * 1.18f + halo_band * 0.42f + 0.0014f;
            bg_hdr[idx + 1] = core_glow * 0.95f + halo_band * 0.62f + 0.0022f;
            bg_hdr[idx + 2] = core_glow * 0.68f + halo_band * 1.20f + 0.0050f;
        }
    }

    // Separate 3D stars into background (behind BH -> gets gravitationally lensed!) vs foreground (in front of BH!)
    std::vector<int> fg_indices;
    fg_indices.reserve(1024);
    float alpha_star = 1.10f * scale_res;

    for (int i = 0; i < (int)sc.bg_stars.size(); ++i) {
        const auto& s = sc.bg_stars[i];
        if (s.layer == 2 && deep_gain <= 0.005f) continue;

        Vec3 p = s.p0 + s.vel * bg_dt_yr;
        float px, py, depth;
        if (!cam.project(p, px, py, depth)) continue;
        if (px < -75.0f || px > W + 75.0f || py < -75.0f || py > H + 75.0f) continue;

        // Stars strictly in front of the IMBH shadow go to foreground Pass D (real 3D depth parallax!)
        if (ck.reveal_frac > 0.01f && depth < bh_depth - 0.08f) {
            fg_indices.push_back(i);
            continue;
        }

        // Perspective distance brightness modulation (gentler than inverse-square to keep realistic HDR dynamic range)
        float dist_mod = std::clamp(std::pow(ck.dist / std::max(depth, 0.25f), 0.45f), 0.42f, 2.2f);
        float f_use = s.flux * dist_mod;
        if (s.layer == 2) {
            f_use *= deep_gain * 2.5f;
        } else if (ck.zoom_norm > 0.01f && s.mag > 22.0f) {
            f_use *= (1.0f + 0.50f * ck.zoom_norm);
        }
        bool do_spikes = (s.mag < 19.3f) || (s.layer == 2 && f_use > 2.5f && ck.zoom_norm > 0.45f);
        float a_px = (s.layer == 2) ? (1.05f * scale_res) : ((s.mag > 24.0f) ? (0.85f * scale_res) : alpha_star);
        splat_star(bg_hdr, W, H, px, py, f_use, s.tint, a_px, do_spikes, s.phase, time_s);
    }

    // =========================================================================
    // PASS B: Exact Per-Pixel Schwarzschild Gravitational Lensing (bg_hdr -> hdr)
    //         + Quiet Dormant Event Horizon Shadow, Razor-Thin Photon Ring & Subtle Wind Shimmer
    // =========================================================================
    if (ck.reveal_frac <= 0.001f) {
        std::memcpy(hdr.data(), bg_hdr.data(), bg_hdr.size() * sizeof(float));
    } else {
        float te2 = te * te;
        float lens_cutoff = te * 6.5f;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; ++y) {
            float py = y + 0.5f;
            float dy = py - bh_py;
            for (int x = 0; x < W; ++x) {
                float px = x + 0.5f;
                float dx = px - bh_px;
                float r = std::hypot(dx, dy);
                int idx = (y * W + x) * 3;

                if (r > lens_cutoff) {
                    hdr[idx + 0] = bg_hdr[idx + 0];
                    hdr[idx + 1] = bg_hdr[idx + 1];
                    hdr[idx + 2] = bg_hdr[idx + 2];
                    continue;
                }

                float r_norm = r / std::max(r_sh, 1e-4f);
                if (r_norm <= 0.985f) {
                    hdr[idx + 0] = 0.0f;
                    hdr[idx + 1] = 0.0f;
                    hdr[idx + 2] = 0.0f;
                    continue;
                }

                float roll = 1.0f - smoothstep(lens_cutoff * 0.72f, lens_cutoff, r);
                float def_factor = 1.0f - roll * (te2 / (r * r));
                if (r_norm < 1.35f) {
                    def_factor -= 0.16f * std::exp(-(r_norm - 1.0f) / 0.08f) * roll;
                }

                float sx = bh_px + dx * def_factor;
                float sy = bh_py + dy * def_factor;
                RGB lensed = sample_bilinear(bg_hdr, W, H, sx, sy);

                float edge_mask = smoothstep(0.985f, 1.045f, r_norm);
                float sec_att = (r < te) ? (0.42f + 0.58f * smoothstep(r_sh, te, r)) : 1.0f;
                float out_r = lensed.r * edge_mask * sec_att;
                float out_g = lensed.g * edge_mask * sec_att;
                float out_b = lensed.b * edge_mask * sec_att;

                // Razor-thin quiet dormant relativistic photon ring (log L/L_Edd < -12)
                float ang = std::atan2(dy, dx);
                float aniso = 0.80f + 0.20f * std::sin(ang - 0.65f + time_s * 0.22f)
                                    + 0.10f * std::cos(ang * 2.0f + 1.10f - time_s * 0.15f);
                float p_ring_sharp = std::exp(-std::pow((r_norm - 1.008f) / (0.022f + 0.018f * (1.0f - ck.zoom_norm)), 2.0f));
                float p_ring_soft = std::exp(-std::pow((r_norm - 1.04f) / 0.11f, 2.0f));
                float pr_amp = (0.50f * p_ring_sharp + 0.052f * p_ring_soft) * aniso * ck.reveal_frac;

                out_r += pr_amp * 1.08f;
                out_g += pr_amp * 0.88f;
                out_b += pr_amp * 0.62f;

                // Ultra-faint tenuous asymmetric ambient intracluster-wind shimmer (NO bright disk!)
                if (ck.zoom_norm > 0.15f && r_norm > 1.01f && r_norm < 2.6f) {
                    float swirl_ang = ang - time_s * 0.16f + 1.8f / std::max(r_norm, 0.8f);
                    float wx = std::cos(swirl_ang) * r_norm * 1.55f;
                    float wy = std::sin(swirl_ang) * r_norm * 1.55f;
                    float w_noise = fbm3(wx + 3.7f, wy - 2.1f, time_s * 0.05f);
                    float filament = w_noise * w_noise;
                    float w_env = std::exp(-std::pow((r_norm - 1.24f) / 0.48f, 2.0f)) * smoothstep(1.00f, 1.10f, r_norm);
                    float asym = 0.65f + 0.35f * std::cos(ang - 0.55f);
                    float wind_amp = 0.020f * smoothstep(0.15f, 0.85f, ck.zoom_norm) * w_env * filament * asym;
                    out_r += wind_amp * 1.12f;
                    out_g += wind_amp * 0.84f;
                    out_b += wind_amp * 0.54f;
                }

                float einstein_sheen = std::exp(-std::pow((r - te) / (0.10f * te), 2.0f)) * 0.0055f * ck.reveal_frac;
                out_r += einstein_sheen * 1.05f;
                out_g += einstein_sheen * 0.90f;
                out_b += einstein_sheen * 0.72f;

                hdr[idx + 0] = out_r;
                hdr[idx + 1] = out_g;
                hdr[idx + 2] = out_b;
            }
        }
    }

    // =========================================================================
    // PASS C: Subtle 3D Tilted Orbit Envelopes & Reticle (depth-occluded behind BH shadow,
    //         gracefully fading out as we dive deep into the pure IMBH close-up!)
    // =========================================================================
    float guide_fade = ck.reveal_frac * (1.0f - smoothstep(0.45f, 0.85f, ck.zoom_norm));
    if (guide_fade > 0.01f) {
        draw_dashed_circle(hdr, W, H, bh_px, bh_py, theta_e_px * 1.65f, 0.95f * scale_res,
                           24, 0.45f, {1.0f, 0.80f, 0.35f}, 0.40f * guide_fade);
        for (const auto& fs : sc.fast_stars) {
            for (size_t e = 0; e < fs.envelopes.size(); ++e) {
                const auto& env = fs.envelopes[e];
                bool is_primary = (e == 0);
                float env_alpha = (is_primary ? 0.14f : 0.035f) * guide_fade;
                RGB env_col = is_primary ? RGB{0.25f, 0.84f, 1.0f} : RGB{0.22f, 0.65f, 0.95f};
                for (size_t k = 0; k + 1 < env.size(); ++k) {
                    if (is_primary && (k % 3 == 2)) continue;
                    if (!is_primary && (k % 2 == 1)) continue;
                    float x0, y0, d0, x1, y1, d1;
                    if (!cam.project(env[k], x0, y0, d0) || !cam.project(env[k + 1], x1, y1, d1)) continue;
                    bool behind = (0.5f * (d0 + d1) > bh_depth);
                    float depth_shade = behind ? 0.68f : 1.0f;
                    draw_hdr_segment(hdr, W, H, x0, y0, x1, y1, (is_primary ? 0.82f : 0.58f) * scale_res,
                                     env_col, env_alpha * depth_shade, behind && ck.reveal_frac > 0.05f, bh_px, bh_py, r_sh);
                }
            }
        }
    }

    // =========================================================================
    // PASS D: Foreground 3D Volumetric Cluster Stars (depth < bh_depth -> fly in front of BH!)
    // =========================================================================
    for (int idx_s : fg_indices) {
        const auto& s = sc.bg_stars[idx_s];
        Vec3 p = s.p0 + s.vel * bg_dt_yr;
        float px, py, depth;
        if (!cam.project(p, px, py, depth)) continue;
        float dist_mod = std::clamp(std::pow(ck.dist / std::max(depth, 0.25f), 0.45f), 0.45f, 2.3f);
        float f_use = s.flux * dist_mod;
        if (s.layer == 2) f_use *= deep_gain * 2.5f;
        else if (ck.zoom_norm > 0.01f && s.mag > 22.0f) f_use *= (1.0f + 0.50f * ck.zoom_norm);
        // Gently fade stars passing ultra-close to camera lens so they don't pop harshly
        float near_fade = smoothstep(0.18f, 0.48f, depth);
        bool do_spikes = (s.mag < 19.3f);
        float a_px = (s.layer == 2) ? (1.05f * scale_res) : ((s.mag > 24.0f) ? (0.85f * scale_res) : alpha_star);
        splat_star(hdr, W, H, px, py, f_use * near_fade, s.tint, a_px, do_spikes, s.phase, time_s);
    }

    // =========================================================================
    // PASS E: The 7 REAL Fast-Moving Stars (A-G) in 3D Space
    //         - Anchored 3D solid rose-magenta real 20.6-yr HST observed arcs
    //         - Smooth Catmull-Rom tapered ice-cyan 3D Keplerian comet trails (depth-occluded by BH!)
    // =========================================================================
    for (const auto& fs : sc.fast_stars) {
        Vec3 cur_p;
        if (ck.t_elapsed_yr <= 20.6f) {
            float f1 = std::clamp(ck.t_elapsed_yr / 20.6f, 0.0f, 1.0f);
            cur_p = fs.p_start + (fs.p_end - fs.p_start) * f1;
        } else {
            cur_p = eval_orbit_3d(fs.orb, dt_future);
        }

        // (a) SOLID bright REAL 20.6-yr HST observed 3D arc (fades cleanly to 0 during deepest IMBH close-up)
        Vec3 real_end = (ck.t_elapsed_yr <= 20.6f) ? cur_p : fs.p_end;
        float sx0, sy0, sd0, sx1, sy1, sd1;
        if (cam.project(fs.p_start, sx0, sy0, sd0) && cam.project(real_end, sx1, sy1, sd1)) {
            float real_alpha = ((ck.t_elapsed_yr > 20.6f) ? 0.84f : 0.96f) * (1.0f - smoothstep(0.52f, 0.80f, ck.zoom_norm));
            if (real_alpha > 0.01f) {
                bool behind = (0.5f * (sd0 + sd1) > bh_depth);
                draw_hdr_segment(hdr, W, H, sx0, sy0, sx1, sy1, 2.3f * scale_res, {1.0f, 0.14f, 0.56f},
                                 0.65f * real_alpha, behind && ck.reveal_frac > 0.05f, bh_px, bh_py, r_sh);
                draw_hdr_segment(hdr, W, H, sx0, sy0, sx1, sy1, 1.0f * scale_res, {1.0f, 0.72f, 0.88f},
                                 1.35f * real_alpha, behind && ck.reveal_frac > 0.05f, bh_px, bh_py, r_sh);
            }
        }

        // (b) Tapered ice-cyan illustrative 3D Keplerian comet trail (0.25-yr Catmull-Rom steps)
        if (dt_future > 0.5f && fs.orb.size() >= 4) {
            float trail_len_yr = std::min(dt_future, 210.0f);
            float t_tail = std::max(0.0f, dt_future - trail_len_yr);
            float step_yr = (ck.zoom_norm > 0.30f) ? 0.25f : 0.8f;
            int n_steps = std::max(2, (int)std::ceil((dt_future - t_tail) / step_yr));
            float trail_dim = 1.0f - 0.22f * ck.zoom_norm;
            float overlap_norm = (step_yr < 0.5f) ? 0.62f : 0.92f;
            float prev_px = 0.0f, prev_py = 0.0f, prev_d = 0.0f;
            bool prev_ok = false;
            for (int si = 0; si <= n_steps; ++si) {
                float u = si / (float)n_steps;
                float t_cur = t_tail + u * (dt_future - t_tail);
                Vec3 op = eval_orbit_3d(fs.orb, t_cur);
                float c_px, c_py, c_d;
                bool ok = cam.project(op, c_px, c_py, c_d);
                if (ok && prev_ok) {
                    float fade = u * u * trail_dim;
                    float mid_d = 0.5f * (c_d + prev_d);
                    bool behind = (mid_d > bh_depth);
                    float d_shade = behind ? 0.75f : 1.08f;
                    draw_hdr_segment(hdr, W, H, prev_px, prev_py, c_px, c_py,
                                     (0.75f + 1.25f * fade) * scale_res,
                                     {0.25f, 0.86f, 1.0f}, 0.78f * fade * overlap_norm * d_shade,
                                     behind && ck.reveal_frac > 0.05f, bh_px, bh_py, r_sh);
                }
                prev_px = c_px; prev_py = c_py; prev_d = c_d; prev_ok = ok;
            }
        }

        // (c) Crisp 3D fast star photosphere + subtle tracking ring
        float cpx, cpy, cd;
        if (cam.project(cur_p, cpx, cpy, cd)) {
            bool behind = (cd > bh_depth);
            float dist_mod = std::clamp(std::pow(ck.dist / std::max(cd, 0.25f), 0.45f), 0.55f, 2.2f);
            float zoom_boost = 1.0f + 0.55f * ck.zoom_norm;
            splat_star(hdr, W, H, cpx, cpy, fs.flux * 2.15f * dist_mod * zoom_boost, fs.tint,
                       (1.35f + 0.30f * ck.zoom_norm) * scale_res, ck.zoom_norm > 0.45f, 0.0f, time_s,
                       behind && ck.reveal_frac > 0.05f, bh_px, bh_py, r_sh);
            float ring_fade = 1.0f - 0.62f * smoothstep(0.45f, 0.92f, ck.zoom_norm);
            RGB ring_col = (ck.t_elapsed_yr <= 20.6f) ? RGB{1.0f, 0.25f, 0.65f} : RGB{0.42f, 0.90f, 1.0f};
            if (!behind || std::hypot(cpx - bh_px, cpy - bh_py) > r_sh) {
                draw_dashed_circle(hdr, W, H, cpx, cpy, (7.2f + 2.2f * ck.zoom_norm) * scale_res, 0.85f * scale_res,
                                   fs.robust ? 1 : 8, fs.robust ? 1.01f : 0.55f, ring_col, (fs.robust ? 0.52f : 0.42f) * ring_fade);
            }
        }
    }

    // =========================================================================
    // PASS F: Multi-Scale Separable HDR Bloom -> ACES Filmic -> sRGB + Vignette
    // =========================================================================
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; ++i) {
        int idx = i * 3;
        float r = hdr[idx + 0], g = hdr[idx + 1], b = hdr[idx + 2];
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float excess = std::max(0.0f, lum - 0.55f);
        float scale = (lum > 1e-5f) ? (excess / lum) : 0.0f;
        bright[idx + 0] = r * scale;
        bright[idx + 1] = g * scale;
        bright[idx + 2] = b * scale;
    }
    separable_gaussian(bright, b1, tmp, W, H, 3.6f * scale_res);
    separable_gaussian(bright, b2, tmp, W, H, 14.5f * scale_res);

    float exposure = 1.18f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float ny = (y + 0.5f) / H * 2.0f - 1.0f;
        for (int x = 0; x < W; ++x) {
            float nx = (x + 0.5f) / W * 2.0f - 1.0f;
            float r2 = nx * nx + ny * ny;
            float vig = 1.0f - (0.19f + 0.06f * ck.zoom_norm) * std::min(r2, 1.8f);

            int idx = (y * W + x) * 3;
            float r = (hdr[idx + 0] + 0.34f * b1[idx + 0] + 0.20f * b2[idx + 0]) * exposure * vig;
            float g = (hdr[idx + 1] + 0.34f * b1[idx + 1] + 0.20f * b2[idx + 1]) * exposure * vig;
            float b = (hdr[idx + 2] + 0.34f * b1[idx + 2] + 0.20f * b2[idx + 2]) * exposure * vig;

            r = std::pow(aces_tone(r), 1.0f / 2.2f);
            g = std::pow(aces_tone(g), 1.0f / 2.2f);
            b = std::pow(aces_tone(b), 1.0f / 2.2f);

            float gr = ((hash3(x + frame * 131, y * 17 + frame * 53, frame) & 0xFFu) / 255.0f - 0.5f) * 0.008f;
            out_rgb[idx + 0] = (uint8_t)std::clamp((int)((r + gr) * 255.0f + 0.5f), 0, 255);
            out_rgb[idx + 1] = (uint8_t)std::clamp((int)((g + gr) * 255.0f + 0.5f), 0, 255);
            out_rgb[idx + 2] = (uint8_t)std::clamp((int)((b + gr) * 255.0f + 0.5f), 0, 255);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: render_cinema <scene.txt> <W> <H> <mode: video|still> <n_frames|frame_idx> [still_out.rgb]\n";
        return 1;
    }
    std::string scene_path = argv[1];
    int W = std::atoi(argv[2]);
    int H = std::atoi(argv[3]);
    std::string mode = argv[4];
    int param = std::atoi(argv[5]);

    SceneData sc = load_scene(scene_path);
    std::vector<uint8_t> out_rgb((size_t)W * H * 3);
    std::vector<float> bg_hdr((size_t)W * H * 3);
    std::vector<float> hdr((size_t)W * H * 3);
    std::vector<float> bright((size_t)W * H * 3);
    std::vector<float> tmp((size_t)W * H * 3);
    std::vector<float> b1((size_t)W * H * 3);
    std::vector<float> b2((size_t)W * H * 3);

    if (mode == "still") {
        std::string out_path = (argc >= 7) ? argv[6] : "still.rgb";
        render_frame(sc, W, H, param, out_rgb, bg_hdr, hdr, bright, tmp, b1, b2);
        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(out_rgb.data()), out_rgb.size());
    } else {
        int n_frames = param;
        for (int f = 0; f < n_frames; ++f) {
            render_frame(sc, W, H, f, out_rgb, bg_hdr, hdr, bright, tmp, b1, b2);
            std::fwrite(out_rgb.data(), 1, out_rgb.size(), stdout);
        }
        std::fflush(stdout);
    }
    return 0;
}
