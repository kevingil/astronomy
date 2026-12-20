// ============================================================================
// Gaia DR4 Dormant Black Hole Zoo — Authentic Hubble/Gaia Optical Engine (v6)
// ============================================================================
// C++17 + OpenMP visible-light photographic renderer matching Omega Centauri's
// exact Hubble/Gaia deep-field optical look:
//   - Warm golden-ivory unresolved star-cloud glow melting into obsidian space
//   - 42,000 crisp 3D celestial-sphere stars splatted with Omega Centauri's
//     exact Moffat PSF (alpha=1.08 px, beta=2.55, white hot core) and true
//     chromatic 45-degree 4-point Hubble WFC3/UVIS diffraction spikes on ~80
//     brightest field stars per viewport
//   - Natural pinpoint companion stars during Phase 1 (ZERO spotlight blotch!)
//     smoothly gaining gentle prominence only as we zoom into Phase 2
//   - Exact analytic primary + secondary Schwarzschild gravitational lensing
//     around the pitch-black dormant BH shadow (invisible in Phase 1; crisp
//     and dramatic in Phase 2)
//   - Whisper-thin 3D Campbell orbits & subtle Solar System scale rings in
//     Phase 2 (ZERO pink neon bloom — crisp non-bloomed astrometric tracks &
//     finder rings are composited post-tonemap in Pillow!)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

static constexpr float PI = 3.14159265358979323846f;
static constexpr float TWO_PI = 6.28318530717958647692f;
static constexpr float INV_SQRT2 = 0.70710678118654752440f;

struct Vec3 {
    float x, y, z;
    Vec3(float a = 0, float b = 0, float c = 0) : x(a), y(b), z(c) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length2(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(length2(v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return (l > 1e-12f) ? v / l : Vec3(0, 0, 1);
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uniform() { return (next_u64() >> 40) * (1.0f / 16777216.0f); }
};

inline uint32_t hash3(int x, int y, int z) {
    uint32_t h = (uint32_t)(x * 374761393 + y * 668265263 + z * 2147483647);
    h = (h ^ (h >> 13)) * 1274126177U;
    return h ^ (h >> 16);
}
inline float vnoise3(float x, float y, float z) {
    int ix = (int)std::floor(x), iy = (int)std::floor(y), iz = (int)std::floor(z);
    float fx = x - ix, fy = y - iy, fz = z - iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    auto g = [&](int dx, int dy, int dz) {
        return (hash3(ix + dx, iy + dy, iz + dz) & 0xFFFF) * (1.0f / 65535.0f);
    };
    float c00 = g(0,0,0) + ux * (g(1,0,0) - g(0,0,0));
    float c10 = g(0,1,0) + ux * (g(1,1,0) - g(0,1,0));
    float c01 = g(0,0,1) + ux * (g(1,0,1) - g(0,0,1));
    float c11 = g(0,1,1) + ux * (g(1,1,1) - g(0,1,1));
    float c0 = c00 + uy * (c10 - c00);
    float c1 = c01 + uy * (c11 - c01);
    return c0 + uz * (c1 - c0);
}
inline float fbm3(Vec3 p, int octaves = 3) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < octaves; ++i) {
        v += a * vnoise3(p.x, p.y, p.z);
        p = p * 2.03f + Vec3(17.1f, 31.7f, 11.3f);
        a *= 0.5f;
    }
    return v;
}

// Normalized Planck blackbody tint (saturated slightly like Omega Centauri HST CMD colors)
Vec3 blackbody_tint(float temp_k) {
    float t = clampf(temp_k, 2400.0f, 25000.0f) * 0.01f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 1.0f;
        g = clampf(0.39008158f * std::log(t) - 0.63184144f, 0.0f, 1.0f);
    } else {
        r = clampf(1.29293618f * std::pow(t - 60.0f, -0.13320476f), 0.0f, 1.0f);
        g = clampf(1.12989086f * std::pow(t - 60.0f, -0.07551485f), 0.0f, 1.0f);
    }
    if (t >= 66.0f) b = 1.0f;
    else if (t <= 19.0f) b = 0.0f;
    else b = clampf(0.54320679f * std::log(t - 10.0f) - 1.19625409f, 0.0f, 1.0f);

    Vec3 c(std::pow(r, 2.2f), std::pow(g, 2.2f), std::pow(b, 2.2f));
    float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    float sat = 1.45f;
    c.x = std::max(0.0f, lum + (c.x - lum) * sat);
    c.y = std::max(0.0f, lum + (c.y - lum) * sat);
    c.z = std::max(0.0f, lum + (c.z - lum) * sat);
    float mx = std::max({c.x, c.y, c.z, 1e-5f});
    return c / mx;
}

// ============================================================================
// 42,000-Star Photographic Hubble/Gaia Sky Catalog (Matches Omega Centauri!)
// ============================================================================
struct FieldStar {
    Vec3 dir;
    Vec3 tint;
    float flux;
    float alpha_px;
    bool spikes;
    float phase;
};

struct StarCatalog {
    std::vector<FieldStar> stars;

    void build(uint64_t seed) {
        Rng rng(seed);
        // 68,000 subtle, powdery ESA Gaia Galactic-disk pinpoint stars (ZERO bright Hubble crosses
        // competing with the foreground Gaia DR4 companion stars & orbital curves!)
        const int N = 68000;
        stars.reserve(N);
        for (int k = 0; k < N; ++k) {
            Vec3 d;
            if (rng.uniform() < 0.62f) {
                float phi = rng.uniform() * TWO_PI - PI;
                float u1 = std::max(1e-6f, rng.uniform());
                float u2 = rng.uniform();
                float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(TWO_PI * u2) * 0.34f;
                z = clampf(z, -0.99f, 0.99f);
                float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                Vec3 gd(r * std::cos(phi), z, r * std::sin(phi));
                float ct = std::cos(0.48f), st = std::sin(0.48f);
                d = Vec3(gd.x, ct * gd.y - st * gd.z, st * gd.y + ct * gd.z);
            } else {
                float z = 2.0f * rng.uniform() - 1.0f;
                float phi = rng.uniform() * TWO_PI - PI;
                float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                d = Vec3(r * std::cos(phi), z, r * std::sin(phi));
            }
            d = normalize(d);

            // Fine, subtle, low-contrast Gaia Galactic-disk stellar population (no huge bright blobs!)
            float u = rng.uniform();
            float mag = 24.8f - 6.2f * std::pow(u, 2.8f);
            float flux = std::pow(10.0f, 0.24f * (20.1f - clampf(mag, 17.8f, 25.5f)));
            flux = std::min(flux, 1.15f);

            // ESA Gaia Milky Way disk palette: warm dusty amber/gold stars + soft blue OB patches
            float ut = rng.uniform();
            float temp;
            if (ut < 0.38f) temp = 3500.0f + rng.uniform() * 1100.0f;       // warm K/M bronze-amber
            else if (ut < 0.72f) temp = 4600.0f + rng.uniform() * 1500.0f;  // G/F soft warm ivory
            else if (ut < 0.88f) temp = 6400.0f + rng.uniform() * 2400.0f;  // A neutral white
            else temp = 9800.0f + rng.uniform() * 8000.0f;                  // B cool sapphire-indigo

            FieldStar fs;
            fs.dir = d;
            fs.tint = blackbody_tint(temp);
            fs.flux = flux;
            fs.alpha_px = (mag > 22.8f) ? 0.56f : 0.74f;
            fs.spikes = false;  // Keep background velvety & spike-free like ESA Gaia's Milky Way map!
            fs.phase = rng.uniform() * TWO_PI;
            stars.push_back(fs);
        }
    }
};

struct OrbitPoint {
    Vec3 p;
    float alpha;
};

struct StarBody {
    Vec3 pos;
    float flux;
    float alpha_px;
    float temp_k;
    int do_spikes;
    float orbit_alpha;
    float wake_boost;
    int is_dashed_orbit;
    Vec3 trail_color;
    std::vector<Vec3> orbit_pts;
    std::vector<OrbitPoint> wake_pts;
};

struct FrameDesc {
    int width = 1280;
    int height = 720;
    float time_sec = 0.0f;
    float fov_deg = 36.0f;
    Vec3 cam_pos, cam_target, cam_up;
    Vec3 bh_pos;
    float bh_shadow_r = 0.05f;
    float bh_einstein_r = 0.22f;
    float bh_reveal = 0.0f;
    float ref_ring_alpha = 0.0f;
    float zoom_norm = 0.0f;
    std::vector<StarBody> stars;
};

struct Camera {
    Vec3 pos, fwd, right, up;
    float tan_half_fov, aspect;
    int w, h;

    Camera(const FrameDesc& fd) {
        pos = fd.cam_pos;
        fwd = normalize(fd.cam_target - fd.cam_pos);
        right = normalize(cross(fwd, fd.cam_up));
        up = cross(right, fwd);
        tan_half_fov = std::tan(0.5f * fd.fov_deg * PI / 180.0f);
        w = fd.width; h = fd.height;
        aspect = (float)w / (float)h;
    }

    bool project(const Vec3& p, float& sx, float& sy, float& depth) const {
        Vec3 rel = p - pos;
        depth = dot(rel, fwd);
        if (depth <= 0.05f) return false;
        float x_cam = dot(rel, right) / (depth * tan_half_fov * aspect);
        float y_cam = dot(rel, up) / (depth * tan_half_fov);
        sx = (0.5f + 0.5f * x_cam) * w;
        sy = (0.5f - 0.5f * y_cam) * h;
        return true;
    }

    bool project_dir(const Vec3& dir, float& sx, float& sy) const {
        float dz = dot(dir, fwd);
        if (dz <= 0.15f) return false;
        float x_cam = dot(dir, right) / (dz * tan_half_fov * aspect);
        float y_cam = dot(dir, up) / (dz * tan_half_fov);
        sx = (0.5f + 0.5f * x_cam) * w;
        sy = (0.5f - 0.5f * y_cam) * h;
        return true;
    }
};

// Omega Centauri's EXACT Moffat PSF + Chromatic 45-degree Hubble WFC3/UVIS Diffraction Spikes!
static void splat_hubble_star(
    std::vector<Vec3>& hdr, const std::vector<uint8_t>& shadow_mask,
    int W, int H, float cx, float cy, float flux, const Vec3& tint,
    float alpha_px, bool spikes, float phase, float time_s,
    float stretch_tan = 1.0f, float tan_x = 1.0f, float tan_y = 0.0f
) {
    if (cx < -75.0f || cx > W + 75.0f || cy < -75.0f || cy > H + 75.0f) return;

    float radius = clampf(alpha_px * std::pow(std::max(flux, 0.04f), 0.28f) * 5.0f * std::max(1.0f, stretch_tan), 3.0f, 34.0f);
    int x0 = std::max(0, (int)std::floor(cx - radius));
    int x1 = std::min(W - 1, (int)std::ceil(cx + radius));
    int y0 = std::max(0, (int)std::floor(cy - radius));
    int y1 = std::min(H - 1, (int)std::ceil(cy + radius));

    float inv_a2 = 1.0f / (alpha_px * alpha_px);
    float inv_s2 = 1.0f / (stretch_tan * stretch_tan);
    float rad_x = -tan_y, rad_y = tan_x;

    for (int y = y0; y <= y1; ++y) {
        float dy = (y + 0.5f) - cy;
        for (int x = x0; x <= x1; ++x) {
            if (shadow_mask[y * W + x]) continue;
            float dx = (x + 0.5f) - cx;
            float r2;
            if (stretch_tan > 1.05f) {
                float dt = dx * tan_x + dy * tan_y;
                float dr = dx * rad_x + dy * rad_y;
                r2 = dt * dt * inv_s2 + dr * dr;
            } else {
                r2 = dx * dx + dy * dy;
            }
            float w = flux / std::pow(1.0f + r2 * inv_a2, 2.55f);
            float core_white = 0.30f * w / (1.0f + 0.35f * w);
            hdr[y * W + x] += Vec3(w * tint.x + core_white,
                                   w * tint.y + core_white,
                                   w * tint.z + core_white);
        }
    }

    // Crisp chromatic 45-degree diagonal 4-point Hubble spikes (exact Omega Centauri formula!)
    if (spikes && flux > 2.2f && stretch_tan < 1.6f) {
        float shimmer = 1.0f + 0.022f * std::sin(time_s * 2.1f + phase);
        float sp_len = clampf(11.0f * std::pow(flux, 0.37f), 14.0f, 68.0f) * shimmer;
        float sp_amp = 0.082f * std::pow(flux, 0.70f);
        int sx0 = std::max(0, (int)std::floor(cx - sp_len));
        int sx1 = std::min(W - 1, (int)std::ceil(cx + sp_len));
        int sy0 = std::max(0, (int)std::floor(cy - sp_len));
        int sy1 = std::min(H - 1, (int)std::ceil(cy + sp_len));

        for (int y = sy0; y <= sy1; ++y) {
            float dy = (y + 0.5f) - cy;
            for (int x = sx0; x <= sx1; ++x) {
                if (shadow_mask[y * W + x]) continue;
                float dx = (x + 0.5f) - cx;
                float u = (dx + dy) * INV_SQRT2;
                float v = (-dx + dy) * INV_SQRT2;
                float au = std::fabs(u), av = std::fabs(v);
                if (au > sp_len && av > sp_len) continue;
                float s1 = std::exp(-av * av * 1.45f) * std::exp(-au / (0.28f * sp_len));
                float s2 = std::exp(-au * au * 1.45f) * std::exp(-av / (0.28f * sp_len));
                float s_r = s1 * std::exp(-au * 0.005f) + s2 * std::exp(-av * 0.005f);
                float s_g = s1 * std::exp(-au * 0.008f) + s2 * std::exp(-av * 0.008f);
                float s_b = s1 * std::exp(-au * 0.013f) + s2 * std::exp(-av * 0.013f);
                hdr[y * W + x] += Vec3(
                    sp_amp * s_r * (0.75f * tint.x + 0.25f),
                    sp_amp * s_g * (0.75f * tint.y + 0.25f),
                    sp_amp * s_b * (0.75f * tint.z + 0.25f)
                );
            }
        }
    }
}

void draw_aa_segment(
    std::vector<Vec3>& hdr, const std::vector<float>& zbuf,
    int w, int h, float x0, float y0, float z0,
    float x1, float y1, float z1,
    const Vec3& color, float width_px, float ref_depth
) {
    float dx = x1 - x0, dy = y1 - y0;
    float len = std::hypot(dx, dy);
    if (len < 1e-3f) return;
    if ((x0 < -40 && x1 < -40) || (x0 > w + 40 && x1 > w + 40) ||
        (y0 < -40 && y1 < -40) || (y0 > h + 40 && y1 > h + 40)) return;
    int min_x = std::max(0, (int)std::floor(std::min(x0, x1) - width_px - 2));
    int max_x = std::min(w - 1, (int)std::ceil(std::max(x0, x1) + width_px + 2));
    int min_y = std::max(0, (int)std::floor(std::min(y0, y1) - width_px - 2));
    int max_y = std::min(h - 1, (int)std::ceil(std::max(y0, y1) + width_px + 2));
    float inv_l2 = 1.0f / (len * len);
    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            float px = x + 0.5f - x0, py = y + 0.5f - y0;
            float t = clampf((px * dx + py * dy) * inv_l2, 0.0f, 1.0f);
            float z_seg = z0 + t * (z1 - z0);
            if (z_seg > zbuf[y * w + x]) continue;
            float depth_cue = clampf(ref_depth / std::max(0.1f, z_seg), 0.55f, 1.35f);
            float dist = std::hypot(px - t * dx, py - t * dy);
            float cov = std::exp(-0.5f * (dist * dist) / (width_px * width_px));
            if (cov > 0.01f) hdr[y * w + x] += color * (cov * depth_cue);
        }
    }
}

void gaussian_blur_hdr(const std::vector<Vec3>& src, std::vector<Vec3>& dst, int w, int h, float sigma) {
    int rad = std::max(1, (int)std::ceil(sigma * 2.5f));
    std::vector<float> kern(2 * rad + 1);
    float sum = 0.0f;
    for (int i = -rad; i <= rad; ++i) {
        float val = std::exp(-0.5f * (i * i) / (sigma * sigma));
        kern[i + rad] = val;
        sum += val;
    }
    for (float& k : kern) k /= sum;

    std::vector<Vec3> tmp(w * h);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const Vec3* row = &src[y * w];
        Vec3* out = &tmp[y * w];
        for (int x = 0; x < w; ++x) {
            Vec3 acc(0, 0, 0);
            for (int k = -rad; k <= rad; ++k) {
                int xx = x + k;
                if (xx < 0) xx = 0; else if (xx >= w) xx = w - 1;
                acc += row[xx] * kern[k + rad];
            }
            out[x] = acc;
        }
    }
    dst.resize(w * h);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        Vec3* out = &dst[y * w];
        for (int x = 0; x < w; ++x) {
            Vec3 acc(0, 0, 0);
            for (int k = -rad; k <= rad; ++k) {
                int yy = y + k;
                if (yy < 0) yy = 0; else if (yy >= h) yy = h - 1;
                acc += tmp[yy * w + x] * kern[k + rad];
            }
            out[x] = acc;
        }
    }
}

void downsample_2x(const std::vector<Vec3>& src, int w, int h, std::vector<Vec3>& dst, int& dw, int& dh) {
    dw = w / 2; dh = h / 2;
    dst.resize(dw * dh);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            int sx = 2 * x, sy = 2 * y;
            dst[y * dw + x] = (src[sy * w + sx] + src[sy * w + sx + 1]
                             + src[(sy + 1) * w + sx] + src[(sy + 1) * w + sx + 1]) * 0.25f;
        }
    }
}

inline Vec3 sample_bilinear(const std::vector<Vec3>& img, int w, int h, float u, float v) {
    float fx = u * w - 0.5f, fy = v * h - 0.5f;
    int x0 = (int)clampf(std::floor(fx), 0.0f, (float)(w - 1));
    int y0 = (int)clampf(std::floor(fy), 0.0f, (float)(h - 1));
    int x1 = std::min(w - 1, x0 + 1), y1 = std::min(h - 1, y0 + 1);
    float tx = clampf(fx - x0, 0.0f, 1.0f), ty = clampf(fy - y0, 0.0f, 1.0f);
    Vec3 c0 = img[y0 * w + x0] * (1.0f - tx) + img[y0 * w + x1] * tx;
    Vec3 c1 = img[y1 * w + x0] * (1.0f - tx) + img[y1 * w + x1] * tx;
    return c0 * (1.0f - ty) + c1 * ty;
}

inline Vec3 aces_tonemap(const Vec3& c) {
    auto f = [](float x) {
        x = std::max(0.0f, x);
        return clampf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
    };
    return Vec3(f(c.x), f(c.y), f(c.z));
}

// ============================================================================
// Render Authentic Photographic Hubble/Gaia Frame (v6)
// ============================================================================
void render_frame(const StarCatalog& cat, const FrameDesc& fd, std::vector<uint8_t>& rgb_out) {
    const int W = fd.width, H = fd.height;
    Camera cam(fd);
    std::vector<Vec3> hdr(W * H, Vec3(0, 0, 0));
    std::vector<float> zbuf(W * H, 1e9f);
    std::vector<uint8_t> bh_shadow_mask(W * H, 0);

    Vec3 cam_to_bh = fd.bh_pos - cam.pos;
    float d_bh = length(cam_to_bh);

    // 1. ESA Gaia Milky Way Galactic-Disk Tapestry (Warm dusty bronze/sepia stellar clouds,
    //    cool slate-blue OB regions, subtle H-II knots & dark dust lanes — matching ESA Gaia maps!)
    //    + Dormant BH Shadow, Photon Ring & Live Dust-Field Gravitational Lensing!
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        float ndc_y = 1.0f - 2.0f * (y + 0.5f) / H;
        for (int x = 0; x < W; ++x) {
            float ndc_x = 2.0f * (x + 0.5f) / W - 1.0f;
            Vec3 rd = normalize(cam.fwd + cam.right * (ndc_x * cam.tan_half_fov * cam.aspect)
                                        + cam.up * (ndc_y * cam.tan_half_fov));

            // Optional Schwarzschild deflection of background Milky Way tapestry around the dormant BH!
            Vec3 rd_sky = rd;
            float pr_glow = 0.0f;
            if (fd.bh_reveal > 0.005f) {
                float t_ca = dot(cam_to_bh, rd);
                Vec3 closest = cam.pos + rd * std::max(0.0f, t_ca);
                Vec3 perp = closest - fd.bh_pos;
                float b = length(perp);
                if (t_ca > 0.0f && b < fd.bh_shadow_r) {
                    float r_norm = b / fd.bh_shadow_r;
                    float inner_lip = smoothstep(0.92f, 1.0f, r_norm) * 0.16f;
                    Vec3 sh_col = Vec3(0.95f, 0.80f, 0.58f) * inner_lip;
                    // Smooth fade into pure dark BH shadow
                    hdr[y * W + x] = sh_col * fd.bh_reveal;
                    if (fd.bh_reveal > 0.25f) {
                        zbuf[y * W + x] = dot(rd * t_ca, cam.fwd);
                        bh_shadow_mask[y * W + x] = 1;
                    }
                    continue;
                } else if (t_ca > 0.0f && b < fd.bh_einstein_r * 6.5f) {
                    float alpha_def = (fd.bh_einstein_r * fd.bh_einstein_r * fd.bh_reveal) / (b * b + 0.0001f);
                    alpha_def = std::min(alpha_def, 0.72f);
                    rd_sky = normalize(rd - normalize(perp) * (alpha_def * (b / std::max(d_bh, 0.2f))));
                    if (b < fd.bh_einstein_r * 3.0f) {
                        float pr_x = (b - fd.bh_shadow_r * 1.04f) / (fd.bh_shadow_r * 0.070f);
                        pr_glow = std::exp(-0.5f * pr_x * pr_x) * 0.68f * fd.bh_reveal;
                    }
                }
            }

            // Evaluate 3D domain-warped ESA Gaia Milky Way spiral dust & unresolved starfield
            float ct = std::cos(0.48f), st = std::sin(0.48f);
            Vec3 gdir(rd_sky.x, ct * rd_sky.y - st * rd_sky.z, st * rd_sky.y + ct * rd_sky.z);

            float warp1 = fbm3(gdir * 3.8f + Vec3(1.7f, -2.1f, 0.9f), 3);
            float warp2 = fbm3(gdir * 7.6f + Vec3(-3.4f, 1.2f, 2.8f), 3);
            Vec3 q = gdir * 6.2f + Vec3(warp1 * 1.35f, warp2 * 0.95f, -warp1 * 1.10f);

            float cloud_warm = fbm3(q + Vec3(2.3f, 0.5f, -1.7f), 4);
            float cloud_blue = fbm3(q * 0.85f + Vec3(-4.1f, 3.2f, 1.9f), 3);
            float fine_grain = fbm3(gdir * 34.0f + Vec3(warp2 * 2.1f, -warp1 * 1.8f, 0.6f), 3);
            float dust_lane  = fbm3(gdir * 5.2f + Vec3(warp1 * 1.8f, warp2 * 1.4f, -2.5f), 4);
            float hii_knot   = fbm3(gdir * 16.5f + Vec3(5.3f, -4.2f, 2.7f), 3);

            // Subtle Galactic-disk banding (present across full sky, richest along spiral band)
            float band = 0.52f + 0.48f * std::exp(-gdir.y * gdir.y / 0.34f);
            // Dark molecular dust rifts carving realistic Gaia-map contrast
            float dust_att = 1.0f - 0.64f * smoothstep(0.48f, 0.78f, dust_lane);
            // Unresolved powdery star-cloud texture
            float tex = (0.58f + 0.52f * cloud_warm) * (0.76f + 0.48f * fine_grain) * band * dust_att;
            float ob_patch = smoothstep(0.46f, 0.82f, cloud_blue) * band * dust_att;
            float hii = smoothstep(0.70f, 0.88f, hii_knot) * smoothstep(0.38f, 0.72f, dust_lane) * band;

            // Keep velvety dark-key exposure (~0.025..0.055 HDR) so foreground stars & orbits shine!
            float gain = 0.044f * (1.0f - 0.14f * fd.zoom_norm);
            Vec3 bg(
                gain * (tex * 1.08f + ob_patch * 0.24f + hii * 1.55f) + 0.0022f,
                gain * (tex * 0.86f + ob_patch * 0.36f + hii * 0.38f) + 0.0024f,
                gain * (tex * 0.78f + ob_patch * 0.74f + hii * 0.44f) + 0.0038f
            );

            if (pr_glow > 0.0f) {
                bg += Vec3(0.96f, 0.80f, 0.56f) * pr_glow;
            }
            hdr[y * W + x] = bg;
        }
    }

    // 2. Splat 42,000 Crisp Hubble/Gaia Field Stars + Analytic Primary/Secondary Einstein Lensing
    float bh_sx = 0.0f, bh_sy = 0.0f, bh_z = d_bh;
    bool bh_on_screen = cam.project(fd.bh_pos, bh_sx, bh_sy, bh_z);
    float px_per_rad = (0.5f * H) / cam.tan_half_fov;
    float theta_E_px = (fd.bh_einstein_r / std::max(0.1f, bh_z)) * px_per_rad;
    float theta_sh_px = (fd.bh_shadow_r / std::max(0.1f, bh_z)) * px_per_rad;

    for (const auto& fs : cat.stars) {
        float sx, sy;
        if (!cam.project_dir(fs.dir, sx, sy)) continue;
        if (sx < -75.0f || sx > W + 75.0f || sy < -75.0f || sy > H + 75.0f) continue;

        if (fd.bh_reveal > 0.02f && bh_on_screen) {
            float dx = sx - bh_sx;
            float dy = sy - bh_sy;
            float beta = std::hypot(dx, dy);
            float tE = theta_E_px * std::sqrt(fd.bh_reveal);
            if (beta < tE * 8.5f && tE > 2.5f) {
                float ux = (beta > 1e-4f) ? (dx / beta) : 1.0f;
                float uy = (beta > 1e-4f) ? (dy / beta) : 0.0f;
                float u = beta / tE;
                float sq = std::sqrt(u * u + 4.0f);
                // Primary lensed image (tangentially stretched into Einstein arc!)
                float th_p = 0.5f * (beta + tE * sq);
                float stretch_p = clampf(th_p / std::max(beta, tE * 0.25f), 1.0f, 5.2f);
                float mag_p = clampf(0.5f + (u * u + 2.0f) / (2.0f * std::max(u, 0.15f) * sq), 1.0f, 3.2f);
                splat_hubble_star(hdr, bh_shadow_mask, W, H, bh_sx + ux * th_p, bh_sy + uy * th_p,
                                  fs.flux * mag_p, fs.tint, fs.alpha_px, fs.spikes, fs.phase, fd.time_sec,
                                  stretch_p, -uy, ux);

                // Secondary lensed counter-image on opposite side of BH shadow
                float th_m = 0.5f * (tE * sq - beta);
                if (th_m > theta_sh_px * 1.03f && u < 2.6f) {
                    float mag_m = clampf((u * u + 2.0f) / (2.0f * std::max(u, 0.18f) * sq) - 0.5f, 0.0f, 2.2f);
                    if (mag_m > 0.06f) {
                        float stretch_m = clampf(th_m / std::max(beta, tE * 0.25f), 1.0f, 4.5f);
                        splat_hubble_star(hdr, bh_shadow_mask, W, H, bh_sx - ux * th_m, bh_sy - uy * th_m,
                                          fs.flux * mag_m, fs.tint, fs.alpha_px, false, fs.phase, fd.time_sec,
                                          stretch_m, -uy, ux);
                    }
                }
                continue;
            }
        }

        splat_hubble_star(hdr, bh_shadow_mask, W, H, sx, sy, fs.flux, fs.tint, fs.alpha_px,
                          fs.spikes, fs.phase, fd.time_sec);
    }

    // 3. Subtle Dashed Solar System Reference Rings (ONLY in Phase 2: 0.0 during Phase 1!)
    if (fd.ref_ring_alpha > 0.002f) {
        const float ref_radii[3] = {1.0f, 5.204f, 9.537f};
        const float ref_scales[3] = {0.16f, 0.13f, 0.11f};
        const int ref_dashes[3] = {40, 76, 112};
        for (int r_i = 0; r_i < 3; ++r_i) {
            float R = ref_radii[r_i];
            int nd = ref_dashes[r_i];
            Vec3 rcol = Vec3(0.42f, 0.58f, 0.80f) * (ref_scales[r_i] * fd.ref_ring_alpha);
            for (int k = 0; k < nd; ++k) {
                float a0 = (k + 0.18f) * TWO_PI / nd;
                float a1 = (k + 0.58f) * TWO_PI / nd;
                Vec3 p0(R * std::cos(a0), 0.0f, R * std::sin(a0));
                Vec3 p1(R * std::cos(a1), 0.0f, R * std::sin(a1));
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(p0, x0, y0, z0) && cam.project(p1, x1, y1, z1)) {
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, rcol, 0.58f, d_bh);
                }
            }
        }
    }

    // 4. Whisper-Thin Golden Dashed Lensing Reticle around Dormant BH (ONLY in Phase 2!)
    if (fd.bh_reveal > 0.01f && bh_on_screen) {
        float r_px = clampf(theta_E_px * 1.12f, 15.0f, 110.0f);
        const int N_DASH = 36;
        Vec3 rcol = Vec3(0.92f, 0.78f, 0.52f) * (0.24f * fd.bh_reveal);
        for (int k = 0; k < N_DASH; ++k) {
            float a0 = (k + 0.22f) * TWO_PI / N_DASH;
            float a1 = (k + 0.56f) * TWO_PI / N_DASH;
            float x0 = bh_sx + r_px * std::cos(a0), y0 = bh_sy + r_px * std::sin(a0);
            float x1 = bh_sx + r_px * std::cos(a1), y1 = bh_sy + r_px * std::sin(a1);
            draw_aa_segment(hdr, zbuf, W, H, x0, y0, bh_z * 0.99f, x1, y1, bh_z * 0.99f, rcol, 0.56f, d_bh);
        }
    }

    // 5. Whisper-Thin 3D Campbell Orbital Curves & Tapered Comet Wakes (ONLY in Phase 2!)
    for (const auto& sb : fd.stars) {
        if (sb.orbit_alpha > 0.002f && sb.orbit_pts.size() >= 2) {
            Vec3 ocol = sb.trail_color * sb.orbit_alpha;
            for (size_t i = 0; i < sb.orbit_pts.size(); ++i) {
                if (sb.is_dashed_orbit && ((i % 6) >= 4)) continue;
                const Vec3& p0 = sb.orbit_pts[i];
                const Vec3& p1 = sb.orbit_pts[(i + 1) % sb.orbit_pts.size()];
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(p0, x0, y0, z0) && cam.project(p1, x1, y1, z1)) {
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, ocol, 0.55f, d_bh);
                }
            }
        }
        if (sb.wake_boost > 0.002f && sb.wake_pts.size() >= 2) {
            for (size_t i = 0; i + 1 < sb.wake_pts.size(); ++i) {
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(sb.wake_pts[i].p, x0, y0, z0) &&
                    cam.project(sb.wake_pts[i + 1].p, x1, y1, z1)) {
                    float a = 0.5f * (sb.wake_pts[i].alpha + sb.wake_pts[i + 1].alpha);
                    float lw = 0.54f + 0.72f * a;
                    Vec3 wcol = sb.trail_color * (a * a * sb.wake_boost);
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, wcol, lw, d_bh);
                }
            }
        }
    }

    // 6. Render All 9 Companion Stars Using the EXACT Same Natural Hubble Moffat PSF!
    //    (During Phase 1 they blend naturally as crisp pinpoint stars with ZERO white center blob!)
    for (size_t si = 0; si < fd.stars.size(); ++si) {
        const StarBody& sb = fd.stars[si];
        float sx, sy, sz;
        if (!cam.project(sb.pos, sx, sy, sz)) continue;
        Vec3 tint = blackbody_tint(sb.temp_k);
        splat_hubble_star(hdr, bh_shadow_mask, W, H, sx, sy, sb.flux, tint, sb.alpha_px,
                          sb.do_spikes != 0, (float)si * 1.37f, fd.time_sec);
    }

    // 7. Two-Scale Optical PSF Bloom (Matching Omega Centauri's clean photographic bloom!)
    std::vector<Vec3> bright(W * H);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; ++i) {
        float lum = 0.2126f * hdr[i].x + 0.7152f * hdr[i].y + 0.0722f * hdr[i].z;
        bright[i] = hdr[i] * smoothstep(0.85f, 2.10f, lum);
    }
    std::vector<Vec3> b_tight, ds1, b_mid;
    int w1, h1;
    gaussian_blur_hdr(bright, b_tight, W, H, 2.4f);
    downsample_2x(bright, W, H, ds1, w1, h1);
    gaussian_blur_hdr(ds1, b_mid, w1, h1, 6.0f);

    // 8. ACES Filmic Tone Mapping + Subtle Lens Vignette + Photographic CCD Micro-Grain -> sRGB
    rgb_out.resize(W * H * 3);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float v = (y + 0.5f) / H;
        float vy = (v - 0.5f) * 2.0f;
        for (int x = 0; x < W; ++x) {
            float u = (x + 0.5f) / W;
            float vx = (u - 0.5f) * 2.0f;

            float sh_damp = bh_shadow_mask[y * W + x] ? 0.08f : 1.0f;
            Vec3 bloom = b_tight[y * W + x] * 0.16f + sample_bilinear(b_mid, w1, h1, u, v) * 0.16f;
            Vec3 c = hdr[y * W + x] + bloom * sh_damp;

            c = aces_tonemap(c * 1.18f);
            float r2 = vx * vx * 0.45f + vy * vy * 0.65f;
            c = c * (1.0f - 0.20f * clampf(r2, 0.0f, 1.4f));

            uint32_t gn = hash3(x, y, (int)(fd.time_sec * 30.0f) + 23);
            float g_val = ((gn & 0xFF) * (1.0f / 255.0f) - 0.5f) * 0.008f;

            auto to_u8 = [&](float val) -> uint8_t {
                float s = std::pow(clampf(val, 0.0f, 1.0f), 1.0f / 2.2f) + g_val;
                return (uint8_t)clampf(std::round(s * 255.0f), 0.0f, 255.0f);
            };
            int idx = (y * W + x) * 3;
            rgb_out[idx + 0] = to_u8(c.x);
            rgb_out[idx + 1] = to_u8(c.y);
            rgb_out[idx + 2] = to_u8(c.z);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: render_cinema <frames.txt> <output.raw>\n";
        return 1;
    }
    StarCatalog cat;
    double t0 = omp_get_wtime();
    cat.build(20261222ULL);
    std::cerr << "[render_cinema v6] Built 42,000-star Hubble/Gaia catalog in "
              << (omp_get_wtime() - t0) << " s (" << omp_get_max_threads() << " threads)\n";

    std::ifstream fin(argv[1]);
    if (!fin) { std::cerr << "Failed to open " << argv[1] << "\n"; return 1; }
    std::ofstream fout(argv[2], std::ios::binary);
    if (!fout) { std::cerr << "Failed to open " << argv[2] << "\n"; return 1; }

    int n_frames = 0;
    fin >> n_frames;
    std::vector<uint8_t> rgb;
    double t_start = omp_get_wtime();

    for (int f = 0; f < n_frames; ++f) {
        FrameDesc fd;
        fin >> fd.width >> fd.height >> fd.time_sec >> fd.fov_deg;
        fin >> fd.cam_pos.x >> fd.cam_pos.y >> fd.cam_pos.z;
        fin >> fd.cam_target.x >> fd.cam_target.y >> fd.cam_target.z;
        fin >> fd.cam_up.x >> fd.cam_up.y >> fd.cam_up.z;
        fin >> fd.bh_pos.x >> fd.bh_pos.y >> fd.bh_pos.z
            >> fd.bh_shadow_r >> fd.bh_einstein_r >> fd.bh_reveal >> fd.ref_ring_alpha >> fd.zoom_norm;

        int n_stars = 0;
        fin >> n_stars;
        fd.stars.resize(n_stars);
        for (int s = 0; s < n_stars; ++s) {
            StarBody& sb = fd.stars[s];
            fin >> sb.pos.x >> sb.pos.y >> sb.pos.z >> sb.flux >> sb.alpha_px >> sb.temp_k
                >> sb.do_spikes >> sb.orbit_alpha >> sb.wake_boost >> sb.is_dashed_orbit
                >> sb.trail_color.x >> sb.trail_color.y >> sb.trail_color.z;
            int n_op = 0, n_wk = 0;
            fin >> n_op;
            sb.orbit_pts.resize(n_op);
            for (int i = 0; i < n_op; ++i) fin >> sb.orbit_pts[i].x >> sb.orbit_pts[i].y >> sb.orbit_pts[i].z;
            fin >> n_wk;
            sb.wake_pts.resize(n_wk);
            for (int i = 0; i < n_wk; ++i) {
                fin >> sb.wake_pts[i].p.x >> sb.wake_pts[i].p.y >> sb.wake_pts[i].p.z >> sb.wake_pts[i].alpha;
            }
        }

        render_frame(cat, fd, rgb);
        fout.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());

        if ((f + 1) % 100 == 0 || f == 0 || f + 1 == n_frames) {
            double dt = omp_get_wtime() - t_start;
            std::cerr << "[render_cinema v6] Frame " << (f + 1) << "/" << n_frames
                      << " (" << dt << " s, " << (dt / (f + 1) * 1000.0) << " ms/frame)\n";
        }
    }
    fout.close();
    return 0;
}
