// ============================================================================
// Gaia DR4 Dormant Black Hole Zoo — Photographic Hubble/Gaia HDR Engine (v5)
// ============================================================================
// C++17 + OpenMP visible-light photographic astronomical renderer matching
// Omega Centauri's authentic Hubble/Gaia optical look:
//   - Deep velvety warm-obsidian Milky Way unresolved star-cloud glow (no
//     blurry low-res skybox texels!)
//   - 12,000 true 3D celestial-sphere stars splatted per-frame with sub-pixel
//     Moffat PSFs (beta=2.55), authentic Planck blackbody temperatures, and
//     crisp 45-degree 4-point Hubble/Gaia optical diffraction spikes on the
//     brightest field stars
//   - Exact analytic Schwarzschild gravitational lensing of the 3D background
//     starfield (both primary & secondary Einstein images + tangential arc
//     stretching) + pitch-black dormant BH shadow & subtle golden photon ring
//     (smoothly revealed in Phase 2; completely invisible during Phase 1!)
//   - Whisper-thin 3D Campbell orbital curves, delicate pinned rose-magenta
//     real-motion slivers, subtle finder rings (solid/dotted) in Phase 1, and
//     refined 2-scale optical PSF bloom + ACES Filmic -> sRGB + fine grain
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

Vec3 blackbody_rgb(float temp_k) {
    float t = clampf(temp_k, 1800.0f, 35000.0f) * 0.01f;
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
    return Vec3(std::pow(r, 2.2f), std::pow(g, 2.2f), std::pow(b, 2.2f));
}

// ============================================================================
// True 3D Celestial-Sphere Photographic Starfield (Zero Texel Blur!)
// ============================================================================
struct FieldStar {
    Vec3 dir;         // unit vector on celestial sphere
    Vec3 color;       // linear HDR RGB flux
    float core_r;     // Moffat PSF core radius (px)
    float spike_len;  // 0 if faint; >0 for delicate 45-deg Hubble diffraction spikes
};

struct StarCatalog {
    std::vector<FieldStar> stars;

    void build(uint64_t seed) {
        Rng rng(seed);
        // 32,000 crisp stars across the celestial sphere (~3,000 visible per 36 deg FOV,
        // ~45-60 brightest showing delicate 45-deg Hubble diffraction spikes — matching Omega Cen!)
        const int N = 32000;
        stars.reserve(N);
        for (int k = 0; k < N; ++k) {
            Vec3 d;
            if (rng.uniform() < 0.45f) {
                float phi = rng.uniform() * TWO_PI - PI;
                float u1 = std::max(1e-6f, rng.uniform());
                float u2 = rng.uniform();
                float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(TWO_PI * u2) * 0.25f;
                z = clampf(z, -0.99f, 0.99f);
                float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                Vec3 gd(r * std::cos(phi), z, r * std::sin(phi));
                float ct = std::cos(0.65f), st = std::sin(0.65f);
                d = Vec3(gd.x, ct * gd.y - st * gd.z, st * gd.y + ct * gd.z);
            } else {
                float z = 2.0f * rng.uniform() - 1.0f;
                float phi = rng.uniform() * TWO_PI - PI;
                float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                d = Vec3(r * std::cos(phi), z, r * std::sin(phi));
            }
            d = normalize(d);

            // Authentic photographic Hubble stellar luminosity function
            float u_lum = rng.uniform();
            float flux = 0.052f * std::pow(1.0f / std::max(0.0010f, 1.0f - u_lum * 0.9988f), 0.64f);
            flux = std::min(flux, 5.4f);

            // Warm ivory, golden-amber, and cool sapphire stellar blackbody palette
            float u_t = rng.uniform();
            float temp;
            if (u_t < 0.28f) temp = 3400.0f + rng.uniform() * 1100.0f;
            else if (u_t < 0.70f) temp = 4600.0f + rng.uniform() * 1800.0f;
            else if (u_t < 0.90f) temp = 6600.0f + rng.uniform() * 2800.0f;
            else temp = 10500.0f + rng.uniform() * 12000.0f;

            FieldStar fs;
            fs.dir = d;
            fs.color = blackbody_rgb(temp) * flux;
            fs.core_r = (flux > 1.5f) ? 1.40f : ((flux > 0.55f) ? 1.05f : 0.78f);
            // ~45-60 brightest stars in viewport get delicate 45-deg Hubble WFC3/UVIS diffraction spikes
            fs.spike_len = (flux > 0.72f) ? clampf(9.0f + flux * 6.5f, 11.0f, 38.0f) : 0.0f;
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
    float radius_au;
    float temp_k;
    float hdr_boost;
    float spike_strength;
    float orbit_alpha;
    float wake_boost;
    float obs_alpha;
    float finder_alpha;      // >0 during Phase 1 sky photo (delicate small magenta circle!)
    int finder_dotted;       // 1 for preprint candidate Oviraptor*
    int is_dashed_orbit;
    Vec3 trail_color;
    std::vector<Vec3> orbit_pts;
    std::vector<OrbitPoint> wake_pts;
    std::vector<Vec3> obs_pts;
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
    float bh_reveal = 0.0f;        // 0 in Phase 1 (pure sky photo!), 0->1 in Phase 2!
    float ref_ring_alpha = 0.0f;   // 0 in Phase 1 (ZERO rings!), fades in during Phase 2!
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

    inline Vec3 pixel_ray(float px, float py) const {
        float ndc_x = 2.0f * px / w - 1.0f;
        float ndc_y = 1.0f - 2.0f * py / h;
        return normalize(fwd + right * (ndc_x * tan_half_fov * aspect) + up * (ndc_y * tan_half_fov));
    }
};

// Splat crisp sub-pixel Moffat PSF star (optionally tangentially stretched for Einstein lensing!)
void splat_moffat_star(
    std::vector<Vec3>& hdr, const std::vector<uint8_t>& shadow_mask,
    int w, int h, float sx, float sy, const Vec3& col, float core_r,
    float stretch_tan = 1.0f, float tan_x = 1.0f, float tan_y = 0.0f
) {
    float max_r = std::min(18.0f, core_r * 4.5f * std::max(1.0f, stretch_tan));
    if (sx < -max_r || sx > w + max_r || sy < -max_r || sy > h + max_r) return;
    int x0 = std::max(0, (int)std::floor(sx - max_r));
    int x1 = std::min(w - 1, (int)std::ceil(sx + max_r));
    int y0 = std::max(0, (int)std::floor(sy - max_r));
    int y1 = std::min(h - 1, (int)std::ceil(sy + max_r));
    float inv_c2 = 1.0f / (core_r * core_r);
    float inv_s2 = 1.0f / (stretch_tan * stretch_tan);
    float rad_x = -tan_y, rad_y = tan_x;

    for (int py = y0; py <= y1; ++py) {
        for (int px = x0; px <= x1; ++px) {
            if (shadow_mask[py * w + px]) continue;
            float dx = (px + 0.5f) - sx;
            float dy = (py + 0.5f) - sy;
            float u2;
            if (stretch_tan > 1.05f) {
                float dt = dx * tan_x + dy * tan_y;
                float dr = dx * rad_x + dy * rad_y;
                u2 = (dt * dt * inv_s2 + dr * dr) * inv_c2;
            } else {
                u2 = (dx * dx + dy * dy) * inv_c2;
            }
            // Moffat PSF (beta = 2.55 — authentic HST/Gaia optical profile)
            float w_psf = std::pow(1.0f + u2 * 0.48f, -2.55f);
            if (w_psf > 0.002f) {
                hdr[py * w + px] += col * w_psf;
            }
        }
    }
}

// Crisp diagonal 45-degree 4-point Hubble/Gaia telescope diffraction spikes
void splat_diagonal_spikes(
    std::vector<Vec3>& hdr, const std::vector<uint8_t>& shadow_mask,
    int w, int h, float sx, float sy, const Vec3& col, float max_len, float strength = 0.28f
) {
    if (max_len < 4.0f) return;
    if (sx < -max_len || sx > w + max_len || sy < -max_len || sy > h + max_len) return;
    // 45-degree diagonal cross matching Omega Centauri's HST WFC3/UVIS optical spikes
    static const float dirs[4][2] = {
        { 0.70710678f,  0.70710678f},
        {-0.70710678f,  0.70710678f},
        { 0.70710678f, -0.70710678f},
        {-0.70710678f, -0.70710678f},
    };
    int steps = (int)max_len;
    for (int d_i = 0; d_i < 4; ++d_i) {
        float ca = dirs[d_i][0], sa = dirs[d_i][1];
        for (int s = 1; s < steps; ++s) {
            float f = (float)s / max_len;
            float inten = std::exp(-f * 4.0f) * (1.0f - f) * strength;
            Vec3 c_disp(
                col.x * (1.0f + 0.14f * std::sin(f * 15.0f)),
                col.y,
                col.z * (1.0f - 0.14f * std::sin(f * 15.0f))
            );
            float px = sx + ca * s, py = sy + sa * s;
            int bx = (int)std::floor(px), by = (int)std::floor(py);
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = by + dy;
                if (yy < 0 || yy >= h) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = bx + dx;
                    if (xx < 0 || xx >= w || shadow_mask[yy * w + xx]) continue;
                    float d2 = (xx + 0.5f - px) * (xx + 0.5f - px) + (yy + 0.5f - py) * (yy + 0.5f - py);
                    hdr[yy * w + xx] += c_disp * (std::exp(-d2 * 3.0f) * inten);
                }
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
// Render Photographic Hubble/Gaia HDR Frame (v5)
// ============================================================================
void render_frame(const StarCatalog& cat, const FrameDesc& fd, std::vector<uint8_t>& rgb_out) {
    const int W = fd.width, H = fd.height;
    Camera cam(fd);
    std::vector<Vec3> hdr(W * H, Vec3(0, 0, 0));
    std::vector<float> zbuf(W * H, 1e9f);
    std::vector<uint8_t> bh_shadow_mask(W * H, 0);

    Vec3 cam_to_bh = fd.bh_pos - cam.pos;
    float d_bh = length(cam_to_bh);

    // 1. Subtle Warm-Obsidian Deep-Space Unresolved Milky Way Glow + Dormant BH Shadow (Phase 2)
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        float ndc_y = 1.0f - 2.0f * (y + 0.5f) / H;
        for (int x = 0; x < W; ++x) {
            float ndc_x = 2.0f * (x + 0.5f) / W - 1.0f;
            Vec3 rd = normalize(cam.fwd + cam.right * (ndc_x * cam.tan_half_fov * cam.aspect)
                                        + cam.up * (ndc_y * cam.tan_half_fov));

            // Subtle unresolved Milky Way star-cloud background matching Omega Centauri's warm-charcoal sky tone
            float ct = std::cos(0.65f), st = std::sin(0.65f);
            Vec3 gdir(rd.x, ct * rd.y - st * rd.z, st * rd.y + ct * rd.z);
            float b_lat = std::abs(gdir.y);
            float gal_glow = std::exp(-b_lat * b_lat / 0.18f);
            float n_cloud = fbm3(gdir * 3.2f, 3);
            float r_center = ndc_x * ndc_x * 0.45f + ndc_y * ndc_y * 0.65f;
            float core_warmth = std::exp(-r_center * 1.45f);

            // Deep photographic espresso-slate sky (warm subtle center glow melting into dark space)
            Vec3 bg = Vec3(0.0050f, 0.0046f, 0.0056f)
                    + Vec3(0.0115f, 0.0092f, 0.0074f) * core_warmth * 0.85f
                    + Vec3(0.0085f, 0.0082f, 0.0098f) * gal_glow * (0.45f + 0.65f * n_cloud);

            if (fd.bh_reveal > 0.005f) {
                float t_ca = dot(cam_to_bh, rd);
                Vec3 closest = cam.pos + rd * std::max(0.0f, t_ca);
                float b = length(closest - fd.bh_pos);
                if (t_ca > 0.0f && b < fd.bh_shadow_r) {
                    float r_norm = b / fd.bh_shadow_r;
                    float inner_lip = smoothstep(0.92f, 1.0f, r_norm) * 0.16f;
                    Vec3 sh_col = Vec3(0.95f, 0.80f, 0.58f) * inner_lip;
                    hdr[y * W + x] = bg * (1.0f - fd.bh_reveal) + sh_col * fd.bh_reveal;
                    if (fd.bh_reveal > 0.25f) {
                        zbuf[y * W + x] = dot(rd * t_ca, cam.fwd);
                        bh_shadow_mask[y * W + x] = 1;
                    }
                    continue;
                } else if (t_ca > 0.0f && b < fd.bh_einstein_r * 3.0f) {
                    // Subtle warm-gold relativistic photon ring right outside dormant BH shadow
                    float pr_x = (b - fd.bh_shadow_r * 1.04f) / (fd.bh_shadow_r * 0.075f);
                    float pr = std::exp(-0.5f * pr_x * pr_x);
                    bg += Vec3(0.96f, 0.80f, 0.56f) * (pr * 0.68f * fd.bh_reveal);
                }
            }
            hdr[y * W + x] = bg;
        }
    }

    // 2. Splat 16,000 Crisp 3D Photographic Background Stars + Live Analytic Schwarzschild Einstein Lensing!
    float bh_sx = 0.0f, bh_sy = 0.0f, bh_z = d_bh;
    bool bh_on_screen = cam.project(fd.bh_pos, bh_sx, bh_sy, bh_z);
    float px_per_rad = (0.5f * H) / cam.tan_half_fov;
    float theta_E_px = (fd.bh_einstein_r / std::max(0.1f, bh_z)) * px_per_rad;
    float theta_sh_px = (fd.bh_shadow_r / std::max(0.1f, bh_z)) * px_per_rad;

    for (const auto& fs : cat.stars) {
        float sx, sy;
        if (!cam.project_dir(fs.dir, sx, sy)) continue;
        if (sx < -60.0f || sx > W + 60.0f || sy < -60.0f || sy > H + 60.0f) continue;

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
                // Primary lensed image (pushed outward & tangentially stretched into Einstein arc!)
                float th_p = 0.5f * (beta + tE * sq);
                float stretch_p = clampf(th_p / std::max(beta, tE * 0.25f), 1.0f, 5.2f);
                float mag_p = clampf(0.5f + (u * u + 2.0f) / (2.0f * std::max(u, 0.15f) * sq), 1.0f, 3.2f);
                float px1 = bh_sx + ux * th_p;
                float py1 = bh_sy + uy * th_p;
                splat_moffat_star(hdr, bh_shadow_mask, W, H, px1, py1, fs.color * mag_p, fs.core_r, stretch_p, -uy, ux);
                if (fs.spike_len > 0.0f && stretch_p < 1.8f) {
                    splat_diagonal_spikes(hdr, bh_shadow_mask, W, H, px1, py1, fs.color, fs.spike_len, 0.25f);
                }

                // Secondary lensed counter-image on opposite side of BH shadow!
                float th_m = 0.5f * (tE * sq - beta);
                if (th_m > theta_sh_px * 1.03f && u < 2.6f) {
                    float mag_m = clampf((u * u + 2.0f) / (2.0f * std::max(u, 0.18f) * sq) - 0.5f, 0.0f, 2.2f);
                    if (mag_m > 0.06f) {
                        float stretch_m = clampf(th_m / std::max(beta, tE * 0.25f), 1.0f, 4.5f);
                        float px2 = bh_sx - ux * th_m;
                        float py2 = bh_sy - uy * th_m;
                        splat_moffat_star(hdr, bh_shadow_mask, W, H, px2, py2, fs.color * mag_m, fs.core_r, stretch_m, -uy, ux);
                    }
                }
                continue;
            }
        }

        // Unlensed razor-sharp photographic background star
        splat_moffat_star(hdr, bh_shadow_mask, W, H, sx, sy, fs.color, fs.core_r);
        if (fs.spike_len > 0.0f) {
            splat_diagonal_spikes(hdr, bh_shadow_mask, W, H, sx, sy, fs.color, fs.spike_len, 0.26f);
        }
    }

    // 3. Subtle Dashed Solar System Reference Rings (ONLY in Phase 2: ref_ring_alpha == 0 in Phase 1!)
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
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, rcol, 0.62f, d_bh);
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
            draw_aa_segment(hdr, zbuf, W, H, x0, y0, bh_z * 0.99f, x1, y1, bh_z * 0.99f, rcol, 0.58f, d_bh);
        }
    }

    // 5. Delicate 3D Campbell Orbits + Fine Rose-Magenta Observed Slivers + Tapered Wakes
    for (const auto& sb : fd.stars) {
        // Ultra-refined whisper-thin 3D orbital curves (ONLY in Phase 2!)
        if (sb.orbit_alpha > 0.002f && sb.orbit_pts.size() >= 2) {
            Vec3 ocol = sb.trail_color * sb.orbit_alpha;
            for (size_t i = 0; i < sb.orbit_pts.size(); ++i) {
                if (sb.is_dashed_orbit && (i % 3 == 2)) continue;
                const Vec3& p0 = sb.orbit_pts[i];
                const Vec3& p1 = sb.orbit_pts[(i + 1) % sb.orbit_pts.size()];
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(p0, x0, y0, z0) && cam.project(p1, x1, y1, z1)) {
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, ocol, 0.58f, d_bh);
                }
            }
        }
        // Short, ultra-fine 1-px rose-magenta real-motion sliver (matching Omega Centauri's HST slivers!)
        if (sb.obs_alpha > 0.002f && sb.obs_pts.size() >= 2) {
            Vec3 mcol = Vec3(1.00f, 0.28f, 0.64f) * sb.obs_alpha;
            for (size_t i = 0; i + 1 < sb.obs_pts.size(); ++i) {
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(sb.obs_pts[i], x0, y0, z0) &&
                    cam.project(sb.obs_pts[i + 1], x1, y1, z1)) {
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, mcol, 0.92f, d_bh);
                }
            }
        }
        // Refined luminous comet wake in Phase 2
        if (sb.wake_boost > 0.002f && sb.wake_pts.size() >= 2) {
            for (size_t i = 0; i + 1 < sb.wake_pts.size(); ++i) {
                float x0, y0, z0, x1, y1, z1;
                if (cam.project(sb.wake_pts[i].p, x0, y0, z0) &&
                    cam.project(sb.wake_pts[i + 1].p, x1, y1, z1)) {
                    float a = 0.5f * (sb.wake_pts[i].alpha + sb.wake_pts[i + 1].alpha);
                    float lw = 0.56f + 0.78f * a;
                    Vec3 wcol = sb.trail_color * (a * a * sb.wake_boost);
                    draw_aa_segment(hdr, zbuf, W, H, x0, y0, z0, x1, y1, z1, wcol, lw, d_bh);
                }
            }
        }
    }

    // 6. Render All 9 Companion Stars (Photographic Moffat PSFs + Subtle Finder Rings in Phase 1!)
    std::vector<int> star_order(fd.stars.size());
    std::vector<float> star_depths(fd.stars.size(), 1e9f);
    for (size_t i = 0; i < fd.stars.size(); ++i) {
        star_order[i] = (int)i;
        star_depths[i] = dot(fd.stars[i].pos - cam.pos, cam.fwd);
    }
    std::sort(star_order.begin(), star_order.end(), [&](int a, int b) {
        return star_depths[a] > star_depths[b];
    });

    for (int si : star_order) {
        const StarBody& sb = fd.stars[si];
        float sx, sy, sz;
        if (!cam.project(sb.pos, sx, sy, sz)) continue;

        float r_px = clampf((sb.radius_au / (sz * cam.tan_half_fov)) * (0.5f * H), 1.45f, 4.8f);
        Vec3 base_col = blackbody_rgb(sb.temp_k);
        Vec3 star_flux = base_col * sb.hdr_boost;

        // Crisp photographic Moffat PSF star core (blends seamlessly into the Hubble starfield!)
        splat_moffat_star(hdr, bh_shadow_mask, W, H, sx, sy, star_flux, r_px);
        // Subtle 45-degree optical diffraction spikes matching the background telescope PSF
        if (sb.spike_strength > 0.02f) {
            float sp_len = clampf(16.0f + 36.0f * sb.spike_strength, 14.0f, 64.0f);
            splat_diagonal_spikes(hdr, bh_shadow_mask, W, H, sx, sy, star_flux * 0.75f, sp_len, 0.24f);
        }

        // Delicate small magenta photographic finder circle during Phase 1 (exactly like Omega Cen A-G!)
        if (sb.finder_alpha > 0.01f) {
            float fr = 9.0f;
            const int N_SEG = sb.finder_dotted ? 16 : 32;
            Vec3 fcol = Vec3(0.95f, 0.36f, 0.68f) * sb.finder_alpha;
            for (int k = 0; k < N_SEG; ++k) {
                if (sb.finder_dotted && (k % 2 == 1)) continue;
                float a0 = k * TWO_PI / N_SEG;
                float a1 = (k + (sb.finder_dotted ? 0.65f : 1.0f)) * TWO_PI / N_SEG;
                float x0 = sx + fr * std::cos(a0), y0 = sy + fr * std::sin(a0);
                float x1 = sx + fr * std::cos(a1), y1 = sy + fr * std::sin(a1);
                draw_aa_segment(hdr, zbuf, W, H, x0, y0, sz * 0.98f, x1, y1, sz * 0.98f, fcol, 0.72f, d_bh);
            }
        }
    }

    // 7. Gentle Two-Scale Optical PSF Bloom (tight & photographic!)
    std::vector<Vec3> bright(W * H);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; ++i) {
        float lum = 0.2126f * hdr[i].x + 0.7152f * hdr[i].y + 0.0722f * hdr[i].z;
        bright[i] = hdr[i] * smoothstep(0.90f, 2.20f, lum);
    }
    std::vector<Vec3> b_tight, ds1, b_mid;
    int w1, h1;
    gaussian_blur_hdr(bright, b_tight, W, H, 2.2f);
    downsample_2x(bright, W, H, ds1, w1, h1);
    gaussian_blur_hdr(ds1, b_mid, w1, h1, 5.5f);

    // 8. Composite + ACES Filmic Tone Mapping + Subtle Lens Vignette + Fine Photographic Grain + sRGB
    rgb_out.resize(W * H * 3);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float v = (y + 0.5f) / H;
        float vy = (v - 0.5f) * 2.0f;
        for (int x = 0; x < W; ++x) {
            float u = (x + 0.5f) / W;
            float vx = (u - 0.5f) * 2.0f;

            float sh_damp = bh_shadow_mask[y * W + x] ? 0.10f : 1.0f;
            Vec3 bloom = b_tight[y * W + x] * 0.18f + sample_bilinear(b_mid, w1, h1, u, v) * 0.20f;
            Vec3 c = hdr[y * W + x] + bloom * sh_damp;

            c = aces_tonemap(c * 1.15f);
            float r2 = vx * vx * 0.45f + vy * vy * 0.65f;
            c = c * (1.0f - 0.20f * clampf(r2, 0.0f, 1.4f));

            // Ultra-fine photographic CCD/detector micro-grain (makes sky look genuinely real!)
            uint32_t gn = hash3(x, y, (int)(fd.time_sec * 30.0f) + 17);
            float g_val = ((gn & 0xFF) * (1.0f / 255.0f) - 0.5f) * 0.0085f;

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
    cat.build(20261221ULL);
    std::cerr << "[render_cinema v5] Built 16,000-star 3D photographic catalog in "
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
            >> fd.bh_shadow_r >> fd.bh_einstein_r >> fd.bh_reveal >> fd.ref_ring_alpha;

        int n_stars = 0;
        fin >> n_stars;
        fd.stars.resize(n_stars);
        for (int s = 0; s < n_stars; ++s) {
            StarBody& sb = fd.stars[s];
            fin >> sb.pos.x >> sb.pos.y >> sb.pos.z >> sb.radius_au >> sb.temp_k
                >> sb.hdr_boost >> sb.spike_strength >> sb.orbit_alpha >> sb.wake_boost
                >> sb.obs_alpha >> sb.finder_alpha >> sb.finder_dotted >> sb.is_dashed_orbit
                >> sb.trail_color.x >> sb.trail_color.y >> sb.trail_color.z;
            int n_op = 0, n_wk = 0, n_ob = 0;
            fin >> n_op;
            sb.orbit_pts.resize(n_op);
            for (int i = 0; i < n_op; ++i) fin >> sb.orbit_pts[i].x >> sb.orbit_pts[i].y >> sb.orbit_pts[i].z;
            fin >> n_wk;
            sb.wake_pts.resize(n_wk);
            for (int i = 0; i < n_wk; ++i) {
                fin >> sb.wake_pts[i].p.x >> sb.wake_pts[i].p.y >> sb.wake_pts[i].p.z >> sb.wake_pts[i].alpha;
            }
            fin >> n_ob;
            sb.obs_pts.resize(n_ob);
            for (int i = 0; i < n_ob; ++i) fin >> sb.obs_pts[i].x >> sb.obs_pts[i].y >> sb.obs_pts[i].z;
        }

        render_frame(cat, fd, rgb);
        fout.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());

        if ((f + 1) % 90 == 0 || f == 0 || f + 1 == n_frames) {
            double dt = omp_get_wtime() - t_start;
            std::cerr << "[render_cinema v5] Frame " << (f + 1) << "/" << n_frames
                      << " (" << dt << " s, " << (dt / (f + 1) * 1000.0) << " ms/frame)\n";
        }
    }
    fout.close();
    return 0;
}
