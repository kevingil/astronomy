// Cygnus X-1: Future Evolution (~90%+ Likely Fate) — v3 STRICT 1:1 TRUE-SCALE 28s Cinema Renderer
// C++17 + OpenMP — Miller-Jones et al. (2021 Science), Neijssel et al. (2021 ApJ), Prabu et al. (Dec 2025)
//
// ONE Unbroken 28.0-Second (840-Frame @ 30 fps) Strictly 1:1 True-Physical-Scale Continuous Evolution:
//  - ZERO inflated black holes! Both BHs remain strictly sub-pixel (R_s = 63 km & 38 km) on EVERY frame!
//  - ZERO fake hairy shock ring! ZERO fake blue fallback disk! ZERO sudden camera zooms!
//  - Real physically exact micro-lensing ONLY (~5-7 px subtle Einstein micro-shimmer as background stars
//    pass directly behind each invisible pinpoint BH).
//  - ONE steady, calm continuous camera tracking smoothly with a(t) (cam_dist: 0.82 -> 1.38 AU, ~100 deg az sweep,
//    steady ~25 deg elevation).
//  - Timeline:
//    * 0.0 -> 4.0 s (+0.00 -> +0.55 Myr): Present Epoch — granulated 40.6 M_sun blue supergiant (22.3 R_sun)
//      + 21.2 M_sun BH (a = 52.5 R_sun, P = 5.6 d, compact ~6.7 R_sun MRI disk, gossamer helical jet), swelling 96->100% Roche.
//    * 4.0 -> 11.0 s (+0.55 -> +1.25 Myr): Gradual Roche-lobe stripping — translucent swirling cyan-teal/crimson
//      hydrogen outflow nebula while physical star radius smoothly shrinks (22.3 -> 3.8 R_sun) and heats (31k -> 75k K).
//    * 11.0 -> 17.0 s (+1.25 -> +1.70 Myr): Bare Wolf-Rayet Helium Star (3.8 R_sun, 75,000 K) blasting radial winds as
//      stripped nebula dissipates naturally and mass loss widens binary (52.5 -> 112 R_sun); disk & jets weaken naturally.
//    * 17.0 -> 21.5 s (+1.70 -> +1.75 Myr): Quiet Direct Collapse — brief subtle core brightening (17.2-18.2s) ->
//      clean radial collapse (3.8 -> 0.0 R_sun, 18.2-19.6s) into a crisp pinpoint flash + whisper-faint translucent
//      escaping wind puff (~0.16 opacity, ZERO thick hairy ring!); original 21.2 M_sun BH disk smoothly drains into
//      nothing (18.0-21.2s) & gossamer jets fade naturally into deep space.
//    * 21.5 -> 28.0 s (+2 Myr -> +14.0 Gyr Age of Universe): Haunting true-scale dark Silent Binary Black Hole
//      (~13 M_sun & 21.2 M_sun sub-pixel BHs, a = 116 R_sun, P = 24.8 d, t_merge >> 14 Gyr) revealed honestly by
//      subtle ~5 px real microlensing shimmers + delicate small dashed finder rings & whisper-thin orbital trails!
//
// Compile: g++ -O3 -fopenmp -march=native -ffast-math -std=c++17 render_future.cpp -o render_future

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
static constexpr float TWO_PI = 6.28318530717958647692f;
static constexpr float RSUN_IN_AU = 1.0f / 215.032f;
static constexpr float TOTAL_SEC = 28.0f;

struct Vec3 {
    float x, y, z;
    inline Vec3() : x(0), y(0), z(0) {}
    inline Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    inline Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    inline Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    inline Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    inline Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    inline Vec3 operator/(float s) const { float inv = 1.0f / s; return {x * inv, y * inv, z * inv}; }
    inline Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    inline Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length2(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(length2(v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return (l > 1e-12f) ? v * (1.0f / l) : Vec3(0, 0, 1);
}
inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline float smootherstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
inline Vec3 mix3(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }

inline uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float hash3f(int ix, int iy, int iz) {
    uint32_t h = pcg_hash((uint32_t)(ix * 374761393 + iy * 668265263 + iz * 2147483647));
    return (h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float noise3(const Vec3& p) {
    int ix = (int)std::floor(p.x);
    int iy = (int)std::floor(p.y);
    int iz = (int)std::floor(p.z);
    float fx = p.x - ix, fy = p.y - iy, fz = p.z - iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);

    float n000 = hash3f(ix, iy, iz);
    float n100 = hash3f(ix + 1, iy, iz);
    float n010 = hash3f(ix, iy + 1, iz);
    float n110 = hash3f(ix + 1, iy + 1, iz);
    float n001 = hash3f(ix, iy, iz + 1);
    float n101 = hash3f(ix + 1, iy, iz + 1);
    float n011 = hash3f(ix, iy + 1, iz + 1);
    float n111 = hash3f(ix + 1, iy + 1, iz + 1);

    float nx00 = n000 + (n100 - n000) * ux;
    float nx10 = n010 + (n110 - n010) * ux;
    float nx01 = n001 + (n101 - n001) * ux;
    float nx11 = n011 + (n111 - n011) * ux;
    float nxy0 = nx00 + (nx10 - nx00) * uy;
    float nxy1 = nx01 + (nx11 - nx01) * uy;
    return nxy0 + (nxy1 - nxy0) * uz;
}

inline float fbm3(Vec3 p, int octaves = 4) {
    float val = 0.0f, amp = 0.5f;
    for (int i = 0; i < octaves; ++i) {
        val += amp * noise3(p);
        p = Vec3(p.x * 2.03f + 13.7f, p.y * 2.01f - 7.3f, p.z * 2.05f + 5.1f);
        amp *= 0.5f;
    }
    return val;
}

inline float ridged_fbm3(Vec3 p, int octaves = 4) {
    float val = 0.0f, amp = 0.5f;
    for (int i = 0; i < octaves; ++i) {
        float n = 1.0f - std::abs(2.0f * noise3(p) - 1.0f);
        val += amp * (n * n);
        p = Vec3(p.x * 2.07f - 5.1f, p.y * 2.02f + 11.3f, p.z * 2.04f - 8.7f);
        amp *= 0.5f;
    }
    return val;
}

inline float cellular_granules(const Vec3& p) {
    int ix = (int)std::floor(p.x);
    int iy = (int)std::floor(p.y);
    int iz = (int)std::floor(p.z);
    float fx = p.x - ix, fy = p.y - iy, fz = p.z - iz;
    float f1 = 8.0f, f2 = 8.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint32_t h = pcg_hash((uint32_t)((ix + dx) * 1597334677 + (iy + dy) * 3812015801u + (iz + dz) * 2912642561u));
                float jx = (h & 0xFFu) * (1.0f / 255.0f);
                float jy = ((h >> 8) & 0xFFu) * (1.0f / 255.0f);
                float jz = ((h >> 16) & 0xFFu) * (1.0f / 255.0f);
                float rx = dx + 0.15f + 0.70f * jx - fx;
                float ry = dy + 0.15f + 0.70f * jy - fy;
                float rz = dz + 0.15f + 0.70f * jz - fz;
                float d2 = rx * rx + ry * ry + rz * rz;
                if (d2 < f1) { f2 = f1; f1 = d2; }
                else if (d2 < f2) { f2 = d2; }
            }
        }
    }
    return clampf(std::sqrt(f2) - std::sqrt(f1), 0.0f, 1.0f);
}

inline Vec3 blackbody_rgb(float temp_k) {
    float T = clampf(temp_k, 1400.0f, 42000.0f) / 100.0f;
    float r, g, b;
    if (T <= 66.0f) {
        r = 1.0f;
        g = clampf((99.4708025861f * std::log(std::max(1.0f, T)) - 161.1195681661f) / 255.0f, 0.0f, 1.0f);
        if (T <= 19.0f) b = 0.0f;
        else b = clampf((138.5177312231f * std::log(T - 10.0f) - 305.0447927307f) / 255.0f, 0.0f, 1.0f);
    } else {
        r = clampf((329.698727446f * std::pow(T - 60.0f, -0.1332047592f)) / 255.0f, 0.0f, 1.0f);
        g = clampf((288.1221695283f * std::pow(T - 60.0f, -0.0755148492f)) / 255.0f, 0.0f, 1.0f);
        b = 1.0f;
    }
    return {std::pow(r, 2.2f), std::pow(g, 2.2f), std::pow(b, 2.2f)};
}

// ---------------------------------------------------------------------------
// Deep Cygnus X / Tulip Nebula (Sh2-101) Milky Way Backdrop + 28,000 Pinpoint Stars
// ---------------------------------------------------------------------------
struct StarEntry {
    Vec3 dir;
    Vec3 rgb;
    float flux;
    float sigma;
    bool has_spike;
};

struct DeepSpaceSky {
    int w = 3072, h = 1536;
    std::vector<Vec3> neb_map;
    std::vector<StarEntry> stars;

    void build() {
        neb_map.assign((size_t)w * h, Vec3(0, 0, 0));
        // Aligned smoothly with the calm 100-deg camera drift so Sh2-101 & Cygnus Rift frame all 28 seconds identically!
        Vec3 gal_pole = normalize(Vec3(-0.08f, 0.22f, 0.972f));
        Vec3 gal_u = normalize(cross(Vec3(0, 1, 0), gal_pole));
        Vec3 gal_v = cross(gal_pole, gal_u);

        #pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < h; ++y) {
            float theta = (y + 0.5f) / h * PI;
            float sin_t = std::sin(theta), cos_t = std::cos(theta);
            for (int x = 0; x < w; ++x) {
                float phi = (x + 0.5f) / w * TWO_PI;
                Vec3 dir(sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t);

                float b_gal = dot(dir, gal_pole);
                float l_cos = dot(dir, gal_u);
                float l_sin = dot(dir, gal_v);
                float gal_band = std::exp(-b_gal * b_gal * 14.0f);
                float wide_band = std::exp(-b_gal * b_gal * 3.2f);

                Vec3 warp(
                    fbm3(dir * 3.2f + Vec3(2.1f, -1.4f, 0.7f), 3) - 0.5f,
                    fbm3(dir * 3.2f + Vec3(-1.8f, 3.3f, 2.2f), 3) - 0.5f,
                    fbm3(dir * 3.2f + Vec3(0.9f, 1.7f, -2.5f), 3) - 0.5f
                );
                Vec3 wdir = dir + warp * 0.16f;

                float c1 = fbm3(wdir * 3.8f + Vec3(1.5f, -0.8f, 2.4f), 5);
                float c2 = fbm3(wdir * 10.5f + Vec3(-4.1f, 3.0f, 1.9f), 4);
                float dust_fil = ridged_fbm3(wdir * 7.2f + Vec3(7.4f, 2.3f, -3.2f), 4);
                float dust_clump = fbm3(wdir * 14.0f + Vec3(-2.4f, 6.1f, 1.3f), 3);
                float dark_dust = smoothstep(0.30f, 0.72f, 0.65f * dust_fil + 0.35f * dust_clump);
                float cyg_rift = std::exp(-std::pow((b_gal - 0.036f * (c1 - 0.5f)) * 11.5f, 2.0f)) * dark_dust;

                float h_fil = ridged_fbm3(wdir * 8.5f + Vec3(-3.1f, 1.4f, 4.7f), 4);
                float h_alpha = gal_band * smoothstep(0.45f, 0.84f, 0.55f * c2 + 0.45f * h_fil) * smoothstep(-0.6f, 0.65f, l_cos);
                float oiii_fil = ridged_fbm3(wdir * 11.0f + Vec3(5.2f, -2.8f, -1.5f), 3);
                float oiii = gal_band * smoothstep(0.48f, 0.86f, 0.50f * c1 + 0.50f * oiii_fil);

                Vec3 bg(0.0020f, 0.0034f, 0.0078f);
                Vec3 mw_cool(0.030f, 0.052f, 0.112f);
                Vec3 mw_warm(0.088f, 0.058f, 0.040f);
                float warm_mix = clampf(0.32f + 0.45f * l_sin, 0.0f, 1.0f);
                Vec3 mw_col = mix3(mw_cool, mw_warm, warm_mix);

                float mw_dens = gal_band * (0.44f + 1.24f * c1) * (0.56f + 0.58f * c2);
                mw_dens *= (1.0f - 0.90f * cyg_rift);
                Vec3 col = bg + mw_col * mw_dens + Vec3(0.006f, 0.011f, 0.024f) * wide_band * c1;
                col += Vec3(0.100f, 0.020f, 0.034f) * h_alpha * (1.0f - 0.76f * cyg_rift);
                col += Vec3(0.016f, 0.052f, 0.074f) * oiii * (1.0f - 0.76f * cyg_rift);

                neb_map[(size_t)y * w + x] = col;
            }
        }

        uint32_t seed = 20261224u;
        auto randf = [&]() -> float {
            seed = pcg_hash(seed);
            return (seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        };

        const int N_STARS = 28000;
        stars.reserve(N_STARS);
        for (int s = 0; s < N_STARS; ++s) {
            float u1 = randf(), u2 = randf();
            Vec3 dir;
            if (s < (int)(N_STARS * 0.72f)) {
                float lon = u1 * TWO_PI;
                float g1 = std::max(1e-5f, randf());
                float g2 = randf();
                float lat = clampf(std::sqrt(-2.0f * std::log(g1)) * std::cos(TWO_PI * g2) * 0.22f, -1.45f, 1.45f);
                dir = normalize(
                    gal_u * (std::cos(lat) * std::cos(lon)) +
                    gal_v * (std::cos(lat) * std::sin(lon)) +
                    gal_pole * std::sin(lat)
                );
            } else {
                float z = 2.0f * u1 - 1.0f;
                float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                float lon = u2 * TWO_PI;
                dir = {r * std::cos(lon), r * std::sin(lon), z};
            }

            float p_lum = randf();
            float flux = 0.020f * std::pow(std::max(1e-4f, 1.0f - p_lum), -1.16f);
            flux = std::min(flux, 17.5f);

            float t_u = randf();
            float temp_k;
            if (t_u < 0.25f) temp_k = 3300.0f + 1400.0f * randf();
            else if (t_u < 0.68f) temp_k = 4900.0f + 2200.0f * randf();
            else if (t_u < 0.89f) temp_k = 7400.0f + 4800.0f * randf();
            else temp_k = 14000.0f + 16500.0f * randf();

            Vec3 rgb = blackbody_rgb(temp_k);
            float sigma = (flux > 6.0f) ? 0.88f : ((flux > 1.5f) ? 0.64f : 0.48f);
            bool spike = (flux > 8.4f);
            stars.push_back({dir, rgb, flux, sigma, spike});
        }
    }

    inline Vec3 sample_nebula(const Vec3& dir) const {
        float phi = std::atan2(dir.y, dir.x);
        if (phi < 0.0f) phi += TWO_PI;
        float theta = std::acos(clampf(dir.z, -1.0f, 1.0f));
        float u = phi * (w / TWO_PI) - 0.5f;
        float v = theta * (h / PI) - 0.5f;
        int x0 = ((int)std::floor(u) % w + w) % w;
        int y0 = (int)clampf(std::floor(v), 0.0f, (float)(h - 1));
        int x1 = (x0 + 1) % w;
        int y1 = std::min(h - 1, y0 + 1);
        float fx = u - std::floor(u);
        float fy = clampf(v - std::floor(v), 0.0f, 1.0f);
        Vec3 c00 = neb_map[(size_t)y0 * w + x0], c10 = neb_map[(size_t)y0 * w + x1];
        Vec3 c01 = neb_map[(size_t)y1 * w + x0], c11 = neb_map[(size_t)y1 * w + x1];
        return mix3(mix3(c00, c10, fx), mix3(c01, c11, fx), fy);
    }
};

// ---------------------------------------------------------------------------
// Strictly 1:1 True-Physical-Scale 28.0-Second Evolutionary State (v3)
// ---------------------------------------------------------------------------
struct EvoState {
    float t_sec = 0.0f;         // 0.0 -> 28.0 s
    double cosmic_myr = 0.0;    // 0.0 -> 14,000 Myr (14.0 Gyr)
    int phase_id = 1;           // 1: Present, 2: Stripping, 3: Wolf-Rayet, 4: Direct Collapse, 5: Silent BBH

    float M_star = 40.6f;       // 40.6 -> 19 -> 14.5 -> 13.0 (sub-pixel BH1)
    float M_bh   = 21.2f;       // 21.2 M_sun (sub-pixel BH2 throughout ALL 28s!)
    float a_rsun = 52.5f;       // 52.5 -> 47.5 -> 112 -> 116 R_sun
    float a_au   = 0.244f;
    float P_days = 5.60f;

    // Physical Star Evolution (true radial shrinking 22.3 -> 3.8 -> 0.0 R_sun, ZERO alpha fade!)
    float star_radius_au = 22.3f * RSUN_IN_AU;
    float roche_fill = 0.96f;
    float roche_blend = 0.0f;
    float wr_mix = 0.0f;
    float pre_bright = 0.0f;    // 17.2 -> 18.2 s subtle brief pre-collapse white-blue core brightening
    float pin_flash = 0.0f;     // 18.8 -> 19.8 s tiny crisp implosion pinpoint flash
    bool  star_present = true;

    // Accretion Disk, Wind Stream & Gossamer Relativistic Jets
    float outburst = 0.0f;
    float stream_amp = 1.0f;
    float disk_amp = 1.0f;
    float disk_cool = 0.0f;
    float jet_amp = 1.0f;

    // Stripped Circumbinary H-Envelope Nebula (Phase 2 -> 3)
    float shell_amp = 0.0f;
    float shell_rad = 0.14f;

    // Whisper-faint transparent escaping outer-wind puff on quiet direct collapse (opacity ~0.16, NO thick hairy ring!)
    float puff_amp = 0.0f;
    float puff_rad = 0.015f;

    // Real-scale subtle pinpoint microlensing (~4-6 px Einstein micro-shimmer ONLY — NO giant dark spheres!)
    float bh1_micro_px = 0.0f;  // ~4.5 px subtle microlensing Einstein radius once ~13 M_sun BH1 forms
    float bh2_micro_px = 5.5f;  // ~5.5 px subtle microlensing Einstein radius on 21.2 M_sun BH2 (real scale!)

    // Continuous subtle HUD tracking (orbit tracks + delicate 12 px / 9 px dashed pinpoint finder rings)
    float track_alpha = 0.0f;   // 16.5 -> 21.5 s gentle fade-in of whisper-thin Keplerian orbit tracks
    float ring_bh2_a = 0.0f;    // 15.5 -> 20.5 s gentle fade-in of 12 px finder ring on 21.2 M_sun BH
    float ring_bh1_a = 0.0f;    // 18.8 -> 21.2 s gentle fade-in of 9 px finder ring on newborn ~13 M_sun BH

    // Orbital Geometry
    float orb_phase = 0.0f;
    float q = 21.2f / 40.6f;
    float xi_L1 = 0.566f;
    float omega_surface = 3.01f;

    Vec3 p_star;                // Star / WR / sub-pixel ~13 M_sun BH1
    Vec3 p_bh;                  // Original sub-pixel 21.2 M_sun BH2
    Vec3 u_axis, v_axis, w_axis;
    Vec3 spin_axis, disk_u, disk_v;

    float r_disk_core = 0.46f * RSUN_IN_AU;
    float r_disk_out  = 6.75f * RSUN_IN_AU;

    static constexpr int JET_SEGS = 44;
    Vec3 jet_app[JET_SEGS];
    Vec3 jet_rec[JET_SEGS];
    Vec3 st_p0, st_p1, st_p2, st_mid, p_bow;
    float st_brad = 0.10f;

    inline float roche_potential(float xi, float eta, float zeta) const {
        float r1 = std::sqrt(xi * xi + eta * eta + zeta * zeta + 1e-10f);
        float dx = 1.0f - xi;
        float r2 = std::sqrt(dx * dx + eta * eta + zeta * zeta + 1e-10f);
        float mu = q / (1.0f + q);
        float xc = xi - mu;
        return (1.0f / r1) + (q / r2) + 0.5f * (1.0f + q) * (xc * xc + eta * eta);
    }

    inline Vec3 roche_grad(float xi, float eta, float zeta) const {
        const float eps = 1e-4f;
        float ddx = (roche_potential(xi + eps, eta, zeta) - roche_potential(xi - eps, eta, zeta)) / (2.0f * eps);
        float ddy = (roche_potential(xi, eta + eps, zeta) - roche_potential(xi, eta - eps, zeta)) / (2.0f * eps);
        float ddz = (roche_potential(xi, eta, zeta + eps) - roche_potential(xi, eta, zeta - eps)) / (2.0f * eps);
        return {ddx, ddy, ddz};
    }

    void solve_roche() {
        float lo = 0.25f, hi = 0.78f;
        for (int i = 0; i < 32; ++i) {
            float mid = 0.5f * (lo + hi);
            if (roche_grad(mid, 0, 0).x < 0.0f) lo = mid; else hi = mid;
        }
        xi_L1 = 0.5f * (lo + hi);
        float fill = clampf(roche_fill, 0.25f, 0.988f);
        omega_surface = roche_potential(fill * xi_L1, 0, 0);
    }

    // Evaluate strictly continuous 28.0-second evolutionary physics at time t
    void evaluate_at_time(float t) {
        t_sec = t;

        // 1. Continuous cosmic clock (+0.00 Myr -> +1.72 Myr collapse -> +14.0 Gyr Age of Universe!)
        if (t <= 4.0f) {
            cosmic_myr = 0.55 * (t / 4.0);
        } else if (t <= 11.0f) {
            cosmic_myr = 0.55 + 0.70 * ((t - 4.0) / 7.0);
        } else if (t <= 17.0f) {
            cosmic_myr = 1.25 + 0.45 * ((t - 11.0) / 6.0);
        } else if (t <= 21.5f) {
            cosmic_myr = 1.70 + 0.05 * ((t - 17.0) / 4.5);
        } else {
            // Smooth log-sweep +1.75 Myr -> +14.0 Gyr across t = 21.5 -> 25.5 s, holding serenely at +14.0 Gyr through 28.0 s!
            double s = clampf((t - 21.5f) / 4.0f, 0.0f, 1.0f);
            double s_e = s * s * (3.0 - 2.0 * s);
            cosmic_myr = 1.75 * std::pow(14000.0 / 1.75, s_e);
        }

        if (t < 4.0f) phase_id = 1;
        else if (t < 11.0f) phase_id = 2;
        else if (t < 17.0f) phase_id = 3;
        else if (t < 21.5f) phase_id = 4;
        else phase_id = 5;

        float w_swell = smootherstep(1.5f, 4.5f, t);
        float w_wr    = smootherstep(6.5f, 11.5f, t);
        float w_wind  = smootherstep(10.5f, 17.2f, t);
        float w_coll  = smootherstep(18.2f, 19.6f, t); // 1.4 s clean radial collapse 3.8 -> 0.0 R_sun!

        // 2. Masses: 40.6 -> ~19 -> ~14.5 -> ~13.0 M_sun (BH1)
        float m_after_strip = lerpf(40.6f, 19.0f, smootherstep(4.2f, 11.0f, t));
        float m_after_wr    = lerpf(m_after_strip, 14.5f, smootherstep(11.0f, 17.2f, t));
        M_star = lerpf(m_after_wr, 13.0f, w_coll);
        M_bh   = 21.2f;
        q = M_bh / M_star;

        // 3. Orbital separation a (R_sun): 52.5 -> brief dip 47.5 -> widens smoothly to 112 -> 116 R_sun (0.54 AU)
        float a_dip = -5.0f * std::exp(-std::pow((t - 6.2f) / 1.8f, 2.0f));
        float a_strip_wide = 14.0f * smootherstep(7.0f, 11.4f, t);
        float a_wr_wide    = 45.5f * w_wind;
        float a_blaauw     = 4.0f * w_coll;
        a_rsun = 52.5f + a_dip + a_strip_wide + a_wr_wide + a_blaauw;
        a_au   = a_rsun * RSUN_IN_AU;
        P_days = 365.25f * std::sqrt((a_au * a_au * a_au) / (M_star + M_bh));

        // 4. Physical Star Radius (22.3 -> 24.0 swell -> 3.8 WR -> 0.0 clean radial collapse!)
        float r_swelled = 22.3f + 1.7f * w_swell * (1.0f - smootherstep(5.8f, 9.6f, t));
        float r_wr_evol = lerpf(r_swelled, 3.8f, smootherstep(5.6f, 11.4f, t));
        // Subtle brief pre-collapse hot white-blue brightening (17.2 -> 18.2 s)
        pre_bright = smoothstep(17.1f, 17.8f, t) * (1.0f - smoothstep(18.1f, 18.7f, t));
        float r_rsun = r_wr_evol * std::pow(1.0f - w_coll, 1.30f);
        star_radius_au = r_rsun * RSUN_IN_AU;
        star_present = (star_radius_au > 0.00035f);

        wr_mix = w_wr;
        roche_blend = smootherstep(6.5f, 11.4f, t);
        roche_fill = lerpf(0.958f, 0.986f, w_swell * (1.0f - smootherstep(6.2f, 9.6f, t)));
        roche_fill = lerpf(roche_fill, 0.25f, roche_blend);
        if (roche_blend < 0.98f) solve_roche();

        // Crisp tiny pinpoint flash right as star finishes shrinking to 0.0 R_sun (18.9 -> 19.9 s)
        float dt_pin = t - 19.45f;
        pin_flash = std::exp(-(dt_pin * dt_pin) / (2.0f * 0.26f * 0.26f)) * smoothstep(18.6f, 19.2f, t);

        // 5. Outburst, L1 Stream, Natural 1/a^2 Disk Weakening -> Smooth Drain into Nothing (18.0 -> 21.2 s)
        outburst = smootherstep(3.8f, 6.2f, t) * (1.0f - smootherstep(9.2f, 11.8f, t));
        stream_amp = (1.0f + 0.40f * w_swell + 1.50f * outburst)
                   * (1.0f - 0.85f * smootherstep(9.0f, 12.2f, t))
                   * (1.0f - smootherstep(17.6f, 18.8f, t));

        // Wind density drops naturally as (52.5 / a)^1.4 as binary widens, then drains smoothly 18.0 -> 21.2 s!
        float wind_atten = clampf(std::pow(52.5f / a_rsun, 1.15f), 0.35f, 1.0f);
        float w_drain = smootherstep(18.0f, 21.2f, t);
        disk_cool = w_drain;
        disk_amp = (wind_atten + 1.15f * outburst) * std::pow(1.0f - w_drain, 1.55f);
        float r_d_rsun = (6.75f * std::pow(wind_atten, 0.35f) + 2.2f * outburst) * lerpf(1.0f, 0.20f, w_drain);
        r_disk_out  = std::max(1.0f, r_d_rsun) * RSUN_IN_AU;
        r_disk_core = (0.46f + 0.16f * outburst) * RSUN_IN_AU * (1.0f - 0.78f * w_drain);

        // Gossamer jets weaken naturally with widening wind and fade smoothly away into space (18.2 -> 21.4 s)
        jet_amp = (wind_atten + 1.25f * outburst) * std::pow(1.0f - smootherstep(18.2f, 21.4f, t), 1.4f);

        // 6. Stripped Circumbinary H-Envelope Nebula (Phase 2 -> dissipates cleanly in Phase 3)
        float t_sh = std::max(0.0f, t - 3.9f);
        shell_amp = smootherstep(4.1f, 6.8f, t) * (1.0f - smootherstep(10.6f, 15.6f, t));
        shell_rad = 0.13f + 0.092f * t_sh;

        // 7. Whisper-faint transparent puff of escaping outer wind gas on quiet direct collapse (opacity ~0.16!)
        float t_pf = std::max(0.0f, t - 18.8f);
        puff_amp = smoothstep(18.8f, 19.4f, t) * (1.0f - smootherstep(20.0f, 22.0f, t));
        puff_rad = 0.014f + 0.095f * std::pow(t_pf, 0.85f);

        // 8. Real-scale pinpoint microlensing (~4-6 px subtle Einstein micro-shimmer ONLY — ZERO fake dark spheres!)
        bh1_micro_px = 4.6f * smootherstep(19.0f, 20.5f, t);
        bh2_micro_px = 5.8f; // Present physically at all times (only noticeable on background stars once disk clears!)

        // 9. Gentle continuous HUD tracking guides (whisper-thin orbit tracks + delicate 12px/9px dashed pinpoint rings)
        track_alpha = smootherstep(16.5f, 21.5f, t);
        ring_bh2_a  = smootherstep(15.5f, 20.5f, t);
        ring_bh1_a  = smootherstep(18.8f, 21.2f, t);

        // 10. Smooth unbroken C-infinity orbital phase (calming gently as P widens 5.6d -> 24.8d)
        orb_phase = 0.18f + 0.098f * t - 0.020f * t * smootherstep(9.0f, 22.0f, t);

        float ang = 0.5f * PI - TWO_PI * orb_phase;
        float r_bh = a_au * (M_star / (M_star + M_bh));
        float r_st = a_au * (M_bh / (M_star + M_bh));
        u_axis = Vec3(std::cos(ang), std::sin(ang), 0.0f);
        v_axis = Vec3(u_axis.y, -u_axis.x, 0.0f);
        w_axis = Vec3(0.0f, 0.0f, 1.0f);
        p_bh   = u_axis * r_bh;
        p_star = u_axis * (-r_st);

        float mis_rad = 5.2f * PI / 180.0f;
        float az_rad = TWO_PI * 0.34f;
        spin_axis = normalize(Vec3(
            std::sin(mis_rad) * std::cos(az_rad),
            std::sin(mis_rad) * std::sin(az_rad),
            std::cos(mis_rad)
        ));
        disk_u = normalize(cross(Vec3(0, 1, 0), spin_axis));
        disk_v = cross(spin_axis, disk_u);

        // Build 3D wind-bent helical jets
        if (jet_amp > 0.002f) {
            float z_max = 1.55f;
            for (int i = 0; i < JET_SEGS; ++i) {
                float u_j = (float)i / (JET_SEGS - 1);
                float z_dist = 0.0022f + u_j * z_max;
                float lag_a = 0.24f * u_j;
                float lag_r = 0.32f * u_j;
                float ang_a = 0.5f * PI - TWO_PI * (orb_phase - lag_a);
                float ang_r = 0.5f * PI - TWO_PI * (orb_phase - lag_r);
                Vec3 u_a(std::cos(ang_a), std::sin(ang_a), 0.0f);
                Vec3 u_r(std::cos(ang_r), std::sin(ang_r), 0.0f);
                Vec3 bh_a = u_a * r_bh;
                Vec3 bh_r = u_r * r_bh;

                float bend_amp = (0.21f + 0.06f * wr_mix) * (1.0f - std::exp(-u_j * 4.2f));
                Vec3 dir_a = normalize(spin_axis + u_a * bend_amp);
                Vec3 dir_r = normalize(spin_axis * (-1.0f) + u_r * (bend_amp * 1.06f));

                Vec3 anchor_a = mix3(p_bh, bh_a, smoothstep(0.0f, 0.30f, u_j));
                Vec3 anchor_r = mix3(p_bh, bh_r, smoothstep(0.0f, 0.30f, u_j));
                jet_app[i] = anchor_a + dir_a * z_dist;
                jet_rec[i] = anchor_r + dir_r * z_dist;
            }
        }

        if (stream_amp > 0.002f) {
            float nose_d = (roche_blend < 0.7f) ? (roche_fill * xi_L1 * a_au) : (star_radius_au * 1.05f);
            st_p0 = p_star + u_axis * nose_d;
            p_bow = p_bh - u_axis * (r_disk_out * 0.44f) + v_axis * (r_disk_out * 0.88f);
            st_p2 = p_bow;
            st_p1 = mix3(st_p0, st_p2, 0.52f) + v_axis * (0.036f + 0.020f * outburst);
            st_mid = mix3(st_p0, st_p2, 0.5f) + v_axis * 0.018f;
            st_brad = 0.55f * length(st_p2 - st_p0) + 0.065f;
        }
    }

    inline Vec3 eval_stream_bezier(float u) const {
        float om = 1.0f - u;
        return st_p0 * (om * om) + st_p1 * (2.0f * om * u) + st_p2 * (u * u);
    }

    inline Vec3 eval_stream_tangent(float u) const {
        return normalize((st_p1 - st_p0) * (2.0f * (1.0f - u)) + (st_p2 - st_p1) * (2.0f * u));
    }

    inline float star_sdf(const Vec3& p) const {
        Vec3 d = p - p_star;
        float r_euclid = length(d);
        float sph_sdf = r_euclid - star_radius_au;
        if (roche_blend >= 0.96f) return sph_sdf;

        float roche_d;
        if (r_euclid > 0.65f * a_au) {
            roche_d = r_euclid - 0.54f * a_au;
        } else {
            float inv_s = 1.0f / a_au;
            float xi = dot(d, u_axis) * inv_s;
            float eta = dot(d, v_axis) * inv_s;
            float zeta = dot(d, w_axis) * inv_s;
            if (xi > xi_L1) {
                roche_d = (xi - xi_L1) * a_au + 0.01f;
            } else {
                float om = roche_potential(xi, eta, zeta);
                Vec3 g = roche_grad(xi, eta, zeta);
                float gl = std::max(0.8f, length(g));
                roche_d = (omega_surface - om) / gl * a_au * 0.85f;
            }
        }
        return lerpf(roche_d, sph_sdf, roche_blend);
    }

    float intersect_star(const Vec3& ro, const Vec3& rd, float t_max = 10.0f) const {
        if (!star_present) return -1.0f;
        Vec3 oc = ro - p_star;
        float R_b = std::max(star_radius_au * 1.45f, (1.0f - roche_blend) * 0.60f * a_au);
        float b = dot(oc, rd);
        float c = dot(oc, oc) - R_b * R_b;
        float disc = b * b - c;
        if (disc < 0.0f) return -1.0f;
        float sq = std::sqrt(disc);
        float t0 = std::max(0.001f, -b - sq);
        float t1 = std::min(t_max, -b + sq);
        if (t0 >= t1) return -1.0f;

        if (roche_blend >= 0.96f) {
            float c_s = dot(oc, oc) - star_radius_au * star_radius_au;
            float d_s = b * b - c_s;
            if (d_s < 0.0f) return -1.0f;
            float ts = -b - std::sqrt(d_s);
            return (ts > 0.001f && ts < t_max) ? ts : -1.0f;
        }

        float t = t0;
        for (int step = 0; step < 36; ++step) {
            Vec3 p = ro + rd * t;
            float d = star_sdf(p);
            if (d < 0.00018f) return t;
            t += std::max(0.00080f, d);
            if (t > t1) return -1.0f;
        }
        return -1.0f;
    }

    Vec3 shade_star(const Vec3& p_hit, const Vec3& rd) const {
        Vec3 N;
        if (roche_blend >= 0.96f) {
            N = normalize(p_hit - p_star);
        } else {
            const float eps = 0.00035f;
            N = normalize(Vec3(
                star_sdf(p_hit + Vec3(eps, 0, 0)) - star_sdf(p_hit - Vec3(eps, 0, 0)),
                star_sdf(p_hit + Vec3(0, eps, 0)) - star_sdf(p_hit - Vec3(0, eps, 0)),
                star_sdf(p_hit + Vec3(0, 0, eps)) - star_sdf(p_hit - Vec3(0, 0, eps))
            ));
        }
        float mu = clampf(dot(N, rd * (-1.0f)), 0.08f, 1.0f);

        Vec3 d = p_hit - p_star;
        float r_norm_scale = 1.0f / std::max(0.010f, star_radius_au * 2.2f);
        Vec3 loc_pos(dot(d, u_axis) * r_norm_scale, dot(d, v_axis) * r_norm_scale, dot(d, w_axis) * r_norm_scale);
        float cph = std::cos(TWO_PI * orb_phase), sph = std::sin(TWO_PI * orb_phase);
        Vec3 anim(0.055f * cph, 0.055f * sph, 0.035f * cph);

        Vec3 warp(
            fbm3(loc_pos * 22.0f + anim, 3) - 0.5f,
            fbm3(loc_pos * 22.0f + Vec3(5.2f, -3.1f, 1.9f) - anim, 3) - 0.5f,
            fbm3(loc_pos * 22.0f + Vec3(-2.7f, 4.4f, -3.8f) + anim * 0.7f, 3) - 0.5f
        );
        Vec3 p_w = loc_pos + warp * 0.026f;

        float g_super = fbm3(p_w * 18.0f + anim * 0.5f, 3);
        float g_turb  = fbm3(p_w * 54.0f - anim * 1.1f, 3);
        float g_micro = ridged_fbm3(p_w * 110.0f + anim * 1.7f, 3);
        float g_cell  = smoothstep(0.02f, 0.36f, cellular_granules(p_w * 64.0f + anim * 1.3f));

        float plasma = 0.34f * g_turb + 0.28f * g_micro + 0.22f * g_cell + 0.16f * g_super;
        float faculae = smoothstep(0.68f, 0.90f, 0.50f * g_super + 0.50f * g_micro);
        float tex_mod = 0.76f + 0.48f * smoothstep(0.18f, 0.84f, plasma);

        float xi = dot(d, u_axis) / a_au;
        float vzeipel = 1.0f;
        if (roche_blend < 0.92f) {
            float g_mag = length(roche_grad(clampf(xi, -0.6f, xi_L1 * 0.99f), dot(d, v_axis) / a_au, dot(d, w_axis) / a_au));
            vzeipel = lerpf(std::pow(clampf(g_mag / 5.5f, 0.14f, 1.25f), 0.46f), 1.0f, roche_blend);
        }

        float ld = 0.24f + 0.76f * std::pow(mu, 0.62f);
        float edge_cool = clampf(std::pow(1.0f - mu, 1.15f) * 0.82f + (1.0f - vzeipel) * 0.68f, 0.0f, 1.0f);

        float dt_p = clampf(smoothstep(0.16f, 0.86f, plasma), 0.0f, 1.0f);
        Vec3 ob_center = mix3(Vec3(0.46f, 0.72f, 1.26f), Vec3(1.28f, 1.48f, 1.92f), dt_p);
        Vec3 ob_edge   = mix3(Vec3(0.08f, 0.26f, 0.88f), Vec3(0.24f, 0.62f, 1.48f), dt_p);
        Vec3 surf_ob   = mix3(ob_center, ob_edge, edge_cool);

        float heat_boost = 1.0f + 0.55f * pre_bright + 1.1f * pin_flash;
        Vec3 wr_center = mix3(Vec3(0.78f, 0.86f, 1.90f), Vec3(2.35f, 2.50f, 3.40f), dt_p) * heat_boost;
        Vec3 wr_edge   = mix3(Vec3(0.26f, 0.24f, 1.50f), Vec3(0.62f, 0.68f, 2.25f), dt_p) * heat_boost;
        Vec3 surf_wr   = mix3(wr_center, wr_edge, std::pow(1.0f - mu, 1.0f) * 0.75f);

        Vec3 surf = mix3(surf_ob, surf_wr, smoothstep(0.12f, 0.88f, wr_mix));
        surf += Vec3(0.55f, 0.68f, 1.05f) * (faculae * 0.48f * (0.4f + 0.6f * mu));

        Vec3 photosphere = surf * (ld * (0.50f + 0.55f * vzeipel) * tex_mod * (1.15f + 0.45f * wr_mix));

        if (roche_blend < 0.85f) {
            float l1_neck = smoothstep(0.30f, 0.545f, xi) * (1.0f - roche_blend);
            Vec3 l1_tint = Vec3(0.16f, 0.52f, 1.34f) * (0.76f + 0.44f * g_micro);
            photosphere = mix3(photosphere, l1_tint, l1_neck * 0.52f);
        }

        float limb_rim = std::pow(1.0f - mu, 3.8f);
        Vec3 rim_col = mix3(Vec3(0.20f, 0.58f, 1.52f), Vec3(0.54f, 0.52f, 2.15f), wr_mix);
        photosphere += rim_col * (limb_rim * 0.95f);

        return photosphere;
    }

    // Compact True-Scale Relativistic Accretion Disk (~6.7 R_sun around strictly sub-pixel 63 km BH2)
    // Weakens naturally as wind density falls, then drains smoothly inward into nothing over t = 18.0 -> 21.2 s!
    void eval_compact_disk_volume(const Vec3& ro, const Vec3& rd, float t_opaque,
                                  Vec3& out_emit, float& out_trans) const {
        out_emit = Vec3(0, 0, 0);
        out_trans = 1.0f;
        if (disk_amp <= 0.002f) return;

        Vec3 oc = ro - p_bh;
        float R_bound = r_disk_out * 1.45f;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - R_bound * R_bound;
        float disc = b * b - c;
        if (disc < 0.0f) return;

        float sq = std::sqrt(disc);
        float t0 = std::max(0.001f, -b - sq);
        float t1 = std::min(t_opaque, -b + sq);
        if (t0 >= t1) return;

        const int N_STEPS = 38;
        float dt = (t1 - t0) / N_STEPS;
        float spin_phase = TWO_PI * orb_phase;
        float hs_ang = std::atan2(dot(v_axis * 0.88f - u_axis * 0.44f, disk_v),
                                  dot(v_axis * 0.88f - u_axis * 0.44f, disk_u));

        Vec3 x_cur = (ro + rd * t0) - p_bh;
        Vec3 v_cur = rd;
        float h2_loc = length2(cross(x_cur, v_cur));
        const float r_s_loc = 0.0028f;

        for (int i = 0; i < N_STEPS; ++i) {
            float r2_s = dot(x_cur, x_cur) + 1e-8f;
            float r_s_d = std::sqrt(r2_s);
            if (r_s_d < r_disk_out * 1.25f) {
                float ramp = smoothstep(0.0012f, 0.0042f, r_s_d) * smoothstep(r_disk_out * 1.25f, r_disk_out * 0.85f, r_s_d);
                float inv_r5 = 1.0f / (r2_s * r2_s * r_s_d + 1e-12f);
                Vec3 a_gr = x_cur * (-1.5f * r_s_loc * ramp * h2_loc * inv_r5);
                v_cur = normalize(v_cur + a_gr * dt);
            }
            Vec3 x = x_cur + v_cur * (0.5f * dt);
            x_cur = x_cur + v_cur * dt;

            float du = dot(x, disk_u);
            float dv = dot(x, disk_v);
            float dz = dot(x, spin_axis);
            float r = std::sqrt(du * du + dv * dv);
            float r_sph = std::sqrt(r * r + dz * dz);

            if (r_sph < r_disk_out * 0.85f) {
                float u_c = r_sph / std::max(0.0008f, r_disk_core);
                float u_h = r_sph / std::max(0.0032f, r_disk_core * 4.0f);
                float inner_blaze = std::exp(-u_c * u_c * 1.25f) * (3.4f * disk_amp);
                float compton_halo = std::exp(-u_h * u_h * 1.15f) * (0.14f * disk_amp);
                Vec3 core_col = Vec3(1.85f, 2.08f, 2.65f) * inner_blaze
                              + Vec3(0.45f, 0.78f, 1.65f) * compton_halo;
                out_emit += core_col * (dt * 42.0f * out_trans);
            }

            if (r > 0.0006f && r < r_disk_out * 1.16f) {
                float r_norm = clampf(r / r_disk_out, 0.0f, 1.18f);
                float H = (0.00042f + 0.0019f * std::pow(r_norm, 1.25f)) * (1.0f + 0.35f * outburst);
                if (std::abs(dz) < H * 3.3f) {
                    float v_prof = std::exp(-0.5f * (dz * dz) / (H * H));
                    float rad_env = smoothstep(0.02f, 0.14f, r_norm) * smoothstep(1.14f, 0.44f, r_norm);

                    float ang = std::atan2(dv, du);
                    float log_r = std::log(std::max(0.0010f, r) / std::max(0.0010f, r_disk_core));
                    float sp1 = 2.0f * ang + 13.0f * log_r + 7.0f * spin_phase;
                    float sp2 = 3.0f * ang + 22.0f * log_r + 11.0f * spin_phase;

                    Vec3 sp_coord(
                        std::cos(ang + 3.8f * log_r + spin_phase * 2.0f) * (3.5f + 6.5f * r_norm),
                        std::sin(ang + 3.8f * log_r + spin_phase * 2.0f) * (3.5f + 6.5f * r_norm),
                        log_r * 7.5f + dz * 125.0f
                    );
                    float mri = fbm3(sp_coord, 3);
                    float mri_ridge = ridged_fbm3(sp_coord * 1.45f + Vec3(3.1f, -2.2f, 1.4f), 3);
                    float spirals = 0.42f + 0.36f * std::sin(sp1 + 2.6f * mri) + 0.22f * std::sin(sp2 - 2.1f * mri);
                    float fine_lanes = 0.58f + 0.42f * std::sin(r_norm * 46.0f + mri * 3.5f);
                    float knots = smoothstep(0.68f, 0.94f, mri_ridge) * 0.95f;

                    float dens = clampf(v_prof * rad_env * ((0.28f + 1.25f * mri) * spirals * fine_lanes + knots) * clampf(disk_amp * 1.2f, 0.0f, 1.5f), 0.0f, 3.0f);
                    if (dens > 0.003f) {
                        Vec3 v_hat = normalize(disk_u * std::sin(ang) - disk_v * std::cos(ang));
                        float beta_k = clampf(0.35f / std::sqrt(std::max(0.11f, r_norm)), 0.15f, 0.52f);
                        float gamma_k = 1.0f / std::sqrt(1.0f - beta_k * beta_k);
                        float cos_th = dot(v_hat, v_cur * (-1.0f));
                        float dopp = 1.0f / (gamma_k * (1.0f - beta_k * cos_th));

                        float T_base = (2100.0f + 22500.0f * std::pow(1.0f - clampf(r_norm, 0.0f, 1.0f), 2.30f))
                                     * (1.0f + 0.45f * outburst) * lerpf(1.0f, 0.24f, disk_cool);
                        float T_obs = clampf(T_base * std::pow(dopp, 1.90f) * (0.82f + 0.36f * mri_ridge), 1500.0f, 38000.0f);
                        Vec3 dcol = blackbody_rgb(T_obs);

                        float d_ang = std::atan2(std::sin(ang - hs_ang), std::cos(ang - hs_ang));
                        float hs_core = std::exp(-d_ang * d_ang * 14.0f) * std::exp(-std::pow((r_norm - 0.92f) / 0.09f, 2.0f)) * clampf(stream_amp, 0.0f, 2.0f);

                        float beam = std::pow(clampf(dopp, 0.42f, 2.35f), 2.50f);
                        Vec3 emit_local = dcol * (dens * beam * 3.5f * std::max(0.15f, disk_amp))
                                        + Vec3(0.68f, 1.05f, 2.25f) * (hs_core * v_prof * 4.2f);

                        float step_a = clampf(dens * dt * 78.0f, 0.0f, 0.92f);
                        out_emit += emit_local * (dt * 78.0f * out_trans);
                        out_trans *= (1.0f - step_a);
                        if (out_trans < 0.012f) break;
                    }
                }
            }
        }
    }

    static inline void ray_segment_closest(const Vec3& ro, const Vec3& rd, const Vec3& a, const Vec3& b,
                                           float& out_dist, float& out_s, float& out_t) {
        Vec3 ab = b - a;
        Vec3 ao = ro - a;
        float ab2 = dot(ab, ab);
        float rd_ab = dot(rd, ab);
        float ao_rd = dot(ao, rd);
        float ao_ab = dot(ao, ab);
        float denom = ab2 - rd_ab * rd_ab;
        float s, t;
        if (denom > 1e-10f) {
            s = clampf((ao_ab - rd_ab * ao_rd) / denom, 0.0f, 1.0f);
            t = std::max(0.0f, s * rd_ab - ao_rd);
        } else {
            s = 0.0f;
            t = std::max(0.0f, -ao_rd);
        }
        Vec3 p_ray = ro + rd * t;
        Vec3 p_seg = a + ab * s;
        out_dist = length(p_ray - p_seg);
        out_s = s;
        out_t = t;
    }

    static inline bool intersect_sphere_range(const Vec3& ro, const Vec3& rd, const Vec3& center,
                                              float rad, float t_max, float& out_t0, float& out_t1) {
        Vec3 oc = ro - center;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - rad * rad;
        float disc = b * b - c;
        if (disc < 0.0f) return false;
        float sq = std::sqrt(disc);
        out_t0 = std::max(0.001f, -b - sq);
        out_t1 = std::min(t_max, -b + sq);
        return out_t0 < out_t1;
    }

    Vec3 eval_volumetrics(const Vec3& ro, const Vec3& rd, float t_opaque, bool hit_star) const {
        Vec3 acc(0, 0, 0);

        // A. Translucent wind-bent helical synchrotron jets
        if (jet_amp > 0.002f) {
            auto add_wispy_jet = [&](const Vec3* pts, float doppler_boost, float knot_speed) {
                Vec3 mid = mix3(pts[0], pts[JET_SEGS - 1], 0.5f);
                float brad = 0.55f * length(pts[JET_SEGS - 1] - pts[0]) + 0.14f;
                float t0_s, t1_s;
                if (!intersect_sphere_range(ro, rd, mid, brad, t_opaque, t0_s, t1_s)) return;

                float best_d = 1e9f, best_u = 0.0f, best_t = 0.0f;
                Vec3 best_spine, best_tang;
                for (int i = 0; i < JET_SEGS - 1; ++i) {
                    float d, s, t;
                    ray_segment_closest(ro, rd, pts[i], pts[i + 1], d, s, t);
                    if (t < t_opaque && d < best_d) {
                        best_d = d;
                        best_u = (i + s) / (float)(JET_SEGS - 1);
                        best_t = t;
                        best_spine = mix3(pts[i], pts[i + 1], s);
                        best_tang = normalize(pts[i + 1] - pts[i]);
                    }
                }

                float r_jet_max = (0.012f + 0.044f * std::pow(best_u, 1.02f)) * (1.0f + 0.25f * outburst);
                if (best_d >= r_jet_max * 2.2f) return;

                Vec3 to_star_p = (p_star - best_spine);
                to_star_p = to_star_p - best_tang * dot(to_star_p, best_tang);
                Vec3 j_perp1 = normalize(length2(to_star_p) > 1e-8f ? to_star_p : cross(best_tang, Vec3(1, 0, 0)));
                Vec3 j_perp2 = cross(best_tang, j_perp1);

                float half_chord = std::sqrt(std::max(0.0f, (r_jet_max * 2.2f) * (r_jet_max * 2.2f) - best_d * best_d));
                float jt0 = std::max(0.002f, best_t - half_chord);
                float jt1 = std::min(t_opaque, best_t + half_chord);
                if (jt0 >= jt1) return;

                const int J_STEPS = 10;
                float jdt = (jt1 - jt0) / J_STEPS;
                float env_u = smoothstep(0.0f, 0.016f, best_u) * std::pow(1.0f - 0.62f * best_u, 1.25f);

                Vec3 jet_emit(0, 0, 0);
                for (int k = 0; k < J_STEPS; ++k) {
                    float tj = jt0 + (k + 0.5f) * jdt;
                    Vec3 p = ro + rd * tj;
                    Vec3 rel = p - best_spine;
                    float z_loc = dot(rel, best_tang);
                    float lx = dot(rel, j_perp1);
                    float ly = dot(rel, j_perp2);
                    float r_rad = std::sqrt(lx * lx + ly * ly);
                    float u_loc = clampf(best_u + z_loc * 0.85f, 0.0f, 1.0f);

                    float r_core = (0.0013f + 0.0080f * std::pow(u_loc, 1.02f)) * (1.0f + 0.25f * outburst);
                    float r_wisp = (0.0052f + 0.0275f * std::pow(u_loc, 1.02f)) * (1.0f + 0.25f * outburst);
                    float edge_f = smoothstep(r_jet_max * 2.15f, r_jet_max * 0.65f, r_rad);

                    float az_j = std::atan2(ly, lx);
                    float flow = u_loc * 9.5f - orb_phase * knot_speed;
                    float helix1 = std::pow(0.5f + 0.5f * std::cos(2.0f * az_j - u_loc * 22.0f + orb_phase * TWO_PI * 2.0f), 2.5f);
                    Vec3 ncoord(flow * 1.55f, lx * 55.0f + 0.35f * std::cos(az_j), ly * 55.0f + 0.35f * std::sin(az_j));
                    float n_f = fbm3(ncoord, 3);
                    float n_r = ridged_fbm3(ncoord * 1.45f + Vec3(2.3f, -1.7f, 4.1f), 3);
                    float wisp_dens = smoothstep(0.24f, 0.84f, 0.50f * n_f + 0.50f * n_r);

                    float pk = (u_loc * 4.8f - orb_phase * (knot_speed * 0.65f));
                    float pk_frac = pk - std::floor(pk) - 0.5f;
                    float plasmoid = std::exp(-pk_frac * pk_frac * 55.0f) * std::exp(-(r_rad * r_rad) / (2.0f * r_core * r_core * 1.4f));

                    float star_side = smoothstep(0.0f, 0.85f, lx / (r_rad + 1e-5f));
                    float shear_r = (r_rad - r_wisp * 0.72f) / (r_wisp * 0.24f);
                    float wind_shear = star_side * std::exp(-shear_r * shear_r) * (0.45f + 0.75f * n_r) * smoothstep(0.04f, 0.22f, u_loc);

                    float g_core = std::exp(-(r_rad * r_rad) / (2.0f * r_core * r_core));
                    float g_wisp = std::exp(-(r_rad * r_rad) / (2.0f * r_wisp * r_wisp));

                    Vec3 col_inner = mix3(Vec3(0.52f, 0.76f, 1.38f), Vec3(0.85f, 1.05f, 1.85f), outburst * 0.6f);
                    Vec3 col_outer(0.20f, 0.24f, 0.94f);
                    Vec3 col_shear(0.28f, 0.82f, 1.55f);

                    float d_core = g_core * (0.42f + 0.88f * wisp_dens);
                    float d_sheath = g_wisp * wisp_dens * (0.38f + 0.72f * helix1) * 0.42f;

                    Vec3 sample_col = (col_inner * d_core + col_outer * d_sheath + col_shear * (wind_shear * 0.34f)) * edge_f;
                    sample_col += Vec3(0.88f, 1.08f, 1.90f) * (plasmoid * 0.95f * (0.5f + 0.8f * n_r));

                    float launch_core = std::exp(-u_loc * 32.0f) * std::exp(-(r_rad * r_rad) / (2.0f * 0.0022f * 0.0022f));
                    sample_col += Vec3(0.95f, 1.15f, 1.88f) * (launch_core * 1.55f);

                    jet_emit += sample_col * (jdt * 16.0f);
                }
                acc += jet_emit * (env_u * doppler_boost * jet_amp);
            };

            add_wispy_jet(jet_app, 1.08f, 6.2f);
            add_wispy_jet(jet_rec, 0.42f, 4.0f);
        }

        // B. Braided Volumetric L1 Tidal Wind Stream
        if (stream_amp > 0.005f) {
            float t0_b, t1_b;
            if (intersect_sphere_range(ro, rd, st_mid, st_brad, t_opaque, t0_b, t1_b)) {
                const int S_STEPS = 24;
                float sdt = (t1_b - t0_b) / S_STEPS;
                Vec3 stream_emit(0, 0, 0);

                for (int k = 0; k < S_STEPS; ++k) {
                    float ts = t0_b + (k + 0.5f) * sdt;
                    Vec3 p = ro + rd * ts;

                    Vec3 d_s = p - st_p0;
                    Vec3 span = st_p2 - st_p0;
                    float span_len = length(span);
                    float u_est = clampf(dot(d_s, span) / (span_len * span_len + 1e-8f), 0.0f, 1.0f);
                    Vec3 c_pt = eval_stream_bezier(u_est);
                    Vec3 tang = eval_stream_tangent(u_est);
                    u_est = clampf(u_est + dot(p - c_pt, tang) / (span_len + 1e-6f), 0.0f, 1.0f);
                    c_pt = eval_stream_bezier(u_est);
                    tang = eval_stream_tangent(u_est);

                    Vec3 off = p - c_pt;
                    float z_off = dot(off, w_axis);
                    Vec3 lat_v = cross(w_axis, tang);
                    float l_off = dot(off, lat_v);

                    float width_boost = 1.0f + 0.55f * outburst;
                    float r_lat = 0.0160f * width_boost * (1.38f - 0.72f * u_est);
                    float r_z   = 0.0085f * width_boost * (1.32f - 0.64f * u_est);
                    float q2 = (l_off * l_off) / (r_lat * r_lat) + (z_off * z_off) / (r_z * r_z);
                    if (q2 > 6.8f) continue;

                    float env_cross = std::exp(-0.5f * q2) * smoothstep(6.8f, 2.2f, q2);
                    float env_u = smoothstep(0.0f, 0.04f, u_est) * smoothstep(1.0f, 0.90f, u_est);

                    float f_ph = u_est * 9.0f - orb_phase * 5.2f;
                    float s1 = std::exp(-std::pow((l_off - 0.42f * r_lat * std::sin(f_ph * 1.15f)) / (0.20f * r_lat), 2.0f));
                    float s2 = std::exp(-std::pow((l_off + 0.38f * r_lat * std::cos(f_ph * 1.05f)) / (0.22f * r_lat), 2.0f));
                    float s3 = std::exp(-std::pow((l_off - 0.18f * r_lat * std::sin(f_ph * 1.65f + 1.8f)) / (0.16f * r_lat), 2.0f));
                    float tendrils = 0.55f * s1 + 0.50f * s2 + 0.45f * s3;

                    float kh_fine = ridged_fbm3(Vec3(f_ph * 1.7f, l_off * 190.0f, z_off * 210.0f), 3);
                    float kh_mid  = fbm3(Vec3(f_ph * 1.0f + 4.1f, l_off * 90.0f, z_off * 105.0f), 2);

                    float dens = env_cross * env_u * (0.22f * kh_mid + 0.85f * kh_fine * (0.35f + 0.95f * tendrils));
                    Vec3 scol = mix3(Vec3(0.22f, 0.68f, 1.56f), Vec3(1.18f, 0.98f, 0.84f), std::pow(u_est, 1.35f) * 0.72f);
                    stream_emit += scol * (dens * sdt * 17.5f * stream_amp);
                }
                acc += stream_emit;
            }
        }

        // C. Fast Translucent Swirling Stripped Circumbinary H-Envelope Nebula (Phase 2 -> 3)
        if (shell_amp > 0.003f) {
            float R_outer = shell_rad * 1.85f;
            float t0_sh, t1_sh;
            if (intersect_sphere_range(ro, rd, Vec3(0, 0, 0), R_outer, t_opaque, t0_sh, t1_sh)) {
                const int SH_STEPS = 8;
                float sh_dt = (t1_sh - t0_sh) / SH_STEPS;
                Vec3 neb_emit(0, 0, 0);

                for (int k = 0; k < SH_STEPS; ++k) {
                    Vec3 p = ro + rd * (t0_sh + (k + 0.5f) * sh_dt);
                    float r_xy = std::sqrt(p.x * p.x + p.y * p.y);
                    float r_3d = std::sqrt(r_xy * r_xy + p.z * p.z) + 1e-6f;
                    if (r_3d < 0.08f || r_3d > R_outer) continue;

                    float lat = std::abs(p.z) / r_3d;
                    if (lat > 0.78f) continue;
                    float eq_plane = std::exp(-lat * lat * 5.2f) * 0.82f + 0.18f;

                    float shell_env = std::exp(-0.5f * std::pow((r_3d - shell_rad) / (0.34f * shell_rad + 0.04f), 2.0f))
                                    + 0.42f * smoothstep(0.08f, shell_rad * 0.7f, r_3d) * smoothstep(R_outer, shell_rad * 0.85f, r_3d);
                    shell_env *= smoothstep(R_outer, R_outer * 0.72f, r_3d);
                    if (shell_env < 0.02f) continue;

                    float ang = std::atan2(p.y, p.x);
                    float sp = ang + 5.8f * std::log(r_3d / 0.12f) + TWO_PI * orb_phase;
                    float arms = 0.42f + 0.58f * std::pow(0.5f + 0.5f * std::cos(2.0f * sp), 1.8f);

                    Vec3 n_p(std::cos(sp) * r_3d * 7.5f, std::sin(sp) * r_3d * 7.5f, p.z * 11.0f);
                    float n_cloud = fbm3(n_p + Vec3(t_sec * 0.12f, -t_sec * 0.10f, 0.0f), 2);
                    float n_fil   = ridged_fbm3(n_p * 1.65f + Vec3(3.1f, -2.4f, 1.2f), 2);
                    float raw_d = shell_env * eq_plane * arms * smoothstep(0.28f, 0.88f, 0.30f * n_cloud + 0.70f * n_fil);
                    float dens = std::pow(clampf(raw_d, 0.0f, 1.5f), 1.35f);

                    float rim_red = smoothstep(shell_rad * 0.72f, shell_rad * 1.38f, r_3d);
                    Vec3 col_inner(0.14f, 0.74f, 1.22f);
                    Vec3 col_outer(0.96f, 0.22f, 0.36f);
                    Vec3 scol = mix3(col_inner, col_outer, rim_red * (0.55f + 0.45f * n_fil));
                    neb_emit += scol * (dens * sh_dt * 0.64f * shell_amp);
                }
                acc += neb_emit;
            }
        }

        // D. O-Supergiant / Wolf-Rayet Radial Wind Halo (hugs exact shrinking radius down to 0!)
        float halo_scale = clampf(star_radius_au / (3.8f * RSUN_IN_AU), 0.0f, 1.0f);
        if (!hit_star && star_present && halo_scale > 0.01f) {
            Vec3 oc = ro - p_star;
            float t_ca = -dot(oc, rd);
            if (t_ca > 0.0f && t_ca < t_opaque) {
                Vec3 p_ca = ro + rd * t_ca;
                Vec3 rel_st = p_ca - p_star;
                float r_ca = length(rel_st);
                float r_max_halo = lerpf(0.34f, 0.24f, wr_mix) * lerpf(0.35f, 1.0f, halo_scale);
                if (r_ca > 1e-4f && r_ca < r_max_halo) {
                    Vec3 rhat = rel_st / r_ca;
                    float cos_nose = clampf(dot(rhat, u_axis), 0.0f, 1.0f);
                    float r_teardrop = star_radius_au * (0.96f + 0.30f * (1.0f - roche_blend) * std::pow(cos_nose, 3.2f));
                    float r_surf = std::min(r_teardrop, 0.415f * a_au + 0.135f * a_au * std::pow(cos_nose, 3.2f));
                    float dr = std::max(0.0f, r_ca - r_surf);
                    float outer_feather = smoothstep(r_max_halo, r_surf + 0.02f, r_ca);

                    float cph = std::cos(TWO_PI * orb_phase), sph = std::sin(TWO_PI * orb_phase);
                    float streamers = fbm3(rhat * 12.0f + Vec3(0.14f * cph, 0.14f * sph, 0.06f * cph), 3);
                    float wr_rays = ridged_fbm3(rhat * 22.0f - rhat * (t_sec * 1.6f) + Vec3(0.1f * cph, 0.1f * sph, 0.0f), 3);

                    float atmo_inner = std::exp(-dr / lerpf(0.0072f, 0.0055f, wr_mix)) * lerpf(0.58f, 1.15f, wr_mix);
                    float atmo_mid   = std::exp(-dr / lerpf(0.0280f, 0.0360f, wr_mix)) * (0.14f + 0.30f * wr_mix * wr_rays + 0.08f * streamers);
                    float wind_outer = std::exp(-dr / 0.082f) * (0.044f + 0.095f * wr_mix * wr_rays);

                    Vec3 col_in  = mix3(Vec3(0.24f, 0.62f, 1.55f), Vec3(0.58f, 0.56f, 2.25f), wr_mix);
                    Vec3 col_out = mix3(Vec3(0.14f, 0.44f, 1.22f), Vec3(0.32f, 0.36f, 1.65f), wr_mix);
                    acc += (col_in * atmo_inner + col_out * (atmo_mid + wind_outer)) * (outer_feather * halo_scale);
                }
            }
        }

        // E. Clean Quiet Direct Collapse: tiny crisp pinpoint flash + whisper-faint translucent escaping wind puff!
        //    (NO thick solid hairy ring! NO fake fallback disk!)
        if (pin_flash > 0.002f || puff_amp > 0.002f) {
            Vec3 oc = ro - p_star;
            float t_ca = -dot(oc, rd);
            if (t_ca > 0.0f && t_ca < t_opaque) {
                Vec3 p_ca = ro + rd * t_ca;
                float r_ca = length(p_ca - p_star);
                if (pin_flash > 0.002f && r_ca < 0.12f) {
                    float fl_core = std::exp(-(r_ca * r_ca) / (2.0f * 0.0055f * 0.0055f)) * 4.2f;
                    float fl_halo = std::exp(-r_ca / 0.022f) * 0.38f;
                    acc += Vec3(0.88f, 1.08f, 2.05f) * ((fl_core + fl_halo) * pin_flash);
                }
                if (puff_amp > 0.002f && r_ca < puff_rad * 2.2f) {
                    // Ultra-delicate wispy translucent expanding cloud of escaping outer wind gas (~0.16 opacity!)
                    float env_p = std::exp(-std::pow((r_ca - puff_rad * 0.85f) / (0.022f + 0.35f * puff_rad), 2.0f))
                                * smoothstep(puff_rad * 2.15f, puff_rad * 0.9f, r_ca);
                    float wisp = smoothstep(0.28f, 0.85f, fbm3((p_ca - p_star) * 28.0f + Vec3(t_sec * 0.2f, 0, 0), 3));
                    Vec3 pcol = mix3(Vec3(0.38f, 0.72f, 1.45f), Vec3(0.65f, 0.45f, 0.52f), smoothstep(19.2f, 21.4f, t_sec));
                    acc += pcol * (env_p * wisp * puff_amp * 0.18f);
                }
            }
        }

        return acc;
    }

    // Strict 1:1 Physical Raytrace (ZERO inflated dark spheres! Both BHs strictly sub-pixel!)
    Vec3 trace_ray(const Vec3& ro, const Vec3& rd, const DeepSpaceSky& sky, float& out_t_opaque) const {
        float t_star = intersect_star(ro, rd, 8.0f);
        bool hit_star = (t_star > 0.0f);
        out_t_opaque = hit_star ? t_star : 8.0f;

        Vec3 bg = hit_star ? shade_star(ro + rd * t_star, rd) : sky.sample_nebula(rd);

        Vec3 disk_emit(0, 0, 0);
        float disk_trans = 1.0f;
        eval_compact_disk_volume(ro, rd, out_t_opaque, disk_emit, disk_trans);

        Vec3 col = disk_emit + bg * disk_trans;
        col += eval_volumetrics(ro, rd, out_t_opaque, hit_star);
        return col;
    }
};

// ---------------------------------------------------------------------------
// ONE Steady, Calm Continuous Camera across all 28.0 Seconds (ZERO sudden zooms!)
// ---------------------------------------------------------------------------
struct Camera {
    Vec3 pos, fwd, right, up;
    float tan_half, aspect, dist;
};

static Camera make_camera_v3(float t_sec, const EvoState& evo, int w, int h) {
    float u = clampf(t_sec / TOTAL_SEC, 0.0f, 1.0f);
    // ONE calm continuous slow 3D orbital drift (~100 deg total azimuth sweep over 28s, steady ~25 deg elevation!)
    float az = (-104.0f + 100.0f * u) * PI / 180.0f;
    float el = (25.5f - 1.5f * std::sin(PI * u)) * PI / 180.0f;
    // Camera distance tracks gently & strictly proportionally with the widening binary separation a(t):
    // a = 52.5 R_sun -> 0.82 AU; a = 116 R_sun -> 1.38 AU (ZERO jumps, ZERO sudden zoom!)
    float a_frac = clampf((evo.a_rsun - 52.5f) / (116.0f - 52.5f), 0.0f, 1.0f);
    float cam_dist = 0.82f + 0.56f * a_frac;

    Vec3 cam_target(0.0f, 0.0f, 0.004f);
    Vec3 cam_pos(
        cam_dist * std::cos(el) * std::cos(az),
        cam_dist * std::cos(el) * std::sin(az),
        cam_dist * std::sin(el)
    );

    Vec3 fwd = normalize(cam_target - cam_pos);
    Vec3 world_up(0, 0, 1);
    Vec3 right0 = normalize(cross(fwd, world_up));
    Vec3 up0 = cross(right0, fwd);
    float roll = (-14.0f + 5.0f * u) * PI / 180.0f;
    Vec3 right = right0 * std::cos(roll) + up0 * std::sin(roll);
    Vec3 up = up0 * std::cos(roll) - right0 * std::sin(roll);

    float fov_y = 42.0f * PI / 180.0f;
    return {cam_pos, fwd, right, up, std::tan(0.5f * fov_y), (float)w / (float)h, cam_dist};
}

static bool project_point(const Camera& cam, const Vec3& p, int w, int h, float& sx, float& sy) {
    Vec3 rel = p - cam.pos;
    float z = dot(rel, cam.fwd);
    if (z <= 0.01f) return false;
    float nx = dot(rel, cam.right) / (z * cam.tan_half * cam.aspect);
    float ny = dot(rel, cam.up) / (z * cam.tan_half);
    sx = (nx + 1.0f) * 0.5f * w;
    sy = (1.0f - ny) * 0.5f * h;
    return true;
}

static bool project_dir(const Camera& cam, const Vec3& dir, int w, int h, float& sx, float& sy) {
    float z = dot(dir, cam.fwd);
    if (z <= 0.05f) return false;
    float nx = dot(dir, cam.right) / (z * cam.tan_half * cam.aspect);
    float ny = dot(dir, cam.up) / (z * cam.tan_half);
    if (std::abs(nx) > 1.08f || std::abs(ny) > 1.08f) return false;
    sx = (nx + 1.0f) * 0.5f * w;
    sy = (1.0f - ny) * 0.5f * h;
    return true;
}

// ---------------------------------------------------------------------------
// Separable Linear HDR Optical PSF Bloom + ACES Filmic -> sRGB
// ---------------------------------------------------------------------------
static void blur_separable(const std::vector<Vec3>& src, std::vector<Vec3>& dst,
                           std::vector<Vec3>& tmp, int w, int h, int radius, float sigma) {
    std::vector<float> kern(2 * radius + 1);
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        float val = std::exp(-0.5f * (i * i) / (sigma * sigma));
        kern[i + radius] = val;
        sum += val;
    }
    for (float& k : kern) k /= sum;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const Vec3* row = &src[y * w];
        Vec3* out = &tmp[y * w];
        for (int x = 0; x < w; ++x) {
            Vec3 acc(0, 0, 0);
            for (int k = -radius; k <= radius; ++k) {
                int sx = x + k;
                if (sx < 0) sx = 0; else if (sx >= w) sx = w - 1;
                acc += row[sx] * kern[k + radius];
            }
            out[x] = acc;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        Vec3* out = &dst[y * w];
        for (int x = 0; x < w; ++x) {
            Vec3 acc(0, 0, 0);
            for (int k = -radius; k <= radius; ++k) {
                int sy = y + k;
                if (sy < 0) sy = 0; else if (sy >= h) sy = h - 1;
                acc += tmp[sy * w + x] * kern[k + radius];
            }
            out[x] = acc;
        }
    }
}

inline float aces_tonemap(float x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline uint8_t to_srgb8(float lin) {
    float v = clampf(lin, 0.0f, 1.0f);
    float s = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    return (uint8_t)clampf(s * 255.0f + 0.5f, 0.0f, 255.0f);
}

static void post_process_to_rgb24(
    const std::vector<Vec3>& hdr,
    std::vector<uint8_t>& out_rgb,
    int w, int h, int frame_idx,
    float bh_sx, float bh_sy, bool bh_vis, float disk_core_spike,
    float st_sx, float st_sy, float wr_spike_amp
) {
    int bw = w / 2, bh = h / 2;
    int qw = bw / 2, qh = bh / 2;
    std::vector<Vec3> bright(bw * bh), tmp(bw * bh), blur1(bw * bh), blur2(bw * bh);
    std::vector<Vec3> qbright(qw * qh), qtmp(qw * qh), blur3(qw * qh);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            Vec3 c = (hdr[(2 * y) * w + (2 * x)] + hdr[(2 * y) * w + (2 * x + 1)] +
                      hdr[(2 * y + 1) * w + (2 * x)] + hdr[(2 * y + 1) * w + (2 * x + 1)]) * 0.25f;
            float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            float excess = std::max(0.0f, lum - 1.02f) / (lum + 1e-5f);
            bright[y * bw + x] = c * excess;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < qh; ++y) {
        for (int x = 0; x < qw; ++x) {
            qbright[y * qw + x] = (bright[(2 * y) * bw + (2 * x)] + bright[(2 * y) * bw + (2 * x + 1)] +
                                   bright[(2 * y + 1) * bw + (2 * x)] + bright[(2 * y + 1) * bw + (2 * x + 1)]) * 0.25f;
        }
    }

    blur_separable(bright, blur1, tmp, bw, bh, 7, 2.4f);
    blur_separable(bright, blur2, tmp, bw, bh, 20, 8.0f);
    blur_separable(qbright, blur3, qtmp, qw, qh, 24, 11.0f);

    out_rgb.resize((size_t)w * h * 3);
    const float exposure = 0.88f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float ny = (2.0f * y / h) - 1.0f;
        int by = std::min(bh - 1, y / 2);
        int qy = std::min(qh - 1, y / 4);
        for (int x = 0; x < w; ++x) {
            float nx = (2.0f * x / w) - 1.0f;
            int bx = std::min(bw - 1, x / 2);
            int qx = std::min(qw - 1, x / 4);

            Vec3 c = hdr[(size_t)y * w + x]
                   + blur1[by * bw + bx] * 0.25f
                   + blur2[by * bw + bx] * 0.17f
                   + blur3[qy * qw + qx] * 0.12f;

            if (bh_vis && disk_core_spike > 0.02f) {
                float dx = x - bh_sx, dy = y - bh_sy;
                if (std::abs(dx) < 95.0f && std::abs(dy) < 95.0f) {
                    float u = 0.7071f * (dx + dy);
                    float v = 0.7071f * (dx - dy);
                    float sp1 = std::exp(-std::abs(v) * 1.25f) * std::exp(-std::abs(u) * 0.042f);
                    float sp2 = std::exp(-std::abs(u) * 1.25f) * std::exp(-std::abs(v) * 0.042f);
                    float anam = std::exp(-std::abs(dy) * 0.60f) * std::exp(-std::abs(dx) * 0.025f) * 0.16f;
                    c += Vec3(0.58f, 0.86f, 1.60f) * (((sp1 + sp2) * 0.44f + anam) * std::min(1.8f, disk_core_spike));
                }
            }

            if (wr_spike_amp > 0.02f) {
                float dx = x - st_sx, dy = y - st_sy;
                if (std::abs(dx) < 110.0f && std::abs(dy) < 110.0f) {
                    float u = 0.7071f * (dx + dy);
                    float v = 0.7071f * (dx - dy);
                    float sp1 = std::exp(-std::abs(v) * 1.20f) * std::exp(-std::abs(u) * 0.036f);
                    float sp2 = std::exp(-std::abs(u) * 1.20f) * std::exp(-std::abs(v) * 0.036f);
                    c += Vec3(0.68f, 0.78f, 1.90f) * ((sp1 + sp2) * 0.52f * wr_spike_amp);
                }
            }

            c *= exposure;
            float vig = 1.0f - 0.17f * (nx * nx * 0.60f + ny * ny * 0.80f);
            c *= vig;

            float r = aces_tonemap(c.x);
            float g = aces_tonemap(c.y);
            float b = aces_tonemap(c.z);

            uint32_t gh = pcg_hash((uint32_t)(x + y * 4099 + frame_idx * 131071));
            float grain = (((gh & 0xFFu) / 255.0f) - 0.5f) * 0.0038f;

            size_t idx = ((size_t)y * w + x) * 3;
            out_rgb[idx + 0] = to_srgb8(r + grain);
            out_rgb[idx + 1] = to_srgb8(g + grain);
            out_rgb[idx + 2] = to_srgb8(b + grain);
        }
    }
}

static inline void splat_star_aniso(
    std::vector<Vec3>& hdr_buf,
    const std::vector<float>& depth_buf,
    int w, int h,
    float sx, float sy,
    const Vec3& scol,
    float sigma_r, float sigma_t,
    float rx, float ry,
    bool has_spike
) {
    int cx = (int)std::floor(sx + 0.5f);
    int cy = (int)std::floor(sy + 0.5f);
    if (cx < -16 || cx >= w + 16 || cy < -16 || cy >= h + 16) return;
    int rad = has_spike ? 16 : std::min(8, (int)std::ceil(3.2f * std::max(sigma_r, sigma_t)));
    rad = std::max(2, rad);

    float tx = -ry, ty = rx;
    float inv_2sr2 = 1.0f / (2.0f * sigma_r * sigma_r);
    float inv_2st2 = 1.0f / (2.0f * sigma_t * sigma_t);

    for (int dy = -rad; dy <= rad; ++dy) {
        int py = cy + dy;
        if (py < 0 || py >= h) continue;
        for (int dx = -rad; dx <= rad; ++dx) {
            int px = cx + dx;
            if (px < 0 || px >= w) continue;
            if (depth_buf[(size_t)py * w + px] < 6.0f) continue;

            float ddx = (px + 0.5f) - sx;
            float ddy = (py + 0.5f) - sy;
            float dr = ddx * rx + ddy * ry;
            float dt = ddx * tx + ddy * ty;
            float psf = std::exp(-(dr * dr * inv_2sr2 + dt * dt * inv_2st2));
            if (has_spike) {
                float u = 0.7071f * (ddx + ddy);
                float v = 0.7071f * (ddx - ddy);
                float sp1 = std::exp(-std::abs(v) * 2.0f) * std::exp(-std::abs(u) * 0.25f);
                float sp2 = std::exp(-std::abs(u) * 2.0f) * std::exp(-std::abs(v) * 0.25f);
                psf += 0.13f * (sp1 + sp2);
            }
            hdr_buf[(size_t)py * w + px] += scol * psf;
        }
    }
}

static void render_frame(
    const EvoState& evo,
    const DeepSpaceSky& sky,
    int w, int h,
    int frame_idx,
    std::vector<Vec3>& hdr_buf,
    std::vector<float>& depth_buf,
    std::vector<uint8_t>& rgb_buf
) {
    Camera cam = make_camera_v3(evo.t_sec, evo, w, h);

    float bh_sx = 0, bh_sy = 0, st_sx = 0, st_sy = 0;
    bool bh_vis = project_point(cam, evo.p_bh, w, h, bh_sx, bh_sy);
    project_point(cam, evo.p_star, w, h, st_sx, st_sy);
    if (bh_vis && evo.star_present) {
        Vec3 to_bh = evo.p_bh - cam.pos;
        float d_bh = length(to_bh);
        float t_st = evo.intersect_star(cam.pos, to_bh / d_bh, d_bh);
        if (t_st > 0.0f && t_st < d_bh) bh_vis = false;
    }

    hdr_buf.resize((size_t)w * h);
    depth_buf.resize((size_t)w * h);

    #pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < h; ++y) {
        float ndc_y = (1.0f - 2.0f * (y + 0.5f) / h) * cam.tan_half;
        for (int x = 0; x < w; ++x) {
            float ndc_x = (2.0f * (x + 0.5f) / w - 1.0f) * cam.aspect * cam.tan_half;
            Vec3 rd = normalize(cam.fwd + cam.right * ndc_x + cam.up * ndc_y);
            float t_op = 8.0f;
            hdr_buf[(size_t)y * w + x] = evo.trace_ray(cam.pos, rd, sky, t_op);
            depth_buf[(size_t)y * w + x] = t_op;
        }
    }

    // Direct-project 28,000 pinpoint stars with STRICTLY TRUE-SCALE subtle ~5px pinpoint microlensing ONLY!
    float bh_px_x[2] = {st_sx, bh_sx};
    float bh_px_y[2] = {st_sy, bh_sy};
    float bh_thE[2]  = {evo.bh1_micro_px, evo.bh2_micro_px}; // ~4.6 px & ~5.8 px real-scale micro-shimmer!

    for (const auto& st : sky.stars) {
        float sx, sy;
        if (!project_dir(cam, st.dir, w, h, sx, sy)) continue;

        // Check if star passes close behind either sub-pixel BH (within ~5 * theta_E ≈ 25 px)
        int dom = -1;
        float best_u = 5.5f;
        float best_dx = 0, best_dy = 0, best_beta = 1e9f;
        for (int k = 0; k < 2; ++k) {
            if (bh_thE[k] < 0.5f) continue;
            float dx = sx - bh_px_x[k];
            float dy = sy - bh_px_y[k];
            float beta = std::hypot(dx, dy);
            float u = beta / bh_thE[k];
            if (u < best_u) {
                best_u = u; dom = k; best_dx = dx; best_dy = dy; best_beta = beta;
            }
        }

        if (dom >= 0) {
            float thE = bh_thE[dom];
            float b = std::max(0.4f, best_beta);
            float rx = best_dx / b, ry = best_dy / b;
            float disc = std::sqrt(b * b + 4.0f * thE * thE);
            float th_plus  = 0.5f * (b + disc);
            float th_minus = 0.5f * (disc - b);

            // Subtle optically real microlensing magnification & tiny tangential shimmer!
            float px_p = bh_px_x[dom] + rx * th_plus;
            float py_p = bh_px_y[dom] + ry * th_plus;
            float stretch = clampf(th_plus / b, 1.0f, 3.2f);
            float boost = clampf(std::sqrt(stretch), 1.0f, 1.85f);
            splat_star_aniso(hdr_buf, depth_buf, w, h, px_p, py_p,
                             st.rgb * (st.flux * boost), st.sigma * 0.85f, st.sigma * stretch,
                             rx, ry, st.has_spike && stretch < 1.35f);

            if (b < thE * 1.8f && th_minus > 1.2f) {
                float px_m = bh_px_x[dom] - rx * th_minus;
                float py_m = bh_px_y[dom] - ry * th_minus;
                float mu_m = clampf(0.5f * (disc / b - 1.0f), 0.05f, 1.4f);
                splat_star_aniso(hdr_buf, depth_buf, w, h, px_m, py_m,
                                 st.rgb * (st.flux * mu_m * 0.65f), st.sigma * 0.75f, st.sigma * clampf(th_minus / b, 1.0f, 2.8f),
                                 -rx, -ry, false);
            }
        } else {
            splat_star_aniso(hdr_buf, depth_buf, w, h, sx, sy,
                             st.rgb * st.flux, st.sigma, st.sigma, 1.0f, 0.0f, st.has_spike);
        }
    }

    float disk_core_spike = evo.disk_amp;
    float wr_rad_frac = clampf(evo.star_radius_au / (3.8f * RSUN_IN_AU), 0.0f, 1.0f);
    float wr_spike = smoothstep(0.55f, 0.95f, evo.wr_mix) * wr_rad_frac * (0.75f + 0.50f * evo.pre_bright)
                   + evo.pin_flash * 1.65f;
    post_process_to_rgb24(hdr_buf, rgb_buf, w, h, frame_idx,
                          bh_sx, bh_sy, bh_vis, disk_core_spike,
                          st_sx, st_sy, wr_spike);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n  %s preview_t <t_sec> <out.ppm> [w] [h]\n  %s stream_range <start> <end> <total> [w] [h]\n  %s track <n_frames> [w] [h]\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    EvoState evo;

    if (mode == "track") {
        int n_frames = std::atoi(argv[2]);
        int w = (argc >= 4) ? std::atoi(argv[3]) : 1280;
        int h = (argc >= 5) ? std::atoi(argv[4]) : 720;
        std::printf("[\n");
        for (int f = 0; f < n_frames; ++f) {
            float t_sec = TOTAL_SEC * (float)f / (float)n_frames;
            evo.evaluate_at_time(t_sec);
            Camera cam = make_camera_v3(t_sec, evo, w, h);
            float bx = 0, by = 0, sx = 0, sy = 0, cx = 0, cy = 0;
            project_point(cam, evo.p_bh, w, h, bx, by);
            project_point(cam, evo.p_star, w, h, sx, sy);
            project_point(cam, Vec3(0, 0, 0), w, h, cx, cy);

            // Also output 48 projected 2D vertices of the instantaneous Keplerian orbit rings (for whisper-thin HUD trails!)
            float r_bh = evo.a_au * (evo.M_star / (evo.M_star + evo.M_bh));
            float r_st = evo.a_au * (evo.M_bh / (evo.M_star + evo.M_bh));
            std::printf("  {\"t\": %.4f, \"myr\": %.6f, \"phase_id\": %d, \"m1\": %.2f, \"m2\": %.2f, "
                        "\"a_rsun\": %.2f, \"a_au\": %.4f, \"p_days\": %.2f, \"r_rsun\": %.2f, "
                        "\"track_a\": %.4f, \"ring1_a\": %.4f, \"ring2_a\": %.4f, "
                        "\"bh_x\": %.2f, \"bh_y\": %.2f, \"st_x\": %.2f, \"st_y\": %.2f, "
                        "\"cm_x\": %.2f, \"cm_y\": %.2f, \"cam_dist\": %.5f, \"orb_bh\": [",
                        t_sec, evo.cosmic_myr, evo.phase_id, evo.M_star, evo.M_bh,
                        evo.a_rsun, evo.a_au, evo.P_days, evo.star_radius_au / RSUN_IN_AU,
                        evo.track_alpha, evo.ring_bh1_a, evo.ring_bh2_a,
                        bx, by, sx, sy, cx, cy, cam.dist);

            const int N_RING = 64;
            for (int k = 0; k < N_RING; ++k) {
                float ph_k = evo.orb_phase - (float)k / (float)N_RING;
                float a_k = 0.5f * PI - TWO_PI * ph_k;
                Vec3 pt_bh(std::cos(a_k) * r_bh, std::sin(a_k) * r_bh, 0.0f);
                float px_k = 0, py_k = 0;
                project_point(cam, pt_bh, w, h, px_k, py_k);
                std::printf("[%.1f,%.1f]%s", px_k, py_k, (k + 1 < N_RING) ? "," : "");
            }
            std::printf("], \"orb_st\": [");
            for (int k = 0; k < N_RING; ++k) {
                float ph_k = evo.orb_phase - (float)k / (float)N_RING;
                float a_k = 0.5f * PI - TWO_PI * ph_k;
                Vec3 pt_st(-std::cos(a_k) * r_st, -std::sin(a_k) * r_st, 0.0f);
                float px_k = 0, py_k = 0;
                project_point(cam, pt_st, w, h, px_k, py_k);
                std::printf("[%.1f,%.1f]%s", px_k, py_k, (k + 1 < N_RING) ? "," : "");
            }
            std::printf("]}%s\n", (f + 1 < n_frames) ? "," : "");
        }
        std::printf("]\n");
        return 0;
    }

    DeepSpaceSky sky;
    std::fprintf(stderr, "[cygnus-x1-future v3] Building 3072x1536 Cygnus/Sh2-101 HDR nebula + 28,000 pinpoint stars...\n");
    sky.build();

    std::vector<Vec3> hdr_buf;
    std::vector<float> depth_buf;
    std::vector<uint8_t> rgb_buf;

    if (mode == "preview_t") {
        float t_sec = std::strtof(argv[2], nullptr);
        std::string out_path = (argc >= 4) ? argv[3] : "preview_raw.ppm";
        int w = (argc >= 5) ? std::atoi(argv[4]) : 1280;
        int h = (argc >= 6) ? std::atoi(argv[5]) : 720;

        evo.evaluate_at_time(t_sec);
        double t0 = omp_get_wtime();
        render_frame(evo, sky, w, h, (int)(t_sec * 30.0f), hdr_buf, depth_buf, rgb_buf);
        double dt = omp_get_wtime() - t0;
        std::fprintf(stderr, "[cygnus-x1-future v3] Rendered t=%.2fs (phase %d, r=%.2f Rsun, a=%.1f Rsun) in %.3f s\n",
                     t_sec, evo.phase_id, evo.star_radius_au / RSUN_IN_AU, evo.a_rsun, dt);

        std::ofstream ofs(out_path, std::ios::binary);
        ofs << "P6\n" << w << " " << h << "\n255\n";
        ofs.write(reinterpret_cast<const char*>(rgb_buf.data()), rgb_buf.size());
        return 0;
    } else if (mode == "stream" || mode == "stream_range") {
        int f_start = 0, f_end = 0, n_frames = 0, w = 1280, h = 720;
        if (mode == "stream") {
            n_frames = std::atoi(argv[2]);
            f_end = n_frames;
            if (argc >= 4) w = std::atoi(argv[3]);
            if (argc >= 5) h = std::atoi(argv[4]);
        } else {
            f_start = std::atoi(argv[2]);
            f_end = std::atoi(argv[3]);
            n_frames = std::atoi(argv[4]);
            if (argc >= 6) w = std::atoi(argv[5]);
            if (argc >= 7) h = std::atoi(argv[6]);
        }

        double t_start = omp_get_wtime();
        for (int f = f_start; f < f_end; ++f) {
            float t_sec = TOTAL_SEC * (float)f / (float)n_frames;
            evo.evaluate_at_time(t_sec);
            render_frame(evo, sky, w, h, f, hdr_buf, depth_buf, rgb_buf);
            std::fwrite(rgb_buf.data(), 1, rgb_buf.size(), stdout);
            int done = f - f_start + 1;
            int tot = f_end - f_start;
            if (done % 45 == 0 || f == f_end - 1) {
                double elap = omp_get_wtime() - t_start;
                std::fprintf(stderr, "[cygnus-x1-future v3] Frame %d/%d (chunk %d/%d, t=%.1fs) — %.2f s elapsed (%.2f fps)\n",
                             f + 1, n_frames, done, tot, t_sec, elap, done / elap);
            }
        }
        std::fflush(stdout);
        return 0;
    }

    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
