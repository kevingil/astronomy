// Cygnus X-1 FEATURE-FILM PHOTOREALISTIC 3D CINEMA RENDERER v4 (C++17 + OpenMP)
// 1:1 True Physical Binary Scale — Miller-Jones et al. (2021 Science) & Prabu et al. (Dec 2025)
//
// v4 Feature-Film Micro-Detail Upgrades:
//  1. SDO-Grade 31,138 K Blue Supergiant Photosphere (HDE 226868, R1 = 22.3 R_sun, f1 = 0.960):
//     - Eliminates flat-white center clipping AND v3's inner r=0.088 corona ring completely!
//     - Domain-warped multi-scale radiative/convective granulation (boiling bright blue-white cells
//       #f2f8ff, radiant azure photosphere #a8d0ff, fine dark sapphire micro-lanes #245ce0)
//     - 100% seamless Eddington-Claret limb darkening + vivid von Zeipel gravity darkening cooling
//       the stretched L1 teardrop apex into deep cerulean-azure
//     - Dynamic fine magnetic coronal streamers, prominence loops & expansive O-star wind halo
//       strictly outside the opaque photosphere (zero front-disc overlap ring!)
//  2. Hyper-Detailed Volumetric L1 Tidal Wind Stream & Incandescent Bow-Shock Hotspot:
//     - 30-step 3D raymarch of 5 braided Kelvin-Helmholtz shock-sheared plasma tendrils peeling off
//       the gravity-darkened L1 apex into a detailed shock-heated cyan-white impact hotspot & bow arc
//  3. Interstellar-Grade Compact Relativistic Accretion Disk (~6.7 R_sun around sub-pixel 63 km BH):
//     - 48-step volumetric raymarch with ultra-fine sheared MRI spiral lanes & bright orbiting knots
//     - Smooth localized GR disk light-bending producing a subtle lensed upper/lower disk arch
//     - Vivid Doppler beaming (blazing blue-white approaching / deep burnt-amber receding)
//     - Seamless Gaussian UV/X-ray inner core + volumetric Compton X-ray scattering halo
//  4. Multi-Layered Synchrotron Jet Micro-Structure & Cygnus Tulip-Nebula Backdrop:
//     - Gossamer translucent 3D helical braided plasma filaments + discrete moving shock plasmoids
//     - Whisper-thin wind-shocked cyan shear boundary along the star-facing edge of the jet!
//     - Deep 3072x1536 HDR Cygnus Rift / Sh2-101 H-alpha + OIII nebula + 28,000 pinpoint stars
//
// Compile: g++ -O3 -fopenmp -march=native -ffast-math -std=c++17 render_cinema.cpp -o render_cinema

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
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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

// Fast 3D cellular / Voronoi granulation distance (produces authentic crisp SDO-like convective cells
// with bright hot cell interiors and delicate darker intergranular micro-lanes!)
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
    // Cell edge metric: ~0 along crisp intergranular lanes, ~1 inside hot convective cell centers!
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
        // Galactic plane aligned with the exact 84-deg camera sweep plane so Cygnus Rift & Tulip Nebula frame all 420 frames
        Vec3 gal_pole = normalize(Vec3(-0.12f, 0.52f, 0.845f));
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
                float gal_band = std::exp(-b_gal * b_gal * 15.0f);
                float wide_band = std::exp(-b_gal * b_gal * 3.4f);

                // Domain-warped Cygnus Milky Way star clouds & rich dark molecular Cygnus Rift dust pillars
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

                // Subtle warm crimson H-alpha (Sh2-101 Tulip Nebula) & faint teal OIII ionization filaments
                float h_fil = ridged_fbm3(wdir * 8.5f + Vec3(-3.1f, 1.4f, 4.7f), 4);
                float h_alpha = gal_band * smoothstep(0.46f, 0.84f, 0.55f * c2 + 0.45f * h_fil) * smoothstep(-0.5f, 0.65f, l_cos);
                float oiii_fil = ridged_fbm3(wdir * 11.0f + Vec3(5.2f, -2.8f, -1.5f), 3);
                float oiii = gal_band * smoothstep(0.50f, 0.86f, 0.50f * c1 + 0.50f * oiii_fil);

                // Clean deep-space midnight-indigo floor
                Vec3 bg(0.0019f, 0.0033f, 0.0076f);
                Vec3 mw_cool(0.028f, 0.048f, 0.105f);
                Vec3 mw_warm(0.084f, 0.056f, 0.038f);
                float warm_mix = clampf(0.32f + 0.45f * l_sin, 0.0f, 1.0f);
                Vec3 mw_col = mix3(mw_cool, mw_warm, warm_mix);

                float mw_dens = gal_band * (0.42f + 1.22f * c1) * (0.56f + 0.58f * c2);
                mw_dens *= (1.0f - 0.92f * cyg_rift);
                Vec3 col = bg + mw_col * mw_dens + Vec3(0.006f, 0.010f, 0.022f) * wide_band * c1;
                col += Vec3(0.095f, 0.018f, 0.032f) * h_alpha * (1.0f - 0.78f * cyg_rift);
                col += Vec3(0.014f, 0.048f, 0.068f) * oiii * (1.0f - 0.78f * cyg_rift);

                neb_map[(size_t)y * w + x] = col;
            }
        }

        // 28,000 crisp direct-projected multi-magnitude Cygnus Milky Way pinpoint stars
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
            if (s < (int)(N_STARS * 0.74f)) {
                float lon = u1 * TWO_PI;
                float g1 = std::max(1e-5f, randf());
                float g2 = randf();
                float lat = clampf(std::sqrt(-2.0f * std::log(g1)) * std::cos(TWO_PI * g2) * 0.18f, -1.45f, 1.45f);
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
            float flux = 0.019f * std::pow(std::max(1e-4f, 1.0f - p_lum), -1.16f);
            flux = std::min(flux, 17.5f);

            float t_u = randf();
            float temp_k;
            if (t_u < 0.25f) temp_k = 3300.0f + 1400.0f * randf();
            else if (t_u < 0.68f) temp_k = 4900.0f + 2200.0f * randf();
            else if (t_u < 0.89f) temp_k = 7400.0f + 4800.0f * randf();
            else temp_k = 14000.0f + 16500.0f * randf();

            Vec3 rgb = blackbody_rgb(temp_k);
            float sigma = (flux > 6.0f) ? 0.88f : ((flux > 1.5f) ? 0.64f : 0.48f);
            bool spike = (flux > 8.2f);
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
// Cygnus X-1 TRUE 1:1 Physical Scale Binary Scene State (v4 Feature-Film Detail)
// ---------------------------------------------------------------------------
struct SceneState {
    // Verified Miller-Jones et al. (2021 Science) physical parameters (AU)
    float M_bh = 21.2f;
    float M_star = 40.6f;
    float q = 21.2f / 40.6f; // 0.52217
    float a_tot = 0.244f;    // 52.47 R_sun
    float e = 0.0189f;
    float P_days = 5.599829f;

    // Exact Roche lobe for f_1 = 0.960 (mean radius R_1 = 22.3 R_sun = 0.1037 AU)
    float xi_L1 = 0.5664f;
    float omega_L1 = 0.0f;
    float omega_surface = 0.0f;

    // TRUE-SCALE compact relativistic accretion disk around strictly sub-pixel 21.2 M_sun BH (R_s = 63 km)
    // R_disk = 6.75 R_sun = 0.0314 AU (~30% of HDE 226868's 22.3 R_sun radius)
    float r_disk_core = 0.46f * RSUN_IN_AU;   // ~0.00214 AU razor-tight blazing X-ray/UV inner heart
    float r_disk_out  = 6.75f * RSUN_IN_AU;   // ~0.03139 AU outer spiral disk rim

    // Per-frame state
    float phase = 0.0f;
    float sep_au = 0.244f;
    Vec3 p_star;
    Vec3 p_bh;
    Vec3 u_axis;                  // Star -> BH
    Vec3 v_axis;                  // Prograde clockwise tangent
    Vec3 w_axis = Vec3(0, 0, 1);

    // BH spin axis tilted 5.2 deg from orbital normal (Prabu et al. Dec 2025 Model 2/3)
    Vec3 spin_axis;
    Vec3 disk_u, disk_v;

    // 3D wind-bent helical relativistic jet splines (Prabu et al. Dec 2025)
    static constexpr int JET_SEGS = 48;
    Vec3 jet_app[JET_SEGS];
    Vec3 jet_rec[JET_SEGS];

    // 3D Coriolis L1 focused stellar-wind accretion stream Bezier control points
    Vec3 st_p0, st_p1, st_p2;
    Vec3 st_mid;
    float st_brad = 0.10f;
    Vec3 p_bow;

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

    void init_roche() {
        float lo = 0.35f, hi = 0.75f;
        for (int i = 0; i < 40; ++i) {
            float mid = 0.5f * (lo + hi);
            if (roche_grad(mid, 0, 0).x < 0.0f) lo = mid; else hi = mid;
        }
        xi_L1 = 0.5f * (lo + hi);
        omega_L1 = roche_potential(xi_L1, 0, 0);
        omega_surface = roche_potential(0.958f * xi_L1, 0, 0);
    }

    void kepler_pos(float phi_orb, Vec3& out_star, Vec3& out_bh, float& out_sep, float& out_nu) const {
        float M = TWO_PI * phi_orb;
        float E = M;
        for (int i = 0; i < 8; ++i) E = E + (M - (E - e * std::sin(E))) / (1.0f - e * std::cos(E));
        float nu = 2.0f * std::atan2(std::sqrt(1.0f + e) * std::sin(0.5f * E),
                                     std::sqrt(1.0f - e) * std::cos(0.5f * E));
        float ang = 0.5f * PI - nu;
        float sep = a_tot * (1.0f - e * std::cos(E));
        float r_bh = sep * (M_star / (M_star + M_bh));
        float r_st = sep * (M_bh / (M_star + M_bh));
        Vec3 u(std::cos(ang), std::sin(ang), 0.0f);
        out_bh = u * r_bh;
        out_star = u * (-r_st);
        out_sep = sep;
        out_nu = nu;
    }

    void update(float phi_orb) {
        phase = phi_orb;
        float nu = 0.0f;
        kepler_pos(phi_orb, p_star, p_bh, sep_au, nu);
        u_axis = normalize(p_bh - p_star);
        v_axis = Vec3(u_axis.y, -u_axis.x, 0.0f);
        w_axis = Vec3(0.0f, 0.0f, 1.0f);

        // Fixed inertial BH spin axis tilted 5.2 deg from orbital normal (Prabu+ Dec 2025)
        float mis_rad = 5.2f * PI / 180.0f;
        float az_rad = TWO_PI * 0.34f;
        spin_axis = normalize(Vec3(
            std::sin(mis_rad) * std::cos(az_rad),
            std::sin(mis_rad) * std::sin(az_rad),
            std::cos(mis_rad)
        ));
        disk_u = normalize(cross(Vec3(0, 1, 0), spin_axis));
        disk_v = cross(spin_axis, disk_u);

        // Build 3D wind-bent helical relativistic jet & counter-jet (Prabu et al. Dec 2025)
        float z_max = 1.15f;
        for (int i = 0; i < JET_SEGS; ++i) {
            float t = (float)i / (JET_SEGS - 1);
            float z_dist = 0.0020f + t * z_max;
            float lag_app = 0.23f * t;
            float lag_rec = 0.31f * t;

            Vec3 st_a, bh_a, st_r, bh_r;
            float s1, n1;
            kepler_pos(phi_orb - lag_app, st_a, bh_a, s1, n1);
            kepler_pos(phi_orb - lag_rec, st_r, bh_r, s1, n1);
            Vec3 u_a = normalize(bh_a - st_a);
            Vec3 u_r = normalize(bh_r - st_r);

            float bend_amp = 0.21f * (1.0f - std::exp(-t * 4.2f));
            Vec3 dir_a = normalize(spin_axis + u_a * bend_amp);
            Vec3 dir_r = normalize(spin_axis * (-1.0f) + u_r * (bend_amp * 1.06f));

            Vec3 anchor_a = mix3(p_bh, bh_a, smoothstep(0.0f, 0.30f, t));
            Vec3 anchor_r = mix3(p_bh, bh_r, smoothstep(0.0f, 0.30f, t));
            jet_app[i] = anchor_a + dir_a * z_dist;
            jet_rec[i] = anchor_r + dir_r * z_dist;
        }

        // L1 focused stellar-wind accretion bridge (Quadratic Bezier with Coriolis bow)
        st_p0 = p_star + u_axis * (0.945f * xi_L1 * sep_au);
        p_bow = p_bh - u_axis * (r_disk_out * 0.44f) + v_axis * (r_disk_out * 0.88f);
        st_p2 = p_bow;
        st_p1 = mix3(st_p0, st_p2, 0.52f) + v_axis * 0.036f;
        st_mid = mix3(st_p0, st_p2, 0.5f) + v_axis * 0.015f;
        st_brad = 0.55f * length(st_p2 - st_p0) + 0.055f;
    }

    inline Vec3 eval_stream_bezier(float u) const {
        float om = 1.0f - u;
        return st_p0 * (om * om) + st_p1 * (2.0f * om * u) + st_p2 * (u * u);
    }

    inline Vec3 eval_stream_tangent(float u) const {
        return normalize((st_p1 - st_p0) * (2.0f * (1.0f - u)) + (st_p2 - st_p1) * (2.0f * u));
    }

    inline float roche_sdf(const Vec3& p) const {
        Vec3 d = p - p_star;
        float r_euclid = length(d);
        if (r_euclid > 0.62f * sep_au) return r_euclid - 0.54f * sep_au;
        float inv_s = 1.0f / sep_au;
        float xi = dot(d, u_axis) * inv_s;
        float eta = dot(d, v_axis) * inv_s;
        float zeta = dot(d, w_axis) * inv_s;
        if (xi > xi_L1) return (xi - xi_L1) * sep_au + 0.01f;
        float om = roche_potential(xi, eta, zeta);
        Vec3 g = roche_grad(xi, eta, zeta);
        float gl = std::max(0.8f, length(g));
        return (omega_surface - om) / gl * sep_au * 0.85f;
    }

    float intersect_star(const Vec3& ro, const Vec3& rd, float t_max = 10.0f) const {
        Vec3 oc = ro - p_star;
        float R_b = 0.57f * sep_au;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - R_b * R_b;
        float disc = b * b - c;
        if (disc < 0.0f) return -1.0f;
        float sq = std::sqrt(disc);
        float t0 = std::max(0.001f, -b - sq);
        float t1 = std::min(t_max, -b + sq);
        if (t0 >= t1) return -1.0f;

        float t = t0;
        for (int step = 0; step < 36; ++step) {
            Vec3 p = ro + rd * t;
            float d = roche_sdf(p);
            if (d < 0.00018f) return t;
            t += std::max(0.00085f, d);
            if (t > t1) return -1.0f;
        }
        return -1.0f;
    }

    // -----------------------------------------------------------------------
    // 1. SDO-GRADE 31,138 K BLUE SUPERGIANT PHOTOSPHERE (HDE 226868)
    //    Re-balanced HDR exposure so intricate boiling cellular granulation, bright
    //    plasma crests (#f2f8ff), radiant electric azure (#a8d0ff), and crisp dark
    //    sapphire intergranular micro-lanes (#245ce0) remain vividly legible right
    //    across the entire disk — ZERO flat white clipping, ZERO circular ring!
    // -----------------------------------------------------------------------
    Vec3 shade_star(const Vec3& p_hit, const Vec3& rd, float& out_mu) const {
        Vec3 d = p_hit - p_star;
        float inv_s = 1.0f / sep_au;
        float xi = dot(d, u_axis) * inv_s;
        float eta = dot(d, v_axis) * inv_s;
        float zeta = dot(d, w_axis) * inv_s;

        Vec3 g_loc = roche_grad(xi, eta, zeta);
        float g_mag = length(g_loc);
        Vec3 g_world = u_axis * g_loc.x + v_axis * g_loc.y + w_axis * g_loc.z;
        Vec3 N = normalize(g_world * (-1.0f));

        float mu = clampf(dot(N, rd * (-1.0f)), 0.0f, 1.0f);
        out_mu = mu;

        // Domain-warped 3D photospheric coordinates (subtle fluid boiling motion over 14s)
        Vec3 loc_pos(xi, eta, zeta);
        float cph = std::cos(TWO_PI * phase), sph = std::sin(TWO_PI * phase);
        Vec3 anim(0.055f * cph, 0.055f * sph, 0.035f * cph);

        // Multi-scale turbulent convective flow warp (eliminates any polygonal Voronoi tile look!)
        Vec3 warp(
            fbm3(loc_pos * 24.0f + anim, 3) - 0.5f,
            fbm3(loc_pos * 24.0f + Vec3(5.2f, -3.1f, 1.9f) - anim, 3) - 0.5f,
            fbm3(loc_pos * 24.0f + Vec3(-2.7f, 4.4f, -3.8f) + anim * 0.7f, 3) - 0.5f
        );
        Vec3 p_w = loc_pos + warp * 0.026f;

        // Ultra-fine authentic SDO-style solar/O-star granulation (blending high-freq fBM + ridged plasma + subtle fine cells!)
        float g_super = fbm3(p_w * 20.0f + anim * 0.5f, 4);                // gentle large-scale supergranulation currents
        float g_turb  = fbm3(p_w * 58.0f - anim * 1.1f, 4);                // fine boiling plasma texture
        float g_micro = ridged_fbm3(p_w * 120.0f + anim * 1.7f, 3);        // crisp ultra-fine convective filaments & micro-lanes
        float g_cell  = smoothstep(0.02f, 0.36f, cellular_granules(p_w * 68.0f + anim * 1.3f));

        // Realistic physical photospheric brightness & temperature texture (subtle, organic, ZERO giraffe/mosaic tiles!)
        float plasma = 0.34f * g_turb + 0.28f * g_micro + 0.22f * g_cell + 0.16f * g_super;
        float faculae = smoothstep(0.68f, 0.90f, 0.50f * g_super + 0.50f * g_micro);
        // Subtle fine intergranular dark micro-lanes (gentle +/-22% modulation, just like real SDO AIA/HMI!)
        float tex_mod = 0.76f + 0.48f * smoothstep(0.18f, 0.84f, plasma);

        // Authentic von Zeipel gravity darkening: T_eff ~ g^0.25 -> visibly cools stretched L1 teardrop neck!
        float g_norm = clampf(g_mag / 5.5f, 0.14f, 1.25f);
        float vzeipel = std::pow(g_norm, 0.46f);

        // 100% Seamless physical Eddington-Claret limb darkening & temperature color gradient:
        //  Center (mu = 1): brilliant incandescent blue-white (#edf6ff) with fine living granulation
        //  Mid-disc (mu ~ 0.55): radiant electric ice-blue (#8cc4ff)
        //  Limb (mu -> 0) & stretched L1 teardrop apex: rich deep electric sapphire-cobalt (#2056dc)
        float ld = 0.24f + 0.76f * std::pow(mu, 0.62f);
        float edge_cool = clampf(std::pow(1.0f - mu, 1.15f) * 0.82f + (1.0f - vzeipel) * 0.68f, 0.0f, 1.0f);

        // Smooth continuous blue-supergiant color ramp (calibrated so ACES keeps micro-granulation crisp right to the center!)
        Vec3 col_core_hi(1.28f, 1.48f, 1.92f);  // incandescent 32,000 K blue-white hot granule crests
        Vec3 col_core_lo(0.46f, 0.72f, 1.26f);  // slightly cooler fine intergranular micro-lanes near center
        Vec3 col_limb_hi(0.24f, 0.62f, 1.48f);  // luminous azure-sapphire limb granules
        Vec3 col_limb_lo(0.08f, 0.26f, 0.88f);  // deep electric cobalt-sapphire limb & L1 neck lanes

        float detail_t = clampf(smoothstep(0.16f, 0.86f, plasma), 0.0f, 1.0f);
        Vec3 col_center = mix3(col_core_lo, col_core_hi, detail_t);
        Vec3 col_edge   = mix3(col_limb_lo, col_limb_hi, detail_t);
        Vec3 surf = mix3(col_center, col_edge, edge_cool);
        // Subtle bright hot magnetic faculae glints across the photosphere
        surf += Vec3(0.55f, 0.68f, 0.95f) * (faculae * 0.48f * (0.4f + 0.6f * mu));

        Vec3 photosphere = surf * (ld * (0.50f + 0.55f * vzeipel) * tex_mod * 1.15f);

        // Vivid von Zeipel cooling at the stretched low-gravity L1 teardrop neck feeding the wind bridge
        float l1_neck = smoothstep(0.30f, 0.545f, xi);
        Vec3 l1_tint = Vec3(0.16f, 0.52f, 1.34f) * (0.76f + 0.44f * g_micro);
        photosphere = mix3(photosphere, l1_tint, l1_neck * 0.52f);

        // Delicate Thomson/Rayleigh atmospheric scattering rim strictly at grazing limb (mu -> 0)
        float limb_rim = std::pow(1.0f - mu, 4.0f);
        photosphere += Vec3(0.20f, 0.58f, 1.52f) * (limb_rim * 0.92f);

        return photosphere;
    }

    // -----------------------------------------------------------------------
    // 2. INTERSTELLAR-GRADE COMPACT RELATIVISTIC ACCRETION DISK (~6.75 R_sun)
    //    48-step volumetric raymarch with ultra-fine MRI sheared spiral lanes,
    //    orbiting bright plasma knots, crisp localized GR lensed upper/lower disk arch
    //    (strictly local to disk — ZERO sky bubble!), vivid Doppler beaming, and
    //    volumetric Compton X-ray scattering halo around the sub-pixel 63 km BH!
    // -----------------------------------------------------------------------
    void eval_compact_disk_volume(const Vec3& ro, const Vec3& rd, float t_opaque,
                                  Vec3& out_emit, float& out_trans) const {
        out_emit = Vec3(0, 0, 0);
        out_trans = 1.0f;

        Vec3 oc = ro - p_bh;
        float R_bound = r_disk_out * 1.45f; // ~0.0455 AU strictly around compact disk
        float b = dot(oc, rd);
        float c = dot(oc, oc) - R_bound * R_bound;
        float disc = b * b - c;
        if (disc < 0.0f) return;

        float sq = std::sqrt(disc);
        float t0 = std::max(0.001f, -b - sq);
        float t1 = std::min(t_opaque, -b + sq);
        if (t0 >= t1) return;

        const int N_STEPS = 48;
        float dt = (t1 - t0) / N_STEPS;
        float spin_phase = TWO_PI * phase;

        float hs_ang = std::atan2(dot(v_axis * 0.88f - u_axis * 0.44f, disk_v),
                                  dot(v_axis * 0.88f - u_axis * 0.44f, disk_u));

        // Localized GR geodesic curvature strictly inside the compact accretion disk so the far
        // rim bends softly over the top & bottom of the blazing X-ray core (ZERO sky distortion!)
        Vec3 x_cur = (ro + rd * t0) - p_bh;
        Vec3 v_cur = rd;
        float h2_loc = length2(cross(x_cur, v_cur));
        const float r_s_loc = 0.0029f; // Crisp subtle localized disk arch

        for (int i = 0; i < N_STEPS; ++i) {
            float r2_s = dot(x_cur, x_cur) + 1e-8f;
            float r_s_d = std::sqrt(r2_s);
            // Smoothly ramped local GR curvature (zero inner cutoff step!)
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

            // A. Seamless smooth UV/X-ray blazing inner core + volumetric Compton X-ray scattering halo!
            //    (Pure smooth Gaussian — ZERO hard circle artifact at disk center!)
            if (r_sph < r_disk_out * 0.85f) {
                float u_c = r_sph / r_disk_core;
                float u_h = r_sph / (r_disk_core * 3.8f);
                float inner_blaze = std::exp(-u_c * u_c * 1.25f) * 3.4f;
                float compton_halo = std::exp(-u_h * u_h * 1.15f) * 0.14f;
                Vec3 core_col = Vec3(1.85f, 2.08f, 2.65f) * inner_blaze
                              + Vec3(0.45f, 0.78f, 1.65f) * compton_halo;
                out_emit += core_col * (dt * 42.0f * out_trans);
            }

            // B. Ultra-fine MRI sheared spiral plasma lanes + glowing turbulent orbiting knots (~0.7 -> 6.75 R_sun)
            if (r > 0.0006f && r < r_disk_out * 1.16f) {
                float r_norm = clampf(r / r_disk_out, 0.0f, 1.18f);
                float H = 0.00042f + 0.0019f * std::pow(r_norm, 1.25f);
                if (std::abs(dz) < H * 3.3f) {
                    float v_prof = std::exp(-0.5f * (dz * dz) / (H * H));
                    float rad_env = smoothstep(0.02f, 0.12f, r_norm) * smoothstep(1.14f, 0.46f, r_norm);

                    float ang = std::atan2(dv, du);
                    float log_r = std::log(std::max(0.0010f, r) / r_disk_core);
                    // Rapid prograde Keplerian MRI shearing spirals + ultra-fine plasma rings
                    float sp1 = 2.0f * ang + 13.0f * log_r + 7.0f * spin_phase;
                    float sp2 = 3.0f * ang + 22.0f * log_r + 11.0f * spin_phase;
                    float sp3 = 6.0f * ang + 34.0f * log_r + 17.0f * spin_phase;

                    Vec3 sp_coord(
                        std::cos(ang + 3.8f * log_r + spin_phase * 2.0f) * (3.5f + 6.5f * r_norm),
                        std::sin(ang + 3.8f * log_r + spin_phase * 2.0f) * (3.5f + 6.5f * r_norm),
                        log_r * 7.5f + dz * 125.0f
                    );
                    float mri = fbm3(sp_coord, 4);
                    float mri_ridge = ridged_fbm3(sp_coord * 1.45f + Vec3(3.1f, -2.2f, 1.4f), 3);
                    float spirals = 0.36f + 0.34f * std::sin(sp1 + 2.6f * mri)
                                  + 0.20f * std::sin(sp2 - 2.1f * mri)
                                  + 0.14f * std::sin(sp3 + 1.6f * mri_ridge);
                    // Fine concentric shear lanes & dark magnetic gaps
                    float fine_lanes = 0.58f + 0.42f * std::sin(r_norm * 48.0f + mri * 3.6f);
                    // Bright orbiting turbulent plasma knots
                    float knots = smoothstep(0.68f, 0.94f, mri_ridge) * 0.95f;

                    float dens = clampf(v_prof * rad_env * ((0.28f + 1.25f * mri) * spirals * fine_lanes + knots), 0.0f, 2.9f);

                    if (dens > 0.003f) {
                        // Vivid relativistic Doppler beaming across the compact inner/mid disk!
                        Vec3 v_hat = normalize(disk_u * std::sin(ang) - disk_v * std::cos(ang));
                        float beta_k = clampf(0.35f / std::sqrt(std::max(0.11f, r_norm)), 0.15f, 0.52f);
                        float gamma_k = 1.0f / std::sqrt(1.0f - beta_k * beta_k);
                        float cos_th = dot(v_hat, v_cur * (-1.0f));
                        float dopp = 1.0f / (gamma_k * (1.0f - beta_k * cos_th));

                        // Temperature gradient: blazing UV-blue-white core -> golden-white mid -> molten fiery amber-copper outer!
                        float T_base = 2100.0f + 22500.0f * std::pow(1.0f - clampf(r_norm, 0.0f, 1.0f), 2.30f);
                        float T_obs = clampf(T_base * std::pow(dopp, 1.95f) * (0.82f + 0.36f * mri_ridge), 1600.0f, 38000.0f);
                        Vec3 dcol = blackbody_rgb(T_obs);

                        // Detailed incandescent shock-heated cyan-white impact hotspot on outer rim!
                        float d_ang = std::atan2(std::sin(ang - hs_ang), std::cos(ang - hs_ang));
                        float hs_core = std::exp(-d_ang * d_ang * 14.0f) * std::exp(-std::pow((r_norm - 0.92f) / 0.09f, 2.0f));
                        float hs_wake = std::exp(-std::pow((d_ang + 0.35f) / 0.45f, 2.0f)) * std::exp(-std::pow((r_norm - 0.86f) / 0.14f, 2.0f));

                        float beam = std::pow(clampf(dopp, 0.42f, 2.35f), 2.55f);
                        Vec3 emit_local = dcol * (dens * beam * 3.6f)
                                        + Vec3(0.68f, 1.05f, 2.25f) * (hs_core * v_prof * (4.5f + 2.5f * mri_ridge))
                                        + Vec3(0.38f, 0.78f, 1.65f) * (hs_wake * v_prof * 1.4f);

                        float step_a = clampf(dens * dt * 80.0f, 0.0f, 0.92f);
                        out_emit += emit_local * (dt * 80.0f * out_trans);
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

    // -----------------------------------------------------------------------
    // 3. MULTI-LAYERED SYNCHROTRON JETS + 5-STRAND BRAIDED L1 WIND FILAMENTS
    //    + SEAMLESS O-STAR CORONAL STREAMERS (STRICTLY OUTSIDE PHOTOSPHERE!)
    // -----------------------------------------------------------------------
    Vec3 eval_volumetrics(const Vec3& ro, const Vec3& rd, float t_opaque, bool hit_star) const {
        Vec3 acc(0, 0, 0);

        // A. Gossamer translucent 3D synchrotron jets with twisted helical magnetic filaments,
        //    discrete bright outward-streaming shock plasmoids, & wind-shocked cyan shear boundary!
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

            float r_jet_max = 0.012f + 0.044f * std::pow(best_u, 1.02f);
            if (best_d >= r_jet_max * 2.2f) return;

            // Orient j_perp1 directly toward the O-star (-u_axis projected perp to jet!)
            // so we can render the REAL wind-shocked cyan shear boundary along the star-facing edge!
            Vec3 to_star_p = (p_star - best_spine);
            to_star_p = to_star_p - best_tang * dot(to_star_p, best_tang);
            Vec3 j_perp1 = normalize(length2(to_star_p) > 1e-8f ? to_star_p : cross(best_tang, Vec3(1, 0, 0)));
            Vec3 j_perp2 = cross(best_tang, j_perp1);

            float half_chord = std::sqrt(std::max(0.0f, (r_jet_max * 2.2f) * (r_jet_max * 2.2f) - best_d * best_d));
            float jt0 = std::max(0.002f, best_t - half_chord);
            float jt1 = std::min(t_opaque, best_t + half_chord);
            if (jt0 >= jt1) return;

            const int J_STEPS = 12;
            float jdt = (jt1 - jt0) / J_STEPS;
            float env_u = smoothstep(0.0f, 0.016f, best_u) * std::pow(1.0f - 0.62f * best_u, 1.25f);

            Vec3 jet_emit(0, 0, 0);
            for (int k = 0; k < J_STEPS; ++k) {
                float tj = jt0 + (k + 0.5f) * jdt;
                Vec3 p = ro + rd * tj;
                Vec3 rel = p - best_spine;
                float z_loc = dot(rel, best_tang);
                float lx = dot(rel, j_perp1); // +lx faces directly into HDE 226868's stellar wind!
                float ly = dot(rel, j_perp2);
                float r_rad = std::sqrt(lx * lx + ly * ly);
                float u_loc = clampf(best_u + z_loc * 0.85f, 0.0f, 1.0f);

                float r_core = 0.0013f + 0.0080f * std::pow(u_loc, 1.02f);
                float r_wisp = 0.0052f + 0.0275f * std::pow(u_loc, 1.02f);
                float edge_f = smoothstep(r_jet_max * 2.15f, r_jet_max * 0.65f, r_rad);

                float az_j = std::atan2(ly, lx);
                float flow = u_loc * 9.5f - phase * knot_speed;

                // Twisted helical magnetic plasma filaments inside the translucent cone!
                float helix1 = std::pow(0.5f + 0.5f * std::cos(2.0f * az_j - u_loc * 22.0f + phase * TWO_PI * 2.0f), 2.5f);
                float helix2 = std::pow(0.5f + 0.5f * std::cos(3.0f * az_j - u_loc * 34.0f + phase * TWO_PI * 3.0f), 2.5f);
                Vec3 ncoord(flow * 1.55f, lx * 58.0f + 0.35f * std::cos(az_j), ly * 58.0f + 0.35f * std::sin(az_j));
                float n_f = fbm3(ncoord, 4);
                float n_r = ridged_fbm3(ncoord * 1.45f + Vec3(2.3f, -1.7f, 4.1f), 3);
                float wisp_dens = smoothstep(0.24f, 0.84f, 0.50f * n_f + 0.50f * n_r);

                // Discrete tiny bright internal relativistic shock knots (plasmoids!) streaming outward
                float pk = (u_loc * 4.8f - phase * (knot_speed * 0.65f));
                float pk_frac = pk - std::floor(pk) - 0.5f;
                float plasmoid = std::exp(-pk_frac * pk_frac * 55.0f) * std::exp(-(r_rad * r_rad) / (2.0f * r_core * r_core * 1.4f));

                // Whisper-thin wind-shocked cyan shear boundary along the star-facing edge (+lx > 0)!
                float star_side = smoothstep(0.0f, 0.85f, lx / (r_rad + 1e-5f));
                float shear_r = (r_rad - r_wisp * 0.72f) / (r_wisp * 0.24f);
                float wind_shear = star_side * std::exp(-shear_r * shear_r) * (0.45f + 0.75f * n_r) * smoothstep(0.04f, 0.22f, u_loc);

                float g_core = std::exp(-(r_rad * r_rad) / (2.0f * r_core * r_core));
                float g_wisp = std::exp(-(r_rad * r_rad) / (2.0f * r_wisp * r_wisp));

                Vec3 col_inner(0.52f, 0.76f, 1.38f);
                Vec3 col_outer(0.20f, 0.24f, 0.94f);
                Vec3 col_shear(0.28f, 0.82f, 1.55f); // crisp shocked cyan shear edge!

                float d_core = g_core * (0.42f + 0.88f * wisp_dens);
                float d_sheath = g_wisp * wisp_dens * (0.35f + 0.65f * helix1 + 0.45f * helix2) * 0.42f;

                Vec3 sample_col = (col_inner * d_core + col_outer * d_sheath + col_shear * (wind_shear * 0.34f)) * edge_f;
                sample_col += Vec3(0.85f, 1.05f, 1.85f) * (plasmoid * 0.95f * (0.5f + 0.8f * n_r));

                // Razor-thin incandescent magnetic launch core right at compact disk poles
                float launch_core = std::exp(-u_loc * 32.0f) * std::exp(-(r_rad * r_rad) / (2.0f * 0.0022f * 0.0022f));
                sample_col += Vec3(0.95f, 1.15f, 1.88f) * (launch_core * 1.55f);

                jet_emit += sample_col * (jdt * 16.0f);
            }
            acc += jet_emit * (env_u * doppler_boost);
        };

        add_wispy_jet(jet_app, 1.08f, 6.2f);  // Approaching NW jet (brighter, faster apparent knot flow)
        add_wispy_jet(jet_rec, 0.42f, 4.0f);  // Receding SE counter-jet (~2.5x dimmer)

        // B. Hyper-Detailed 30-Step Volumetric L1 Tidal Wind Stream (5 Braided Kelvin-Helmholtz Tendrils)
        //    + Detailed Incandescent Bow-Shock Arc & Spray Filaments!
        {
            float t0_b, t1_b;
            if (intersect_sphere_range(ro, rd, st_mid, st_brad, t_opaque, t0_b, t1_b)) {
                const int S_STEPS = 30;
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

                    float r_lat = 0.0160f * (1.38f - 0.74f * u_est);
                    float r_z   = 0.0085f * (1.32f - 0.66f * u_est);
                    float q2 = (l_off * l_off) / (r_lat * r_lat) + (z_off * z_off) / (r_z * r_z);
                    if (q2 > 6.8f) continue;

                    float env_cross = std::exp(-0.5f * q2) * smoothstep(6.8f, 2.2f, q2);
                    float env_u = smoothstep(0.0f, 0.04f, u_est) * smoothstep(1.0f, 0.90f, u_est);

                    // 5 razor-fine braided plasma tendrils + stretched Kelvin-Helmholtz ridged turbulence!
                    float f_ph = u_est * 9.0f - phase * 5.2f;
                    float s1 = std::exp(-std::pow((l_off - 0.42f * r_lat * std::sin(f_ph * 1.15f)) / (0.20f * r_lat), 2.0f));
                    float s2 = std::exp(-std::pow((l_off + 0.38f * r_lat * std::cos(f_ph * 1.05f)) / (0.22f * r_lat), 2.0f));
                    float s3 = std::exp(-std::pow((l_off - 0.18f * r_lat * std::sin(f_ph * 1.65f + 1.8f)) / (0.16f * r_lat), 2.0f));
                    float s4 = std::exp(-std::pow((z_off - 0.35f * r_z * std::cos(f_ph * 1.3f)) / (0.28f * r_z), 2.0f));
                    float tendrils = 0.55f * s1 + 0.50f * s2 + 0.45f * s3 * s4;

                    float kh_fine = ridged_fbm3(Vec3(f_ph * 1.7f, l_off * 210.0f, z_off * 230.0f), 4);
                    float kh_mid  = fbm3(Vec3(f_ph * 1.0f + 4.1f, l_off * 95.0f, z_off * 110.0f), 3);

                    float dens = env_cross * env_u * (0.20f * kh_mid + 0.85f * kh_fine * (0.35f + 0.95f * tendrils));

                    // Color heats from deep ionized cerulean-cyan at the gravity-darkened L1 apex to incandescent shock white-gold at impact!
                    Vec3 scol = mix3(Vec3(0.20f, 0.62f, 1.52f), Vec3(1.10f, 0.96f, 0.82f), std::pow(u_est, 1.45f) * 0.68f);
                    stream_emit += scol * (dens * sdt * 17.5f);
                }
                acc += stream_emit;
            }

            // Detailed incandescent shock-heated bow-shock arc & spray filaments at the disk rim impact!
            float t0_bs, t1_bs;
            if (intersect_sphere_range(ro, rd, p_bow, 0.025f, t_opaque, t0_bs, t1_bs)) {
                const int B_STEPS = 8;
                float bdt = (t1_bs - t0_bs) / B_STEPS;
                for (int k = 0; k < B_STEPS; ++k) {
                    Vec3 p = ro + rd * (t0_bs + (k + 0.5f) * bdt);
                    Vec3 rel = p - p_bh;
                    float r_b = length(rel);
                    float dz_b = dot(rel, spin_axis);
                    float dr_arc = (r_b - r_disk_out * 0.96f) / 0.0020f;
                    float ang_align = clampf(dot(normalize(rel), normalize(p_bow - p_bh)), 0.0f, 1.0f);
                    float shock_tex = 0.55f + 0.75f * ridged_fbm3(p * 180.0f - u_axis * (phase * 6.0f), 3);
                    float arc = std::exp(-dr_arc * dr_arc) * std::exp(-(dz_b * dz_b) / (2.0f * 0.0024f * 0.0024f))
                              * std::pow(ang_align, 9.0f) * shock_tex;
                    acc += Vec3(0.65f, 1.05f, 2.05f) * (arc * bdt * 55.0f);
                }
            }
        }

        // C. SEAMLESS Atmospheric Limb Corona & Dynamic Magnetic Coronal Streamers around HDE 226868
        //    CRITICAL FIX: Strictly skipped on rays hitting the front star photosphere (!hit_star),
        //    permanently eliminating v3's r=0.088 inner circular contour ring!
        if (!hit_star) {
            Vec3 oc = ro - p_star;
            float t_ca = -dot(oc, rd);
            if (t_ca > 0.0f && t_ca < t_opaque) {
                Vec3 p_ca = ro + rd * t_ca;
                Vec3 rel_st = p_ca - p_star;
                float r_ca = length(rel_st);
                if (r_ca > 0.085f && r_ca < 0.35f) {
                    Vec3 rhat = rel_st / r_ca;
                    float cos_nose = clampf(dot(rhat, u_axis), 0.0f, 1.0f);
                    float r_surf = 0.1005f + 0.0315f * std::pow(cos_nose, 3.2f);
                    float dr = std::max(0.0f, r_ca - r_surf);
                    float outer_feather = smoothstep(0.34f, 0.14f, r_ca);

                    float cph = std::cos(TWO_PI * phase), sph = std::sin(TWO_PI * phase);
                    // Silky optical coronal scattering + delicate subtle magnetic wind streamers
                    float streamers = fbm3(rhat * 12.0f + Vec3(0.14f * cph, 0.14f * sph, 0.06f * cph), 4);
                    float fine_wisps = ridged_fbm3(rhat * 26.0f - Vec3(0.18f * sph, 0.18f * cph, 0.0f), 3);
                    float wind_rays = 0.62f + 0.58f * fbm3(rhat * 9.0f + Vec3(0.12f * cph, 0.12f * sph, 0.0f), 3);

                    float atmo_inner = std::exp(-dr / 0.0072f) * 0.58f;
                    float prom_glow  = std::exp(-dr / 0.0110f) * smoothstep(0.45f, 0.88f, 0.60f * streamers + 0.40f * fine_wisps) * 0.24f;
                    float atmo_mid   = std::exp(-dr / 0.0280f) * (0.14f + 0.08f * streamers);
                    float wind_outer = std::exp(-dr / 0.078f) * 0.044f * wind_rays;

                    Vec3 col_atmo = Vec3(0.24f, 0.62f, 1.55f) * (atmo_inner + prom_glow)
                                  + Vec3(0.14f, 0.44f, 1.22f) * (atmo_mid + wind_outer);
                    acc += col_atmo * outer_feather;
                }
            }
        }

        return acc;
    }

    // Full True-Scale Cinema Raytrace
    Vec3 trace_ray(const Vec3& ro, const Vec3& rd, const DeepSpaceSky& sky, float& out_t_opaque) const {
        float t_star = intersect_star(ro, rd, 6.0f);
        bool hit_star = (t_star > 0.0f);
        out_t_opaque = hit_star ? t_star : 6.0f;

        Vec3 bg;
        if (hit_star) {
            float mu = 1.0f;
            bg = shade_star(ro + rd * t_star, rd, mu);
        } else {
            bg = sky.sample_nebula(rd);
        }

        // Compact 3D volumetric relativistic accretion disk (~6.75 R_sun) in front of t_opaque
        Vec3 disk_emit(0, 0, 0);
        float disk_trans = 1.0f;
        eval_compact_disk_volume(ro, rd, out_t_opaque, disk_emit, disk_trans);

        Vec3 col = disk_emit + bg * disk_trans;

        // Additive volumetric translucent jets, braided L1 wind filaments, bow shock & O-star corona
        col += eval_volumetrics(ro, rd, out_t_opaque, hit_star);
        return col;
    }
};

// ---------------------------------------------------------------------------
// Camera Choreography: Smooth Unbroken 14.0 s 3D Circling + Gentle Zoom-In Glide
// ---------------------------------------------------------------------------
struct Camera {
    Vec3 pos, fwd, right, up;
    float tan_half, aspect, dist;
};

static Camera make_camera_v4(float u_time, int w, int h) {
    float s = u_time;
    float s_ease = s * s * (3.0f - 2.0f * s);
    float az = (-104.0f + 84.0f * (0.35f * s + 0.65f * s_ease)) * PI / 180.0f;
    float el = (29.5f - 11.0f * s_ease) * PI / 180.0f;
    float cam_dist = 0.80f - 0.24f * s_ease;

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
    float roll = (-16.0f + 4.0f * s_ease) * PI / 180.0f;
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
    if (std::abs(nx) > 1.06f || std::abs(ny) > 1.06f) return false;
    sx = (nx + 1.0f) * 0.5f * w;
    sy = (1.0f - ny) * 0.5f * h;
    return true;
}

// ---------------------------------------------------------------------------
// Separable Linear HDR Multi-Scale Optical PSF Bloom + ACES Filmic -> sRGB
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
    float bh_sx, float bh_sy, bool bh_visible
) {
    int bw = w / 2, bh = h / 2;
    std::vector<Vec3> bright(bw * bh), tmp(bw * bh), blur1(bw * bh), blur2(bw * bh), blur3(bw * bh);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            Vec3 c = (hdr[(2 * y) * w + (2 * x)] + hdr[(2 * y) * w + (2 * x + 1)] +
                      hdr[(2 * y + 1) * w + (2 * x)] + hdr[(2 * y + 1) * w + (2 * x + 1)]) * 0.25f;
            float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            // Higher bloom threshold (1.05) preserves fine photospheric micro-granulation without washing it out!
            float excess = std::max(0.0f, lum - 1.05f) / (lum + 1e-5f);
            bright[y * bw + x] = c * excess;
        }
    }

    blur_separable(bright, blur1, tmp, bw, bh, 7, 2.4f);
    blur_separable(bright, blur2, tmp, bw, bh, 22, 8.5f);
    blur_separable(bright, blur3, tmp, bw, bh, 48, 22.0f);

    out_rgb.resize((size_t)w * h * 3);
    const float exposure = 0.86f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float ny = (2.0f * y / h) - 1.0f;
        int by = std::min(bh - 1, y / 2);
        for (int x = 0; x < w; ++x) {
            float nx = (2.0f * x / w) - 1.0f;
            int bx = std::min(bw - 1, x / 2);

            Vec3 c = hdr[(size_t)y * w + x]
                   + blur1[by * bw + bx] * 0.24f
                   + blur2[by * bw + bx] * 0.16f
                   + blur3[by * bw + bx] * 0.12f;

            // Delicate crisp 4-point optical diffraction cross + faint anamorphic glint on the blazing compact BH core
            if (bh_visible) {
                float dx = x - bh_sx;
                float dy = y - bh_sy;
                if (std::abs(dx) < 92.0f && std::abs(dy) < 92.0f) {
                    float u = 0.7071f * (dx + dy);
                    float v = 0.7071f * (dx - dy);
                    float sp1 = std::exp(-std::abs(v) * 1.25f) * std::exp(-std::abs(u) * 0.044f);
                    float sp2 = std::exp(-std::abs(u) * 1.25f) * std::exp(-std::abs(v) * 0.044f);
                    float anam = std::exp(-std::abs(dy) * 0.60f) * std::exp(-std::abs(dx) * 0.026f) * 0.15f;
                    c += Vec3(0.58f, 0.86f, 1.60f) * ((sp1 + sp2) * 0.44f + anam);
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

static inline float phase_for_u(float u_time) {
    return 0.16f + 1.12f * u_time;
}

static void render_frame(
    const SceneState& scene,
    const DeepSpaceSky& sky,
    float u_time,
    int w, int h,
    int frame_idx,
    std::vector<Vec3>& hdr_buf,
    std::vector<float>& depth_buf,
    std::vector<uint8_t>& rgb_buf
) {
    Camera cam = make_camera_v4(u_time, w, h);

    float bh_sx = 0.0f, bh_sy = 0.0f;
    bool bh_vis = project_point(cam, scene.p_bh, w, h, bh_sx, bh_sy);
    if (bh_vis) {
        Vec3 to_bh = scene.p_bh - cam.pos;
        float d_bh = length(to_bh);
        float t_st = scene.intersect_star(cam.pos, to_bh / d_bh, d_bh);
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
            float t_op = 6.0f;
            hdr_buf[(size_t)y * w + x] = scene.trace_ray(cam.pos, rd, sky, t_op);
            depth_buf[(size_t)y * w + x] = t_op;
        }
    }

    // Direct-project 28,000 razor-sharp sub-pixel pinpoint Cygnus Milky Way stars
    for (const auto& st : sky.stars) {
        float sx, sy;
        if (!project_dir(cam, st.dir, w, h, sx, sy)) continue;
        int cx = (int)std::floor(sx + 0.5f);
        int cy = (int)std::floor(sy + 0.5f);
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
        if (depth_buf[(size_t)cy * w + cx] < 5.0f) continue;

        int rad = st.has_spike ? 16 : (st.flux > 1.5f ? 3 : 2);
        float inv_2s2 = 1.0f / (2.0f * st.sigma * st.sigma);
        Vec3 scol = st.rgb * st.flux;

        for (int dy = -rad; dy <= rad; ++dy) {
            int py = cy + dy;
            if (py < 0 || py >= h) continue;
            for (int dx = -rad; dx <= rad; ++dx) {
                int px = cx + dx;
                if (px < 0 || px >= w) continue;
                if (depth_buf[(size_t)py * w + px] < 5.0f) continue;

                float ddx = (px + 0.5f) - sx;
                float ddy = (py + 0.5f) - sy;
                float r2 = ddx * ddx + ddy * ddy;
                float psf = std::exp(-r2 * inv_2s2);
                if (st.has_spike) {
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

    post_process_to_rgb24(hdr_buf, rgb_buf, w, h, frame_idx, bh_sx, bh_sy, bh_vis);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n  %s preview_u <u_time> <out.ppm> [w] [h]\n  %s stream <n_frames> [w] [h]\n  %s track <n_frames> [w] [h]\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    SceneState scene;
    scene.init_roche();

    if (mode == "track") {
        int n_frames = std::atoi(argv[2]);
        int w = (argc >= 4) ? std::atoi(argv[3]) : 1280;
        int h = (argc >= 5) ? std::atoi(argv[4]) : 720;
        std::printf("[\n");
        for (int f = 0; f < n_frames; ++f) {
            float u = (float)f / (float)n_frames;
            float phi = phase_for_u(u);
            scene.update(phi);
            Camera cam = make_camera_v4(u, w, h);
            float bx = 0, by = 0, sx = 0, sy = 0;
            project_point(cam, scene.p_bh, w, h, bx, by);
            project_point(cam, scene.p_star, w, h, sx, sy);
            Vec3 to_bh = scene.p_bh - cam.pos;
            float d_bh = length(to_bh);
            float t_st = scene.intersect_star(cam.pos, to_bh / d_bh, d_bh);
            bool bh_vis = !(t_st > 0.0f && t_st < d_bh);
            std::printf("  {\"u\": %.6f, \"phi\": %.6f, \"bh_x\": %.2f, \"bh_y\": %.2f, \"bh_vis\": %s, \"st_x\": %.2f, \"st_y\": %.2f, \"cam_dist\": %.5f}%s\n",
                        u, phi, bx, by, bh_vis ? "true" : "false", sx, sy, cam.dist, (f + 1 < n_frames) ? "," : "");
        }
        std::printf("]\n");
        return 0;
    }

    DeepSpaceSky sky;
    std::fprintf(stderr, "[cygnus-x1 cinema v4] Building 3072x1536 Cygnus/Sh2-101 HDR nebula + 28,000 pinpoint stars...\n");
    sky.build();

    std::vector<Vec3> hdr_buf;
    std::vector<float> depth_buf;
    std::vector<uint8_t> rgb_buf;

    if (mode == "preview_u") {
        float u = std::strtof(argv[2], nullptr);
        std::string out_path = (argc >= 4) ? argv[3] : "preview_raw.ppm";
        int w = (argc >= 5) ? std::atoi(argv[4]) : 1280;
        int h = (argc >= 6) ? std::atoi(argv[5]) : 720;

        float phi = phase_for_u(u);
        scene.update(phi);
        double t0 = omp_get_wtime();
        render_frame(scene, sky, u, w, h, 0, hdr_buf, depth_buf, rgb_buf);
        double dt = omp_get_wtime() - t0;
        std::fprintf(stderr, "[cygnus-x1 cinema v4] Rendered preview %dx%d at u=%.3f (phi=%.3f) in %.3f s\n", w, h, u, phi, dt);

        std::ofstream ofs(out_path, std::ios::binary);
        ofs << "P6\n" << w << " " << h << "\n255\n";
        ofs.write(reinterpret_cast<const char*>(rgb_buf.data()), rgb_buf.size());
        return 0;
    } else if (mode == "stream") {
        int n_frames = std::atoi(argv[2]);
        int w = (argc >= 4) ? std::atoi(argv[3]) : 1280;
        int h = (argc >= 5) ? std::atoi(argv[4]) : 720;

        double t_start = omp_get_wtime();
        for (int f = 0; f < n_frames; ++f) {
            float u = (float)f / (float)n_frames;
            float phi = phase_for_u(u);
            scene.update(phi);
            render_frame(scene, sky, u, w, h, f, hdr_buf, depth_buf, rgb_buf);
            std::fwrite(rgb_buf.data(), 1, rgb_buf.size(), stdout);
            if ((f + 1) % 30 == 0 || f == n_frames - 1) {
                double elap = omp_get_wtime() - t_start;
                std::fprintf(stderr, "[cygnus-x1 cinema v4] Frame %d/%d (%.1f%%) — %.2f s elapsed (%.2f fps)\n",
                             f + 1, n_frames, 100.0 * (f + 1) / n_frames, elap, (f + 1) / elap);
            }
        }
        std::fflush(stdout);
        return 0;
    }

    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
