// NGC 4258 (M106) Seamless Single-Shot Visible-Light Cinema Engine (v3)
// C++17 + OpenMP Physically-Based Volumetric & Gravitational-Dynamics HDR Renderer
//
// Grounded 100% in Reid, Pesce & Riess (2019) Table 2 + Argon et al. (2007) 367 VLBI spots
// + Humphreys et al. (2008, 2013):
//   - SMBH mass: M_BH = 3.98e7 M_sun, Distance: D = 7.576 Mpc (1 mas = 0.0367295 pc = 7,576 AU)
//   - Quadratic warp about r_ref = 6.1 mas:
//       i(r)  = 87.05 + 2.59*(r - 6.1) + 0.041*(r - 6.1)^2  [deg]
//       PA(r) = 88.43 + 2.21*(r - 6.1) - 0.130*(r - 6.1)^2  [deg]
//   - Differential Keplerian shear: P(r) = 836.2 * (r / 4.0 mas)^1.5 yr
//   - Organic multi-scale domain-warped turbulent dusty molecular filaments + self-gravitating
//     trailing spiral density waves (NO striped concentric lathe grooves!)
//   - True-to-scale invisible sub-pixel SMBH (R_s = 0.786 AU = 14,000x smaller than inner disk)
//   - Four in-scene physical manifestations of gravity & warped space right at 0.02-0.30 pc:
//       1. 22 fast-orbiting inner nuclear stars (S-star analogues, r = 0.015-0.13 pc,
//          exact 3D eccentric Keplerian orbits v ~ 1,200-3,200 km/s with tapered wakes)
//       2. Subtle optical core gravitational-lensing shimmer + whisper-thin Lense-Thirring
//          frame-dragging / Bardeen-Petterson torque streamlines twisting from BH spin axis
//          into the inner warped disk rim (visualizing what drives the warp & spiral waves!)
//       3. Asymmetric 22 GHz bipolar radio jet perpendicular to inner disk (r = 3.8 mas),
//          visibly offset from outer warped disk plane (r = 7.8 mas)
//       4. 367 real Argon+ (2007) 22 GHz H2O maser clumps + faint centripetal-pull streaks
//          on the front-side systemic masers (+8.1 km/s/yr toward SMBH)
//   - Multi-scale 3D nuclear star cluster (spanning 1 mas -> 2,500 mas = 92 pc) for a seamless
//     unbroken fly-through from Hubble's golden nuclear bulge straight into the warped disk!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

static constexpr float PIF = 3.14159265358979323846f;
static constexpr float DEG2RAD = PIF / 180.0f;

struct Vec3 {
    float x, y, z;
    inline Vec3() : x(0), y(0), z(0) {}
    inline Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    inline Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    inline Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    inline Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    inline Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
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
    float inv = 1.0f / (std::sqrt(length2(v)) + 1e-12f);
    return v * inv;
}
inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }

// ---------------------------------------------------------------------------
// Fast Deterministic 3D Value Noise & Domain-Warped FBM
// ---------------------------------------------------------------------------
static inline uint32_t hash3i(int x, int y, int z) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + uint32_t(z) * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
static inline float hash3f(int x, int y, int z) {
    return float(hash3i(x, y, z) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static inline float noise3(float x, float y, float z) {
    int xi = int(std::floor(x));
    int yi = int(std::floor(y));
    int zi = int(std::floor(z));
    float xf = x - xi, yf = y - yi, zf = z - zi;
    float u = xf * xf * (3.0f - 2.0f * xf);
    float v = yf * yf * (3.0f - 2.0f * yf);
    float w = zf * zf * (3.0f - 2.0f * zf);

    float c000 = hash3f(xi, yi, zi);
    float c100 = hash3f(xi + 1, yi, zi);
    float c010 = hash3f(xi, yi + 1, zi);
    float c110 = hash3f(xi + 1, yi + 1, zi);
    float c001 = hash3f(xi, yi, zi + 1);
    float c101 = hash3f(xi + 1, yi, zi + 1);
    float c011 = hash3f(xi, yi + 1, zi + 1);
    float c111 = hash3f(xi + 1, yi + 1, zi + 1);

    float x00 = c000 + u * (c100 - c000);
    float x10 = c010 + u * (c110 - c010);
    float x01 = c001 + u * (c101 - c001);
    float x11 = c011 + u * (c111 - c011);
    float y0 = x00 + v * (x10 - x00);
    float y1 = x01 + v * (x11 - x01);
    return y0 + w * (y1 - y0);
}

static inline float fbm3(float x, float y, float z, int octaves = 3) {
    float val = 0.0f, amp = 0.54f, freq = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        val += amp * noise3(x * freq, y * freq, z * freq);
        freq *= 2.08f;
        amp *= 0.49f;
    }
    return val;
}

static Vec3 blackbody_rgb(float temp_k) {
    float t = clampf((temp_k - 2800.0f) / 14000.0f, 0.0f, 1.0f);
    if (t < 0.25f) {
        return lerp(Vec3(1.00f, 0.44f, 0.18f), Vec3(1.00f, 0.80f, 0.54f), t / 0.25f);
    } else if (t < 0.55f) {
        return lerp(Vec3(1.00f, 0.80f, 0.54f), Vec3(0.98f, 0.98f, 1.00f), (t - 0.25f) / 0.30f);
    } else {
        return lerp(Vec3(0.98f, 0.98f, 1.00f), Vec3(0.62f, 0.82f, 1.00f), (t - 0.55f) / 0.45f);
    }
}

// ---------------------------------------------------------------------------
// Reid et al. (2019) Table 2 Quadratically Warped Disk Basis LUT
// ---------------------------------------------------------------------------
struct WarpBasis {
    Vec3 e0, e90, n;
};

static constexpr int LUT_N = 512;
static constexpr float LUT_RMAX = 14.0f;
static WarpBasis g_warp_lut[LUT_N];

static void init_warp_lut() {
    for (int k = 0; k < LUT_N; ++k) {
        float r = (float(k) / float(LUT_N - 1)) * LUT_RMAX;
        float rc = clampf(r, 2.2f, 9.8f);
        float dr = rc - 6.1f;
        float i_deg = 87.05f + 2.59f * dr + 0.041f * dr * dr;
        float pa_deg = 88.43f + 2.21f * dr - 0.130f * dr * dr;
        float ir = i_deg * DEG2RAD;
        float om = pa_deg * DEG2RAD;
        float ci = std::cos(ir), si = std::sin(ir);
        float co = std::cos(om), so = std::sin(om);
        Vec3 e0(so, co, 0.0f);
        Vec3 e90(-co * ci, so * ci, si);
        Vec3 n = normalize(cross(e90, e0));
        g_warp_lut[k] = {e0, e90, n};
    }
}

static inline WarpBasis sample_warp(float r) {
    float f = clampf(r / LUT_RMAX, 0.0f, 0.9999f) * float(LUT_N - 1);
    int idx = int(f);
    float t = f - float(idx);
    int idx2 = std::min(idx + 1, LUT_N - 1);
    const auto& a = g_warp_lut[idx];
    const auto& b = g_warp_lut[idx2];
    return {lerp(a.e0, b.e0, t), lerp(a.e90, b.e90, t), lerp(a.n, b.n, t)};
}

static inline Vec3 disk_to_world(float r, float phi) {
    WarpBasis wb = sample_warp(r);
    return wb.e0 * (r * std::cos(phi)) + wb.e90 * (r * std::sin(phi));
}

// ---------------------------------------------------------------------------
// 367 Real Argon et al. (2007) VLBI Maser Spots
// ---------------------------------------------------------------------------
struct MaserSpot {
    Vec3 pos;
    float r_mas, phi_rad, v_opt, flux;
    int cls; // 0=blue, 1=systemic, 2=red
    Vec3 color;
    float size_mas;
};
static std::vector<MaserSpot> g_spots;

static Vec3 maser_class_color(int cls, float v_opt) {
    if (cls == 0) {
        float t = clampf((-v_opt - 280.0f) / 240.0f, 0.0f, 1.0f);
        return lerp(Vec3(0.24f, 0.88f, 1.00f), Vec3(0.10f, 0.60f, 1.00f), t);
    } else if (cls == 1) {
        float t = clampf((v_opt - 380.0f) / 200.0f, 0.0f, 1.0f);
        return lerp(Vec3(0.26f, 0.98f, 0.78f), Vec3(0.84f, 1.00f, 0.60f), t);
    } else {
        float t = clampf((v_opt - 1225.0f) / 430.0f, 0.0f, 1.0f);
        return lerp(Vec3(1.00f, 0.52f, 0.20f), Vec3(1.00f, 0.20f, 0.26f), t);
    }
}

static void load_spots(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::cerr << "Failed to open spots: " << path << "\n"; std::exit(1); }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        MaserSpot s;
        float phi_deg;
        if (ss >> s.pos.x >> s.pos.y >> s.pos.z >> s.r_mas >> phi_deg >> s.v_opt >> s.flux >> s.cls) {
            s.phi_rad = phi_deg * DEG2RAD;
            s.color = maser_class_color(s.cls, s.v_opt);
            float logf = clampf(std::log10(std::max(s.flux, 0.01f)) + 2.0f, 0.2f, 3.0f);
            s.size_mas = 0.024f + 0.013f * logf;
            g_spots.push_back(s);
        }
    }
    std::cerr << "Loaded " << g_spots.size() << " real Argon+ 2007 VLBI maser spots.\n";
}

// ---------------------------------------------------------------------------
// 22 Fast-Orbiting Inner Nuclear Stars (S-star analogues inside 0.015-0.13 pc!)
// Exact 3D Keplerian eccentric ellipses orbiting M_BH = 3.98e7 M_sun!
//   P(a_mas) = 836.2 * (a_mas / 4.0)^1.5 yr
//   e.g. a = 0.7 mas (0.026 pc) -> P = 61 yr (v_peri > 3,000 km/s!)
//        a = 1.4 mas (0.051 pc) -> P = 173 yr
//        a = 2.4 mas (0.088 pc) -> P = 389 yr
// ---------------------------------------------------------------------------
struct InnerKeplerStar {
    float a_mas;
    float ecc;
    float inc_rad;
    float Om_rad;
    float om_rad;
    float M0_rad;
    float period_yr;
    Vec3 color;
    float brightness;
    float rad_px;
};
static std::vector<InnerKeplerStar> g_inner_stars;

static void init_inner_kepler_stars() {
    uint32_t seed = 4258999u;
    auto randf = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) * (1.0f / 16777216.0f);
    };
    const int N = 22;
    g_inner_stars.reserve(N);
    for (int i = 0; i < N; ++i) {
        // Log-distributed semi-major axes inside the hollow cavity (0.55 .. 3.1 mas = 0.02 .. 0.114 pc)
        float u = (float(i) + 0.3f + 0.4f * randf()) / float(N);
        float a_mas = 0.52f * std::pow(5.8f, u);
        float ecc = 0.28f + 0.56f * randf(); // 0.28 .. 0.84 (dramatic S-star periapsis slingshots!)
        float inc_deg = 22.0f + 135.0f * randf(); // diverse 3D orbital planes around the BH
        float Om_deg = 360.0f * randf();
        float om_deg = 360.0f * randf();
        float M0 = 2.0f * PIF * randf();
        float P_yr = 836.2f * std::pow(a_mas * 0.25f, 1.5f);
        // Young nuclear B/A stars + warm K-giant cusp stars (like S2/S-cluster in Sgr A*!)
        float temp = (i % 3 == 0) ? (9500.0f + 5500.0f * randf()) : (4400.0f + 3200.0f * randf());
        float bright = (i < 8) ? (1.45f + 0.95f * randf()) : (0.85f + 0.75f * randf());
        float rad = (i < 8) ? 1.10f : 0.85f;
        g_inner_stars.push_back({
            a_mas, ecc, inc_deg * DEG2RAD, Om_deg * DEG2RAD, om_deg * DEG2RAD,
            M0, P_yr, blackbody_rgb(temp), bright, rad
        });
    }
}

static inline Vec3 kepler_star_pos(const InnerKeplerStar& st, float t_yr) {
    float M = st.M0_rad + 2.0f * PIF * (t_yr / st.period_yr);
    M = std::fmod(M, 2.0f * PIF);
    if (M < 0.0f) M += 2.0f * PIF;
    // Newton-Raphson Kepler's equation E - e sin(E) = M
    float E = M + st.ecc * std::sin(M);
    for (int it = 0; it < 6; ++it) {
        float f = E - st.ecc * std::sin(E) - M;
        float df = 1.0f - st.ecc * std::cos(E);
        E -= f / df;
    }
    float x_orb = st.a_mas * (std::cos(E) - st.ecc);
    float y_orb = st.a_mas * std::sqrt(1.0f - st.ecc * st.ecc) * std::sin(E);

    // 3D rotation (omega -> inc -> Omega) into world (X=East, Y=North, Z=LOS)
    float co = std::cos(st.om_rad), so = std::sin(st.om_rad);
    float ci = std::cos(st.inc_rad), si = std::sin(st.inc_rad);
    float cO = std::cos(st.Om_rad), sO = std::sin(st.Om_rad);

    float x1 = x_orb * co - y_orb * so;
    float y1 = x_orb * so + y_orb * co;
    float x2 = x1;
    float y2 = y1 * ci;
    float z2 = y1 * si;
    return {
        x2 * cO - z2 * sO,
        y2,
        x2 * sO + z2 * cO
    };
}

// ---------------------------------------------------------------------------
// Precomputed 4096x2048 Crisp HDR Deep-Space & M106 Nuclear Bulge Sky Dome
// ---------------------------------------------------------------------------
static constexpr int DOME_W = 4096;
static constexpr int DOME_H = 2048;
static std::vector<float> g_dome;

static void init_sky_dome() {
    g_dome.assign(size_t(DOME_W) * DOME_H * 3, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < DOME_H; ++y) {
        float theta = (float(y) + 0.5f) / float(DOME_H) * PIF;
        float st = std::sin(theta), ct = std::cos(theta);
        for (int x = 0; x < DOME_W; ++x) {
            float phi = (float(x) + 0.5f) / float(DOME_W) * 2.0f * PIF - PIF;
            Vec3 d(st * std::cos(phi), ct, st * std::sin(phi));

            float ca = 0.857f, sa = 0.515f;
            Vec3 gd(d.x * ca + d.y * sa, -d.x * sa + d.y * ca, d.z);
            float band = std::exp(-5.5f * gd.y * gd.y);
            float n1 = fbm3(gd.x * 2.5f + 2.1f, gd.y * 3.2f - 1.2f, gd.z * 2.5f + 4.8f, 3);
            float n2 = fbm3(gd.x * 5.6f - 3.3f, gd.y * 5.8f + 1.9f, gd.z * 5.6f - 2.4f, 2);
            float rift = smoothstep(0.42f, 0.72f, n2) * std::exp(-16.0f * gd.y * gd.y);

            Vec3 col(0.0032f, 0.0046f, 0.0102f);
            Vec3 warm_bulge = lerp(Vec3(0.013f, 0.017f, 0.032f), Vec3(0.038f, 0.026f, 0.018f), n1);
            col += warm_bulge * (band * (0.32f + 0.72f * n1) * (1.0f - 0.65f * rift));

            size_t id = (size_t(y) * DOME_W + x) * 3;
            g_dome[id + 0] = col.x; g_dome[id + 1] = col.y; g_dome[id + 2] = col.z;
        }
    }

    uint32_t seed = 42582026u;
    auto randf = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < 18000; ++i) {
        float u = randf(), v = randf();
        float z = 2.0f * v - 1.0f;
        float phi = 2.0f * PIF * u - PIF;
        float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        Vec3 d(r * std::cos(phi), z, r * std::sin(phi));
        if (i < 7000) {
            Vec3 q = normalize(Vec3(randf() - 0.5f, (randf() - 0.5f) * 0.42f, randf() - 0.5f));
            float ca = 0.857f, sa = 0.515f;
            d = Vec3(q.x * ca - q.y * sa, q.x * sa + q.y * ca, q.z);
        }
        float theta = std::acos(clampf(d.y, -1.0f, 1.0f));
        float az = std::atan2(d.z, d.x);
        float fx = ((az + PIF) / (2.0f * PIF)) * float(DOME_W);
        float fy = (theta / PIF) * float(DOME_H);

        float p = randf();
        float mag = std::pow(p, 11.8f);
        float bright = 0.05f + 5.2f * mag;
        float temp = 3400.0f + 11500.0f * std::pow(randf(), 1.9f);
        Vec3 col = blackbody_rgb(temp) * bright;
        float rad = 0.34f + 0.26f * std::pow(mag, 0.35f);
        int ri = std::max(1, int(std::ceil(rad * 2.8f)));
        float inv_2s2 = 1.0f / (2.0f * rad * rad);
        int cy = int(fy), cx = int(fx);
        for (int dy = -ri; dy <= ri; ++dy) {
            int yy = cy + dy;
            if (yy < 0 || yy >= DOME_H) continue;
            float ddy = float(yy) + 0.5f - fy;
            for (int dx = -ri; dx <= ri; ++dx) {
                int xx = (cx + dx + DOME_W) % DOME_W;
                float ddx = float(cx + dx) + 0.5f - fx;
                float d2 = ddx * ddx + ddy * ddy;
                if (d2 > (rad * 2.8f) * (rad * 2.8f)) continue;
                float w = std::exp(-d2 * inv_2s2);
                size_t id = (size_t(yy) * DOME_W + xx) * 3;
                g_dome[id + 0] += col.x * w; g_dome[id + 1] += col.y * w; g_dome[id + 2] += col.z * w;
            }
        }
    }
    std::cerr << "Initialized 4096x2048 crisp HDR sky dome.\n";
}

static inline Vec3 sample_dome(const Vec3& dir) {
    float theta = std::acos(clampf(dir.y, -1.0f, 1.0f));
    float az = std::atan2(dir.z, dir.x);
    float fx = ((az + PIF) / (2.0f * PIF)) * float(DOME_W) - 0.5f;
    float fy = (theta / PIF) * float(DOME_H) - 0.5f;
    if (fx < 0.0f) fx += float(DOME_W);
    int x0 = int(fx) % DOME_W;
    int x1 = (x0 + 1) % DOME_W;
    int y0 = std::min(DOME_H - 1, std::max(0, int(fy)));
    int y1 = std::min(DOME_H - 1, y0 + 1);
    float wx = fx - std::floor(fx);
    float wy = clampf(fy - float(y0), 0.0f, 1.0f);

    const float* p00 = &g_dome[(size_t(y0) * DOME_W + x0) * 3];
    const float* p10 = &g_dome[(size_t(y0) * DOME_W + x1) * 3];
    const float* p01 = &g_dome[(size_t(y1) * DOME_W + x0) * 3];
    const float* p11 = &g_dome[(size_t(y1) * DOME_W + x1) * 3];
    float w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
    return {
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11
    };
}

// ---------------------------------------------------------------------------
// Multi-Scale 3D Bulge & Nuclear Star Cluster (r = 1.4 mas -> 90,000 mas = 0.05 -> 3,300 pc!)
// Log-uniform radial distribution so 3D stars continuously emerge from Hubble's bulge and
// sweep smoothly past the camera in rich 3D parallax across the ENTIRE zoom (ZERO frozen stars!).
// ---------------------------------------------------------------------------
struct Vec3d {
    double x, y, z;
    inline Vec3d() : x(0), y(0), z(0) {}
    inline Vec3d(double a, double b, double c) : x(a), y(b), z(c) {}
    inline Vec3d(const Vec3& v) : x(v.x), y(v.y), z(v.z) {}
    inline Vec3d operator-(const Vec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    inline Vec3d operator+(const Vec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    inline Vec3d operator*(double s) const { return {x * s, y * s, z * s}; }
};
inline double dotd(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d crossd(const Vec3d& a, const Vec3d& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3d normalized(const Vec3d& v) {
    double inv = 1.0 / (std::sqrt(dotd(v, v)) + 1e-18);
    return v * inv;
}

struct Star3D {
    Vec3d pos;
    Vec3 col;
    float rad_px;
    double r_mas;
    double omega_rad_yr; // subtle differential galactic/nuclear rotation
};
static std::vector<Star3D> g_nuc_stars;

static void init_nuclear_stars_3d() {
    uint32_t seed = 1064258u;
    auto randf = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) * (1.0f / 16777216.0f);
    };
    // 7,800 log-spaced 3D bulge/nuclear-cluster stars spanning 1.4 mas (0.05 pc) -> 90,000 mas (3,300 pc)
    g_nuc_stars.reserve(7800);
    for (int i = 0; i < 7800; ++i) {
        double u = double(randf());
        double r = 1.4 * std::pow(64285.0, u); // 1.4 mas -> 90,000 mas (~3.3 kpc!)
        double z = 2.0 * double(randf()) - 1.0;
        double phi = 2.0 * 3.14159265358979323846 * double(randf());
        double sr = std::sqrt(std::max(0.0, 1.0 - z * z));
        // Oblate nuclear bulge / host-disk flattening (thicker bulge inside, gently flatter outside)
        double flat = 0.76 - 0.14 * u;
        Vec3d pos(r * sr * std::cos(phi), r * z * flat, r * sr * std::sin(phi));
        float mag = std::pow(randf(), 7.8f);
        float bright = 0.14f + 2.35f * mag;
        float temp = 3500.0f + 8200.0f * std::pow(randf(), 2.0f);
        // Subtle differential orbital angular velocity (faster near core, gentle drift in outer bulge)
        double omega = 0.0042 / std::pow(std::max(r, 3.0) * 0.25, 0.75);
        g_nuc_stars.push_back({pos, blackbody_rgb(temp) * bright, 0.48f + 0.44f * std::pow(mag, 0.4f), r, omega});
    }
}

// ---------------------------------------------------------------------------
// Helpers: Double-Precision Projection, Anti-aliased Drawing, Bloom & ACES Tonemap
// ---------------------------------------------------------------------------
static inline bool project_point_d(const Vec3d& p, const Vec3d& cam_pos,
                                   const Vec3d& right, const Vec3d& up, const Vec3d& fwd,
                                   double fov_tan, int W, int H,
                                   float& sx, float& sy, double& depth) {
    Vec3d d = p - cam_pos;
    depth = dotd(d, fwd);
    if (depth <= 0.05) return false;
    double aspect = double(W) / double(H);
    double ndc_x = dotd(d, right) / (depth * fov_tan * aspect);
    double ndc_y = dotd(d, up) / (depth * fov_tan);
    sx = float((0.5 + 0.5 * ndc_x) * double(W));
    sy = float((0.5 - 0.5 * ndc_y) * double(H));
    return true;
}

static inline bool project_point(const Vec3& p, const Vec3& cam_pos,
                                 const Vec3& right, const Vec3& up, const Vec3& fwd,
                                 float fov_tan, int W, int H,
                                 float& sx, float& sy, float& depth) {
    double dd;
    bool ok = project_point_d(Vec3d(p), Vec3d(cam_pos), Vec3d(right), Vec3d(up), Vec3d(fwd),
                              double(fov_tan), W, H, sx, sy, dd);
    depth = float(dd);
    return ok;
}

static inline void splat_hdr_px(std::vector<float>& hdr, int W, int H, float sx, float sy, const Vec3& col, float alpha) {
    int ix = int(std::floor(sx)), iy = int(std::floor(sy));
    if (ix < 0 || ix >= W - 1 || iy < 0 || iy >= H - 1) return;
    float fx = sx - float(ix), fy = sy - float(iy);
    auto add = [&](int x, int y, float w) {
        size_t id = (size_t(y) * W + x) * 3;
        hdr[id + 0] += col.x * w; hdr[id + 1] += col.y * w; hdr[id + 2] += col.z * w;
    };
    add(ix, iy, (1 - fx) * (1 - fy) * alpha);
    add(ix + 1, iy, fx * (1 - fy) * alpha);
    add(ix, iy + 1, (1 - fx) * fy * alpha);
    add(ix + 1, iy + 1, fx * fy * alpha);
}

static void draw_hdr_segment(std::vector<float>& hdr, int W, int H,
                             float x0, float y0, float x1, float y1,
                             const Vec3& col, float alpha, float thickness = 1.0f) {
    float dx = x1 - x0, dy = y1 - y0;
    float len = std::sqrt(dx * dx + dy * dy);
    if (len < 0.2f || len > 1600.0f) return;
    int steps = std::max(1, int(std::ceil(len * 1.15f)));
    float inv_s = 1.0f / float(steps);
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) * inv_s;
        float px = x0 + dx * t, py = y0 + dy * t;
        if (px < 1 || px >= W - 2 || py < 1 || py >= H - 2) continue;
        splat_hdr_px(hdr, W, H, px, py, col, alpha);
        if (thickness > 1.2f) {
            float nx = -dy / len * 0.65f, ny = dx / len * 0.65f;
            splat_hdr_px(hdr, W, H, px + nx, py + ny, col, alpha * 0.45f);
            splat_hdr_px(hdr, W, H, px - nx, py - ny, col, alpha * 0.45f);
        }
    }
}

static void splat_star_psf(std::vector<float>& hdr, int W, int H, float sx, float sy,
                           const Vec3& col, float rad_px, bool tiny_spikes = false) {
    float r_max = std::max(2.2f, rad_px * 3.8f);
    int ri = int(std::ceil(r_max));
    int x0 = std::max(0, int(sx) - ri), x1 = std::min(W - 1, int(sx) + ri);
    int y0 = std::max(0, int(sy) - ri), y1 = std::min(H - 1, int(sy) + ri);
    float inv_2s2 = 1.0f / (2.0f * rad_px * rad_px);
    for (int yy = y0; yy <= y1; ++yy) {
        float dy = float(yy) + 0.5f - sy;
        for (int xx = x0; xx <= x1; ++xx) {
            float dx = float(xx) + 0.5f - sx;
            float r2 = dx * dx + dy * dy;
            if (r2 > r_max * r_max) continue;
            float rr = std::sqrt(r2);
            float win = 1.0f - smoothstep(r_max * 0.5f, r_max, rr);
            float w = (std::exp(-r2 * inv_2s2) + 0.16f * std::exp(-r2 * inv_2s2 * 0.22f)) * win;
            size_t id = (size_t(yy) * W + xx) * 3;
            hdr[id + 0] += col.x * w; hdr[id + 1] += col.y * w; hdr[id + 2] += col.z * w;
        }
    }
    if (tiny_spikes) {
        int sl = int(5.5f + 4.5f * rad_px);
        for (int k = -sl; k <= sl; ++k) {
            if (std::abs(k) < 1) continue;
            float w = std::exp(-std::abs(float(k)) / (0.28f * sl)) * 0.14f;
            int x1s = int(sx) + k, y1s = int(sy);
            if (x1s >= 0 && x1s < W && y1s >= 0 && y1s < H) {
                size_t id = (size_t(y1s) * W + x1s) * 3;
                hdr[id + 0] += col.x * w; hdr[id + 1] += col.y * w; hdr[id + 2] += col.z * w;
            }
            int x2s = int(sx), y2s = int(sy) + k;
            if (x2s >= 0 && x2s < W && y2s >= 0 && y2s < H) {
                size_t id = (size_t(y2s) * W + x2s) * 3;
                hdr[id + 0] += col.x * w; hdr[id + 1] += col.y * w; hdr[id + 2] += col.z * w;
            }
        }
    }
}

static void blur_separable(const std::vector<float>& src, std::vector<float>& dst,
                           std::vector<float>& tmp, int W, int H, float sigma) {
    int radius = std::max(1, int(std::ceil(sigma * 2.5f)));
    std::vector<float> kern(2 * radius + 1);
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        float w = std::exp(-0.5f * (float(i) / sigma) * (float(i) / sigma));
        kern[i + radius] = w; sum += w;
    }
    for (float& w : kern) w /= sum;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* row_in = &src[size_t(y) * W * 3];
        float* row_out = &tmp[size_t(y) * W * 3];
        for (int x = 0; x < W; ++x) {
            float r = 0, g = 0, b = 0;
            for (int k = -radius; k <= radius; ++k) {
                int xx = std::min(W - 1, std::max(0, x + k));
                float w = kern[k + radius];
                r += row_in[xx * 3 + 0] * w; g += row_in[xx * 3 + 1] * w; b += row_in[xx * 3 + 2] * w;
            }
            row_out[x * 3 + 0] = r; row_out[x * 3 + 1] = g; row_out[x * 3 + 2] = b;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float* row_out = &dst[size_t(y) * W * 3];
        for (int x = 0; x < W; ++x) {
            float r = 0, g = 0, b = 0;
            for (int k = -radius; k <= radius; ++k) {
                int yy = std::min(H - 1, std::max(0, y + k));
                float w = kern[k + radius];
                const float* p = &tmp[(size_t(yy) * W + x) * 3];
                r += p[0] * w; g += p[1] * w; b += p[2] * w;
            }
            row_out[x * 3 + 0] = r; row_out[x * 3 + 1] = g; row_out[x * 3 + 2] = b;
        }
    }
}

static inline float aces_tonemap(float x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}
static inline float linear_to_srgb(float x) {
    x = clampf(x, 0.0f, 1.0f);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
}

// ===========================================================================
// ORGANIC DOMAIN-WARPED VOLUMETRIC MOLECULAR DISK (ZERO CONCENTRIC STRIPES!)
// ===========================================================================
struct VolSample { Vec3 em; float ext; };

static inline VolSample sample_organic_warped_disk(const Vec3& p, float sim_yr, const Vec3& jet_axis,
                                                   float disk_vis, float grav_fx) {
    float r2 = length2(p);
    Vec3 em(0, 0, 0);
    float ext = 0.0f;

    // 1. Organic, turbulent, self-gravitating warped dusty molecular ACCRETION DISK (r = 2.4 .. 11.0 mas)
    //    with luminous X-ray-irradiated inner rim (Neufeld & Maloney 1995) & trailing spiral density waves
    if (disk_vis > 0.005f && r2 < 11.6f * 11.6f && std::abs(p.y) < 2.0f) {
        float r = std::sqrt(r2);
        if (r > 2.2f && r < 11.2f) {
            WarpBasis wb = sample_warp(r);
            float h = dot(p, wb.n);
            float H = 0.032f + 0.0095f * r;
            if (std::abs(h) < 3.2f * H) {
                float u = dot(p, wb.e0);
                float v = dot(p, wb.e90);
                float r_cyl = std::sqrt(u * u + v * v) + 1e-6f;
                float mol_in = smoothstep(2.40f, 3.55f, r_cyl);
                float mol_out = 1.0f - smoothstep(7.90f, 10.95f, r_cyl);
                float env = mol_in * mol_out * disk_vis;
                if (env > 0.001f) {
                    float vert = std::exp(-0.5f * (h / H) * (h / H));
                    float phi = std::atan2(v, u);
                    float P_yr = 836.2f * std::pow(std::max(r_cyl, 2.4f) * 0.25f, 1.5f);
                    float phi_rot = phi - (2.0f * PIF * sim_yr) / P_yr;
                    float log_r = std::log(r_cyl + 0.25f);

                    // Domain-warped organic spiral gas filaments (zero concentric stripes!)
                    float sp_ang = phi_rot + 2.65f * log_r;
                    float sx = r_cyl * std::cos(sp_ang) * 0.62f;
                    float sz = r_cyl * std::sin(sp_ang) * 0.62f;
                    float sy = h * 7.5f;

                    float wx = fbm3(sx * 0.85f + 2.7f, sy * 0.7f, sz * 0.85f - 1.4f, 2) - 0.5f;
                    float wz = fbm3(sx * 0.85f - 4.1f, sy * 0.7f + 1.9f, sz * 0.85f + 3.2f, 2) - 0.5f;
                    float cloud_coarse = fbm3(sx + 1.65f * wx, sy, sz + 1.65f * wz, 3);
                    float cloud_fine = fbm3(sx * 2.2f - 1.1f * wz + 5.1f, sy * 1.4f, sz * 2.2f + 1.1f * wx - 2.3f, 2);

                    float arm_phase = 2.0f * phi_rot + 6.4f * log_r + 2.4f * wx;
                    float arm2 = 0.5f + 0.5f * std::cos(arm_phase);
                    float arm3 = 0.5f + 0.5f * std::cos(3.0f * phi_rot + 9.2f * log_r + 2.1f * wz + 1.3f);
                    float wave_ridge = 0.46f + 0.38f * arm2 + 0.24f * arm3;

                    float clumpy = clampf((0.55f * cloud_coarse + 0.58f * cloud_fine) * wave_ridge * 1.65f, 0.04f, 1.85f);
                    float dark_rift = smoothstep(0.36f, 0.66f, 1.0f - cloud_fine) * smoothstep(0.30f, 0.65f, 1.0f - arm2);
                    float dens = env * vert * clumpy;

                    // Luminous X-ray-irradiated inner molecular rim (Neufeld & Maloney 1995, r ~ 3.2-4.3 mas)
                    float inner_rim_glow = std::exp(-((r_cyl - 3.65f) / 0.72f) * ((r_cyl - 3.65f) / 0.72f));

                    float rn = clampf((r_cyl - 2.7f) / 6.2f, 0.0f, 1.0f);
                    Vec3 warm_dust = lerp(Vec3(1.24f, 0.74f, 0.38f), Vec3(0.42f, 0.26f, 0.19f), rn);
                    Vec3 cool_dust = Vec3(0.15f, 0.18f, 0.25f);
                    float illum = (1.22f / (0.28f + 0.105f * r_cyl * r_cyl)) * (0.55f + 0.72f * arm2) * (1.0f - 0.56f * dark_rift);
                    float rim = 0.55f + 0.78f * smoothstep(0.14f * H, 1.35f * H, std::abs(h));
                    Vec3 col = lerp(cool_dust, warm_dust, clampf(illum * 1.08f, 0.0f, 1.0f));
                    col += Vec3(0.95f, 0.62f, 0.28f) * (inner_rim_glow * 0.52f * (0.5f + 0.6f * arm2));
                    col += Vec3(0.05f, 0.08f, 0.14f) * smoothstep(5.5f, 9.5f, r_cyl) * cloud_fine;

                    em += col * (dens * illum * rim * 1.72f);
                    ext += dens * (1.95f + 1.45f * std::exp(-2.8f * (h / H) * (h / H)) + 0.80f * dark_rift);
                }
            }
        }
    }

    // 2. Wispy Inward-Spiraling Accretion Streams feeding from the molecular rim (r = 3.8 mas)
    //    into the glowing central AGN engine (r -> 0.15 mas) — unmistakably an active accretion disk!
    if (disk_vis > 0.01f && r2 > 0.06f * 0.06f && r2 < 4.1f * 4.1f && std::abs(p.y) < 0.85f) {
        float r = std::sqrt(r2);
        WarpBasis wb0 = sample_warp(std::max(r, 2.2f));
        float h0 = dot(p, wb0.n);
        float H_in = 0.045f + 0.028f * r;
        if (std::abs(h0) < 3.2f * H_in) {
            float u0 = dot(p, wb0.e0);
            float v0 = dot(p, wb0.e90);
            float r_cyl = std::sqrt(u0 * u0 + v0 * v0) + 1e-5f;
            float phi0 = std::atan2(v0, u0);
            float vert0 = std::exp(-0.5f * (h0 / H_in) * (h0 / H_in));
            float cav_env = smoothstep(0.10f, 0.35f, r_cyl) * (1.0f - smoothstep(2.6f, 4.0f, r_cyl));

            // Faster Keplerian inward-spiraling accretion streams (2 main tidal streams + turbulent wisps)
            float P_in = 836.2f * std::pow(std::max(r_cyl, 0.65f) * 0.25f, 1.5f);
            float phi_in = phi0 - (2.0f * PIF * sim_yr) / P_in;
            float log_r = std::log(r_cyl + 0.15f);
            float stream2 = std::pow(0.5f + 0.5f * std::cos(2.0f * phi_in + 5.2f * log_r), 2.2f);
            float stream3 = std::pow(0.5f + 0.5f * std::cos(3.0f * phi_in + 7.4f * log_r + 1.2f), 2.0f);
            float wn = fbm3(r_cyl * std::cos(phi_in) * 1.2f + 1.9f, h0 * 6.0f, r_cyl * std::sin(phi_in) * 1.2f - 2.4f, 2);

            float heat = 1.0f - clampf((r_cyl - 0.15f) / 3.5f, 0.0f, 1.0f);
            // Hot ivory-gold near central accretion engine -> warm amber-orange merging into inner molecular rim
            Vec3 acc_col = lerp(Vec3(0.95f, 0.52f, 0.22f), Vec3(1.65f, 1.38f, 0.98f), heat * heat);
            // Subtle cool sapphire frame-dragging tint on tenuous inter-stream gas
            Vec3 drag_tint = Vec3(0.26f, 0.44f, 0.85f) * (0.28f * (1.0f - stream2) * grav_fx);
            float inten = cav_env * vert0 * (0.14f + 0.68f * stream2 + 0.35f * stream3) * (0.45f + 0.85f * wn);
            float radial_boost = 0.22f + 1.15f * heat * heat;
            em += (acc_col * radial_boost + drag_tint) * (inten * 0.62f * disk_vis);
            ext += inten * 0.22f * disk_vis;
        }
    }

    // 3. Prominent, Authentic Bipolar AGN Relativistic Jet along Inner Disk Spin Axis n(3.8 mas)
    //    PA = -7.3 deg (West of North -> leans top-RIGHT NNW, matching M106's real nuclear jet
    //    & anomalous-arm axis!). Brighter approaching Northern jet (+z_jet), dimmer Southern counter-jet!
    float z_jet = dot(p, jet_axis);
    float abs_z = std::abs(z_jet);
    if (abs_z > 0.08f && abs_z < 115.0f) {
        float r_perp2 = std::max(0.0f, r2 - z_jet * z_jet);
        // Collimated relativistic jet cone: crisp bright core + translucent outer synchrotron sheath
        float jet_core_r = 0.022f + 0.024f * std::pow(abs_z, 0.92f);
        float jet_sheath_r = 0.055f + 0.068f * std::pow(abs_z, 0.94f);
        if (r_perp2 < (2.6f * jet_sheath_r) * (2.6f * jet_sheath_r)) {
            float rad_core = std::exp(-2.4f * r_perp2 / (jet_core_r * jet_core_r));
            float rad_sheath = std::exp(-1.5f * r_perp2 / (jet_sheath_r * jet_sheath_r));
            // Smooth axial profile: luminous launch base near SMBH, tapering gracefully out into nuclear kpc scale
            float base_launch = smoothstep(0.08f, 0.32f, abs_z);
            float axial_subpc = base_launch * std::exp(-0.17f * abs_z);
            float axial_ext = smoothstep(2.0f, 8.0f, abs_z) * std::exp(-0.028f * abs_z) * 0.22f;
            float axial = axial_subpc + axial_ext;

            // Relativistic Doppler beaming: Northern jet (z_jet > 0, tilting toward Earth!) ~2.4x brighter!
            float asym = (z_jet > 0.0f) ? 1.0f : 0.42f;

            // Animated outward-streaming synchrotron plasma knots shooting steadily from t = 0!
            float flow_coord = abs_z * 1.15f - sim_yr * 0.22f;
            float knots = 0.62f + 0.68f * std::pow(0.5f + 0.5f * std::sin(flow_coord * 2.4f), 2.0f);
            float j_turb = 0.65f + 0.55f * noise3(p.x * 1.4f, p.y * 0.75f - (z_jet > 0 ? sim_yr * 0.16f : -sim_yr * 0.16f), p.z * 1.4f);

            // Incandescent ice-white-cyan jet spine + luminous electric blue-violet synchrotron sheath
            Vec3 core_col = lerp(Vec3(0.95f, 1.05f, 1.55f), Vec3(0.45f, 0.72f, 1.40f), clampf(abs_z / 7.0f, 0.0f, 1.0f));
            Vec3 sheath_col = lerp(Vec3(0.42f, 0.62f, 1.45f), Vec3(0.28f, 0.44f, 1.15f), clampf(abs_z / 14.0f, 0.0f, 1.0f));

            float jet_vis = std::max(disk_vis, 0.45f); // visible early during AGN core diffusion!
            em += (core_col * (rad_core * 0.58f * knots) + sheath_col * (rad_sheath * 0.26f * j_turb))
                  * (axial * asym * jet_vis);
        }
    }
    return {em, ext};
}

// ---------------------------------------------------------------------------
// Render One Seamless Frame (TRUE ASTRONOMICAL ORIENTATION: North UP, East LEFT!)
// ---------------------------------------------------------------------------
static void render_frame(int W, int H, float elev_deg, float azim_deg, double cam_dist_mas,
                         float sim_yr, float disk_vis, float maser_alpha, float grav_fx, float bulge_haze,
                         std::vector<float>& hdr, std::vector<float>& trans_buf,
                         std::vector<float>& bright, std::vector<float>& bloom1, std::vector<float>& tmp,
                         std::vector<float>& q_src, std::vector<float>& q_dst, std::vector<float>& q_tmp,
                         std::vector<uint8_t>& out_rgb) {
    double el = double(elev_deg) * (3.14159265358979323846 / 180.0);
    double az = double(azim_deg) * (3.14159265358979323846 / 180.0);
    Vec3d cam_pos_d(
        cam_dist_mas * std::cos(el) * std::sin(az),
        cam_dist_mas * std::sin(el),
        -cam_dist_mas * std::cos(el) * std::cos(az)
    );
    Vec3d target_d(0.0, 0.0, 0.0);
    Vec3d fwd_d = normalized(target_d - cam_pos_d);
    Vec3d world_up_d(0.0, 1.0, 0.0);
    // EXACT ASTRONOMICAL SKY ORIENTATION (North UP, East LEFT):
    Vec3d right_d = normalized(crossd(fwd_d, world_up_d));
    Vec3d up_d = normalized(crossd(right_d, fwd_d));

    Vec3 cam_pos(float(cam_pos_d.x), float(cam_pos_d.y), float(cam_pos_d.z));
    Vec3 target(0, 0, 0);
    Vec3 fwd(float(fwd_d.x), float(fwd_d.y), float(fwd_d.z));
    Vec3 right(float(right_d.x), float(right_d.y), float(right_d.z));
    Vec3 up(float(up_d.x), float(up_d.y), float(up_d.z));

    const double fov_tan_d = std::tan(0.5 * 33.0 * (3.14159265358979323846 / 180.0));
    const float fov_tan = float(fov_tan_d);
    const double aspect_d = double(W) / double(H);
    const float aspect = float(aspect_d);
    Vec3 jet_axis = sample_warp(3.8f).n;

    // 1. Volumetric Raymarch of Organic Warped Accretion Disk + Bipolar AGN Jet + Core Lensing Shimmer
    //    Use double-precision ray-sphere intersection so cam_dist_mas up to 70,000 mas has ZERO cancellation!
    const double R_BOUND_D = std::min(118.0, std::max(13.5, cam_dist_mas * 0.85));
    const double cam_r2_d = dotd(cam_pos_d, cam_pos_d);
    const double c_val_d = cam_r2_d - R_BOUND_D * R_BOUND_D;

    #pragma omp parallel for schedule(dynamic, 12)
    for (int y = 0; y < H; ++y) {
        double ndc_y = 1.0 - 2.0 * (double(y) + 0.5) / double(H);
        for (int x = 0; x < W; ++x) {
            double ndc_x = 2.0 * (double(x) + 0.5) / double(W) - 1.0;
            Vec3d ray_dir_d = normalized(fwd_d + right_d * (ndc_x * fov_tan_d * aspect_d) + up_d * (ndc_y * fov_tan_d));
            Vec3 ray_dir(float(ray_dir_d.x), float(ray_dir_d.y), float(ray_dir_d.z));

            Vec3 bg_dir = ray_dir;
            if (grav_fx > 0.01f && cam_dist_mas < 65.0) {
                Vec3 h_vec = cross(cam_pos, ray_dir);
                float b_mas = length(h_vec);
                if (b_mas > 0.06f && b_mas < 2.4f) {
                    float defl = 0.012f * grav_fx * (1.0f - smoothstep(0.6f, 2.4f, b_mas)) / (b_mas + 0.18f);
                    Vec3 b_hat = normalize(cross(ray_dir, h_vec));
                    bg_dir = normalize(ray_dir + b_hat * defl);
                }
            }

            double b_dot_d = dotd(cam_pos_d, ray_dir_d);
            double disc_d = b_dot_d * b_dot_d - c_val_d;

            Vec3 accum_em(0, 0, 0);
            float trans = 1.0f;
            if (disc_d > 0.0) {
                double sq_d = std::sqrt(disc_d);
                double t_start_d = std::max(0.05, -b_dot_d - sq_d);
                double t_end_d = -b_dot_d + sq_d;
                if (t_end_d > t_start_d) {
                    // Start ray right on the entry point of the R_BOUND sphere in double precision!
                    Vec3d entry_d = cam_pos_d + ray_dir_d * t_start_d;
                    Vec3 pos(float(entry_d.x), float(entry_d.y), float(entry_d.z));
                    float t_rel = 0.0f;
                    float t_span = float(t_end_d - t_start_d);
                    for (int step = 0; step < 88 && t_rel < t_span && trans > 0.015f; ++step) {
                        float r_p = length(pos);
                        float z_j = dot(pos, jet_axis);
                        float r_jperp = std::sqrt(std::max(0.0f, r_p * r_p - z_j * z_j));
                        float near_jet = 1.0f - smoothstep(0.45f + 0.11f * std::abs(z_j), 1.8f + 0.25f * std::abs(z_j), r_jperp);
                        float y_blend = smoothstep(0.65f, 2.1f, std::abs(pos.y)) * (1.0f - near_jet);
                        float ds = clampf(0.062f + 0.024f * r_p + 0.48f * y_blend * (1.0f + 0.05f * r_p), 0.062f, 4.2f);
                        if (r_p < 24.0f && near_jet > 0.25f) ds = std::min(ds, 0.15f + 0.014f * std::abs(z_j));

                        VolSample vs = sample_organic_warped_disk(pos, sim_yr, jet_axis, disk_vis, grav_fx);
                        if (vs.ext > 1e-5f || length2(vs.em) > 1e-8f) {
                            float tau = vs.ext * ds;
                            float st = std::exp(-tau);
                            float integ = (tau > 1e-4f) ? ((1.0f - st) / vs.ext) : ds;
                            accum_em += vs.em * (trans * integ);
                            trans *= st;
                        }
                        pos += ray_dir * ds;
                        t_rel += ds;
                    }
                }
            }

            // Deep, high-contrast warm nuclear core glow (deep velvety space around edges!)
            if (bulge_haze > 0.005f) {
                float r_scr2 = float(ndc_x * ndc_x * 0.85 + ndc_y * ndc_y);
                float core_glow = std::exp(-5.2f * r_scr2);
                float wide_glow = std::exp(-1.55f * r_scr2) * 0.14f;
                accum_em += Vec3(0.45f, 0.27f, 0.14f) * ((core_glow + wide_glow) * bulge_haze * 0.34f * trans);
            }

            accum_em += sample_dome(bg_dir) * trans;

            size_t pidx = size_t(y) * W + x;
            trans_buf[pidx] = trans;
            hdr[pidx * 3 + 0] = accum_em.x;
            hdr[pidx * 3 + 1] = accum_em.y;
            hdr[pidx * 3 + 2] = accum_em.z;
        }
    }

    // 2. Splat 7,800 Multi-Scale 3D Bulge & Nuclear Stars in DOUBLE PRECISION!
    //    Rushes smoothly outward at the EXACT physical zoom velocity from 3,300 pc down to 0.5 pc
    //    with subtle differential rotation around M106's spin axis — ZERO frozen stars!
    for (const auto& st : g_nuc_stars) {
        // Subtle differential rotation around Y (galaxy/nuclear spin axis)
        double ang = st.omega_rad_yr * double(sim_yr);
        double ca = std::cos(ang), sa = std::sin(ang);
        Vec3d p_rot(st.pos.x * ca - st.pos.z * sa, st.pos.y, st.pos.x * sa + st.pos.z * ca);

        float sx, sy;
        double dep;
        if (!project_point_d(p_rot, cam_pos_d, right_d, up_d, fwd_d, fov_tan_d, W, H, sx, sy, dep)) continue;
        if (sx < -10 || sx > W + 10 || sy < -10 || sy > H + 10) continue;

        // Smooth depth visibility window tied strictly to true cam_dist_mas so stars sweep seamlessly past!
        float near_fade = smoothstep(float(cam_dist_mas * 0.03), float(cam_dist_mas * 0.24), float(dep));
        float far_fade = 1.0f - smoothstep(float(cam_dist_mas * 2.8), float(cam_dist_mas * 7.5), float(dep));
        int csx = std::min(W - 1, std::max(0, int(sx)));
        int csy = std::min(H - 1, std::max(0, int(sy)));
        float tr = (dep > cam_dist_mas) ? trans_buf[size_t(csy) * W + csx] : 1.0f;
        float gain = near_fade * far_fade * tr;
        if (gain < 0.02f) continue;

        float prox = clampf(float(cam_dist_mas / (dep + 0.12 * cam_dist_mas)), 0.72f, 2.25f);
        float rad = clampf(st.rad_px * (0.72f + 0.28f * prox), 0.44f, 1.95f);
        splat_star_psf(hdr, W, H, sx, sy, st.col * gain, rad, false);
    }

    float bh_sx, bh_sy;
    double bh_dep_d;
    project_point_d(target_d, cam_pos_d, right_d, up_d, fwd_d, fov_tan_d, W, H, bh_sx, bh_sy, bh_dep_d);
    float px_per_mas = float((0.5 * double(H)) / (std::max(bh_dep_d, 0.05) * fov_tan_d));

    // 3. Subtle, Physically Tasteful Frame-Dragging & Gravitational-Torque Streamlines
    //    RIGHT AROUND THE CORE (r = 0.25 -> 4.2 mas):
    //    Ultra-delicate translucent twisted curves showing how the spinning SMBH twists space
    //    and exerts Bardeen-Petterson / gravitational torque onto the inner warped disk!
    //    (NOT a loud Tron grid — whisper-thin translucent physical flow curves!)
    if (grav_fx > 0.02f && px_per_mas > 8.0f) {
        WarpBasis wb_in = sample_warp(3.8f);
        const int N_ARMS = 8;
        const int N_SEG = 38;
        for (int a = 0; a < N_ARMS; ++a) {
            float phi_base = float(a) / float(N_ARMS) * 2.0f * PIF + sim_yr * 0.022f;
            for (int k = 0; k < N_SEG; ++k) {
                float u0 = float(k) / float(N_SEG);
                float u1 = float(k + 1) / float(N_SEG);
                float r0 = 0.22f + 3.75f * u0 * u0;
                float r1 = 0.22f + 3.75f * u1 * u1;
                // Logarithmic frame-dragging twist stronger near spinning BH, relaxing toward disk rim
                float twist0 = phi_base - 1.75f * std::log(r0 + 0.22f);
                float twist1 = phi_base - 1.75f * std::log(r1 + 0.22f);

                // Smoothly dip slightly below inner plane near core (gentle 3D gravity-well hint)
                // and rise smoothly into the exact Reid+ (2019) warped disk plane at r ~ 3.8 mas!
                float dip0 = -0.58f * std::exp(-r0 * 1.15f);
                float dip1 = -0.58f * std::exp(-r1 * 1.15f);

                Vec3 p0 = disk_to_world(r0, twist0) + wb_in.n * dip0;
                Vec3 p1 = disk_to_world(r1, twist1) + wb_in.n * dip1;

                float x0, y0, d0, x1, y1, d1;
                if (!project_point(p0, cam_pos, right, up, fwd, fov_tan, W, H, x0, y0, d0)) continue;
                if (!project_point(p1, cam_pos, right, up, fwd, fov_tan, W, H, x1, y1, d1)) continue;

                float env = smoothstep(0.0f, 0.14f, u0) * (1.0f - smoothstep(0.68f, 1.0f, u0));
                // Subtle cool sapphire-violet near core -> warm muted gold as it meets inner disk
                Vec3 col = lerp(Vec3(0.42f, 0.68f, 1.00f), Vec3(0.82f, 0.62f, 0.36f), u0);
                // Delicate travelling torque pulse moving outward from BH spin -> disk rim
                float pulse = 0.55f + 0.45f * std::sin(u0 * 9.0f - sim_yr * 0.11f);
                draw_hdr_segment(hdr, W, H, x0, y0, x1, y1, col, 0.095f * env * pulse * grav_fx, 1.0f);
            }
        }
        // Subtle 2 faint concentric gravitational-potential contour rings inside cavity (r = 1.15, 2.35 mas)
        const float pot_r[2] = {1.15f, 2.35f};
        for (int pi = 0; pi < 2; ++pi) {
            float rr = pot_r[pi];
            float dip = -0.58f * std::exp(-rr * 1.15f);
            const int SEG = 96;
            for (int k = 0; k < SEG; ++k) {
                float a0 = float(k) / float(SEG) * 2.0f * PIF;
                float a1 = float(k + 1) / float(SEG) * 2.0f * PIF;
                Vec3 p0 = disk_to_world(rr, a0) + wb_in.n * dip;
                Vec3 p1 = disk_to_world(rr, a1) + wb_in.n * dip;
                float x0, y0, d0, x1, y1, d1;
                if (!project_point(p0, cam_pos, right, up, fwd, fov_tan, W, H, x0, y0, d0)) continue;
                if (!project_point(p1, cam_pos, right, up, fwd, fov_tan, W, H, x1, y1, d1)) continue;
                Vec3 col = (pi == 0) ? Vec3(0.45f, 0.72f, 1.00f) : Vec3(0.55f, 0.64f, 0.88f);
                draw_hdr_segment(hdr, W, H, x0, y0, x1, y1, col, 0.048f * grav_fx, 1.0f);
            }
        }
    }

    // 4. 22 Fast-Orbiting Inner Nuclear Stars (S-star analogues whipping around the 3.98e7 M_sun SMBH!)
    //    Real 3D Keplerian ellipses with whisper-thin fading orbital wakes!
    if (grav_fx > 0.02f && px_per_mas > 5.0f) {
        for (size_t i = 0; i < g_inner_stars.size(); ++i) {
            const auto& st = g_inner_stars[i];
            Vec3 p_now = kepler_star_pos(st, sim_yr);
            float sx, sy, dep;
            if (!project_point(p_now, cam_pos, right, up, fwd, fov_tan, W, H, sx, sy, dep)) continue;
            if (sx < -20 || sx > W + 20 || sy < -20 || sy > H + 20) continue;

            // Tapered luminous orbital wake showing curved gravitational trajectory!
            const int TRAIL_N = 18;
            float wake_span_yr = std::min(st.period_yr * 0.24f, 42.0f);
            float prev_x = sx, prev_y = sy;
            for (int k = 1; k <= TRAIL_N; ++k) {
                float frac = float(k) / float(TRAIL_N);
                Vec3 p_prev = kepler_star_pos(st, sim_yr - wake_span_yr * frac);
                float px, py, pd;
                if (!project_point(p_prev, cam_pos, right, up, fwd, fov_tan, W, H, px, py, pd)) break;
                float fade = (1.0f - frac) * (1.0f - frac);
                draw_hdr_segment(hdr, W, H, prev_x, prev_y, px, py, st.color, 0.28f * fade * grav_fx, 1.0f);
                prev_x = px; prev_y = py;
            }
            // Crisp glowing star photosphere (brightest inner stars get tiny optical diffraction glint!)
            splat_star_psf(hdr, W, H, sx, sy, st.color * (st.brightness * grav_fx), st.rad_px, (i < 6));
        }
    }

    // 5. Whisper-Thin Dashed 0.14 pc (3.8 mas) & 0.29 pc (7.8 mas) Annulus Outlines
    //    + 367 Real Argon et al. (2007) Water Maser Clumps!
    if (maser_alpha > 0.02f && px_per_mas > 4.0f) {
        const float outline_r[2] = {3.8f, 7.8f};
        for (int ri = 0; ri < 2; ++ri) {
            const int SEG = 260;
            for (int k = 0; k < SEG; ++k) {
                if ((k % 4) == 3) continue;
                float phi = (float(k) / float(SEG)) * 2.0f * PIF;
                Vec3 p3 = disk_to_world(outline_r[ri], phi);
                float sx, sy, dep;
                if (!project_point(p3, cam_pos, right, up, fwd, fov_tan, W, H, sx, sy, dep)) continue;
                Vec3 col = (ri == 0) ? Vec3(0.16f, 0.34f, 0.42f) : Vec3(0.18f, 0.24f, 0.32f);
                splat_hdr_px(hdr, W, H, sx, sy, col, 0.18f * maser_alpha);
            }
        }

        for (size_t i = 0; i < g_spots.size(); ++i) {
            const auto& sp = g_spots[i];
            float phase = std::fmod(sim_yr * 0.11f + float(i) * 0.37f, 1.0f);
            float local_dphi = (phase - 0.5f) * 0.042f;
            float twinkle = 0.76f + 0.30f * std::sin(phase * PIF);
            Vec3 pos = sp.pos;
            if (sim_yr > 0.0f) {
                pos = sp.pos + (disk_to_world(sp.r_mas, sp.phi_rad + local_dphi) - disk_to_world(sp.r_mas, sp.phi_rad));
            }
            float sx, sy, dep;
            if (!project_point(pos, cam_pos, right, up, fwd, fov_tan, W, H, sx, sy, dep)) continue;
            if (sx < -12 || sx > W + 12 || sy < -12 || sy > H + 12) continue;

            // Ultra-delicate tapered centripetal-pull wisp on sparse systemic masers (+8.1 km/s/yr toward SMBH)
            if (sp.cls == 1 && (i % 30 == 0) && grav_fx > 0.2f) {
                Vec3 toward_bh = normalize(target - pos);
                float px0 = sx, py0 = sy;
                for (int ks = 1; ks <= 6; ++ks) {
                    float f = float(ks) / 6.0f;
                    Vec3 tip = pos + toward_bh * (0.34f * f);
                    float tx, ty, td;
                    if (!project_point(tip, cam_pos, right, up, fwd, fov_tan, W, H, tx, ty, td)) break;
                    float fade = (1.0f - f) * (1.0f - f);
                    draw_hdr_segment(hdr, W, H, px0, py0, tx, ty, Vec3(0.38f, 0.96f, 0.78f), 0.11f * fade * maser_alpha * grav_fx);
                    px0 = tx; py0 = ty;
                }
            }

            float rad_px = clampf(sp.size_mas * px_per_mas * 0.62f, 0.85f, 2.25f);
            float r_max = rad_px * 3.5f;
            int ri = int(std::ceil(r_max));
            int x0 = std::max(0, int(sx) - ri), x1 = std::min(W - 1, int(sx) + ri);
            int y0 = std::max(0, int(sy) - ri), y1 = std::min(H - 1, int(sy) + ri);

            float flux_s = clampf(0.45f + 0.30f * (std::log10(std::max(sp.flux, 0.01f)) + 2.0f), 0.35f, 1.25f);
            float cls_g = (sp.cls == 1) ? 0.16f : ((sp.cls == 0) ? 1.08f : 0.38f);
            float inten = maser_alpha * twinkle * flux_s * cls_g * 1.15f;
            float inv_c = 1.0f / (2.0f * (0.45f * rad_px) * (0.45f * rad_px));
            float inv_h = 1.0f / (2.0f * (1.45f * rad_px) * (1.45f * rad_px));

            for (int yy = y0; yy <= y1; ++yy) {
                float dy = float(yy) + 0.5f - sy;
                for (int xx = x0; xx <= x1; ++xx) {
                    float dx = float(xx) + 0.5f - sx;
                    float r2 = dx * dx + dy * dy;
                    if (r2 > r_max * r_max) continue;
                    float win = 1.0f - smoothstep(r_max * 0.55f, r_max, std::sqrt(r2));
                    float core = std::exp(-r2 * inv_c);
                    float halo = std::exp(-r2 * inv_h);
                    Vec3 c = (sp.color * (halo * 0.38f + core * 0.72f) + Vec3(0.7f, 0.8f, 0.9f) * (core * 0.22f)) * (win * inten);
                    size_t id = (size_t(yy) * W + xx) * 3;
                    hdr[id + 0] += c.x; hdr[id + 1] += c.y; hdr[id + 2] += c.z;
                }
            }
        }
    }

    // 6. TRUE-TO-SCALE SUB-PIXEL SMBH & LUMINOUS AGN JET-LAUNCH CORE:
    //    Tiny crisp white-gold accretion engine (~2.5 px core + soft inner X-ray/optical corona),
    //    keeping the actual 0.79 AU BH horizon strictly sub-pixel / true-to-scale!
    if (bh_sx > 4 && bh_sx < W - 4 && bh_sy > 4 && bh_sy < H - 4 && (disk_vis > 0.03f || bulge_haze > 0.05f)) {
        float core_vis = std::max(disk_vis, bulge_haze * 0.65f);
        int ri = 20;
        int x0 = std::max(0, int(bh_sx) - ri), x1 = std::min(W - 1, int(bh_sx) + ri);
        int y0 = std::max(0, int(bh_sy) - ri), y1 = std::min(H - 1, int(bh_sy) + ri);
        for (int yy = y0; yy <= y1; ++yy) {
            float dy = float(yy) + 0.5f - bh_sy;
            for (int xx = x0; xx <= x1; ++xx) {
                float dx = float(xx) + 0.5f - bh_sx;
                float r2 = dx * dx + dy * dy;
                float core = std::exp(-r2 / 3.2f);
                float corona = std::exp(-r2 / 26.0f);
                float halo = std::exp(-r2 / 115.0f);
                Vec3 c = (Vec3(2.40f, 2.05f, 1.55f) * core
                        + Vec3(0.95f, 0.72f, 0.52f) * (corona * 0.42f)
                        + Vec3(0.40f, 0.54f, 0.95f) * (halo * 0.14f)) * core_vis;
                size_t id = (size_t(yy) * W + xx) * 3;
                hdr[id + 0] += c.x; hdr[id + 1] += c.y; hdr[id + 2] += c.z;
            }
        }

        // Whisper-thin dashed reticle (subtle precision indicator, zero visual clutter)
        if (grav_fx > 0.05f && px_per_mas > 12.0f) {
            Vec3 rc(0.55f, 0.78f, 0.96f);
            float rad_ret = 11.5f;
            for (int k = 0; k < 48; ++k) {
                if ((k % 4) >= 2) continue;
                float a0 = float(k) / 48.0f * 2.0f * PIF;
                float a1 = float(k + 1) / 48.0f * 2.0f * PIF;
                draw_hdr_segment(hdr, W, H,
                                 bh_sx + rad_ret * std::cos(a0), bh_sy + rad_ret * std::sin(a0),
                                 bh_sx + rad_ret * std::cos(a1), bh_sy + rad_ret * std::sin(a1),
                                 rc, 0.28f * grav_fx, 1.0f);
            }
            float t0 = rad_ret + 3.0f, t1 = rad_ret + 8.0f;
            draw_hdr_segment(hdr, W, H, bh_sx - t1, bh_sy, bh_sx - t0, bh_sy, rc, 0.32f * grav_fx);
            draw_hdr_segment(hdr, W, H, bh_sx + t0, bh_sy, bh_sx + t1, bh_sy, rc, 0.32f * grav_fx);
            draw_hdr_segment(hdr, W, H, bh_sx, bh_sy - t1, bh_sx, bh_sy - t0, rc, 0.32f * grav_fx);
            draw_hdr_segment(hdr, W, H, bh_sx, bh_sy + t0, bh_sx, bh_sy + t1, rc, 0.32f * grav_fx);
        }
    }

    // 7. Two-Scale Optical PSF Bloom -> ACES Filmic Tone Mapping -> sRGB + Vignette
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; ++i) {
        float r = hdr[i * 3 + 0], g = hdr[i * 3 + 1], b = hdr[i * 3 + 2];
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float k = (lum > 0.62f) ? ((lum - 0.62f) / (lum + 1e-5f)) : 0.0f;
        bright[i * 3 + 0] = r * k; bright[i * 3 + 1] = g * k; bright[i * 3 + 2] = b * k;
    }
    blur_separable(bright, bloom1, tmp, W, H, 2.5f);

    int qW = W / 4, qH = H / 4;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < qH; ++y) {
        for (int x = 0; x < qW; ++x) {
            float r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 4; ++dy) {
                const float* row = &bloom1[(size_t(y * 4 + dy) * W + x * 4) * 3];
                for (int dx = 0; dx < 4; ++dx) {
                    r += row[dx * 3 + 0]; g += row[dx * 3 + 1]; b += row[dx * 3 + 2];
                }
            }
            size_t qi = (size_t(y) * qW + x) * 3;
            q_src[qi + 0] = r * (1.0f / 16.0f); q_src[qi + 1] = g * (1.0f / 16.0f); q_src[qi + 2] = b * (1.0f / 16.0f);
        }
    }
    blur_separable(q_src, q_dst, q_tmp, qW, qH, 3.6f);

    const float exposure = 1.24f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float vy = (float(y) / float(H) - 0.5f) * 2.0f;
        float qfy = clampf((float(y) + 0.5f) * 0.25f - 0.5f, 0.0f, float(qH - 1));
        int qy0 = int(qfy), qy1 = std::min(qy0 + 1, qH - 1);
        float wy = qfy - float(qy0);
        for (int x = 0; x < W; ++x) {
            float vx = (float(x) / float(W) - 0.5f) * 2.0f;
            float r2 = vx * vx * 0.80f + vy * vy;
            float vig = 1.0f - 0.20f * clampf(r2 * 0.55f, 0.0f, 1.0f);

            float qfx = clampf((float(x) + 0.5f) * 0.25f - 0.5f, 0.0f, float(qW - 1));
            int qx0 = int(qfx), qx1 = std::min(qx0 + 1, qW - 1);
            float wx = qfx - float(qx0);

            const float* p00 = &q_dst[(size_t(qy0) * qW + qx0) * 3];
            const float* p10 = &q_dst[(size_t(qy0) * qW + qx1) * 3];
            const float* p01 = &q_dst[(size_t(qy1) * qW + qx0) * 3];
            const float* p11 = &q_dst[(size_t(qy1) * qW + qx1) * 3];
            float w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
            float b2r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
            float b2g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
            float b2b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;

            size_t i = (size_t(y) * W + x) * 3;
            float r = (hdr[i + 0] + 0.26f * bloom1[i + 0] + 0.18f * b2r) * exposure * vig;
            float g = (hdr[i + 1] + 0.26f * bloom1[i + 1] + 0.18f * b2g) * exposure * vig;
            float b = (hdr[i + 2] + 0.26f * bloom1[i + 2] + 0.18f * b2b) * exposure * vig;

            float sr = linear_to_srgb(aces_tonemap(r));
            float sg = linear_to_srgb(aces_tonemap(g));
            float sb = linear_to_srgb(aces_tonemap(b));
            float dither = (hash3f(x, y, 29) - 0.5f) * (1.0f / 255.0f);
            out_rgb[i + 0] = uint8_t(clampf((sr + dither) * 255.0f, 0.0f, 255.0f));
            out_rgb[i + 1] = uint8_t(clampf((sg + dither) * 255.0f, 0.0f, 255.0f));
            out_rgb[i + 2] = uint8_t(clampf((sb + dither) * 255.0f, 0.0f, 255.0f));
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <spots.txt> <keyframes.txt> <out_raw_rgb.bin> [W] [H]\n";
        return 1;
    }
    std::string spots_path = argv[1];
    std::string keys_path = argv[2];
    std::string out_path = argv[3];
    int W = (argc >= 5) ? std::atoi(argv[4]) : 1280;
    int H = (argc >= 6) ? std::atoi(argv[5]) : 720;

    init_warp_lut();
    load_spots(spots_path);
    init_sky_dome();
    init_nuclear_stars_3d();
    init_inner_kepler_stars();

    // Keyframe: elev azim cam_dist_mas sim_yr disk_vis maser_alpha grav_fx bulge_haze
    struct Keyframe {
        float elev, azim;
        double dist;
        float sim_yr, disk_vis, maser_a, grav_fx, bulge_haze;
    };
    std::vector<Keyframe> keys;
    {
        std::ifstream kf(keys_path);
        if (!kf) { std::cerr << "Failed to open keyframes: " << keys_path << "\n"; return 1; }
        std::string line;
        while (std::getline(kf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            Keyframe k;
            if (ss >> k.elev >> k.azim >> k.dist >> k.sim_yr >> k.disk_vis >> k.maser_a >> k.grav_fx >> k.bulge_haze) {
                keys.push_back(k);
            }
        }
    }
    std::cerr << "Rendering " << keys.size() << " v3 seamless frames at " << W << "x" << H
              << " (" << omp_get_max_threads() << " OpenMP threads)...\n";

    std::vector<float> hdr(size_t(W) * H * 3);
    std::vector<float> trans_buf(size_t(W) * H);
    std::vector<float> bright(size_t(W) * H * 3);
    std::vector<float> bloom1(size_t(W) * H * 3);
    std::vector<float> tmp(size_t(W) * H * 3);
    int qW = W / 4, qH = H / 4;
    std::vector<float> q_src(size_t(qW) * qH * 3);
    std::vector<float> q_dst(size_t(qW) * qH * 3);
    std::vector<float> q_tmp(size_t(qW) * qH * 3);
    std::vector<uint8_t> rgb(size_t(W) * H * 3);

    FILE* fout = (out_path == "-") ? stdout : std::fopen(out_path.c_str(), "wb");
    if (!fout) { std::cerr << "Failed to open output: " << out_path << "\n"; return 1; }

    double t0 = omp_get_wtime();
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& k = keys[i];
        render_frame(W, H, k.elev, k.azim, k.dist, k.sim_yr, k.disk_vis, k.maser_a, k.grav_fx, k.bulge_haze,
                     hdr, trans_buf, bright, bloom1, tmp, q_src, q_dst, q_tmp, rgb);
        std::fwrite(rgb.data(), 1, rgb.size(), fout);
        if (out_path == "-") std::fflush(fout);
        if ((i + 1) % 30 == 0 || i + 1 == keys.size()) {
            double dt = omp_get_wtime() - t0;
            std::cerr << "  Rendered " << (i + 1) << "/" << keys.size()
                      << " (" << dt << " s, " << (dt / double(i + 1)) << " s/frame)\n";
        }
    }
    if (out_path != "-") std::fclose(fout);
    return 0;
}
