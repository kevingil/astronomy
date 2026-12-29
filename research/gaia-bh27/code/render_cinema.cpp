// Gaia BH27 Photorealistic Visible-Light HDR Optical Raytracer
// Compiles with: g++ -O3 -fopenmp -march=native -std=c++17 render_cinema.cpp -o render_cinema
// Driven 100% by verified 3D Thiele-Innes orbital elements from dataset.json (El-Badry 2026, arXiv:2612.05617v1)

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

static constexpr double PI = 3.14159265358979323846;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double DEG2RAD = PI / 180.0;
static constexpr double AU_KM = 149597870.7;
static constexpr double C_KM_S = 299792.458;
static constexpr double AU_LIGHT_MIN = (AU_KM / C_KM_S) / 60.0;
static constexpr double JD_J2000 = 2451545.0;
static constexpr double DAYS_PER_YR = 365.25;

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double a, double b, double c) : x(a), y(b), z(c) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
};

inline Vec3 operator*(double s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    double l = length(v);
    return l > 1e-12 ? v / l : Vec3(0, 0, 1);
}

struct RGBf {
    float r, g, b;
    RGBf() : r(0), g(0), b(0) {}
    RGBf(float a, float c, float d) : r(a), g(c), b(d) {}
    RGBf operator+(const RGBf& o) const { return {r + o.r, g + o.g, b + o.b}; }
    RGBf& operator+=(const RGBf& o) { r += o.r; g += o.g; b += o.b; return *this; }
    RGBf operator*(float s) const { return {r * s, g * s, b * s}; }
    RGBf operator*(const RGBf& o) const { return {r * o.r, g * o.g, b * o.b}; }
};

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline double smoothstep(double e0, double e1, double x) {
    double t = clampd((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Fast deterministic PRNG (xoshiro/splitmix)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double range(double a, double b) { return a + (b - a) * uniform(); }
};

// 3D value noise & FBM for procedural Milky Way dust/nebulosity
inline uint32_t hash3(int x, int y, int z) {
    uint32_t h = (uint32_t)(x * 374761393 + y * 668265263 + z * 2147483647);
    h = (h ^ (h >> 13)) * 1274126177U;
    return h ^ (h >> 16);
}
inline float val3(int x, int y, int z) {
    return (hash3(x, y, z) & 0xFFFFFFU) * (1.0f / 16777216.0f);
}
float noise3(double x, double y, double z) {
    int ix = (int)std::floor(x), iy = (int)std::floor(y), iz = (int)std::floor(z);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double uz = fz * fz * (3.0 - 2.0 * fz);
    auto lerp = [](double a, double b, double t) { return a + (b - a) * t; };
    double c00 = lerp(val3(ix, iy, iz), val3(ix + 1, iy, iz), ux);
    double c10 = lerp(val3(ix, iy + 1, iz), val3(ix + 1, iy + 1, iz), ux);
    double c01 = lerp(val3(ix, iy, iz + 1), val3(ix + 1, iy, iz + 1), ux);
    double c11 = lerp(val3(ix, iy + 1, iz + 1), val3(ix + 1, iy + 1, iz + 1), ux);
    return (float)lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz);
}
float fbm3(Vec3 p, int octaves = 5) {
    float sum = 0.0f, amp = 0.5f;
    double freq = 1.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * noise3(p.x * freq, p.y * freq, p.z * freq);
        freq *= 2.07;
        amp *= 0.5f;
    }
    return sum;
}

// Accurate Planckian blackbody RGB approximation (linear HDR) for stellar temperatures 2500K-30000K
RGBf blackbody_rgb(double T) {
    double t = clampd(T, 2200.0, 35000.0) / 100.0;
    double r, g, b;
    if (t <= 66.0) {
        r = 1.0;
        g = clampd(0.390081578769 * std::log(t) - 0.631841443788, 0.0, 1.0);
        if (t <= 19.0) b = 0.0;
        else b = clampd(0.543206789110 * std::log(t - 10.0) - 1.19625408914, 0.0, 1.0);
    } else {
        r = clampd(1.29293618606 * std::pow(t - 60.0, -0.1332047592), 0.0, 1.0);
        g = clampd(1.12989086090 * std::pow(t - 60.0, -0.0755148492), 0.0, 1.0);
        b = 1.0;
    }
    // Convert approx sRGB to linear light for proper HDR accumulation
    auto to_lin = [](double c) { return (float)std::pow(clampd(c, 0.0, 1.0), 2.2); };
    return {to_lin(r), to_lin(g), to_lin(b)};
}

struct OrbitElements {
    double P_days = 5945.0;
    double e = 0.130;
    double i_deg = 52.6;
    double Omega_deg = 201.9;
    double omega_wd_deg = 237.6;
    double Tp_jd = 2457104.0;
    double a1_au = 12.30;
    double q = 1.10 / 8.88;
    // Precomputed Thiele-Innes in AU
    double A = 0, B = 0, F = 0, G = 0, C = 0, H = 0;

    void init() {
        double w = omega_wd_deg * DEG2RAD;
        double O = Omega_deg * DEG2RAD;
        double inc = i_deg * DEG2RAD;
        A = a1_au * ( std::cos(w) * std::cos(O) - std::sin(w) * std::sin(O) * std::cos(inc));
        B = a1_au * ( std::cos(w) * std::sin(O) + std::sin(w) * std::cos(O) * std::cos(inc));
        F = a1_au * (-std::sin(w) * std::cos(O) - std::cos(w) * std::sin(O) * std::cos(inc));
        G = a1_au * (-std::sin(w) * std::sin(O) + std::cos(w) * std::cos(O) * std::cos(inc));
        C = a1_au * std::sin(w) * std::sin(inc);
        H = a1_au * std::cos(w) * std::sin(inc);
    }

    double solve_kepler(double M) const {
        double E = M;
        for (int k = 0; k < 25; ++k) {
            E -= (E - e * std::sin(E) - M) / (1.0 - e * std::cos(E));
        }
        return E;
    }

    void state_at_year(double year, Vec3& wd_pos, Vec3& bh_pos, double& romer_min, double& phase) const {
        double jd = JD_J2000 + (year - 2000.0) * DAYS_PER_YR;
        double M = TWO_PI * (jd - Tp_jd) / P_days;
        double E = solve_kepler(M);
        double X = std::cos(E) - e;
        double Y = std::sqrt(1.0 - e * e) * std::sin(E);
        // x = East, y = North, z = away from Earth
        wd_pos = {B * X + G * Y, A * X + F * Y, C * X + H * Y};
        bh_pos = wd_pos * (-q);
        romer_min = wd_pos.z * AU_LIGHT_MIN;
        double ph = std::fmod((jd - Tp_jd) / P_days, 1.0);
        if (ph < 0.0) ph += 1.0;
        phase = ph;
    }
};

// High-resolution equirectangular HDR skybox (Milky Way nebula + 28,000 stars)
struct Skybox {
    int W = 4096;
    int H = 2048;
    std::vector<RGBf> pixels;

    void build() {
        pixels.assign((size_t)W * H, RGBf(0, 0, 0));

        // Tilted Galactic coordinate basis (Hercules Milky Way band crossing diagonally)
        Vec3 g_z = normalize(Vec3(0.46, 0.78, 0.42));
        Vec3 g_x = normalize(cross(Vec3(0, 0, 1), g_z));
        Vec3 g_y = cross(g_z, g_x);

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < H; ++j) {
            double theta = (j + 0.5) / H * PI; // 0 (north) to pi (south)
            double sinT = std::sin(theta);
            double cosT = std::cos(theta);
            for (int i = 0; i < W; ++i) {
                double phi = (i + 0.5) / W * TWO_PI - PI;
                Vec3 d(sinT * std::cos(phi), cosT, sinT * std::sin(phi));

                // Galactic latitude & longitude proxies
                double glat = dot(d, g_z);
                double glon = std::atan2(dot(d, g_y), dot(d, g_x));
                double band = std::exp(-std::abs(glat) * 4.2);
                double wide_band = std::exp(-glat * glat * 5.0);

                // Multi-scale dusty filaments and dark rift lanes
                float f1 = fbm3(d * 3.2 + Vec3(1.7, -2.3, 0.8), 5);
                float f2 = fbm3(d * 7.8 + Vec3(-4.1, 3.5, 2.2), 5);
                float rift = fbm3(d * 5.5 + Vec3(0.3, 1.1, -3.7), 4);

                // Dark dust absorption lane running through core of Galactic plane
                float dust_mask = clampf((rift - 0.36f) * 3.0f, 0.0f, 1.0f);
                float core_cloud = (float)band * (0.28f + 0.72f * f1) * (1.0f - 0.68f * dust_mask * (float)std::exp(-glat * glat * 28.0));

                // Warm Galactic bulge glow toward one side + cool indigo outer disk
                float bulge = (float)(0.5 + 0.5 * std::cos(glon - 1.1));
                float cirrus = (float)wide_band * std::max(0.0f, f2 - 0.38f) * 1.4f;

                // Deep cosmic base (subtle observatory blue-black, never flat #000000)
                RGBf bg(0.0038f, 0.0056f, 0.0108f);
                // Rich Hercules Milky Way dusty star-cloud band with dark absorption rifts
                RGBf mw_warm(0.095f, 0.076f, 0.064f);
                RGBf mw_cool(0.036f, 0.058f, 0.105f);
                RGBf mw = mw_warm * (core_cloud * (0.65f + 0.85f * bulge))
                        + mw_cool * (core_cloud * 0.72f + cirrus * 0.55f);

                // Subtle warm-rose & teal emission dust wisps along dense Milky Way plane
                float h2 = std::max(0.0f, f2 * f1 - 0.30f) * (float)band * 2.1f;
                RGBf rose(0.088f * h2, 0.026f * h2, 0.044f * h2);

                pixels[(size_t)j * W + i] = bg + mw + rose;
            }
        }

        // Splat 34,000 crisp photographic Planck-blackbody stars into HDR skybox
        Rng rng(261205617ULL);
        auto splat_star = [&](Vec3 dir, double T, float flux, float sigma_px) {
            dir = normalize(dir);
            double theta = std::acos(clampd(dir.y, -1.0, 1.0));
            double phi = std::atan2(dir.z, dir.x);
            double u = (phi + PI) / TWO_PI * W - 0.5;
            double v = theta / PI * H - 0.5;
            double cos_lat = std::max(0.15, std::sin(theta));
            float sx = (float)(sigma_px / cos_lat);
            float sy = sigma_px;
            int rx = std::min(10, (int)std::ceil(sx * 3.6f));
            int ry = std::min(10, (int)std::ceil(sy * 3.6f));
            int ic = (int)std::round(u);
            int jc = (int)std::round(v);
            RGBf col = blackbody_rgb(T) * flux;

            for (int dj = -ry; dj <= ry; ++dj) {
                int j = jc + dj;
                if (j < 0 || j >= H) continue;
                float dy = (float)(j - v) / sy;
                for (int di = -rx; di <= rx; ++di) {
                    int i = (ic + di) % W;
                    if (i < 0) i += W;
                    float dx = (float)(ic + di - u) / sx;
                    float r2 = dx * dx + dy * dy;
                    // Razor-sharp optical core + tiny photographic Moffat halo
                    float w = std::exp(-0.5f * r2) * 0.90f + 0.10f / std::pow(1.0f + 0.55f * r2, 2.8f);
                    pixels[(size_t)j * W + i] += col * w;
                }
            }
        };

        // Main all-sky Milky Way catalog (30,000 crisp pinpoint stars)
        for (int k = 0; k < 30000; ++k) {
            Vec3 d;
            if (rng.uniform() < 0.66) {
                double glon = rng.range(-PI, PI);
                double glat = (rng.uniform() + rng.uniform() + rng.uniform() - 1.5) * 0.22;
                double cl = std::cos(glat);
                d = g_x * (cl * std::cos(glon)) + g_y * (cl * std::sin(glon)) + g_z * std::sin(glat);
            } else {
                double z = rng.range(-1.0, 1.0);
                double a = rng.range(0.0, TWO_PI);
                double r = std::sqrt(std::max(0.0, 1.0 - z * z));
                d = {r * std::cos(a), z, r * std::sin(a)};
            }
            double u = rng.uniform();
            float flux = (float)(0.042 * std::pow(1.0 - 0.9965 * u, -1.12));
            flux = std::min(flux, 4.8f);
            double tu = rng.uniform();
            double T;
            if (tu < 0.22) T = rng.range(3100.0, 4200.0);
            else if (tu < 0.60) T = rng.range(4300.0, 6200.0);
            else if (tu < 0.88) T = rng.range(6200.0, 9500.0);
            else T = rng.range(9500.0, 22000.0);
            // Tight photographic star PSFs (pinpoint, not bloated!)
            float sig = flux > 1.8f ? 0.78f : (flux > 0.45f ? 0.56f : 0.44f);
            splat_star(d, T, flux, sig);
        }

        // Rich background star field behind the viewing & 3D sweep cone so stars constantly
        // stream behind the BH lensing bubble and form dramatic tangential Einstein arcs!
        for (int k = 0; k < 4200; ++k) {
            double az = rng.range(-1.15, 1.15);
            double el = rng.range(-0.85, 0.85);
            Vec3 d = normalize(Vec3(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el)));
            double u = rng.uniform();
            float flux = (float)(0.075 * std::pow(1.0 - 0.992 * u, -1.08));
            flux = std::min(flux, 3.8f);
            double T = rng.uniform() < 0.35 ? rng.range(3400.0, 5200.0) : rng.range(5400.0, 14500.0);
            float sig = flux > 1.4f ? 0.72f : 0.48f;
            splat_star(d, T, flux, sig);
        }
    }

    inline RGBf sample(const Vec3& dir) const {
        double theta = std::acos(clampd(dir.y, -1.0, 1.0));
        double phi = std::atan2(dir.z, dir.x);
        double u = (phi + PI) / TWO_PI * W - 0.5;
        double v = theta / PI * H - 0.5;
        int i0 = (int)std::floor(u);
        int j0 = (int)std::floor(v);
        float fx = (float)(u - i0);
        float fy = (float)(v - j0);
        int i1 = (i0 + 1) % W;
        i0 = ((i0 % W) + W) % W;
        if (i1 < 0) i1 += W;
        j0 = std::max(0, std::min(H - 1, j0));
        int j1 = std::max(0, std::min(H - 1, j0 + 1));

        const RGBf& c00 = pixels[(size_t)j0 * W + i0];
        const RGBf& c10 = pixels[(size_t)j0 * W + i1];
        const RGBf& c01 = pixels[(size_t)j1 * W + i0];
        const RGBf& c11 = pixels[(size_t)j1 * W + i1];
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w10 = fx * (1.0f - fy);
        float w01 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        return {
            c00.r * w00 + c10.r * w10 + c01.r * w01 + c11.r * w11,
            c00.g * w00 + c10.g * w10 + c01.g * w01 + c11.g * w11,
            c00.b * w00 + c10.b * w10 + c01.b * w01 + c11.b * w11
        };
    }
};

struct Camera {
    Vec3 pos;
    Vec3 forward, right, up;
    double fov_y_rad;
    double tan_half_y;
    double aspect;

    void setup(Vec3 cam_pos, Vec3 target, Vec3 world_up, double fov_deg, int W, int H) {
        pos = cam_pos;
        forward = normalize(target - cam_pos);
        // Right = forward x world_up -> for cam at (0,0,-D) looking +z with up +y,
        // right = (-1, 0, 0), so +x (East) appears on the LEFT!
        right = normalize(cross(forward, world_up));
        up = cross(right, forward);
        fov_y_rad = fov_deg * DEG2RAD;
        tan_half_y = std::tan(0.5 * fov_y_rad);
        aspect = (double)W / (double)H;
    }

    inline Vec3 ray_dir(double px, double py, int W, int H) const {
        double ndc_x = (2.0 * px / W - 1.0) * aspect * tan_half_y;
        double ndc_y = (1.0 - 2.0 * py / H) * tan_half_y;
        return normalize(forward + right * ndc_x + up * ndc_y);
    }

    inline bool project(const Vec3& p, int W, int H, double& sx, double& sy, double& depth) const {
        Vec3 rel = p - pos;
        depth = dot(rel, forward);
        if (depth <= 0.1) return false;
        double x = dot(rel, right) / (depth * aspect * tan_half_y);
        double y = dot(rel, up) / (depth * tan_half_y);
        sx = (x + 1.0) * 0.5 * W;
        sy = (1.0 - y) * 0.5 * H;
        return true;
    }
};

// Separable Gaussian blur on linear HDR buffer for multi-scale optical PSF bloom
void gaussian_blur(const std::vector<RGBf>& src, std::vector<RGBf>& dst, std::vector<RGBf>& tmp, int W, int H, float sigma) {
    int radius = std::max(1, (int)std::ceil(sigma * 3.0f));
    std::vector<float> kern(2 * radius + 1);
    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        float w = std::exp(-0.5f * (k * k) / (sigma * sigma));
        kern[k + radius] = w;
        sum += w;
    }
    for (float& w : kern) w /= sum;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGBf acc;
            for (int k = -radius; k <= radius; ++k) {
                int sx = std::max(0, std::min(W - 1, x + k));
                acc += src[(size_t)y * W + sx] * kern[k + radius];
            }
            tmp[(size_t)y * W + x] = acc;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGBf acc;
            for (int k = -radius; k <= radius; ++k) {
                int sy = std::max(0, std::min(H - 1, y + k));
                acc += tmp[(size_t)sy * W + x] * kern[k + radius];
            }
            dst[(size_t)y * W + x] = acc;
        }
    }
}

// Draw anti-aliased HDR line segment (additive) with depth check against BH shadow
void draw_aa_segment(std::vector<RGBf>& img, int W, int H,
                     double x0, double y0, double x1, double y1,
                     const RGBf& col, double width_px,
                     double bh_sx, double bh_sy, double bh_rad_px, bool behind_bh) {
    double minx = std::min(x0, x1) - width_px - 2.0;
    double maxx = std::max(x0, x1) + width_px + 2.0;
    double miny = std::min(y0, y1) - width_px - 2.0;
    double maxy = std::max(y0, y1) + width_px + 2.0;
    int ix0 = std::max(0, (int)std::floor(minx));
    int ix1 = std::min(W - 1, (int)std::ceil(maxx));
    int iy0 = std::max(0, (int)std::floor(miny));
    int iy1 = std::min(H - 1, (int)std::ceil(maxy));
    double dx = x1 - x0, dy = y1 - y0;
    double len2 = dx * dx + dy * dy;
    if (len2 < 1e-8) return;

    double inv_sig2 = 1.0 / (width_px * width_px);
    for (int y = iy0; y <= iy1; ++y) {
        for (int x = ix0; x <= ix1; ++x) {
            if (behind_bh) {
                double bx = (x + 0.5) - bh_sx;
                double by = (y + 0.5) - bh_sy;
                if (bx * bx + by * by < bh_rad_px * bh_rad_px) continue;
            }
            double px = (x + 0.5) - x0;
            double py = (y + 0.5) - y0;
            double t = clampd((px * dx + py * dy) / len2, 0.0, 1.0);
            double cx = px - t * dx;
            double cy = py - t * dy;
            double d2 = cx * cx + cy * cy;
            if (d2 > 9.0 * width_px * width_px) continue;
            float w = (float)std::exp(-0.5 * d2 * inv_sig2);
            img[(size_t)y * W + x] += col * w;
        }
    }
}

// ACES Filmic Tone Mapping
inline float aces_curve(float x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float linear_to_srgb(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

void write_ppm(const std::string& path, const std::vector<uint8_t>& rgb, int W, int H) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
}

// Render one frame into 8-bit RGB buffer
void render_frame(
    int frame_idx, int total_frames, double year,
    const OrbitElements& el, const Skybox& sky,
    int W, int H,
    std::vector<RGBf>& hdr, std::vector<RGBf>& bright,
    std::vector<RGBf>& b1, std::vector<RGBf>& b2, std::vector<RGBf>& b3,
    std::vector<RGBf>& tmp, std::vector<uint8_t>& out_rgb
) {
    Vec3 wd_pos, bh_pos;
    double romer_min = 0.0, phase = 0.0;
    el.state_at_year(year, wd_pos, bh_pos, romer_min, phase);

    // Smooth cinematic camera choreography:
    // Start near Earth's real sky-plane view (0..0.22), then glide smoothly into a dramatic 3D perspective!
    double u = total_frames > 1 ? (double)frame_idx / (double)(total_frames - 1) : 0.62;
    double glide = smoothstep(0.10, 0.88, u);
    // Subtle secondary breathing drift throughout
    double az = -0.04 + 0.78 * glide + 0.06 * std::sin(u * PI);     // up to ~45 deg azimuth sweep
    double elev = 0.03 + 0.56 * glide;                              // up to ~32 deg elevation tilt
    double dist = 48.0 - 7.5 * glide - 2.0 * std::sin(u * PI);     // gentle cinematic push-in (48 -> 40.5 AU)

    // Camera orbits around barycenter (starts on -z axis looking +z = Earth's true sky view!)
    Vec3 cam_dir = normalize(Vec3(
        -std::sin(az) * std::cos(elev),
        -std::sin(elev),
        -std::cos(az) * std::cos(elev)
    ));
    Vec3 cam_pos = cam_dir * dist;
    // Gently frame the barycenter slightly right-of-center? Keep balanced centered hero framing!
    Vec3 target = Vec3(0.0, 0.0, 0.0) + wd_pos * 0.06;

    Camera cam;
    cam.setup(cam_pos, target, Vec3(0.0, 1.0, 0.0), 42.0, W, H);

    // Visual radii (artist-magnified for clear visibility at 13.8 AU scale; labeled in micro-caption)
    const double R_wd = 0.44;          // AU — jewel-like limb-darkened magnetic WD
    const double b_shadow = 0.72;      // AU — black hole photon-sphere shadow radius
    const double R_lens_outer = 6.2;   // AU — compact, eerie localized gravitational lensing bubble

    // WD rotational phase (visual gentle shimmer representing the 21.6929-min spin)
    double wd_spin_angle = u * 16.0 * TWO_PI;
    // Dipole magnetic axis tilted ~62 deg (Section 4.1.3 of arXiv:2612.05617v1)
    Vec3 dip_axis = normalize(Vec3(
        std::sin(62.0 * DEG2RAD) * std::cos(wd_spin_angle),
        std::cos(62.0 * DEG2RAD),
        std::sin(62.0 * DEG2RAD) * std::sin(wd_spin_angle)
    ));

    // Project key 3D points for screen-space optical effects & subtle reticles
    double wd_sx = 0, wd_sy = 0, wd_depth = 1e9;
    bool wd_vis = cam.project(wd_pos, W, H, wd_sx, wd_sy, wd_depth);
    double bh_sx = 0, bh_sy = 0, bh_depth = 1e9;
    bool bh_vis = cam.project(bh_pos, W, H, bh_sx, bh_sy, bh_depth);
    double bh_rad_px = bh_vis ? (b_shadow / (bh_depth * cam.tan_half_y)) * (0.5 * H) : 0.0;

    // Direction from BH to WD for asymmetric relativistic photon-ring glint
    Vec3 bh_to_wd_hat = normalize(wd_pos - bh_pos);

    // Subtle rotational modulation (~6% visual shimmer reflecting the real 2% optical pulse)
    double wd_shimmer = 1.0 + 0.06 * std::sin(wd_spin_angle) + 0.025 * std::cos(2.0 * wd_spin_angle);

    // 1. Primary raytracing pass (2x2 supersampled in active BH/WD regions for razor-sharp edges!)
    #pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double d_bh_px = std::hypot((x + 0.5) - bh_sx, (y + 0.5) - bh_sy);
            double d_wd_px = std::hypot((x + 0.5) - wd_sx, (y + 0.5) - wd_sy);
            int ss = (d_bh_px < bh_rad_px * 3.6 + 10.0 || d_wd_px < 26.0) ? 2 : 1;

            RGBf acc(0, 0, 0);
            float inv_n = 1.0f / (float)(ss * ss);

            for (int sy = 0; sy < ss; ++sy) {
                for (int sx = 0; sx < ss; ++sx) {
                    double px = x + (sx + 0.5) / ss;
                    double py = y + (sy + 0.5) / ss;
                    Vec3 D = cam.ray_dir(px, py, W, H);

                    // Ray-sphere intersection with White Dwarf (before lensing)
                    Vec3 oc_wd = cam.pos - wd_pos;
                    double b_wd = dot(oc_wd, D);
                    double c_wd = dot(oc_wd, oc_wd) - R_wd * R_wd;
                    double disc_wd = b_wd * b_wd - c_wd;
                    double t_wd_hit = 1e18;
                    if (disc_wd > 0.0) {
                        double t0 = -b_wd - std::sqrt(disc_wd);
                        if (t0 > 0.1) t_wd_hit = t0;
                    }

                    // Closest approach to Black Hole
                    double t_bh = dot(bh_pos - cam.pos, D);
                    Vec3 closest_bh = cam.pos + D * t_bh;
                    Vec3 v_bh = closest_bh - bh_pos;
                    double b_imp = length(v_bh);

                    // If WD is directly hit AND physically in front of the BH
                    if (t_wd_hit < 1e17 && (t_wd_hit < t_bh || b_imp > b_shadow)) {
                        Vec3 hit_p = cam.pos + D * t_wd_hit;
                        Vec3 N = normalize(hit_p - wd_pos);
                        double mu = std::max(0.0, dot(N, D * -1.0));
                        double limb = 0.34 + 0.66 * std::pow(mu, 0.72);
                        double dip_cos = dot(N, dip_axis);
                        double spot = 1.0 + 0.16 * std::exp(-4.5 * (1.0 - dip_cos))
                                          - 0.09 * std::exp(-3.5 * (1.0 + dip_cos));
                        float f_gran = 0.96f + 0.08f * fbm3(N * 5.0 + Vec3(wd_spin_angle * 0.1, 0, 0), 3);

                        RGBf core_col(0.76f, 0.90f, 1.15f);
                        RGBf rim_col(0.32f, 0.62f, 1.10f);
                        float mix_mu = (float)std::pow(mu, 0.55);
                        RGBf surf_col = rim_col * (1.0f - mix_mu) + core_col * mix_mu;
                        float rad = (float)(8.5 * limb * spot * f_gran * wd_shimmer);
                        acc += surf_col * (rad * inv_n);
                        continue;
                    }

                    // Localized Schwarzschild gravitational lensing bubble around the 8.88 M☉ Black Hole
                    Vec3 D_final = D;
                    RGBf extra_light(0, 0, 0);
                    bool absorbed = false;

                    if (t_bh > 0.1 && b_imp < R_lens_outer) {
                        if (b_imp < b_shadow) {
                            absorbed = true;
                        } else {
                            Vec3 v_hat = v_bh / b_imp;
                            double u_r = b_shadow / b_imp; // (0, 1]
                            // Realistic Einstein ring sits tightly at ~2.1x shadow radius,
                            // leaving outer field stars crisp and undistorted!
                            double alpha = (0.14 * u_r) * (1.0 + 1.35 * std::pow(u_r, 2.2) + 4.8 * std::pow(u_r, 7.5));
                            double taper = 1.0 - smoothstep(R_lens_outer * 0.55, R_lens_outer, b_imp);
                            alpha *= taper;

                            D_final = normalize(D * std::cos(alpha) - v_hat * std::sin(alpha));

                            // Check if lensed ray bends onto the White Dwarf (real secondary Einstein image!)
                            Vec3 p_def = closest_bh;
                            Vec3 oc_w2 = p_def - wd_pos;
                            double bw2 = dot(oc_w2, D_final);
                            double cw2 = dot(oc_w2, oc_w2) - (R_wd * 1.8) * (R_wd * 1.8);
                            double dw2 = bw2 * bw2 - cw2;
                            if (dw2 > 0.0 && -bw2 > 0.0) {
                                double f_arc = std::sqrt(dw2) / (R_wd * 1.8);
                                extra_light += RGBf(0.65f, 0.85f, 1.25f) * (float)(2.6 * f_arc * std::pow(u_r, 1.4));
                            }

                            // Subtle razor-thin relativistic photon-ring glint right on the shadow rim
                            double dr = (b_imp - b_shadow) / b_shadow;
                            if (dr < 0.30) {
                                float ring_env = (float)std::exp(-dr * 34.0);
                                float halo_env = (float)std::exp(-dr * 10.0);
                                float toward_wd = (float)(0.52 + 0.48 * clampd(dot(v_hat, bh_to_wd_hat), -1.0, 1.0));
                                extra_light += RGBf(0.48f, 0.68f, 1.05f) * (ring_env * 0.36f * toward_wd);
                                extra_light += RGBf(0.88f, 0.64f, 0.34f) * (halo_env * 0.075f);
                            }
                        }
                    }

                    if (absorbed) continue;

                    RGBf sky_col = sky.sample(D_final);

                    // Gravitational magnification right around Einstein ring
                    if (t_bh > 0.1 && b_imp > b_shadow && b_imp < b_shadow * 3.2) {
                        double u_r = b_shadow / b_imp;
                        float mag = 1.0f + 0.45f * (float)std::pow(u_r, 2.5);
                        sky_col = sky_col * mag;
                    }

                    // Soft volumetric sapphire-cyan magnetic corona immediately around the WD
                    if (t_wd_hit > 1e17) {
                        double t_wd_c = dot(wd_pos - cam.pos, D);
                        if (t_wd_c > 0.1 && (t_wd_c < t_bh || b_imp > b_shadow)) {
                            double d_wd_ray = length((cam.pos + D * t_wd_c) - wd_pos);
                            if (d_wd_ray < R_wd * 8.5) {
                                double r_norm = std::max(0.0, (d_wd_ray - R_wd) / R_wd);
                                float corona = (float)(0.42 * std::exp(-r_norm * 1.75) + 0.06 * std::exp(-r_norm * 0.48));
                                extra_light += RGBf(0.32f, 0.65f, 1.18f) * (corona * (float)wd_shimmer);
                            }
                        }
                    }

                    acc += (sky_col + extra_light) * inv_n;
                }
            }
            hdr[(size_t)y * W + x] = acc;
        }
    }

    // 2. Subtle 3D orbital hairlines + tapered glowing WD wake + whisper-thin BH reticle
    const int N_ORB = 320;
    std::vector<double> o_sx(N_ORB + 1), o_sy(N_ORB + 1), o_dep(N_ORB + 1);
    std::vector<bool> o_ok(N_ORB + 1, false);
    double P_yr = el.P_days / DAYS_PER_YR;
    for (int k = 0; k <= N_ORB; ++k) {
        double frac = (double)k / (double)N_ORB;
        double yr_k = year - (1.0 - frac) * P_yr;
        Vec3 wp, bp;
        double rm, ph;
        el.state_at_year(yr_k, wp, bp, rm, ph);
        o_ok[k] = cam.project(wp, W, H, o_sx[k], o_sy[k], o_dep[k]);
    }
    for (int k = 0; k < N_ORB; ++k) {
        if (!o_ok[k] || !o_ok[k + 1]) continue;
        double frac = (k + 0.5) / (double)N_ORB;
        bool behind_bh = (0.5 * (o_dep[k] + o_dep[k + 1]) > bh_depth);

        double wake = smoothstep(0.35, 1.0, frac);
        double bright_tip = std::pow(wake, 2.4);
        float intensity = (float)(0.055 + 0.48 * bright_tip);
        double width = 0.72 + 1.05 * bright_tip;
        RGBf trail_col = RGBf(0.28f, 0.66f, 1.15f) * intensity
                       + RGBf(0.55f, 0.85f, 1.10f) * (float)(0.45 * std::pow(wake, 6.0));
        draw_aa_segment(hdr, W, H, o_sx[k], o_sy[k], o_sx[k + 1], o_sy[k + 1],
                        trail_col, width, bh_sx, bh_sy, bh_rad_px * 1.02, behind_bh);
    }

    // 2b. Invisible Black Hole counter-orbit faint dashed hairline (a2 = 1.524 AU)
    const int N_BH = 96;
    std::vector<double> b_sx(N_BH + 1), b_sy(N_BH + 1), b_dep(N_BH + 1);
    std::vector<bool> b_ok(N_BH + 1, false);
    for (int k = 0; k <= N_BH; ++k) {
        double yr_k = year - (1.0 - (double)k / N_BH) * P_yr;
        Vec3 wp, bp;
        double rm, ph;
        el.state_at_year(yr_k, wp, bp, rm, ph);
        b_ok[k] = cam.project(bp, W, H, b_sx[k], b_sy[k], b_dep[k]);
    }
    for (int k = 0; k < N_BH; ++k) {
        if ((k % 3) == 2) continue;
        if (!b_ok[k] || !b_ok[k + 1]) continue;
        bool behind_bh = (0.5 * (b_dep[k] + b_dep[k + 1]) > bh_depth);
        draw_aa_segment(hdr, W, H, b_sx[k], b_sy[k], b_sx[k + 1], b_sy[k + 1],
                        RGBf(0.85f, 0.55f, 0.22f) * 0.14f, 0.68,
                        bh_sx, bh_sy, bh_rad_px * 1.02, behind_bh);
    }

    // 2c. Whisper-thin dashed circular reticle around the invisible BH lensing bubble
    if (bh_vis && bh_rad_px > 4.0) {
        double ret_r = bh_rad_px * 1.72;
        const int N_RET = 72;
        RGBf ret_col = RGBf(0.95f, 0.66f, 0.30f) * 0.17f;
        for (int k = 0; k < N_RET; ++k) {
            if ((k % 3) == 2) continue;
            double a0 = (double)k / N_RET * TWO_PI;
            double a1 = (double)(k + 1) / N_RET * TWO_PI;
            draw_aa_segment(hdr, W, H,
                            bh_sx + ret_r * std::cos(a0), bh_sy + ret_r * std::sin(a0),
                            bh_sx + ret_r * std::cos(a1), bh_sy + ret_r * std::sin(a1),
                            ret_col, 0.65, 0, 0, 0, false);
        }
        for (int t = 0; t < 4; ++t) {
            double ang = t * 0.5 * PI;
            double r0 = ret_r + 2.5, r1 = ret_r + 7.5;
            draw_aa_segment(hdr, W, H,
                            bh_sx + r0 * std::cos(ang), bh_sy + r0 * std::sin(ang),
                            bh_sx + r1 * std::cos(ang), bh_sy + r1 * std::sin(ang),
                            RGBf(0.95f, 0.66f, 0.30f) * 0.24f, 0.70, 0, 0, 0, false);
        }
    }

    // 2d. Subtle tiny barycenter crosshair at (0, 0, 0)
    double bc_sx = 0, bc_sy = 0, bc_dep = 0;
    if (cam.project(Vec3(0, 0, 0), W, H, bc_sx, bc_sy, bc_dep)) {
        RGBf bc_col = RGBf(0.75f, 0.85f, 1.0f) * 0.22f;
        draw_aa_segment(hdr, W, H, bc_sx - 5.0, bc_sy, bc_sx + 5.0, bc_sy, bc_col, 0.65, 0, 0, 0, false);
        draw_aa_segment(hdr, W, H, bc_sx, bc_sy - 5.0, bc_sx, bc_sy + 5.0, bc_col, 0.65, 0, 0, 0, false);
    }

    // 3. Crisp 4-point optical telescope diffraction spikes on the dazzling White Dwarf
    if (wd_vis && (wd_depth < bh_depth || std::hypot(wd_sx - bh_sx, wd_sy - bh_sy) > bh_rad_px)) {
        const double spike_len = 88.0 * wd_shimmer;
        const double angles[2] = {PI * 0.25, PI * 0.75};
        int minx = std::max(0, (int)std::floor(wd_sx - spike_len));
        int maxx = std::min(W - 1, (int)std::ceil(wd_sx + spike_len));
        int miny = std::max(0, (int)std::floor(wd_sy - spike_len));
        int maxy = std::min(H - 1, (int)std::ceil(wd_sy + spike_len));

        #pragma omp parallel for schedule(static)
        for (int y = miny; y <= maxy; ++y) {
            for (int x = minx; x <= maxx; ++x) {
                double dx = (x + 0.5) - wd_sx;
                double dy = (y + 0.5) - wd_sy;
                double dist_px = std::hypot(dx, dy);
                if (dist_px < 1.5 || dist_px > spike_len) continue;
                for (int a = 0; a < 2; ++a) {
                    double ca = std::cos(angles[a]), sa = std::sin(angles[a]);
                    double along = std::abs(dx * ca + dy * sa);
                    double perp = std::abs(-dx * sa + dy * ca);
                    if (perp > 3.5) continue;
                    double env = std::exp(-0.5 * (perp * perp) / (0.82 * 0.82))
                               * std::pow(1.0 - dist_px / spike_len, 2.2)
                               * (1.0 / (1.0 + 0.085 * along));
                    float wave = (float)std::sin(along * 0.14);
                    RGBf spk_col(
                        (float)(0.62 + 0.12 * wave),
                        (float)(0.84 + 0.05 * wave),
                        (float)(1.20 - 0.08 * wave)
                    );
                    hdr[(size_t)y * W + x] += spk_col * (float)(0.84 * env * wd_shimmer);
                }
            }
        }
    }

    // 4. Multi-scale linear HDR optical PSF bloom (tight full-res + wide half-res for 8x speedup!)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; ++i) {
        const RGBf& c = hdr[i];
        float lum = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
        float thresh = std::max(0.0f, lum - 0.55f);
        float scale = lum > 1e-5f ? (thresh / lum) : 0.0f;
        bright[i] = c * scale;
    }

    gaussian_blur(bright, b1, tmp, W, H, 3.0f);

    // Downsample 2x2 into b2/b3 half-res buffers for fast wide optical bloom
    int Wh = W / 2, Hh = H / 2;
    std::vector<RGBf> br_h((size_t)Wh * Hh), b2_h((size_t)Wh * Hh), b3_h((size_t)Wh * Hh), tmp_h((size_t)Wh * Hh);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < Wh; ++x) {
            RGBf sum = bright[(size_t)(2*y)*W + 2*x] + bright[(size_t)(2*y)*W + 2*x + 1]
                     + bright[(size_t)(2*y+1)*W + 2*x] + bright[(size_t)(2*y+1)*W + 2*x + 1];
            br_h[(size_t)y * Wh + x] = sum * 0.25f;
        }
    }
    gaussian_blur(br_h, b2_h, tmp_h, Wh, Hh, 5.5f);
    gaussian_blur(br_h, b3_h, tmp_h, Wh, Hh, 16.0f);

    // 5. Composite bloom + subtle cinema lens vignette + ACES Filmic tone mapping + sRGB + 1-bit dither
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float ny = (2.0f * (y + 0.5f) / H - 1.0f);
        float hy = (y + 0.5f) * 0.5f - 0.5f;
        int hy0 = std::max(0, std::min(Hh - 1, (int)std::floor(hy)));
        int hy1 = std::min(Hh - 1, hy0 + 1);
        float fy = clampf(hy - hy0, 0.0f, 1.0f);
        for (int x = 0; x < W; ++x) {
            float nx = (2.0f * (x + 0.5f) / W - 1.0f);
            float hx = (x + 0.5f) * 0.5f - 0.5f;
            int hx0 = std::max(0, std::min(Wh - 1, (int)std::floor(hx)));
            int hx1 = std::min(Wh - 1, hx0 + 1);
            float fx = clampf(hx - hx0, 0.0f, 1.0f);

            float w00 = (1.0f - fx) * (1.0f - fy);
            float w10 = fx * (1.0f - fy);
            float w01 = (1.0f - fx) * fy;
            float w11 = fx * fy;
            auto sample_h = [&](const std::vector<RGBf>& buf) {
                return buf[(size_t)hy0 * Wh + hx0] * w00 + buf[(size_t)hy0 * Wh + hx1] * w10
                     + buf[(size_t)hy1 * Wh + hx0] * w01 + buf[(size_t)hy1 * Wh + hx1] * w11;
            };

            size_t idx = (size_t)y * W + x;
            RGBf col = hdr[idx]
                     + b1[idx] * 0.42f
                     + sample_h(b2_h) * 0.28f
                     + sample_h(b3_h) * 0.18f;

            float r2 = nx * nx * 0.72f + ny * ny;
            float vig = 1.0f - 0.20f * r2;
            col = col * (vig * 1.15f);

            float sr = linear_to_srgb(aces_curve(col.r));
            float sg = linear_to_srgb(aces_curve(col.g));
            float sb = linear_to_srgb(aces_curve(col.b));

            uint32_t h = hash3(x, y, frame_idx);
            float dith = ((float)(h & 0xFFU) / 255.0f - 0.5f) * (1.0f / 255.0f);

            out_rgb[idx * 3 + 0] = (uint8_t)clampf(std::round((sr + dith) * 255.0f), 0.0f, 255.0f);
            out_rgb[idx * 3 + 1] = (uint8_t)clampf(std::round((sg + dith) * 255.0f), 0.0f, 255.0f);
            out_rgb[idx * 3 + 2] = (uint8_t)clampf(std::round((sb + dith) * 255.0f), 0.0f, 255.0f);
        }
    }
}

int main(int argc, char** argv) {
    // Usage:
    //   render_cinema preview <out.ppm> [year] [frame_frac]
    //   render_cinema sequence <num_frames> <start_year> <end_year>  (writes raw RGB24 frames to stdout!)
    int W = 1280, H = 720;
    OrbitElements el;
    el.init();

    // Optional element overrides from environment (populated from dataset.json by render_cinema.py)
    auto env_d = [](const char* k, double def) {
        const char* v = std::getenv(k);
        return v ? std::atof(v) : def;
    };
    el.P_days       = env_d("BH27_P_DAYS", el.P_days);
    el.e            = env_d("BH27_E", el.e);
    el.i_deg        = env_d("BH27_I_DEG", el.i_deg);
    el.Omega_deg    = env_d("BH27_OMEGA_BIG", el.Omega_deg);
    el.omega_wd_deg = env_d("BH27_OMEGA_WD", el.omega_wd_deg);
    el.Tp_jd        = env_d("BH27_TP_JD", el.Tp_jd);
    el.a1_au        = env_d("BH27_A1_AU", el.a1_au);
    el.q            = env_d("BH27_Q", el.q);
    el.init();

    Skybox sky;
    std::fprintf(stderr, "[render_cinema] Building 4K HDR Hercules Milky Way skybox (%d threads)...\n", omp_get_max_threads());
    sky.build();

    std::vector<RGBf> hdr((size_t)W * H), bright((size_t)W * H),
                      b1((size_t)W * H), b2((size_t)W * H), b3((size_t)W * H),
                      tmp((size_t)W * H);
    std::vector<uint8_t> out_rgb((size_t)W * H * 3);

    std::string mode = argc > 1 ? argv[1] : "preview";
    if (mode == "preview") {
        std::string out_path = argc > 2 ? argv[2] : "raw_preview.ppm";
        double year = argc > 3 ? std::atof(argv[3]) : 2023.4;
        int f_idx = argc > 4 ? std::atoi(argv[4]) : 165;
        int n_tot = argc > 5 ? std::atoi(argv[5]) : 300;
        render_frame(f_idx, n_tot, year, el, sky, W, H, hdr, bright, b1, b2, b3, tmp, out_rgb);
        write_ppm(out_path, out_rgb, W, H);
        std::fprintf(stderr, "[render_cinema] Wrote preview PPM: %s\n", out_path.c_str());
    } else if (mode == "sequence") {
        int n_frames = argc > 2 ? std::atoi(argv[2]) : 300;
        double yr0 = argc > 3 ? std::atof(argv[3]) : 2014.5;
        double yr1 = argc > 4 ? std::atof(argv[4]) : 2030.78;
        for (int f = 0; f < n_frames; ++f) {
            double u = n_frames > 1 ? (double)f / (double)(n_frames - 1) : 0.0;
            double yr = yr0 + (yr1 - yr0) * u;
            render_frame(f, n_frames, yr, el, sky, W, H, hdr, bright, b1, b2, b3, tmp, out_rgb);
            std::fwrite(out_rgb.data(), 1, out_rgb.size(), stdout);
            if ((f + 1) % 30 == 0 || f == n_frames - 1) {
                std::fprintf(stderr, "[render_cinema] Frame %d / %d (epoch %.2f)\n", f + 1, n_frames, yr);
            }
        }
        std::fflush(stdout);
    }
    return 0;
}
