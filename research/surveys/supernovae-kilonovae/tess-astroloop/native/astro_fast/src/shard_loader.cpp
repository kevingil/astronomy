#include "astro_fast.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace astro_fast::shard {

namespace {

constexpr char kMagic[8] = {'A', 'S', 'T', 'C', '0', '1', '1', '\0'};

struct ShardHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_cubes;
    uint32_t L;
    uint32_t S;
    uint32_t S_core;
    uint32_t ch_a;
    uint32_t ch_b;
    uint32_t ch_c;
    uint32_t gaia_ch;
    uint32_t record_bytes;
    uint32_t reserved[4];
};
static_assert(sizeof(ShardHeader) == 64, "ShardHeader must be exactly 64 bytes");

/* Deterministic fast splitmix64 PRNG (zero mutex contention across 18 threads!) */
struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float next_f32() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    inline int next_int(int lo, int hi_excl) {
        if (hi_excl <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi_excl - lo));
    }
};

/* IEEE-754 binary16 -> float32 (uses ARM64 hardware FP16 instruction when available!) */
inline float fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f;
    std::memcpy(&f, &h, sizeof(uint16_t));
    return static_cast<float>(f);
#else
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &out, sizeof(float));
    return res;
#endif
}

struct MmapShard {
    int fd = -1;
    void* base = nullptr;
    size_t file_size = 0;
    ShardHeader hdr{};
    size_t off_tok_a = 0;
    size_t off_tok_b = 0;
    size_t off_tok_c = 0;
    size_t off_gaia = 0;
    size_t off_times = 0;
    size_t off_coords = 0;
    size_t off_valid = 0;
    size_t off_outer = 0;
};

}  // namespace

void* open_shard(const char* path) {
    if (!path) return nullptr;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(ShardHeader)) {
        ::close(fd);
        return nullptr;
    }
    void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        return nullptr;
    }
    ::madvise(ptr, static_cast<size_t>(st.st_size), MADV_RANDOM);

    ShardHeader hdr{};
    std::memcpy(&hdr, ptr, sizeof(ShardHeader));
    if (std::memcmp(hdr.magic, kMagic, 8) != 0 || hdr.version != 1) {
        ::munmap(ptr, static_cast<size_t>(st.st_size));
        ::close(fd);
        return nullptr;
    }
    const size_t expected = sizeof(ShardHeader) + static_cast<size_t>(hdr.n_cubes) * hdr.record_bytes;
    if (static_cast<size_t>(st.st_size) < expected) {
        ::munmap(ptr, static_cast<size_t>(st.st_size));
        ::close(fd);
        return nullptr;
    }

    auto* ms = new MmapShard();
    ms->fd = fd;
    ms->base = ptr;
    ms->file_size = static_cast<size_t>(st.st_size);
    ms->hdr = hdr;
    size_t off = 0;
    ms->off_tok_a = off;  off += static_cast<size_t>(hdr.L) * hdr.S * hdr.ch_a * sizeof(uint16_t);
    ms->off_tok_b = off;  off += static_cast<size_t>(hdr.L) * hdr.S_core * hdr.ch_b * sizeof(uint16_t);
    ms->off_tok_c = off;  off += static_cast<size_t>(hdr.L) * hdr.S_core * hdr.ch_c * sizeof(uint16_t);
    ms->off_gaia = off;   off += static_cast<size_t>(hdr.S_core) * hdr.gaia_ch * sizeof(uint16_t);
    ms->off_times = off;  off += static_cast<size_t>(hdr.L) * sizeof(float);
    ms->off_coords = off; off += static_cast<size_t>(hdr.S) * 2 * sizeof(float);
    ms->off_valid = off;  off += static_cast<size_t>(hdr.L) * sizeof(float);
    ms->off_outer = off;
    return ms;
}

void close_shard(void* handle) {
    auto* ms = static_cast<MmapShard*>(handle);
    if (!ms) return;
    if (ms->base && ms->base != MAP_FAILED) ::munmap(ms->base, ms->file_size);
    if (ms->fd >= 0) ::close(ms->fd);
    delete ms;
}

int32_t shard_count(const void* handle) {
    const auto* ms = static_cast<const MmapShard*>(handle);
    return ms ? static_cast<int32_t>(ms->hdr.n_cubes) : 0;
}

int32_t gather_batch(
    const void* handle,
    const int32_t* indices,
    int32_t B,
    uint64_t seed,
    float p_sign_flip,
    float p_full_core_mask,
    float p_block_mask,
    int32_t n_threads,
    float* out_tok_a,
    float* out_tok_b,
    float* out_tok_c,
    float* out_gaia,
    float* out_times,
    float* out_coords,
    float* out_valid,
    uint8_t* out_outer,
    float* out_pred_mask
) {
    const auto* ms = static_cast<const MmapShard*>(handle);
    if (!ms || !indices || B <= 0) return -1;

    const auto& h = ms->hdr;
    const size_t n_a = static_cast<size_t>(h.L) * h.S * h.ch_a;
    const size_t n_b = static_cast<size_t>(h.L) * h.S_core * h.ch_b;
    const size_t n_c = static_cast<size_t>(h.L) * h.S_core * h.ch_c;
    const size_t n_g = static_cast<size_t>(h.S_core) * h.gaia_ch;
    const size_t n_m = static_cast<size_t>(h.L) * h.S;
    const uint8_t* data_base = static_cast<const uint8_t*>(ms->base) + sizeof(ShardHeader);

    auto process_one = [&](int32_t bi) {
        const int32_t idx = indices[bi];
        if (idx < 0 || static_cast<uint32_t>(idx) >= h.n_cubes) return;
        const uint8_t* rec = data_base + static_cast<size_t>(idx) * h.record_bytes;
        FastRng rng(seed ^ (static_cast<uint64_t>(bi + 1) * 0x517cc1b727220a95ULL) ^ static_cast<uint64_t>(idx));
        const float sign = (rng.next_f32() < p_sign_flip) ? -1.0f : 1.0f;

        // Decode Stream A (flip signed flux ch 0, 1, 2 if sign < 0)
        const auto* sa = reinterpret_cast<const uint16_t*>(rec + ms->off_tok_a);
        float* da = out_tok_a + static_cast<size_t>(bi) * n_a;
        for (size_t i = 0; i < n_a; ++i) da[i] = fp16_to_f32(sa[i]);
        if (sign < 0.0f) {
            const size_t n_tok = static_cast<size_t>(h.L) * h.S;
            for (size_t t = 0; t < n_tok; ++t) {
                da[t * h.ch_a + 0] = -da[t * h.ch_a + 0];
                if (h.ch_a > 1) da[t * h.ch_a + 1] = -da[t * h.ch_a + 1];
                if (h.ch_a > 2) da[t * h.ch_a + 2] = -da[t * h.ch_a + 2];
            }
        }

        // Decode Stream B (flip ch 0 if sign < 0)
        const auto* sb = reinterpret_cast<const uint16_t*>(rec + ms->off_tok_b);
        float* db = out_tok_b + static_cast<size_t>(bi) * n_b;
        for (size_t i = 0; i < n_b; ++i) db[i] = fp16_to_f32(sb[i]);
        if (sign < 0.0f) {
            const size_t n_tok = static_cast<size_t>(h.L) * h.S_core;
            for (size_t t = 0; t < n_tok; ++t) db[t * h.ch_b + 0] = -db[t * h.ch_b + 0];
        }

        // Decode Stream C (flip ch 0 if sign < 0)
        const auto* sc = reinterpret_cast<const uint16_t*>(rec + ms->off_tok_c);
        float* dc = out_tok_c + static_cast<size_t>(bi) * n_c;
        for (size_t i = 0; i < n_c; ++i) dc[i] = fp16_to_f32(sc[i]);
        if (sign < 0.0f) {
            const size_t n_tok = static_cast<size_t>(h.L) * h.S_core;
            for (size_t t = 0; t < n_tok; ++t) dc[t * h.ch_c + 0] = -dc[t * h.ch_c + 0];
        }

        // Decode Gaia prior + metadata
        const auto* sg = reinterpret_cast<const uint16_t*>(rec + ms->off_gaia);
        float* dg = out_gaia + static_cast<size_t>(bi) * n_g;
        for (size_t i = 0; i < n_g; ++i) dg[i] = fp16_to_f32(sg[i]);

        std::memcpy(out_times + static_cast<size_t>(bi) * h.L, rec + ms->off_times, h.L * sizeof(float));
        std::memcpy(out_coords + static_cast<size_t>(bi) * h.S * 2, rec + ms->off_coords, h.S * 2 * sizeof(float));
        const float* val_ptr = out_valid + static_cast<size_t>(bi) * h.L;
        std::memcpy(out_valid + static_cast<size_t>(bi) * h.L, rec + ms->off_valid, h.L * sizeof(float));
        std::memcpy(out_outer + static_cast<size_t>(bi) * h.S, rec + ms->off_outer, h.S * sizeof(uint8_t));

        // On-the-fly v0.11.0 Mixed Masking:
        //   1. p_full_core_mask (30%): 100%-full-core blindfold (cures v0.10.3 blindfold mismatch!)
        //   2. p_block_mask     (35%): contiguous 3-15d transient-scale spatiotemporal block (14..70 bins)
        //   3. remaining        (35%): Odd/Even alternating cadence masking on core
        float* dm = out_pred_mask + static_cast<size_t>(bi) * n_m;
        std::memset(dm, 0, n_m * sizeof(float));
        const float u_mode = rng.next_f32();
        if (u_mode < p_full_core_mask) {
            for (uint32_t t = 0; t < h.L; ++t) {
                if (val_ptr[t] > 0.5f) {
                    float* row = dm + static_cast<size_t>(t) * h.S;
                    for (uint32_t s = 0; s < h.S_core; ++s) row[s] = 1.0f;
                }
            }
        } else if (u_mode < p_full_core_mask + p_block_mask) {
            const int win = rng.next_int(std::min<int>(14, h.L / 4), std::min<int>(64, (h.L * 3) / 4));
            const int t0 = rng.next_int(0, std::max<int>(1, static_cast<int>(h.L) - win));
            // 5x5 or 7x7 spatial patch inside 9x9 core
            const int rad = (rng.next_f32() < 0.5f) ? 2 : 3;
            const int cy = rng.next_int(rad, 9 - rad);
            const int cx = rng.next_int(rad, 9 - rad);
            for (int t = t0; t < std::min<int>(t0 + win, static_cast<int>(h.L)); ++t) {
                if (val_ptr[t] <= 0.5f) continue;
                float* row = dm + static_cast<size_t>(t) * h.S;
                for (int dy = -rad; dy <= rad; ++dy) {
                    for (int dx = -rad; dx <= rad; ++dx) {
                        const uint32_t s = static_cast<uint32_t>((cy + dy) * 9 + (cx + dx));
                        if (s < h.S_core) row[s] = 1.0f;
                    }
                }
            }
        } else {
            const uint32_t parity = static_cast<uint32_t>(rng.next_u64() & 1ULL);
            for (uint32_t t = 0; t < h.L; ++t) {
                if ((t & 1u) == parity && val_ptr[t] > 0.5f) {
                    float* row = dm + static_cast<size_t>(t) * h.S;
                    for (uint32_t s = 0; s < h.S_core; ++s) row[s] = 1.0f;
                }
            }
        }
    };

    const int n_wk = std::max(1, std::min(n_threads > 0 ? n_threads : static_cast<int>(std::thread::hardware_concurrency()), B));
    if (n_wk == 1 || B <= 4) {
        for (int32_t i = 0; i < B; ++i) process_one(i);
    } else {
        std::atomic<int32_t> next_i{0};
        std::vector<std::thread> pool;
        pool.reserve(n_wk);
        for (int w = 0; w < n_wk; ++w) {
            pool.emplace_back([&]() {
                while (true) {
                    const int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= B) break;
                    process_one(i);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    return 0;
}

}  // namespace astro_fast::shard
