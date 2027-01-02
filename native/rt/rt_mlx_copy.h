// Provenance: moved unchanged on 2026-12-22 from native/rt/rt_mlx_model_executor.cpp in this repository (intake
// IR-A-MLX-01; that file names its source), packet RES, ONE_MIND.md 8.4.25.
//
// Host copies out of evaluated MLX arrays, shared by the executor's writeback and the snapshot store.
#pragma once
#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <thread>
#include <type_traits>
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace rt {

namespace mx = mlx::core;

// Fork-join over [0, n): GCD's global queue on macOS, plain threads elsewhere (PORT-0). Bodies must not throw
// (callers validate first). Every index is run exactly once on either path; bodies write disjoint rows.
template <class F>
void rt_parallel_for(size_t n, F&& f) {
    if (n <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
#if defined(__APPLE__)
    struct Ctx {
        F* f;
    } ctx{&f};
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                     [](void* c, size_t i) { (*static_cast<Ctx*>(c)->f)(i); });
#else
    const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t workers = std::min(n, hw);
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (size_t w = 1; w < workers; ++w)
        pool.emplace_back([&f, w, workers, n] {
            for (size_t i = w; i < n; i += workers) f(i);
        });
    for (size_t i = 0; i < n; i += workers) f(i);
    for (auto& t : pool) t.join();
#endif
}

// On Linux CPU the parallel path creates a thread team per sequence.
// Only the one-token bf16 copies through 16 KiB have been measured here.
inline constexpr bool rt_serial_kv(uint32_t tokens, uint64_t elements_per_token) {
#if defined(RT_MLX_DEVICE_CPU) && defined(__linux__)
    return tokens == 1 && elements_per_token <= 8192;
#else
    (void)tokens;
    (void)elements_per_token;
    return false;
#endif
}

// Host row write helpers. Sources are evaluated arrays in unified memory (any strides); destinations are the
// persistent pool rows owned by PagePool / SnapshotStore. bf16 -> bf16 is a bit copy.
// dst[(i * Hkv + h) * D + d] = src[0][h][t0 + i][d] for i in [0, count); src is [1, Hkv, L, D] with any strides.
inline void rt_scatter_kv_rows(const mx::array& src, uint32_t Hkv, uint32_t D, uint32_t t0, uint32_t count, uint16_t* dst) {
    const uint16_t* base = src.data<uint16_t>();
    const auto& st = src.strides();
    const int64_t sh = st[1], sl = st[2], sd = st[3];
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t h = 0; h < Hkv; ++h) {
            const uint16_t* p = base + int64_t(h) * sh + int64_t(t0 + i) * sl;
            uint16_t* q = dst + (uint64_t(i) * Hkv + h) * D;
            if (sd == 1) {
                std::memcpy(q, p, size_t(D) * sizeof(uint16_t));
                continue;
            }
            for (uint32_t d = 0; d < D; ++d) q[d] = p[int64_t(d) * sd];
        }
    }
}

// Row-major bit copy of an evaluated bfloat16 array (any shape/strides) into a contiguous destination.
inline float rt_to_f32(float v) { return v; }
inline float rt_to_f32(uint16_t b) {  // bfloat16 bits: the high half of a float32
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// Row-major copy of an evaluated array (any shape/strides) of element type S (float32 or bfloat16 bits) into a
// contiguous float32 destination. bfloat16 widens exactly.
template <class S>
void rt_copy_flat_f32_as(const mx::array& a, float* dst) {
    const S* p = a.data<S>();
    const int nd = int(a.ndim());
    if (a.flags().row_contiguous) {
        const size_t n = a.size();
        if constexpr (std::is_same_v<S, float>) std::memcpy(dst, p, n * sizeof(float));
        else for (size_t i = 0; i < n; ++i) dst[i] = rt_to_f32(p[i]);
        return;
    }
    if (nd == 0) {
        dst[0] = rt_to_f32(p[0]);
        return;
    }
    const auto& sh = a.shape();
    const auto& st = a.strides();
    const int64_t inner = sh[size_t(nd - 1)], sti = st[size_t(nd - 1)];
    const int64_t total = int64_t(a.size());
    if (total == 0) return;
    std::vector<int64_t> idx(size_t(nd), 0);
    for (int64_t out = 0; out < total; out += inner) {
        int64_t off = 0;
        for (int k = 0; k < nd - 1; ++k) off += idx[size_t(k)] * st[size_t(k)];
        for (int64_t j = 0; j < inner; ++j) dst[out + j] = rt_to_f32(p[off + j * sti]);
        for (int k = nd - 2; k >= 0; --k) {
            if (++idx[size_t(k)] < sh[size_t(k)]) break;
            idx[size_t(k)] = 0;
        }
    }
}

// Appends the bytes of an evaluated array (any shape/strides, any type) at the first indices `lead`, row-major and in
// the array's own type (packet STATE-ADD).
inline void rt_append_bytes_at(const mx::array& a, std::initializer_list<int> lead, std::vector<uint8_t>& out) {
    const int64_t esz = int64_t(a.itemsize());
    const int first = int(lead.size());
    const uint8_t* p = a.data<uint8_t>();
    int axis = 0;
    for (int at : lead) p += int64_t(at) * a.strides(axis++) * esz;
    // The last axes that lie end to end are copied together.
    int outer = int(a.ndim());
    int64_t run = 1;
    while (outer > first && (a.shape(outer - 1) == 1 || a.strides(outer - 1) == run)) run *= a.shape(--outer);
    // A contiguous suffix needs no index vector, including a scalar.
    if (outer == first) {
        out.insert(out.end(), p, p + run * esz);
        return;
    }
    std::vector<int> idx(size_t(outer), 0);
    for (;;) {
        int64_t off = 0;
        for (int k = first; k < outer; ++k) off += int64_t(idx[size_t(k)]) * a.strides(k);
        const uint8_t* from = p + off * esz;
        out.insert(out.end(), from, from + run * esz);
        int k = outer - 1;
        for (; k >= first; --k) {
            if (++idx[size_t(k)] < a.shape(k)) break;
            idx[size_t(k)] = 0;
        }
        if (k < first) return;
    }
}

// The caller has checked that `a` is float32 or bfloat16.
inline void rt_copy_flat_f32(const mx::array& a, float* dst) {
    if (a.dtype() == mx::float32) rt_copy_flat_f32_as<float>(a, dst);
    else rt_copy_flat_f32_as<uint16_t>(a, dst);
}

}  // namespace rt
