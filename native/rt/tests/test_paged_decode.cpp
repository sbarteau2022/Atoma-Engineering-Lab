// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_paged_decode.cpp.
// Intake IR-A-PAGED-01 (ONE_MIND.md 4.6); changed in this repository (diff against
// sandbox/paged-attention, which holds the unchanged source).
// Gate U-BIT (docs/RT_S1_PAGED_DECODE_PREREGISTRATION.md): rt::paged_sdpa on a
// paged pool must be bitwise equal to mx::fast::scaled_dot_product_attention on
// the same values laid out contiguously.
//
// Values here are seeded unit scaffolding (a bitwise check is exact for any
// values). The preregistered real-tensor case (captured LC8k K/V/Q) runs from
// the engine harness, not from this file.
//
// Usage: test_paged_decode [--quick]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include "rt_paged_sdpa.h"

namespace mx = mlx::core;

namespace {

std::string device_arch() {
    const auto& info = mx::device_info(mx::Device::gpu);
    auto it = info.find("architecture");
    if (it == info.end()) return {};
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return {};
}

struct Shape {
    int Hq, Hkv, D;
};

enum class Placement { kIdentity, kReversed, kShuffled };
const char* name(Placement p) {
    return p == Placement::kIdentity ? "identity" : p == Placement::kReversed ? "reversed" : "shuffled";
}

struct CaseResult {
    bool ran = false;
    bool equal = false;
    size_t diff_elems = 0;
    float max_abs = 0;
    const char* kind = "";
    int blocks = 0;
};

// Builds a pool whose pages hold tokens [0, ctx) of each kv head at slot_base,
// in the given page order, and compares paged_sdpa with SDPA. If
// corrupt_table, the first block-table entry is pointed at page 0, which holds
// only the sentinel fill (negative control: must NOT be equal). A swap of two
// entries is not used: without causal masking attention is permutation
// invariant over keys, so a swap need not change the output.
CaseResult run_case(const std::string& arch, const Shape& sh, int ctx, int L, Placement pl, uint32_t seed,
                    bool corrupt_table = false) {
    CaseResult r;
    const int P = 16, Hq = sh.Hq, Hkv = sh.Hkv, D = sh.D;
    const int N = ctx + L;
    const auto sel = rt::paged_sdpa_select(arch, N, Hq, Hkv, L, D);
    if (sel.kind == rt::PagedSdpaSelect::kUnsupported) return r;
    r.kind = sel.kind == rt::PagedSdpaSelect::kVector1Pass ? "1pass" : "2pass";
    r.blocks = sel.blocks;

    mx::random::seed(seed);
    auto qf = mx::astype(mx::random::normal({1, Hq, L, D}), mx::bfloat16);
    auto kf = mx::astype(mx::random::normal({1, Hkv, N, D}), mx::bfloat16);
    auto vf = mx::astype(mx::random::normal({1, Hkv, N, D}), mx::bfloat16);
    mx::eval({qf, kf, vf});

    const int nb = (ctx + P - 1) / P;
    const int pages = nb + 3;
    const int slot_base = 64;
    const int page_floats = slot_base + 2 * P * Hkv * D + 32;
    std::vector<int> order(nb);
    std::iota(order.begin(), order.end(), 0);
    if (pl == Placement::kReversed) std::reverse(order.begin(), order.end());
    if (pl == Placement::kShuffled) std::shuffle(order.begin(), order.end(), std::mt19937(seed ^ 0x9e3779b9u));
    std::vector<uint32_t> table(nb);
    for (int b = 0; b < nb; ++b) table[b] = uint32_t(order[b] + 2);  // pages 0,1 unused

    std::vector<mx::bfloat16_t> pool(size_t(pages) * page_floats, mx::bfloat16_t(7.0f));  // sentinel fill
    const mx::bfloat16_t* kp = kf.data<mx::bfloat16_t>();
    const mx::bfloat16_t* vp = vf.data<mx::bfloat16_t>();
    for (int t = 0; t < ctx; ++t) {
        const size_t page = table[t / P], pos = t % P;
        for (int h = 0; h < Hkv; ++h) {
            const size_t src = (size_t(h) * N + t) * D;
            const size_t kdst = page * page_floats + slot_base + (0 * P + pos) * Hkv * D + size_t(h) * D;
            const size_t vdst = page * page_floats + slot_base + (1 * P + pos) * Hkv * D + size_t(h) * D;
            std::memcpy(&pool[kdst], kp + src, D * sizeof(mx::bfloat16_t));
            std::memcpy(&pool[vdst], vp + src, D * sizeof(mx::bfloat16_t));
        }
    }
    if (corrupt_table && nb >= 1) table[0] = 0;

    mx::array pool_arr(pool.data(), mx::Shape{pages, page_floats}, mx::bfloat16);
    mx::array bt_arr(table.data(), mx::Shape{nb > 0 ? nb : 1}, mx::uint32);
    auto new_k = mx::reshape(mx::slice(kf, {0, 0, ctx, 0}, {1, Hkv, N, D}), {Hkv, L, D});
    auto new_v = mx::reshape(mx::slice(vf, {0, 0, ctx, 0}, {1, Hkv, N, D}), {Hkv, L, D});
    const float scale = 1.0f / std::sqrt(float(D));

    auto ref = mx::fast::scaled_dot_product_attention(qf, kf, vf, scale, -1, L > 1 ? "causal" : "", std::nullopt,
                                                      std::nullopt, false);
    rt::PagedKvView view{&pool_arr, &bt_arr, uint32_t(ctx), uint32_t(P), uint32_t(page_floats),
                         uint32_t(slot_base)};
    auto got = rt::paged_sdpa(mx::reshape(qf, {Hq, L, D}), new_k, new_v, view, scale, sel);
    // data<>() reads raw memory: force row-contiguous layouts (unfused/steel SDPA outputs can be strided).
    ref = mx::contiguous(mx::reshape(ref, {Hq, L, D}));
    got = mx::contiguous(got);
    mx::eval({ref, got});

    const size_t n = size_t(Hq) * L * D;
    const auto* a = reinterpret_cast<const uint16_t*>(ref.data<mx::bfloat16_t>());
    const auto* b = reinterpret_cast<const uint16_t*>(got.data<mx::bfloat16_t>());
    const auto* af = ref.data<mx::bfloat16_t>();
    const auto* bf = got.data<mx::bfloat16_t>();
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++r.diff_elems;
            r.max_abs = std::max(r.max_abs, std::fabs(float(af[i]) - float(bf[i])));
        }
    }
    r.ran = true;
    r.equal = r.diff_elems == 0;
    return r;
}


}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    const std::string arch = device_arch();
    std::printf("device architecture: %s\n", arch.c_str());
    if (arch.empty()) {
        std::printf("FAIL: no architecture string\n");
        return 1;
    }
    const std::vector<Shape> shapes = {{16, 2, 256}, {8, 2, 128}, {16, 16, 128}};
    std::vector<int> ctxs = {1, 15, 16, 17, 1023, 1024, 4095, 4096, 8192, 8193, 32768, 131072};
    if (quick) ctxs = {1, 17, 1024, 4096, 8193};
    const int Ls[] = {1, 2, 8};
    const Placement pls[] = {Placement::kIdentity, Placement::kReversed, Placement::kShuffled};

    int pass = 0, fail = 0, skipped = 0;
    uint32_t seed = 1;
    for (const auto& sh : shapes) {
        for (int ctx : ctxs) {
            for (int L : Ls) {
                for (Placement pl : pls) {
                    if (pl != Placement::kShuffled && ctx > 8193 && sh.Hq != 16) continue;  // bound runtime
                    const auto r = run_case(arch, sh, ctx, L, pl, seed++);
                    if (!r.ran) {
                        ++skipped;
                        std::printf("  [SKIP] Hq=%d Hkv=%d D=%d ctx=%d L=%d %s (unsupported -> gather path)\n",
                                    sh.Hq, sh.Hkv, sh.D, ctx, L, name(pl));
                        continue;
                    }
                    (r.equal ? pass : fail)++;
                    if (!r.equal || ctx >= 8192)
                        std::printf("  [%s] Hq=%d Hkv=%d D=%d ctx=%d L=%d %s %s blocks=%d diff_elems=%zu max_abs=%g\n",
                                    r.equal ? "PASS" : "FAIL", sh.Hq, sh.Hkv, sh.D, ctx, L, name(pl), r.kind,
                                    r.blocks, r.diff_elems, double(r.max_abs));
                }
            }
        }
    }
    // Negative control: a wrong block table must be detected.
    int ctrl_fail = 0;
    for (int ctx : {64, 2048, 9000}) {
        const auto r = run_case(arch, {16, 2, 256}, ctx, 1, Placement::kShuffled, 777u + ctx, true);
        const bool detected = r.ran && !r.equal;
        if (!detected) ++ctrl_fail;
        std::printf("  [%s] negative control ctx=%d corrupted block table detected=%d\n",
                    detected ? "PASS" : "FAIL", ctx, int(detected));
    }
    std::printf("U-BIT: %d pass, %d fail, %d skipped (unsupported shapes), negative controls %s\n", pass, fail,
                skipped, ctrl_fail == 0 ? "ok" : "FAILED");
    return (fail == 0 && ctrl_fail == 0 && pass > 0) ? 0 : 1;
}
