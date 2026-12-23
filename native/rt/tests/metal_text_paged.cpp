// Provenance: written in this repository (2026-12-23, thread "Audit the repo and README adversarially").
//
// Launches every paged-attention kernel once a shape, for the Metal text capture (run_metal_text.sh) only. The
// value suite of these kernels, test_paged_sdpa, needs a real layer's tensors and a GPU; what the capture needs is
// the call. Shapes: test_paged_decode's three head layouts, both K/V arms (one pass, two passes), and page sizes
// that are compiled in (16, 64) and read at run time (24).
#if !defined(RT_METAL_TEXT)
#error "metal_text_paged.cpp is built by run_metal_text.sh only"
#endif
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "../rt_paged_sdpa.h"
#include "rt_test.h"

namespace mx = mlx::core;

namespace {

struct Layout { int Hq, Hkv, D; };
const std::vector<Layout> kLayouts = {{16, 2, 256}, {8, 2, 128}, {16, 16, 128}};

struct Pool {
    mx::array pool, table;
    std::vector<uint32_t> pages;
    rt::PagedKvView view;
    Pool(const Layout& h, uint32_t P, uint32_t ctx) : pool(mx::array(0.0f)), table(mx::array(0.0f)) {
        const uint32_t n = ctx / P + 1, floats = 2 * P * uint32_t(h.Hkv) * uint32_t(h.D);
        for (uint32_t i = 0; i < n; ++i) pages.push_back(i);
        pool = mx::zeros({int(n), int(floats)}, mx::bfloat16);
        table = mx::array(pages.data(), {int(n)}, mx::uint32);
        view = {&pool, &table, ctx, P, floats, 0};
    }
    Pool(const Pool&) = delete;
};

mx::array bf(const mx::Shape& s) { return mx::zeros(s, mx::bfloat16); }

// "g" selects one pass at these lengths, "s" two passes from 1,024 keys.
// The run and write-first kernels have no tiled form: they refuse a pipeline too small for one group.
void every_launch(const std::string& arch, uint32_t ctx, bool tiled = false) {
    for (const Layout& h : kLayouts) {
        for (const uint32_t P : {16u, 64u, 24u}) {
            const Pool p(h, P, ctx);
            for (const int L : {1, 2}) {
                if (L * (h.Hq / h.Hkv) > 32) continue;
                const auto q = bf({h.Hq, L, h.D}), kv = bf({h.Hkv, L, h.D});
                const auto sel = rt::paged_sdpa_select(arch, int(ctx) + L, h.Hq, h.Hkv, L, h.D);
                CHECK(sel.kind != rt::PagedSdpaSelect::kUnsupported);
                (void)rt::paged_sdpa(q, kv, kv, p.view, 0.0625f, sel);
                if (sel.kind != rt::PagedSdpaSelect::kVector2Pass || L != 1 || P == 24 || tiled)
                    continue;
                (void)rt::paged_sdpa_write_first(q, kv, kv, p.view, ctx, 0.0625f, sel);
                const auto runs = rt::paged_runs_from_block_table(p.pages, ctx, P);
                (void)rt::paged_sdpa_runs(q, kv, kv, {&p.pool, &runs, ctx, P, p.view.page_floats, 0}, 0.0625f, sel);
            }
            const auto q = bf({2, h.Hq, 1, h.D}), kv = bf({2, h.Hkv, 1, h.D});
            (void)rt::paged_sdpa_streams(q, kv, kv, {&p.pool, {p.pages, p.pages}, {ctx, ctx}, P, p.view.page_floats, 0},
                                         0.0625f, arch);
        }
    }
}

void every_rows_launch() {
    const Pool p(kLayouts[1], 16, 2000);
    for (const int rr : {1, 2, 4, 8}) {
        const auto q = bf({8, 8, 128}), kv = bf({2, 8, 128});
        (void)rt::paged_sdpa_rows(q, kv, kv, p.view, 0.0625f, "s", {rr, 4, 64, 8});
    }
}

RT_TEST(one_pass) { every_launch("g", 500); }
RT_TEST(two_passes) {
    every_launch("s", 2000);
    every_rows_launch();
}
RT_TEST(two_passes_tiled) {
    setenv("RT_METAL_TEXT_PASS1_THREADS", "32", 1);
    every_launch("s", 2000, /*tiled=*/true);
    every_rows_launch();
    unsetenv("RT_METAL_TEXT_PASS1_THREADS");
}

// A threads value the capture cannot read is refused by name, never taken as 0 threads (night review 2026-12-23).
RT_TEST(pass1_threads_refused_by_name) {
    for (const char* bad : {"", "0", "32x", "1025", "-4"}) {
        setenv("RT_METAL_TEXT_PASS1_THREADS", bad, 1);
        bool named = false;
        try {
            every_launch("s", 2000, /*tiled=*/true);
        } catch (const std::exception& e) {
            named = std::string(e.what()).find("RT_METAL_TEXT_PASS1_THREADS") != std::string::npos;
        }
        if (!named) std::fprintf(stderr, "  not refused by name: RT_METAL_TEXT_PASS1_THREADS='%s'\n", bad);
        CHECK(named);
    }
    unsetenv("RT_METAL_TEXT_PASS1_THREADS");
}

}  // namespace

int main() { return rt_test::run_all(); }
