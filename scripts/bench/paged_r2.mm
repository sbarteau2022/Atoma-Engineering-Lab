// Provenance: written in this repository, 2026-12-17, for PR-PAGED-3 arm R2 (extents). Copied
// from scripts/bench/paged_page_sweep.mm (the R1 sitting, which stays unchanged so R-038
// reproduces), with the R1 page-size arms replaced by A and R2. No sandbox/*/MANIFEST.sha256
// lists this file. Consumer: scripts/bench/paged_r2.sh.
//
// Arms, all at ctx cached tokens and one new token, same q, same K/V values, same two-pass
// selection, pages of 16 tokens:
//   A_adj, A_scat    rt::paged_sdpa as shipped (block table), pages in order / scattered
//                    (reference, decides nothing)
//   R2_adj, R2_scat  rt::paged_sdpa_runs on the same two pools: one run (adjacent), or one run a
//                    page (scattered: block b in physical page (b * s) mod n, s the smallest
//                    stride >= 3 coprime with n and not n - 1)
//   C                the same kernels, K/V in one flat run, no block table (R-027's C_contig, TK 4)
//   B                mx::fast::scaled_dot_product_attention on contiguous K/V
// Every arm must equal B byte for byte (bf16) before any timing of a cell; one differing byte is
// PARITY-FAIL and the run stops. --gates-only also checks that planted bad runs are refused.
#define main bench_paged_sdpa_main
#include "../../native/rt/tests/bench_paged_sdpa.cpp"
#undef main
#include "../../native/rt/rt_paged_sdpa.cpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <time.h>

#include <atomic>
#include <mutex>
#include <numeric>

namespace {

double now_us() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e3; }

struct CommandBufferTimes {
    double commit_us, gpu_start_us, gpu_end_us;
};
std::mutex g_mu;
std::vector<CommandBufferTimes> g_done;
std::atomic<int> g_committed{0};
std::atomic<int> g_completed{0};
void (*g_original_commit)(id, SEL) = nullptr;

void timed_commit(id self, SEL sel) {
    const double t = now_us();
    g_committed.fetch_add(1);
    [(id<MTLCommandBuffer>)self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
      {
          std::lock_guard<std::mutex> lock(g_mu);
          g_done.push_back({t, cb.GPUStartTime * 1e6, cb.GPUEndTime * 1e6});
      }
      g_completed.fetch_add(1);
    }];
    g_original_commit(self, sel);
}

void hook_commit() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) throw std::runtime_error("paged_r2: no Metal device");
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
    if (m == nullptr) throw std::runtime_error("paged_r2: command buffer has no commit");
    g_original_commit = reinterpret_cast<void (*)(id, SEL)>(
        method_setImplementation(m, reinterpret_cast<IMP>(timed_commit)));
}

struct StepTimes {
    double wall, build, encode, queue, gpu, tail;
    int buffers;
};

// build: the call that makes the lazy graph. encode: from there to the first commit. queue: first
// commit to first GPU start. gpu: sum of GPU intervals. tail: last GPU end to return.
template <class Fn>
StepTimes time_step(Fn&& make) {
    mx::synchronize();
    while (g_completed.load() != g_committed.load()) {}
    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_done.clear();
    }
    const double t0 = now_us();
    mx::array y = make();
    const double t1 = now_us();
    y.eval();
    mx::synchronize();
    const double t2 = now_us();
    while (g_completed.load() != g_committed.load()) {}
    std::lock_guard<std::mutex> lock(g_mu);
    std::vector<CommandBufferTimes> work;
    for (const auto& c : g_done) {
        if (c.gpu_end_us > c.gpu_start_us) work.push_back(c);
    }
    if (work.empty()) throw std::runtime_error("paged_r2: no GPU interval was recorded");
    StepTimes s{t2 - t0, t1 - t0, 0, 0, 0, 0, static_cast<int>(work.size())};
    double commit = work[0].commit_us, start = work[0].gpu_start_us, end = work[0].gpu_end_us;
    for (const auto& c : work) {
        commit = std::min(commit, c.commit_us);
        start = std::min(start, c.gpu_start_us);
        end = std::max(end, c.gpu_end_us);
        s.gpu += c.gpu_end_us - c.gpu_start_us;
    }
    s.encode = commit - t1;
    s.queue = start - commit;
    s.tail = t2 - end;
    return s;
}

// The shipped header with the body of the address function replaced.
const std::string& contiguous_header() {
    static const std::string src = [] {
        std::string h(rt::kHeader);
        const auto a = h.find("  if (i < ctx) {");
        const auto b = h.rfind('}');
        if (a == std::string::npos || b == std::string::npos || b <= a) {
            throw std::logic_error("paged_r2: the address function has changed shape");
        }
        h.replace(a, b - a, "  return pool + (uint(lane_base) + uint(i) * uint(row_stride));\n");
        return h;
    }();
    return src;
}

mx::array contiguous_sdpa(const mx::array& q, const mx::array& nk, const mx::array& nv,
                          const BuiltPool& flat, uint32_t N, float scale, int blocks, int tk) {
    static const auto pass1 = mx::fast::metal_kernel(
        "split_contiguous_2pass_1", {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
        {"partials", "sums", "maxs"}, rt::kVec2p1, contiguous_header());
    const int Hq = q.shape(0), L = 1, D = q.shape(2), Hkv = nk.shape(0), gqa = Hq / Hkv;
    const uint32_t meta_vals[8] = {N, N, flat.page_tokens, flat.page_floats, flat.slot_base,
                                   static_cast<uint32_t>(Hkv), 1u, static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const auto p1 = pass1({q, flat.pool, nk, nv, flat.block_table, meta, sc},
                          {mx::Shape{Hq * blocks * D}, mx::Shape{Hq * blocks}, mx::Shape{Hq * blocks}},
                          {mx::bfloat16, mx::float32, mx::float32},
                          {Hkv * rt::kLanes, gqa, blocks * L}, {rt::kLanes, gqa, L},
                          {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", tk}, {"BLOCKS", blocks},
                           {"DO_CAUSAL", false}, {"PT", 0}},
                          std::nullopt, false, {});
    const int threads = rt::kLanes * rt::kPass2Simds;
    return rt::vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16},
                               {Hq * threads, L, 1}, {threads, 1, 1},
                               {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt,
                               false, {})[0];
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, ids_path, out_csv;
    bool gates_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_path = argv[++i];
        else if (a == "--csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--gates-only") gates_only = true;
        else {
            std::fprintf(stderr, "refused: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty() || ids_path.empty() || out_csv.empty() == !gates_only) {
        std::fprintf(stderr, "usage: %s --model <safetensors> --ids <32784.u32> (--csv <out> | --gates-only)\n", argv[0]);
        return 2;
    }
    constexpr int kWarm = 5, kRounds = 30;
    constexpr uint32_t kSlot = 64;
    const std::vector<uint32_t> widths{16};
    hook_commit();
    const std::string arch = std::get<std::string>(mx::device_info(mx::Device::gpu).at("architecture"));
    const auto t = load_real_layer3(model, load_token_ids(ids_path));
    std::ofstream csv;
    if (!gates_only) {
        csv.open(out_csv);
        if (!csv) throw std::runtime_error("paged_r2: cannot open " + out_csv);
        csv << "ctx,arm,round,wall_us,build_us,encode_us,queue_us,gpu_us,tail_us,buffers\n";
    }
    std::printf("arch=%s warmup=%d rounds=%d\n", arch.c_str(), kWarm, kRounds);

    for (int ctx : {4096, 8192, 16384, 32768}) {
        const auto sel = rt::paged_sdpa_select(arch, ctx + 1, t.Hq, t.Hkv, 1, t.D);
        if (sel.kind != rt::PagedSdpaSelect::kVector2Pass) {
            std::fprintf(stderr, "REFUSED ctx=%d: not the two-pass kernel %s\n", ctx, sel.refusal.c_str());
            return 1;
        }
        auto cut = [&](const mx::array& a, int from, int to) {
            return mx::contiguous(mx::slice(a, {0, from, 0}, {a.shape(0), to, t.D}));
        };
        const auto kc = cut(t.k_all, 0, ctx), vc = cut(t.v_all, 0, ctx);
        // Pools live in these vectors for the whole cell; views point into them.
        std::vector<uint32_t> floats;
        std::vector<mx::array> adj_pool, adj_table, scat_pool, scat_table;
        std::vector<std::vector<rt::PagedRun>> adj_runs, scat_runs;
        floats.reserve(widths.size());
        adj_pool.reserve(widths.size());
        adj_table.reserve(widths.size());
        for (uint32_t w : widths) {
            const auto p = build_paged_pool(kc, vc, w, kSlot);
            floats.push_back(p.page_floats);
            const int blocks_n = p.block_table.shape(0), pages_n = p.pool.shape(0);
            // Adjacent: pool index b holds block b (build_paged_pool reverses; undo it).
            std::vector<uint32_t> order(static_cast<size_t>(pages_n)), table(static_cast<size_t>(blocks_n));
            for (int i = 0; i < pages_n; ++i) order[static_cast<size_t>(i)] = static_cast<uint32_t>(pages_n - 1 - i);
            std::iota(table.begin(), table.end(), 0u);
            mx::array in_order = mx::contiguous(mx::take(p.pool, mx::array(order.data(), {pages_n}, mx::uint32), 0));
            // Scattered: block b in physical page (b * s) mod n.
            uint32_t s = 3;
            const uint32_t n = static_cast<uint32_t>(pages_n);
            while (std::gcd(s, n) != 1) ++s;
            if (s + 2 > n) throw std::runtime_error("paged_r2: no scattering stride for " + std::to_string(n) + " pages");
            std::vector<uint32_t> src(n), stable(static_cast<size_t>(blocks_n));
            for (uint32_t b = 0; b < n; ++b) src[(b * s) % n] = b;
            for (int b = 0; b < blocks_n; ++b) stable[static_cast<size_t>(b)] = (static_cast<uint32_t>(b) * s) % n;
            scat_pool.push_back(mx::contiguous(mx::take(in_order, mx::array(src.data(), {pages_n}, mx::uint32), 0)));
            scat_table.push_back(mx::array(stable.data(), {blocks_n}, mx::uint32));
            scat_runs.push_back(rt::paged_runs_from_block_table(stable, static_cast<uint32_t>(ctx), w));
            adj_runs.push_back(rt::paged_runs_from_block_table(table, static_cast<uint32_t>(ctx), w));
            adj_pool.push_back(in_order);
            adj_table.push_back(mx::array(table.data(), {blocks_n}, mx::uint32));
            mx::eval({scat_pool.back(), scat_table.back()});
            mx::eval({adj_pool.back(), adj_table.back()});
        }
        const auto flat = build_paged_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1),
                                           static_cast<uint32_t>(ctx + 1), kSlot);
        BuiltPool flat_one{mx::contiguous(mx::slice(flat.pool, {flat.pool.shape(0) - 1, 0},
                                                    {flat.pool.shape(0), flat.pool.shape(1)})),
                           mx::zeros({1}, mx::uint32), flat.page_tokens, flat.page_floats, flat.slot_base};
        const auto q = cut(t.q_all, ctx, ctx + 1), nk = cut(t.k_all, ctx, ctx + 1), nv = cut(t.v_all, ctx, ctx + 1);
        const auto q4 = mx::reshape(q, {1, t.Hq, 1, t.D});
        const auto k4 = mx::contiguous(mx::reshape(cut(t.k_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        const auto v4 = mx::contiguous(mx::reshape(cut(t.v_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        mx::eval({flat_one.pool, flat_one.block_table, q, nk, nv, q4, k4, v4});

        std::vector<rt::PagedKvView> views;
        views.reserve(2 * widths.size());
        std::vector<std::pair<std::string, std::function<mx::array()>>> arms;
        for (size_t i = 0; i < widths.size(); ++i) {
            const uint32_t w = widths[i];
            views.push_back({&scat_pool[i], &scat_table[i], static_cast<uint32_t>(ctx), w, floats[i], kSlot});
            views.push_back({&adj_pool[i], &adj_table[i], static_cast<uint32_t>(ctx), w, floats[i], kSlot});
        }
        std::vector<rt::PagedRunsView> rviews;
        rviews.push_back({&scat_pool[0], &scat_runs[0], static_cast<uint32_t>(ctx), widths[0], floats[0], kSlot});
        rviews.push_back({&adj_pool[0], &adj_runs[0], static_cast<uint32_t>(ctx), widths[0], floats[0], kSlot});
        if (adj_runs[0].size() != 1 || scat_runs[0].size() != static_cast<size_t>((ctx + 15) / 16)) {
            std::fprintf(stderr, "REFUSED ctx=%d: runs are %zu adjacent, %zu scattered\n", ctx, adj_runs[0].size(), scat_runs[0].size());
            return 1;
        }
        std::printf("RUNS ctx=%d adjacent=%zu scattered=%zu\n", ctx, adj_runs[0].size(), scat_runs[0].size());
        const auto* vs = &views[0];
        const auto* va = &views[1];
        const auto* rs = &rviews[0];
        const auto* ra = &rviews[1];
        arms.push_back({"A_scat", [&, vs] { return rt::paged_sdpa(q, nk, nv, *vs, t.scale, sel); }});
        arms.push_back({"A_adj", [&, va] { return rt::paged_sdpa(q, nk, nv, *va, t.scale, sel); }});
        arms.push_back({"R2_scat", [&, rs] { return rt::paged_sdpa_runs(q, nk, nv, *rs, t.scale, sel); }});
        arms.push_back({"R2_adj", [&, ra] { return rt::paged_sdpa_runs(q, nk, nv, *ra, t.scale, sel); }});
        arms.push_back({"C", [&] { return contiguous_sdpa(q, nk, nv, flat_one, static_cast<uint32_t>(ctx + 1), t.scale, sel.blocks, 4); }});
        arms.push_back({"B", [&] { return mx::fast::scaled_dot_product_attention(q4, k4, v4, t.scale, -1, ""); }});

        const auto want = to_bf16_bits(mx::reshape(arms.back().second(), {t.Hq, 1, t.D}));
        for (const auto& [name, make] : arms) {
            if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want) {
                std::fprintf(stderr, "PARITY-FAIL ctx=%d arm=%s\n", ctx, name.c_str());
                return 1;
            }
            std::printf("PARITY-OK ctx=%d arm=%s blocks=%d\n", ctx, name.c_str(), sel.blocks);
        }
        {
            // Planted faults: a run one token off and a missing run must be refused by name.
            int refused = 0;
            auto expect_refused = [&](std::vector<rt::PagedRun> bad, const char* needle, const char* what) {
                const rt::PagedRunsView bv{&scat_pool[0], &bad, static_cast<uint32_t>(ctx), widths[0], floats[0], kSlot};
                try {
                    (void)rt::paged_sdpa_runs(q, nk, nv, bv, t.scale, sel);
                } catch (const std::invalid_argument& e) {
                    if (std::string(e.what()).find(needle) != std::string::npos) {
                        ++refused;
                        std::printf("REFUSED-AS-PLANTED ctx=%d %s: %s\n", ctx, what, e.what());
                        return;
                    }
                    throw std::runtime_error(std::string("planted fault refused for another reason: ") + e.what());
                }
                throw std::runtime_error(std::string("planted fault was not refused: ") + what);
            };
            auto r = scat_runs[0];
            r.back().length += 1;
            expect_refused(r, "past ctx", "last run one token long");
            r = scat_runs[0];
            r[0].first = 1;
            expect_refused(r, "first must be 0", "first run one token late");
            r = scat_runs[0];
            r.erase(r.begin() + 1);
            expect_refused(r, "leaves a gap", "missing run");
            std::printf("FAULTS ctx=%d refused=%d of 3\n", ctx, refused);
        }
        std::fflush(stdout);
        if (gates_only) continue;
        for (int w = 0; w < kWarm; ++w) for (const auto& a : arms) time_step(a.second);
        const int n = static_cast<int>(arms.size());
        for (int r = 0; r < kRounds; ++r) {
            for (int i = 0; i < n; ++i) {
                // Each round starts one arm later, and odd rounds run backwards.
                const int at = ((r % 2 == 0 ? i : n - 1 - i) + r) % n;
                const auto s = time_step(arms[static_cast<size_t>(at)].second);
                csv << ctx << ',' << arms[static_cast<size_t>(at)].first << ',' << r << ',' << s.wall << ','
                    << s.build << ',' << s.encode << ',' << s.queue << ',' << s.gpu << ',' << s.tail << ','
                    << s.buffers << '\n';
            }
        }
        std::printf("TIMED ctx=%d arms=%d rounds=%d\n", ctx, n, kRounds);
        std::fflush(stdout);
    }
    std::printf("DONE\n");
    return 0;
}
