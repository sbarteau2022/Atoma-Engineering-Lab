// Provenance: written in this repository, 2026-12-17, for packet J-3 (diagnostic only: where a
// one-run paged read loses to the flat read C). Copied from scripts/bench/paged_r2.mm (unchanged),
// helpers kept, arms replaced. No sandbox/*/MANIFEST.sha256 lists this file. Consumer:
// scripts/bench/paged_gap.sh. MEASURED; decides nothing and registers nothing (PR-PAGED-3 is
// closed on the M1 by R-039).
//
// Arms at ctx cached tokens and one new token, same q, same K/V values, same two-pass selection:
//   C       the two-pass kernels, K/V in one flat run, address lane + i * row_stride, one loop to N
//   R2_adj  rt::paged_sdpa_runs, pages of 16 in order (one run)
//   B       mx::fast::scaled_dot_product_attention on contiguous K/V
//   G1      layout only: C's kernel (no branch, no table, no cursor, one loop to N) on a paged
//           adjacent pool of all N tokens, pages of 16 (K then V per page); address
//           (i / 16) * page_floats + lane + (i % 16) * row_stride, 16 a compile-time constant
//   G2      split only: R2's kernel with the cursor removed, on the flat pool: cached keys
//           [0, ctx) in the unrolled loop at lane + i * row_stride, the new key from new_k after it
//   G3      G1 with pages of 1024 (K and V blocks interleaved every 1,024 tokens)
// Every arm must equal B byte for byte (bf16) before any timing of a cell.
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
    if (dev == nil) throw std::runtime_error("paged_gap: no Metal device");
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
    if (m == nullptr) throw std::runtime_error("paged_gap: command buffer has no commit");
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
    if (work.empty()) throw std::runtime_error("paged_gap: no GPU interval was recorded");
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
            throw std::logic_error("paged_gap: the address function has changed shape");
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


// C's kernel with the address function replaced by the paged-adjacent form, page size PG.
const std::string& paged_flat_header(int pg) {
    static std::map<int, std::string> cache;
    auto it = cache.find(pg);
    if (it != cache.end()) return it->second;
    std::string h(rt::kHeader);
    const auto a = h.find("  if (i < ctx) {");
    const auto b = h.rfind('}');
    if (a == std::string::npos || b == std::string::npos || b <= a) {
        throw std::logic_error("paged_gap: the address function has changed shape");
    }
    const std::string p = std::to_string(pg) + "u";
    h.replace(a, b - a, "  return pool + ((uint(i) / " + p + ") * uint(page_floats) + uint(lane_base) + (uint(i) % " + p +
                            ") * uint(row_stride));\n");
    return cache.emplace(pg, h).first->second;
}

mx::array g1_sdpa(const mx::array& q, const mx::array& nk, const mx::array& nv, const mx::array& pool,
                  uint32_t page_floats, uint32_t pg, uint32_t N, float scale, int blocks) {
    static std::map<uint32_t, mx::fast::CustomKernelFunction> ks;
    auto it = ks.find(pg);
    if (it == ks.end()) {
        it = ks.emplace(pg, mx::fast::metal_kernel(
                                "gap_g1_p" + std::to_string(pg),
                                {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
                                {"partials", "sums", "maxs"}, rt::kVec2p1, paged_flat_header(static_cast<int>(pg))))
                 .first;
    }
    const int Hq = q.shape(0), L = 1, D = q.shape(2), Hkv = nk.shape(0), gqa = Hq / Hkv;
    const uint32_t meta_vals[8] = {N, N, pg, page_floats, 64u, static_cast<uint32_t>(Hkv), 1u, static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const auto p1 = it->second({q, pool, nk, nv, mx::zeros({1}, mx::uint32), meta, sc},
                               {mx::Shape{Hq * blocks * D}, mx::Shape{Hq * blocks}, mx::Shape{Hq * blocks}},
                               {mx::bfloat16, mx::float32, mx::float32}, {Hkv * rt::kLanes, gqa, blocks * L},
                               {rt::kLanes, gqa, L},
                               {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks},
                                {"DO_CAUSAL", false}, {"PT", 0}},
                               std::nullopt, false, {});
    const int threads = rt::kLanes * rt::kPass2Simds;
    return rt::vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16},
                               {Hq * threads, L, 1}, {threads, 1, 1},
                               {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt, false, {})[0];
}

// R2's kernel source with the run cursor removed: flat address lane + i * row_stride.
const std::string& g2_source() {
    static const std::string src = [] {
        std::string s(rt::kVec2p1Runs);
        auto cut = [&](const std::string& from, const std::string& to, const std::string& with) {
            const auto a = s.find(from);
            const auto b = a == std::string::npos ? a : s.find(to, a);
            if (a == std::string::npos || b == std::string::npos) {
                throw std::logic_error("paged_gap: R2 kernel source has changed shape near: " + from);
            }
            s.replace(a, b + to.size() - a, with);
        };
        cut("      while (ii >= run_end) {", "* row_stride;\n", "      kofs[t] = k_lane + uint(ii) * row_stride;\n");
        cut("        while (i >= run_end) {", "* row_stride;\n", "        const uint ko = k_lane + uint(i) * row_stride;\n");
        if (s.find("run_end) {") != std::string::npos) throw std::logic_error("paged_gap: a cursor loop is left in G2");
        return s;
    }();
    return src;
}

mx::array g2_sdpa(const mx::array& q, const mx::array& nk, const mx::array& nv, const BuiltPool& flat,
                  uint32_t ctx, float scale, int blocks) {
    static const auto k = mx::fast::metal_kernel(
        "gap_g2", {"q", "kv_pool", "new_k", "new_v", "runs", "meta", "scale"}, {"partials", "sums", "maxs"},
        g2_source());
    const int Hq = q.shape(0), L = 1, D = q.shape(2), Hkv = nk.shape(0), gqa = Hq / Hkv;
    const uint32_t meta_vals[8] = {ctx + 1, ctx, flat.page_tokens, flat.page_floats, flat.slot_base,
                                   static_cast<uint32_t>(Hkv), 1u, static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const uint32_t runs_vals[3] = {0u, ctx, 0u};
    mx::array runs(runs_vals, mx::Shape{3}, mx::uint32);
    const auto p1 = k({q, flat.pool, nk, nv, runs, meta, sc},
                      {mx::Shape{Hq * blocks * D}, mx::Shape{Hq * blocks}, mx::Shape{Hq * blocks}},
                      {mx::bfloat16, mx::float32, mx::float32}, {Hkv * rt::kLanes, gqa, blocks * L},
                      {rt::kLanes, gqa, L},
                      {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks},
                       {"DO_CAUSAL", false}, {"PT", static_cast<int>(flat.page_tokens)}},
                      std::nullopt, false, {});
    const int threads = rt::kLanes * rt::kPass2Simds;
    return rt::vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16},
                               {Hq * threads, L, 1}, {threads, 1, 1},
                               {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt, false, {})[0];
}

// A pool of `tokens` tokens in pages of pg, block b in page b (build_paged_pool reverses; undo it).
struct InOrder {
    mx::array pool;
    mx::array table;
    std::vector<uint32_t> table_host;
    uint32_t page_floats;
};
InOrder in_order_pool(const mx::array& k, const mx::array& v, uint32_t pg, uint32_t slot) {
    const auto p = build_paged_pool(k, v, pg, slot);
    const int blocks_n = p.block_table.shape(0), pages_n = p.pool.shape(0);
    std::vector<uint32_t> order(static_cast<size_t>(pages_n)), table(static_cast<size_t>(blocks_n));
    for (int i = 0; i < pages_n; ++i) order[static_cast<size_t>(i)] = static_cast<uint32_t>(pages_n - 1 - i);
    std::iota(table.begin(), table.end(), 0u);
    InOrder r{mx::contiguous(mx::take(p.pool, mx::array(order.data(), {pages_n}, mx::uint32), 0)),
              mx::array(table.data(), {blocks_n}, mx::uint32), table, p.page_floats};
    mx::eval({r.pool, r.table});
    return r;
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
    hook_commit();
    const std::string arch = std::get<std::string>(mx::device_info(mx::Device::gpu).at("architecture"));
    const auto t = load_real_layer3(model, load_token_ids(ids_path));
    std::ofstream csv;
    if (!gates_only) {
        csv.open(out_csv);
        if (!csv) throw std::runtime_error("paged_gap: cannot open " + out_csv);
        csv << "ctx,arm,round,wall_us,build_us,encode_us,queue_us,gpu_us,tail_us,buffers\n";
    }
    std::printf("arch=%s warmup=%d rounds=%d\n", arch.c_str(), kWarm, kRounds);

    for (int ctx : {8192, 32768}) {
        const auto sel = rt::paged_sdpa_select(arch, ctx + 1, t.Hq, t.Hkv, 1, t.D);
        if (sel.kind != rt::PagedSdpaSelect::kVector2Pass) {
            std::fprintf(stderr, "REFUSED ctx=%d: not the two-pass kernel %s\n", ctx, sel.refusal.c_str());
            return 1;
        }
        auto cut = [&](const mx::array& a, int from, int to) {
            return mx::contiguous(mx::slice(a, {0, from, 0}, {a.shape(0), to, t.D}));
        };
        const uint32_t N = static_cast<uint32_t>(ctx + 1);
        // R2_adj: pages of 16 in order holding [0, ctx).
        const auto r2pool = in_order_pool(cut(t.k_all, 0, ctx), cut(t.v_all, 0, ctx), 16, kSlot);
        const auto r2runs = rt::paged_runs_from_block_table(r2pool.table_host, static_cast<uint32_t>(ctx), 16);
        if (r2runs.size() != 1) throw std::runtime_error("paged_gap: adjacent pool is not one run");
        const rt::PagedRunsView r2view{&r2pool.pool, &r2runs, static_cast<uint32_t>(ctx), 16, r2pool.page_floats, kSlot};
        // G1 and G3: pages of 16 and 1024 in order holding all N tokens.
        const auto g1pool = in_order_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), 16, kSlot);
        const auto g3pool = in_order_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), 1024, kSlot);
        // C and G2: one flat page of N tokens.
        const auto flat = build_paged_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), N, kSlot);
        BuiltPool flat_one{mx::contiguous(mx::slice(flat.pool, {flat.pool.shape(0) - 1, 0},
                                                    {flat.pool.shape(0), flat.pool.shape(1)})),
                           mx::zeros({1}, mx::uint32), flat.page_tokens, flat.page_floats, flat.slot_base};
        const auto q = cut(t.q_all, ctx, ctx + 1), nk = cut(t.k_all, ctx, ctx + 1), nv = cut(t.v_all, ctx, ctx + 1);
        const auto q4 = mx::reshape(q, {1, t.Hq, 1, t.D});
        const auto k4 = mx::contiguous(mx::reshape(cut(t.k_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        const auto v4 = mx::contiguous(mx::reshape(cut(t.v_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        mx::eval({flat_one.pool, flat_one.block_table, q, nk, nv, q4, k4, v4});

        const std::vector<std::pair<std::string, std::function<mx::array()>>> arms{
            {"C", [&] { return contiguous_sdpa(q, nk, nv, flat_one, N, t.scale, sel.blocks, 4); }},
            {"R2_adj", [&] { return rt::paged_sdpa_runs(q, nk, nv, r2view, t.scale, sel); }},
            {"G1", [&] { return g1_sdpa(q, nk, nv, g1pool.pool, g1pool.page_floats, 16, N, t.scale, sel.blocks); }},
            {"G2", [&] { return g2_sdpa(q, nk, nv, flat_one, static_cast<uint32_t>(ctx), t.scale, sel.blocks); }},
            {"G3", [&] { return g1_sdpa(q, nk, nv, g3pool.pool, g3pool.page_floats, 1024, N, t.scale, sel.blocks); }},
            {"B", [&] { return mx::fast::scaled_dot_product_attention(q4, k4, v4, t.scale, -1, ""); }},
        };
        const auto want = to_bf16_bits(mx::reshape(arms.back().second(), {t.Hq, 1, t.D}));
        for (const auto& [name, make] : arms) {
            if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want) {
                std::fprintf(stderr, "PARITY-FAIL ctx=%d arm=%s\n", ctx, name.c_str());
                return 1;
            }
            std::printf("PARITY-OK ctx=%d arm=%s blocks=%d\n", ctx, name.c_str(), sel.blocks);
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
