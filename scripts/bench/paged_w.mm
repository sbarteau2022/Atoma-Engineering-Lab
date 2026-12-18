// Provenance: written in this repository, 2026-12-17, for PR-PAGED-5 (frozen 2026-12-17, ONE_MIND §6),
// arm W (write-first). Helpers copied from scripts/bench/paged_r2.mm (unchanged). No
// sandbox/*/MANIFEST.sha256 lists this file. Consumer: scripts/bench/paged_w.sh. MEASURED.
//
// Arms at ctx cached tokens and one new token, same q, same K/V values, same two-pass selection:
//   B          mx::fast::scaled_dot_product_attention on contiguous K/V (its read only)
//   C          the flat floor of PR-PAGED-3: one flat run, one loop to N
//   A_adj/scat rt::paged_sdpa at P = 64 (shipped; new K/V read beside the pool), reference only
//   W16_*/W64_* rt::paged_sdpa_write_first at P = 16 and 64: a GPU write of the new token's K/V
//              into its slot of its page, then one loop over all N keys through the block table
// Layouts: adjacent (block b in page b) and scattered (block b in page (b * s) mod n, s >= 3 coprime
// with n, n the pool's pages including its four unreferenced sentinel pages). W's pools hold the
// N-th token's slot as NaN before the gates, so W must write it to pass parity; every timed step
// rewrites the same bytes. Every arm equals B byte for byte (bf16) before any timing of a cell, and
// again after its 30 rounds (F2; a difference voids that context, recorded in postcheck.csv).
//   W64_read_*  reference (F3, decides nothing): W's read kernel alone at P = 64 on a pool whose
//              new slot is already written, no write kernel; W64 minus it is the write's share.
#define main bench_paged_sdpa_main
#include "../../native/rt/tests/bench_paged_sdpa.cpp"
#undef main
#include "../../native/rt/rt_paged_sdpa.cpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <time.h>
#include <limits>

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
    if (dev == nil) throw std::runtime_error("paged_w: no Metal device");
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
    if (m == nullptr) throw std::runtime_error("paged_w: command buffer has no commit");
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
    if (work.empty()) throw std::runtime_error("paged_w: no GPU interval was recorded");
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
            throw std::logic_error("paged_w: the address function has changed shape");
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


// F3 reference (decides nothing): W's read kernel alone, no write kernel, on a pool whose new
// slot is already written. dep is a zero token, so the read runs exactly as in W.
mx::array w_read_only(const mx::array& q, const mx::array& nk, const mx::array& nv, const rt::PagedKvView& kv,
                      float scale, int blocks) {
    const int Hq = q.shape(0), D = q.shape(2), Hkv = nk.shape(0), gqa = Hq / Hkv;
    const uint32_t P = kv.page_tokens, N = kv.ctx + 1;
    const uint32_t meta_vals[8] = {N, N, P, kv.page_floats, kv.slot_base, static_cast<uint32_t>(Hkv), 1u,
                                   static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    static const mx::array dep = [] { auto z = mx::zeros({1}, mx::uint32); mx::eval(z); return z; }();
    const auto p1 = rt::vec2p1_all_kernel()(
        {q, *kv.pool, nk, nv, *kv.block_table, meta, sc, dep},
        {mx::Shape{Hq * blocks * D}, mx::Shape{Hq * blocks}, mx::Shape{Hq * blocks}},
        {mx::bfloat16, mx::float32, mx::float32}, {Hkv * rt::kLanes, gqa, blocks}, {rt::kLanes, gqa, 1},
        {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks}, {"DO_CAUSAL", false},
         {"PT", static_cast<int>(P)}},
        std::nullopt, false, {});
    const int threads = rt::kLanes * rt::kPass2Simds;
    return rt::vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, 1, D}}, {mx::bfloat16}, {Hq * threads, 1, 1},
                               {threads, 1, 1}, {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt,
                               false, {})[0];
}

struct Layouts {
    mx::array adj_pool, adj_table, scat_pool, scat_table;
    uint32_t page_floats;
};

// Both layouts of k/v (all tokens of k/v), pages of w.
Layouts make_layouts(const mx::array& k, const mx::array& v, uint32_t w, uint32_t slot) {
    const auto p = build_paged_pool(k, v, w, slot);
    const int blocks_n = p.block_table.shape(0), pages_n = p.pool.shape(0);
    std::vector<uint32_t> order(static_cast<size_t>(pages_n)), table(static_cast<size_t>(blocks_n));
    for (int i = 0; i < pages_n; ++i) order[static_cast<size_t>(i)] = static_cast<uint32_t>(pages_n - 1 - i);
    std::iota(table.begin(), table.end(), 0u);
    mx::array in_order = mx::contiguous(mx::take(p.pool, mx::array(order.data(), {pages_n}, mx::uint32), 0));
    uint32_t s = 3;
    const uint32_t n = static_cast<uint32_t>(pages_n);
    while (std::gcd(s, n) != 1) ++s;
    if (s + 2 > n) throw std::runtime_error("paged_w: no scattering stride for " + std::to_string(n) + " pages");
    std::vector<uint32_t> src(n), stable(static_cast<size_t>(blocks_n));
    for (uint32_t b = 0; b < n; ++b) src[(b * s) % n] = b;
    for (int b = 0; b < blocks_n; ++b) stable[static_cast<size_t>(b)] = (static_cast<uint32_t>(b) * s) % n;
    Layouts L{in_order, mx::array(table.data(), {blocks_n}, mx::uint32),
              mx::contiguous(mx::take(in_order, mx::array(src.data(), {pages_n}, mx::uint32), 0)),
              mx::array(stable.data(), {blocks_n}, mx::uint32), p.page_floats};
    mx::eval({L.adj_pool, L.adj_table, L.scat_pool, L.scat_table});
    return L;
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
    std::ofstream csv, post;
    if (!gates_only) {
        csv.open(out_csv);
        if (!csv) throw std::runtime_error("paged_w: cannot open " + out_csv);
        csv << "ctx,arm,round,wall_us,build_us,encode_us,queue_us,gpu_us,tail_us,buffers\n";
        post.open(out_csv.substr(0, out_csv.rfind('/') + 1) + "postcheck.csv");
        if (!post) throw std::runtime_error("paged_w: cannot open postcheck.csv beside " + out_csv);
        post << "ctx,postcheck,arms_differing\n";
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
        const uint32_t U = static_cast<uint32_t>(ctx);
        const auto kc = cut(t.k_all, 0, ctx), vc = cut(t.v_all, 0, ctx);
        // W's pools: N tokens, the new token's slot NaN until W writes it.
        const auto nan_row = mx::full({t.Hkv, 1, t.D}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        const auto kw = mx::contiguous(mx::concatenate({kc, nan_row}, 1));
        const auto vw = mx::contiguous(mx::concatenate({vc, nan_row}, 1));
        const auto A = make_layouts(kc, vc, 64, kSlot);
        const auto W16 = make_layouts(kw, vw, 16, kSlot);
        const auto W64 = make_layouts(kw, vw, 64, kSlot);
        const auto R64 = make_layouts(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), 64, kSlot);
        const rt::PagedKvView a_adj{&A.adj_pool, &A.adj_table, U, 64, A.page_floats, kSlot};
        const rt::PagedKvView a_scat{&A.scat_pool, &A.scat_table, U, 64, A.page_floats, kSlot};
        const rt::PagedKvView w16_adj{&W16.adj_pool, &W16.adj_table, U, 16, W16.page_floats, kSlot};
        const rt::PagedKvView w16_scat{&W16.scat_pool, &W16.scat_table, U, 16, W16.page_floats, kSlot};
        const rt::PagedKvView w64_adj{&W64.adj_pool, &W64.adj_table, U, 64, W64.page_floats, kSlot};
        const rt::PagedKvView w64_scat{&W64.scat_pool, &W64.scat_table, U, 64, W64.page_floats, kSlot};
        const rt::PagedKvView r64_adj{&R64.adj_pool, &R64.adj_table, U, 64, R64.page_floats, kSlot};
        const rt::PagedKvView r64_scat{&R64.scat_pool, &R64.scat_table, U, 64, R64.page_floats, kSlot};
        const auto flat = build_paged_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), U + 1, kSlot);
        BuiltPool flat_one{mx::contiguous(mx::slice(flat.pool, {flat.pool.shape(0) - 1, 0},
                                                    {flat.pool.shape(0), flat.pool.shape(1)})),
                           mx::zeros({1}, mx::uint32), flat.page_tokens, flat.page_floats, flat.slot_base};
        const auto q = cut(t.q_all, ctx, ctx + 1), nk = cut(t.k_all, ctx, ctx + 1), nv = cut(t.v_all, ctx, ctx + 1);
        const auto q4 = mx::reshape(q, {1, t.Hq, 1, t.D});
        const auto k4 = mx::contiguous(mx::reshape(cut(t.k_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        const auto v4 = mx::contiguous(mx::reshape(cut(t.v_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        mx::eval({flat_one.pool, flat_one.block_table, q, nk, nv, q4, k4, v4});

        const std::vector<std::pair<std::string, std::function<mx::array()>>> arms{
            {"A_adj", [&] { return rt::paged_sdpa(q, nk, nv, a_adj, t.scale, sel); }},
            {"A_scat", [&] { return rt::paged_sdpa(q, nk, nv, a_scat, t.scale, sel); }},
            {"W16_adj", [&] { return rt::paged_sdpa_write_first(q, nk, nv, w16_adj, U, t.scale, sel); }},
            {"W16_scat", [&] { return rt::paged_sdpa_write_first(q, nk, nv, w16_scat, U, t.scale, sel); }},
            {"W64_adj", [&] { return rt::paged_sdpa_write_first(q, nk, nv, w64_adj, U, t.scale, sel); }},
            {"W64_scat", [&] { return rt::paged_sdpa_write_first(q, nk, nv, w64_scat, U, t.scale, sel); }},
            {"W64_read_adj", [&] { return w_read_only(q, nk, nv, r64_adj, t.scale, sel.blocks); }},
            {"W64_read_scat", [&] { return w_read_only(q, nk, nv, r64_scat, t.scale, sel.blocks); }},
            {"C", [&] { return contiguous_sdpa(q, nk, nv, flat_one, U + 1, t.scale, sel.blocks, 4); }},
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
        {
            // Planted faults: a wrong slot and a block table one page short, refused by name.
            int refused = 0;
            auto expect_refused = [&](const std::function<void()>& f, const char* needle, const char* what) {
                try {
                    f();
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
            expect_refused([&] { (void)rt::paged_sdpa_write_first(q, nk, nv, w64_scat, U + 1, t.scale, sel); },
                           "wrong slot", "write slot one token late");
            const mx::array short_bt = mx::slice(W64.scat_table, {0}, {W64.scat_table.shape(0) - 1});
            const rt::PagedKvView bad{&W64.scat_pool, &short_bt, U, 64, W64.page_floats, kSlot};
            expect_refused([&] { (void)rt::paged_sdpa_write_first(q, nk, nv, bad, U, t.scale, sel); },
                           "block table too short", "block table one page short");
            std::printf("FAULTS ctx=%d refused=%d of 2\n", ctx, refused);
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
        {
            // F2: parity of every arm against B again after the timed rounds; a difference voids
            // this context (a write/read race would show only as wrong bytes).
            const auto want_after = to_bf16_bits(mx::reshape(arms.back().second(), {t.Hq, 1, t.D}));
            int bad = 0;
            for (const auto& [name, make] : arms) {
                if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want_after || want_after != want) {
                    std::printf("PARITY-FAIL-AFTER ctx=%d arm=%s\n", ctx, name.c_str());
                    ++bad;
                }
            }
            post << ctx << ',' << (bad == 0 ? "ok" : "void") << ',' << bad << '\n';
            post.flush();
            std::printf("POSTCHECK ctx=%d %s (%d arms differ)\n", ctx, bad == 0 ? "ok" : "VOID", bad);
        }
        std::fflush(stdout);
    }
    std::printf("DONE\n");
    return 0;
}
