// Provenance: written in this repository, 2026-12-18, for PR-PAGED-5 (ONE_MIND.md section 6, frozen
// 2026-12-17): the M1 sitting of arm W(P). The clock and the C arm are copied from
// scripts/bench/paged_page_sweep.mm (unchanged but for the error prefix); W's read is the shipped
// two-pass kernel (rt::kVec2p1, native/rt/rt_paged_sdpa.cpp, unchanged) with its address function
// replaced, as packet J-3's G1 did in scripts/bench/paged_gap.mm. The host side of W (target, checks,
// the host copy it must equal, the scattered order) is native/rt/rt_paged_write_first.h. No
// sandbox/*/MANIFEST.sha256 lists this file. Consumer: scripts/bench/paged5_w.sh.
//
// Arms at ctx cached tokens and one new token (N = ctx + 1 keys), same q, same K/V values, same
// two-pass selection (paged_sdpa_select at N):
//   W<P>_<layout>      the candidate. One step: the GPU write of the new token's K and V into its slot
//                      of its page, in place in the pool, then the shipped two-pass kernel with the address
//                      bt[i / P] * page_floats + lane_base + (i % P) * row_stride for every i in [0, N),
//                      P a compile-time constant, no new_k/new_v input. P in {16, 64}; W64 decides.
//   Wread<P>_<layout>  diagnostic, decides nothing: W's read alone on the pool that already holds the new
//                      token. W against it gives the write's share of the step, which the block reports.
//   A_<layout>         the shipped rt::paged_sdpa at P = 64 (cached keys from the pool, the new one from
//                      new_k/new_v), on W64's pool and table; reference only.
//   C                  the flat floor: the same kernels on one flat run of K/V, no block table.
//   B                  mx::fast::scaled_dot_product_attention on contiguous K/V.
// Layouts: adj, block b in page b; scat, block b in page (b * s) mod n (PR-PAGED-3's stride, n the pool's
// pages, blocks plus four unreferenced NaN pages). The new token's page is the last block's page.
//
// Before any timing of a cell, in this order: the two planted faults (a wrong slot, a block table one
// page short) are refused by name before launch; the pools are uploaded and the new token's slot is
// checked to hold NaN; B is run; every arm is run once and must equal B byte for byte (bf16), W first,
// so W's read has NaN in the slot unless its write came first; after W's step the whole pool must equal
// the host copy's pool; a second W step must give the same bytes and leave the pool unchanged. After the
// timed rounds of a cell every arm is checked against B again and every W pool against the host copy's
// (review paged-w-R15 F2).
// Anything else prints PARITY-FAIL, POOL-FAIL, REPEAT-FAIL or FAULT-NOT-REFUSED and the run stops.
#define main bench_paged_sdpa_main
#include "../../native/rt/tests/bench_paged_sdpa.cpp"
#undef main
#include "../../native/rt/rt_paged_sdpa.cpp"
#include "../../native/rt/rt_paged_write_first.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <time.h>

#include <atomic>
#include <functional>
#include <map>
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
    if (dev == nil) throw std::runtime_error("paged5_w: no Metal device");
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
    if (m == nullptr) throw std::runtime_error("paged5_w: command buffer has no commit");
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
    if (work.empty()) throw std::runtime_error("paged5_w: no GPU interval was recorded");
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
            throw std::logic_error("paged5_w: the address function has changed shape");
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

// ---- W ---------------------------------------------------------------------------------------------

// W's address function: every key i in [0, N) is in the pool, through the block table; PT is the
// compile-time page size. No branch on i and no new_k/new_v. The parameters W does not use are kept so
// the call sites of the shipped kernel stay as they are but for the removed new_k/new_v argument.
const char* kWHeader = R"METAL(
template <typename T, int PT, typename BT>
METAL_FUNC const device T* paged5_w_kv(const device T* pool, BT bt, int i, int kvh, int ctx, int P,
                                       int page_floats, int lane_base, int row_stride, int L, int D) {
  static_assert(PT > 0, "W compiles the page size as a constant");
  (void)kvh; (void)ctx; (void)P; (void)L; (void)D;
  const uint ui = uint(i);
  return pool + (uint(bt[ui / uint(PT)]) * uint(page_floats) + uint(lane_base) + (ui % uint(PT)) * uint(row_stride));
}
)METAL";

// The shipped first pass with its four K/V address calls pointed at W's function and new_k/new_v gone.
const std::string& w_pass1_source() {
    static const std::string src = [] {
        std::string s(rt::kVec2p1);
        auto swap_all = [&](const std::string& from, const std::string& to, int want) {
            int n = 0;
            for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) {
                s.replace(at, from.size(), to);
                ++n;
            }
            if (n != want) {
                throw std::logic_error("paged5_w: the shipped first pass has changed shape: " + std::to_string(n) +
                                       " calls of '" + from + "', expected " + std::to_string(want));
            }
        };
        swap_all("rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table,", "paged5_w_kv<T, PT>(kv_pool, block_table,", 2);
        swap_all("rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table,", "paged5_w_kv<T, PT>(kv_pool, block_table,", 2);
        for (const char* gone : {"new_k", "new_v", "rt_paged_kv_fast"}) {
            if (s.find(gone) != std::string::npos) {
                throw std::logic_error(std::string("paged5_w: W's first pass still names ") + gone);
            }
        }
        return s;
    }();
    return src;
}

const mx::fast::CustomKernelFunction& w_read_kernel() {
    static const auto k = mx::fast::metal_kernel("paged5_w_2pass_1", {"q", "kv_pool", "block_table", "meta", "scale"},
                                                 {"partials", "sums", "maxs"}, w_pass1_source(), kWHeader);
    return k;
}

// W's write: the new token's K and V rows into row dst[1] of page dst[0], in place in the pool, at the
// offsets the host copy uses (rt_paged_write_first.h, wf_k_row and wf_v_row). meta passes through to
// the read, which takes it from here: the read depends on this kernel, so MLX runs it after the write
// with a buffer barrier between them. meta: [N, ctx, P, page_floats, slot_base, Hkv, L, gqa].
// The pool is an MLX input written through const_cast: the bench's form only, for timing and parity.
// A served write-first writes into a buffer the engine owns or through an op whose output is the pool
// (review evidence/review/paged-w-R15.txt, F1).
const char* kWWrite = R"METAL(
  const uint t = thread_position_in_grid.x;
  if (t < 8) {
    meta_out[t] = meta[t];
  }
  const uint hd = uint(meta[5]) * uint(D);
  if (t < hd) {
    device bfloat16_t* pool = const_cast<device bfloat16_t*>(kv_pool);
    const uint k_row = uint(dst[0]) * uint(meta[3]) + uint(meta[4]) + uint(dst[1]) * hd;
    pool[k_row + t] = new_k[t];
    pool[k_row + uint(meta[2]) * hd + t] = new_v[t];
  }
)METAL";

const mx::fast::CustomKernelFunction& w_write_kernel() {
    // ensure_row_contiguous off: the pool must be the caller's buffer, never a copy (make_w checks it is
    // row-contiguous; a copy would take the write and the pool check would fail).
    static const auto k = mx::fast::metal_kernel("paged5_w_write", {"kv_pool", "new_k", "new_v", "dst", "meta"},
                                                 {"meta_out"}, kWWrite, "", false);
    return k;
}

struct WArm {
    const mx::array* pool = nullptr;
    mx::array table = mx::array(0u);
    rt::WriteFirstGeometry geom;
    rt::WriteFirstTarget target;
    uint32_t N = 0;
    int Hq = 0, Hkv = 0, D = 0, gqa = 0, blocks = 0;
    int write_threads = 0, write_group = 0;
    float scale = 0;
};

std::vector<std::pair<std::string, mx::fast::TemplateArg>> w_read_templ(const WArm& w) {
    return {{"T", mx::bfloat16}, {"D", w.D}, {"V", w.D}, {"TK", 4}, {"BLOCKS", w.blocks},
            {"DO_CAUSAL", false}, {"PT", static_cast<int>(w.geom.page_tokens)}};
}

// One W step (write then read) or, with write false, the read alone. The meta and target arrays are
// made per call, as rt::paged_sdpa makes its meta.
mx::array w_step(const WArm& w, const mx::array& q, const mx::array& nk, const mx::array& nv, bool write) {
    const uint32_t meta_vals[8] = {w.N, w.N, w.geom.page_tokens, w.geom.page_floats, w.geom.slot_base,
                                   static_cast<uint32_t>(w.Hkv), 1u, static_cast<uint32_t>(w.gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&w.scale, mx::Shape{1}, mx::float32);
    if (write) {
        const uint32_t dst_vals[2] = {w.target.page, w.target.slot};
        mx::array dst(dst_vals, mx::Shape{2}, mx::uint32);
        meta = w_write_kernel()({*w.pool, nk, nv, dst, meta}, {mx::Shape{8}}, {mx::uint32},
                                {w.write_threads, 1, 1}, {w.write_group, 1, 1}, {{"D", w.D}}, std::nullopt,
                                false, {})[0];
    }
    const auto p1 = w_read_kernel()({q, *w.pool, w.table, meta, sc},
                                    {mx::Shape{w.Hq * w.blocks * w.D}, mx::Shape{w.Hq * w.blocks},
                                     mx::Shape{w.Hq * w.blocks}},
                                    {mx::bfloat16, mx::float32, mx::float32}, {w.Hkv * rt::kLanes, w.gqa, w.blocks},
                                    {rt::kLanes, w.gqa, 1}, w_read_templ(w), std::nullopt, false, {});
    const int threads = rt::kLanes * rt::kPass2Simds;
    return rt::vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{w.Hq, 1, w.D}}, {mx::bfloat16},
                               {w.Hq * threads, 1, 1}, {threads, 1, 1},
                               {{"T", mx::bfloat16}, {"D", w.D}, {"BLOCKS", w.blocks}}, std::nullopt, false, {})[0];
}

// Every check before W's first launch; throws by name (std::invalid_argument). The planted faults come
// through here and must be refused.
WArm make_w(const mx::array& pool, const std::vector<uint32_t>& bt, const rt::WriteFirstGeometry& g, uint32_t ctx,
            const rt::WriteFirstTarget& target, const mx::array& q, const mx::array& nk, const mx::array& nv,
            float scale, const rt::PagedSdpaSelect& sel) {
    if (pool.ndim() != 2 || pool.dtype() != mx::bfloat16 || !pool.flags().row_contiguous ||
        static_cast<uint32_t>(pool.shape(1)) != g.page_floats) {
        throw std::invalid_argument("paged write-first: the pool is not a row-contiguous bf16 [pages, page_floats]");
    }
    rt::wf_check(g, bt, static_cast<uint32_t>(pool.shape(0)), ctx, target);
    if (sel.kind != rt::PagedSdpaSelect::kVector2Pass || sel.blocks <= 0 || sel.blocks % 32 != 0) {
        throw std::invalid_argument("paged write-first: W is the two-pass kernel; the selection is not");
    }
    if (q.ndim() != 3 || q.shape(1) != 1 || nk.shape() != nv.shape() || nk.ndim() != 3 || nk.shape(1) != 1 ||
        static_cast<uint32_t>(nk.shape(0)) != g.kv_heads || static_cast<uint32_t>(nk.shape(2)) != g.head_dim ||
        q.shape(2) != nk.shape(2) || q.shape(0) % nk.shape(0) != 0 || q.dtype() != mx::bfloat16 ||
        nk.dtype() != mx::bfloat16 || nv.dtype() != mx::bfloat16) {
        throw std::invalid_argument("paged write-first: q [Hq,1,D], new K/V [Hkv,1,D] bf16 do not match the pool");
    }
    WArm w;
    w.pool = &pool;
    w.table = mx::array(bt.data(), mx::Shape{static_cast<int>(bt.size())}, mx::uint32);
    w.geom = g;
    w.target = target;
    w.N = ctx + 1;
    w.Hq = q.shape(0);
    w.Hkv = nk.shape(0);
    w.D = q.shape(2);
    w.gqa = w.Hq / w.Hkv;
    w.blocks = sel.blocks;
    w.scale = scale;
    const int hd = w.Hkv * w.D;
    w.write_threads = std::max(hd, 8);
    w.write_group = std::min(w.write_threads, 256);
    mx::eval({w.table});
    // The launch limits the shipped path checks, read from the pipelines.
    const uint32_t mv[8] = {w.N, w.N, g.page_tokens, g.page_floats, g.slot_base, static_cast<uint32_t>(w.Hkv), 1u,
                            static_cast<uint32_t>(w.gqa)};
    const mx::array meta(mv, mx::Shape{8}, mx::uint32), sc(&w.scale, mx::Shape{1}, mx::float32);
    const uint32_t dv[2] = {target.page, target.slot};
    const mx::array dst(dv, mx::Shape{2}, mx::uint32);
    const auto wl = rt::pipeline_maximum("paged5_w_write", w_write_kernel(), {pool, nk, nv, dst, meta},
                                         {mx::Shape{8}}, {mx::uint32}, {{"D", w.D}});
    if (w.write_group > wl.maximum) {
        throw std::invalid_argument("paged write-first: write threadgroup " + std::to_string(w.write_group) +
                                    " above its pipeline maximum " + std::to_string(wl.maximum));
    }
    const auto rl = rt::pipeline_maximum(
        "paged5_w_read", w_read_kernel(), {q, pool, w.table, meta, sc},
        {mx::Shape{w.Hq * w.blocks * w.D}, mx::Shape{w.Hq * w.blocks}, mx::Shape{w.Hq * w.blocks}},
        {mx::bfloat16, mx::float32, mx::float32}, w_read_templ(w));
    if (rt::kLanes * w.gqa > rl.maximum) {
        throw std::invalid_argument("paged write-first: read threadgroup above its pipeline maximum " +
                                    std::to_string(rl.maximum));
    }
    const int p2 = rt::pass2_maximum(w.D, w.blocks);
    if (rt::kLanes * rt::kPass2Simds > p2) {
        throw std::invalid_argument(rt::pass2_order_refusal("paged write-first", w.D, w.blocks, p2));
    }
    return w;
}

// The pool as the GPU holds it now.
const uint16_t* pool_bits(const mx::array& pool) {
    mx::synchronize();
    return reinterpret_cast<const uint16_t*>(pool.data<mx::bfloat16_t>());
}

// First element where the device pool and the host pool differ, or -1.
int64_t first_difference(const mx::array& pool, const std::vector<uint16_t>& host) {
    const uint16_t* p = pool_bits(pool);
    if (pool.size() != host.size()) return 0;
    for (size_t e = 0; e < host.size(); ++e) {
        if (p[e] != host[e]) return static_cast<int64_t>(e);
    }
    return -1;
}

// One paged pool of W: its layout, its table, the device pool and the host pool it must equal.
struct WPool {
    uint32_t P;
    std::string layout;
    rt::WriteFirstGeometry geom;
    std::vector<uint32_t> bt;
    uint32_t pages, stride;
    rt::WriteFirstTarget target;
    std::vector<uint16_t> host;  // before W's first step: the cached tokens; after: plus the host copy's write
    mx::array pool = mx::array(0u);
    std::string after_sha;  // SHA-256 of the host copy's pool, for the check after the timed rounds
};

}  // namespace

int run(int argc, char** argv) {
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
    constexpr uint32_t kSlot = 64, kTail = 32;  // as bench_paged_sdpa.cpp's build_paged_pool
    constexpr uint16_t kNaN = 0x7FC0u;
    const std::vector<uint32_t> widths{16, 64};
    hook_commit();
    const std::string arch = std::get<std::string>(mx::device_info(mx::Device::gpu).at("architecture"));
    const auto t = load_real_layer3(model, load_token_ids(ids_path));
    std::ofstream csv;
    if (!gates_only) {
        csv.open(out_csv);
        if (!csv) throw std::runtime_error("paged5_w: cannot open " + out_csv);
        csv << "ctx,arm,round,wall_us,build_us,encode_us,queue_us,gpu_us,tail_us,buffers\n";
    }
    std::printf("arch=%s warmup=%d rounds=%d\n", arch.c_str(), kWarm, kRounds);
    // A failed check prints one line and the run stops (scripts/bench/paged5_w.sh keeps stderr in the log too).
    auto stop = [](const char* what, int ctx, const std::string& arm, const std::string& detail) {
        std::printf("%s ctx=%d arm=%s %s\n", what, ctx, arm.c_str(), detail.c_str());
        std::fflush(stdout);
        return 1;
    };

    for (int ctx : {4096, 8192, 16384, 32768}) {
        const uint32_t N = static_cast<uint32_t>(ctx + 1);
        const auto sel = rt::paged_sdpa_select(arch, static_cast<int>(N), t.Hq, t.Hkv, 1, t.D);
        if (sel.kind != rt::PagedSdpaSelect::kVector2Pass) {
            std::fprintf(stderr, "REFUSED ctx=%d: not the two-pass kernel %s\n", ctx, sel.refusal.c_str());
            return 1;
        }
        auto cut = [&](const mx::array& a, int from, int to) {
            return mx::contiguous(mx::slice(a, {0, from, 0}, {a.shape(0), to, t.D}));
        };
        const auto q = cut(t.q_all, ctx, ctx + 1), nk = cut(t.k_all, ctx, ctx + 1), nv = cut(t.v_all, ctx, ctx + 1);
        mx::eval({q, nk, nv});
        const auto nk_bits = to_bf16_bits(nk), nv_bits = to_bf16_bits(nv);  // [Hkv, 1, D]: row h at h * D
        auto k_bits = to_bf16_bits(cut(t.k_all, 0, ctx)), v_bits = to_bf16_bits(cut(t.v_all, 0, ctx));  // [Hkv, ctx, D]

        // The four W pools: cached tokens [0, ctx) placed by the host copy, the new token's slot NaN.
        std::vector<WPool> pools;
        pools.reserve(2 * widths.size());
        const uint32_t Hkv = static_cast<uint32_t>(t.Hkv), D = static_cast<uint32_t>(t.D);
        for (uint32_t P : widths) {
            const rt::WriteFirstGeometry g{P, kSlot + 2 * P * Hkv * D + kTail, kSlot, Hkv, D};
            const uint32_t blocks = rt::wf_blocks(N, P), n = blocks + 4;
            for (const char* layout_name : {"adj", "scat"}) {
                const std::string layout(layout_name);
                WPool wp{P, layout, g, {}, n, 0, {}, {}, mx::array(0u), {}};
                if (layout == "adj") {
                    wp.bt = rt::wf_adjacent_table(blocks);
                } else {
                    wp.stride = rt::wf_scatter_stride(n);
                    wp.bt = rt::wf_scattered_table(blocks, n);
                }
                wp.target = rt::wf_target(g, wp.bt, static_cast<uint32_t>(ctx));
                wp.host.assign(static_cast<size_t>(n) * g.page_floats, kNaN);
                std::vector<uint16_t> kr(static_cast<size_t>(Hkv) * D), vr(kr.size());
                for (uint32_t tok = 0; tok < static_cast<uint32_t>(ctx); ++tok) {
                    for (uint32_t h = 0; h < Hkv; ++h) {
                        const size_t src = (static_cast<size_t>(h) * ctx + tok) * D;
                        std::memcpy(&kr[static_cast<size_t>(h) * D], &k_bits[src], D * sizeof(uint16_t));
                        std::memcpy(&vr[static_cast<size_t>(h) * D], &v_bits[src], D * sizeof(uint16_t));
                    }
                    rt::wf_write_host(wp.host, g, {wp.bt[tok / P], tok % P}, kr.data(), vr.data());
                }
                wp.pool = mx::array(reinterpret_cast<const mx::bfloat16_t*>(wp.host.data()),
                                    mx::Shape{static_cast<int>(n), static_cast<int>(g.page_floats)}, mx::bfloat16);
                mx::eval({wp.pool});
                std::printf("LAYOUT ctx=%d P=%u layout=%s blocks=%u pages=%u stride=%u new_page=%u new_slot=%u\n", ctx, P,
                            layout.c_str(), blocks, n, wp.stride, wp.target.page, wp.target.slot);
                pools.push_back(std::move(wp));
            }
        }
        std::vector<uint16_t>().swap(k_bits);
        std::vector<uint16_t>().swap(v_bits);

        // Planted faults, refused by name before any launch of the cell.
        for (const auto& wp : pools) {
            const std::string arm = "W" + std::to_string(wp.P) + "_" + wp.layout;
            const auto expect = [&](const char* fault, const char* name, const std::function<void()>& f) {
                try {
                    f();
                } catch (const std::invalid_argument& e) {
                    if (std::string(e.what()).find(name) != std::string::npos) {
                        std::printf("FAULT-REFUSED ctx=%d arm=%s fault=%s reason=\"%s\"\n", ctx, arm.c_str(), fault, e.what());
                        return true;
                    }
                    stop("FAULT-NOT-REFUSED", ctx, arm, std::string("fault=") + fault + " refused for another reason: " + e.what());
                    return false;
                }
                stop("FAULT-NOT-REFUSED", ctx, arm, std::string("fault=") + fault + " was accepted");
                return false;
            };
            const rt::WriteFirstTarget wrong{wp.target.page, (wp.target.slot + 1) % wp.P};
            if (!expect("wrong_slot", rt::kWfWrongSlot,
                        [&] { (void)make_w(wp.pool, wp.bt, wp.geom, static_cast<uint32_t>(ctx), wrong, q, nk, nv, t.scale, sel); }))
                return 1;
            auto short_bt = wp.bt;
            short_bt.pop_back();
            if (!expect("table_one_page_short", rt::kWfTableShort,
                        [&] { (void)make_w(wp.pool, short_bt, wp.geom, static_cast<uint32_t>(ctx), wp.target, q, nk, nv, t.scale, sel); }))
                return 1;
        }

        // The arms. W pools sit in `pools`, whose storage no longer moves.
        std::vector<WArm> warms;
        warms.reserve(pools.size());
        for (const auto& wp : pools) {
            warms.push_back(make_w(wp.pool, wp.bt, wp.geom, static_cast<uint32_t>(ctx), wp.target, q, nk, nv, t.scale, sel));
        }
        const auto flat = build_paged_pool(cut(t.k_all, 0, ctx + 1), cut(t.v_all, 0, ctx + 1), N, kSlot);
        BuiltPool flat_one{mx::contiguous(mx::slice(flat.pool, {flat.pool.shape(0) - 1, 0},
                                                    {flat.pool.shape(0), flat.pool.shape(1)})),
                           mx::zeros({1}, mx::uint32), flat.page_tokens, flat.page_floats, flat.slot_base};
        const auto q4 = mx::reshape(q, {1, t.Hq, 1, t.D});
        const auto k4 = mx::contiguous(mx::reshape(cut(t.k_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        const auto v4 = mx::contiguous(mx::reshape(cut(t.v_all, 0, ctx + 1), {1, t.Hkv, ctx + 1, t.D}));
        mx::eval({flat_one.pool, flat_one.block_table, q4, k4, v4});
        std::vector<rt::PagedKvView> aviews;
        aviews.reserve(2);
        for (size_t i = 0; i < pools.size(); ++i) {
            if (pools[i].P != 64) continue;
            aviews.push_back({&pools[i].pool, &warms[i].table, static_cast<uint32_t>(ctx), 64, pools[i].geom.page_floats, kSlot});
        }
        if (aviews.size() != 2) throw std::logic_error("paged5_w: A needs W64's two pools");

        std::vector<std::pair<std::string, std::function<mx::array()>>> arms;
        for (size_t i = 0; i < pools.size(); ++i) {
            const WArm* w = &warms[i];
            arms.push_back({"W" + std::to_string(pools[i].P) + "_" + pools[i].layout,
                            [&, w] { return w_step(*w, q, nk, nv, true); }});
        }
        for (size_t i = 0; i < pools.size(); ++i) {
            const WArm* w = &warms[i];
            arms.push_back({"Wread" + std::to_string(pools[i].P) + "_" + pools[i].layout,
                            [&, w] { return w_step(*w, q, nk, nv, false); }});
        }
        arms.push_back({"A_adj", [&] { return rt::paged_sdpa(q, nk, nv, aviews[0], t.scale, sel); }});
        arms.push_back({"A_scat", [&] { return rt::paged_sdpa(q, nk, nv, aviews[1], t.scale, sel); }});
        arms.push_back({"C", [&] { return contiguous_sdpa(q, nk, nv, flat_one, N, t.scale, sel.blocks, 4); }});
        arms.push_back({"B", [&] { return mx::fast::scaled_dot_product_attention(q4, k4, v4, t.scale, -1, ""); }});
        if (pools[0].layout != "adj" || pools[1].layout != "scat" || pools[2].layout != "adj" || pools[3].layout != "scat") {
            throw std::logic_error("paged5_w: pools are not in the order the A views assume");
        }

        // Correctness before any timing of the cell.
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto& wp = pools[i];
            const std::string arm = arms[i].first;
            if (const int64_t e = first_difference(wp.pool, wp.host); e >= 0) {
                return stop("POOL-FAIL", ctx, arm, "the uploaded pool differs from the host pool at element " + std::to_string(e));
            }
            for (uint32_t h = 0; h < Hkv; ++h) {
                const uint16_t* p = pool_bits(wp.pool);
                if (p[rt::wf_k_row(wp.geom, wp.target.page, wp.target.slot, h)] != kNaN ||
                    p[rt::wf_v_row(wp.geom, wp.target.page, wp.target.slot, h)] != kNaN) {
                    return stop("POOL-FAIL", ctx, arm, "the new token's slot does not hold NaN before W's first step");
                }
            }
        }
        const auto want = to_bf16_bits(mx::reshape(arms.back().second(), {t.Hq, 1, t.D}));
        for (size_t a = 0; a < arms.size(); ++a) {
            const auto& [name, make] = arms[a];
            if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want) {
                return stop("PARITY-FAIL", ctx, name, "differs from B (bf16 bytes)");
            }
            std::printf("PARITY-OK ctx=%d arm=%s blocks=%d\n", ctx, name.c_str(), sel.blocks);
            if (a >= pools.size()) continue;
            // W's step: the pool now holds the new token's K/V in its slot, equal to the host copy's write.
            auto& wp = pools[a];
            rt::wf_write_host(wp.host, wp.geom, wp.target, nk_bits.data(), nv_bits.data());
            if (const int64_t e = first_difference(wp.pool, wp.host); e >= 0) {
                return stop("POOL-FAIL", ctx, name, "differs from the host copy's pool at element " + std::to_string(e));
            }
            std::printf("POOL-OK ctx=%d arm=%s page=%u slot=%u\n", ctx, name.c_str(), wp.target.page, wp.target.slot);
            if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want || first_difference(wp.pool, wp.host) >= 0) {
                return stop("REPEAT-FAIL", ctx, name, "a second step changed the output or the pool");
            }
            std::printf("REPEAT-OK ctx=%d arm=%s\n", ctx, name.c_str());
            wp.after_sha = sha256_hex(wp.host.data(), wp.host.size() * sizeof(uint16_t));
        }
        for (auto& wp : pools) std::vector<uint16_t>().swap(wp.host);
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
        csv.flush();
        std::printf("TIMED ctx=%d arms=%d rounds=%d\n", ctx, n, kRounds);
        // Review paged-w-R15 F2: a race between W's write and its read would show only as wrong bytes, and
        // the rounds do not look at outputs. So every arm is checked again after them, and every W pool.
        for (const auto& [name, make] : arms) {
            if (to_bf16_bits(mx::reshape(make(), {t.Hq, 1, t.D})) != want) {
                return stop("PARITY-FAIL", ctx, name, "after the timed rounds: differs from B (bf16 bytes)");
            }
            std::printf("PARITY-AFTER-OK ctx=%d arm=%s\n", ctx, name.c_str());
        }
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto& wp = pools[i];
            if (sha256_hex(pool_bits(wp.pool), wp.pool.nbytes()) != wp.after_sha) {
                return stop("POOL-FAIL", ctx, arms[i].first, "after the timed rounds: differs from the host copy's pool");
            }
            std::printf("POOL-AFTER-OK ctx=%d arm=%s\n", ctx, arms[i].first.c_str());
        }
        std::fflush(stdout);
    }
    std::printf("DONE\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::printf("HARNESS-ERROR %s\n", e.what());
        std::fflush(stdout);
        return 1;
    }
}
