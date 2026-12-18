// Provenance: written in this repository, 2026-12-18, for the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8).
// The timing hook (commit swizzle, GPU intervals summed a step) is the one of scripts/bench/paged_r2.mm, copied.
// No sandbox/*/MANIFEST.sha256 lists this file. Consumer: scripts/bench/qmv_rows_sweep.sh, once a checkpoint.
//
// One checkpoint a process. Every 2-D affine matrix under the text prefix the attach reads is found in the
// safetensors header; matrices of one shape are one case, read through the first of them by name, or through the
// output head when the head has that shape (the embedding table when the checkpoint ties them). Arms, for M in
// {1, 2, 4, 8, 16, 32}:
//   Q1  M separate one-row mx::quantized_matmul calls (each row as served alone: qmv_fast)
//   R   rt::rt_qmv_rows as shipped (native/rt/rt_qmv_rows.h), M at most kQmvRowsMax
//   RU  rt::rt_qmv_rows_ru (native/rt/rt_qmv_rows_ru.h): unpack once, streamed rows, M at most 32
//   X   mx::quantized_matmul with M rows, whatever MLX dispatches; a reference, never judged
// Rows of x: the first 32 ids of --ids, embedded through the checkpoint's own table. A matrix whose input width is
// not the hidden width reads those rows through the checkpoint's matrix [width, hidden] (the first by name), so
// every x is the model's own numbers; a width no matrix produces is refused by name.
// Before any timing: every row of R and RU equals Q1's row byte for byte, else PARITY-FAIL and no timing; X against
// Q1 is recorded; the planted faults (rows 0, rows above the cap, cols not a multiple of 512) are refused by name
// for R and RU. --gates-only stops there and writes no file. The runner runs --gates-only at both widths before it
// starts this process to time; the check here repeats that gate as a defence.
// Timing (PR-LIN-3 "Regime"): a cold pass, then a warm pass, each over every shape. In the cold pass every call, the
// unmeasured ones too, is preceded by its own read of a flush buffer of kFlushBytes (a full reduction, evaluated and
// its value checked), outside the call's timed window; the warm pass has no flush and the same rotation.
#include "rt_qmv_rows.h"
#include "rt_qmv_rows_check.h"
#include "rt_qmv_rows_ru.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "mlx/io.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace {

constexpr int kWarm = 5, kRounds = 30, kMaxRows = 32;
const std::vector<int> kRowCounts{1, 2, 4, 8, 16, 32};
// PR-LIN-3: 256 MiB, 32 times the M1's 8 MB system-level cache. Printed in the header, which env.txt records.
constexpr long long kFlushBytes = 256LL * 1024 * 1024;
constexpr int kFlushWords = static_cast<int>(kFlushBytes / 4);

// ---- timing hook (as scripts/bench/paged_r2.mm) ----------------------------------------------------------------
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
    if (dev == nil) throw std::runtime_error("qmv_rows_sweep: no Metal device");
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
    if (m == nullptr) throw std::runtime_error("qmv_rows_sweep: command buffer has no commit");
    g_original_commit = reinterpret_cast<void (*)(id, SEL)>(
        method_setImplementation(m, reinterpret_cast<IMP>(timed_commit)));
}
// ---- end of the timing hook ------------------------------------------------------------------------------------

using Outputs = std::vector<mx::array>;
using Make = std::function<Outputs()>;

struct StepTimes {
    double wall, gpu;
    int buffers;
};

// The flush buffer: the words 0 .. kFlushWords - 1 as u32, built and evaluated once, outside any timing. read() is a
// sum over every word, a new graph node each call so nothing is reused, forced with mx::eval and checked against the
// sum of 0 .. n - 1 in the result's type, so a reduction that skipped a word would be refused.
class Flush {
  public:
    explicit Flush(const mx::Stream& st) : st_(st), buf_(mx::astype(mx::arange(0, kFlushWords, st), mx::uint32, st)) {
        mx::eval(buf_);
        if (buf_.dtype() != mx::uint32 || buf_.size() != static_cast<size_t>(kFlushWords) ||
            buf_.nbytes() != static_cast<size_t>(kFlushBytes)) {
            throw std::runtime_error("qmv_rows_sweep: the flush buffer is not " + std::to_string(kFlushBytes) +
                                     " bytes of u32");
        }
        const unsigned long long n = static_cast<unsigned long long>(kFlushWords);
        full_ = n * (n - 1) / 2;  // under 2^63 for n = 2^26
        read();
    }
    void read() const {
        mx::array total = mx::sum(buf_, st_);
        mx::eval(total);
        unsigned long long got = 0, want = 0;
        if (total.dtype() == mx::uint32) {
            got = total.item<uint32_t>();
            want = full_ & 0xffffffffULL;
        } else if (total.dtype() == mx::uint64) {
            got = total.item<uint64_t>();
            want = full_;
        } else {
            throw std::runtime_error("qmv_rows_sweep: the flush read's sum is neither u32 nor u64");
        }
        if (got != want) {
            throw std::runtime_error("qmv_rows_sweep: the flush read summed to " + std::to_string(got) + ", not " +
                                     std::to_string(want) + ": it did not read every word");
        }
    }

  private:
    mx::Stream st_;
    mx::array buf_;
    unsigned long long full_ = 0;
};

// wall: the call that builds the graph to the end of its evaluation. gpu: the sum of the GPU intervals of the
// command buffers it committed. With a flush, its read is evaluated and waited for before the window opens, and the
// intervals it recorded are cleared with the rest.
StepTimes time_step(const Make& make, const Flush* flush) {
    if (flush != nullptr) flush->read();
    mx::synchronize();
    while (g_completed.load() != g_committed.load()) {}
    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_done.clear();
    }
    const double t0 = now_us();
    Outputs y = make();
    mx::eval(y);
    mx::synchronize();
    const double t1 = now_us();
    while (g_completed.load() != g_committed.load()) {}
    std::lock_guard<std::mutex> lock(g_mu);
    StepTimes s{t1 - t0, 0, 0};
    for (const auto& c : g_done) {
        if (c.gpu_end_us > c.gpu_start_us) {
            s.gpu += c.gpu_end_us - c.gpu_start_us;
            ++s.buffers;
        }
    }
    if (s.buffers == 0) throw std::runtime_error("qmv_rows_sweep: no GPU interval was recorded");
    return s;
}

std::vector<uint32_t> load_ids(const std::string& path, size_t need) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("qmv_rows_sweep: cannot open --ids " + path);
    const std::streamsize bytes = f.tellg();
    if (bytes < 0 || bytes % 4 != 0 || static_cast<size_t>(bytes) / 4 < need) {
        throw std::runtime_error("qmv_rows_sweep: --ids must hold at least " + std::to_string(need) +
                                 " little-endian u32 ids, it has " + std::to_string(bytes) + " bytes");
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> ids(need);
    if (!f.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(need * 4))) {
        throw std::runtime_error("qmv_rows_sweep: cannot read --ids " + path);
    }
    return ids;
}

std::vector<uint16_t> bf16_bits(mx::array a) {
    if (a.dtype() != mx::bfloat16) throw std::runtime_error("qmv_rows_sweep: an output is not bf16");
    a = mx::contiguous(a);
    a.eval();
    std::vector<uint16_t> out(a.size());
    std::memcpy(out.data(), a.data<mx::bfloat16_t>(), a.size() * sizeof(uint16_t));
    return out;
}

struct Matrix {
    std::string name;  // the tensor read, without ".weight"
    mx::array w, scales, biases;
    int out, cols;
};

struct Case {
    Matrix m;
    int tensors;  // matrices of the checkpoint with this shape
    bool head;
    std::string shape() const { return std::to_string(m.out) + "x" + std::to_string(m.cols); }
};

struct Args {
    std::string model, ids, prefix, csv, parity, matrices;
    int hidden = 0, vocab = 0, bits = 0, group = 0;
    bool tied = false, tied_given = false, gates_only = false;
};

int to_int(const std::string& flag, const std::string& v) {
    size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(v, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != v.size() || n <= 0) throw std::invalid_argument("refused: " + flag + " needs a positive integer, got '" + v + "'");
    return n;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("refused: " + f + " needs a value");
            return argv[++i];
        };
        if (f == "--model") a.model = val();
        else if (f == "--ids") a.ids = val();
        else if (f == "--prefix") a.prefix = val();
        else if (f == "--hidden") a.hidden = to_int(f, val());
        else if (f == "--vocab") a.vocab = to_int(f, val());
        else if (f == "--bits") a.bits = to_int(f, val());
        else if (f == "--group") a.group = to_int(f, val());
        else if (f == "--tied") {
            const std::string v = val();
            if (v != "true" && v != "false") throw std::invalid_argument("refused: --tied is true or false, got '" + v + "'");
            a.tied = v == "true";
            a.tied_given = true;
        } else if (f == "--csv") a.csv = val();
        else if (f == "--parity") a.parity = val();
        else if (f == "--matrices") a.matrices = val();
        else if (f == "--gates-only") a.gates_only = true;
        else throw std::invalid_argument("refused: unknown argument " + f);
    }
    if (a.gates_only) {
        std::string given;
        const std::vector<std::pair<std::string, std::string>> outputs{
            {"--csv", a.csv}, {"--parity", a.parity}, {"--matrices", a.matrices}};
        for (const auto& [flag, v] : outputs) {
            if (!v.empty()) given += (given.empty() ? "" : " and ") + flag;
        }
        if (!given.empty()) {
            throw std::invalid_argument("refused: --gates-only writes no file and times nothing, so it takes no " + given);
        }
    }
    if (a.model.empty() || a.ids.empty() || a.prefix.empty() || !a.hidden || !a.vocab || !a.bits || !a.group ||
        !a.tied_given || (!a.gates_only && (a.csv.empty() || a.parity.empty() || a.matrices.empty()))) {
        throw std::invalid_argument(
            "usage: qmv_rows_sweep --model <safetensors> --ids <u32 file> --prefix <p> --hidden <n> --vocab <n> "
            "--bits <4|8> --group <n> --tied <true|false> (--csv <raw> --parity <parity> --matrices <list> | "
            "--gates-only)");
    }
    return a;
}

bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

}  // namespace

int main(int argc, char** argv) try {
    const Args a = parse(argc, argv);
    const mx::Stream st = mx::default_stream(mx::Device(mx::Device::gpu));
    hook_commit();
    const std::string arch = std::get<std::string>(mx::device_info(mx::Device::gpu).at("architecture"));
    std::printf("arch=%s bits=%d group=%d prefix=%s hidden=%d vocab=%d tied=%s warmup=%d rounds=%d flush_bytes=%lld "
                "regimes=cold,warm\n",
                arch.c_str(), a.bits, a.group, a.prefix.c_str(), a.hidden, a.vocab, a.tied ? "true" : "false", kWarm,
                kRounds, kFlushBytes);
    std::fflush(stdout);

    // ---- every 2-D affine matrix of the text model, from the header ----
    auto loaded = mx::load_safetensors(a.model);
    auto& weights = loaded.first;
    std::vector<std::string> names;
    for (const auto& [name, arr] : weights) {
        if (name.rfind(a.prefix, 0) == 0 && ends_with(name, ".weight") && arr.dtype() == mx::uint32) names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    // Stems (names without ".weight"), named as the executor names them (rt_mlx_model_executor.cpp check_tensors).
    const std::string head_name = a.prefix + (a.tied ? "model.embed_tokens" : "lm_head");
    const std::string embed_name = a.prefix + "model.embed_tokens";
    std::map<std::pair<int, int>, Case> cases;
    std::map<std::string, Matrix> by_name;
    std::vector<std::pair<std::pair<int, int>, std::string>> listed;  // every matrix: (out, cols) and its stem
    for (const auto& name : names) {
        const std::string stem = name.substr(0, name.size() - 7);
        const auto sc = weights.find(stem + ".scales"), bi = weights.find(stem + ".biases");
        if (sc == weights.end() || bi == weights.end()) {
            throw std::runtime_error("refused: " + name + " is packed u32 with no .scales or .biases beside it");
        }
        const mx::array& w = weights.at(name);
        if (w.ndim() != 2) {
            throw std::runtime_error("refused: " + name + " has " + std::to_string(w.ndim()) +
                                     " dimensions; this sweep reads 2-D matrices only (stacked experts are not "
                                     "K-LIN-3's)");
        }
        if ((static_cast<long long>(w.shape(1)) * 32) % a.bits != 0) {
            throw std::runtime_error("refused: " + name + " has a packed width that is not a whole number of codes");
        }
        const int out = w.shape(0), cols = static_cast<int>(static_cast<long long>(w.shape(1)) * 32 / a.bits);
        const rt::QmvRowsCall call{1, cols, out, a.bits, w.shape(1), sc->second.shape(0),
                                   sc->second.ndim() == 2 ? sc->second.shape(1) : -1};
        std::string why = rt::qmv_rows_refusal(call, 1);
        if (why.empty() && a.group != 64) why = "group not 64 (the checkpoint states " + std::to_string(a.group) + ")";
        if (why.empty() && (sc->second.dtype() != mx::bfloat16 || bi->second.dtype() != mx::bfloat16 ||
                            bi->second.shape() != sc->second.shape())) {
            why = "scales and biases are not bf16 of one shape";
        }
        if (!why.empty()) {
            throw std::runtime_error("refused: the attach reads " + name + " [" + std::to_string(out) + " x " +
                                     std::to_string(cols) + "], which a row kernel of the qmv_fast family cannot take: " +
                                     why);
        }
        Matrix m{stem, w, sc->second, bi->second, out, cols};
        by_name.emplace(stem, m);
        listed.push_back({{out, cols}, stem});
        cases.try_emplace({out, cols}, Case{m, 0, false}).first->second.tensors += 1;
    }
    if (!by_name.count(head_name)) throw std::runtime_error("refused: no head matrix " + head_name + ".weight");
    if (!by_name.count(embed_name)) throw std::runtime_error("refused: no embedding table " + embed_name + ".weight");
    const Matrix& head = by_name.at(head_name);
    const Matrix& embed = by_name.at(embed_name);
    if (head.out != a.vocab || head.cols != a.hidden || embed.out != a.vocab || embed.cols != a.hidden) {
        throw std::runtime_error("refused: the head or the table is not [vocab x hidden] as the checkpoint states");
    }
    cases.at({head.out, head.cols}).m = head;
    cases.at({head.out, head.cols}).head = true;
    int all = 0;
    for (auto& [key, c] : cases) {
        mx::eval({c.m.w, c.m.scales, c.m.biases});
        all += c.tensors;
        std::printf("CASE shape=%s tensors=%d read=%s%s\n", c.shape().c_str(), c.tensors, c.m.name.c_str(),
                    c.head ? " head" : "");
    }
    std::printf("MATRICES %d in %zu shapes\n", all, cases.size());
    if (!a.gates_only) {
        // Every matrix by name and shape, so the reader can name a shape by the matrices in it (PR-LIN-3's
        // feed-forward shapes are the shapes of mlp.gate_proj, mlp.up_proj and mlp.down_proj).
        std::ofstream list(a.matrices);
        if (!list) throw std::runtime_error("qmv_rows_sweep: cannot open " + a.matrices);
        list << "bits,shape,out,cols,name,read,head\n";
        for (const auto& [key, stem] : listed) {
            const Case& c = cases.at(key);
            list << a.bits << ',' << c.shape() << ',' << key.first << ',' << key.second << ',' << stem << ','
                 << (stem == c.m.name ? 1 : 0) << ',' << (c.head ? 1 : 0) << '\n';
        }
        if (!list) throw std::runtime_error("qmv_rows_sweep: cannot write " + a.matrices);
    }

    // ---- rows of x: the ids embedded, then through the checkpoint's own [width x hidden] matrix ----
    const auto ids = load_ids(a.ids, kMaxRows);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= static_cast<uint32_t>(a.vocab)) {
            throw std::runtime_error("refused: id " + std::to_string(ids[i]) + " at " + std::to_string(i) +
                                     " is not below the vocabulary " + std::to_string(a.vocab));
        }
    }
    const mx::array idx(ids.data(), mx::Shape{kMaxRows}, mx::uint32);
    std::map<int, mx::array> x_by_cols;
    x_by_cols.emplace(a.hidden, mx::contiguous(mx::dequantize(
                                    mx::take(embed.w, idx, 0, st), mx::take(embed.scales, idx, 0, st),
                                    mx::take(embed.biases, idx, 0, st), a.group, a.bits, "affine", std::nullopt,
                                    mx::bfloat16, st)));
    std::printf("INPUT cols=%d the embedded rows of ids 0..%d\n", a.hidden, kMaxRows - 1);
    for (const auto& [key, c] : cases) {
        const int cols = key.second;
        if (x_by_cols.count(cols)) continue;
        const auto feeder = cases.find({cols, a.hidden});
        if (feeder == cases.end()) {
            throw std::runtime_error("refused: no matrix of the checkpoint maps the hidden width " +
                                     std::to_string(a.hidden) + " to " + std::to_string(cols) + ", the input of " +
                                     c.m.name);
        }
        const Matrix& f = feeder->second.m;
        x_by_cols.emplace(cols, mx::contiguous(mx::quantized_matmul(x_by_cols.at(a.hidden), f.w, f.scales, f.biases,
                                                                    true, a.group, a.bits, "affine", st)));
        std::printf("INPUT cols=%d the embedded rows through %s\n", cols, f.name.c_str());
    }
    std::map<std::pair<int, int>, mx::array> xs, xrow;  // (cols, M) and (cols, r)
    for (auto& [cols, x] : x_by_cols) {
        if (x.dtype() != mx::bfloat16 || x.shape() != mx::Shape{kMaxRows, cols}) {
            throw std::runtime_error("qmv_rows_sweep: rows of x for cols " + std::to_string(cols) + " are not [32, cols] bf16");
        }
        mx::eval(x);
        for (int M : kRowCounts) xs.emplace(std::make_pair(cols, M), mx::contiguous(mx::slice(x, {0, 0}, {M, cols})));
        for (int r = 0; r < kMaxRows; ++r) {
            xrow.emplace(std::make_pair(cols, r), mx::contiguous(mx::slice(x, {r, 0}, {r + 1, cols})));
        }
    }
    for (auto& [k, v] : xs) mx::eval(v);
    for (auto& [k, v] : xrow) mx::eval(v);

    // ---- the arms ----
    auto r_guarded = [&](const mx::array& x, const Matrix& m) {
        const rt::QmvRowsCall call{x.shape(0), x.shape(1), m.out, a.bits, m.w.shape(1), m.scales.shape(0), m.scales.shape(1)};
        const std::string why = rt::qmv_rows_refusal(call, rt::kQmvRowsMax);
        if (!why.empty()) throw std::invalid_argument("rt_qmv_rows (harness guard) refused: " + why);
        if (!rt::rt_qmv_rows_takes(m.scales, a.group, a.bits)) {
            throw std::invalid_argument("rt_qmv_rows (harness guard) refused: rt_qmv_rows_takes says no");
        }
        return rt::rt_qmv_rows(x, m.w, m.scales, m.biases, a.bits, st);
    };
    auto arm = [&](const std::string& name, const Case& c, int M) -> Make {
        const Matrix* m = &c.m;
        const int cols = m->cols;
        if (name == "Q1") {
            return [&, m, cols, M] {
                Outputs o;
                for (int r = 0; r < M; ++r) {
                    o.push_back(mx::quantized_matmul(xrow.at({cols, r}), m->w, m->scales, m->biases, true, a.group,
                                                     a.bits, "affine", st));
                }
                return o;
            };
        }
        if (name == "R") return [&, m, cols, M] { return Outputs{r_guarded(xs.at({cols, M}), *m)}; };
        if (name == "RU") {
            return [&, m, cols, M] { return Outputs{rt::rt_qmv_rows_ru(xs.at({cols, M}), m->w, m->scales, m->biases, a.bits, st)}; };
        }
        if (name == "X") {
            return [&, m, cols, M] {
                return Outputs{mx::quantized_matmul(xs.at({cols, M}), m->w, m->scales, m->biases, true, a.group, a.bits,
                                                    "affine", st)};
            };
        }
        throw std::logic_error("qmv_rows_sweep: no arm " + name);
    };
    auto arms_for = [](int M) {
        std::vector<std::string> v{"Q1"};
        if (M <= rt::kQmvRowsMax) v.push_back("R");
        if (M <= rt::kQmvRowsRuMax) v.push_back("RU");
        v.push_back("X");
        return v;
    };

    // ---- correctness, before any timing ----
    std::ofstream parity;
    if (!a.gates_only) {
        parity.open(a.parity);
        if (!parity) throw std::runtime_error("qmv_rows_sweep: cannot open " + a.parity);
        parity << "bits,shape,out,cols,name,arm,M,rows_differing,outputs_differing\n";
    }
    int parity_fail = 0;
    for (const auto& [key, c] : cases) {
        std::vector<std::vector<uint16_t>> alone;  // row r computed alone, as Q1 computes it
        for (int r = 0; r < kMaxRows; ++r) {
            alone.push_back(bf16_bits(mx::quantized_matmul(xrow.at({c.m.cols, r}), c.m.w, c.m.scales, c.m.biases, true,
                                                           a.group, a.bits, "affine", st)));
        }
        for (int M : kRowCounts) {
            for (const auto& name : arms_for(M)) {
                if (name == "Q1") continue;
                const auto got = bf16_bits(arm(name, c, M)()[0]);
                if (got.size() != static_cast<size_t>(M) * static_cast<size_t>(c.m.out)) {
                    throw std::runtime_error("qmv_rows_sweep: " + name + " gave " + std::to_string(got.size()) + " outputs");
                }
                int rows_diff = 0, outs_diff = 0;
                for (int r = 0; r < M; ++r) {
                    int d = 0;
                    for (int j = 0; j < c.m.out; ++j) d += got[static_cast<size_t>(r) * c.m.out + j] != alone[r][j];
                    rows_diff += d > 0;
                    outs_diff += d;
                }
                if (!a.gates_only) {
                    parity << a.bits << ',' << c.shape() << ',' << c.m.out << ',' << c.m.cols << ',' << c.m.name << ','
                           << name << ',' << M << ',' << rows_diff << ',' << outs_diff << '\n';
                }
                if (name == "X") {
                    std::printf("X-AGAINST-Q1 bits=%d shape=%s M=%d %s rows=%d outputs=%d (recorded, not judged)\n",
                                a.bits, c.shape().c_str(), M, rows_diff ? "differs" : "equal", rows_diff, outs_diff);
                } else if (rows_diff) {
                    ++parity_fail;
                    std::printf("PARITY-FAIL bits=%d shape=%s M=%d arm=%s rows=%d outputs=%d\n", a.bits,
                                c.shape().c_str(), M, name.c_str(), rows_diff, outs_diff);
                } else {
                    std::printf("PARITY-OK bits=%d shape=%s M=%d arm=%s\n", a.bits, c.shape().c_str(), M, name.c_str());
                }
            }
        }
        std::fflush(stdout);
    }
    if (parity.is_open()) parity.close();
    if (parity_fail) {
        std::printf("PARITY-FAIL %d cases: no timing result\n", parity_fail);
        return 1;
    }

    // ---- planted faults, refused by name before launch ----
    {
        const Case* c = nullptr;
        for (const auto& [key, k] : cases) {
            if (key.second == a.hidden && !k.head) {
                c = &k;
                break;
            }
        }
        if (c == nullptr) throw std::runtime_error("qmv_rows_sweep: no matrix reads the hidden width for the planted faults");
        const Matrix& m = c->m;
        const mx::array& x = x_by_cols.at(m.cols);
        const int half = 256;
        const Matrix narrow{m.name, mx::contiguous(mx::slice(m.w, {0, 0}, {m.out, half * a.bits / 32})),
                            mx::contiguous(mx::slice(m.scales, {0, 0}, {m.out, half / 64})),
                            mx::contiguous(mx::slice(m.biases, {0, 0}, {m.out, half / 64})), m.out, half};
        const mx::array x0 = mx::slice(x, {0, 0}, {0, m.cols});
        const mx::array x9 = mx::slice(x, {0, 0}, {rt::kQmvRowsMax + 1, m.cols});
        const mx::array x33 = mx::concatenate({x, mx::slice(x, {0, 0}, {1, m.cols})}, 0);
        const mx::array xn = mx::contiguous(mx::slice(x, {0, 0}, {4, half}));
        int refused = 0;
        auto expect = [&](const char* what, const std::string& needle, const std::function<mx::array()>& launch) {
            try {
                (void)launch();
            } catch (const std::invalid_argument& e) {
                if (std::string(e.what()).find(needle) == std::string::npos) {
                    throw std::runtime_error(std::string("planted fault refused for another reason: ") + e.what());
                }
                ++refused;
                std::printf("REFUSED-AS-PLANTED bits=%d %s: %s\n", a.bits, what, e.what());
                return;
            }
            throw std::runtime_error(std::string("planted fault was not refused: ") + what);
        };
        expect("R rows 0", "rows below 1", [&] { return r_guarded(x0, m); });
        expect("R rows above the cap", "rows above the cap", [&] { return r_guarded(x9, m); });
        expect("R cols 256", "cols not a multiple of 512", [&] { return r_guarded(xn, narrow); });
        expect("RU rows 0", "rows below 1", [&] { return rt::rt_qmv_rows_ru(x0, m.w, m.scales, m.biases, a.bits, st); });
        expect("RU rows above the cap", "rows above the cap",
               [&] { return rt::rt_qmv_rows_ru(x33, m.w, m.scales, m.biases, a.bits, st); });
        expect("RU cols 256", "cols not a multiple of 512",
               [&] { return rt::rt_qmv_rows_ru(xn, narrow.w, narrow.scales, narrow.biases, a.bits, st); });
        std::printf("FAULTS bits=%d refused=%d of 6\n", a.bits, refused);
        if (refused != 6) return 1;
    }
    std::fflush(stdout);
    if (a.gates_only) {
        std::printf("GATES-ONLY bits=%d done\n", a.bits);
        return 0;
    }

    // ---- timing: the cold pass, then the warm pass; per shape, every (arm, M) an item, 5 unmeasured calls each,
    // 30 rounds rotated. The flush buffer is built here, once, outside any timing. ----
    const Flush flush(st);
    std::printf("FLUSH bytes=%lld built and read once\n", kFlushBytes);
    std::ofstream csv(a.csv);
    if (!csv) throw std::runtime_error("qmv_rows_sweep: cannot open " + a.csv);
    csv << "bits,regime,shape,out,cols,name,arm,M,round,gpu_us,wall_us,buffers\n";
    for (const char* regime : {"cold", "warm"}) {
        const Flush* before = std::string(regime) == "cold" ? &flush : nullptr;
        for (const auto& [key, c] : cases) {
            std::vector<std::pair<std::pair<std::string, int>, Make>> items;
            for (int M : kRowCounts) {
                for (const auto& name : arms_for(M)) items.push_back({{name, M}, arm(name, c, M)});
            }
            for (int w = 0; w < kWarm; ++w) {
                for (const auto& it : items) time_step(it.second, before);
            }
            const int n = static_cast<int>(items.size());
            for (int r = 0; r < kRounds; ++r) {
                for (int i = 0; i < n; ++i) {
                    // Each round starts one item later, and odd rounds run backwards.
                    const int at = ((r % 2 == 0 ? i : n - 1 - i) + r) % n;
                    const auto& it = items[static_cast<size_t>(at)];
                    const auto s = time_step(it.second, before);
                    csv << a.bits << ',' << regime << ',' << c.shape() << ',' << c.m.out << ',' << c.m.cols << ','
                        << c.m.name << ',' << it.first.first << ',' << it.first.second << ',' << r << ',' << s.gpu
                        << ',' << s.wall << ',' << s.buffers << '\n';
                }
            }
            csv.flush();
            if (!csv) throw std::runtime_error("qmv_rows_sweep: cannot write " + a.csv);
            std::printf("TIMED bits=%d regime=%s shape=%s items=%d rounds=%d\n", a.bits, regime, c.shape().c_str(), n,
                        kRounds);
            std::fflush(stdout);
        }
    }
    std::printf("DONE bits=%d\n", a.bits);
    return 0;
} catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
