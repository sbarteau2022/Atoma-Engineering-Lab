// Provenance: written in this repository for the H-ROWS-SPILL question (ONE_MIND.md, ledger R-042), 2026-12-21.
// The kernel body is not typed here: it is read at run time from the raw string of rt_qmv_rows_body() in
// native/rt/rt_qmv_rows.h. The text wrapped around it follows MLX 0.32.5's generator for fast::metal_kernel
// (mlx/backend/common/custom_kernel.cpp: write_signature, write_template, the attribute list and the kernel name),
// the preamble follows mlx/backend/metal/make_compiled_preamble.sh for kernels/utils.h, and the compile options and
// pipeline creation follow mlx/backend/metal/device.cpp (build_library_, get_metal_version, set_compile_options with
// MathMode::Safe, get_kernel_ without linked functions). Grid and threadgroup are those of rt_qmv_rows() in the
// header: grid {32, OUT/4, 1} threads, threadgroup {32, 2, 1}, dispatched with dispatchThreads as MLX's
// CustomKernel::eval_gpu does.
//
// What it measures, per pipeline (ROWS 1..16, BITS 4 and 8, each matrix shape given):
//   maxTotalThreadsPerThreadgroup, threadExecutionWidth, staticThreadgroupMemoryLength, the size of the pipeline's
//   serialized binary archive, and the GPU time of one launch alone (MTLCommandBuffer GPUStartTime/GPUEndTime),
//   warmup then N samples a pass, median and p10/p90. Each pipeline's output is checked against a CPU reference on
//   sampled outputs before its times are trusted.
// Two pipeline arms: "served" is built as MLX builds it (newComputePipelineStateWithFunction:error:); "tg64" is the
// same function built with a descriptor whose maxTotalThreadsPerThreadgroup is 64, the size of the launch, which
// lets the compiler budget more registers per thread. If ROWS > 4 spills under "served", "tg64" is where it may not.
// A control arm, "half", is the served body with the one declaration `thread float x_thread[ROWS][values_per_thread];`
// changed to `thread rows_probe_half ...` (a struct holding one half, read back as float, put in metal_kernel's
// header slot) by text replacement; the rest of the body is the header's, unchanged. It halves the
// registers x_thread needs. Probe only: the served kernel is not changed. Its output check is reported, not gating.
// Every pipeline's compiled binary is serialized (MTLBinaryArchive serializeToURL) one file per arm/BITS/shape/ROWS,
// so run_rows_probe.sh can disassemble it with dougallj/applegpu and count stack_store / stack_load.
//
// Build: native/rt/tools/run_rows_probe.sh (macOS, Command Line Tools clang, Metal and Foundation frameworks).
// A text-only build (-x c++ -DROWS_PROBE_TEXT_ONLY) has no Metal and only writes the generated MSL, so the text can
// be compared with MLX's own generator on a machine without a GPU.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <tuple>
#include <vector>

#if !defined(ROWS_PROBE_TEXT_ONLY)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>
#endif

namespace {

// Exit codes, each printed with its name.
enum Exit : int {
    kOk = 0,
    kUsage = 2,
    kCheckMismatch = 3,
    kNoDevice = 4,
    kCompile = 5,
    kIo = 6,
    kGpuCommand = 7,
    kInput = 8,
};

[[noreturn]] void die(int code, const char* name, const std::string& what) {
    std::fprintf(stderr, "rows_probe: error %s: %s\n", name, what.c_str());
    std::exit(code);
}

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4), for the record of inputs.
std::string sha256_hex(const std::string& data) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m = data;
    const uint64_t bit_len = uint64_t(data.size()) * 8;
    m.push_back(char(0x80));
    while (m.size() % 64 != 56) m.push_back(char(0));
    for (int i = 7; i >= 0; --i) m.push_back(char((bit_len >> (8 * i)) & 0xff));
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(uint8_t(m[off + 4 * i])) << 24) | (uint32_t(uint8_t(m[off + 4 * i + 1])) << 16) |
                   (uint32_t(uint8_t(m[off + 4 * i + 2])) << 8) | uint32_t(uint8_t(m[off + 4 * i + 3]));
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

// ---------------------------------------------------------------- files

bool read_file(const std::string& path, std::string* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

void write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) die(kIo, "E_IO_WRITE", "cannot open " + path + " for writing");
    f << text;
    if (!f) die(kIo, "E_IO_WRITE", "write failed: " + path);
}

void make_dir(const std::string& path) {
    if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) die(kIo, "E_IO_MKDIR", "cannot create " + path);
}

// ---------------------------------------------------------------- the kernel body, from the header itself

// The raw string R"METAL( ... )METAL" returned by rt_qmv_rows_body(). Exactly one must be in the header.
std::string extract_body(const std::string& header_text, const std::string& header_path) {
    const std::string open = "R\"METAL(", close = ")METAL\"";
    const size_t a = header_text.find(open);
    if (a == std::string::npos) die(kInput, "E_BODY_NOT_FOUND", "no R\"METAL( in " + header_path);
    if (header_text.find(open, a + 1) != std::string::npos)
        die(kInput, "E_BODY_AMBIGUOUS", "more than one R\"METAL( in " + header_path);
    const size_t fn = header_text.find("rt_qmv_rows_body()");
    if (fn == std::string::npos || fn > a)
        die(kInput, "E_BODY_NOT_FOUND", "raw string is not inside rt_qmv_rows_body() in " + header_path);
    const size_t b = header_text.find(close, a + open.size());
    if (b == std::string::npos) die(kInput, "E_BODY_NOT_FOUND", "unterminated raw string in " + header_path);
    return header_text.substr(a + open.size(), b - (a + open.size()));
}

// The control arm's body: the served body with one declaration changed, x_thread stored in half precision. Nothing
// else in the body is touched. Probe only.
const char* const kXThreadFloat = "thread float x_thread[ROWS][values_per_thread];";
const char* const kXThreadHalf = "thread rows_probe_half x_thread[ROWS][values_per_thread];";
// Passed where fast::metal_kernel takes its `header` argument (before the template). Storage is half; every read
// converts back to float, so the arithmetic is the served kernel's float arithmetic on x rounded to half.
const char* const kHalfHeader =
    "struct rows_probe_half {\n"
    "  half v;\n"
    "  rows_probe_half() = default;\n"
    "  rows_probe_half(float f) : v(half(f)) {}\n"
    "  operator float() const { return float(v); }\n"
    "};\n\n";

std::string half_variant(const std::string& body) {
    // Only the R-042 body holds x_thread[ROWS][...]; the block kernel (b6880a) has no such array, so no half arm.
    const size_t at = body.find(kXThreadFloat);
    if (at == std::string::npos || body.find(kXThreadFloat, at + 1) != std::string::npos)
        die(kInput, "E_HALF_VARIANT",
            std::string("the body does not declare \"") + kXThreadFloat + "\" exactly once; the half arm cannot be made");
    std::string out = body;
    out.replace(at, std::strlen(kXThreadFloat), kXThreadHalf);
    return out;
}

// ---------------------------------------------------------------- MLX's preamble: metal::utils()
//
// make_compiled_preamble.sh lists the headers kernels/utils.h pulls in, orders them dependencies first, and
// concatenates them with every `#include "....h"` line and every `#pragma once` line removed (grep -v), each after a
// `#line 1 "<header>"`, then utils.h itself. System includes (<metal_stdlib>, ...) stay. This does the same walk
// over the installed headers. Only comment lines differ from MLX's string.

bool is_local_include(const std::string& line) {
    const size_t at = line.find("#include \"");
    if (at == std::string::npos) return false;
    return line.find("h\"", at + 10) != std::string::npos;  // grep -G '#include ".*.h"'
}

std::string local_include_target(const std::string& line) {
    const size_t a = line.find('"');
    const size_t b = line.find('"', a + 1);
    return line.substr(a + 1, b - a - 1);
}

void preamble_walk(const std::string& include_root, const std::string& rel, std::set<std::string>* seen,
                   std::vector<std::string>* order) {
    if (seen->count(rel)) return;
    seen->insert(rel);
    std::string text;
    if (!read_file(include_root + "/" + rel, &text))
        die(kInput, "E_MLX_HEADER_MISSING", include_root + "/" + rel + " (set OM_MLX_ROOT to MLX 0.32.5's install)");
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line))
        if (is_local_include(line)) preamble_walk(include_root, local_include_target(line), seen, order);
    order->push_back(rel);
}

std::string build_preamble(const std::string& include_root) {
    std::set<std::string> seen;
    std::vector<std::string> order;
    preamble_walk(include_root, "mlx/backend/metal/kernels/utils.h", &seen, &order);
    std::string content = "// rows_probe: metal::utils() assembled from " + include_root + "\n\n";
    for (const std::string& rel : order) {
        std::string text;
        read_file(include_root + "/" + rel, &text);
        content += "///////////////////////////////////////////////////////////////////////////////\n";
        content += "// Contents from \"" + rel + "\"\n";
        content += "///////////////////////////////////////////////////////////////////////////////\n\n";
        content += "#line 1 \"" + rel + "\"\n";
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            if (is_local_include(line) || line.find("#pragma once") != std::string::npos) continue;
            content += line + "\n";
        }
        content += "\n";
    }
    content += "///////////////////////////////////////////////////////////////////////////////\n";
    return "\n" + content + "\n";  // R"preamble(\n$CONTENT\n)preamble"
}

// ---------------------------------------------------------------- MLX's generated kernel text

struct Config {
    int bits, cols, out, rows;
    // The block kernel's two further template arguments (b6880a: RB, GROUP_BLOCKS), 0 for the R-042 body.
    int row_block = 0, group_blocks = 0;
};

// The block kernel's constants, read from the header the body came from, so the probe never holds a copy of them.
struct BlockRule {
    int row_block = 0, max_group_blocks = 0;  // both 0: the R-042 body, launched on a 2-D grid
};

int header_constant(const std::string& header_text, const std::string& name) {
    const std::string key = "constexpr int " + name + " = ";
    const size_t at = header_text.find(key);
    if (at == std::string::npos || header_text.find(key, at + 1) != std::string::npos)
        die(kInput, "E_HEADER_CONSTANT", "the header does not define " + name + " exactly once");
    const long v = std::strtol(header_text.c_str() + at + key.size(), nullptr, 10);
    if (v <= 0 || v > 64) die(kInput, "E_HEADER_CONSTANT", name + " is not a small positive number");
    return int(v);
}

BlockRule block_rule(const std::string& header_text, const std::string& body) {
    const bool rb = body.find("RB") != std::string::npos, gb = body.find("GROUP_BLOCKS") != std::string::npos;
    if (rb != gb) die(kInput, "E_BODY_UNKNOWN", "the body names only one of RB and GROUP_BLOCKS");
    if (!rb) return {};
    return {header_constant(header_text, "kQmvRowsBlock"), header_constant(header_text, "kQmvRowsGroupBlocks")};
}

// rt_qmv_rows(): blocks = min(ceil(rows / kQmvRowsBlock), kQmvRowsGroupBlocks).
Config make_config(int bits, int cols, int out, int rows, const BlockRule& rule) {
    Config c{bits, cols, out, rows};
    if (rule.row_block > 0) {
        c.row_block = rule.row_block;
        c.group_blocks = std::min((rows + rule.row_block - 1) / rule.row_block, rule.max_group_blocks);
    }
    return c;
}

// Threads along z of the launch grid and of the threadgroup; 1 for the R-042 body.
[[maybe_unused]] int launch_depth(const Config& c) { return std::max(1, c.group_blocks); }

// fast::metal_kernel's attribute list, in its order; an attribute is declared when its name occurs in the source.
const char* const kMetalAttributes[][2] = {
    {"dispatch_quadgroups_per_threadgroup", "uint"},
    {"dispatch_simdgroups_per_threadgroup", "uint"},
    {"dispatch_threads_per_threadgroup", "uint3"},
    {"grid_origin", "uint3"},
    {"grid_size", "uint3"},
    {"quadgroup_index_in_threadgroup", "uint"},
    {"quadgroups_per_threadgroup", "uint"},
    {"simdgroup_index_in_threadgroup", "uint"},
    {"simdgroups_per_threadgroup", "uint"},
    {"thread_execution_width", "uint"},
    {"thread_index_in_quadgroup", "uint"},
    {"thread_index_in_simdgroup", "uint"},
    {"thread_index_in_threadgroup", "uint"},
    {"thread_position_in_grid", "uint3"},
    {"thread_position_in_threadgroup", "uint3"},
    {"threadgroup_position_in_grid", "uint3"},
    {"threadgroups_per_grid", "uint3"},
    {"threads_per_grid", "uint3"},
    {"threads_per_simdgroup", "uint"},
    {"threads_per_threadgroup", "uint3"},
};

// The call in rt_qmv_rows(): inputs {"w", "scales", "biases", "x"} as uint32 / bf16 / bf16 / bf16, all 2-D and
// larger than max_constant_array_size (8), so `device`; output {"y"} bf16; template args in the order
// T, BITS, COLS, OUT, ROWS. MLX also declares <name>_shape/_strides/_ndim buffers when the body names them.
std::string kernel_name(const Config& c) {
    return "custom_kernel_rt_qmv_rows_bfloat16_t_" + std::to_string(c.bits) + "_" + std::to_string(c.cols) + "_" +
           std::to_string(c.out) + "_" + std::to_string(c.rows) +
           (c.row_block > 0 ? "_" + std::to_string(c.row_block) + "_" + std::to_string(c.group_blocks) : "") +
           "_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t";
}

std::string kernel_source(const std::string& body, const Config& c, const std::string& header = "") {
    const char* input_names[4] = {"w", "scales", "biases", "x"};
    const char* input_types[4] = {"uint32_t", "bfloat16_t", "bfloat16_t", "bfloat16_t"};
    for (const char* n : input_names)
        for (const char* suffix : {"_shape", "_strides", "_ndim"})
            if (body.find(std::string(n) + suffix) != std::string::npos)
                die(kInput, "E_BODY_SHAPE_BUFFERS",
                    std::string("the body names ") + n + suffix + "; the probe does not bind shape buffers");
    std::vector<std::string> attributes;
    for (const auto& a : kMetalAttributes)
        if (body.find(a[0]) != std::string::npos)
            attributes.push_back(std::string("  ") + a[1] + " " + a[0] + " [[" + a[0] + "]]");
    const std::string name = kernel_name(c);
    std::string s = header + "template <typename T, int BITS, int COLS, int OUT, int ROWS" +
                    (c.row_block > 0 ? ", int RB, int GROUP_BLOCKS" : "") + ">\n";
    s += "[[kernel]] void " + name + "(\n";
    int index = 0;
    for (int i = 0; i < 4; ++i, ++index)
        s += std::string("  const device ") + input_types[i] + "* " + input_names[i] + " [[buffer(" +
             std::to_string(index) + ")]],\n";
    s += "  device bfloat16_t* y [[buffer(" + std::to_string(index) + ")]]";
    s += attributes.empty() ? ") {\n" : ",\n";
    for (size_t i = 0; i < attributes.size(); ++i) s += attributes[i] + (i + 1 < attributes.size() ? ",\n" : ") {\n");
    s += body;
    s += "\n}\n";
    const std::string tdef = name + "<bfloat16_t, " + std::to_string(c.bits) + ", " + std::to_string(c.cols) + ", " +
                             std::to_string(c.out) + ", " + std::to_string(c.rows) +
                             (c.row_block > 0
                                  ? ", " + std::to_string(c.row_block) + ", " + std::to_string(c.group_blocks)
                                  : "") +
                             ">";
    s += "\ntemplate [[host_name(\"" + name + "\")]] [[kernel]] decltype(" + tdef + ") " + tdef + ";\n";
    return s;
}

// ---------------------------------------------------------------- arguments

struct Shape {
    int out, cols;
    std::string label;
};

struct Args {
    std::string header = "native/rt/rt_qmv_rows.h";
    std::string mlx_include;
    std::string out_dir;
    std::string archive_dir;  // default <out>/archives
    std::string git_head = "unknown";
    int rows_max = 16;
    std::vector<int> bits = {4, 8};
    std::vector<Shape> shapes;
    int warmup = 10;
    int samples = 100;
    int passes = 2;
    std::vector<std::string> arms = {"served", "tg64", "half"};
    bool emit_only = false;
    int check_outputs = 16;
};

// Matrix shapes of Qwen3.5-0.8B as [out, cols] (ONE_MIND.md baseline model; evidence/m1/mtp-checkpoint/tensors.txt
// for the attention and MLP matrices; the head is the tied 248,320 x 1,024 embedding). The gated-delta projections
// are not listed there; add them with --shapes.
std::vector<Shape> default_shapes() {
    return {{3584, 1024, "gate_up"}, {1024, 3584, "down"},   {4096, 1024, "q_proj"},
            {512, 1024, "kv_proj"},  {1024, 2048, "o_proj"}, {248320, 1024, "head"}};
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    out.push_back(cur);
    return out;
}

int parse_int(const std::string& s, const char* what) {
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0' || v <= 0 || v > (1L << 30)) die(kUsage, "E_USAGE", std::string("bad ") + what + ": " + s);
    return int(v);
}

void usage() {
    std::fprintf(stderr,
                 "usage: rows_probe --out DIR --mlx-include DIR [--header native/rt/rt_qmv_rows.h]\n"
                 "                  [--git-head SHA] [--archive-dir DIR] [--rows-max 16] [--bits 4,8]\n"
                 "                  [--shapes OUTxCOLS[:label],...] [--warmup 10] [--samples 100] [--passes 2]\n"
                 "                  [--arms served,tg64,half] [--check-outputs 16] [--emit-only]\n");
}

Args parse_args(int argc, char** argv) {
    Args a;
    a.shapes = default_shapes();
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                die(kUsage, "E_USAGE", "missing value for " + k);
            }
            return argv[++i];
        };
        if (k == "--header") a.header = val();
        else if (k == "--mlx-include") a.mlx_include = val();
        else if (k == "--out") a.out_dir = val();
        else if (k == "--git-head") a.git_head = val();
        else if (k == "--archive-dir") a.archive_dir = val();
        else if (k == "--rows-max") a.rows_max = parse_int(val(), "--rows-max");
        else if (k == "--warmup") a.warmup = parse_int(val(), "--warmup");
        else if (k == "--samples") a.samples = parse_int(val(), "--samples");
        else if (k == "--passes") a.passes = parse_int(val(), "--passes");
        else if (k == "--check-outputs") a.check_outputs = parse_int(val(), "--check-outputs");
        else if (k == "--emit-only") a.emit_only = true;
        else if (k == "--bits") {
            a.bits.clear();
            for (const auto& b : split(val(), ',')) {
                const int v = parse_int(b, "--bits");
                if (v != 4 && v != 8) die(kUsage, "E_USAGE", "--bits takes 4 and 8 only");
                a.bits.push_back(v);
            }
        } else if (k == "--arms") {
            a.arms = split(val(), ',');
            for (const auto& arm : a.arms)
                if (arm != "served" && arm != "tg64" && arm != "half")
                    die(kUsage, "E_USAGE", "--arms takes served, tg64 and half");
        } else if (k == "--shapes") {
            a.shapes.clear();
            for (const auto& item : split(val(), ',')) {
                const auto parts = split(item, ':');
                const auto dims = split(parts[0], 'x');
                if (dims.size() != 2) die(kUsage, "E_USAGE", "shape must be OUTxCOLS: " + item);
                Shape s{parse_int(dims[0], "OUT"), parse_int(dims[1], "COLS"), parts.size() > 1 ? parts[1] : parts[0]};
                a.shapes.push_back(s);
            }
        } else if (k == "-h" || k == "--help") {
            usage();
            std::exit(kOk);
        } else {
            usage();
            die(kUsage, "E_USAGE", "unknown argument " + k);
        }
    }
    if (a.out_dir.empty()) die(kUsage, "E_USAGE", "--out is required");
    if (a.archive_dir.empty()) a.archive_dir = a.out_dir + "/archives";
    if (a.mlx_include.empty()) die(kUsage, "E_USAGE", "--mlx-include is required (MLX install's include/ directory)");
    for (const auto& s : a.shapes) {
        // rt_qmv_rows_takes(): group 64, scales.shape(1) % 8 == 0 (COLS % 512), scales.shape(0) % 8 == 0 (OUT % 8).
        if (s.cols % 512 != 0 || s.out % 8 != 0)
            die(kUsage, "E_SHAPE_NOT_TAKEN", "rt_qmv_rows_takes() refuses " + std::to_string(s.out) + "x" +
                                                 std::to_string(s.cols) + " (needs COLS % 512 == 0, OUT % 8 == 0)");
    }
    return a;
}

// ---------------------------------------------------------------- numbers

[[maybe_unused]] double percentile(std::vector<double> v, double p) {  // linear interpolation between closest ranks
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double pos = p * double(v.size() - 1);
    const size_t lo = size_t(std::floor(pos)), hi = size_t(std::ceil(pos));
    return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

[[maybe_unused]] std::string fmt(double v, int prec = 3) {
    if (std::isnan(v)) return "na";
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", prec, v);
    return b;
}

[[maybe_unused]] uint16_t to_bf16(float f) {  // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}

[[maybe_unused]] float from_bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() >> 40) / float(1ull << 24); }
};

// y[m, o] = sum_k x[m, k] * (s[o, k/64] * q[o, k] + b[o, k/64]) in double. MLX's affine layout: 8 bits one byte a
// value; 4 bits two values a byte, the low nibble first; scales and biases [OUT, COLS/64]. *mag = sum |x w|.
[[maybe_unused]] double reference_y(const uint8_t* wb, const uint16_t* s, const uint16_t* b, const uint16_t* xv,
                                   const Config& c, size_t o, int m, double* mag) {
    const size_t row_bytes = size_t(c.cols) * c.bits / 8, row_groups = size_t(c.cols) / 64;
    double acc = 0;
    *mag = 0;
    for (int k = 0; k < c.cols; ++k) {
        const uint8_t byte = c.bits == 8 ? wb[o * row_bytes + k] : wb[o * row_bytes + k / 2];
        const int q = c.bits == 8 ? byte : (k & 1 ? byte >> 4 : byte & 0xf);
        const double sv = from_bf16(s[o * row_groups + k / 64]), bv = from_bf16(b[o * row_groups + k / 64]);
        const double xk = from_bf16(xv[size_t(m) * c.cols + k]);
        const double wv = sv * q + bv;
        acc += xk * wv;
        *mag += std::fabs(xk * wv);
    }
    return acc;
}

std::string summary_header_text(const Args& a, const std::string& header_sha, const std::string& body_sha,
                                const std::string& preamble_sha) {
    std::ostringstream o;
    o << "git_head: " << a.git_head << "\n";
    o << "header: " << a.header << " sha256 " << header_sha << "\n";
    o << "kernel_body_sha256: " << body_sha << "\n";
    o << "mlx_include: " << a.mlx_include << " preamble_sha256 " << preamble_sha << "\n";
    return o.str();
}

}  // namespace

// ======================================================================================== text-only build
#if defined(ROWS_PROBE_TEXT_ONLY)

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    std::string header_text;
    if (!read_file(a.header, &header_text)) die(kInput, "E_HEADER_MISSING", a.header);
    const std::string body = extract_body(header_text, a.header);
    const bool with_half = std::count(a.arms.begin(), a.arms.end(), "half") > 0;
    const std::string body_half = with_half ? half_variant(body) : "";
    const BlockRule rule = block_rule(header_text, body);
    const std::string preamble = build_preamble(a.mlx_include);
    make_dir(a.out_dir);
    make_dir(a.out_dir + "/src");
    write_file(a.out_dir + "/src/preamble.metal.txt", preamble);
    for (int bits : a.bits)
        for (const auto& s : a.shapes)
            for (int r = 1; r <= a.rows_max; ++r) {
                const Config c = make_config(bits, s.cols, s.out, r, rule);
                write_file(a.out_dir + "/src/" + kernel_name(c) + ".metal.txt", kernel_source(body, c));
                if (with_half)
                    write_file(a.out_dir + "/src/half_" + kernel_name(c) + ".metal.txt", kernel_source(body_half, c, kHalfHeader));
            }
    std::printf("%stext-only build: sources written to %s/src\n",
                summary_header_text(a, sha256_hex(header_text), sha256_hex(body), sha256_hex(preamble)).c_str(),
                a.out_dir.c_str());
    return kOk;
}

// ======================================================================================== Metal build
#else

namespace {

std::string sysctl_string(const char* name) {
    size_t n = 0;
    if (sysctlbyname(name, nullptr, &n, nullptr, 0) != 0 || n == 0) return "unknown";
    std::string s(n, '\0');
    if (sysctlbyname(name, &s[0], &n, nullptr, 0) != 0) return "unknown";
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string ns(NSString* s) { return s ? std::string([s UTF8String]) : std::string("null"); }

// device.cpp get_metal_version(): 4.1 on macOS 27, 4.0 on 26, 3.2 on 15, else 3.1. Raw values so that an older SDK
// still compiles this file: MTLLanguageVersion is (major << 16) + minor.
MTLLanguageVersion mlx_language_version(std::string* label) {
    if (@available(macOS 27, *)) {
        *label = "4.1";
        return MTLLanguageVersion((4 << 16) + 1);
    } else if (@available(macOS 26, *)) {
        *label = "4.0";
        return MTLLanguageVersion(4 << 16);
    } else if (@available(macOS 15, *)) {
        *label = "3.2";
        return MTLLanguageVersion((3 << 16) + 2);
    }
    *label = "3.1";
    return MTLLanguageVersion((3 << 16) + 1);
}

// set_compile_options() with MLX's default fast::CompileOptions (MathMode::Safe).
std::string apply_mlx_math_mode(MTLCompileOptions* options) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15, *)) {
        options.mathMode = MTLMathModeSafe;
        return "mathMode=Safe";
    }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    return "fastMathEnabled=NO";
}

struct Pipe {
    Config c;
    std::string arm;
    id<MTLComputePipelineState> pso = nil;
    double compile_ms = 0;
    long archive_bytes = -1;
    std::string archive_note;
    unsigned long reflection_args = 0;
    std::string reflection_note;
    std::string compile_note = "ok";
    std::string archive_file;
};

struct Row {
    Pipe* p;
    std::string label;
    std::vector<double> all_us;
    std::vector<double> pass_median_us;
    std::string check = "not_run";
    double check_max_err = 0;
};

long file_size(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 ? long(st.st_size) : -1;
}

// Serialized binary archive of the pipeline: the compiled GPU code and its metadata. Its size per ROWS is a
// register-spill signal that needs no tools (spill adds stores and loads to the code); the files stay for later
// reading.
void archive_pipeline(id<MTLDevice> dev, id<MTLFunction> fn, Pipe* p, const std::string& path) {
    MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError* err = nil;
    id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:ad error:&err];
    if (!ar) {
        p->archive_note = "newBinaryArchive failed: " + ns(err.localizedDescription);
        return;
    }
    MTLComputePipelineDescriptor* d = [[MTLComputePipelineDescriptor alloc] init];
    d.computeFunction = fn;
    if (p->arm == "tg64") d.maxTotalThreadsPerThreadgroup = 64;
    if (![ar addComputePipelineFunctionsWithDescriptor:d error:&err]) {
        p->archive_note = "addComputePipelineFunctions failed: " + ns(err.localizedDescription);
        return;
    }
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    if (![ar serializeToURL:url error:&err]) {
        p->archive_note = "serializeToURL failed: " + ns(err.localizedDescription);
        return;
    }
    p->archive_bytes = file_size(path);
    p->archive_note = "ok";
}

void fill_inputs(id<MTLBuffer> w, id<MTLBuffer> sc, id<MTLBuffer> bi, id<MTLBuffer> x, size_t w_bytes, size_t groups,
                 size_t x_elems, uint64_t seed) {
    Rng rng(seed);
    auto* wb = static_cast<uint64_t*>(w.contents);
    for (size_t i = 0; i < w_bytes / 8; ++i) wb[i] = rng.next();
    auto* s = static_cast<uint16_t*>(sc.contents);
    auto* b = static_cast<uint16_t*>(bi.contents);
    for (size_t i = 0; i < groups; ++i) {
        s[i] = to_bf16(rng.uniform(0.001f, 0.02f));
        b[i] = to_bf16(rng.uniform(-0.1f, 0.1f));
    }
    auto* xv = static_cast<uint16_t*>(x.contents);
    for (size_t i = 0; i < x_elems; ++i) xv[i] = to_bf16(rng.uniform(-1.f, 1.f));
}

// reference_y() for sampled o and every m < rows. Tolerance: the bf16 rounding of y and the kernel's float order of
// summation, bounded by 2^-7 of sum |x| |w| plus a floor.
bool check_output(const Pipe& p, id<MTLBuffer> w, id<MTLBuffer> sc, id<MTLBuffer> bi, id<MTLBuffer> x,
                  id<MTLBuffer> y, int n_outputs, double* max_err, std::string* detail) {
    const Config& c = p.c;
    const auto* wb = static_cast<const uint8_t*>(w.contents);
    const auto* s = static_cast<const uint16_t*>(sc.contents);
    const auto* b = static_cast<const uint16_t*>(bi.contents);
    const auto* xv = static_cast<const uint16_t*>(x.contents);
    const auto* yv = static_cast<const uint16_t*>(y.contents);
    Rng rng(0xC0FFEEull + uint64_t(c.out) * 131 + uint64_t(c.rows));
    *max_err = 0;
    bool ok = true;
    for (int t = 0; t < n_outputs; ++t) {
        const size_t o = t == 0 ? 0 : t == 1 ? size_t(c.out - 1) : size_t(rng.next() % uint64_t(c.out));
        for (int m = 0; m < c.rows; ++m) {
            double mag = 0;
            const double acc = reference_y(wb, s, b, xv, c, o, m, &mag);
            const double got = from_bf16(yv[size_t(m) * c.out + o]);
            const double err = std::fabs(got - acc);
            const double tol = mag / 128.0 + 1e-3;
            *max_err = std::max(*max_err, err);
            if (!(err <= tol)) {
                ok = false;
                if (detail->empty())
                    *detail = "row " + std::to_string(m) + " out " + std::to_string(o) + ": got " + fmt(got, 6) +
                              " want " + fmt(acc, 6) + " tol " + fmt(tol, 6);
            }
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        Args a = parse_args(argc, argv);
        std::string header_text;
        if (!read_file(a.header, &header_text)) die(kInput, "E_HEADER_MISSING", a.header);
        const std::string body = extract_body(header_text, a.header);
        const bool with_half = std::count(a.arms.begin(), a.arms.end(), "half") > 0;
        const std::string body_half = with_half ? half_variant(body) : "";
        const BlockRule rule = block_rule(header_text, body);
        const std::string preamble = build_preamble(a.mlx_include);
        make_dir(a.out_dir);
        make_dir(a.out_dir + "/src");
        make_dir(a.archive_dir);
        write_file(a.out_dir + "/src/preamble.metal.txt", preamble);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die(kNoDevice, "E_NO_METAL_DEVICE", "MTLCreateSystemDefaultDevice returned nil");
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) die(kNoDevice, "E_NO_COMMAND_QUEUE", "newCommandQueue returned nil");

        std::string lang_label;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = mlx_language_version(&lang_label);
        const std::string math_label = apply_mlx_math_mode(options);

        std::string arch = "unknown";
        if (@available(macOS 14, *)) arch = ns(dev.architecture.name);
        const std::string os_version = ns([[NSProcessInfo processInfo] operatingSystemVersionString]);
        std::string counters;
        for (id<MTLCounterSet> cs in dev.counterSets) counters += (counters.empty() ? "" : ",") + ns(cs.name);
        if (counters.empty()) counters = "none";

        std::ostringstream head;
        head << "rows_probe: rt_qmv_rows pipelines in isolation (H-ROWS-SPILL)\n";
        head << "device: " << ns(dev.name) << "  architecture: " << arch << "  hw.model: " << sysctl_string("hw.model")
             << "  memory_bytes: " << (unsigned long long)[[NSProcessInfo processInfo] physicalMemory] << "\n";
        head << "os: " << os_version << "  kern.osproductversion: " << sysctl_string("kern.osproductversion")
             << "  build: " << sysctl_string("kern.osversion") << "\n";
        head << summary_header_text(a, sha256_hex(header_text), sha256_hex(body), sha256_hex(preamble));
        head << "compile: newLibraryWithSource, languageVersion " << lang_label << ", " << math_label
             << " (MLX device.cpp, MathMode::Safe default)\n";
        head << "launch: dispatchThreads grid {32, OUT/4, B} threadgroup {32, 2, B}, B = 1 for the R-042 body and "
             << "min(ceil(ROWS / RB), GROUP_BLOCKS) for the block kernel; one launch per command buffer; "
             << "time = GPUEndTime - GPUStartTime\n";
        head << "warmup " << a.warmup << " + samples " << a.samples << " per pass, passes " << a.passes
             << " (odd passes ROWS ascending, even passes descending)\n";
        head << "\nstatistics available without Xcode, as read on this machine:\n";
        head << "  maxTotalThreadsPerThreadgroup / threadExecutionWidth / staticThreadgroupMemoryLength: printed per "
                "pipeline (Apple: maxTotalThreadsPerThreadgroup reflects the pipeline's resource use)\n";
        head << "  MTLComputePipelineReflection (MTLPipelineOptionBindingInfo|BufferTypeInfo): argument bindings "
                "only; the public API has no register count or spill count field\n";
        head << "  MTLCompileOptions: no statistics output in the public API\n";
        head << "  shader validation (MTL_SHADER_VALIDATION=1): reports out-of-bounds and similar faults at run time, "
                "not registers\n";
        head << "  GPU counter sets on this device: " << counters
             << " (Apple GPUs expose timestamps here, not occupancy or spill counters)\n";
        head << "  binary archive size per pipeline (MTLBinaryArchive serializeToURL): printed; spill code makes the "
                "compiled code larger. Archives are kept in " << a.archive_dir << " for disassembly elsewhere.\n";

        // ------------------------------------------------ compile every pipeline
        std::map<std::tuple<std::string, int, int, int, int>, Pipe> pipes;
        for (int bits : a.bits)
            for (const auto& s : a.shapes)
                for (int r = 1; r <= a.rows_max; ++r) {
                    const Config c = make_config(bits, s.cols, s.out, r, rule);
                    // One library per body variant, as MLX makes one library per kernel: "float" is the served body,
                    // "half" the control with x_thread in half precision.
                    std::map<std::string, id<MTLFunction>> fns;
                    std::map<std::string, double> fn_ms;
                    std::map<std::string, std::string> fn_note;
                    for (const auto& arm : a.arms) {
                        const bool half = arm == "half";
                        const std::string variant = half ? "half" : "float";
                        if (!fns.count(variant)) {
                            const std::string src = half ? kernel_source(body_half, c, kHalfHeader) : kernel_source(body, c);
                            const std::string src_path =
                                a.out_dir + "/src/" + (half ? "half_" : "") + kernel_name(c) + ".metal.txt";
                            write_file(src_path, src);
                            const std::string full = preamble + src;  // metal::utils() + source_
                            const auto t0 = std::chrono::steady_clock::now();
                            NSError* err = nil;
                            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:full.c_str()]
                                                                   options:options
                                                                     error:&err];
                            id<MTLFunction> fn =
                                lib ? [lib newFunctionWithName:[NSString stringWithUTF8String:kernel_name(c).c_str()]]
                                    : nil;
                            fn_ms[variant] =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            fn_note[variant] = "ok";
                            if (!fn) {
                                const std::string what = (lib ? std::string("no function in the library")
                                                              : ns(err.localizedDescription)) +
                                                         " (source " + src_path + ")";
                                if (!half) die(kCompile, "E_COMPILE_LIBRARY", kernel_name(c) + ": " + what);
                                // The control arm is optional evidence: a compile refusal is recorded, not fatal.
                                fn_note[variant] = "E_HALF_COMPILE " + what;
                                std::fprintf(stderr, "rows_probe: note E_HALF_COMPILE %s: %s\n",
                                             kernel_name(c).c_str(), what.c_str());
                            }
                            fns[variant] = fn;
                        }
                        Pipe p;
                        p.c = c;
                        p.arm = arm;
                        id<MTLFunction> fn = fns[variant];
                        p.compile_note = fn_note[variant];
                        if (!fn) {
                            pipes[{arm, bits, s.cols, s.out, r}] = p;
                            continue;
                        }
                        NSError* err = nil;
                        const auto t1 = std::chrono::steady_clock::now();
                        if (arm == "tg64") {
                            MTLComputePipelineDescriptor* d = [[MTLComputePipelineDescriptor alloc] init];
                            d.computeFunction = fn;
                            d.maxTotalThreadsPerThreadgroup = 64;
                            p.pso = [dev newComputePipelineStateWithDescriptor:d
                                                                       options:MTLPipelineOptionNone
                                                                    reflection:nil
                                                                         error:&err];
                        } else {  // served, and half built the same way
                            p.pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                        }
                        if (!p.pso) {
                            const std::string what = arm + " " + kernel_name(c) + ": " + ns(err.localizedDescription);
                            if (!half) die(kCompile, "E_COMPILE_PIPELINE", what);
                            p.compile_note = "E_HALF_PIPELINE " + what;
                            pipes[{arm, bits, s.cols, s.out, r}] = p;
                            continue;
                        }
                        p.compile_ms = fn_ms[variant] +
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                        // Reflection, separately, so the timed pipeline is built exactly as MLX builds it.
                        MTLComputePipelineReflection* refl = nil;
                        id<MTLComputePipelineState> rp =
                            [dev newComputePipelineStateWithFunction:fn
                                                             options:MTLPipelineOptionBindingInfo |
                                                                     MTLPipelineOptionBufferTypeInfo
                                                          reflection:&refl
                                                               error:&err];
                        if (rp && refl) {
                            p.reflection_args = (unsigned long)refl.bindings.count;
                            p.reflection_note = "bindings only";
                        } else {
                            p.reflection_note = "reflection unavailable";
                        }
                        p.archive_file = arm + "_" + kernel_name(c) + ".metallib";
                        archive_pipeline(dev, fn, &p, a.archive_dir + "/" + p.archive_file);
                        if (p.pso.maxTotalThreadsPerThreadgroup < NSUInteger(64 * launch_depth(p.c)))
                            std::fprintf(stderr,
                                         "rows_probe: note %s %s: maxTotalThreadsPerThreadgroup %lu is under the served "
                                         "launch (MLX would throw); not timed\n",
                                         arm.c_str(), kernel_name(c).c_str(),
                                         (unsigned long)p.pso.maxTotalThreadsPerThreadgroup);
                        pipes[{arm, bits, s.cols, s.out, r}] = p;
                    }
                }

        // ------------------------------------------------ time
        std::vector<Row> rows_out;
        std::ostringstream samples_csv;
        samples_csv << "arm,bits,cols,out,rows,pass,sample,gpu_us\n";
        bool any_mismatch = false;
        for (int bits : a.bits)
            for (const auto& s : a.shapes) {
                @autoreleasepool {
                    const size_t w_bytes = size_t(s.out) * s.cols * bits / 8;
                    const size_t groups = size_t(s.out) * (s.cols / 64);
                    const size_t x_elems = size_t(a.rows_max) * s.cols;
                    id<MTLBuffer> w = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
                    id<MTLBuffer> sc = [dev newBufferWithLength:groups * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bi = [dev newBufferWithLength:groups * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> x = [dev newBufferWithLength:x_elems * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> y = [dev newBufferWithLength:size_t(a.rows_max) * s.out * 2
                                                       options:MTLResourceStorageModeShared];
                    if (!w || !sc || !bi || !x || !y)
                        die(kGpuCommand, "E_BUFFER_ALLOC", "buffers for " + std::to_string(s.out) + "x" +
                                                                std::to_string(s.cols) + " bits " +
                                                                std::to_string(bits));
                    fill_inputs(w, sc, bi, x, w_bytes, groups, x_elems, 0x5EED0000ull + uint64_t(bits) * 7 + s.out);

                    for (const auto& arm : a.arms)
                        for (int r = 1; r <= a.rows_max; ++r) {
                            rows_out.push_back(Row{&pipes[{arm, bits, s.cols, s.out, r}], s.label, {}, {}, "not_run", 0});
                        }
                    // pointers are stable only after all push_backs for this shape: index by position
                    const size_t base = rows_out.size() - a.arms.size() * size_t(a.rows_max);
                    auto row_at = [&](size_t arm_i, int r) -> Row& {
                        return rows_out[base + arm_i * size_t(a.rows_max) + size_t(r - 1)];
                    };

                    for (int pass = 1; pass <= a.passes; ++pass)
                        for (size_t arm_i = 0; arm_i < a.arms.size(); ++arm_i)
                            for (int k = 0; k < a.rows_max; ++k) {
                                const int r = pass % 2 == 1 ? k + 1 : a.rows_max - k;
                                Row& row = row_at(arm_i, r);
                                Pipe& p = *row.p;
                                if (!p.pso || p.pso.maxTotalThreadsPerThreadgroup < NSUInteger(64 * launch_depth(p.c))) continue;
                                std::vector<double> pass_us;
                                for (int it = 0; it < a.warmup + a.samples; ++it) {
                                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    [enc setComputePipelineState:p.pso];
                                    [enc setBuffer:w offset:0 atIndex:0];
                                    [enc setBuffer:sc offset:0 atIndex:1];
                                    [enc setBuffer:bi offset:0 atIndex:2];
                                    [enc setBuffer:x offset:0 atIndex:3];
                                    [enc setBuffer:y offset:0 atIndex:4];
                                    // CustomKernel::eval_gpu: group dims min(threadgroup, grid) per axis.
                                    const NSUInteger gy = NSUInteger(s.out / 4);
                                    [enc dispatchThreads:MTLSizeMake(32, gy, NSUInteger(launch_depth(p.c)))
                                        threadsPerThreadgroup:MTLSizeMake(32, std::min<NSUInteger>(2, gy),
                                                                          NSUInteger(launch_depth(p.c)))];
                                    [enc endEncoding];
                                    [cb commit];
                                    [cb waitUntilCompleted];
                                    if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
                                        die(kGpuCommand, "E_GPU_COMMAND",
                                            p.arm + " " + kernel_name(p.c) + ": " + ns(cb.error.localizedDescription));
                                    if (it < a.warmup) continue;
                                    const double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
                                    pass_us.push_back(us);
                                    row.all_us.push_back(us);
                                    samples_csv << p.arm << "," << bits << "," << s.cols << "," << s.out << "," << r
                                                << "," << pass << "," << (it - a.warmup) << "," << fmt(us, 3) << "\n";
                                }
                                row.pass_median_us.push_back(percentile(pass_us, 0.5));
                                if (pass == 1) {
                                    std::memset(y.contents, 0, size_t(a.rows_max) * s.out * 2);
                                    // y was cleared after the last launch completed: run once more for the check.
                                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    [enc setComputePipelineState:p.pso];
                                    [enc setBuffer:w offset:0 atIndex:0];
                                    [enc setBuffer:sc offset:0 atIndex:1];
                                    [enc setBuffer:bi offset:0 atIndex:2];
                                    [enc setBuffer:x offset:0 atIndex:3];
                                    [enc setBuffer:y offset:0 atIndex:4];
                                    const NSUInteger gy = NSUInteger(s.out / 4);
                                    [enc dispatchThreads:MTLSizeMake(32, gy, NSUInteger(launch_depth(p.c)))
                                        threadsPerThreadgroup:MTLSizeMake(32, std::min<NSUInteger>(2, gy),
                                                                          NSUInteger(launch_depth(p.c)))];
                                    [enc endEncoding];
                                    [cb commit];
                                    [cb waitUntilCompleted];
                                    std::string detail;
                                    const bool ok =
                                        check_output(p, w, sc, bi, x, y, a.check_outputs, &row.check_max_err, &detail);
                                    row.check = ok ? "pass" : "FAIL " + detail;
                                    if (!ok) {
                                        // The half arm rounds x to half on purpose; its check is reported only.
                                        if (p.arm != "half") any_mismatch = true;
                                        std::fprintf(stderr, "rows_probe: check E_CHECK_MISMATCH %s %s: %s\n",
                                                     p.arm.c_str(), kernel_name(p.c).c_str(), detail.c_str());
                                    }
                                }
                            }
                }
            }

        // ------------------------------------------------ CSV
        std::ostringstream csv;
        csv << "device,os,git_head,arm,bits,shape,cols,out,rows,max_threads_per_threadgroup,thread_execution_width,"
               "static_threadgroup_memory,archive_bytes,reflection_args,compile_ms,samples,median_us,p10_us,p90_us,"
               "median_us_per_row,pass_medians_us,check,check_max_abs_err,compile_note,archive_file\n";
        // Fields carry no commas or quotes, so the CSV splits on commas alone (run_rows_probe.sh joins on it).
        auto cell = [](std::string v) {
            for (char& ch : v)
                if (ch == ',' || ch == '"' || ch == '\n') ch = ';';
            return v;
        };
        const std::string dev_name = cell(ns(dev.name));
        const std::string os_cell = cell(os_version);
        auto pso_num = [](const Pipe& p, NSUInteger v) { return p.pso ? std::to_string((unsigned long)v) : std::string("na"); };
        for (const Row& row : rows_out) {
            const Pipe& p = *row.p;
            std::string pm;
            for (double v : row.pass_median_us) pm += (pm.empty() ? "" : ";") + fmt(v);
            const double med = percentile(row.all_us, 0.5);
            csv << dev_name << "," << os_cell << "," << cell(a.git_head) << "," << p.arm << "," << p.c.bits
                << "," << row.label << "," << p.c.cols << "," << p.c.out << "," << p.c.rows << ","
                << pso_num(p, p.pso.maxTotalThreadsPerThreadgroup) << "," << pso_num(p, p.pso.threadExecutionWidth)
                << "," << pso_num(p, p.pso.staticThreadgroupMemoryLength) << "," << p.archive_bytes << ","
                << p.reflection_args << "," << fmt(p.compile_ms, 1) << "," << row.all_us.size() << "," << fmt(med)
                << "," << fmt(percentile(row.all_us, 0.1)) << "," << fmt(percentile(row.all_us, 0.9)) << ","
                << fmt(med / p.c.rows) << "," << pm << "," << cell(row.check) << "," << fmt(row.check_max_err, 6)
                << "," << cell(p.compile_note) << "," << (p.archive_file.empty() ? "na" : p.archive_file) << "\n";
        }
        write_file(a.out_dir + "/rows_probe.csv", csv.str());
        write_file(a.out_dir + "/samples.csv", samples_csv.str());

        // ------------------------------------------------ summary and the mechanical reading
        std::ostringstream sum;
        sum << head.str() << "\n";
        std::string archive_failures;
        for (const auto& kv : pipes)
            if (kv.second.archive_note != "ok" && archive_failures.empty())
                archive_failures = kv.second.archive_note;
        if (!archive_failures.empty()) sum << "binary archive: not available here (" << archive_failures << ")\n\n";

        sum << "Reading rule, fixed before the run (per arm, bits and shape; d(r) = median(r) - median(r-1)):\n"
               "  SPILL-SIGNAL  maxTotalThreadsPerThreadgroup at ROWS 8 < at ROWS 4, or mean d(5..8) >= 2 x "
               "max(mean d(2..4), 2% of median(4))\n"
               "  FLAT          maxTotalThreadsPerThreadgroup equal for ROWS 1..16, and every d(2..16) within 0.5x..2x "
               "of the median d\n"
               "  MIXED         neither\n"
               "  Prediction recorded before the run (multi-row-qmv frontier report, hand register count): the served "
               "arm spills at 4 bits from about ROWS 6 (about 182 registers a thread at ROWS 8 against the M1's 128), "
               "and at 8 bits it is at the edge near ROWS 8. The half arm (x_thread in half) should move the knee up.\n"
               "  Spill instructions (stack_store / stack_load) are counted by run_rows_probe.sh from the archives "
               "when APPLEGPU_DIR is set; see the disassembly section it appends below.\n"
               "  H-ROWS-SPILL is supported if the served arm reads SPILL-SIGNAL at both widths; it is killed (the cliff "
               "is elsewhere in the pass) if the served arm reads FLAT at both widths for every shape.\n\n";

        std::map<std::string, std::set<std::string>> served_verdicts_by_bits;
        for (size_t i = 0; i + size_t(a.rows_max) <= rows_out.size(); i += size_t(a.rows_max)) {
            const Pipe& p0 = *rows_out[i].p;
            sum << "== arm " << p0.arm << "  bits " << p0.c.bits << "  shape " << rows_out[i].label << " ("
                << p0.c.out << "x" << p0.c.cols << ")\n";
            sum << "  rows  maxTG  width  tgmem  archive_B   median_us    p10_us    p90_us  us/row   d_us   check\n";
            std::vector<double> med(size_t(a.rows_max) + 1, NAN);
            std::vector<unsigned long> mtg(size_t(a.rows_max) + 1, 0);
            for (int r = 1; r <= a.rows_max; ++r) {
                const Row& row = rows_out[i + size_t(r - 1)];
                const Pipe& p = *row.p;
                med[size_t(r)] = percentile(row.all_us, 0.5);
                mtg[size_t(r)] = (unsigned long)p.pso.maxTotalThreadsPerThreadgroup;
                char line[256];
                std::snprintf(line, sizeof line, "  %4d  %5lu  %5lu  %5lu  %9ld  %10s  %8s  %8s  %6s  %6s   %s\n", r,
                              mtg[size_t(r)], (unsigned long)p.pso.threadExecutionWidth,
                              (unsigned long)p.pso.staticThreadgroupMemoryLength, p.archive_bytes,
                              fmt(med[size_t(r)]).c_str(), fmt(percentile(row.all_us, 0.1)).c_str(),
                              fmt(percentile(row.all_us, 0.9)).c_str(), fmt(med[size_t(r)] / r).c_str(),
                              r > 1 ? fmt(med[size_t(r)] - med[size_t(r - 1)]).c_str() : "", row.check.c_str());
                sum << line;
            }
            std::string verdict = "MIXED";
            if (a.rows_max >= 8) {
                auto mean_d = [&](int lo, int hi) {
                    double t = 0;
                    for (int r = lo; r <= hi; ++r) t += med[size_t(r)] - med[size_t(r - 1)];
                    return t / (hi - lo + 1);
                };
                const double d_lo = mean_d(2, 4), d_mid = mean_d(5, 8);
                bool tg_const = true;
                for (int r = 2; r <= a.rows_max; ++r) tg_const = tg_const && mtg[size_t(r)] == mtg[1];
                std::vector<double> ds;
                for (int r = 2; r <= a.rows_max; ++r) ds.push_back(med[size_t(r)] - med[size_t(r - 1)]);
                const double dmed = percentile(ds, 0.5);
                bool flat = tg_const && dmed > 0;
                for (double d : ds) flat = flat && d >= 0.5 * dmed && d <= 2.0 * dmed;
                const double d_ref = std::max(d_lo, 0.02 * med[4]);
                if (mtg[8] < mtg[4] || d_mid >= 2.0 * d_ref)
                    verdict = "SPILL-SIGNAL";
                else if (flat)
                    verdict = "FLAT";
                sum << "  mean d(2..4) " << fmt(d_lo) << " us, mean d(5..8) " << fmt(d_mid) << " us, median d "
                    << fmt(dmed) << " us; t(8)/t(4) " << fmt(med[8] / med[4]) << "; maxTG 1/4/8/" << a.rows_max
                    << " = " << mtg[1] << "/" << mtg[4] << "/" << mtg[8] << "/" << mtg[size_t(a.rows_max)] << "\n";
            } else {
                sum << "  (rows-max < 8: no reading)\n";
            }
            if (p0.compile_note != "ok") sum << "  compile: " << p0.compile_note << "\n";
            sum << "  reading: " << verdict << "\n\n";
            if (p0.arm == "served") served_verdicts_by_bits[std::to_string(p0.c.bits)].insert(verdict);
        }
        sum << "served arm readings by width:\n";
        for (const auto& kv : served_verdicts_by_bits) {
            std::string v;
            for (const auto& s : kv.second) v += (v.empty() ? "" : ", ") + s;
            sum << "  bits " << kv.first << ": " << v << "\n";
        }
        sum << "\nNote: these are single launches alone. A verify pass launches this kernel once per matrix per layer "
               "plus the head; compare d(r) summed over a pass's launches with the ~55 ms a row measured in R-042 "
               "before attributing the cliff to this kernel.\n";
        sum << (any_mismatch ? "\nCHECK: at least one pipeline's output did not match the CPU reference "
                               "(E_CHECK_MISMATCH); its times are not evidence.\n"
                             : "\nCHECK: every timed pipeline matched the CPU reference on the sampled outputs.\n");
        write_file(a.out_dir + "/summary.txt", sum.str());
        std::fputs(sum.str().c_str(), stdout);
        return any_mismatch ? kCheckMismatch : kOk;
    }
}

#endif
