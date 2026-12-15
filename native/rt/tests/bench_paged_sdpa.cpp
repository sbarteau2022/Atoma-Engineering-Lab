// Provenance: written in this repository for PR-PAGED-1 (ONE_MIND.md section 6) and
// intake IR-A-PAGED-01; first commit 90e3451. No sandbox/*/MANIFEST.sha256 lists this file.
// Microbenchmark harness for PR-PAGED-1 (ONE_MIND.md section 6).
// Compares native/rt/rt_paged_sdpa.{h,cpp} against stock MLX
// mx::fast::scaled_dot_product_attention (decode) and sequential M=1
// rt::paged_sdpa (verify) on identical real Qwen3.5-0.8B layer-3 tensors in
// the same sitting on Apple Silicon, with interleaved rounds and raw CSV
// output consumed by scripts/bench/paged_sdpa_summary.py.
//
// Do NOT run for official results until PR-PAGED-1 is frozen on main.
#include "rt_paged_sdpa.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "mlx/device.h"
#include "mlx/io.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;
using clk = std::chrono::steady_clock;

namespace {

constexpr int kRequiredIdsCount = 32784;  // max_ctx (32768) + max_M (16)

std::vector<uint32_t> load_token_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("bench_paged_sdpa: cannot open --ids file: " + path);
    }
    const std::streamsize bytes = f.tellg();
    if (bytes < 0 || bytes != static_cast<std::streamsize>(kRequiredIdsCount * sizeof(uint32_t))) {
        throw std::runtime_error("bench_paged_sdpa: --ids byte size must be " +
                                 std::to_string(kRequiredIdsCount * sizeof(uint32_t)) + " (" +
                                 std::to_string(kRequiredIdsCount) + " uint32 ids), got " +
                                 std::to_string(bytes));
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> ids(static_cast<size_t>(kRequiredIdsCount));
    if (!f.read(reinterpret_cast<char*>(ids.data()), bytes)) {
        throw std::runtime_error("bench_paged_sdpa: failed reading --ids file: " + path);
    }
    return ids;
}

std::vector<uint16_t> to_bf16_bits(mx::array a) {
    a = mx::contiguous(a);
    a.eval();
    const auto* p = a.data<mx::bfloat16_t>();
    std::vector<uint16_t> out(a.size());
    std::memcpy(out.data(), p, a.size() * sizeof(uint16_t));
    return out;
}

struct BuiltPool {
    mx::array pool;
    mx::array block_table;
    uint32_t page_tokens;
    uint32_t page_floats;
    uint32_t slot_base;
};

BuiltPool build_paged_pool(const mx::array& k_ctx, const mx::array& v_ctx, uint32_t page_tokens,
                           uint32_t slot_base) {
    const int Hkv = k_ctx.shape(0);
    const uint32_t ctx = static_cast<uint32_t>(k_ctx.shape(1));
    const int D = k_ctx.shape(2);
    const uint32_t num_blocks = (ctx + page_tokens - 1) / page_tokens;
    const uint32_t num_pages = num_blocks + 4;  // 4 unreferenced NaN sentinel pages
    const uint32_t slot_elems =
        2 * page_tokens * static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D);
    const uint32_t page_floats = slot_base + slot_elems + 32;

    std::vector<uint32_t> bt(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        bt[b] = num_pages - 1 - b;  // reversed page order
    }

    const auto k_bits = to_bf16_bits(k_ctx);
    const auto v_bits = to_bf16_bits(v_ctx);
    std::vector<uint16_t> pool_bits(static_cast<size_t>(num_pages) * page_floats, 0x7FC0u);
    for (uint32_t t = 0; t < ctx; ++t) {
        const uint32_t blk = t / page_tokens;
        const uint32_t pos = t % page_tokens;
        const uint32_t page = bt[blk];
        const size_t page_off = static_cast<size_t>(page) * page_floats + slot_base;
        for (int h = 0; h < Hkv; ++h) {
            const size_t src = (static_cast<size_t>(h) * ctx + t) * D;
            const size_t k_dst = page_off + (static_cast<size_t>(pos) * Hkv + h) * D;
            const size_t v_dst =
                page_off + (static_cast<size_t>(page_tokens + pos) * Hkv + h) * D;
            std::memcpy(&pool_bits[k_dst], &k_bits[src], static_cast<size_t>(D) * sizeof(uint16_t));
            std::memcpy(&pool_bits[v_dst], &v_bits[src], static_cast<size_t>(D) * sizeof(uint16_t));
        }
    }

    mx::array pool(reinterpret_cast<const mx::bfloat16_t*>(pool_bits.data()),
                   mx::Shape{static_cast<int>(num_pages), static_cast<int>(page_floats)},
                   mx::bfloat16);
    mx::array block_table(bt.data(), mx::Shape{static_cast<int>(num_blocks)}, mx::uint32);
    mx::eval({pool, block_table});
    return {pool, block_table, page_tokens, page_floats, slot_base};
}

struct RealLayer3 {
    mx::array q_all;  // [Hq=8, 32784, D=256] bf16
    mx::array k_all;  // [Hkv=2, 32784, D=256] bf16
    mx::array v_all;  // [Hkv=2, 32784, D=256] bf16
    int Hq = 8;
    int Hkv = 2;
    int D = 256;
    float scale = 0.0625f;
};

RealLayer3 load_real_layer3(const std::string& safetensors_path,
                            const std::vector<uint32_t>& tok_ids) {
    auto [weights, meta] = mx::load_safetensors(safetensors_path);
    auto need = [&](const std::string& name) -> const mx::array& {
        auto it = weights.find(name);
        if (it == weights.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    };
    const auto& emb_w = need("language_model.model.embed_tokens.weight");
    const auto& emb_s = need("language_model.model.embed_tokens.scales");
    const auto& emb_b = need("language_model.model.embed_tokens.biases");
    const uint32_t vocab = static_cast<uint32_t>(emb_w.shape(0));
    for (size_t i = 0; i < tok_ids.size(); ++i) {
        if (tok_ids[i] >= vocab) {
            throw std::runtime_error("bench_paged_sdpa: token id out of vocab range at index " +
                                     std::to_string(i) + " (id=" + std::to_string(tok_ids[i]) +
                                     ", vocab=" + std::to_string(vocab) + ")");
        }
    }
    const int total_len = static_cast<int>(tok_ids.size());
    mx::array ids(tok_ids.data(), mx::Shape{total_len}, mx::uint32);
    auto x = mx::dequantize(mx::take(emb_w, ids, 0), mx::take(emb_s, ids, 0),
                            mx::take(emb_b, ids, 0), 64, 8, "affine", std::nullopt, mx::bfloat16);

    auto proj = [&](const std::string& pfx) {
        return mx::quantized_matmul(x, need(pfx + ".weight"), need(pfx + ".scales"),
                                    need(pfx + ".biases"), true, 64, 8, "affine");
    };
    // q_proj outputs [total_len, 4096] viewed as [total_len, 8, 512]: first 256 per head is Q
    // (the second 256 is the output gate).
    auto q_4d = mx::reshape(mx::astype(proj("language_model.model.layers.3.self_attn.q_proj"),
                                       mx::bfloat16),
                            {total_len, 8, 512});
    auto q_slice = mx::slice(q_4d, {0, 0, 0}, {total_len, 8, 256});
    auto q_all = mx::contiguous(mx::transpose(q_slice, {1, 0, 2}));
    auto k_all = mx::contiguous(mx::transpose(
        mx::reshape(mx::astype(proj("language_model.model.layers.3.self_attn.k_proj"),
                               mx::bfloat16),
                    {total_len, 2, 256}),
        {1, 0, 2}));
    auto v_all = mx::contiguous(mx::transpose(
        mx::reshape(mx::astype(proj("language_model.model.layers.3.self_attn.v_proj"),
                               mx::bfloat16),
                    {total_len, 2, 256}),
        {1, 0, 2}));
    mx::eval({q_all, k_all, v_all});
    return {q_all, k_all, v_all, 8, 2, 256, 0.0625f};
}

template <class Fn>
double time_us(Fn&& fn) {
    mx::synchronize();
    const auto t0 = clk::now();
    fn();
    mx::synchronize();
    const auto t1 = clk::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

std::string sha256_hex(const void* data, size_t nbytes) {
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, static_cast<CC_LONG>(nbytes), out);
    static const char* hexd = "0123456789abcdef";
    std::string s(CC_SHA256_DIGEST_LENGTH * 2, '0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        s[static_cast<size_t>(i) * 2] = hexd[out[i] >> 4];
        s[static_cast<size_t>(i) * 2 + 1] = hexd[out[i] & 0xf];
    }
    return s;
}

void write_row(std::ofstream& csv, const std::string& cell, const char* phase, int ctx, int M,
               const std::string& arm, int round, double us, int parity_ok, const char* kind,
               int blocks) {
    csv << cell << "," << phase << "," << ctx << "," << M << "," << arm << "," << round << ","
        << us << "," << parity_ok << "," << kind << "," << blocks << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string ids_path;
    std::string out_csv;
    int warmup = 5;
    int rounds = 30;
    // --gates-only: run each cell's correctness gate once per arm and print
    // PARITY-OK, PARITY-FAIL or REFUSED. No warm-up, no timed round, no CSV.
    // --cell NAME (with --gates-only): run that one cell, so a launch that
    // ends the process cannot hide the cells after it.
    bool gates_only = false;
    std::string only_cell;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_path = argv[++i];
        else if (a == "--csv" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--gates-only") gates_only = true;
        else if (a == "--cell" && i + 1 < argc) only_cell = argv[++i];
    }
    const bool timed_args_ok = !out_csv.empty() && rounds == 30 && warmup == 5 && only_cell.empty();
    const bool gates_args_ok = gates_only && out_csv.empty();
    if (model_path.empty() || ids_path.empty() || !(gates_only ? gates_args_ok : timed_args_ok)) {
        std::fprintf(stderr,
                     "Usage: %s --model <Qwen3.5-0.8B-8bit/model.safetensors> --ids <32784.u32> "
                     "--csv <raw_samples.csv> [--warmup 5] [--rounds 30] (PR-PAGED-1: exactly these)\n"
                     "       %s --model <...> --ids <32784.u32> --gates-only [--cell NAME]\n",
                     argv[0], argv[0]);
        return 2;
    }
    const auto skip = [&](const std::string& cell) {
        return !only_cell.empty() && cell != only_cell;
    };

    const auto info = mx::device_info(mx::Device::gpu);
    const std::string arch = std::get<std::string>(info.at("architecture"));
    if (gates_only) {
        std::printf("arch=%s gates-only (no timed round)\n", arch.c_str());
    } else {
        std::printf("arch=%s warmup=%d rounds=%d\n", arch.c_str(), warmup, rounds);
    }

    const auto tok_ids = load_token_ids(ids_path);
    const auto t = load_real_layer3(model_path, tok_ids);

    std::ofstream csv;
    if (!gates_only) {
        csv.open(out_csv);
        if (!csv) {
            std::fprintf(stderr, "Cannot open CSV output: %s\n", out_csv.c_str());
            return 2;
        }
        csv << "cell,phase,ctx,M,arm,round,us,parity_ok,kind,blocks\n";
    }

    const uint32_t P = 16;
    const uint32_t slot_base = 64;

    // 1. Decode cells (M = 1): A1_paged vs B_mlx_sdpa.
    for (int ctx : {1024, 4096, 8192, 16384, 32768}) {
        const std::string cell = "decode_ctx" + std::to_string(ctx);
        if (skip(cell)) continue;
        const auto sel = rt::paged_sdpa_select(arch, ctx + 1, t.Hq, t.Hkv, 1, t.D);
        if (sel.kind == rt::PagedSdpaSelect::kUnsupported) {
            std::printf("REFUSED cell=%s arm=A1_paged reason=%s\n", cell.c_str(),
                        sel.refusal.c_str());
            continue;
        }
        const char* kind =
            sel.kind == rt::PagedSdpaSelect::kVector1Pass ? "1pass" : "2pass";

        auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, ctx, t.D});
        auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, ctx, t.D});
        auto built = build_paged_pool(k_ctx, v_ctx, P, slot_base);
        rt::PagedKvView kv{&built.pool, &built.block_table, static_cast<uint32_t>(ctx), P,
                           built.page_floats, slot_base};

        auto q1 = mx::contiguous(mx::slice(t.q_all, {0, ctx, 0}, {t.Hq, ctx + 1, t.D}));
        auto nk1 = mx::contiguous(mx::slice(t.k_all, {0, ctx, 0}, {t.Hkv, ctx + 1, t.D}));
        auto nv1 = mx::contiguous(mx::slice(t.v_all, {0, ctx, 0}, {t.Hkv, ctx + 1, t.D}));

        auto q4 = mx::reshape(q1, {1, t.Hq, 1, t.D});
        auto k4 = mx::contiguous(
            mx::reshape(mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, ctx + 1, t.D}),
                        {1, t.Hkv, ctx + 1, t.D}));
        auto v4 = mx::contiguous(
            mx::reshape(mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, ctx + 1, t.D}),
                        {1, t.Hkv, ctx + 1, t.D}));
        mx::eval({q1, nk1, nv1, q4, k4, v4});

        try {
            // Hard correctness gate before any timing.
            auto out_a1 = rt::paged_sdpa(q1, nk1, nv1, kv, t.scale, sel);
            auto out_b = mx::reshape(
                mx::fast::scaled_dot_product_attention(q4, k4, v4, t.scale, -1, ""),
                {t.Hq, 1, t.D});
            const auto b_a1 = to_bf16_bits(out_a1);
            const auto b_b = to_bf16_bits(out_b);
            if (b_a1.size() != b_b.size() ||
                std::memcmp(b_a1.data(), b_b.data(), b_a1.size() * sizeof(uint16_t)) != 0) {
                if (gates_only) {
                    std::printf("PARITY-FAIL cell=%s arm=A1_paged kind=%s blocks=%d\n",
                                cell.c_str(), kind, sel.blocks);
                    std::fflush(stdout);
                    continue;
                }
                std::fprintf(stderr, "PARITY-FAIL cell=%s arm=A1_paged vs B_mlx_sdpa\n",
                             cell.c_str());
                return 1;
            }
            if (gates_only) {
                std::printf("PARITY-OK cell=%s arm=A1_paged kind=%s blocks=%d\n", cell.c_str(),
                            kind, sel.blocks);
                std::printf("DIGEST cell=%s arm=A1_paged sha256=%s\n", cell.c_str(),
                            sha256_hex(b_a1.data(), b_a1.size() * sizeof(uint16_t)).c_str());
                std::fflush(stdout);
                continue;
            }

            auto run_a1 = [&]() {
                auto y = rt::paged_sdpa(q1, nk1, nv1, kv, t.scale, sel);
                y.eval();
            };
            auto run_b = [&]() {
                auto y = mx::fast::scaled_dot_product_attention(q4, k4, v4, t.scale, -1, "");
                y.eval();
            };

            for (int w = 0; w < warmup; ++w) {
                run_a1();
                run_b();
            }
            mx::synchronize();

            for (int r = 0; r < rounds; ++r) {
                double t_a1 = 0.0, t_b = 0.0;
                if (r % 2 == 0) {
                    t_a1 = time_us(run_a1);
                    t_b = time_us(run_b);
                } else {
                    t_b = time_us(run_b);
                    t_a1 = time_us(run_a1);
                }
                write_row(csv, cell, "decode", ctx, 1, "A1_paged", r, t_a1, 1, kind, sel.blocks);
                write_row(csv, cell, "decode", ctx, 1, "B_mlx_sdpa", r, t_b, 1, "mlx_sdpa", 0);
            }
            std::printf("TIMED %s kind=%s blocks=%d rounds=%d parity=OK\n", cell.c_str(), kind,
                        sel.blocks, rounds);
        } catch (const std::exception& e) {
            std::printf("REFUSED cell=%s arm=A1_paged reason=%s\n", cell.c_str(), e.what());
        }
    }

    // 2. Verify cells (M in {2, 4, 8, 16}, ctx in {4096, 8192, 16384, 32768}):
    //    V_rows_rr{R} vs S_seq_m1_rr{R} timed in the same rounds for each R in {1, 2, 4}.
    for (int ctx : {4096, 8192, 16384, 32768}) {
        auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, ctx, t.D});
        auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, ctx, t.D});
        auto built_v = build_paged_pool(k_ctx, v_ctx, P, slot_base);
        rt::PagedKvView kv_v{&built_v.pool, &built_v.block_table, static_cast<uint32_t>(ctx), P,
                             built_v.page_floats, slot_base};

        // M = 32 is outside the protocol's cells; the gates-only run tries it.
        std::vector<int> row_counts{2, 4, 8, 16};
        if (gates_only) row_counts.push_back(32);
        for (int M : row_counts) {
            const std::string cell =
                "verify_ctx" + std::to_string(ctx) + "_M" + std::to_string(M);
            if (skip(cell)) continue;
            if (ctx + M > kRequiredIdsCount) {
                std::printf("SKIPPED cell=%s reason=needs %d ids and the file holds %d\n",
                            cell.c_str(), ctx + M, kRequiredIdsCount);
                continue;
            }
            auto qm = mx::contiguous(mx::slice(t.q_all, {0, ctx, 0}, {t.Hq, ctx + M, t.D}));
            auto nkm = mx::contiguous(mx::slice(t.k_all, {0, ctx, 0}, {t.Hkv, ctx + M, t.D}));
            auto nvm = mx::contiguous(mx::slice(t.v_all, {0, ctx, 0}, {t.Hkv, ctx + M, t.D}));
            mx::eval({qm, nkm, nvm});

            struct RowStep {
                mx::array q, nk, nv;
                BuiltPool built;
                rt::PagedKvView kv;
                rt::PagedSdpaSelect sel;
            };
            std::vector<RowStep> seq_steps;
            seq_steps.reserve(static_cast<size_t>(M));
            bool seq_refused = false;
            std::string seq_refusal;
            for (int row = 0; row < M; ++row) {
                const int r_ctx = ctx + row;
                auto sel_r = rt::paged_sdpa_select_with_blocks(arch, r_ctx + 1, t.Hq, t.Hkv, 1,
                                                               t.D, 64);
                if (sel_r.kind == rt::PagedSdpaSelect::kUnsupported) {
                    seq_refused = true;
                    seq_refusal = sel_r.refusal;
                    break;
                }
                auto rk = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, r_ctx, t.D});
                auto rv = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, r_ctx, t.D});
                auto rb = build_paged_pool(rk, rv, P, slot_base);
                auto qr = mx::contiguous(
                    mx::slice(t.q_all, {0, r_ctx, 0}, {t.Hq, r_ctx + 1, t.D}));
                auto nkr = mx::contiguous(
                    mx::slice(t.k_all, {0, r_ctx, 0}, {t.Hkv, r_ctx + 1, t.D}));
                auto nvr = mx::contiguous(
                    mx::slice(t.v_all, {0, r_ctx, 0}, {t.Hkv, r_ctx + 1, t.D}));
                mx::eval({qr, nkr, nvr});
                RowStep step{qr, nkr, nvr, std::move(rb), {}, sel_r};
                seq_steps.push_back(std::move(step));
            }
            // In a gates-only run a refused reference does not end the cell:
            // the row arms are still launched, with parity unchecked.
            bool have_reference = true;
            if (seq_refused) {
                std::printf("REFUSED cell=%s arm=S_seq_m1 reason=%s\n", cell.c_str(),
                            seq_refusal.c_str());
                if (!gates_only) continue;
                have_reference = false;
                seq_steps.clear();
            }
            for (int row = 0; row < static_cast<int>(seq_steps.size()); ++row) {
                auto& s = seq_steps[static_cast<size_t>(row)];
                s.kv = rt::PagedKvView{&s.built.pool, &s.built.block_table,
                                       static_cast<uint32_t>(ctx + row), P, s.built.page_floats,
                                       slot_base};
            }

            std::vector<std::vector<uint16_t>> seq_bits(static_cast<size_t>(M));
            try {
                for (int row = 0; have_reference && row < M; ++row) {
                    auto& s = seq_steps[static_cast<size_t>(row)];
                    seq_bits[static_cast<size_t>(row)] =
                        to_bf16_bits(rt::paged_sdpa(s.q, s.nk, s.nv, s.kv, t.scale, s.sel));
                }
                if (gates_only && have_reference) {
                    std::printf("LAUNCH-OK cell=%s arm=S_seq_m1 kind=2pass blocks=64\n",
                                cell.c_str());
                    std::fflush(stdout);
                }
            } catch (const std::exception& e) {
                std::printf("REFUSED cell=%s arm=S_seq_m1 reason=%s\n", cell.c_str(), e.what());
                if (!gates_only) continue;
                have_reference = false;
            }

            auto run_seq = [&]() {
                std::vector<mx::array> outs;
                outs.reserve(static_cast<size_t>(M));
                for (int row = 0; row < M; ++row) {
                    auto& s = seq_steps[static_cast<size_t>(row)];
                    outs.push_back(rt::paged_sdpa(s.q, s.nk, s.nv, s.kv, t.scale, s.sel));
                }
                mx::eval(outs);
            };

            for (int rr : {1, 2, 4}) {
                const std::string v_arm = "V_rows_rr" + std::to_string(rr);
                const std::string s_arm = "S_seq_m1_rr" + std::to_string(rr);
                rt::PagedSdpaRowsConfig cfg{rr, 4, 64, 8};
                try {
                    const auto v_bits =
                        to_bf16_bits(rt::paged_sdpa_rows(qm, nkm, nvm, kv_v, t.scale, arch, cfg));
                    bool rows_equal = true;
                    for (int row = 0; have_reference && row < M; ++row) {
                        for (int h = 0; h < t.Hq; ++h) {
                            const size_t boff = (static_cast<size_t>(h) * M + row) * t.D;
                            const size_t roff = static_cast<size_t>(h) * t.D;
                            if (std::memcmp(&v_bits[boff],
                                            &seq_bits[static_cast<size_t>(row)][roff],
                                            static_cast<size_t>(t.D) * sizeof(uint16_t)) != 0) {
                                if (gates_only) {
                                    if (rows_equal) {
                                        std::printf(
                                            "PARITY-FAIL cell=%s arm=%s kind=2pass_rows "
                                            "blocks=64 first_row=%d first_head=%d\n",
                                            cell.c_str(), v_arm.c_str(), row, h);
                                    }
                                    rows_equal = false;
                                    continue;
                                }
                                std::fprintf(stderr, "PARITY-FAIL cell=%s arm=%s row=%d head=%d\n",
                                             cell.c_str(), v_arm.c_str(), row, h);
                                return 1;
                            }
                        }
                    }
                    if (gates_only) {
                        if (!have_reference) {
                            std::printf("LAUNCH-OK cell=%s arm=%s kind=2pass_rows blocks=64 "
                                        "parity=UNCHECKED (reference refused)\n",
                                        cell.c_str(), v_arm.c_str());
                        } else if (rows_equal) {
                            std::printf("PARITY-OK cell=%s arm=%s kind=2pass_rows blocks=64\n",
                                        cell.c_str(), v_arm.c_str());
                            std::printf("DIGEST cell=%s arm=%s sha256=%s\n", cell.c_str(),
                                        v_arm.c_str(),
                                        sha256_hex(v_bits.data(), v_bits.size() * sizeof(uint16_t))
                                            .c_str());
                        }
                        std::fflush(stdout);
                        continue;
                    }

                    auto run_v = [&]() {
                        auto y = rt::paged_sdpa_rows(qm, nkm, nvm, kv_v, t.scale, arch, cfg);
                        y.eval();
                    };

                    for (int w = 0; w < warmup; ++w) {
                        run_v();
                        run_seq();
                    }
                    mx::synchronize();

                    for (int r = 0; r < rounds; ++r) {
                        double t_v = 0.0, t_s = 0.0;
                        if (r % 2 == 0) {
                            t_v = time_us(run_v);
                            t_s = time_us(run_seq);
                        } else {
                            t_s = time_us(run_seq);
                            t_v = time_us(run_v);
                        }
                        write_row(csv, cell, "verify", ctx, M, v_arm, r, t_v, 1, "2pass_rows", 64);
                        write_row(csv, cell, "verify", ctx, M, s_arm, r, t_s, 1, "2pass", 64);
                    }
                    std::printf("TIMED %s %s vs %s rounds=%d parity=OK\n", cell.c_str(),
                                v_arm.c_str(), s_arm.c_str(), rounds);
                } catch (const std::exception& e) {
                    std::printf("REFUSED cell=%s arm=%s reason=%s\n", cell.c_str(), v_arm.c_str(),
                                e.what());
                }
            }
        }
    }

    if (gates_only) {
        std::printf("DONE gates-only\n");
        return 0;
    }
    csv.close();
    std::printf("DONE raw_samples=%s\n", out_csv.c_str());
    return 0;
}
