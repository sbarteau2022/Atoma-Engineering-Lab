// Provenance: written in this repository for PR-PAGED-1 (ONE_MIND.md section 6) and
// intake IR-A-PAGED-01; first commit 90e3451. No sandbox/*/MANIFEST.sha256 lists this file.
// Correctness, refusal-by-name, parity (vs MLX SDPA bitwise and vs native/rt
// f32 CPU reference oracle), and bitwise memcmp row-invariance tests for
// native/rt/rt_paged_sdpa.{h,cpp} on Apple Silicon.
//
// Uses real weights from a Qwen3.5-0.8B-8bit safetensors checkpoint passed via
// argv[1] (no invented weights, no environment variable reads).
// The served executor's source is included (not linked) so the test can call its host row write,
// rt::rt_scatter_kv_rows, which has internal linkage; PR-PAGED-5 checks W's pool against it.
#include "rt_mlx_model_executor.cpp"
#include "rt_attention_reference.h"
#include "rt_paged_sdpa.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "mlx/device.h"
#include "mlx/io.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;


namespace {

int g_failed = 0;

void expect_true(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failed;
    }
}

void expect_throws_containing(const std::function<void()>& fn, const char* needle, const char* label) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (%s): expected throw containing '%s', but succeeded\n", label, needle);
        ++g_failed;
    } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL (%s): got '%s', expected substring '%s'\n", label, e.what(), needle);
            ++g_failed;
        }
    }
}

std::vector<uint16_t> to_bf16_bits(mx::array a) {
    a = mx::contiguous(a);
    a.eval();
    const auto* p = a.data<mx::bfloat16_t>();
    std::vector<uint16_t> out(a.size());
    std::memcpy(out.data(), p, a.size() * sizeof(uint16_t));
    return out;
}

std::vector<float> to_f32(mx::array a) {
    a = mx::contiguous(mx::astype(a, mx::float32));
    a.eval();
    const auto* p = a.data<float>();
    return std::vector<float>(p, p + a.size());
}

// Build a non-contiguous paged KV pool [num_pages, page_floats] bf16 and a
// deterministic shuffled block table [num_blocks] uint32 from K/V [Hkv, ctx, D] bf16.
struct BuiltPool {
    mx::array pool;
    mx::array block_table;
    std::vector<uint32_t> bt_host;
    uint32_t page_tokens;
    uint32_t page_floats;
    uint32_t slot_base;
};

BuiltPool build_paged_pool(const mx::array& k_ctx, const mx::array& v_ctx, uint32_t page_tokens,
                           uint32_t slot_base, uint32_t extra_tail_floats) {
    const int Hkv = k_ctx.shape(0);
    const uint32_t ctx = static_cast<uint32_t>(k_ctx.shape(1));
    const int D = k_ctx.shape(2);
    const uint32_t num_blocks = (ctx + page_tokens - 1) / page_tokens;
    const uint32_t num_pages = num_blocks + 5;  // extra unreferenced pages to catch bad offsets
    const uint32_t slot_elems = 2 * page_tokens * static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D);
    const uint32_t page_floats = slot_base + slot_elems + extra_tail_floats;

    // Deterministic non-identity page assignment (reversed with stride).
    std::vector<uint32_t> bt(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        bt[b] = num_pages - 1 - b;
    }

    const auto k_bits = to_bf16_bits(k_ctx);
    const auto v_bits = to_bf16_bits(v_ctx);
    std::vector<uint16_t> pool_bits(static_cast<size_t>(num_pages) * page_floats, 0x7FC0u);  // NaN sentinel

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
    return {pool, block_table, bt, page_tokens, page_floats, slot_base};
}

// Project real Qwen3.5-0.8B embeddings through layer 3's real q_proj, k_proj, v_proj.
struct RealLayer3Tensors {
    mx::array q_all;  // [Hq=8, total_len, D=256] bf16
    mx::array k_all;  // [Hkv=2, total_len, D=256] bf16
    mx::array v_all;  // [Hkv=2, total_len, D=256] bf16
    int Hq = 8;
    int Hkv = 2;
    int D = 256;
    float scale = 0.0625f;  // 1 / sqrt(256)
};

RealLayer3Tensors load_real_qwen35_layer3(const std::string& safetensors_path, int total_len) {
    auto [weights, meta] = mx::load_safetensors(safetensors_path);
    auto need = [&](const std::string& name) -> const mx::array& {
        auto it = weights.find(name);
        if (it == weights.end()) {
            throw std::runtime_error("missing tensor in safetensors: " + name);
        }
        return it->second;
    };

    const auto& emb_w = need("language_model.model.embed_tokens.weight");
    const auto& emb_s = need("language_model.model.embed_tokens.scales");
    const auto& emb_b = need("language_model.model.embed_tokens.biases");

    // Deterministic real vocabulary token indices spanning the vocabulary.
    std::vector<uint32_t> tok_ids(static_cast<size_t>(total_len));
    const uint32_t vocab = static_cast<uint32_t>(emb_w.shape(0));
    for (int i = 0; i < total_len; ++i) {
        tok_ids[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 257 + 17) % vocab);
    }
    mx::array ids(tok_ids.data(), mx::Shape{total_len}, mx::uint32);
    auto x = mx::dequantize(mx::take(emb_w, ids, 0), mx::take(emb_s, ids, 0),
                            mx::take(emb_b, ids, 0), 64, 8, "affine", std::nullopt, mx::bfloat16);

    const auto& q_w = need("language_model.model.layers.3.self_attn.q_proj.weight");
    const auto& q_s = need("language_model.model.layers.3.self_attn.q_proj.scales");
    const auto& q_b = need("language_model.model.layers.3.self_attn.q_proj.biases");
    const auto& k_w = need("language_model.model.layers.3.self_attn.k_proj.weight");
    const auto& k_s = need("language_model.model.layers.3.self_attn.k_proj.scales");
    const auto& k_b = need("language_model.model.layers.3.self_attn.k_proj.biases");
    const auto& v_w = need("language_model.model.layers.3.self_attn.v_proj.weight");
    const auto& v_s = need("language_model.model.layers.3.self_attn.v_proj.scales");
    const auto& v_b = need("language_model.model.layers.3.self_attn.v_proj.biases");

    // q_proj outputs [total_len, 4096] viewed as [total_len, 8, 512]: first 256 of each head is Q
    // (the second 256 is the output gate).
    auto q_full = mx::quantized_matmul(x, q_w, q_s, q_b, true, 64, 8, "affine");
    auto q_4d = mx::reshape(mx::astype(q_full, mx::bfloat16), {total_len, 8, 512});
    auto q_slice = mx::slice(q_4d, {0, 0, 0}, {total_len, 8, 256});
    auto q_all = mx::contiguous(mx::transpose(q_slice, {1, 0, 2}));

    auto k_proj = mx::quantized_matmul(x, k_w, k_s, k_b, true, 64, 8, "affine");
    auto k_all = mx::contiguous(
        mx::transpose(mx::reshape(mx::astype(k_proj, mx::bfloat16), {total_len, 2, 256}), {1, 0, 2}));

    auto v_proj = mx::quantized_matmul(x, v_w, v_s, v_b, true, 64, 8, "affine");
    auto v_all = mx::contiguous(
        mx::transpose(mx::reshape(mx::astype(v_proj, mx::bfloat16), {total_len, 2, 256}), {1, 0, 2}));

    mx::eval({q_all, k_all, v_all});
    return {q_all, k_all, v_all, 8, 2, 256, 0.0625f};
}

void test_refusals_by_name(const std::string& arch) {
    // Selection refusals
    auto check_unsup = [](const rt::PagedSdpaSelect& sel, const char* needle, const char* label) {
        expect_true(sel.kind == rt::PagedSdpaSelect::kUnsupported, label);
        if (sel.refusal.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL (%s): refusal='%s', expected '%s'\n", label,
                         sel.refusal.c_str(), needle);
            ++g_failed;
        }
    };

    check_unsup(rt::paged_sdpa_select("", 64, 8, 2, 1, 256), "empty GPU architecture", "empty arch");
    check_unsup(rt::paged_sdpa_select(arch, 0, 8, 2, 1, 256), "N must be positive", "N=0");
    check_unsup(rt::paged_sdpa_select(arch, 64, 8, 2, 0, 256), "outside vector range", "L=0");
    check_unsup(rt::paged_sdpa_select(arch, 64, 8, 2, 9, 256), "outside vector range", "L=9");
    check_unsup(rt::paged_sdpa_select(arch, 64, 8, 0, 1, 256), "Hkv must be positive", "Hkv=0");
    check_unsup(rt::paged_sdpa_select(arch, 64, 7, 2, 1, 256), "positive multiple of Hkv", "Hq%Hkv!=0");
    check_unsup(rt::paged_sdpa_select(arch, 64, 8, 2, 1, 100), "not in {64, 96, 128, 256}", "D=100");
    check_unsup(rt::paged_sdpa_select(arch, 2, 8, 2, 4, 256), "exceeds key length N", "L>N");
    check_unsup(rt::paged_sdpa_select(arch, 64, 16, 2, 5, 256), "L * gqa exceeds", "L*gqa>32");
    check_unsup(rt::paged_sdpa_select(arch, 8192, 16, 2, 1, 128), "sdpa_vector_2pass_1_gqa", "gqa_2pass");

    // paged_sdpa_select_with_blocks typed block count validation
    check_unsup(rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 256, 0),
                "positive multiple of 32", "blocks=0");
    check_unsup(rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 256, -32),
                "positive multiple of 32", "blocks=-32");
    check_unsup(rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 256, 48),
                "positive multiple of 32", "blocks=48");
    check_unsup(rt::paged_sdpa_select_with_blocks("applegpu_g13g", 512, 8, 2, 1, 256, 64),
                "1-pass vector kernel", "with_blocks on 1-pass shape");

    // Selection does not read the pipeline. blocks=128 at D=256 is a
    // two-pass shape. The launch refuses it when the second stage's
    // ordered reduction does not fit the compiled pipeline.
    const auto sel128 =
        rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 256, 128);
    expect_true(sel128.kind == rt::PagedSdpaSelect::kVector2Pass && sel128.blocks == 128,
                "blocks=128 at D=256 is selected from the shape alone");

    const auto ok_sel = rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 256, 64);
    expect_true(ok_sel.kind == rt::PagedSdpaSelect::kVector2Pass && ok_sel.blocks == 64,
                "paged_sdpa_select_with_blocks accepts valid blocks=64 at D=256");
    const auto ok_sel_d128 = rt::paged_sdpa_select_with_blocks(arch, 4096, 8, 2, 1, 128, 128);
    expect_true(ok_sel_d128.kind == rt::PagedSdpaSelect::kVector2Pass && ok_sel_d128.blocks == 128,
                "paged_sdpa_select_with_blocks accepts valid blocks=128 at D=128");

    // Runtime refusals: F1 (new_v dtype), S1 (page_tokens=0, null pointers), F2 (s/d arch transition)
    mx::array q = mx::zeros({8, 1, 256}, mx::bfloat16);
    mx::array nk = mx::zeros({2, 1, 256}, mx::bfloat16);
    mx::array nv_f32 = mx::zeros({2, 1, 256}, mx::float32);
    mx::array nv = mx::zeros({2, 1, 256}, mx::bfloat16);
    mx::array pool = mx::zeros({4, 2 * 16 * 2 * 256}, mx::bfloat16);
    mx::array bt = mx::zeros({4}, mx::uint32);
    mx::eval({q, nk, nv_f32, nv, pool, bt});

    rt::PagedKvView good_kv{&pool, &bt, 16, 16, 2 * 16 * 2 * 256, 0};
    auto sel1 = rt::paged_sdpa_select(arch, 17, 8, 2, 1, 256);

    expect_throws_containing([&]() { rt::paged_sdpa(q, nk, nv_f32, good_kv, 0.0625f, sel1); },
                             "bfloat16", "audit F1 new_v float32");

    rt::PagedKvView zero_p = good_kv;
    zero_p.page_tokens = 0;
    expect_throws_containing([&]() { rt::paged_sdpa(q, nk, nv, zero_p, 0.0625f, sel1); },
                             "page_tokens must be positive", "audit S1 page_tokens=0");

    rt::PagedKvView null_pool = good_kv;
    null_pool.pool = nullptr;
    expect_throws_containing([&]() { rt::paged_sdpa(q, nk, nv, null_pool, 0.0625f, sel1); },
                             "kv.pool is null", "null pool");

    // Audit 2026-12-28 D1: a single table that names a page the pool does not have (the pool has 4) is refused
    // before a launch, as paged_sdpa_streams refuses it; a page past the context (padding) is checked too.
    for (const uint32_t at : {0u, 3u}) {
        uint32_t host[4] = {0, 1, 2, 3};
        host[at] = 4;
        mx::array outside(host, mx::Shape{4}, mx::uint32);
        mx::eval({outside});
        rt::PagedKvView kv_out = good_kv;
        kv_out.block_table = &outside;
        const std::string needle =
            "block table names a page outside the pool (block=" + std::to_string(at) + ", page=4, pages=4)";
        expect_throws_containing([&]() { rt::paged_sdpa(q, nk, nv, kv_out, 0.0625f, sel1); }, needle.c_str(),
                                 at == 0 ? "D1 page outside the pool" : "D1 padding page outside the pool");
    }

    // paged_sdpa_rows config refusals
    mx::array q4 = mx::zeros({8, 4, 256}, mx::bfloat16);
    mx::array nk4 = mx::zeros({2, 4, 256}, mx::bfloat16);
    mx::array nv4 = mx::zeros({2, 4, 256}, mx::bfloat16);
    mx::eval({q4, nk4, nv4});
    rt::PagedKvView kv_4k{&pool, &bt, 4096, 16, 2 * 16 * 2 * 256, 0};
    {
        const int page_floats = 2 * 16 * 2 * 256;
        mx::array pool4k = mx::zeros({261, page_floats}, mx::bfloat16);
        std::vector<uint32_t> host(256);
        for (uint32_t i = 0; i < host.size(); ++i) host[i] = i;
        mx::array bt4k(host.data(), {256}, mx::uint32);
        mx::eval({pool4k, bt4k});
        rt::PagedKvView kv_launch{&pool4k, &bt4k, 4096, 16,
                                  static_cast<uint32_t>(page_floats), 0};
        const auto launch128 =
            rt::paged_sdpa_select_with_blocks(arch, 4097, 8, 2, 1, 256, 128);
        expect_true(launch128.kind == rt::PagedSdpaSelect::kVector2Pass,
                    "launch blocks=128 is still a two-pass selection");
        expect_throws_containing(
            [&]() { rt::paged_sdpa(q, nk, nv, kv_launch, 0.0625f, launch128); },
            "exceeds base GPU kVec2p2 threadgroup limit",
            "launch refuses blocks=128 at D=256");
    }

    expect_throws_containing(
        [&]() { rt::paged_sdpa_rows(q4, nk4, nv4, kv_4k, 0.0625f, arch, {3, 4, 64}); },
        "power of two", "rows_per_simdgroup=3");
    expect_throws_containing(
        [&]() { rt::paged_sdpa_rows(q4, nk4, nv4, kv_4k, 0.0625f, arch, {1, 0, 64}); },
        "tile_k must be in 1..8", "tile_k=0");
    expect_throws_containing(
        [&]() { rt::paged_sdpa_rows(q4, nk4, nv4, kv_4k, 0.0625f, arch, {1, 4, 48}); },
        "positive multiple of 32", "cfg.blocks=48");

    // Audit F2: on 's' arch with gqa=4 (n_simds=4? use Hq=16,Hkv=2 => gqa=8, n_simds=8 > 4),
    // blocks transitions from 128 at N=8192 to 256 at N=8193. Without explicit cfg.blocks,
    // paged_sdpa_rows MUST refuse!
    mx::array q_s = mx::zeros({16, 4, 256}, mx::bfloat16);
    mx::array bt_big = mx::zeros({600}, mx::uint32);
    mx::eval({q_s, bt_big});
    rt::PagedKvView kv_f2{&pool, &bt_big, 8190, 16, 2 * 16 * 2 * 256, 0};
    expect_throws_containing(
        [&]() { rt::paged_sdpa_rows(q_s, nk4, nv4, kv_f2, 0.0625f, "applegpu_g15s", {1, 4, 0}); },
        "default blocks changes", "audit F2 s-arch boundary refusal");

    std::printf("PASS test_refusals_by_name\n");
}

void test_mlx_bitwise_and_cpu_oracle_parity(const RealLayer3Tensors& t, const std::string& arch) {
    const uint32_t P = 16;
    const uint32_t slot_base = 64;
    const uint32_t extra_tail = 32;

    struct Case {
        uint32_t ctx;
        int L;
        int explicit_blocks;  // 0 = default select
    };
    const std::vector<Case> cases = {
        {64, 1, 0},     // 1-pass decode
        {64, 4, 0},     // 1-pass causal multi-row
        {512, 1, 0},    // 1-pass decode
        {4096, 1, 0},   // 2-pass decode (default blocks=64 on M1)
        {4096, 4, 0},   // 2-pass causal multi-row, fits in one group on this M1
        {4096, 6, 0},   // 2-pass causal, first stage exceeds the pipeline maximum
        {4096, 8, 0},   // 2-pass causal, first stage at the full query grid
        {4096, 1, 64},  // 2-pass decode with explicit typed blocks=64
        {8192, 1, 0},   // 2-pass long decode
    };

    for (const auto& c : cases) {
        const uint32_t N = c.ctx + static_cast<uint32_t>(c.L);
        auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(c.ctx), t.D});
        auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(c.ctx), t.D});
        auto q = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(c.ctx), 0},
                                          {t.Hq, static_cast<int>(N), t.D}));
        auto new_k = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(c.ctx), 0},
                                              {t.Hkv, static_cast<int>(N), t.D}));
        auto new_v = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(c.ctx), 0},
                                              {t.Hkv, static_cast<int>(N), t.D}));
        auto k_full = mx::contiguous(mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D}));
        auto v_full = mx::contiguous(mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D}));

        auto built = build_paged_pool(k_ctx, v_ctx, P, slot_base, extra_tail);
        rt::PagedKvView kv{&built.pool, &built.block_table, c.ctx, P, built.page_floats, slot_base};

        rt::PagedSdpaSelect sel =
            c.explicit_blocks > 0
                ? rt::paged_sdpa_select_with_blocks(arch, static_cast<int>(N), t.Hq, t.Hkv, c.L, t.D,
                                                    c.explicit_blocks)
                : rt::paged_sdpa_select(arch, static_cast<int>(N), t.Hq, t.Hkv, c.L, t.D);
        expect_true(sel.kind != rt::PagedSdpaSelect::kUnsupported, "case selection supported");

        auto got = rt::paged_sdpa(q, new_k, new_v, kv, t.scale, sel);

        // Frontier baseline: stock MLX SDPA on the exact same contiguous K/V tensors.
        auto q4d = mx::reshape(q, {1, t.Hq, c.L, t.D});
        auto k4d = mx::reshape(k_full, {1, t.Hkv, static_cast<int>(N), t.D});
        auto v4d = mx::reshape(v_full, {1, t.Hkv, static_cast<int>(N), t.D});
        const std::string mask_mode = c.L > 1 ? "causal" : "";
        auto ref_mlx = mx::reshape(
            mx::fast::scaled_dot_product_attention(q4d, k4d, v4d, t.scale, -1, mask_mode),
            {t.Hq, c.L, t.D});

        const auto got_bits = to_bf16_bits(got);
        const auto ref_bits = to_bf16_bits(ref_mlx);
        size_t diff_elems = 0;
        for (size_t i = 0; i < got_bits.size() && i < ref_bits.size(); ++i) {
            if (got_bits[i] != ref_bits[i]) ++diff_elems;
        }
        const bool bit_eq = got_bits.size() == ref_bits.size() && diff_elems == 0;
        std::printf("  [%s] parity ctx=%u L=%d kind=%s blocks=%d explicit_blocks=%d elems=%zu "
                    "diff_elems=%zu mlx_bit_eq=%s\n",
                    bit_eq ? "PASS" : "FAIL", c.ctx, c.L,
                    sel.kind == rt::PagedSdpaSelect::kVector1Pass ? "1pass" : "2pass", sel.blocks,
                    c.explicit_blocks, got_bits.size(), diff_elems, bit_eq ? "YES" : "NO");
        if (!bit_eq) {
            std::fprintf(stderr, "FAIL mlx bitwise parity: ctx=%u L=%d explicit_blocks=%d\n",
                         c.ctx, c.L, c.explicit_blocks);
            ++g_failed;
        }

        // Bounded-error parity vs native/rt f32 CPU reference oracle on ctx=64 and ctx=4096 (L=1).
        if ((c.ctx == 64 || c.ctx == 4096) && c.L == 1 && c.explicit_blocks == 0) {
            rt::KvLayout layout;
            layout.page_tokens = P;
            layout.slots.push_back(rt::KvSlot{0, static_cast<uint32_t>(t.Hkv),
                                              static_cast<uint32_t>(t.D), 0});
            layout.layer_slot.push_back(0);
            const uint32_t num_pages = (N + P - 1) / P;
            rt::PagePool cpu_pool(num_pages, 0, layout.page_floats());
            auto pages = cpu_pool.alloc(num_pages);

            const auto k_f32 = to_f32(k_full);  // [Hkv, N, D]
            const auto v_f32 = to_f32(v_full);  // [Hkv, N, D]
            const auto q_f32 = to_f32(q);       // [Hq, 1, D]

            for (uint32_t pos = 0; pos < N; ++pos) {
                float* page_ptr = cpu_pool.data(pages[pos / P]);
                const uint32_t slot = pos % P;
                for (int h = 0; h < t.Hkv; ++h) {
                    const size_t src = (static_cast<size_t>(h) * N + pos) * t.D;
                    float* k_dst = page_ptr + layout.offset(0, 0, slot, static_cast<uint32_t>(h));
                    float* v_dst = page_ptr + layout.offset(0, 1, slot, static_cast<uint32_t>(h));
                    std::memcpy(k_dst, &k_f32[src], static_cast<size_t>(t.D) * sizeof(float));
                    std::memcpy(v_dst, &v_f32[src], static_cast<size_t>(t.D) * sizeof(float));
                }
            }

            rt::OwnedPlan plan;
            plan.mode = RT_MODE_DETERMINISTIC;
            plan.plan_id = 1;
            plan.tokens = {0};
            plan.cu_seqlens = {0, 1};
            plan.block_table = pages;
            rt_seq_plan sp{};
            sp.seq_id = 1;
            sp.query_len = 1;
            sp.context_len = c.ctx;
            sp.first_position = c.ctx;
            sp.block_offset = 0;
            sp.block_count = num_pages;
            sp.sample.kind = RT_SAMPLE_GREEDY;
            plan.seqs.push_back(sp);

            rt::AttentionParams params{layout, 0, static_cast<uint32_t>(t.Hq), 0, t.scale};
            std::vector<float> cpu_out(static_cast<size_t>(t.Hq) * t.D, 0.0f);
            rt::paged_attention_reference(q_f32.data(), cpu_out.data(), params, plan, cpu_pool);

            const auto got_f32 = to_f32(got);
            float max_abs = 0.0f;
            for (size_t i = 0; i < cpu_out.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(got_f32[i] - cpu_out[i]));
            }
            std::printf("  oracle parity ctx=%u L=%d: mlx_bit_eq=%s cpu_f32_max_abs=%.6g\n",
                        c.ctx, c.L, bit_eq ? "YES" : "NO", max_abs);
            expect_true(max_abs < 2e-2f, "bounded-error parity vs native/rt f32 CPU oracle (< 2e-2)");
        }
    }
    std::printf("PASS test_mlx_bitwise_and_cpu_oracle_parity\n");
}

void test_row_invariance_bitwise(const RealLayer3Tensors& t, const std::string& arch) {
    const uint32_t ctx = 4096;
    const uint32_t P = 16;
    const uint32_t slot_base = 64;
    const int max_m = 32;

    auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(ctx), t.D});
    auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(ctx), t.D});
    auto built = build_paged_pool(k_ctx, v_ctx, P, slot_base, 32);
    rt::PagedKvView kv{&built.pool, &built.block_table, ctx, P, built.page_floats, slot_base};

    // Test default blocks (64 on M1) and explicit typed blocks (32 and 64).
    for (int explicit_blocks : {0, 32, 64}) {
        // Compute sequential M=1 references for each row r in [0, max_m).
        std::vector<std::vector<uint16_t>> refs(static_cast<size_t>(max_m));
        for (int r = 0; r < max_m; ++r) {
            const uint32_t r_ctx = ctx + static_cast<uint32_t>(r);
            auto rk_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(r_ctx), t.D});
            auto rv_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(r_ctx), t.D});
            auto r_built = build_paged_pool(rk_ctx, rv_ctx, P, slot_base, 32);
            rt::PagedKvView r_kv{&r_built.pool, &r_built.block_table, r_ctx, P,
                                 r_built.page_floats, slot_base};

            auto qr = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(r_ctx), 0},
                                               {t.Hq, static_cast<int>(r_ctx) + 1, t.D}));
            auto nkr = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(r_ctx), 0},
                                                {t.Hkv, static_cast<int>(r_ctx) + 1, t.D}));
            auto nvr = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(r_ctx), 0},
                                                {t.Hkv, static_cast<int>(r_ctx) + 1, t.D}));

            auto sel = explicit_blocks > 0
                           ? rt::paged_sdpa_select_with_blocks(arch, static_cast<int>(r_ctx) + 1,
                                                               t.Hq, t.Hkv, 1, t.D, explicit_blocks)
                           : rt::paged_sdpa_select(arch, static_cast<int>(r_ctx) + 1, t.Hq, t.Hkv, 1,
                                                   t.D);
            refs[static_cast<size_t>(r)] = to_bf16_bits(rt::paged_sdpa(qr, nkr, nvr, r_kv, t.scale, sel));
        }

        const int ms[] = {1, 2, 3, 4, 5, 8, 9, 16, 32};
        int setup_count = 0;
        for (int rr : {1, 2, 4}) {
            for (int M : ms) {
                auto qm = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(ctx), 0},
                                                   {t.Hq, static_cast<int>(ctx) + M, t.D}));
                auto nkm = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(ctx), 0},
                                                    {t.Hkv, static_cast<int>(ctx) + M, t.D}));
                auto nvm = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(ctx), 0},
                                                    {t.Hkv, static_cast<int>(ctx) + M, t.D}));
                rt::PagedSdpaRowsConfig cfg{rr, 4, explicit_blocks, 8};
                auto out = rt::paged_sdpa_rows(qm, nkm, nvm, kv, t.scale, arch, cfg);
                const auto bits = to_bf16_bits(out);

                // Compare every row r in [0, M) across all Hq heads by exact memcmp.
                int diff_rows = 0;
                for (int r = 0; r < M; ++r) {
                    bool row_eq = true;
                    for (int h = 0; h < t.Hq; ++h) {
                        const size_t batch_off = (static_cast<size_t>(h) * M + r) * t.D;
                        const size_t ref_off = static_cast<size_t>(h) * t.D;
                        if (std::memcmp(&bits[batch_off], &refs[static_cast<size_t>(r)][ref_off],
                                        static_cast<size_t>(t.D) * sizeof(uint16_t)) != 0) {
                            row_eq = false;
                            break;
                        }
                    }
                    if (!row_eq) {
                        ++diff_rows;
                        std::fprintf(stderr,
                                     "FAIL row invariance: blocks=%d rr=%d M=%d row=%d differs\n",
                                     explicit_blocks, rr, M, r);
                        ++g_failed;
                    }
                }
                ++setup_count;
                std::printf("  [%s] row_invariance blocks=%d rr=%d M=%d rows=%d diff_rows=%d\n",
                            diff_rows == 0 ? "PASS" : "FAIL", explicit_blocks, rr, M, M, diff_rows);
            }
        }
        expect_true(setup_count == 27, "27 setups per block setting");

        // 32 simdgroups does not fit the D=256 row pipeline. The launch must
        // still match the one-row calls already computed above.
        const int wide_m[] = {8, 16, 32};
        for (int rr : {1, 2, 4}) {
            for (int M : wide_m) {
                auto qm = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(ctx), 0},
                                                   {t.Hq, static_cast<int>(ctx) + M, t.D}));
                auto nkm = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(ctx), 0},
                                                    {t.Hkv, static_cast<int>(ctx) + M, t.D}));
                auto nvm = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(ctx), 0},
                                                    {t.Hkv, static_cast<int>(ctx) + M, t.D}));
                rt::PagedSdpaRowsConfig cfg{rr, 4, explicit_blocks, 32};
                auto out = rt::paged_sdpa_rows(qm, nkm, nvm, kv, t.scale, arch, cfg);
                const auto bits = to_bf16_bits(out);
                int diff_rows = 0;
                for (int r = 0; r < M; ++r) {
                    bool row_eq = true;
                    for (int h = 0; h < t.Hq; ++h) {
                        const size_t batch_off = (static_cast<size_t>(h) * M + r) * t.D;
                        const size_t ref_off = static_cast<size_t>(h) * t.D;
                        if (std::memcmp(&bits[batch_off], &refs[static_cast<size_t>(r)][ref_off],
                                        static_cast<size_t>(t.D) * sizeof(uint16_t)) != 0) {
                            row_eq = false;
                            break;
                        }
                    }
                    if (!row_eq) {
                        ++diff_rows;
                        std::fprintf(stderr,
                                     "FAIL wide row invariance: blocks=%d rr=%d M=%d row=%d\n",
                                     explicit_blocks, rr, M, r);
                        ++g_failed;
                    }
                }
                std::printf("  [%s] wide_row_invariance blocks=%d rr=%d M=%d sg=32 diff_rows=%d\n",
                            diff_rows == 0 ? "PASS" : "FAIL", explicit_blocks, rr, M, diff_rows);
            }
        }
    }
    std::printf("PASS test_row_invariance_bitwise (81 setups at 8 simdgroups, plus M in "
                "{8,16,32} at 32 simdgroups; rr in {1,2,4}, blocks in {default(0),32,64})\n");
}

// gqa = 32 does not fit one group at D = 256: 32 lanes times 32 heads is
// above the compiled pipeline maximum, so heads are split across groups.
// Each row must still match its one-row call. K and V are one head of the
// checkpoint. The 32 query heads are four rotations of the checkpoint's
// eight query heads, so a wrong head index changes the output.
void test_gqa_head_split(const RealLayer3Tensors& t, const std::string& arch) {
    const int Hq = 32, Hkv = 1, D = t.D, M = 4, rr = 4;
    const uint32_t ctx = 4096, P = 16, slot_base = 0;
    const float scale = t.scale;
    const int tlen = static_cast<int>(ctx) + M;
    auto k_all = mx::contiguous(mx::slice(t.k_all, {0, 0, 0}, {Hkv, tlen, D}));
    auto v_all = mx::contiguous(mx::slice(t.v_all, {0, 0, 0}, {Hkv, tlen, D}));
    std::vector<mx::array> parts;
    for (int copy = 0; copy < 4; ++copy) {
        std::vector<int32_t> ix(8);
        for (int h = 0; h < 8; ++h) ix[static_cast<size_t>(h)] = (h + copy) % 8;
        mx::array idx(ix.data(), {8}, mx::int32);
        parts.push_back(mx::take(t.q_all, idx, 0));
    }
    auto q_all = mx::contiguous(mx::slice(mx::concatenate(parts, 0), {0, 0, 0}, {Hq, tlen, D}));
    mx::eval({k_all, v_all, q_all});
    {
        const auto qb = to_bf16_bits(q_all);
        const bool q_differs =
            std::memcmp(qb.data(), qb.data() + static_cast<size_t>(tlen) * D,
                        static_cast<size_t>(D) * sizeof(uint16_t)) != 0;
        expect_true(q_differs, "checkpoint query heads 0 and 1 differ");
    }
    {
        const auto qb = to_bf16_bits(q_all);
        const bool q_differs =
            std::memcmp(qb.data(), qb.data() + static_cast<size_t>(tlen) * D,
                        static_cast<size_t>(D) * sizeof(uint16_t)) != 0;
        expect_true(q_differs, "checkpoint query heads 0 and 1 differ");
    }

    auto k_ctx = mx::slice(k_all, {0, 0, 0}, {Hkv, static_cast<int>(ctx), D});
    auto v_ctx = mx::slice(v_all, {0, 0, 0}, {Hkv, static_cast<int>(ctx), D});
    auto built = build_paged_pool(k_ctx, v_ctx, P, slot_base, 32);
    rt::PagedKvView kv{&built.pool, &built.block_table, ctx, P, built.page_floats, slot_base};

    std::vector<std::vector<uint16_t>> refs(static_cast<size_t>(M));
    for (int r = 0; r < M; ++r) {
        const uint32_t r_ctx = ctx + static_cast<uint32_t>(r);
        auto rk = mx::slice(k_all, {0, 0, 0}, {Hkv, static_cast<int>(r_ctx), D});
        auto rv = mx::slice(v_all, {0, 0, 0}, {Hkv, static_cast<int>(r_ctx), D});
        auto rb = build_paged_pool(rk, rv, P, slot_base, 32);
        rt::PagedKvView rkv{&rb.pool, &rb.block_table, r_ctx, P, rb.page_floats, slot_base};
        auto qr = mx::contiguous(mx::slice(q_all, {0, static_cast<int>(r_ctx), 0}, {Hq, static_cast<int>(r_ctx) + 1, D}));
        auto nkr = mx::contiguous(mx::slice(k_all, {0, static_cast<int>(r_ctx), 0}, {Hkv, static_cast<int>(r_ctx) + 1, D}));
        auto nvr = mx::contiguous(mx::slice(v_all, {0, static_cast<int>(r_ctx), 0}, {Hkv, static_cast<int>(r_ctx) + 1, D}));
        auto sel = rt::paged_sdpa_select_with_blocks(arch, static_cast<int>(r_ctx) + 1, Hq, Hkv, 1, D, 64);
        expect_true(sel.kind == rt::PagedSdpaSelect::kVector2Pass, "gqa split one-row selection");
        refs[static_cast<size_t>(r)] = to_bf16_bits(rt::paged_sdpa(qr, nkr, nvr, rkv, scale, sel));
    }

    auto qm = mx::contiguous(mx::slice(q_all, {0, static_cast<int>(ctx), 0}, {Hq, static_cast<int>(ctx) + M, D}));
    auto nkm = mx::contiguous(mx::slice(k_all, {0, static_cast<int>(ctx), 0}, {Hkv, static_cast<int>(ctx) + M, D}));
    auto nvm = mx::contiguous(mx::slice(v_all, {0, static_cast<int>(ctx), 0}, {Hkv, static_cast<int>(ctx) + M, D}));
    rt::PagedSdpaRowsConfig cfg{rr, 4, 64, 32};
    const auto bits = to_bf16_bits(rt::paged_sdpa_rows(qm, nkm, nvm, kv, scale, arch, cfg));
    int diff_rows = 0;
    for (int r = 0; r < M; ++r) {
        for (int h = 0; h < Hq; ++h) {
            const size_t batch_off = (static_cast<size_t>(h) * M + r) * D;
            const size_t ref_off = static_cast<size_t>(h) * D;
            if (std::memcmp(&bits[batch_off], &refs[static_cast<size_t>(r)][ref_off],
                            static_cast<size_t>(D) * sizeof(uint16_t)) != 0) {
                ++diff_rows;
                break;
            }
        }
    }
    std::printf("  [%s] gqa_head_split Hq=%d M=%d rr=%d diff_rows=%d\n",
                diff_rows == 0 ? "PASS" : "FAIL", Hq, M, rr, diff_rows);
    expect_true(diff_rows == 0, "gqa head split matches one-row calls");
    std::printf("PASS test_gqa_head_split\n");
}

void report_metal_pso_limits(const std::string& arch) {
    // Report per-PSO maxTotalThreadsPerThreadgroup as enforced by MLX Metal dispatch
    // ([MTLComputePipelineState maxTotalThreadsPerThreadgroup]) across all four Metal
    // kernels in rt_paged_sdpa.cpp.
    auto probe_sdpa = [&](const char* label, int Hq, int Hkv, int L, int D, int ctx,
                          int blocks_override) {
        auto q = mx::zeros({Hq, L, D}, mx::bfloat16);
        auto nk = mx::zeros({Hkv, L, D}, mx::bfloat16);
        auto nv = mx::zeros({Hkv, L, D}, mx::bfloat16);
        const uint32_t P = 16;
        const uint32_t nb = (static_cast<uint32_t>(ctx) + P - 1) / P;
        const uint32_t pf = 2 * P * static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D);
        auto pool = mx::zeros({static_cast<int>(nb + 1), static_cast<int>(pf)}, mx::bfloat16);
        std::vector<uint32_t> bt(nb, 0);
        mx::array bt_arr(bt.data(), mx::Shape{static_cast<int>(nb)}, mx::uint32);
        mx::eval({q, nk, nv, pool, bt_arr});
        rt::PagedKvView kv{&pool, &bt_arr, static_cast<uint32_t>(ctx), P, pf, 0};
        auto sel = blocks_override > 0
                       ? rt::paged_sdpa_select_with_blocks(arch, ctx + L, Hq, Hkv, L, D,
                                                           blocks_override)
                       : rt::paged_sdpa_select(arch, ctx + L, Hq, Hkv, L, D);
        try {
            auto out = rt::paged_sdpa(q, nk, nv, kv, 0.0625f, sel);
            out.eval();
            std::printf("  [PSO] %-44s -> OK (req_threads=%d)\n", label, 32 * (Hq / Hkv) * L);
        } catch (const std::exception& e) {
            std::printf("  [PSO] %-44s -> MLX_METAL_LIMIT: %s\n", label, e.what());
        }
    };
    auto probe_rows = [&](const char* label, int Hq, int Hkv, int M, int D, int ctx, int blocks,
                          int rr, int max_sg) {
        auto q = mx::zeros({Hq, M, D}, mx::bfloat16);
        auto nk = mx::zeros({Hkv, M, D}, mx::bfloat16);
        auto nv = mx::zeros({Hkv, M, D}, mx::bfloat16);
        const uint32_t P = 16;
        const uint32_t nb = (static_cast<uint32_t>(ctx) + P - 1) / P;
        const uint32_t pf = 2 * P * static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D);
        auto pool = mx::zeros({static_cast<int>(nb + 1), static_cast<int>(pf)}, mx::bfloat16);
        std::vector<uint32_t> bt(nb, 0);
        mx::array bt_arr(bt.data(), mx::Shape{static_cast<int>(nb)}, mx::uint32);
        mx::eval({q, nk, nv, pool, bt_arr});
        rt::PagedKvView kv{&pool, &bt_arr, static_cast<uint32_t>(ctx), P, pf, 0};
        rt::PagedSdpaRowsConfig cfg{rr, 4, blocks, max_sg};
        try {
            auto out = rt::paged_sdpa_rows(q, nk, nv, kv, 0.0625f, arch, cfg);
            out.eval();
            std::printf("  [PSO] %-44s -> OK (req_threads=%d)\n", label, 32 * max_sg);
        } catch (const std::exception& e) {
            std::printf("  [PSO] %-44s -> MLX_METAL_LIMIT: %s\n", label, e.what());
        }
    };

    std::printf("=== Launch check against the pipeline maxima ===\n");
    probe_sdpa("kVec1p D=256 Hq=8 Hkv=2 L=8 (1024t)", 8, 2, 8, 256, 64, 0);
    probe_sdpa("kVec2p1 D=128 Hq=8 Hkv=2 L=8 B=64 (1024t)", 8, 2, 8, 128, 4096, 64);
    probe_sdpa("kVec2p1 D=256 Hq=16 Hkv=2 L=4 B=64 (1024t)", 16, 2, 4, 256, 4096, 64);
    probe_sdpa("kVec2p1 D=256 Hq=8 Hkv=2 L=8 B=64 (1024t)", 8, 2, 8, 256, 4096, 64);
    probe_sdpa("kVec2p1 D=256 Hq=8 Hkv=2 L=5 B=64 (640t)", 8, 2, 5, 256, 4096, 64);
    probe_sdpa("kVec2p2 D=256 Hq=8 Hkv=2 L=1 B=64 (1024t)", 8, 2, 1, 256, 4096, 64);
    probe_sdpa("kVec2p2 D=256 Hq=8 Hkv=2 L=1 B=96 (1024t)", 8, 2, 1, 256, 4096, 96);
    probe_sdpa("kVec2p2 D=256 Hq=8 Hkv=2 L=1 B=128 (1024t)", 8, 2, 1, 256, 4096, 128);
    probe_rows("kVec2p1Rows D=128 M=8 rr=1 B=64 sg=32", 8, 2, 8, 128, 4096, 64, 1, 32);
    probe_rows("kVec2p1Rows D=256 M=8 rr=1 B=64 sg=32", 8, 2, 8, 256, 4096, 64, 1, 32);
    probe_rows("kVec2p1Rows D=256 M=16 rr=2 B=64 sg=32", 8, 2, 16, 256, 4096, 64, 2, 32);
    probe_rows("kVec2p1Rows D=256 M=32 rr=4 B=64 sg=32", 8, 2, 32, 256, 4096, 64, 4, 32);
    probe_rows("kVec2p1Rows D=256 M=32 rr=4 B=64 sg=8", 8, 2, 32, 256, 4096, 64, 4, 8);
}

}  // namespace

// PR-PAGED-3 arm R2: paged_sdpa_runs against the shipped paged_sdpa (same pool) and against MLX's
// own attention on contiguous K/V, byte for byte, then refusals of planted bad runs.
struct MappedPool {
    mx::array pool;
    mx::array block_table;
    std::vector<uint32_t> bt;
    uint32_t page_floats;
};
MappedPool build_mapped_pool(const mx::array& k_ctx, const mx::array& v_ctx, uint32_t P,
                             uint32_t slot_base, const std::vector<uint32_t>& page_of_block,
                             uint32_t num_pages) {
    const int Hkv = k_ctx.shape(0);
    const uint32_t ctx = static_cast<uint32_t>(k_ctx.shape(1));
    const int D = k_ctx.shape(2);
    const uint32_t page_floats = slot_base + 2 * P * static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D) + 32;
    const auto k_bits = to_bf16_bits(k_ctx);
    const auto v_bits = to_bf16_bits(v_ctx);
    std::vector<uint16_t> bits(static_cast<size_t>(num_pages) * page_floats, 0x7FC0u);
    for (uint32_t t = 0; t < ctx; ++t) {
        const size_t off = static_cast<size_t>(page_of_block[t / P]) * page_floats + slot_base;
        const uint32_t pos = t % P;
        for (int h = 0; h < Hkv; ++h) {
            const size_t src = (static_cast<size_t>(h) * ctx + t) * D;
            std::memcpy(&bits[off + (static_cast<size_t>(pos) * Hkv + h) * D], &k_bits[src], D * sizeof(uint16_t));
            std::memcpy(&bits[off + (static_cast<size_t>(P + pos) * Hkv + h) * D], &v_bits[src], D * sizeof(uint16_t));
        }
    }
    mx::array pool(reinterpret_cast<const mx::bfloat16_t*>(bits.data()),
                   mx::Shape{static_cast<int>(num_pages), static_cast<int>(page_floats)}, mx::bfloat16);
    mx::array bt(page_of_block.data(), mx::Shape{static_cast<int>(page_of_block.size())}, mx::uint32);
    mx::eval({pool, bt});
    return {pool, bt, page_of_block, page_floats};
}

void test_runs_parity_and_refusals(const RealLayer3Tensors& t, const std::string& arch) {
    const uint32_t P = 16, slot_base = 64;
    struct Case {
        uint32_t ctx;
        int L;
    };
    int checked = 0;
    for (const Case c : {Case{4096, 1}, Case{4100, 1}, Case{8192, 1}, Case{4096, 4}}) {
        const uint32_t N = c.ctx + static_cast<uint32_t>(c.L);
        const uint32_t blocks = (c.ctx + P - 1) / P, pages = blocks + 5;
        const auto sel = rt::paged_sdpa_select(arch, static_cast<int>(N), t.Hq, t.Hkv, c.L, t.D);
        expect_true(sel.kind == rt::PagedSdpaSelect::kVector2Pass, "runs case selects the two-pass kernel");
        auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(c.ctx), t.D});
        auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(c.ctx), t.D});
        auto q = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(c.ctx), 0}, {t.Hq, static_cast<int>(N), t.D}));
        auto nk = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(c.ctx), 0}, {t.Hkv, static_cast<int>(N), t.D}));
        auto nv = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(c.ctx), 0}, {t.Hkv, static_cast<int>(N), t.D}));
        auto k4 = mx::reshape(mx::contiguous(mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D})), {1, t.Hkv, static_cast<int>(N), t.D});
        auto v4 = mx::reshape(mx::contiguous(mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D})), {1, t.Hkv, static_cast<int>(N), t.D});
        const auto want = to_bf16_bits(mx::reshape(
            mx::fast::scaled_dot_product_attention(mx::reshape(q, {1, t.Hq, c.L, t.D}), k4, v4, t.scale, -1,
                                                   c.L > 1 ? "causal" : ""),
            {t.Hq, c.L, t.D}));
        // Layouts: adjacent (one run), scattered (stride s coprime with pages, no neighbours adjacent),
        // reversed (one run a page, descending).
        uint32_t s = 3;
        while (std::gcd(s, pages) != 1) ++s;
        for (int layout = 0; layout < 3; ++layout) {
            std::vector<uint32_t> map(blocks);
            for (uint32_t b = 0; b < blocks; ++b) {
                map[b] = layout == 0 ? b : layout == 1 ? (b * s) % pages : pages - 1 - b;
            }
            const auto mp = build_mapped_pool(k_ctx, v_ctx, P, slot_base, map, pages);
            const auto runs = rt::paged_runs_from_block_table(mp.bt, c.ctx, P);
            expect_true(runs.size() == (layout == 0 ? 1u : blocks), "run count matches the layout");
            const rt::PagedRunsView rv{&mp.pool, &runs, c.ctx, P, mp.page_floats, slot_base};
            const rt::PagedKvView kv{&mp.pool, &mp.block_table, c.ctx, P, mp.page_floats, slot_base};
            const auto got = to_bf16_bits(rt::paged_sdpa_runs(q, nk, nv, rv, t.scale, sel));
            const auto shipped = to_bf16_bits(rt::paged_sdpa(q, nk, nv, kv, t.scale, sel));
            char label[160];
            std::snprintf(label, sizeof label, "paged_sdpa_runs == paged_sdpa bitwise (ctx=%u L=%d layout=%d)", c.ctx, c.L, layout);
            expect_true(got == shipped, label);
            std::snprintf(label, sizeof label, "paged_sdpa_runs == MLX SDPA bitwise (ctx=%u L=%d layout=%d)", c.ctx, c.L, layout);
            expect_true(got == want, label);
            ++checked;

            if (c.ctx != 4096 || c.L != 1) continue;
            // Planted faults: each must be refused by name before any launch.
            auto refuse = [&](std::vector<rt::PagedRun> bad, const char* needle, const char* what) {
                const rt::PagedRunsView bv{&mp.pool, &bad, c.ctx, P, mp.page_floats, slot_base};
                expect_throws_containing([&] { (void)rt::paged_sdpa_runs(q, nk, nv, bv, t.scale, sel); }, needle, what);
            };
            auto r = runs;
            r.back().length += 1;
            refuse(r, "past ctx", "run one token too long");
            r = runs;
            r.back().length -= 1;
            refuse(r, "partial page is allowed only in the last run", "run one token short");
            if (runs.size() > 1) {
                r = runs;
                r.erase(r.begin() + 1);
                refuse(r, "leaves a gap", "missing run");
                r = runs;
                r[1].first -= P;
                refuse(r, "overlaps the previous run", "overlapping run");
                r = runs;
                r[1].first_page = r[0].first_page;
                refuse(r, "already used by an earlier run", "page used twice");
            } else {
                r = runs;
                r[0].length -= P;
                refuse(r, "not [0, ctx=", "missing last page");
                r = runs;
                r[0].first_page = pages - 1;
                refuse(r, "exceeds the pool", "run leaves the pool");
            }
            r = runs;
            r[0].first = 1;
            refuse(r, "first must be 0", "first run off by one token");
            refuse({}, "not [0, ctx=", "no runs");
            const rt::PagedRunsView rv1{&mp.pool, &runs, c.ctx, P, mp.page_floats, slot_base};
            const auto one = rt::paged_sdpa_select(arch, 64, t.Hq, t.Hkv, 1, t.D);
            expect_throws_containing([&] { (void)rt::paged_sdpa_runs(q, nk, nv, rv1, t.scale, one); },
                                     "only the two-pass vector kernel", "one-pass selection refused");
        }
    }
    std::printf("runs: %d (ctx, L, layout) cases bitwise equal to paged_sdpa and to MLX; faults refused\n", checked);
}

// PR-PAGED-5 arm W: paged_sdpa_write_first against the shipped paged_sdpa and MLX, byte for byte;
// the pool after W's write against the served executor's host row write; planted faults refused.
void test_write_first(const RealLayer3Tensors& t, const std::string& arch) {
    const uint32_t slot_base = 64;
    int checked = 0;
    for (const uint32_t P : {16u, 64u}) {
        for (const uint32_t ctx : {4096u, 4100u, 8192u}) {
            const uint32_t N = ctx + 1, blocks = (N + P - 1) / P, pages = blocks + 5;
            const auto sel = rt::paged_sdpa_select(arch, static_cast<int>(N), t.Hq, t.Hkv, 1, t.D);
            auto k_ctx = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(ctx), t.D});
            auto v_ctx = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(ctx), t.D});
            auto k_n = mx::slice(t.k_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D});
            auto v_n = mx::slice(t.v_all, {0, 0, 0}, {t.Hkv, static_cast<int>(N), t.D});
            auto q = mx::contiguous(mx::slice(t.q_all, {0, static_cast<int>(ctx), 0}, {t.Hq, static_cast<int>(N), t.D}));
            auto nk = mx::contiguous(mx::slice(t.k_all, {0, static_cast<int>(ctx), 0}, {t.Hkv, static_cast<int>(N), t.D}));
            auto nv = mx::contiguous(mx::slice(t.v_all, {0, static_cast<int>(ctx), 0}, {t.Hkv, static_cast<int>(N), t.D}));
            const auto want = to_bf16_bits(mx::reshape(
                mx::fast::scaled_dot_product_attention(mx::reshape(q, {1, t.Hq, 1, t.D}),
                                                       mx::reshape(mx::contiguous(k_n), {1, t.Hkv, static_cast<int>(N), t.D}),
                                                       mx::reshape(mx::contiguous(v_n), {1, t.Hkv, static_cast<int>(N), t.D}),
                                                       t.scale, -1, ""),
                {t.Hq, 1, t.D}));
            uint32_t s = 3;
            while (std::gcd(s, pages) != 1) ++s;
            for (int layout = 0; layout < 2; ++layout) {
                std::vector<uint32_t> map(blocks);
                for (uint32_t b = 0; b < blocks; ++b) map[b] = layout == 0 ? b : (b * s) % pages;
                const auto mp = build_mapped_pool(k_ctx, v_ctx, P, slot_base, map, pages);
                const rt::PagedKvView kv{&mp.pool, &mp.block_table, ctx, P, mp.page_floats, slot_base};
                const auto shipped = to_bf16_bits(rt::paged_sdpa(q, nk, nv, kv, t.scale, sel));
                // The served executor's host write of the new token, on a host copy of the pool.
                auto host_bits = to_bf16_bits(mp.pool);
                {
                    const uint32_t page = map[ctx / P], pos = ctx % P;
                    uint16_t* row = host_bits.data() + static_cast<size_t>(page) * mp.page_floats;
                    const uint64_t k_off = slot_base + uint64_t(pos) * t.Hkv * t.D;
                    const uint64_t v_off = slot_base + uint64_t(P + pos) * t.Hkv * t.D;
                    auto nk4 = mx::reshape(nk, {1, t.Hkv, 1, t.D});
                    auto nv4 = mx::reshape(nv, {1, t.Hkv, 1, t.D});
                    mx::eval({nk4, nv4});
                    rt::rt_scatter_kv_rows(nk4, t.Hkv, t.D, 0, 1, row + k_off);
                    rt::rt_scatter_kv_rows(nv4, t.Hkv, t.D, 0, 1, row + v_off);
                }
                const auto got = to_bf16_bits(rt::paged_sdpa_write_first(q, nk, nv, kv, ctx, t.scale, sel));
                char label[160];
                std::snprintf(label, sizeof label, "write_first == paged_sdpa bitwise (P=%u ctx=%u layout=%d)", P, ctx, layout);
                expect_true(got == shipped, label);
                std::snprintf(label, sizeof label, "write_first == MLX SDPA bitwise (P=%u ctx=%u layout=%d)", P, ctx, layout);
                expect_true(got == want, label);
                std::snprintf(label, sizeof label, "pool after write_first == host row write (P=%u ctx=%u layout=%d)", P, ctx, layout);
                expect_true(to_bf16_bits(mp.pool) == host_bits, label);
                ++checked;
                if (ctx == 4096 && layout == 1) {
                    expect_throws_containing([&] { (void)rt::paged_sdpa_write_first(q, nk, nv, kv, ctx + 1, t.scale, sel); },
                                             "wrong slot", "write_first wrong slot");
                    mx::array short_bt(map.data(), mx::Shape{static_cast<int>(blocks - 1)}, mx::uint32);
                    const rt::PagedKvView kvs{&mp.pool, &short_bt, ctx, P, mp.page_floats, slot_base};
                    expect_throws_containing([&] { (void)rt::paged_sdpa_write_first(q, nk, nv, kvs, ctx, t.scale, sel); },
                                             "block table too short", "write_first short block table");
                }
            }
        }
    }
    std::printf("write_first: %d (P, ctx, layout) cases bitwise equal to paged_sdpa and MLX, pool equal to the host write; faults refused\n", checked);
}

// Packet ATT: each row of paged_sdpa_streams is paged_sdpa of that sequence alone, byte for byte. Sequence i holds
// tokens [off_i, off_i + ctx_i) of the real tensors, each in its own pages of one shared pool.
void test_streams(const RealLayer3Tensors& t, const std::string& arch, const std::vector<std::vector<uint32_t>>& mixes,
                  uint32_t P) {
    const uint32_t slot_base = 64, page_floats = slot_base + 2 * P * uint32_t(t.Hkv * t.D) + 32;
    int checked = 0;
    for (const auto& ctxs : mixes) {
        const int M = int(ctxs.size());
        std::vector<std::vector<uint32_t>> tables;
        uint32_t pages = 1;
        for (const uint32_t ctx : ctxs) pages += (ctx + P - 1) / P;
        std::vector<uint16_t> bits(size_t(pages) * page_floats, 0x7FC0u);  // NaN wherever no sequence wrote
        uint32_t next = pages - 1;                                         // handed out downwards, never page 0
        const auto k_bits = to_bf16_bits(t.k_all), v_bits = to_bf16_bits(t.v_all);
        const size_t len = size_t(t.k_all.shape(1));
        const auto off = [&](int i) { return uint32_t(i) * 3u; };
        for (int i = 0; i < M; ++i) {
            tables.emplace_back((ctxs[size_t(i)] + P - 1) / P);
            for (uint32_t& page : tables.back()) page = next--;
            for (uint32_t tok = 0; tok < ctxs[size_t(i)]; ++tok)
                for (int h = 0; h < t.Hkv; ++h) {
                    const size_t src = (size_t(h) * len + off(i) + tok) * size_t(t.D),
                                 dst = size_t(tables.back()[tok / P]) * page_floats + slot_base +
                                       (size_t(tok % P) * size_t(t.Hkv) + size_t(h)) * size_t(t.D);
                    std::memcpy(&bits[dst], &k_bits[src], size_t(t.D) * 2);
                    std::memcpy(&bits[dst + size_t(P) * size_t(t.Hkv * t.D)], &v_bits[src], size_t(t.D) * 2);
                }
        }
        const mx::array pool(reinterpret_cast<const mx::bfloat16_t*>(bits.data()), mx::Shape{int(pages), int(page_floats)},
                             mx::bfloat16);
        for (const int fresh : {1, 2}) {  // 2: a step run before the last one's rows are in the pages
            std::vector<mx::array> qs, ks, vs;
            for (int i = 0; i < M; ++i) {
                const int at = int(off(i) + ctxs[size_t(i)]);
                const auto part = [&](const mx::array& a, int from, int to) {
                    return mx::expand_dims(mx::slice(a, {0, from, 0}, {a.shape(0), to, t.D}), 0);
                };
                qs.push_back(part(t.q_all, at + fresh - 1, at + fresh));
                ks.push_back(part(t.k_all, at, at + fresh));
                vs.push_back(part(t.v_all, at, at + fresh));
            }
            const auto got = to_bf16_bits(rt::paged_sdpa_streams(
                mx::concatenate(qs, 0), mx::concatenate(ks, 0), mx::concatenate(vs, 0),
                rt::PagedKvStreams{&pool, tables, ctxs, P, page_floats, slot_base}, t.scale, arch));
            const size_t row = size_t(t.Hq) * size_t(t.D);
            for (int i = 0; i < M; ++i) {
                const uint32_t ctx = ctxs[size_t(i)];
                const std::vector<uint32_t> bt = tables[size_t(i)].empty() ? std::vector<uint32_t>{0} : tables[size_t(i)];
                const mx::array table(bt.data(), mx::Shape{int(bt.size())}, mx::uint32);
                const rt::PagedKvView kv{&pool, &table, ctx, P, page_floats, slot_base};
                const auto alone = to_bf16_bits(rt::paged_sdpa(
                    mx::contiguous(mx::squeeze(qs[size_t(i)], 0)), mx::contiguous(mx::squeeze(ks[size_t(i)], 0)),
                    mx::contiguous(mx::squeeze(vs[size_t(i)], 0)), kv, t.scale,
                    rt::paged_sdpa_select(arch, int(ctx) + fresh, t.Hq, t.Hkv, 1, t.D)));
                char label[160];
                std::snprintf(label, sizeof label, "streams row == paged_sdpa alone (M=%d row=%d ctx=%u new=%d P=%u)", M, i, ctx, fresh, P);
                expect_true(std::memcmp(got.data() + size_t(i) * row, alone.data(), row * 2) == 0, label);
                ++checked;
            }
        }
        // A table one page short, and one that names a page the pool does not have, are refused before a launch.
        const auto q1 = mx::zeros({M, t.Hq, 1, t.D}, mx::bfloat16), kv1 = mx::zeros({M, t.Hkv, 1, t.D}, mx::bfloat16);
        for (const bool shorter : {true, false}) {
            auto wrong = tables;
            if (wrong.back().empty()) continue;
            if (shorter) wrong.back().pop_back();
            else wrong.back().back() = pages;
            expect_throws_containing([&] {
                (void)rt::paged_sdpa_streams(q1, kv1, kv1, rt::PagedKvStreams{&pool, wrong, ctxs, P, page_floats, slot_base},
                                             t.scale, arch);
            }, shorter ? "block_table too short" : "outside the pool", "streams bad block table");
        }
        // The same of one sequence alone (matrix audit G2): paged_sdpa refuses a page the pool does not have.
        if (ctxs.back() > 0) {
            auto bt = tables.back();
            const uint32_t ctx = ctxs.back();
            bt[size_t((ctx + P - 1) / P - 1)] = pages;  // the last page the read needs
            const mx::array table(bt.data(), mx::Shape{int(bt.size())}, mx::uint32);
            const auto q0 = mx::zeros({t.Hq, 1, t.D}, mx::bfloat16), kv0 = mx::zeros({t.Hkv, 1, t.D}, mx::bfloat16);
            expect_throws_containing([&] {
                (void)rt::paged_sdpa(q0, kv0, kv0, rt::PagedKvView{&pool, &table, ctx, P, page_floats, slot_base}, t.scale,
                                     rt::paged_sdpa_select(arch, int(ctx) + 1, t.Hq, t.Hkv, 1, t.D));
            }, "names a page outside the pool", "paged_sdpa bad block table");
        }
    }
    std::printf("streams: %d rows bitwise equal to paged_sdpa of the sequence alone (P=%u); bad tables refused\n", checked, P);
}

// Packet ATT: one mx::fast::rope over rows with an offset each is the rope of each row with its own offset.
void test_streams_rotation(const RealLayer3Tensors& t) {
    const int M = 8;
    const auto x = mx::contiguous(mx::reshape(mx::transpose(mx::slice(t.q_all, {0, 0, 0}, {t.Hq, M, t.D}), {1, 0, 2}),
                                              {M, t.Hq, 1, t.D}));
    int differ = 0;
    for (int from = 0; from < 32768; from += M) {
        std::vector<int> at(size_t(M), 0);
        std::iota(at.begin(), at.end(), from);
        const auto all = to_bf16_bits(mx::fast::rope(x, 64, false, 1e7f, 1.0f, mx::array(at.data(), mx::Shape{M}, mx::int32)));
        const size_t row = size_t(t.Hq) * size_t(t.D);
        for (int i = 0; i < M; ++i) {
            const auto one = to_bf16_bits(mx::fast::rope(mx::contiguous(mx::slice(x, {i, 0, 0, 0}, {i + 1, t.Hq, 1, t.D})),
                                                         64, false, 1e7f, 1.0f, at[size_t(i)]));
            differ += std::memcmp(all.data() + size_t(i) * row, one.data(), row * 2) != 0;
        }
    }
    expect_true(differ == 0, "rope of 8 rows == rope of each row (offsets 0..32767)");
    std::printf("streams rotation: 32768 offsets, %d differ\n", differ);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/Qwen3.5-0.8B-8bit/model.safetensors>\n", argv[0]);
        return 2;
    }
    const auto info = mx::device_info(mx::Device::gpu);
    const std::string arch = std::get<std::string>(info.at("architecture"));
    std::printf("Device arch: %s\n", arch.c_str());
    std::printf("=== Per-pipeline maximum (MTLComputePipelineState::maxTotalThreadsPerThreadgroup) ===\n");
    rt::paged_sdpa_print_pipeline_maxima();

    test_refusals_by_name(arch);
    const auto tensors = load_real_qwen35_layer3(argv[1], 8192 + 32);
    test_mlx_bitwise_and_cpu_oracle_parity(tensors, arch);
    test_row_invariance_bitwise(tensors, arch);
    test_gqa_head_split(tensors, arch);
    test_runs_parity_and_refusals(tensors, arch);
    test_write_first(tensors, arch);
    for (const uint32_t P : {16u, 256u}) {
        const std::vector<uint32_t> near{4100, 4095, 4096, 1023, 1024, P, P + 1, 0};
        std::vector<std::vector<uint32_t>> mixes;
        for (size_t m = 2; m <= near.size(); ++m) mixes.emplace_back(near.begin(), near.begin() + long(m));
        mixes.push_back({8191, 5000, 4500, 6000});
        mixes.push_back({P - 1, 1, 700, 3});
        mixes.push_back({4097});
        test_streams(tensors, arch, mixes, P);
    }
    test_streams_rotation(tensors);
    report_metal_pso_limits(arch);

    if (g_failed != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failed);
        return 1;
    }
    std::printf("ALL PAGED_SDPA TESTS PASSED\n");
    return 0;
}
