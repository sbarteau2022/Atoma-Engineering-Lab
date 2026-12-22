// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R and FX-A).
// No source counterpart. PROPOSED.
//
// The FX-3 MLX nodes (rt_fx_attn_mlx.h) on MLX's default device against the C++ twin (rt_fx_attn.h), bit for bit:
// RoPE (half-split and interleaved, partial rotary, D = 64 to 512), decode attention over FX KV pages (GQA, page
// sizes, scattered block tables, BAD rows, every why code) at several split counts, and the output gate. Then: the
// split count changes no bit; a sequence has one set of bits alone and in a batch; the chain RoPE -> decode -> gate
// has the same bits under mx::compile; and the ops refuse by name what they cannot take. On the Linux CPU library the
// device is the CPU (FxAttnCpu); on the M1 it is the GPU (the Metal kernels), where the first test is the FX-3 gate.
#include "rt_fx_attn_mlx.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace mx = mlx::core;

mx::Stream stream() { return mx::default_stream(mx::default_device()); }

template <class T>
std::vector<T> host(const mx::array& a) {
    mx::array c = mx::contiguous(a);
    mx::eval(c);
    const T* p = c.data<T>();
    return std::vector<T>(p, p + c.size());
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// One draw a statement: the order of an expression's draws is unspecified.
int32_t draw_mag(std::mt19937_64& rng, int bits) {
    const uint64_t raw = rng();
    const int drop = int(rng() % 12);
    const uint64_t mag = raw & ((uint64_t(1) << (bits - (drop < bits ? drop : 0))) - 1);
    const bool neg = (rng() & 1) != 0;
    return neg ? -int32_t(mag) : int32_t(mag);
}

mx::array arr32(const std::vector<int32_t>& v, mx::Shape sh) { return mx::array(v.begin(), std::move(sh), mx::int32); }

// ---- RoPE and the gate -------------------------------------------------------------------------------------------

struct RopeIn {
    int T = 0, H = 0, D = 0;
    std::vector<int32_t> m, e;
    std::vector<uint32_t> pos;
};

RopeIn rope_in(std::mt19937_64& rng, int T, int H, int D) {
    RopeIn r;
    r.T = T;
    r.H = H;
    r.D = D;
    r.m.resize(size_t(T) * H * D);
    r.e.resize(size_t(T) * H);
    r.pos.resize(size_t(T));
    for (auto& x : r.m) x = draw_mag(rng, 30);
    for (auto& e : r.e) {
        const int off = int(rng() % 30);
        e = -29 + off - 15;
    }
    for (size_t i = 0; i < r.pos.size(); ++i) {
        const uint32_t raw = uint32_t(rng());
        r.pos[i] = i == 0 ? 0u : (i % 2 ? raw % 100000u : raw);
    }
    if (r.e.size() > 1) r.e[1] = RTFX_BAD;
    if (r.e.size() > 2) std::fill(r.m.begin() + 2 * D, r.m.begin() + 3 * D, 0);
    return r;
}

bool rope_case(std::mt19937_64& rng, int T, int H, int D, int rope_dims, float theta, bool il, size_t* elems) {
    rt::FxRope spec;
    CHECK(rt::fx_rope_spec(D, rope_dims, il, f32_bits(theta), spec).empty());
    const RopeIn r = rope_in(rng, T, H, D);
    const rt::FxArr y = rt::fx_rope({arr32(r.m, {T, H, D}), arr32(r.e, {T, H})},
                                    mx::array(r.pos.begin(), {T}, mx::uint32), spec, stream());
    std::vector<int32_t> wm(r.m.size()), we(r.e.size());
    rt::fx_attn_detail::rope_batch(spec, r.m.data(), r.e.data(), r.pos.data(), T * H, H, wm.data(), we.data());
    const bool same = host<int32_t>(y.m) == wm && host<int32_t>(y.e) == we;
    if (!same) std::printf("  rope T=%d H=%d D=%d rope_dims=%d il=%d: DIFFER\n", T, H, D, rope_dims, il);
    *elems += wm.size();
    return same;
}

bool gate_case(std::mt19937_64& rng, int R, int HQ, int D, size_t* elems) {
    const int n = HQ * D;
    std::vector<int32_t> ym(size_t(R) * n), ye(size_t(R) * HQ), gm(ym.size()), ge(static_cast<size_t>(R));
    for (auto& x : ym) x = draw_mag(rng, 30);
    for (auto& x : gm) x = draw_mag(rng, 30);
    for (auto& e : ye) {
        const int off = int(rng() % 30);
        e = -29 + off - 15;
    }
    for (auto& e : ge) {
        const int off = int(rng() % 8);
        e = -29 + off - 2;
    }
    if (R > 1) ge[1] = RTFX_BAD;
    if (R > 2) ye[size_t(2) * HQ] = RTFX_BAD;
    if (R > 3) std::fill(ym.begin() + 3 * n, ym.begin() + 4 * n, 0);
    const rt::FxArr o = rt::fx_attn_gate({arr32(ym, {R, HQ, D}), arr32(ye, {R, HQ})}, {arr32(gm, {R, n}), arr32(ge, {R})},
                                         stream());
    std::vector<int32_t> wm(ym.size()), we(ge.size());
    rt::fx_attn_detail::gate_batch(ym.data(), ye.data(), gm.data(), ge.data(), R, HQ, D, wm.data(), we.data());
    const bool same = host<int32_t>(o.m) == wm && host<int32_t>(o.e) == we;
    if (!same) std::printf("  gate R=%d HQ=%d D=%d: DIFFER\n", R, HQ, D);
    if (R > 2) CHECK(we[1] == RTFX_BAD && we[2] == RTFX_BAD);
    *elems += wm.size();
    return same;
}

// ---- Decode ------------------------------------------------------------------------------------------------------

enum SeqKind { kPlain, kQBad, kKBad, kVBad, kNoKey, kTooLong, kPageOut, kRange, kZeroV };

struct Dec {
    int B = 0, HQ = 0, HKV = 0, D = 0, PT = 0, MAXB = 0, pages = 0;
    std::vector<int32_t> lens, qm, qe, pool, bt;
    rt::FxKvLayout L;
    rt::FxAttnScale sc;
};

Dec dec_case(uint64_t seed, int HQ, int HKV, int D, int PT, int MAXB, const std::vector<int>& lens,
             const std::vector<int>& kinds) {
    std::mt19937_64 rng(seed);
    Dec c;
    c.B = int(lens.size());
    c.HQ = HQ;
    c.HKV = HKV;
    c.D = D;
    c.PT = PT;
    c.MAXB = MAXB;
    c.lens.assign(lens.begin(), lens.end());
    c.L.page_tokens = uint32_t(PT);
    c.L.kv_heads = uint32_t(HKV);
    c.L.head_dim = uint32_t(D);
    const int base = int(rng() % 4);
    c.L.base = uint64_t(base);
    c.L.page_words = c.L.base + c.L.slot_words() + 3;
    CHECK(rt::fx_attn_scale(f32_bits(1.0f / std::sqrt(float(D))), c.sc).empty());
    int used = 0;
    for (int n : lens) used += std::min(MAXB, std::max(0, (n + PT - 1) / PT));
    c.pages = used + 1;
    std::vector<int> order(static_cast<size_t>(c.pages));
    for (int i = 0; i < c.pages; ++i) order[size_t(i)] = i;
    for (int i = c.pages; i > 1; --i) {
        const int j = int(rng() % uint64_t(i));
        std::swap(order[size_t(i - 1)], order[size_t(j)]);
    }
    c.pool.assign(size_t(c.pages) * c.L.page_words, int32_t(0x5a5a5a5a));
    c.bt.assign(size_t(c.B) * MAXB, -77);
    c.qm.resize(size_t(c.B) * HQ * D);
    c.qe.resize(size_t(c.B) * HQ);
    for (auto& x : c.qm) x = draw_mag(rng, 30);
    for (auto& e : c.qe) {
        const int off = int(rng() % 4);
        e = -30 + off;
    }
    int next = 0;
    std::vector<int32_t> row(static_cast<size_t>(D));
    for (int b = 0; b < c.B; ++b) {
        const int kind = kinds[size_t(b)], n = lens[size_t(b)];
        const int blocks = std::min(MAXB, std::max(0, (n + PT - 1) / PT));
        for (int k = 0; k < blocks; ++k) c.bt[size_t(b) * MAXB + size_t(k)] = order[size_t(next++)];
        if (kind == kPageOut && blocks > 1) c.bt[size_t(b) * MAXB + size_t(blocks - 1)] = c.pages + 3;
        if (kind == kQBad) c.qe[size_t(b) * HQ] = RTFX_BAD;
        const int rows = std::min(n, blocks * PT);
        for (int t = 0; t < rows; ++t) {
            const int page = c.bt[size_t(b) * MAXB + size_t(t / PT)];
            if (page >= c.pages) continue;
            for (int h = 0; h < HKV; ++h)
                for (int kv = 0; kv < 2; ++kv) {
                    const int bits = kind == kRange && kv == 1 ? 10 : 30;
                    for (auto& x : row) x = draw_mag(rng, bits);
                    const int off = int(rng() % (kv ? 21u : 4u));
                    int e = kv ? -40 + off : -30 + off;
                    if (kv == 1 && kind == kZeroV) std::fill(row.begin(), row.end(), 0);
                    if (kind == kKBad && kv == 0 && t == rows / 2 && h == 0) e = RTFX_BAD;
                    if (kind == kVBad && kv == 1 && t == 0 && h == HKV - 1) e = RTFX_BAD;
                    if (kind == kRange && kv == 1) e = -2147483647 + 7;
                    rt::fx_kv_write(c.pool.data(), c.L, uint32_t(page), uint32_t(t % PT), uint32_t(kv), uint32_t(h),
                                    row.data(), e);
                }
        }
    }
    return c;
}

rt::FxAttnOut dev_decode(const Dec& c, int splits) {
    const rt::FxAttnOut o = rt::fx_attn_decode(
        {arr32(c.qm, {c.B, c.HQ, c.D}), arr32(c.qe, {c.B, c.HQ})}, arr32(c.pool, {c.pages, int(c.L.page_words)}),
        arr32(c.bt, {c.B, c.MAXB}), arr32(c.lens, {c.B}), c.L, c.sc, splits, stream());
    mx::eval({o.m, o.e, o.why});
    return o;
}

struct Want {
    std::vector<int32_t> m, e, why;
};

Want twin_decode(const Dec& c) {
    Want w{std::vector<int32_t>(c.qm.size()), std::vector<int32_t>(c.qe.size()), std::vector<int32_t>(c.qe.size())};
    rt::fx_attn_decode_batch(c.B, c.HQ, c.HKV, c.D, c.sc, c.qm.data(), c.qe.data(), c.pool.data(), c.pages, c.L,
                             c.bt.data(), c.MAXB, c.lens.data(), 0, w.m.data(), w.e.data(), w.why.data());
    return w;
}

bool same(const rt::FxAttnOut& o, const Want& w) {
    return host<int32_t>(o.m) == w.m && host<int32_t>(o.e) == w.e && host<int32_t>(o.why) == w.why;
}

RT_TEST(device_equals_the_twin_bit_for_bit) {
    std::printf("  device: %s\n", mx::default_device() == mx::Device::gpu ? "gpu (Metal kernels)" : "cpu (twin node)");
    std::mt19937_64 rng(300);
    size_t cases = 0, elems = 0;
    // RoPE: Qwen3.5's (1e7, 64) on D = 256, whole rotary at 64 and 128, interleaved, D = 512.
    CHECK(rope_case(rng, 5, 8, 256, 64, 10000000.0f, false, &elems));
    CHECK(rope_case(rng, 3, 4, 64, 64, 10000.0f, false, &elems));
    CHECK(rope_case(rng, 4, 2, 128, 128, 500000.0f, true, &elems));
    CHECK(rope_case(rng, 2, 1, 512, 256, 10000.0f, false, &elems));
    cases += 4;
    for (int R : {1, 3, 6}) {
        CHECK(gate_case(rng, R, 8, 256, &elems));
        CHECK(gate_case(rng, R, 2, 64, &elems));
        cases += 2;
    }
    // Decode: GQA 8/2 and 4/1, D = 64 and 256, pages of 1 to 32 tokens, one sequence of each why.
    const std::vector<int> kinds = {kPlain, kQBad, kKBad, kVBad, kNoKey, kTooLong, kPageOut, kRange, kZeroV};
    const Dec a = dec_case(401, 8, 2, 64, 16, 6, {90, 33, 47, 12, 0, 97, 50, 21, 8}, kinds);
    const Dec b = dec_case(402, 4, 1, 256, 32, 12, {380, 1, 129}, {kPlain, kPlain, kPlain});
    const Dec d = dec_case(403, 2, 2, 64, 1, 50, {50, 7}, {kPlain, kVBad});
    for (const Dec* c : {&a, &b, &d}) {
        const Want w = twin_decode(*c);
        for (int sp : {1, 2, 5}) {
            const rt::FxAttnOut o = dev_decode(*c, sp);
            const bool ok = same(o, w);
            if (!ok) std::printf("  decode B=%d HQ=%d D=%d PT=%d splits=%d: DIFFER\n", c->B, c->HQ, c->D, c->PT, sp);
            CHECK(ok);
            ++cases;
            elems += w.m.size();
        }
    }
    // Every why code occurs, on the heads the twin names.
    const Want wa = twin_decode(a);
    auto why = [&](int b, int h) { return wa.why[size_t(b) * 8 + size_t(h)]; };
    CHECK(why(0, 0) == rt::kFxAttnOk && why(1, 0) == rt::kFxAttnBad && why(1, 1) == rt::kFxAttnOk);
    CHECK(why(2, 0) == rt::kFxAttnBad && why(2, 4) == rt::kFxAttnOk && why(3, 7) == rt::kFxAttnBad);
    CHECK(why(4, 0) == rt::kFxAttnNoKey && why(5, 0) == rt::kFxAttnLength && why(6, 0) == rt::kFxAttnPage);
    CHECK(why(7, 0) == rt::kFxAttnRange && why(8, 0) == rt::kFxAttnOk && wa.e[size_t(8) * 8] == 0);
    std::printf("  %zu cases, %zu output elements, all equal\n", cases, elems);
}

RT_TEST(the_split_count_changes_no_bit) {
    const Dec c = dec_case(411, 4, 2, 64, 8, 40, {320, 5, 200, 1}, {kPlain, kPlain, kPlain, kPlain});
    const rt::FxAttnOut one = dev_decode(c, 1);
    const std::vector<int32_t> m1 = host<int32_t>(one.m), e1 = host<int32_t>(one.e);
    int splits = 0;
    for (int sp = 2; sp <= 64; sp += sp < 8 ? 1 : 13) {
        const rt::FxAttnOut o = dev_decode(c, sp);
        CHECK(host<int32_t>(o.m) == m1 && host<int32_t>(o.e) == e1);
        ++splits;
    }
    std::printf("  %d split counts against one pass: equal\n", splits);
    CHECK(same(one, twin_decode(c)));
}

RT_TEST(a_sequence_has_one_set_of_bits_alone_batched_and_compiled) {
    std::mt19937_64 rng(7);
    const int HQ = 8, HKV = 2, D = 256, rope_dims = 64;
    const Dec c = dec_case(421, HQ, HKV, D, 16, 10, {150, 64, 3}, {kPlain, kPlain, kPlain});
    rt::FxRope spec;
    CHECK(rt::fx_rope_spec(D, rope_dims, false, f32_bits(10000000.0f), spec).empty());
    std::vector<uint32_t> pos(static_cast<size_t>(c.B));
    for (int b = 0; b < c.B; ++b) pos[size_t(b)] = uint32_t(c.lens[size_t(b)] - 1);
    std::vector<int32_t> gm(size_t(c.B) * HQ * D), ge(static_cast<size_t>(c.B));
    for (auto& x : gm) x = draw_mag(rng, 30);
    for (auto& e : ge) e = -29;
    const mx::array qm = arr32(c.qm, {c.B, HQ, D}), qe = arr32(c.qe, {c.B, HQ});
    const mx::array pool = arr32(c.pool, {c.pages, int(c.L.page_words)}), bt = arr32(c.bt, {c.B, c.MAXB});
    const mx::array lens = arr32(c.lens, {c.B}), pa = mx::array(pos.begin(), {c.B}, mx::uint32);
    const mx::array gma = arr32(gm, {c.B, HQ * D}), gea = arr32(ge, {c.B});
    // The chain: q' = rope(q, pos); y = decode(q'); o = gate(y, g).
    auto chain = [&](const mx::array& cqm, const mx::array& cqe, const mx::array& cbt, const mx::array& clens,
                     const mx::array& cpos, const mx::array& cgm, const mx::array& cge, int splits) {
        const rt::FxArr q2 = rt::fx_rope({cqm, cqe}, cpos, spec, stream());
        const rt::FxAttnOut y = rt::fx_attn_decode(q2, pool, cbt, clens, c.L, c.sc, splits, stream());
        const rt::FxArr o = rt::fx_attn_gate({y.m, y.e}, {cgm, cge}, stream());
        return std::vector<mx::array>{q2.m, q2.e, y.m, y.e, y.why, o.m, o.e};
    };
    const auto all = chain(qm, qe, bt, lens, pa, gma, gea, 3);
    mx::eval(all);
    // The twin's chain.
    std::vector<int32_t> rm(c.qm.size()), re(c.qe.size()), ym(c.qm.size()), ye(c.qe.size()), yw(c.qe.size()),
        om(gm.size()), oe(ge.size());
    rt::fx_attn_detail::rope_batch(spec, c.qm.data(), c.qe.data(), pos.data(), c.B * HQ, HQ, rm.data(), re.data());
    rt::fx_attn_decode_batch(c.B, HQ, HKV, D, c.sc, rm.data(), re.data(), c.pool.data(), c.pages, c.L, c.bt.data(),
                             c.MAXB, c.lens.data(), 0, ym.data(), ye.data(), yw.data());
    rt::fx_attn_detail::gate_batch(ym.data(), ye.data(), gm.data(), ge.data(), c.B, HQ, D, om.data(), oe.data());
    CHECK(host<int32_t>(all[0]) == rm && host<int32_t>(all[1]) == re);
    CHECK(host<int32_t>(all[2]) == ym && host<int32_t>(all[3]) == ye && host<int32_t>(all[4]) == yw);
    CHECK(host<int32_t>(all[5]) == om && host<int32_t>(all[6]) == oe);
    CHECK(std::all_of(yw.begin(), yw.end(), [](int32_t w) { return w == 0; }));
    // Alone: each sequence by itself, at another split count.
    for (int b = 0; b < c.B; ++b) {
        const auto one = chain(mx::slice(qm, {b, 0, 0}, {b + 1, HQ, D}), mx::slice(qe, {b, 0}, {b + 1, HQ}),
                               mx::slice(bt, {b, 0}, {b + 1, c.MAXB}), mx::slice(lens, {b}, {b + 1}),
                               mx::slice(pa, {b}, {b + 1}), mx::slice(gma, {b, 0}, {b + 1, HQ * D}),
                               mx::slice(gea, {b}, {b + 1}), 1 + b);
        mx::eval(one);
        const auto o5 = host<int32_t>(one[5]);
        CHECK(std::equal(o5.begin(), o5.end(), om.begin() + ptrdiff_t(b) * HQ * D));
        CHECK(host<int32_t>(one[6])[0] == oe[size_t(b)]);
        const auto o2 = host<int32_t>(one[2]);
        CHECK(std::equal(o2.begin(), o2.end(), ym.begin() + ptrdiff_t(b) * HQ * D));
    }
    // Compiled.
    auto f = mx::compile([&chain](const std::vector<mx::array>& in) {
        return chain(in[0], in[1], in[2], in[3], in[4], in[5], in[6], 3);
    });
    const auto cc = f({qm, qe, bt, lens, pa, gma, gea});
    for (size_t i = 0; i < all.size(); ++i) CHECK(mx::array_equal(cc[i], all[i]).item<bool>());
    // RoPE over [1, L, H, D] (the prompt pass's shape) with positions [1, L].
    const rt::FxArr r4 = rt::fx_rope({mx::reshape(qm, {1, c.B, HQ, D}), mx::reshape(qe, {1, c.B, HQ})},
                                     mx::reshape(pa, {1, c.B}), spec, stream());
    CHECK(r4.m.ndim() == 4 && r4.e.ndim() == 3);
    CHECK(host<int32_t>(r4.m) == rm && host<int32_t>(r4.e) == re);
}

RT_TEST(refuses_what_it_cannot_take) {
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            std::printf("  refused: %s\n", e.what());
            return true;
        }
        return false;
    };
    rt::FxRope spec;
    CHECK(rt::fx_rope_spec(64, 64, false, f32_bits(10000.0f), spec).empty());
    const mx::array x = mx::zeros({2, 4, 64}, mx::int32), xe = mx::zeros({2, 4}, mx::int32);
    const mx::array pos = mx::zeros({2}, mx::uint32);
    // RoPE: no table, dtype, head_dim, exponent shape, position dtype and shape.
    CHECK(throws([&] { rt::fx_rope({x, xe}, pos, rt::FxRope(), stream()); }));
    CHECK(throws([&] { rt::fx_rope({mx::zeros({2, 4, 64}, mx::int64), xe}, pos, spec, stream()); }));
    CHECK(throws([&] { rt::fx_rope({mx::zeros({2, 4, 32}, mx::int32), xe}, pos, spec, stream()); }));
    CHECK(throws([&] { rt::fx_rope({x, mx::zeros({2}, mx::int32)}, pos, spec, stream()); }));
    CHECK(throws([&] { rt::fx_rope({x, xe}, mx::zeros({2}, mx::int32), spec, stream()); }));
    CHECK(throws([&] { rt::fx_rope({x, xe}, mx::zeros({3}, mx::uint32), spec, stream()); }));
    // The gate: g's shape and dtype, y's exponents, head_dim.
    CHECK(throws([&] { rt::fx_attn_gate({x, xe}, {mx::zeros({2, 255}, mx::int32), mx::zeros({2}, mx::int32)}, stream()); }));
    CHECK(throws([&] { rt::fx_attn_gate({x, xe}, {mx::zeros({2, 256}, mx::int64), mx::zeros({2}, mx::int32)}, stream()); }));
    CHECK(throws([&] { rt::fx_attn_gate({x, mx::zeros({2, 3}, mx::int32)}, {mx::zeros({2, 256}, mx::int32),
                                                                             mx::zeros({2}, mx::int32)}, stream()); }));
    CHECK(throws([&] { rt::fx_attn_gate({mx::zeros({1, 1, 513}, mx::int32), mx::zeros({1, 1}, mx::int32)},
                                        {mx::zeros({1, 513}, mx::int32), mx::zeros({1}, mx::int32)}, stream()); }));
    // Decode: q's rank, GQA, head_dim bound, the layout, the pool, the block table, the lengths, splits.
    rt::FxKvLayout L;
    L.page_tokens = 4;
    L.kv_heads = 2;
    L.head_dim = 64;
    L.page_words = L.slot_words();
    rt::FxAttnScale sc;
    CHECK(rt::fx_attn_scale(f32_bits(0.125f), sc).empty());
    const mx::array pool = mx::zeros({3, int(L.page_words)}, mx::int32), bt = mx::zeros({2, 3}, mx::int32);
    const mx::array lens = mx::ones({2}, mx::int32);
    const rt::FxArr q{x, xe};
    auto dec = [&](const rt::FxArr& qq, const mx::array& p, const mx::array& b, const mx::array& l,
                   const rt::FxKvLayout& lay, int sp) { return rt::fx_attn_decode(qq, p, b, l, lay, sc, sp, stream()); };
    CHECK(throws([&] { dec({mx::zeros({2, 64}, mx::int32), mx::zeros({2}, mx::int32)}, pool, bt, lens, L, 1); }));
    CHECK(throws([&] { dec({mx::zeros({2, 3, 64}, mx::int32), mx::zeros({2, 3}, mx::int32)}, pool, bt, lens, L, 1); }));
    rt::FxKvLayout big = L;
    big.head_dim = 640;
    big.page_words = big.slot_words();
    CHECK(throws([&] { dec({mx::zeros({2, 4, 640}, mx::int32), xe}, mx::zeros({3, int(big.page_words)}, mx::int32), bt,
                           lens, big, 1); }));
    rt::FxKvLayout shortp = L;
    shortp.page_words = L.slot_words() - 1;
    CHECK(throws([&] { dec(q, mx::zeros({3, int(shortp.page_words)}, mx::int32), bt, lens, shortp, 1); }));
    rt::FxKvLayout other = L;
    other.head_dim = 32;
    other.page_words = other.slot_words();
    CHECK(throws([&] { dec(q, mx::zeros({3, int(other.page_words)}, mx::int32), bt, lens, other, 1); }));
    CHECK(throws([&] { dec(q, mx::zeros({3, int(L.page_words) + 1}, mx::int32), bt, lens, L, 1); }));
    CHECK(throws([&] { dec(q, mx::zeros({3, int(L.page_words)}, mx::int64), bt, lens, L, 1); }));
    CHECK(throws([&] { dec(q, pool, mx::zeros({2, 3}, mx::uint32), lens, L, 1); }));
    CHECK(throws([&] { dec(q, pool, mx::zeros({3, 3}, mx::int32), lens, L, 1); }));
    CHECK(throws([&] { dec(q, pool, bt, mx::ones({3}, mx::int32), L, 1); }));
    CHECK(throws([&] { dec(q, pool, bt, mx::ones({2}, mx::int64), L, 1); }));
    CHECK(throws([&] { dec(q, pool, bt, lens, L, 0); }));
    CHECK(throws([&] { dec(q, pool, bt, lens, L, 5000); }));
    // What it takes, it takes.
    CHECK(!throws([&] { mx::eval(rt::fx_rope({x, xe}, pos, spec, stream()).m); }));
    CHECK(!throws([&] {
        mx::eval(rt::fx_attn_gate({x, xe}, {mx::zeros({2, 256}, mx::int32), mx::zeros({2}, mx::int32)}, stream()).m);
    }));
    CHECK(!throws([&] { mx::eval(dec(q, pool, bt, lens, L, 2).m); }));
}

}  // namespace

RT_TEST_MAIN()
