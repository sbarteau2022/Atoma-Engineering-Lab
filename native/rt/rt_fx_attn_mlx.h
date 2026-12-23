// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R and FX-A,
// with the FX KV pages). No source counterpart. PROPOSED.
//
// The fixed-point step's RoPE, decode attention and output gate as MLX nodes. On a GPU stream each is a Metal kernel
// whose body is rt_fx_attn_kernels.h's (RTFXK_ROPE, RTFXK_ATTN_PART then RTFXK_ATTN_FINISH, RTFXK_GATE) over the
// shared integer text of rt_fx.h, rt_fx_ops.h, rt_fx_trig.h and rt_fx_attn.h; on a CPU stream the primitive FxAttnCpu
// runs the C++ twin (rt_fx_attn.h: fx_rope, fx_attn_decode_batch, fx_attn_gate). Every sum is exact and every
// maximum an integer one, so no result depends on the launch shape, how many sequences share a launch, or the split.
//
//  fx_rope         (m int32 [..., H, D], e int32 [..., H]) at positions uint32 [...] (one a token), onto the same
//                  shapes: each head vector rotated on its first rope_dims and rounded once (top bit at 29).
//  fx_attn_decode  one query row a sequence, q (m int32 [B, HQ, D], e int32 [B, HQ]), over the FX KV pool (int32
//                  [pages, page_words], rt_fx_attn.h's FxKvLayout) through block_table int32 [B, max_blocks] and
//                  lens int32 [B], onto (m int32 [B, HQ, D], e int32 [B, HQ]) and why int32 [B, HQ] (FxAttnWhy).
//                  splits partitions the block table's capacity into that many runs of keys (split-K): on the GPU
//                  one threadgroup per (query head, sequence, split) writes a Softermax state and a second kernel
//                  merges them; the CPU node merges the same runs. Every split count gives the same bits.
//  fx_attn_gate    y (m int32 [..., HQ, D], e [..., HQ]) times sigmoid(g) (m int32 [..., HQ * D], e [...]), onto one
//                  block vector a row (m int32 [..., HQ * D], e int32 [...]).
// RTFX_BAD. A BAD input gives zero mantissas and RTFX_BAD in the rows it touches, as in the twin; decode also names
// why (FxAttnWhy: a BAD input, an output exponent outside int32, no key, a page outside the pool, a length beyond the
// table), so the caller refuses by name downstream. What an op can see before it runs (dtype, shape, a (theta,
// rope_dims) pair with no frozen table, the layout, splits) it refuses here, by name.
#pragma once

#include "rt_fx_attn_kernels.h"
#include "rt_mlx_kernel.h"
#include "rt_fx_qmv_mlx.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <climits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

struct FxAttnOut {
    mlx::core::array m;
    mlx::core::array e;
    mlx::core::array why;
};

namespace fx_attn_detail {

// The header for Metal, or for CUDA behind rt::kCudaMetalShim (only the FX-0 prelude differs).
inline std::string header(bool cuda = false) {
    return std::string(cuda ? rtfx_cuda_header() : rtfx_metal_header()) + rtfxo_metal_header() + rtfxt_metal_header() + rtfxa_metal_header() +
           "#define RTFX_BAD (-2147483647 - 1)\n";
}

inline const char* rope_body() { return RTFXK_ROPE(RTFX_EMIT_TEXT); }

inline const char* gate_body() { return RTFXK_GATE(RTFX_EMIT_TEXT); }

inline const char* part_body() { return RTFXK_ATTN_PART(RTFX_EMIT_TEXT); }

inline const char* finish_body() { return RTFXK_ATTN_FINISH(RTFX_EMIT_TEXT); }

enum class FxAttnOp { Rope, Gate, Decode };

// The words of one split's Softermax state (the part kernel's output, the finish kernel's input).
inline int state_words(int D) { return 9 + 6 * D; }

// The twin of the rope node over a batch of head vectors: nv vectors of D, H heads a token.
inline void rope_batch(const FxRope& r, const rtfx_i32* xm, const rtfx_i32* xe, const rtfx_u32* pos, int nv, int H,
                       rtfx_i32* ym, rtfx_i32* ye) {
    const size_t D = size_t(r.head_dim);
    for (int v = 0; v < nv; ++v) fx_rope(r, xm + size_t(v) * D, xe[v], pos[v / H], ym + size_t(v) * D, ye + v);
}

// The twin of the gate node over rows of HQ heads of D.
inline void gate_batch(const rtfx_i32* ym, const rtfx_i32* ye, const rtfx_i32* gm, const rtfx_i32* ge, int rows,
                       int HQ, int D, rtfx_i32* om, rtfx_i32* oe) {
    const size_t n = size_t(HQ) * size_t(D);
    for (int r = 0; r < rows; ++r)
        fx_attn_gate(ym + size_t(r) * n, ye + size_t(r) * size_t(HQ), HQ, D, gm + size_t(r) * n, ge[r],
                     om + size_t(r) * n, oe + r);
}

// The decode node's shape, as the kernels and the CPU node read it.
struct DecodeSpec {
    int HQ = 0, HKV = 0, D = 0, max_blocks = 0, splits = 1;
    long long chunk = 0;
    FxKvLayout L;
    FxAttnScale sc;
    bool operator==(const DecodeSpec& o) const {
        return HQ == o.HQ && HKV == o.HKV && D == o.D && max_blocks == o.max_blocks && splits == o.splits &&
               chunk == o.chunk && L.page_tokens == o.L.page_tokens && L.kv_heads == o.L.kv_heads &&
               L.head_dim == o.L.head_dim && L.base == o.L.base && L.page_words == o.L.page_words && sc.C == o.sc.C &&
               sc.eC == o.sc.eC;
    }
};

// The CPU node of the FX-3 ops: the C++ twin with the kernels' RTFX_BAD and why rules.
class FxAttnCpu : public mlx::core::Primitive {
public:
    FxAttnCpu(mlx::core::Stream s, FxAttnOp op, const FxRope& rope, int heads, const DecodeSpec& dec)
        : mlx::core::Primitive(s), op_(op), rope_(rope), heads_(heads), dec_(dec) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("rt fx attn: an input is not row-contiguous (the builder makes it so)");
        for (mx::array& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        for (mx::array& o : out) enc.set_output_array(o);
        switch (op_) {
            case FxAttnOp::Rope: {
                const rtfx_i32* xm = in[0].data<rtfx_i32>();
                const rtfx_i32* xe = in[1].data<rtfx_i32>();
                const rtfx_u32* pos = in[2].data<rtfx_u32>();
                rtfx_i32* ym = out[0].data<rtfx_i32>();
                rtfx_i32* ye = out[1].data<rtfx_i32>();
                const int nv = in[0].shape(0), H = heads_;
                const FxRope r = rope_;
                enc.dispatch([=] { rope_batch(r, xm, xe, pos, nv, H, ym, ye); });
                break;
            }
            case FxAttnOp::Gate: {
                const rtfx_i32* ym = in[0].data<rtfx_i32>();
                const rtfx_i32* ye = in[1].data<rtfx_i32>();
                const rtfx_i32* gm = in[2].data<rtfx_i32>();
                const rtfx_i32* ge = in[3].data<rtfx_i32>();
                rtfx_i32* om = out[0].data<rtfx_i32>();
                rtfx_i32* oe = out[1].data<rtfx_i32>();
                const int rows = in[2].shape(0), HQ = heads_, D = int(in[2].shape(1)) / heads_;
                enc.dispatch([=] { gate_batch(ym, ye, gm, ge, rows, HQ, D, om, oe); });
                break;
            }
            case FxAttnOp::Decode: {
                const rtfx_i32* qm = in[0].data<rtfx_i32>();
                const rtfx_i32* qe = in[1].data<rtfx_i32>();
                const rtfx_i32* pool = in[2].data<rtfx_i32>();
                const rtfx_i32* bt = in[3].data<rtfx_i32>();
                const rtfx_i32* lens = in[4].data<rtfx_i32>();
                rtfx_i32* ym = out[0].data<rtfx_i32>();
                rtfx_i32* ye = out[1].data<rtfx_i32>();
                rtfx_i32* why = out[2].data<rtfx_i32>();
                const int B = in[0].shape(0);
                const long long pages = in[2].shape(0);
                const DecodeSpec d = dec_;
                enc.dispatch([=] {
                    fx_attn_decode_batch(B, d.HQ, d.HKV, d.D, d.sc, qm, qe, pool, pages, d.L, bt, d.max_blocks, lens,
                                         d.chunk, ym, ye, why);
                });
                break;
            }
        }
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error(
            "rt fx attn: FxAttnCpu is built only on a CPU stream (a GPU stream takes the GPU kernels)");
    }
    const char* name() const override { return "RtFxAttn"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const FxAttnCpu*>(&other);
        return o && o->op_ == op_ && o->heads_ == heads_ && o->rope_.head_dim == rope_.head_dim &&
               o->rope_.rope_dims == rope_.rope_dims && o->rope_.interleaved == rope_.interleaved &&
               o->rope_.ift == rope_.ift && o->dec_ == dec_;
    }

private:
    FxAttnOp op_;
    FxRope rope_;
    int heads_;
    DecodeSpec dec_;
};

inline void need(bool ok, const std::string& why) {
    if (!ok) throw std::invalid_argument("rt fx attn: " + why);
}

inline std::string shape_text(const mlx::core::Shape& s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
    return t + "]";
}

inline mlx::core::array flat(const mlx::core::array& a, mlx::core::Shape sh, const mlx::core::Stream& s) {
    return mlx::core::contiguous(mlx::core::reshape(a, std::move(sh), s), false, s);
}

}  // namespace fx_attn_detail

// RoPE of each head vector of x (m int32 [..., H, D], e int32 [..., H]) at its token's position (pos uint32 [...],
// the batch shape of x without its last two axes), onto (int32 [..., H, D], int32 [..., H]). r comes from
// fx_rope_spec (a (theta, rope_dims) pair with no frozen table is refused there, by name).
inline FxArr fx_rope(const FxArr& x, const mlx::core::array& pos, const FxRope& r, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    using fx_attn_detail::need;
    need(r.ift != nullptr && r.head_dim > 0 && r.rope_dims > 0,
         "rope: the spec has no frozen table (build it with fx_rope_spec)");
    need(x.m.dtype() == mx::int32 && x.m.ndim() >= 2, "rope: x is not int32 [..., H, D]");
    const int D = x.m.shape(-1), H = x.m.shape(-2);
    need(D == r.head_dim, "rope: x's head_dim " + std::to_string(D) + " is not the spec's " +
                              std::to_string(r.head_dim));
    need(H > 0, "rope: x has no heads");
    mx::Shape es = x.m.shape();
    es.pop_back();
    need(x.e.dtype() == mx::int32 && x.e.shape() == es,
         "rope: the exponents are not int32 " + fx_attn_detail::shape_text(es));
    mx::Shape ps = es;
    ps.pop_back();
    need(pos.dtype() == mx::uint32 && pos.shape() == ps,
         "rope: the positions are not uint32 " + fx_attn_detail::shape_text(ps) + " (one a token)");
    const int nv = int(x.e.size()), tokens = int(pos.size());
    need(nv > 0, "rope: x has no vectors");
    std::vector<mx::array> in = {fx_attn_detail::flat(x.m, {nv, D}, s), fx_attn_detail::flat(x.e, {nv}, s),
                                 fx_attn_detail::flat(pos, {tokens}, s)};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        const int rh = r.rope_dims / 2;
        in.push_back(mx::array(reinterpret_cast<const uint64_t*>(r.ift), {rh}, mx::uint64));
        static const auto kernel = rt::gpu_kernel("rt_fx_rope", {"xm", "xe", "pos", "ift"}, {"ym", "ye"},
                                                          fx_attn_detail::rope_body(), fx_attn_detail::header(), fx_attn_detail::header(true));
        res = kernel(in, {mx::Shape{nv, D}, mx::Shape{nv}}, {mx::int32, mx::int32}, {256, nv, 1}, {256, 1, 1},
                     {{"D", D}, {"H", H}, {"RH", rh}, {"IL", r.interleaved}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays(
            {mx::Shape{nv, D}, mx::Shape{nv}}, {mx::int32, mx::int32},
            std::make_shared<fx_attn_detail::FxAttnCpu>(s, fx_attn_detail::FxAttnOp::Rope, r, H,
                                                        fx_attn_detail::DecodeSpec()),
            in);
    }
    return {mx::reshape(res[0], x.m.shape(), s), mx::reshape(res[1], es, s)};
}

// The output gate: y (m int32 [..., HQ, D], e int32 [..., HQ]) times sigmoid(g) (m int32 [..., HQ * D], e int32
// [...]), onto (int32 [..., HQ * D], int32 [...]), one exact product and one rounding an element.
inline FxArr fx_attn_gate(const FxArr& y, const FxArr& g, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    using fx_attn_detail::need;
    need(y.m.dtype() == mx::int32 && y.m.ndim() >= 2, "gate: y is not int32 [..., HQ, D]");
    const int D = y.m.shape(-1), HQ = y.m.shape(-2);
    need(D > 0 && HQ > 0, "gate: y has an empty head axis");
    need(D <= kFxAttnMaxHeadDim, "gate: head_dim " + std::to_string(D) + " is above " +
                                     std::to_string(kFxAttnMaxHeadDim));
    mx::Shape ye = y.m.shape();
    ye.pop_back();
    need(y.e.dtype() == mx::int32 && y.e.shape() == ye, "gate: y's exponents are not int32 " +
                                                            fx_attn_detail::shape_text(ye));
    mx::Shape rs = ye;
    rs.pop_back();
    mx::Shape gs = rs;
    gs.push_back(HQ * D);
    need(g.m.dtype() == mx::int32 && g.m.shape() == gs, "gate: g is not int32 " + fx_attn_detail::shape_text(gs));
    need(g.e.dtype() == mx::int32 && g.e.shape() == rs, "gate: g's exponents are not int32 " +
                                                            fx_attn_detail::shape_text(rs));
    const int rows = int(g.e.size()), n = HQ * D;
    need(rows > 0, "gate: no rows");
    std::vector<mx::array> in = {fx_attn_detail::flat(y.m, {rows * HQ, D}, s),
                                 fx_attn_detail::flat(y.e, {rows * HQ}, s), fx_attn_detail::flat(g.m, {rows, n}, s),
                                 fx_attn_detail::flat(g.e, {rows}, s)};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_attn_gate", {"am", "ae", "gm", "ge"}, {"om", "oe"},
                                                          fx_attn_detail::gate_body(), fx_attn_detail::header(), fx_attn_detail::header(true));
        res = kernel(in, {mx::Shape{rows, n}, mx::Shape{rows}}, {mx::int32, mx::int32}, {256, rows, 1}, {256, 1, 1},
                     {{"N", n}, {"D", D}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays({mx::Shape{rows, n}, mx::Shape{rows}}, {mx::int32, mx::int32},
                                     std::make_shared<fx_attn_detail::FxAttnCpu>(s, fx_attn_detail::FxAttnOp::Gate,
                                                                                 FxRope(), HQ,
                                                                                 fx_attn_detail::DecodeSpec()),
                                     in);
    }
    return {mx::reshape(res[0], gs, s), mx::reshape(res[1], rs, s)};
}

// One decode step of attention over the FX KV pool (see the head of this file). L names one layer's slot of the
// pool's pages (L.kv_heads, L.head_dim, L.page_tokens, L.base, L.page_words); sc comes from fx_attn_scale; splits is
// the split-K count (1 is one pass).
inline FxAttnOut fx_attn_decode(const FxArr& q, const mlx::core::array& pool, const mlx::core::array& block_table,
                                const mlx::core::array& lens, const FxKvLayout& L, const FxAttnScale& sc, int splits,
                                const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    using fx_attn_detail::need;
    need(q.m.dtype() == mx::int32 && q.m.ndim() == 3, "decode: q is not int32 [B, HQ, D] (one query row a sequence)");
    const int B = q.m.shape(0), HQ = q.m.shape(1), D = q.m.shape(2);
    need(B > 0, "decode: no sequences");
    need(q.e.dtype() == mx::int32 && q.e.shape() == mx::Shape{B, HQ},
         "decode: q's exponents are not int32 [" + std::to_string(B) + ", " + std::to_string(HQ) + "]");
    const std::string shape_why = fx_attn_refusal(HQ, int(L.kv_heads), D, 1);
    need(shape_why.empty(), "decode: " + shape_why);
    need(L.head_dim == uint32_t(D), "decode: the layout's head_dim " + std::to_string(L.head_dim) + " is not q's " +
                                        std::to_string(D));
    const std::string kv_why = fx_kv_refusal(L);
    need(kv_why.empty(), "decode: " + kv_why);
    need(L.page_words <= uint64_t(INT_MAX) && L.base <= uint64_t(INT_MAX) && L.page_tokens <= uint32_t(INT_MAX),
         "decode: page_words " + std::to_string(L.page_words) + " or base " + std::to_string(L.base) +
             " does not fit a kernel's int constant");
    need(pool.dtype() == mx::int32 && pool.ndim() == 2 && pool.shape(1) == int(L.page_words) && pool.shape(0) > 0,
         "decode: the pool is not int32 [pages, " + std::to_string(L.page_words) + "]");
    need(block_table.dtype() == mx::int32 && block_table.ndim() == 2 && block_table.shape(0) == B &&
             block_table.shape(1) > 0,
         "decode: the block table is not int32 [" + std::to_string(B) + ", max_blocks > 0]");
    need(lens.dtype() == mx::int32 && lens.shape() == mx::Shape{B},
         "decode: the lengths are not int32 [" + std::to_string(B) + "]");
    need(splits >= 1 && splits <= 4096, "decode: splits " + std::to_string(splits) + " is not in 1..4096");
    need((long long)B * splits < (1ll << 31) && (long long)B * HQ < (1ll << 31), "decode: the grid is too large");
    fx_attn_detail::DecodeSpec d;
    d.HQ = HQ;
    d.HKV = int(L.kv_heads);
    d.D = D;
    d.max_blocks = block_table.shape(1);
    d.splits = splits;
    const long long cap = (long long)d.max_blocks * L.page_tokens;
    d.chunk = (cap + splits - 1) / splits;
    need(d.chunk < (1ll << 31), "decode: a split of " + std::to_string(d.chunk) + " keys does not fit an int");
    d.L = L;
    d.sc = sc;
    std::vector<mx::array> in = {fx_attn_detail::flat(q.m, {B, HQ, D}, s), fx_attn_detail::flat(q.e, {B, HQ}, s),
                                 mx::contiguous(pool, false, s), mx::contiguous(block_table, false, s),
                                 mx::contiguous(lens, false, s)};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto part = rt::gpu_kernel("rt_fx_attn_part", {"qm", "qe", "pool", "bt", "lens"}, {"st"},
                                                        fx_attn_detail::part_body(), fx_attn_detail::header(), fx_attn_detail::header(true));
        static const auto finish = rt::gpu_kernel("rt_fx_attn_finish", {"st"}, {"ym", "ye", "why"},
                                                          fx_attn_detail::finish_body(), fx_attn_detail::header(), fx_attn_detail::header(true));
        const int sw = fx_attn_detail::state_words(D);
        const mx::array st =
            part(in, {mx::Shape{B * HQ * splits * sw}}, {mx::uint64}, {256, HQ, B * splits}, {256, 1, 1},
                 {{"D", D},
                  {"HQ", HQ},
                  {"HKV", d.HKV},
                  {"PT", int(L.page_tokens)},
                  {"BASE", int(L.base)},
                  {"PW", int(L.page_words)},
                  {"MAXB", d.max_blocks},
                  {"CHUNK", int(d.chunk)},
                  {"NSPLIT", splits},
                  {"CH", int(sc.C >> 26)},
                  {"CL", int(sc.C & ((1ull << 26) - 1))},
                  {"EC", sc.eC}},
                 std::nullopt, false, s)[0];
        res = finish({st}, {mx::Shape{B * HQ, D}, mx::Shape{B * HQ}, mx::Shape{B * HQ}},
                     {mx::int32, mx::int32, mx::int32}, {256, B * HQ, 1}, {256, 1, 1}, {{"D", D}, {"NSPLIT", splits}},
                     std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays(
            {mx::Shape{B * HQ, D}, mx::Shape{B * HQ}, mx::Shape{B * HQ}}, {mx::int32, mx::int32, mx::int32},
            std::make_shared<fx_attn_detail::FxAttnCpu>(s, fx_attn_detail::FxAttnOp::Decode, FxRope(), HQ, d), in);
    }
    return {mx::reshape(res[0], {B, HQ, D}, s), mx::reshape(res[1], {B, HQ}, s), mx::reshape(res[2], {B, HQ}, s)};
}

}  // namespace rt
