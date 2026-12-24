// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-4 (ONE_MIND.md 3.4.5.5, FX-G and the FX
// state). No source counterpart. PROPOSED.
//
// The fixed-point Gated DeltaNet layer as an MLX node, with its FX state. On a GPU stream it is a chain of Metal
// kernels whose bodies are rt_fx_gdn_kernels.h's (conv, head, out, hist) over rt_fx.h's, rt_fx_ops.h's and
// rt_fx_gdn.h's integer text, with FX-2's fx_norm node (rt_fx_ops_mlx.h) as the q/k L2 norm and the gated RMSNorm;
// on a CPU stream the primitive FxGdnCpu runs the twin (rt_fx_gdn.h's fx_gdn_step) token by token. Every sum is an
// exact integer sum and every reduction an integer max, so no result depends on the launch shape, on how many
// sequences share a call, on their order, or on how a sequence's tokens are split into calls.
//
// The arrays (one layer; n sequences of LT tokens a call; LT = 1 is a decode step, more is a prefill chunk, which
// the head kernel steps in token order inside one launch and which equals LT decode steps bit for bit):
//  qkv   (int32 [n, LT, cd], int32 [n, LT])        the in-projection's int32 block rows (FX-Q outputs), cd =
//                                                  2 Hk Dk + Hv Dv; z (int32 [n, LT, Hv Dv]), a, b (int32 [n, LT, Hv])
//                                                  likewise, each with one exponent a row.
//  state conv_m int32 [n, K - 1, cd], conv_e int32 [n, K - 1]   the conv history (oldest row first);
//        S int64 [n, Hv, Dv, Dk], S_e int32 [n, Hv]             the recurrent state, one exponent a head:
//        rt_fx_gdn.h's FxGdnState, sequence by sequence, in the same layout and with the same bits.
//  out   y (int32 [n, LT, Hv Dv], int32 [n, LT]) and the state after the call's last token.
// The state is the persistent FX state: the head kernel copies S into its output buffer once and then updates that
// buffer in place for every token of the call. mx::fast::metal_kernel (MLX 0.32.5) gives a kernel no input/output
// aliasing, so across calls the new state is a new array (MLX's allocator reuses the freed buffer); the caller
// keeps the returned state and passes it to the next call.
//
// RTFX_BAD as the twin: a BAD qkv, a or b (or a BAD state) makes the state BAD for good, and that token's and every
// later token's y zero with RTFX_BAD; a BAD z makes that token's y BAD only. What the op can see before it runs it
// refuses by name: a layer not loaded, a head dim above kFxGdnMaxHeadDim (the kernels' threadgroup arrays), a wrong
// dtype or shape of an input or of the state, n or LT zero.
#pragma once

#include "rt_fx_gdn.h"
#include "rt_fx_gdn_kernels.h"
#include "rt_fx_ops_mlx.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

// The largest Dk and Dv the Metal kernels take: their threadgroup arrays are sized by the head dims (at most
// 12 KiB at 256). The CPU node refuses the same, so a layer runs on both devices or on neither.
constexpr int kFxGdnMaxHeadDim = 256;

// The frozen layer (fx_gdn_load's FxGdnLayer) and its integers as MLX arrays for the kernels.
struct FxGdnMlxLayer {
    std::shared_ptr<const FxGdnLayer> L;
    mlx::core::array conv_w = mlx::core::array(0);  // uint16 [cd K] (bf16 bits)
    mlx::core::array norm_w = mlx::core::array(0);  // bfloat16 [Dv]
    mlx::core::array A_m = mlx::core::array(0);     // uint64 [Hv]
    mlx::core::array A_e = mlx::core::array(0);     // int32 [Hv]
    mlx::core::array dt_sig = mlx::core::array(0);  // int64 [Hv]
    mlx::core::array dt_e = mlx::core::array(0);    // int32 [Hv]
};

// The FX state of n sequences of one layer (layout above).
struct FxGdnMlxState {
    mlx::core::array conv_m, conv_e, S, S_e;
};

struct FxGdnMlxOut {
    FxArr y;
    FxGdnMlxState state;
};

namespace fx_gdn_detail {

// The header for Metal, or for CUDA behind rt::kCudaMetalShim (only the FX-0 prelude differs).
inline std::string header(bool cuda = false) {
    return std::string(cuda ? rtfx_cuda_header() : rtfx_metal_header()) + rtfxo_metal_header() + rtfxg_metal_header() +
           "#define RTFX_BAD (-2147483647 - 1)\n";
}
inline const char* conv_body() { return RTFXK_GDN_CONV(RTFX_EMIT_TEXT); }
inline const char* head_body() { return RTFXK_GDN_HEAD(RTFX_EMIT_TEXT); }
inline const char* out_body() { return RTFXK_GDN_OUT(RTFX_EMIT_TEXT); }
inline const char* hist_body() { return RTFXK_GDN_HIST(RTFX_EMIT_TEXT); }

// The twin over n sequences of lt tokens (row-major as above): each sequence's state is copied in, stepped token
// by token with fx_gdn_step, and copied out. Host only; the CPU node and the tests call it. fx_gdn_step refuses only
// a state of another shape or an eps the norm refuses, both checked before a node is built: a refusal here is a
// broken invariant, reported by name and fatal.
inline void run_twin(const FxGdnLayer& L, int n, int lt, const rtfx_i32* qkv, const rtfx_i32* qkv_e, const rtfx_i32* z,
                     const rtfx_i32* ze, const rtfx_i32* am, const rtfx_i32* ae, const rtfx_i32* bm,
                     const rtfx_i32* be, const rtfx_i32* conv_m, const rtfx_i32* conv_e, const rtfx_i64* S,
                     const rtfx_i32* Se, rtfx_i32* y, rtfx_i32* ye, rtfx_i32* conv_m2, rtfx_i32* conv_e2, rtfx_i64* S2,
                     rtfx_i32* Se2) {
    const size_t cd = size_t(L.cd), hist = size_t(L.K - 1), vd = size_t(L.Hv) * size_t(L.Dv), hv = size_t(L.Hv);
    const size_t sw = hv * size_t(L.Dv) * size_t(L.Dk);
    FxGdnState st;
    for (size_t q = 0; q < size_t(n); ++q) {
        st.conv_m.assign(conv_m + q * hist * cd, conv_m + (q + 1) * hist * cd);
        st.conv_e.assign(conv_e + q * hist, conv_e + (q + 1) * hist);
        st.S.assign(S + q * sw, S + (q + 1) * sw);
        st.S_e.assign(Se + q * hv, Se + (q + 1) * hv);
        for (size_t u = 0; u < size_t(lt); ++u) {
            const size_t r = q * size_t(lt) + u;
            if (const char* why = fx_gdn_step(L, st, qkv + r * cd, qkv_e[r], z + r * vd, ze[r], am + r * hv, ae[r],
                                              bm + r * hv, be[r], y + r * vd, ye + r)) {
                std::fprintf(stderr, "rt fx gdn: the twin refused a checked call: %s\n", why);
                std::abort();
            }
        }
        std::copy(st.conv_m.begin(), st.conv_m.end(), conv_m2 + q * hist * cd);
        std::copy(st.conv_e.begin(), st.conv_e.end(), conv_e2 + q * hist);
        std::copy(st.S.begin(), st.S.end(), S2 + q * sw);
        std::copy(st.S_e.begin(), st.S_e.end(), Se2 + q * hv);
    }
}

// The CPU node: the twin. Inputs qkv, qkv_e, z, ze, a, ae, b, be, conv_m, conv_e, S, S_e; outputs y, ye, conv_m,
// conv_e, S, S_e.
class FxGdnCpu : public mlx::core::Primitive {
public:
    FxGdnCpu(mlx::core::Stream s, std::shared_ptr<const FxGdnLayer> L) : mlx::core::Primitive(s), L_(std::move(L)) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("rt fx gdn: an input is not row-contiguous (the builder makes it so)");
        for (mx::array& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        for (mx::array& o : out) enc.set_output_array(o);
        const int n = in[0].shape(0), lt = in[0].shape(1);
        const std::shared_ptr<const FxGdnLayer> L = L_;
        const rtfx_i32 *qkv = in[0].data<rtfx_i32>(), *qkv_e = in[1].data<rtfx_i32>(), *z = in[2].data<rtfx_i32>(),
                       *ze = in[3].data<rtfx_i32>(), *am = in[4].data<rtfx_i32>(), *ae = in[5].data<rtfx_i32>(),
                       *bm = in[6].data<rtfx_i32>(), *be = in[7].data<rtfx_i32>(), *cm = in[8].data<rtfx_i32>(),
                       *ce = in[9].data<rtfx_i32>(), *Se = in[11].data<rtfx_i32>();
        const rtfx_i64* S = in[10].data<rtfx_i64>();
        rtfx_i32 *y = out[0].data<rtfx_i32>(), *ye = out[1].data<rtfx_i32>(), *cm2 = out[2].data<rtfx_i32>(),
                 *ce2 = out[3].data<rtfx_i32>(), *Se2 = out[5].data<rtfx_i32>();
        rtfx_i64* S2 = out[4].data<rtfx_i64>();
        enc.dispatch([=] {
            run_twin(*L, n, lt, qkv, qkv_e, z, ze, am, ae, bm, be, cm, ce, S, Se, y, ye, cm2, ce2, S2, Se2);
        });
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error("rt fx gdn: FxGdnCpu is built only on a CPU stream (a GPU stream takes the GPU kernels)");
    }
    const char* name() const override { return "RtFxGdn"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const FxGdnCpu*>(&other);
        return o && o->L_ == L_;
    }

private:
    std::shared_ptr<const FxGdnLayer> L_;
};

inline void need(const mlx::core::array& a, mlx::core::Dtype dt, const mlx::core::Shape& sh, const std::string& what) {
    namespace mx = mlx::core;
    if (a.dtype() != dt || a.shape() != sh) {
        std::string want;
        for (int d : sh) want += (want.empty() ? "" : ", ") + std::to_string(d);
        const char* dn = dt == mx::int64 ? "int64" : (dt == mx::uint64 ? "uint64" : "int32");
        throw std::invalid_argument("rt fx gdn: " + what + " must be " + dn + " [" + want + "]");
    }
}

}  // namespace fx_gdn_detail

// The layer's arrays, from a layer fx_gdn_load froze. Refuses by name a head dim the kernels do not take.
inline FxGdnMlxLayer fx_gdn_mlx_layer(const FxGdnLayer& L) {
    namespace mx = mlx::core;
    if (L.Hk <= 0 || L.Hv <= 0 || L.Dk <= 0 || L.Dv <= 0 || L.K < 2 || L.cd != 2 * L.Hk * L.Dk + L.Hv * L.Dv ||
        L.conv_w.size() != size_t(L.cd) * size_t(L.K) || L.norm_w.size() != size_t(L.Dv) ||
        L.A_m.size() != size_t(L.Hv))
        throw std::invalid_argument("rt fx gdn: the layer is not one fx_gdn_load froze");
    if (L.Dk > kFxGdnMaxHeadDim || L.Dv > kFxGdnMaxHeadDim)
        throw std::invalid_argument("rt fx gdn: a head dim (Dk " + std::to_string(L.Dk) + ", Dv " +
                                    std::to_string(L.Dv) + ") is above kFxGdnMaxHeadDim = " +
                                    std::to_string(kFxGdnMaxHeadDim) + ", the kernels' threadgroup arrays");
    FxGdnMlxLayer g;
    g.L = std::make_shared<const FxGdnLayer>(L);
    g.conv_w = mx::array(L.conv_w.begin(), {int(L.conv_w.size())}, mx::uint16);
    g.norm_w = mx::view(mx::array(L.norm_w.begin(), {L.Dv}, mx::uint16), mx::bfloat16);
    g.A_m = mx::array(L.A_m.begin(), {L.Hv}, mx::uint64);
    g.A_e = mx::array(L.A_e.begin(), {L.Hv}, mx::int32);
    g.dt_sig = mx::array(L.dt_sig.begin(), {L.Hv}, mx::int64);
    g.dt_e = mx::array(L.dt_e.begin(), {L.Hv}, mx::int32);
    mx::eval({g.conv_w, g.norm_w, g.A_m, g.A_e, g.dt_sig, g.dt_e});
    return g;
}

// The state arrays of the given twin states (one a sequence, in order), each checked against the layer.
inline FxGdnMlxState fx_gdn_mlx_state(const FxGdnLayer& L, const std::vector<const FxGdnState*>& seqs) {
    namespace mx = mlx::core;
    if (seqs.empty()) throw std::invalid_argument("rt fx gdn: a state of no sequences");
    std::vector<rtfx_i32> cm, ce, se;
    std::vector<rtfx_i64> S;
    for (const FxGdnState* st : seqs) {
        if (st == nullptr || !fx_gdn_state_fits(L, *st))
            throw std::invalid_argument("rt fx gdn: a sequence's state does not have this layer's shape");
        cm.insert(cm.end(), st->conv_m.begin(), st->conv_m.end());
        ce.insert(ce.end(), st->conv_e.begin(), st->conv_e.end());
        S.insert(S.end(), st->S.begin(), st->S.end());
        se.insert(se.end(), st->S_e.begin(), st->S_e.end());
    }
    const int n = int(seqs.size());
    return {mx::array(cm.begin(), {n, L.K - 1, L.cd}, mx::int32), mx::array(ce.begin(), {n, L.K - 1}, mx::int32),
            mx::array(S.begin(), {n, L.Hv, L.Dv, L.Dk}, mx::int64), mx::array(se.begin(), {n, L.Hv}, mx::int32)};
}

// A fresh state of n sequences (zero history, zero recurrent state: fx_gdn_state_init's).
inline FxGdnMlxState fx_gdn_mlx_state_zero(const FxGdnLayer& L, int n) {
    namespace mx = mlx::core;
    if (n <= 0) throw std::invalid_argument("rt fx gdn: a state of no sequences");
    return {mx::zeros({n, L.K - 1, L.cd}, mx::int32), mx::zeros({n, L.K - 1}, mx::int32),
            mx::zeros({n, L.Hv, L.Dv, L.Dk}, mx::int64), mx::zeros({n, L.Hv}, mx::int32)};
}

// Sequence q of a state, read back to the host as the twin's FxGdnState (a snapshot).
inline FxGdnState fx_gdn_state_host(const FxGdnLayer& L, const FxGdnMlxState& st, int q) {
    namespace mx = mlx::core;
    const int n = st.S.shape(0);
    if (q < 0 || q >= n) throw std::invalid_argument("rt fx gdn: no sequence " + std::to_string(q) + " in the state");
    const mx::array cm = mx::contiguous(st.conv_m), ce = mx::contiguous(st.conv_e), S = mx::contiguous(st.S),
                    se = mx::contiguous(st.S_e);
    mx::eval({cm, ce, S, se});
    const size_t hist = size_t(L.K - 1), cd = size_t(L.cd), hv = size_t(L.Hv), sw = hv * size_t(L.Dv) * size_t(L.Dk);
    const size_t u = size_t(q);
    FxGdnState out;
    out.conv_m.assign(cm.data<rtfx_i32>() + u * hist * cd, cm.data<rtfx_i32>() + (u + 1) * hist * cd);
    out.conv_e.assign(ce.data<rtfx_i32>() + u * hist, ce.data<rtfx_i32>() + (u + 1) * hist);
    out.S.assign(S.data<rtfx_i64>() + u * sw, S.data<rtfx_i64>() + (u + 1) * sw);
    out.S_e.assign(se.data<rtfx_i32>() + u * hv, se.data<rtfx_i32>() + (u + 1) * hv);
    return out;
}

// One call of the layer: n sequences of LT tokens from the state st. Returns y and the state after the last token.
inline FxGdnMlxOut fx_gdn(const FxGdnMlxLayer& g, const FxArr& qkv, const FxArr& z, const FxArr& a, const FxArr& b,
                          const FxGdnMlxState& st, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    using fx_gdn_detail::need;
    if (!g.L) throw std::invalid_argument("rt fx gdn: the layer is not loaded");
    const FxGdnLayer& L = *g.L;
    if (qkv.m.ndim() != 3 || qkv.m.shape(0) <= 0 || qkv.m.shape(1) <= 0)
        throw std::invalid_argument("rt fx gdn: qkv is not [n, LT, cd] with n, LT > 0");
    const int n = qkv.m.shape(0), lt = qkv.m.shape(1), cd = L.cd, vd = L.Hv * L.Dv, hv = L.Hv, K = L.K;
    need(qkv.m, mx::int32, {n, lt, cd}, "qkv");
    need(qkv.e, mx::int32, {n, lt}, "qkv's exponents");
    need(z.m, mx::int32, {n, lt, vd}, "z");
    need(z.e, mx::int32, {n, lt}, "z's exponents");
    need(a.m, mx::int32, {n, lt, hv}, "a");
    need(a.e, mx::int32, {n, lt}, "a's exponents");
    need(b.m, mx::int32, {n, lt, hv}, "b");
    need(b.e, mx::int32, {n, lt}, "b's exponents");
    need(st.conv_m, mx::int32, {n, K - 1, cd}, "the state's conv history");
    need(st.conv_e, mx::int32, {n, K - 1}, "the state's conv history exponents");
    need(st.S, mx::int64, {n, hv, L.Dv, L.Dk}, "the state's recurrent words");
    need(st.S_e, mx::int32, {n, hv}, "the state's head exponents");
    auto c = [&s](const mx::array& x) { return mx::contiguous(x, false, s); };
    const mx::Shape sy{n, lt, vd}, sye{n, lt}, scm{n, K - 1, cd}, sce{n, K - 1}, sS{n, hv, L.Dv, L.Dk}, sSe{n, hv};
    if (!pinned_detail::on_gpu(s)) {
        std::vector<mx::array> in = {c(qkv.m), c(qkv.e), c(z.m),       c(z.e),       c(a.m), c(a.e),
                                     c(b.m),   c(b.e),   c(st.conv_m), c(st.conv_e), c(st.S), c(st.S_e)};
        std::vector<mx::array> r = mx::array::make_arrays(
            {sy, sye, scm, sce, sS, sSe}, {mx::int32, mx::int32, mx::int32, mx::int32, mx::int64, mx::int32},
            std::make_shared<fx_gdn_detail::FxGdnCpu>(s, g.L), in);
        return {{r[0], r[1]}, {r[2], r[3], r[4], r[5]}};
    }
    const int NS = 2 * L.Hk + hv, SEG = std::max(L.Dk, L.Dv), rows = n * lt;
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl = {
        {"HK", L.Hk}, {"HV", hv}, {"DK", L.Dk}, {"DV", L.Dv}, {"KC", K}, {"NS", NS}, {"CD", cd}, {"SEG", SEG}};
    static const auto conv = rt::gpu_kernel("rt_fx_gdn_conv", {"qkv", "qkv_e", "conv_m", "conv_e", "conv_w"},
                                                    {"c64", "ce"}, fx_gdn_detail::conv_body(), fx_gdn_detail::header(), fx_gdn_detail::header(true));
    static const auto head = rt::gpu_kernel(
        "rt_fx_gdn_head",
        {"nqk", "nqke", "c64", "ce", "am", "ae", "bm", "be", "qkv_e", "conv_e", "A_m", "A_e", "dt_sig", "dt_e", "S_in",
         "Se_in"},
        {"S_out", "Se_out", "o", "oe"}, fx_gdn_detail::head_body(), fx_gdn_detail::header(), fx_gdn_detail::header(true));
    static const auto out = rt::gpu_kernel("rt_fx_gdn_out", {"z", "ze", "nm", "ne"}, {"y", "ye", "scr"},
                                                   fx_gdn_detail::out_body(), fx_gdn_detail::header(), fx_gdn_detail::header(true));
    static const auto hist = rt::gpu_kernel("rt_fx_gdn_hist", {"qkv", "qkv_e", "conv_m", "conv_e"},
                                                    {"hm", "he"}, fx_gdn_detail::hist_body(), fx_gdn_detail::header(), fx_gdn_detail::header(true));
    const auto cv = conv({qkv.m, qkv.e, st.conv_m, st.conv_e, g.conv_w}, {mx::Shape{n, lt, cd}, mx::Shape{n, lt, NS}},
                         {mx::int64, mx::int32}, {256 * NS, rows, 1}, {256, 1, 1}, tpl, std::nullopt, false, s);
    // q and k: the first 2 Hk blocks of every row, L2-normed by FX-2's node.
    const mx::array qk = mx::reshape(mx::slice(cv[0], {0, 0, 0}, {n, lt, 2 * L.Hk * L.Dk}, s), {n, lt, 2 * L.Hk, L.Dk},
                                     s);
    const mx::array qke = mx::slice(cv[1], {0, 0, 0}, {n, lt, 2 * L.Hk}, s);
    const FxArr nqk = fx_norm(qk, qke, std::nullopt, L.l2_eps, false, s);
    const auto hd = head({nqk.m, nqk.e, cv[0], cv[1], a.m, a.e, b.m, b.e, qkv.e, st.conv_e, g.A_m, g.A_e, g.dt_sig,
                          g.dt_e, st.S, st.S_e},
                         {sS, sSe, mx::Shape{n, lt, hv, L.Dv}, mx::Shape{n, lt, hv}},
                         {mx::int64, mx::int32, mx::int64, mx::int32}, {256 * hv, n, 1}, {256, 1, 1}, tpl,
                         std::nullopt, false, s);
    // The gated RMSNorm of every head's o, by FX-2's node with the layer's weight.
    const FxArr nm = fx_norm(hd[2], hd[3], g.norm_w, L.rms_eps, true, s);
    const auto ot = out({z.m, z.e, mx::reshape(nm.m, sy, s), nm.e}, {sy, sye, mx::Shape{n, lt, vd, 2}},
                        {mx::int32, mx::int32, mx::uint64}, {256, rows, 1}, {256, 1, 1}, tpl, std::nullopt, false, s);
    const auto hs = hist({qkv.m, qkv.e, st.conv_m, st.conv_e}, {scm, sce}, {mx::int32, mx::int32},
                         {256 * (K - 1), n, 1}, {256, 1, 1}, tpl, std::nullopt, false, s);
    return {{ot[0], ot[1]}, {hs[0], hs[1], hd[0], hd[1]}};
}

}  // namespace rt
