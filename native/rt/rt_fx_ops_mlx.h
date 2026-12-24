// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-2 (ONE_MIND.md 3.4.5.5, FX-N and FX-M).
// No source counterpart. PROPOSED.
//
// The fixed-point step's norm, SwiGLU and residual add as MLX nodes. On a GPU stream each is a Metal kernel whose
// body is rt_fx_kernels.h's RTFXK_NORM / RTFXK_SWIGLU / RTFXK_RESID over rt_fx.h's and rt_fx_ops.h's integer text;
// on a CPU stream the primitive FxOpsCpu runs the C++ twin (rt_fx_ops.h). Every reduction is an integer max, or an
// exact 128-bit sum, so no result depends on the launch shape, how many vectors share a launch, or the device.
//
// The arrays. A block fixed-point batch is (m [..., n], e int32 [...]): value = m * 2^e. Activations are int32
// mantissas; the residual stream is int64 (rt_fx_ops.h's residual rule keeps its top bit at most 61).
//  fx_norm         (xm int64 [..., n], xe) times an optional bf16 weight [n], RMSNorm (mean) or L2, onto (int32, e).
//  fx_swiglu       silu(g) * u of two int32 batches of one shape, onto (int32, e).
//  fx_residual_add the int64 residual plus an int32 delta of one shape, onto (int64, e).
// RTFX_BAD. A vector whose input exponent is RTFX_BAD (its bf16 input was not finite, rt_fx_qmv_mlx.h) gives zero
// mantissas and RTFX_BAD; so does every vector of fx_norm when a weight is not finite (the twin's fx_norm refuses
// that weight). The caller refuses by name downstream, as fx_argmax's RTFX_NO_TOKEN does. What the op can see
// before it runs it refuses here, by name: a wrong dtype or shape, n outside [1, 2^16), an eps that is not a
// positive normal float32.
#pragma once

#include "rt_fx_kernels.h"
#include "rt_mlx_kernel.h"
#include "rt_fx_qmv_mlx.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

namespace fx_ops_detail {

// The header for Metal, or for CUDA behind rt::kCudaMetalShim (only the FX-0 prelude differs).
inline std::string header(bool cuda = false) {
    return std::string(cuda ? rtfx_cuda_header() : rtfx_metal_header()) + rtfxo_metal_header() + "#define RTFX_BAD (-2147483647 - 1)\n";
}

inline const char* norm_body() { return RTFXK_NORM(RTFX_EMIT_TEXT); }

inline const char* swiglu_body() { return RTFXK_SWIGLU(RTFX_EMIT_TEXT); }

inline const char* resid_body() { return RTFXK_RESID(RTFX_EMIT_TEXT); }

enum class FxOpsOp { Norm, Swiglu, Resid };

// The twin over a batch of vectors with the kernels' RTFX_BAD rules. Host only; the CPU node and the tests call it.
inline void norm_batch(const rtfx_i64* xm, const rtfx_i32* xe, const rtfx_u16* w, rtfx_u32 eps_bits, bool mean,
                       int nv, int n, rtfx_i32* ym, rtfx_i32* ye) {
    for (int v = 0; v < nv; ++v) {
        rtfx_i32* yv = ym + size_t(v) * n;
        if (xe[v] == RTFX_BAD || !fx_norm(xm + size_t(v) * n, xe[v], n, w, eps_bits, mean, yv, ye + v)) {
            std::fill(yv, yv + n, 0);
            ye[v] = RTFX_BAD;
        }
    }
}
inline void swiglu_batch(const rtfx_i32* gm, const rtfx_i32* ge, const rtfx_i32* um, const rtfx_i32* ue, int nv, int n,
                         rtfx_i32* ym, rtfx_i32* ye) {
    for (int v = 0; v < nv; ++v) {
        rtfx_i32* yv = ym + size_t(v) * n;
        if (ge[v] == RTFX_BAD || ue[v] == RTFX_BAD) {
            std::fill(yv, yv + n, 0);
            ye[v] = RTFX_BAD;
        } else {
            fx_swiglu(gm + size_t(v) * n, ge[v], um + size_t(v) * n, ue[v], n, yv, ye + v);
        }
    }
}
inline void resid_batch(const rtfx_i64* rm, const rtfx_i32* re, const rtfx_i32* dm, const rtfx_i32* de, int nv, int n,
                        rtfx_i64* om, rtfx_i32* oe) {
    for (int v = 0; v < nv; ++v) {
        rtfx_i64* ov = om + size_t(v) * n;
        if (re[v] == RTFX_BAD || de[v] == RTFX_BAD) {
            std::fill(ov, ov + n, 0);
            oe[v] = RTFX_BAD;
        } else {
            fx_residual_add(rm + size_t(v) * n, re[v], dm + size_t(v) * n, de[v], n, ov, oe + v);
        }
    }
}

// The CPU node of the FX-2 ops: the C++ twin with the kernels' RTFX_BAD rules.
class FxOpsCpu : public mlx::core::Primitive {
public:
    FxOpsCpu(mlx::core::Stream s, FxOpsOp op, bool has_w, bool mean, rtfx_u32 eps_bits)
        : mlx::core::Primitive(s), op_(op), has_w_(has_w), mean_(mean), eps_bits_(eps_bits) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("rt fx ops: an input is not row-contiguous (the builder makes it so)");
        for (mx::array& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        for (mx::array& o : out) enc.set_output_array(o);
        const int nv = in[0].shape(0), n = in[0].shape(1);
        switch (op_) {
            case FxOpsOp::Norm: {
                const rtfx_i64* xm = in[0].data<rtfx_i64>();
                const rtfx_i32* xe = in[1].data<rtfx_i32>();
                const rtfx_u16* w = has_w_ ? in[2].data<rtfx_u16>() : nullptr;
                rtfx_i32* ym = out[0].data<rtfx_i32>();
                rtfx_i32* ye = out[1].data<rtfx_i32>();
                const rtfx_u32 eps = eps_bits_;
                const bool mean = mean_;
                enc.dispatch([=] { norm_batch(xm, xe, w, eps, mean, nv, n, ym, ye); });
                break;
            }
            case FxOpsOp::Swiglu: {
                const rtfx_i32* gm = in[0].data<rtfx_i32>();
                const rtfx_i32* ge = in[1].data<rtfx_i32>();
                const rtfx_i32* um = in[2].data<rtfx_i32>();
                const rtfx_i32* ue = in[3].data<rtfx_i32>();
                rtfx_i32* ym = out[0].data<rtfx_i32>();
                rtfx_i32* ye = out[1].data<rtfx_i32>();
                enc.dispatch([=] { swiglu_batch(gm, ge, um, ue, nv, n, ym, ye); });
                break;
            }
            case FxOpsOp::Resid: {
                const rtfx_i64* rm = in[0].data<rtfx_i64>();
                const rtfx_i32* re = in[1].data<rtfx_i32>();
                const rtfx_i32* dm = in[2].data<rtfx_i32>();
                const rtfx_i32* de = in[3].data<rtfx_i32>();
                rtfx_i64* om = out[0].data<rtfx_i64>();
                rtfx_i32* oe = out[1].data<rtfx_i32>();
                enc.dispatch([=] { resid_batch(rm, re, dm, de, nv, n, om, oe); });
                break;
            }
        }
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error("rt fx ops: FxOpsCpu is built only on a CPU stream (a GPU stream takes the GPU kernels)");
    }
    const char* name() const override { return "RtFxOps"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const FxOpsCpu*>(&other);
        return o && o->op_ == op_ && o->has_w_ == has_w_ && o->mean_ == mean_ && o->eps_bits_ == eps_bits_;
    }

private:
    FxOpsOp op_;
    bool has_w_;
    bool mean_;
    rtfx_u32 eps_bits_;
};

// A batch's mantissas as [m, n] (contiguous) after checking dtype and rank; the vector count m and length n out.
inline mlx::core::array flat_m(const mlx::core::array& a, mlx::core::Dtype dt, const char* op, const char* what,
                               int& m, int& n, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (a.dtype() != dt || a.ndim() < 1 || a.shape(-1) <= 0)
        throw std::invalid_argument(std::string("rt fx ") + op + ": " + what + " is not " +
                                    (dt == mx::int64 ? "int64" : "int32") + " [..., n] with n > 0");
    n = a.shape(-1);
    if (n >= (1 << 16))
        throw std::invalid_argument(std::string("rt fx ") + op + ": " + what + " has n = " + std::to_string(n) +
                                    ", outside the twin's domain [1, 65536)");
    m = int(a.size() / size_t(n));
    return mx::contiguous(mx::reshape(a, {m, n}, s), false, s);
}

// A batch's exponents as [m] after checking that they are int32, one a vector (as rt_fx_qmv_mlx.h's flat_e).
inline mlx::core::array flat_e(const mlx::core::array& e, int m, const char* op, const char* what,
                               const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (e.dtype() != mx::int32 || int(e.size()) != m)
        throw std::invalid_argument(std::string("rt fx ") + op + ": " + what +
                                    " are not one int32 exponent a vector");
    return mx::contiguous(mx::reshape(e, {m}, s), false, s);
}

inline mlx::core::Shape batch_shape(const mlx::core::array& mant) {
    mlx::core::Shape es = mant.shape();
    es.pop_back();
    return es;
}

}  // namespace fx_ops_detail

// RMSNorm (mean = true) or the L2 norm (mean = false) of each vector of (xm int64 [..., n], xe int32 [...]), times
// w (bf16 [n], or none), onto (int32 [..., n], int32 [...]) with each vector's top bit at 29. eps_bits is the
// float32 eps's bits (positive, finite, normal; refused by name otherwise).
inline FxArr fx_norm(const mlx::core::array& xm, const mlx::core::array& xe, const std::optional<mlx::core::array>& w,
                     rtfx_u32 eps_bits, bool mean, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (!fx_eps_ok(eps_bits))
        throw std::invalid_argument("rt fx norm: eps (float32 bits " + std::to_string(eps_bits) +
                                    ") is not a positive normal float32");
    int m = 0, n = 0;
    mx::array x2 = fx_ops_detail::flat_m(xm, mx::int64, "norm", "x", m, n, s);
    mx::array e1 = fx_ops_detail::flat_e(xe, m, "norm", "x's exponents", s);
    if (w && (w->dtype() != mx::bfloat16 || w->ndim() != 1 || w->shape(0) != n))
        throw std::invalid_argument("rt fx norm: the weight is not bfloat16 [" + std::to_string(n) + "]");
    // With no weight the kernel's w is a one-element placeholder it never reads (HAS_W is false).
    mx::array wb = w ? pinned_detail::bits(*w, s) : mx::zeros({1}, mx::uint16, s);
    std::vector<mx::array> in = {x2, e1, wb};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_norm", {"xm", "xe", "w"}, {"ym", "ye"},
                                                          fx_ops_detail::norm_body(), fx_ops_detail::header(), fx_ops_detail::header(true));
        res = kernel(in, {mx::Shape{m, n}, mx::Shape{m}}, {mx::int32, mx::int32}, {256, m, 1}, {256, 1, 1},
                     {{"N", n}, {"HAS_W", bool(w)}, {"MEAN", mean}, {"EPS", int(eps_bits)}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays(
            {mx::Shape{m, n}, mx::Shape{m}}, {mx::int32, mx::int32},
            std::make_shared<fx_ops_detail::FxOpsCpu>(s, fx_ops_detail::FxOpsOp::Norm, bool(w), mean, eps_bits), in);
    }
    return {mx::reshape(res[0], xm.shape(), s), mx::reshape(res[1], fx_ops_detail::batch_shape(xm), s)};
}

// silu(g) * u of two int32 block batches of one shape, onto (int32 [..., n], int32 [...]) with the top bit at 29.
inline FxArr fx_swiglu(const FxArr& g, const FxArr& u, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (g.m.shape() != u.m.shape())
        throw std::invalid_argument("rt fx swiglu: the gate and the up projection differ in shape");
    int m = 0, n = 0;
    mx::array g2 = fx_ops_detail::flat_m(g.m, mx::int32, "swiglu", "the gate", m, n, s);
    mx::array u2 = fx_ops_detail::flat_m(u.m, mx::int32, "swiglu", "the up projection", m, n, s);
    mx::array ge = fx_ops_detail::flat_e(g.e, m, "swiglu", "the gate's exponents", s);
    mx::array ue = fx_ops_detail::flat_e(u.e, m, "swiglu", "the up projection's exponents", s);
    std::vector<mx::array> in = {g2, ge, u2, ue};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel =
            rt::gpu_kernel("rt_fx_swiglu", {"gm", "ge", "um", "ue"}, {"ym", "ye", "scr"},
                                   fx_ops_detail::swiglu_body(), fx_ops_detail::header(), fx_ops_detail::header(true));
        res = kernel(in, {mx::Shape{m, n}, mx::Shape{m}, mx::Shape{m, n, 2}}, {mx::int32, mx::int32, mx::uint64},
                     {256, m, 1}, {256, 1, 1}, {{"N", n}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays(
            {mx::Shape{m, n}, mx::Shape{m}}, {mx::int32, mx::int32},
            std::make_shared<fx_ops_detail::FxOpsCpu>(s, fx_ops_detail::FxOpsOp::Swiglu, false, false, 0u), in);
    }
    return {mx::reshape(res[0], g.m.shape(), s), mx::reshape(res[1], fx_ops_detail::batch_shape(g.m), s)};
}

// The residual add: (r.m int64 [..., n], r.e) plus (d.m int32 [..., n], d.e), each vector's exact sum rounded once
// onto rt_fx_ops.h's residual grid: (int64 [..., n], int32 [...]).
inline FxArr fx_residual_add(const FxArr& r, const FxArr& d, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (r.m.shape() != d.m.shape())
        throw std::invalid_argument("rt fx residual: the residual and the delta differ in shape");
    int m = 0, n = 0;
    mx::array r2 = fx_ops_detail::flat_m(r.m, mx::int64, "residual", "the residual", m, n, s);
    mx::array d2 = fx_ops_detail::flat_m(d.m, mx::int32, "residual", "the delta", m, n, s);
    mx::array re = fx_ops_detail::flat_e(r.e, m, "residual", "the residual's exponents", s);
    mx::array de = fx_ops_detail::flat_e(d.e, m, "residual", "the delta's exponents", s);
    std::vector<mx::array> in = {r2, re, d2, de};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_resid", {"rm", "re", "dm", "de"}, {"om", "oe"},
                                                          fx_ops_detail::resid_body(), fx_ops_detail::header(), fx_ops_detail::header(true));
        res = kernel(in, {mx::Shape{m, n}, mx::Shape{m}}, {mx::int64, mx::int32}, {256, m, 1}, {256, 1, 1},
                     {{"N", n}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays(
            {mx::Shape{m, n}, mx::Shape{m}}, {mx::int64, mx::int32},
            std::make_shared<fx_ops_detail::FxOpsCpu>(s, fx_ops_detail::FxOpsOp::Resid, false, false, 0u), in);
    }
    return {mx::reshape(res[0], r.m.shape(), s), mx::reshape(res[1], fx_ops_detail::batch_shape(r.m), s)};
}

}  // namespace rt
