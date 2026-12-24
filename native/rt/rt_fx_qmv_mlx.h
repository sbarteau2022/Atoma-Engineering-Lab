// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5, FX-Q). No source
// counterpart. PROPOSED.
//
// The fixed-point step's first ops as MLX nodes: the boundary conversion of a bfloat16 vector to block fixed point,
// the row-exact quantized product, requantization of its rows, and the argmax over them. On a GPU stream each is a
// Metal kernel whose functions are rt_fx.h's and rt_fx_qmv.h's integer text; on a CPU stream the primitive FxCpu
// runs the C++ twin. Every sum is an integer sum, so no result depends on a launch's shape, the order of the adds,
// how many vectors share a launch, or the device.
//
// The arrays. A block fixed-point batch is (m int32 [..., k], e int32 [...]): value = m * 2^e. A vector with an
// infinite or NaN input has e = RTFX_BAD and m zero; requantization keeps RTFX_BAD and the argmax returns
// RTFX_NO_TOKEN for it, so the caller refuses by name (no NaN exists in integers). Exact rows are uint64
// [m, out, 2] (low word, high word of a signed 128-bit integer), in units 2^(emin_r - 134 + e_v); emin is int32
// [out], from fx_row_exponents at load.
#pragma once

#include "rt_fx_kernels.h"
#include "rt_mlx_kernel.h"
#include "rt_pmath_mlx.h"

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

#define RTFX_BAD (-2147483647 - 1)
#define RTFX_NO_TOKEN 0xffffffffu

namespace rt {

struct FxArr {
    mlx::core::array m;
    mlx::core::array e;
};

namespace fx_detail {

// The header for Metal, or for CUDA behind rt::kCudaMetalShim (only the FX-0 prelude differs).
inline std::string header(bool cuda = false) {
    return std::string(cuda ? rtfx_cuda_header() : rtfx_metal_header()) + rtfxq_metal_header() + "#define RTFX_BAD (-2147483647 - 1)\n";
}

inline const char* from_bf16_body() { return RTFXK_FROM_BF16(RTFX_EMIT_TEXT); }

inline const char* rows_body() { return RTFXK_ROWS(RTFX_EMIT_TEXT); }

inline const char* requant_body() { return RTFXK_REQUANT(RTFX_EMIT_TEXT); }

inline const char* argmax_body() { return RTFXK_ARGMAX(RTFX_EMIT_TEXT); }

enum class FxOp { FromBf16, Rows, Requant, Argmax };

// The CPU node of every FX op: the C++ twin, with the same RTFX_BAD rules as the Metal kernels.
class FxCpu : public mlx::core::Primitive {
public:
    FxCpu(mlx::core::Stream s, FxOp op, int bits) : mlx::core::Primitive(s), op_(op), bits_(bits) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("rt fx: an input is not row-contiguous (the builder makes it so)");
        for (mx::array& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        for (mx::array& o : out) enc.set_output_array(o);
        switch (op_) {
            case FxOp::FromBf16: {
                const rtfx_u16* x = in[0].data<rtfx_u16>();
                rtfx_i32* m = out[0].data<rtfx_i32>();
                rtfx_i32* e = out[1].data<rtfx_i32>();
                const int nv = in[0].shape(0), k = in[0].shape(1);
                enc.dispatch([x, m, e, nv, k] {
                    FxVec v;
                    for (int i = 0; i < nv; ++i) {
                        if (fx_from_bf16(x + size_t(i) * k, size_t(k), v)) {
                            std::copy(v.m.begin(), v.m.end(), m + size_t(i) * k);
                            e[i] = v.e;
                        } else {
                            std::fill(m + size_t(i) * k, m + size_t(i + 1) * k, 0);
                            e[i] = RTFX_BAD;
                        }
                    }
                });
                break;
            }
            case FxOp::Rows: {
                const rtfx_i32* x = in[0].data<rtfx_i32>();
                const rtfx_u32* w = in[1].data<rtfx_u32>();
                const rtfx_u16* sc = in[2].data<rtfx_u16>();
                const rtfx_u16* bi = in[3].data<rtfx_u16>();
                const rtfx_i32* em = in[4].data<rtfx_i32>();
                rtfx_u64* R = out[0].data<rtfx_u64>();
                const int m = in[0].shape(0), k = in[0].shape(1), n = in[1].shape(0), bits = bits_;
                enc.dispatch([=] { fx_qmv_rows_cpu(x, w, sc, bi, em, R, m, k, n, bits); });
                break;
            }
            case FxOp::Requant: {
                const rtfx_u64* R = in[0].data<rtfx_u64>();
                const rtfx_i32* em = in[1].data<rtfx_i32>();
                const rtfx_i32* ex = in[2].data<rtfx_i32>();
                rtfx_i32* ym = out[0].data<rtfx_i32>();
                rtfx_i32* ye = out[1].data<rtfx_i32>();
                const int m = in[0].shape(0), n = in[0].shape(1);
                enc.dispatch([=] {
                    fx_requant_rows_cpu(R, em, ex, ym, ye, m, n);
                    for (int v = 0; v < m; ++v)
                        if (ex[v] == RTFX_BAD) {
                            std::fill(ym + size_t(v) * n, ym + size_t(v + 1) * n, 0);
                            ye[v] = RTFX_BAD;
                        }
                });
                break;
            }
            case FxOp::Argmax: {
                const rtfx_u64* R = in[0].data<rtfx_u64>();
                const rtfx_i32* em = in[1].data<rtfx_i32>();
                const rtfx_i32* ex = in[2].data<rtfx_i32>();
                rtfx_u32* idx = out[0].data<rtfx_u32>();
                const int m = in[0].shape(0), n = in[0].shape(1);
                enc.dispatch([=] {
                    fx_argmax_rows_cpu(R, em, idx, m, n);
                    for (int v = 0; v < m; ++v)
                        if (ex[v] == RTFX_BAD) idx[v] = RTFX_NO_TOKEN;
                });
                break;
            }
        }
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error("rt fx: FxCpu is built only on a CPU stream (a GPU stream takes the GPU kernels)");
    }
    const char* name() const override { return "RtFx"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const FxCpu*>(&other);
        return o && o->op_ == op_ && o->bits_ == bits_;
    }

private:
    FxOp op_;
    int bits_;
};

inline mlx::core::array flat_e(const mlx::core::array& e, int m, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (e.dtype() != mx::int32 || int(e.size()) != m)
        throw std::invalid_argument("rt fx: the exponents are not one int32 a vector");
    return mx::contiguous(mx::reshape(e, {m}, s), false, s);
}

}  // namespace fx_detail

// Each row's emin for the matrix (evaluated on the host once, at load), or a refusal naming the row.
inline mlx::core::array fx_row_exponents(const mlx::core::array& scales, const mlx::core::array& biases) {
    namespace mx = mlx::core;
    if (scales.ndim() != 2 || biases.shape() != scales.shape() || scales.dtype() != mx::bfloat16 ||
        biases.dtype() != mx::bfloat16)
        throw std::invalid_argument("rt fx: scales and biases are not bfloat16 matrices of one shape");
    mx::array sb = mx::contiguous(mx::view(scales, mx::uint16), false);
    mx::array bb = mx::contiguous(mx::view(biases, mx::uint16), false);
    mx::eval({sb, bb});
    std::vector<rtfx_i32> emin;
    const int out = scales.shape(0), groups = scales.shape(1);
    if (const std::string why = fx_row_exponents(sb.data<rtfx_u16>(), bb.data<rtfx_u16>(), out, groups, emin);
        !why.empty())
        throw std::invalid_argument("rt fx: the matrix cannot be taken: " + why);
    return mx::array(emin.begin(), {out}, mx::int32);
}

// x [..., k] bfloat16 to block fixed point (the boundary: an embedding row in).
inline FxArr fx_from_bf16(const mlx::core::array& x, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (x.dtype() != mx::bfloat16 || x.ndim() < 1 || x.shape(-1) <= 0)
        throw std::invalid_argument("rt fx: the boundary conversion takes bfloat16 [..., k]");
    const int k = x.shape(-1), m = int(x.size() / size_t(k));
    mx::Shape es = x.shape();
    es.pop_back();
    mx::array xb = pinned_detail::bits(mx::reshape(x, {m, k}, s), s);
    std::vector<mx::array> out;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_from_bf16", {"x"}, {"m", "e"},
                                                          fx_detail::from_bf16_body(), fx_detail::header(), fx_detail::header(true));
        out = kernel({xb}, {mx::Shape{m, k}, mx::Shape{m}}, {mx::int32, mx::int32}, {256, m, 1}, {256, 1, 1},
                     {{"K", k}}, std::nullopt, false, s);
    } else {
        out = mx::array::make_arrays({mx::Shape{m, k}, mx::Shape{m}}, {mx::int32, mx::int32},
                                     std::make_shared<fx_detail::FxCpu>(s, fx_detail::FxOp::FromBf16, 0), {xb});
    }
    return {mx::reshape(out[0], x.shape(), s), mx::reshape(out[1], es, s)};
}

// The exact rows of x W^T: uint64 [m, out, 2] for x's m vectors (x.m [..., k] int32), emin from fx_row_exponents.
// Any m in one launch (RTFXK_ROWS streams the vectors through blocks of rb); rb changes the time, never a bit.
inline mlx::core::array fx_qmv_rows(const FxArr& x, const mlx::core::array& w, const mlx::core::array& scales,
                                    const mlx::core::array& biases, const mlx::core::array& emin, int group, int bits,
                                    const mlx::core::Stream& s, int rb = RTFXK_ROWS_RB_DEFAULT) {
    namespace mx = mlx::core;
    if (w.ndim() != 2 || scales.ndim() != 2 || w.dtype() != mx::uint32 || scales.dtype() != mx::bfloat16 ||
        biases.dtype() != mx::bfloat16 || biases.shape() != scales.shape())
        throw std::invalid_argument("rt fx qmv: the matrix is not MLX's affine format (uint32 words, bf16 scales)");
    const int k = scales.shape(1) * 64, out = w.shape(0);
    if (const std::string why = fx_qmv_refusal(k, out, bits, group, w.shape(1), scales.shape(0), scales.shape(1));
        !why.empty())
        throw std::invalid_argument("rt fx qmv: " + why);
    if (emin.dtype() != mx::int32 || emin.ndim() != 1 || emin.shape(0) != out)
        throw std::invalid_argument("rt fx qmv: emin is not one int32 a row (fx_row_exponents makes it)");
    if (x.m.dtype() != mx::int32 || x.m.ndim() < 1 || x.m.shape(-1) != k)
        throw std::invalid_argument("rt fx qmv: x is not int32 [..., " + std::to_string(k) + "]");
    const long long mll = (long long)(x.m.size() / size_t(k));
    if (const std::string why = rtfxk_rows_refusal(mll, k, out, rb); !why.empty())
        throw std::invalid_argument("rt fx qmv: " + why);
    const int m = int(mll);
    if (m == 0) return mx::zeros({0, out, 2}, mx::uint64, s);
    mx::array xm = mx::contiguous(mx::reshape(x.m, {m, k}, s), false, s);
    mx::array wc = mx::contiguous(w, false, s);
    mx::array sb = pinned_detail::bits(scales, s);
    mx::array bb = pinned_detail::bits(biases, s);
    mx::array ec = mx::contiguous(emin, false, s);
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_qmv_rows", {"x", "w", "scales", "biases", "emin"},
                                                          {"rows"}, fx_detail::rows_body(), fx_detail::header(), fx_detail::header(true));
        const RtfxkRowsLaunch l = rtfxk_rows_launch(k, out, m, rb);
        return kernel({xm, wc, sb, bb, ec}, {mx::Shape{m, out, 2}}, {mx::uint64}, {l.tg * l.nx, l.gy, 1},
                      {l.tg, 1, 1},
                      {{"BITS", bits}, {"K", k}, {"G", l.g}, {"R", l.r}, {"RB", rb}, {"YC", l.yc}, {"OUT", out}},
                      std::nullopt, false, s)[0];
    }
    return mx::array(mx::Shape{m, out, 2}, mx::uint64,
                     std::make_shared<fx_detail::FxCpu>(s, fx_detail::FxOp::Rows, bits), {xm, wc, sb, bb, ec});
}

// The rows onto one block fixed-point grid a vector: m int32 [m, out], e int32 [m].
inline FxArr fx_requant(const mlx::core::array& rows, const mlx::core::array& emin, const mlx::core::array& e_x,
                        const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (rows.dtype() != mx::uint64 || rows.ndim() != 3 || rows.shape(2) != 2)
        throw std::invalid_argument("rt fx requant: rows are not uint64 [m, out, 2]");
    const int m = rows.shape(0), out = rows.shape(1);
    mx::array ex = fx_detail::flat_e(e_x, m, s);
    std::vector<mx::array> in = {mx::contiguous(rows, false, s), mx::contiguous(emin, false, s), ex};
    std::vector<mx::array> res;
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_requant", {"rows", "emin", "e_x"}, {"ym", "ye"},
                                                          fx_detail::requant_body(), fx_detail::header(), fx_detail::header(true));
        res = kernel(in, {mx::Shape{m, out}, mx::Shape{m}}, {mx::int32, mx::int32}, {256, m, 1}, {256, 1, 1},
                     {{"OUT", out}}, std::nullopt, false, s);
    } else {
        res = mx::array::make_arrays({mx::Shape{m, out}, mx::Shape{m}}, {mx::int32, mx::int32},
                                     std::make_shared<fx_detail::FxCpu>(s, fx_detail::FxOp::Requant, 0), in);
    }
    return {res[0], res[1]};
}

// The index of each vector's largest exact row (ties to the lowest index): uint32 [m]; RTFX_NO_TOKEN for a vector
// whose input was not finite.
inline mlx::core::array fx_argmax(const mlx::core::array& rows, const mlx::core::array& emin,
                                  const mlx::core::array& e_x, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (rows.dtype() != mx::uint64 || rows.ndim() != 3 || rows.shape(2) != 2)
        throw std::invalid_argument("rt fx argmax: rows are not uint64 [m, out, 2]");
    const int m = rows.shape(0);
    mx::array ex = fx_detail::flat_e(e_x, m, s);
    std::vector<mx::array> in = {mx::contiguous(rows, false, s), mx::contiguous(emin, false, s), ex};
    if (pinned_detail::on_gpu(s)) {
        static const auto kernel = rt::gpu_kernel("rt_fx_argmax", {"rows", "emin", "e_x"}, {"idx"},
                                                          fx_detail::argmax_body(), fx_detail::header(), fx_detail::header(true));
        return kernel(in, {mx::Shape{m}}, {mx::uint32}, {256, m, 1}, {256, 1, 1}, {{"OUT", rows.shape(1)}},
                      std::nullopt, false, s)[0];
    }
    return mx::array(mx::Shape{m}, mx::uint32, std::make_shared<fx_detail::FxCpu>(s, fx_detail::FxOp::Argmax, 0), in);
}

}  // namespace rt
