// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart. PROPOSED.
//
// The pinned math (rt_pmath.h) as MLX ops, for the executor's RT_MATH_PINNED: silu, swiglu, x * sigmoid(gate) and
// the gated-delta gates in bfloat16 graphs. Each op is one node whose code is rt_pmath's on both devices: on a GPU
// stream a Metal kernel (mx::fast::metal_kernel) whose header is rtpm_metal_header(), on a CPU stream the primitive
// PinnedCpu, which runs the same functions compiled as C++. Neither is fused by mx::compile (a custom node is not
// elementwise to it), so a compiled step and a lazy step run the same code for these ops; the library ops they
// replace are fused by compile on the CPU into kernels that take e^x from the host's libm (CI at 40fd6ab).
//
// bfloat16 values cross as uint16 views (mx::view), so neither device converts them: each op rounds to bfloat16
// with rtpm_bf16 exactly where MLX's library graph rounds.
#pragma once

#include "rt_pmath.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <optional>
#include <tuple>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rt {

enum class PinnedOp : int { Silu = 1, Swiglu = 2, SigMul = 3, GdGates = 4 };

inline const char* pinned_op_name(PinnedOp op) {
    switch (op) {
        case PinnedOp::Silu: return "silu";
        case PinnedOp::Swiglu: return "swiglu";
        case PinnedOp::SigMul: return "sig_mul";
        case PinnedOp::GdGates: return "gd_gates";
    }
    return "unknown";
}

// The kernel bodies: silu over N elements; swiglu (OP 2) or x * sigmoid(w) (OP 3) over N pairs; the gated-delta
// gates, reading dt_bias and A_log at i % HV.
inline const char* pinned_unary_metal_body() {
    return R"METAL(
  const uint i = thread_position_in_grid.x;
  if (i >= N) return;
  y[i] = rtpm_silu_bf16(x[i]);
)METAL";
}
inline const char* pinned_binary_metal_body() {
    return R"METAL(
  const uint i = thread_position_in_grid.x;
  if (i >= N) return;
  y[i] = OP == 2 ? rtpm_swiglu_bf16(x[i], w[i]) : rtpm_sig_mul_bf16(x[i], w[i]);
)METAL";
}
inline const char* pinned_gates_metal_body() {
    return R"METAL(
  const uint i = thread_position_in_grid.x;
  if (i >= N) return;
  const uint h = i % HV;
  rtpm_gate gt = rtpm_gd_gate(a[i], b[i], dt_bias[h], a_log[h]);
  g[i] = gt.g;
  beta[i] = gt.beta;
)METAL";
}

// The CPU node. Inputs are row-contiguous (the builders below make them so): uint16 bfloat16 bits, and for the
// gates two float32 vectors of length hv. Outputs: uint16 for the elementwise ops; float32 g and uint16 beta for
// the gates.
class PinnedCpu : public mlx::core::Primitive {
public:
    PinnedCpu(mlx::core::Stream s, PinnedOp op, int hv) : mlx::core::Primitive(s), op_(op), hv_(hv) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument(std::string("rt pinned ") + pinned_op_name(op_) +
                                            ": an input is not row-contiguous (the builder makes it so)");
        for (mx::array& o : out) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        for (mx::array& o : out) enc.set_output_array(o);
        const size_t n = out[0].size();
        switch (op_) {
            case PinnedOp::Silu: {
                const rtpm_u16* x = in[0].data<rtpm_u16>();
                rtpm_u16* y = out[0].data<rtpm_u16>();
                enc.dispatch([x, y, n] {
                    for (size_t i = 0; i < n; ++i) y[i] = rtpm_silu_bf16(x[i]);
                });
                break;
            }
            case PinnedOp::Swiglu:
            case PinnedOp::SigMul: {
                const rtpm_u16* x = in[0].data<rtpm_u16>();
                const rtpm_u16* w = in[1].data<rtpm_u16>();
                rtpm_u16* y = out[0].data<rtpm_u16>();
                const bool swiglu = op_ == PinnedOp::Swiglu;
                enc.dispatch([x, w, y, n, swiglu] {
                    for (size_t i = 0; i < n; ++i) y[i] = swiglu ? rtpm_swiglu_bf16(x[i], w[i]) : rtpm_sig_mul_bf16(x[i], w[i]);
                });
                break;
            }
            case PinnedOp::GdGates: {
                const rtpm_u16* a = in[0].data<rtpm_u16>();
                const rtpm_u16* b = in[1].data<rtpm_u16>();
                const float* dt = in[2].data<float>();
                const float* al = in[3].data<float>();
                float* g = out[0].data<float>();
                rtpm_u16* beta = out[1].data<rtpm_u16>();
                const size_t hv = size_t(hv_);
                enc.dispatch([a, b, dt, al, g, beta, n, hv] {
                    for (size_t i = 0; i < n; ++i) {
                        const rtpm_gate gt = rtpm_gd_gate(a[i], b[i], dt[i % hv], al[i % hv]);
                        g[i] = gt.g;
                        beta[i] = gt.beta;
                    }
                });
                break;
            }
        }
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error(std::string("rt pinned ") + pinned_op_name(op_) +
                               ": PinnedCpu is built only on a CPU stream (a GPU stream takes the Metal kernel)");
    }
    const char* name() const override { return "RtPinned"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const PinnedCpu*>(&other);
        return o && o->op_ == op_ && o->hv_ == hv_;
    }
    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>& in) override {
        if (op_ == PinnedOp::GdGates) return {in[0].shape(), in[0].shape()};
        return {in[0].shape()};
    }

private:
    PinnedOp op_;
    int hv_;
};

namespace pinned_detail {
namespace mx = mlx::core;

inline void need_bf16(const mx::array& a, PinnedOp op, const char* what) {
    if (a.dtype() != mx::bfloat16)
        throw std::invalid_argument(std::string("rt pinned ") + pinned_op_name(op) + ": " + what +
                                    " must be bfloat16, the only activation dtype the pinned graphs reproduce");
}
inline mx::array bits(const mx::array& a, const mx::Stream& s) {
    return mx::view(mx::contiguous(a, false, s), mx::uint16, s);
}
// The pinned, exact and fixed-point kernels are Metal source. Off Apple the GPU device is MLX's CUDA backend (packet
// PORT-2), where they do not exist: a GPU stream there is refused by name rather than handed Metal text.
inline bool on_gpu(const mx::Stream& s) {
#if defined(RT_METAL_TEXT)
    (void)s;  // the Metal text capture records the kernel call (rt_mlx_device.h)
    return true;
#elif defined(__APPLE__)
    return s.device == mx::Device::gpu;
#else
    if (s.device == mx::Device::gpu)
        throw std::invalid_argument("rt pinned/exact/fixed math: its GPU kernels are Metal only; not on this build's "
                                    "GPU (MLX CUDA, PORT-2). Use --math library there");
    return false;
#endif
}
inline std::tuple<int, int, int> launch(size_t n) {
    const int tg = n < 256 ? int(n) : 256;
    return {int(n), tg < 1 ? 1 : tg, 1};
}

// One elementwise op over x (and w of the same shape, broadcast to it).
inline mx::array elementwise(PinnedOp op, const mx::array& x, const std::optional<mx::array>& w,
                             const mx::Stream& s) {
    need_bf16(x, op, "x");
    std::vector<mx::array> in{bits(x, s)};
    if (w) {
        need_bf16(*w, op, "the second operand");
        in.push_back(bits(w->shape() == x.shape() ? *w : mx::broadcast_to(*w, x.shape(), s), s));
    }
    mx::array y = mx::array(0.0f);
    if (on_gpu(s)) {
        static const auto kernel1 = mx::fast::metal_kernel("rt_pinned_1", {"x"}, {"y"}, pinned_unary_metal_body(),
                                                           rtpm_metal_header());
        static const auto kernel2 = mx::fast::metal_kernel("rt_pinned_2", {"x", "w"}, {"y"}, pinned_binary_metal_body(),
                                                           rtpm_metal_header());
        const size_t n = x.size();
        const auto [gx, tx, one] = launch(n);
        y = (w ? kernel2 : kernel1)(in, {x.shape()}, {mx::uint16}, {gx, 1, one}, {tx, 1, 1},
                                    {{"OP", int(op)}, {"N", int(n)}}, std::nullopt, false, s)[0];
    } else {
        y = mx::array(x.shape(), mx::uint16, std::make_shared<PinnedCpu>(s, op, 0), std::move(in));
    }
    return mx::view(y, mx::bfloat16, s);
}
}  // namespace pinned_detail

inline mlx::core::array pinned_silu(const mlx::core::array& x, const mlx::core::Stream& s) {
    return pinned_detail::elementwise(PinnedOp::Silu, x, std::nullopt, s);
}
inline mlx::core::array pinned_swiglu(const mlx::core::array& gate, const mlx::core::array& up,
                                      const mlx::core::Stream& s) {
    return pinned_detail::elementwise(PinnedOp::Swiglu, gate, up, s);
}
inline mlx::core::array pinned_sig_mul(const mlx::core::array& x, const mlx::core::array& gate,
                                       const mlx::core::Stream& s) {
    return pinned_detail::elementwise(PinnedOp::SigMul, x, gate, s);
}

// a, b [..., Hv] bfloat16; dt_bias, a_log [Hv] float32. Returns {g float32, beta bfloat16}, both a's shape.
inline std::vector<mlx::core::array> pinned_gd_gates(const mlx::core::array& a, const mlx::core::array& b,
                                                     const mlx::core::array& dt_bias, const mlx::core::array& a_log,
                                                     const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    using namespace pinned_detail;
    need_bf16(a, PinnedOp::GdGates, "a");
    need_bf16(b, PinnedOp::GdGates, "b");
    const int hv = a.ndim() ? a.shape(-1) : 0;
    if (a.shape() != b.shape() || dt_bias.dtype() != mx::float32 || a_log.dtype() != mx::float32 ||
        dt_bias.ndim() != 1 || a_log.ndim() != 1 || dt_bias.shape(0) != hv || a_log.shape(0) != hv)
        throw std::invalid_argument("rt pinned gd_gates: need a and b of one shape [..., Hv] and float32 dt_bias, "
                                    "A_log of shape [Hv] (Hv=" + std::to_string(hv) + ")");
    std::vector<mx::array> in{bits(a, s), bits(b, s), mx::contiguous(dt_bias, false, s),
                              mx::contiguous(a_log, false, s)};
    std::vector<mx::array> out;
    if (on_gpu(s)) {
        static const auto kernel = mx::fast::metal_kernel("rt_pinned_gd_gates", {"a", "b", "dt_bias", "a_log"},
                                                          {"g", "beta"}, pinned_gates_metal_body(),
                                                          rtpm_metal_header());
        const size_t n = a.size();
        const auto [gx, tx, one] = launch(n);
        out = kernel(in, {a.shape(), a.shape()}, {mx::float32, mx::uint16}, {gx, 1, one}, {tx, 1, 1},
                     {{"N", int(n)}, {"HV", hv}}, std::nullopt, false, s);
    } else {
        out = mx::array::make_arrays({a.shape(), a.shape()}, {mx::float32, mx::uint16},
                                     std::make_shared<PinnedCpu>(s, PinnedOp::GdGates, hv), in);
    }
    return {out[0], mx::view(out[1], mx::bfloat16, s)};
}

}  // namespace rt
