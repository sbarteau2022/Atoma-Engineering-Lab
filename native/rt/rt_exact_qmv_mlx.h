// Provenance: written in Atoma-Engineering-Lab for packet T-S1d (ONE_MIND.md 3.4.5.4, design E1). No source
// counterpart. PROPOSED.
//
// The exact quantized matrix-vector product (rt_exact_qmv.h) as one MLX op, for the executor's RT_MATH_EXACT. On a
// GPU stream two Metal kernels whose functions are rt_exact_qmv's text: a prep kernel (one threadgroup a vector:
// the vector's largest exponent by a max reduction, which is exact, then the windowed integers and each group's
// integer sum of x) and the product kernel (one thread a (row, group) pair: the group's integer dot product and its
// one rounded value, then the row's groups added in the fixed pairwise tree in threadgroup memory, one barrier a
// level). The same text runs on CUDA through rt_mlx_kernel.h. On a CPU stream the primitive ExactQmvCpu runs the C++ twin. Neither is fused by mx::compile.
//
// A vector's result is a function of that vector and the matrix alone: no sum depends on how many vectors a launch
// takes, how a threadgroup is shaped, or the order of the integer adds. So a row computed alone, in a batch or in a
// prompt pass of many tokens has one set of bits, on every device.
#pragma once

#include "rt_exact_qmv.h"
#include "rt_pmath_mlx.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

inline const char* exact_prep_metal_body() {
    return R"METAL(
  const uint v = threadgroup_position_in_grid.y;
  const uint t = thread_position_in_threadgroup.x;
  const auto xv = x + v * uint(K);
  threadgroup int red_e[256];
  threadgroup int red_n[256];
  int e = 0;
  int nf = 0;
  for (uint i = t; i < uint(K); i += 256) {
    const int eb = rtex_x_exp(xv[i]);
    if (eb == 255) nf = 1;
    else if (eb > e) e = eb;
  }
  red_e[t] = e;
  red_n[t] = nf;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) {
      red_e[t] = max(red_e[t], red_e[t + s]);
      red_n[t] = red_n[t] | red_n[t + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int emax = red_e[0];
  for (uint i = t; i < uint(K); i += 256) xp[v * uint(K) + i] = rtex_x_pack(xv[i], emax);
  for (uint g = t; g < uint(G); g += 256) {
    rtex_i64 s = 0;
    for (int j = 0; j < 64; ++j) s += rtex_term(1, rtex_x_pack(xv[g * 64 + uint(j)], emax));
    xs[v * uint(G) + g] = s;
  }
  if (t == 0) {
    info[2 * v] = emax;
    info[2 * v + 1] = red_n[0];
  }
)METAL";
}

inline const char* exact_qmv_metal_body() {
    return R"METAL(
  constexpr int WPG = 64 * BITS / 32;
  constexpr int WPR = K * BITS / 32;
  const uint tid = thread_position_in_threadgroup.x;
  const uint r = tid / uint(G);
  const uint g = tid % uint(G);
  const uint row = threadgroup_position_in_grid.x * uint(R) + r;
  const uint m0 = threadgroup_position_in_grid.y * uint(VB);
  const uint M = uint(info_shape[0]);
  threadgroup float acc[VB * R * G];
  const bool live = row < uint(OUT);
  rtpm_u32 wq[16];
  for (int j = 0; j < 16; ++j) wq[j] = 0u;
  rtpm_u16 sc = 0;
  rtpm_u16 bi = 0;
  if (live) {
    for (int j = 0; j < WPG; ++j) wq[j] = w[row * uint(WPR) + g * uint(WPG) + uint(j)];
    sc = scales[row * uint(G) + g];
    bi = biases[row * uint(G) + g];
  }
  for (int mm = 0; mm < VB; ++mm) {
    const uint m = m0 + uint(mm);
    float val = 0.0f;
    if (live && m < M) {
      if (info[2 * m + 1] != 0) {
        val = RTPM_NAN;
      } else {
        const device rtex_i32* xg = xp + m * uint(K) + g * 64; /* xp: m * K >= 64 int32, never under 8 elements */
        const rtex_i64 s = BITS == 8 ? rtex_dot8(wq, xg) : rtex_dot4(wq, xg);
        val = rtex_group(s, xs[m * uint(G) + g], sc, bi, info[2 * m] - RTEX_W - 134);
      }
    }
    acc[(uint(mm) * uint(R) + r) * uint(G) + g] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 1; stride < uint(G); stride *= 2) {
    if ((g % (2 * stride)) == 0 && g + stride < uint(G)) {
      for (int mm = 0; mm < VB; ++mm) {
        const uint i = (uint(mm) * uint(R) + r) * uint(G) + g;
        acc[i] = rtpm_ftz(acc[i] + acc[i + stride]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (g == 0 && live) {
    for (int mm = 0; mm < VB; ++mm) {
      const uint m = m0 + uint(mm);
      if (m < M) y[m * uint(OUT) + row] = rtpm_bf16(acc[(uint(mm) * uint(R) + r) * uint(G)]);
    }
  }
)METAL";
}

// The CPU node: x [m, k] and the matrix's scales and biases as uint16 bfloat16 bits, w packed uint32; y [m, out]
// uint16.
class ExactQmvCpu : public mlx::core::Primitive {
public:
    ExactQmvCpu(mlx::core::Stream s, int bits) : mlx::core::Primitive(s), bits_(bits) {}

    void eval_cpu(const std::vector<mlx::core::array>& in, std::vector<mlx::core::array>& out) override {
        namespace mx = mlx::core;
        for (const mx::array& a : in)
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("rt exact qmv: an input is not row-contiguous (the builder makes it so)");
        mx::array& y = out[0];
        y.set_data(mx::allocator::malloc(y.nbytes()));
        auto& enc = mx::cpu::get_command_encoder(stream());
        for (const mx::array& a : in) enc.set_input_array(a);
        enc.set_output_array(y);
        const rtpm_u16* x = in[0].data<rtpm_u16>();
        const rtpm_u32* w = in[1].data<rtpm_u32>();
        const rtpm_u16* sc = in[2].data<rtpm_u16>();
        const rtpm_u16* bi = in[3].data<rtpm_u16>();
        rtpm_u16* yp = y.data<rtpm_u16>();
        const int m = in[0].shape(0), k = in[0].shape(1), n = in[1].shape(0), bits = bits_;
        enc.dispatch([x, w, sc, bi, yp, m, k, n, bits] { exact_qmv_cpu(x, w, sc, bi, yp, m, k, n, bits); });
    }
    void eval_gpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::logic_error("rt exact qmv: ExactQmvCpu is built only on a CPU stream (a GPU stream takes the Metal "
                               "kernels)");
    }
    const char* name() const override { return "RtExactQmv"; }
    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto* o = dynamic_cast<const ExactQmvCpu*>(&other);
        return o && o->bits_ == bits_;
    }
    std::vector<mlx::core::Shape> output_shapes(const std::vector<mlx::core::array>& in) override {
        return {{in[0].shape(0), in[1].shape(0)}};
    }

private:
    int bits_;
};

// The matrix's refusal for this op, or empty.
inline std::string exact_qmv_takes(const mlx::core::array& w, const mlx::core::array& scales,
                                   const mlx::core::array& biases, int group, int bits) {
    namespace mx = mlx::core;
    if (w.ndim() != 2 || scales.ndim() != 2 || biases.shape() != scales.shape())
        return "w, scales and biases are not matrices of matching shapes";
    if (w.dtype() != mx::uint32) return "packed weights are not uint32";
    if (scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16)
        return "scales and biases are not bfloat16 (the exact kernel reads them as bfloat16 bits)";
    const long long k = static_cast<long long>(scales.shape(1)) * 64;
    return exact_qmv_refusal(k, w.shape(0), bits, group, w.shape(1), scales.shape(0), scales.shape(1));
}

// x [..., k] bfloat16 times the affine matrix [out, k]: [..., out] bfloat16, each vector of x on its own.
inline mlx::core::array exact_qmv(const mlx::core::array& x, const mlx::core::array& w,
                                  const mlx::core::array& scales, const mlx::core::array& biases, int group, int bits,
                                  const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (const std::string why = exact_qmv_takes(w, scales, biases, group, bits); !why.empty())
        throw std::invalid_argument("rt exact qmv: " + why);
    if (x.dtype() != mx::bfloat16)
        throw std::invalid_argument("rt exact qmv: x must be bfloat16, the activation dtype the contract covers");
    const int k = scales.shape(1) * 64, out = w.shape(0);
    if (x.ndim() < 1 || x.shape(-1) != k)
        throw std::invalid_argument("rt exact qmv: x's last dimension " +
                                    std::to_string(x.ndim() ? x.shape(-1) : 0) + " is not the matrix width " +
                                    std::to_string(k));
    const int m = int(x.size() / size_t(k));
    mx::Shape out_shape = x.shape();
    out_shape.back() = out;
    if (m == 0) return mx::zeros(out_shape, mx::bfloat16, s);
    mx::array xb = pinned_detail::bits(mx::reshape(x, {m, k}, s), s);
    mx::array wc = mx::contiguous(w, false, s);
    mx::array sb = pinned_detail::bits(scales, s);
    mx::array bb = pinned_detail::bits(biases, s);
    mx::array y = mx::array(0.0f);
    if (pinned_detail::on_gpu(s)) {
        static const std::string header = std::string(rtpm_metal_header()) + rtex_metal_header();
        static const std::string cuda_header = std::string(rtpm_cuda_header()) + rtex_cuda_header();
        static const auto prep = rt::gpu_kernel("rt_exact_prep", {"x"}, {"xp", "xs", "info"},
                                                exact_prep_metal_body(), header, cuda_header);
        static const auto qmv = rt::gpu_kernel("rt_exact_qmv", {"w", "scales", "biases", "xp", "xs", "info"},
                                               {"y"}, exact_qmv_metal_body(), header, cuda_header);
        const int g = k / 64;
        auto p = prep({xb}, {mx::Shape{m, k}, mx::Shape{m, g}, mx::Shape{m, 2}}, {mx::int32, mx::int64, mx::int32},
                      {256, m, 1}, {256, 1, 1}, {{"K", k}, {"G", g}}, std::nullopt, false, s);
        const int r = std::max(1, 256 / g), vb = std::min(m, 8);
        const int tg = r * g, nx = (out + r - 1) / r, ny = (m + vb - 1) / vb;
        y = qmv({wc, sb, bb, p[0], p[1], p[2]}, {mx::Shape{m, out}}, {mx::uint16}, {tg * nx, ny, 1}, {tg, 1, 1},
                {{"BITS", bits}, {"K", k}, {"G", g}, {"R", r}, {"VB", vb}, {"OUT", out}}, std::nullopt,
                false, s)[0];
    } else {
        y = mx::array(mx::Shape{m, out}, mx::uint16, std::make_shared<ExactQmvCpu>(s, bits), {xb, wc, sb, bb});
    }
    return mx::reshape(mx::view(y, mx::bfloat16, s), out_shape, s);
}

}  // namespace rt
