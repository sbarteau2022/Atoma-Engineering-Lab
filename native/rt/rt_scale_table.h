// Provenance: written in this repository for packet K-10's condense test (ONE_MIND.md 8.4.7), 2026-12-16.
// The kernel body is MLX 0.32.5's affine_qmv_fast (mlx/backend/metal/kernels/quantized.h: qmv_fast_impl,
// load_vector, qdot) for group size 64 at 4 and 8 bits; its one change is where a group's scale and bias are read.
// Consumer: rt_mlx_model_executor.cpp, when settings.test_arm is RT_MLX_ARM_SCALE_TABLE or _SCALE_PORT.
//
// Condensed form: one table of at most 2,048 distinct scales and one of biases for the whole model, and for every
// group 22 bits: the scale's index, then the bias's, low bits first, group after group. The values that reach the
// arithmetic are the same bfloat16 numbers, and the arithmetic and its order are MLX's. The PORT arm runs this same
// kernel on the plain scales and biases, so the table's effect is read apart from the port's.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace rt {

class ScaleTable {
public:
    static constexpr size_t kMaxValues = 2048;

    // Collects the distinct bit patterns. Returns false when an 11-bit index cannot name them all.
    bool add(const mlx::core::array& scales, const mlx::core::array& biases) {
        return collect(scales, scales_) && collect(biases, biases_);
    }

    void finish() {
        scale_values.emplace(table(scales_));
        bias_values.emplace(table(biases_));
    }

    mlx::core::array pack(const mlx::core::array& scales, const mlx::core::array& biases) const {
        const size_t n = scales.size();
        std::vector<uint8_t> out((n * 22 + 7) / 8 + 4, 0);  // the kernel reads four bytes at a group's first
        const uint16_t* s = reinterpret_cast<const uint16_t*>(scales.data<mlx::core::bfloat16_t>());
        const uint16_t* b = reinterpret_cast<const uint16_t*>(biases.data<mlx::core::bfloat16_t>());
        for (size_t g = 0; g < n; ++g) {
            const uint32_t v = index(scales_, s[g]) | index(biases_, b[g]) << 11;
            const size_t bit = g * 22;
            uint32_t w;
            std::memcpy(&w, out.data() + bit / 8, 4);
            w |= v << (bit % 8);
            std::memcpy(out.data() + bit / 8, &w, 4);
        }
        return mlx::core::array(out.data(), {int(out.size())}, mlx::core::uint8);
    }

    size_t scale_count() const { return scales_.size(); }
    size_t bias_count() const { return biases_.size(); }
    std::optional<mlx::core::array> scale_values, bias_values;

private:
    static uint32_t index(const std::vector<uint16_t>& v, uint16_t x) {
        return uint32_t(std::lower_bound(v.begin(), v.end(), x) - v.begin());
    }
    static bool collect(const mlx::core::array& a, std::vector<uint16_t>& into) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(a.data<mlx::core::bfloat16_t>());
        std::vector<uint16_t> v(p, p + a.size());
        v.insert(v.end(), into.begin(), into.end());
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        into = std::move(v);
        return into.size() <= kMaxValues;
    }
    static mlx::core::array table(const std::vector<uint16_t>& v) {
        return mlx::core::array(reinterpret_cast<const mlx::core::bfloat16_t*>(v.data()), {int(v.size())},
                                mlx::core::bfloat16);
    }
    std::vector<uint16_t> scales_, biases_;
};

inline const char* rt_scale_table_body() {
    return R"METAL(
  constexpr int values_per_thread = BITS == 8 ? 8 : 16;
  constexpr int block_size = values_per_thread * 32;
  constexpr int lanes_per_group = 64 / values_per_thread;
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int row_bytes = COLS * BITS / 8;
  const int row_groups = COLS / 64;
  const int out_row = tid.y * 8 + simd_gid * 4;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
  uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
  const device T* xp = x + simd_lid * values_per_thread;
  thread float x_thread[values_per_thread];
  thread float result[4] = {0};

  for (int k = 0; k < COLS; k += block_size) {
    float sum = 0;
    if (BITS == 8) {
      for (int i = 0; i < values_per_thread; i++) {
        sum += xp[i];
        x_thread[i] = xp[i];
      }
    } else {
      for (int i = 0; i < values_per_thread; i += 4) {
        sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
        x_thread[i] = xp[i];
        x_thread[i + 1] = xp[i + 1] / 16.0f;
        x_thread[i + 2] = xp[i + 2] / 256.0f;
        x_thread[i + 3] = xp[i + 3] / 4096.0f;
      }
    }
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * row_bytes;
      const uint g = group + uint(row * row_groups);
      float s, b;
      if (TABLE) {
        const uint bit = g * 22;
        const device uint8_t* p = packed + bit / 8;
        const uint v = (uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16 | uint(p[3]) << 24) >> (bit % 8);
        s = scales[v & 2047];
        b = biases[(v >> 11) & 2047];
      } else {
        s = scales[g];
        b = biases[g];
      }
      float accum = 0;
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          accum += x_thread[i] * wl[i];
        }
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        for (int i = 0; i < values_per_thread / 4; i++) {
          accum += (x_thread[4 * i] * (wh[i] & 0x000f) + x_thread[4 * i + 1] * (wh[i] & 0x00f0) +
                    x_thread[4 * i + 2] * (wh[i] & 0x0f00) + x_thread[4 * i + 3] * (wh[i] & 0xf000));
        }
      }
      result[row] += s * accum + sum * b;
    }
    ws += block_size * BITS / 8;
    group += uint(block_size / 64);
    xp += block_size;
  }
  for (int row = 0; row < 4; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
)METAL";
}

// Whether this kernel has the matrix: MLX takes its fast kernel when cols is a multiple of 512.
inline bool rt_scale_table_takes(const mlx::core::array& scales, int group, int bits) {
    return group == 64 && (bits == 4 || bits == 8) && scales.shape(1) % 8 == 0 && scales.shape(0) % 8 == 0;
}

// x [1, 1, cols] bf16. With `packed`, scales and biases are the tables; without, the matrix's own.
inline mlx::core::array rt_scale_table_qmv(const mlx::core::array& x, const mlx::core::array& w,
                                           const mlx::core::array& scales, const mlx::core::array& biases,
                                           const std::optional<mlx::core::array>& packed, int rows, int bits,
                                           const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto plain = mx::fast::metal_kernel("rt_qmv_scale_port", {"w", "scales", "biases", "x"}, {"y"},
                                                     [] {
                                                         // no `packed` argument exists in this form
                                                         std::string b = rt_scale_table_body();
                                                         const size_t i = b.find("      if (TABLE) {"),
                                                                      j = b.find("      } else {\n        s = scales[g]");
                                                         return b.substr(0, i) + "      {" + b.substr(j + 14);
                                                     }());
    static const auto table = mx::fast::metal_kernel("rt_qmv_scale_table", {"w", "scales", "biases", "x", "packed"},
                                                     {"y"}, rt_scale_table_body());
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> args{
        {"T", mx::bfloat16}, {"BITS", bits}, {"COLS", x.shape(-1)}};
    std::vector<mx::array> in{w, scales, biases, x};
    if (packed) {
        in.push_back(*packed);
        args.emplace_back("TABLE", true);
    }
    return (packed ? table : plain)(in, {mx::Shape{1, 1, rows}}, {mx::bfloat16}, {32, rows / 4, 1}, {32, 2, 1}, args,
                                    std::nullopt, false, s)[0];
}

}  // namespace rt
