// M1 row-sharing quantized matmul. See rt_qmv_rows.h.
//
// Kernel body = MLX kernels/quantized.h qmv_fast_impl for bits = 4, group_size = 64 (packs_per_thread 2,
// 2 simdgroups x 4 results, block 512) with load_vector / qdot written out for bits = 4, except that one
// threadgroup carries MR rows: the weight/scale/bias loads of a K-block are done once and each of the MR rows runs
// its own load_vector + qdot against them. Per-row arithmetic and its order are unchanged, so each row equals the
// M = 1 result.
#include "rt_qmv_rows.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

namespace rt {
namespace {

// The text between @REP{ and }@ is replicated MR times with @@ replaced by the row slot (straight-line code, no
// dynamically indexed register arrays).
const char* kQmvRows = R"METAL(
  constexpr int vpt = 16;
  constexpr int block_size = 512;
  typedef float U;

  const int K = int(dims[0]);
  const int N = int(dims[1]);
  const int M = int(dims[2]);
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;

  const int in_w = K / 2;
  const int in_g = K / 64;
  const int out_row = int(tid.y) * 8 + int(simd_gid) * 4;
  const int rbase = int(tid.z) * MR;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_w + simd_lid * 8;
  const device T* sc = scales + out_row * in_g + simd_lid / 4;
  const device T* bi = biases + out_row * in_g + simd_lid / 4;

  @REP{
  const int row@@ = rbase + @@;
  thread U res@@[4] = {0, 0, 0, 0};
  const device T* xr@@ = x + min(row@@, M - 1) * K + simd_lid * vpt;
  }@

  for (int k = 0; k < K; k += block_size) {
    ushort wv[4][4];
    U s[4];
    U b[4];
    for (int r = 0; r < 4; r++) {
      const device uint16_t* wl = (const device uint16_t*)(ws + r * in_w);
      for (int i = 0; i < 4; i++) {
        wv[r][i] = wl[i];
      }
      s[r] = sc[r * in_g];
      b[r] = bi[r * in_g];
    }
    @REP{
    if (row@@ < M) {
      const device T* xp = xr@@ + k;
      thread U x_thread[vpt];
      U sum = 0;
      for (int i = 0; i < vpt; i += 4) {
        sum += U(xp[i]) + U(xp[i + 1]) + U(xp[i + 2]) + U(xp[i + 3]);
        x_thread[i] = xp[i];
        x_thread[i + 1] = xp[i + 1] / 16.0f;
        x_thread[i + 2] = xp[i + 2] / 256.0f;
        x_thread[i + 3] = xp[i + 3] / 4096.0f;
      }
      for (int r = 0; r < 4; r++) {
        U accum = 0;
        for (int i = 0; i < (vpt / 4); i++) {
          accum +=
              (x_thread[4 * i] * (wv[r][i] & 0x000f) +
               x_thread[4 * i + 1] * (wv[r][i] & 0x00f0) +
               x_thread[4 * i + 2] * (wv[r][i] & 0x0f00) +
               x_thread[4 * i + 3] * (wv[r][i] & 0xf000));
        }
        res@@[r] += s[r] * accum + sum * b[r];
      }
    }
    }@
    ws += 256;
    sc += 8;
    bi += 8;
  }

  @REP{
  for (int r = 0; r < 4; r++) {
    U v = simd_sum(res@@[r]);
    if (simd_lid == 0 && row@@ < M) {
      y[row@@ * N + out_row + r] = static_cast<T>(v);
    }
  }
  }@
)METAL";

std::string expand_rep(const std::string& src, int n) {
    std::string out;
    size_t pos = 0;
    for (;;) {
        const size_t a = src.find("@REP{", pos);
        if (a == std::string::npos) { out += src.substr(pos); break; }
        const size_t b = src.find("}@", a);
        out += src.substr(pos, a - pos);
        const std::string body = src.substr(a + 5, b - a - 5);
        for (int r = 0; r < n; ++r) {
            std::string c = body;
            for (size_t f; (f = c.find("@@")) != std::string::npos;) c.replace(f, 2, std::to_string(r));
            out += c;
        }
        pos = b + 2;
    }
    return out;
}

const mx::fast::CustomKernelFunction& kernel(int mr) {
    static std::map<int, mx::fast::CustomKernelFunction> cache;
    auto it = cache.find(mr);
    if (it == cache.end())
        it = cache.emplace(mr, mx::fast::metal_kernel("rt_qmv_rows_mr" + std::to_string(mr),
                                                      {"x", "w", "scales", "biases", "dims"}, {"y"},
                                                      expand_rep(kQmvRows, mr)))
                 .first;
    return it->second;
}

}  // namespace

mx::array qmv_rows(const mx::array& x, const mx::array& w, const mx::array& scales, const mx::array& biases,
                   mx::StreamOrDevice s) {
    if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2 || biases.shape() != scales.shape())
        throw std::invalid_argument("qmv_rows: x [M,K], w [N,K/8], scales/biases [N,K/64]");
    const int M = x.shape(0), K = x.shape(1), N = w.shape(0);
    if (M < 1 || M > 32 || K % 512 != 0 || N % 8 != 0 || w.shape(1) != K / 8 || scales.shape(0) != N ||
        scales.shape(1) != K / 64)
        throw std::invalid_argument("qmv_rows: need 1 <= M <= 32, K % 512 == 0, N % 8 == 0");
    if (x.dtype() != mx::bfloat16 || scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16 ||
        w.dtype() != mx::uint32)
        throw std::invalid_argument("qmv_rows: bf16 x/scales/biases and uint32 weights required");
    int cap = 4;
    if (const char* e = std::getenv("RT_QMV_MR")) cap = std::max(1, std::min(32, std::atoi(e)));
    int mr = 1;
    while (mr < std::min(M, cap)) mr *= 2;
    const int tiles = (M + mr - 1) / mr;
    const int32_t dims_v[3] = {K, N, M};
    mx::array dims(dims_v, mx::Shape{3}, mx::int32);
    return kernel(mr)({mx::contiguous(x, false, s), w, scales, biases, dims}, {mx::Shape{M, N}}, {mx::bfloat16},
                    {64, N / 8, tiles}, {64, 1, 1}, {{"T", mx::bfloat16}, {"MR", mr}}, std::nullopt, false, s)[0];
}

}  // namespace rt
