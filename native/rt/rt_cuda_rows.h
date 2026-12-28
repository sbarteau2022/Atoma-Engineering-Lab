// Provenance: written in this repository for packet ROWS-CUDA (ONE_MIND.md 3.7.22), 2026-12-28. No source counterpart.
//
// The NVIDIA kernels of a pass over several tokens. MLX multiplies a quantized matrix by R rows (R under 8) by reading
// the whole matrix R times, and takes 9 to 15 times as long from 8 rows on (evidence/kaggle/width-t4). Here a thread
// reads its weights once and holds its part of every row, so the matrix is read once a pass. Rows of a matrix that
// share one read of the weights is what llama.cpp ships for its own formats; what is asked for here beyond it is that
// a row's bits never depend on how many rows the pass has.
//
// Why they do not. ROWS only sets how often a statement runs, never what it adds: every product is an explicit fmaf or
// a product nothing is added to, so the compiler has nothing to contract; every sum has an order fixed by the matrix's
// width (V values in a thread, then the threads of a block in their order). A step of one token runs the same kernel
// with ROWS 1. The check on a card is bit equality (scripts/kaggle/rows_t4.py); on a machine without one,
// native/rt/tests/test_cuda_rows_emulated.cpp runs these texts thread by thread.
#pragma once

#include <string>
#include <vector>

namespace rt {

// Shared by the three bodies.
inline const char* cuda_rows_header() {
    return R"CUDA(
// Two bfloat16 of one 32-bit word, as floats: the low half is the first.
__device__ __forceinline__ float rt_bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float rt_bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
// Weight k of a packed word as 1 + weight / 2^BITS: its bits put into the mantissa of 1.0f, two integer operations
// (a Turing card converts an integer to a float at a quarter of the speed it multiplies and adds). The 1 is taken
// back in the group's bias, so no operation is spent on it, and at most one bit of the sum is.
template <int BITS>
__device__ __forceinline__ float rt_unit(uint32_t u, int k) {
  const int up = 23 - BITS - k * BITS;
  const uint32_t at = up >= 0 ? u << (up & 31) : u >> (-up & 31);
  return __uint_as_float((at & (((1u << BITS) - 1u) << (23 - BITS))) | 0x3f800000u);
}
// The sum over the 32 lanes of a warp in a fixed tree, the same bits in every lane.
__device__ __forceinline__ float rt_lanes_sum(float a) {
  a += __shfl_xor_sync(0xffffffffu, a, 1);
  a += __shfl_xor_sync(0xffffffffu, a, 2);
  a += __shfl_xor_sync(0xffffffffu, a, 4);
  a += __shfl_xor_sync(0xffffffffu, a, 8);
  a += __shfl_xor_sync(0xffffffffu, a, 16);
  return a;
}
)CUDA";
}

// y [ROWS, out] = x [ROWS, COLS] times the affine matrix w [out, COLS * BITS / 32], group 64, scales and biases
// [out, COLS / 64], all bfloat16 but w. A block has COLS / V threads and makes B outputs of every row: thread t holds
// values t * V .. t * V + V - 1 of each row for all B outputs, then the threads' parts are summed from shared memory:
// 4 * (COLS / V) * (B * ROWS | 1) bytes, which must stay under the 48 KiB a block may have. B changes no bit.
inline const char* cuda_qmv_rows_body() {
    return R"CUDA(
  constexpr int LANES = COLS / V;
  constexpr int WORDS = V * BITS / 32;
  constexpr int PER = 32 / BITS;
  constexpr int ROW_WORDS = COLS * BITS / 32;
  constexpr int PAIRS = B * ROWS;
  constexpr int STRIDE = PAIRS | 1;  // odd, so that neither the writes nor the reads of a warp share a bank
  __shared__ float part[LANES * STRIDE];
  const int t = threadIdx.x;
  const int first = blockIdx.x * B;
  const int out = scales_shape[0];

  float xr[ROWS][V];
  float xs[ROWS];
#pragma unroll
  for (int m = 0; m < ROWS; ++m) {
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x) + (m * COLS + t * V) / 2;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < V / 2; ++i) {
      const uint32_t u = xp[i];
      xr[m][2 * i] = rt_bf_lo(u);
      xr[m][2 * i + 1] = rt_bf_hi(u);
      s += xr[m][2 * i];
      s += xr[m][2 * i + 1];
    }
    xs[m] = s;
  }

  const uint32_t* wp = w + size_t(first) * ROW_WORDS + t * WORDS;
  for (int r = 0; r < B; ++r) {
    uint32_t q[WORDS];
    if constexpr (WORDS % 4 == 0) {
#pragma unroll
      for (int j = 0; j < WORDS / 4; ++j) {
        const uint4 v = reinterpret_cast<const uint4*>(wp)[j];
        q[4 * j] = v.x;
        q[4 * j + 1] = v.y;
        q[4 * j + 2] = v.z;
        q[4 * j + 3] = v.w;
      }
    } else {
#pragma unroll
      for (int j = 0; j < WORDS / 2; ++j) {
        const uint2 v = reinterpret_cast<const uint2*>(wp)[j];
        q[2 * j] = v.x;
        q[2 * j + 1] = v.y;
      }
    }
    float acc[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
      const float f = rt_unit<BITS>(q[i / PER], i % PER);
#pragma unroll
      for (int m = 0; m < ROWS; ++m) acc[m] = fmaf(xr[m][i], f, acc[m]);
    }
    const int g = (first + r) * (COLS / 64) + t * V / 64;
    const float s = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(scales)[g]) << 16) * float(1 << BITS);
    const float b = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(biases)[g]) << 16) - s;
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
      const float rest = b * xs[m];
      part[t * STRIDE + r * ROWS + m] = fmaf(s, acc[m], rest);
    }
    wp += ROW_WORDS;
  }
  __syncthreads();
  for (int p = t; p < PAIRS; p += LANES) {
    float sum = 0.0f;
    for (int l = 0; l < LANES; ++l) sum += part[l * STRIDE + p];
    y[size_t(p % ROWS) * out + first + p / ROWS] = T(sum);
  }
)CUDA";
}

// The gated-delta recurrence over T tokens of each of S sequences: a token's update starts from the state the token
// before it left. q, k [S, T, Hk, Dk], v [S, T, Hv, Dv] and beta [S, T, Hv] bfloat16, g [S, T, Hv] and state
// [S, Hv, Dv, Dk] float32; y [S, T, Hv, Dv] bfloat16, and the state after every token, each an array [S, Hv, Dv, Dk]
// of its own, so that keeping one of them keeps nothing of the others. A warp holds one row of the state for the whole
// launch, so T tokens read the state once.
inline const char* cuda_gdn_rows_body() {
    return R"CUDA(
  constexpr int N = Dk / 32;
  const int lane = threadIdx.x % 32;
  const int hv = blockIdx.y;
  const int dv = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int hk = hv / (Hv / Hk);
  const int seq = blockIdx.z;
  const size_t at = (size_t(seq * Hv + hv) * Dv + dv) * Dk + lane * N;
  RT_AFTER  // float* after[T], the arrays the states go to
  const float* from = state + at;
  float st[N];
#pragma unroll
  for (int i = 0; i < N; ++i) st[i] = from[i];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int row = seq * T + t;
    const uint32_t* kp = reinterpret_cast<const uint32_t*>(k) + (size_t(row * Hk + hk) * Dk + lane * N) / 2;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(q) + (size_t(row * Hk + hk) * Dk + lane * N) / 2;
    float kr[N];
    float qr[N];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      kr[2 * i] = rt_bf_lo(kp[i]);
      kr[2 * i + 1] = rt_bf_hi(kp[i]);
      qr[2 * i] = rt_bf_lo(qp[i]);
      qr[2 * i + 1] = rt_bf_hi(qp[i]);
    }
    const float gate = g[row * Hv + hv];
    float mem = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      st[i] = st[i] * gate;
      mem = fmaf(st[i], kr[i], mem);
    }
    mem = rt_lanes_sum(mem);
    const float gap = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(v)[size_t(row * Hv + hv) * Dv + dv]) << 16) - mem;
    const float move = gap * __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(beta)[row * Hv + hv]) << 16);
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      st[i] = fmaf(kr[i], move, st[i]);
      o = fmaf(st[i], qr[i], o);
    }
    o = rt_lanes_sum(o);
    if (lane == 0) y[size_t(row * Hv + hv) * Dv + dv] = OutT(o);
#pragma unroll
    for (int i = 0; i < N; ++i) after[t][at + i] = st[i];
  }
)CUDA";
}
// What the states of T tokens are called as a kernel's outputs, and the RT_AFTER of its header.
inline std::vector<std::string> cuda_gdn_rows_states(int tokens) {
    std::vector<std::string> names;
    for (int t = 0; t < tokens; ++t) names.push_back("after_" + std::to_string(t));
    return names;
}
inline std::string cuda_gdn_rows_header(int tokens) {
    std::string all;
    for (const std::string& name : cuda_gdn_rows_states(tokens)) all += (all.empty() ? "" : ", ") + name;
    return std::string(cuda_rows_header()) + "#define RT_AFTER float* const after[" + std::to_string(tokens) + "] = {" + all +
           "};\n";
}

// The depthwise convolution of T tokens: taps [C, K] and y [T, C], bfloat16. Token t reads the K rows of line [.., C]
// from t * STEP on: STEP 1 for the tokens of one sequence, whose windows overlap, K for a window each.
inline const char* cuda_conv_rows_body() {
    return R"CUDA(
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < C) {
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(line) + c;
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(taps) + size_t(c) * K;
    for (int t = 0; t < T; ++t) {
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < K; ++j)
        sum = fmaf(__uint_as_float(uint32_t(xp[size_t(t * STEP + j) * C]) << 16), __uint_as_float(uint32_t(tp[j]) << 16), sum);
      y[size_t(t) * C + c] = OutT(sum);
    }
  }
)CUDA";
}

}  // namespace rt
