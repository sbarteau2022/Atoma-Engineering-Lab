// Scratch diagnostic for MC-T-S1b step 1 (not a repository test): why the Metal build misses the digests.
// Compares the Metal result with the C++ twin on the digest sweep, sorts the differing inputs by whether the input or
// the expected output is subnormal, then runs the same C++ twin with the CPU's flush-to-zero mode on (FPCR.FZ) and
// compares again. "equal" treats the two zeros as different and every bit counts.
#include "rt_pmath_mlx.h"
#include "tests/pmath_digest.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
namespace mx = mlx::core; using namespace rt;
static void fz(bool on) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); v = on ? v | (1ull << 24) : v & ~(1ull << 24); __asm__ volatile("msr fpcr, %0\nisb" :: "r"(v)); }
static const char* body = R"METAL(
  const uint i = thread_position_in_grid.x; if (i >= N) return; const float v = RTPM_F(x[i]); float r = 0.0f;
  if (FN == 0) r = rtpm_exp(v); else if (FN == 1) r = rtpm_log(v); else if (FN == 2) r = rtpm_log1p(v);
  else if (FN == 3) r = rtpm_recip(v); else if (FN == 4) r = rtpm_rsqrt(v); else if (FN == 5) r = rtpm_sigmoid(v);
  else if (FN == 6) r = rtpm_silu(v); else r = rtpm_softplus(v);
  y[i] = as_type<uint>(r);
)METAL";
__attribute__((noinline)) static float twin(int fn, float v) {
    switch (fn) { case 0: return rtpm_exp(v); case 1: return rtpm_log(v); case 2: return rtpm_log1p(v); case 3: return rtpm_recip(v);
        case 4: return rtpm_rsqrt(v); case 5: return rtpm_sigmoid(v); case 6: return rtpm_silu(v); default: return rtpm_softplus(v); } }
static bool sub(uint32_t b) { return (b & 0x7f800000u) == 0 && (b & 0x007fffffu) != 0; }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float flt(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
int main() {
    const char* names[8] = {"exp", "log", "log1p", "recip", "rsqrt", "sigmoid", "silu", "softplus"};
    const std::vector<uint32_t> in = pmath_sweep(); const int n = int(in.size()); const mx::array x(in.begin(), {n}, mx::uint32);
    auto k = mx::fast::metal_kernel("cause", {"x"}, {"y"}, body, rtpm_metal_header());
    printf("inputs %d\n%-9s %8s %10s %11s %8s | %s\n", n, "function", "differ", "sub input", "sub output", "neither", "differ from the C++ twin run with flush-to-zero");
    for (int fn = 0; fn < 8; ++fn) {
        mx::array y = k({x}, {mx::Shape{n}}, {mx::uint32}, {n, 1, 1}, {256, 1, 1}, {{"FN", fn}, {"N", n}}, std::nullopt, false, mx::default_stream(mx::Device::gpu))[0];
        mx::eval(y); const uint32_t* g = y.data<uint32_t>(); int d = 0, si = 0, so = 0, no = 0, df = 0; uint32_t ex[3]; int ne = 0, fx[3], nf = 0;
        for (int i = 0; i < n; ++i) {
            const uint32_t w = bits(twin(fn, flt(in[i]))); fz(true); volatile float v = flt(in[i]); const uint32_t f = bits(twin(fn, v)); fz(false);
            if (g[i] != w) { ++d; if (sub(in[i])) ++si; else if (sub(w)) ++so; else { ++no; if (ne < 3) ex[ne++] = i; } }
            if (g[i] != f) { ++df; if (nf < 3) fx[nf++] = i; } }
        printf("%-9s %8d %10d %11d %8d | %d\n", names[fn], d, si, so, no, df);
        for (int j = 0; j < ne; ++j) { int i = ex[j]; printf("    neither: in %08x (%g) metal %08x twin %08x\n", in[i], flt(in[i]), g[i], bits(twin(fn, flt(in[i])))); }
        for (int j = 0; j < nf; ++j) { int i = fx[j]; fz(true); volatile float v = flt(in[i]); uint32_t f = bits(twin(fn, v)); fz(false); printf("    vs flushed: in %08x metal %08x flushed twin %08x\n", in[i], g[i], f); }
    }
}
