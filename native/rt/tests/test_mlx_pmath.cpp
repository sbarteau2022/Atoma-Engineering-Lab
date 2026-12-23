// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart.
// PROPOSED.
//
// The pinned ops of rt_pmath_mlx.h on MLX's default device against the C++ twin (rt_pmath.h compiled here), bit
// for bit, over every bfloat16 input; and how far they are from MLX's library ops, measured and bounded. On the
// Linux CPU library the device is the CPU (the primitive PinnedCpu); on the M1 it is the GPU (the Metal kernels),
// and there the Metal build of every function is also checked against pmath_digests.txt (packet MC-T-S1b step 1).
#include "rt_pmath_mlx.h"
#include "tests/pmath_digest.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;

mx::Stream stream() { return mx::default_stream(mx::default_device()); }
#if defined(RT_METAL_TEXT)
bool on_gpu() { return true; }  // the Metal text capture (rt_mlx_device.h)
#else
bool on_gpu() { return mx::default_device() == mx::Device::gpu; }
#endif

mx::array bf16_of(const std::vector<uint16_t>& bits, const mx::Shape& shape) {
    return mx::view(mx::array(bits.begin(), shape, mx::uint16), mx::bfloat16);
}
std::vector<uint16_t> bits_of(const mx::array& a) {
    mx::array u = mx::contiguous(mx::view(a, mx::uint16));
    mx::eval(u);
    const uint16_t* p = u.data<uint16_t>();
    return std::vector<uint16_t>(p, p + u.size());
}
std::vector<float> floats_of(const mx::array& a) {
    mx::array f = mx::contiguous(a);
    mx::eval(f);
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

// Every bfloat16 pattern once, as [4096, 16].
std::vector<uint16_t> all_bf16() {
    std::vector<uint16_t> v(65536);
    for (uint32_t i = 0; i < 65536; ++i) v[i] = uint16_t(i);
    return v;
}
// A second operand: the patterns in another order (40503 is odd, so i -> 40503 i mod 2^16 is a permutation).
std::vector<uint16_t> shuffled_bf16() {
    std::vector<uint16_t> v(65536);
    for (uint32_t i = 0; i < 65536; ++i) v[i] = uint16_t(i * 40503u);
    return v;
}
const mx::Shape kShape{4096, 16};
// dt_bias and A_log of 16 heads: ordinary values, and the extremes a checkpoint can hold.
const std::vector<float> kDtBias = {0.0f, 1.0f, -1.0f, 4.5f, -7.25f, 0.03125f, 20.0f, -20.0f,
                                    1e-3f, -1e-3f, 88.0f, -88.0f, 3.0f, -0.5f, 0.75f, 12.0f};
const std::vector<float> kALog = {0.0f, 1.0f, -1.0f, 2.5f, -6.0f, 0.5f, 4.0f, -12.0f,
                                  3.25f, -0.25f, 5.5f, -30.0f, 1.5f, -2.0f, 0.125f, 6.0f};

bool same_bits(float x, float y) {
    if (std::isnan(x) && std::isnan(y)) return true;
    return rtpm_bits(x) == rtpm_bits(y);
}
bool bf16_nan(uint16_t b) { return (b & 0x7f80u) == 0x7f80u && (b & 0x007fu) != 0; }
// Distance in bfloat16 steps between two finite values (signed-magnitude order); 0 for two NaNs.
int bf16_steps(uint16_t a, uint16_t b) {
    if (bf16_nan(a) && bf16_nan(b)) return 0;
    if (bf16_nan(a) || bf16_nan(b)) return 1 << 20;
    auto ord = [](uint16_t x) { return (x & 0x8000u) ? -int(x & 0x7fffu) : int(x); };
    return std::abs(ord(a) - ord(b));
}

RT_TEST(the_device_ops_are_the_cpp_twin_bit_for_bit) {
    const mx::Stream s = stream();
    std::fprintf(stderr, "  device: %s\n", on_gpu() ? "gpu (the Metal or CUDA kernels)" : "cpu (the PinnedCpu primitive)");
    const std::vector<uint16_t> x = all_bf16(), w = shuffled_bf16();
    const mx::array ax = bf16_of(x, kShape), aw = bf16_of(w, kShape);

    const std::vector<uint16_t> silu = bits_of(rt::pinned_silu(ax, s));
    const std::vector<uint16_t> swiglu = bits_of(rt::pinned_swiglu(ax, aw, s));
    const std::vector<uint16_t> sig_mul = bits_of(rt::pinned_sig_mul(ax, aw, s));
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        bad += silu[i] != rtpm_silu_bf16(x[i]);
        bad += swiglu[i] != rtpm_swiglu_bf16(x[i], w[i]);
        bad += sig_mul[i] != rtpm_sig_mul_bf16(x[i], w[i]);
    }
    CHECK(silu.size() == 65536 && swiglu.size() == 65536 && sig_mul.size() == 65536);
    CHECK(bad == 0);

    const mx::array dt(kDtBias.begin(), {16}, mx::float32), al(kALog.begin(), {16}, mx::float32);
    const std::vector<mx::array> gb = rt::pinned_gd_gates(ax, aw, dt, al, s);
    CHECK(gb[0].dtype() == mx::float32 && gb[1].dtype() == mx::bfloat16 && gb[0].shape() == kShape);
    const std::vector<float> g = floats_of(gb[0]);
    const std::vector<uint16_t> beta = bits_of(gb[1]);
    size_t bad_g = 0, bad_beta = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const rtpm_gate want = rtpm_gd_gate(x[i], w[i], kDtBias[i % 16], kALog[i % 16]);
        bad_g += !same_bits(g[i], want.g);
        bad_beta += beta[i] != want.beta;
    }
    CHECK(bad_g == 0);
    CHECK(bad_beta == 0);
    if (bad || bad_g || bad_beta)
        std::fprintf(stderr, "  differ from the twin: elementwise %zu, g %zu, beta %zu\n", bad, bad_g, bad_beta);
}

// A strided input (a slice of a stacked projection, as the fused step passes) gives the bits of a packed one.
RT_TEST(a_strided_input_is_read_as_its_values) {
    const mx::Stream s = stream();
    const mx::array ax = bf16_of(all_bf16(), {4096, 16});
    const mx::array wide = mx::concatenate({ax, ax}, 1);         // [4096, 32]
    const mx::array part = mx::slice(wide, {0, 16}, {4096, 32});  // strided view of ax
    CHECK(bits_of(rt::pinned_silu(part, s)) == bits_of(rt::pinned_silu(ax, s)));
    // and a [.., 1] gate broadcast against x, as the shared expert's gate is
    const mx::array gate = mx::slice(ax, {0, 0}, {4096, 1});
    const std::vector<uint16_t> y = bits_of(rt::pinned_sig_mul(ax, gate, s));
    const std::vector<uint16_t> xb = all_bf16();
    size_t bad = 0;
    for (size_t i = 0; i < y.size(); ++i) bad += y[i] != rtpm_sig_mul_bf16(xb[i], xb[(i / 16) * 16]);
    CHECK(bad == 0);
}

// The graph each op stands for, in double precision with the bfloat16 roundings where MLX's graph has them: the
// value a correctly rounded library would give. bf16 of a double rounds to float first; that double rounding can
// move a value that sits within 2^-25 of a bfloat16 midpoint, which a measure of whole steps does not see.
uint16_t bf16_of_double(double d) { return rtpm_bf16(float(d)); }
double sig_d(double v) { return v >= 0 ? 1.0 / (1.0 + std::exp(-v)) : std::exp(v) / (1.0 + std::exp(v)); }
double f_of(uint16_t b) { return double(rtpm_bf16_f(b)); }
uint16_t exact_silu(uint16_t x) { return bf16_of_double(f_of(x) * f_of(bf16_of_double(sig_d(f_of(x))))); }
uint16_t exact_swiglu(uint16_t x, uint16_t w) { return bf16_of_double(f_of(exact_silu(x)) * f_of(w)); }
uint16_t exact_sig_mul(uint16_t x, uint16_t w) {
    return bf16_of_double(f_of(x) * f_of(bf16_of_double(sig_d(f_of(w)))));
}

// Each pinned op and MLX's own against the exact graph: how many results differ from it and by how many
// bfloat16 steps at most (g: relative error). The pinned bound is asserted; the library's distance is reported,
// it is MLX's to own. Written from this run (ONE_MIND.md 3.4.5.3).
RT_TEST(the_pinned_ops_are_the_exact_graph_within_a_step) {
    const mx::Stream s = stream();
    const std::vector<uint16_t> x = all_bf16(), w = shuffled_bf16();
    const mx::array ax = bf16_of(x, kShape), aw = bf16_of(w, kShape);
    struct Row {
        const char* name;
        std::vector<uint16_t> pinned, library, exact;
    };
    std::vector<uint16_t> es(65536), eg(65536), em(65536);
    for (size_t i = 0; i < 65536; ++i) {
        es[i] = exact_silu(x[i]);
        eg[i] = exact_swiglu(x[i], w[i]);
        em[i] = exact_sig_mul(x[i], w[i]);
    }
    const Row rows[] = {
        {"silu", bits_of(rt::pinned_silu(ax, s)), bits_of(mx::multiply(ax, mx::sigmoid(ax))), es},
        {"swiglu", bits_of(rt::pinned_swiglu(ax, aw, s)), bits_of(mx::multiply(mx::multiply(ax, mx::sigmoid(ax)), aw)),
         eg},
        {"sig_mul", bits_of(rt::pinned_sig_mul(ax, aw, s)), bits_of(mx::multiply(ax, mx::sigmoid(aw))), em}};
    for (const Row& r : rows) {
        int worst_p = 0, worst_l = 0;
        size_t off_p = 0, off_l = 0;
        for (size_t i = 0; i < r.exact.size(); ++i) {
            const int dp = bf16_steps(r.pinned[i], r.exact[i]), dl = bf16_steps(r.library[i], r.exact[i]);
            if (dp > 1 && std::getenv("RT_PMATH_SHOW"))
                std::fprintf(stderr, "    %s x=%04x w=%04x pinned=%04x exact=%04x\n", r.name, unsigned(x[i]),
                             unsigned(w[i]), unsigned(r.pinned[i]), unsigned(r.exact[i]));
            worst_p = std::max(worst_p, dp);
            worst_l = std::max(worst_l, dl);
            off_p += dp != 0;
            off_l += dl != 0;
        }
        std::fprintf(stderr, "  %s vs the exact graph: pinned %zu of 65536 off (worst %d steps), library %zu off "
                             "(worst %d)\n", r.name, off_p, worst_p, off_l, worst_l);
        CHECK(worst_p <= 1);
    }

    const mx::array dt(kDtBias.begin(), {16}, mx::float32), al(kALog.begin(), {16}, mx::float32);
    const std::vector<mx::array> gb = rt::pinned_gd_gates(ax, aw, dt, al, s);
    const mx::array sp = mx::logaddexp(mx::add(mx::astype(ax, mx::float32), dt), mx::array(0.0f));
    const mx::array lib_g = mx::exp(mx::negative(mx::multiply(mx::exp(al), sp)));
    const std::vector<float> pg = floats_of(gb[0]), lg = floats_of(lib_g);
    const std::vector<uint16_t> pb = bits_of(gb[1]), lb = bits_of(mx::sigmoid(aw));
    double worst_p = 0, worst_l = 0;
    int beta_p = 0, beta_l = 0;
    size_t nan = 0;
    for (size_t i = 0; i < pg.size(); ++i) {
        // g's float32 steps: a + dt_bias is one float32 rounding, the rest is exact here
        const double t = double(float(f_of(x[i]) + double(kDtBias[i % 16])));
        const double spx = t > 0 ? t + std::log1p(std::exp(-t)) : std::log1p(std::exp(t));
        const double ex = std::exp(-(std::exp(double(kALog[i % 16])) * spx));
        if (std::isnan(f_of(x[i]))) {
            CHECK(std::isnan(pg[i]));
            ++nan;
        } else if (ex >= 0x1p-126) {
            worst_p = std::max(worst_p, std::fabs(double(pg[i]) - ex) / ex);
            worst_l = std::max(worst_l, std::fabs(double(lg[i]) - ex) / ex);
        } else {
            CHECK(std::fabs(double(pg[i]) - ex) <= 0x1p-126);
        }
        const uint16_t eb = bf16_of_double(sig_d(f_of(w[i])));
        beta_p = std::max(beta_p, bf16_steps(pb[i], eb));
        beta_l = std::max(beta_l, bf16_steps(lb[i], eb));
    }
    std::fprintf(stderr, "  gd gates vs the exact graph: g worst relative pinned %.3g, library %.3g (%zu NaN inputs); "
                         "beta worst pinned %d steps, library %d\n", worst_p, worst_l, nan, beta_p, beta_l);
    CHECK(beta_p <= 1);
    CHECK(worst_p <= 1e-4);
}

// Packet MC-T-S1b step 1: each function's Metal build gives the digest of pmath_digests.txt. Needs a GPU.
const char* digest_body() {
    return R"METAL(
  const uint i = thread_position_in_grid.x;
  if (i >= N) return;
  const float v = RTPM_F(x[i]);
  float r = 0.0f;
  if (FN == 0) r = rtpm_exp(v);
  else if (FN == 1) r = rtpm_log(v);
  else if (FN == 2) r = rtpm_log1p(v);
  else if (FN == 3) r = rtpm_recip(v);
  else if (FN == 4) r = rtpm_rsqrt(v);
  else if (FN == 5) r = rtpm_sigmoid(v);
  else if (FN == 6) r = rtpm_silu(v);
  else r = rtpm_softplus(v);
  y[i] = r;
)METAL";
}

// The name is the M1 packet's; off Apple the same text runs through mx::fast::cuda_kernel (rt_mlx_kernel.h).
RT_TEST(the_metal_build_gives_the_digests) {
    if (!on_gpu()) {
        std::fprintf(stderr, "  not run: no GPU on this machine (the M1 runs it, MC-T-S1b step 1)\n");
        return;
    }
    const std::map<std::string, uint64_t> want = pmath_digests_file();
    const char* names[8] = {"exp", "log", "log1p", "recip", "rsqrt", "sigmoid", "silu", "softplus"};
    const std::vector<uint32_t> in = pmath_sweep();
    const mx::array x(in.begin(), {int(in.size())}, mx::uint32);
    static const auto kernel =
        rt::gpu_kernel("rt_pmath_digest", {"x"}, {"y"}, digest_body(), rtpm_metal_header(), rtpm_cuda_header());
    const int n = int(in.size());
    for (int fn = 0; fn < 8; ++fn) {
        const mx::array y = kernel({x}, {mx::Shape{n}}, {mx::float32}, {n, 1, 1}, {256, 1, 1},
                                   {{"FN", fn}, {"N", n}}, std::nullopt, false, stream())[0];
        const std::vector<float> out = floats_of(y);
        const uint64_t got = pmath_fnv(out.data(), out.size());
        const auto it = want.find(names[fn]);
        CHECK(it != want.end() && it->second == got);
        std::fprintf(stderr, "  metal %s: %016llx (%s)\n", names[fn], (unsigned long long)got,
                     it != want.end() && it->second == got ? "the file's" : "NOT the file's");
    }
}

}  // namespace

int main() { return rt_test::run_all(); }
