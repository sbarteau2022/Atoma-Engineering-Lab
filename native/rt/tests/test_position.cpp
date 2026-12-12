// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_position.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Unit tests for rt_position (RoPE variants, NoPE, TPPE). PROPOSED.
// TPPE goldens come from the owner's reference implementation, not from this
// code: harness ablations/entries/ple-mistral/frontier/tppe_pages.py
// `encode_key(vec, Position(fast, slow, rho), arm, Layout(pairs=32,
// radial_gain=0.05, multiscale_base=1e4))`, with (fast, slow, rho) from a
// Python transcription of globalmind-runtime/src/tppe.rs (linear_log_v1,
// start 0, span 0.01, omega 0.1/0.05, coupling 0.3/0.15, zero drives),
// vec[i] = ((i*37 % 23) - 11) / 7, generated 2026-11-18.
#include "../rt_position.h"
#include "rt_test.h"

#include <cmath>
#include <vector>

using namespace rt;

namespace {

rt_layer_desc rope_layer(uint32_t head_dim, uint32_t rope_dims, uint32_t split, uint32_t freq_dims,
                         uint32_t layout, uint32_t scheme = RT_POS_ROPE) {
    rt_layer_desc l = rt_attn_layer(4, 2, head_dim, 0);
    l.position_scheme = scheme;
    l.rope_dims = rope_dims;
    l.rope_split = split;
    l.rope_freq_dims = freq_dims;
    l.rope_layout = layout;
    l.rope_theta = scheme == RT_POS_ROPE ? 10000.0f : 0.0f;
    return l;
}

rt_tppe_desc frozen_tppe(uint32_t arm = RT_TPPE_MULTISCALE_SPIRAL_V3) {
    rt_tppe_desc d{};
    d.arm = arm;
    d.radial_law = RT_TPPE_LINEAR_LOG_V1;
    d.omega_fast = 0.1;
    d.omega_slow = 0.05;
    d.coupling_fast = 0.3;
    d.coupling_slow = 0.15;
    d.radial_start = 0.0;
    d.radial_span = 0.01;
    d.radial_gain = 0.05;
    d.multiscale_base = 1e4;
    return d;
}

std::vector<float> golden_input() {
    std::vector<float> v(64);
    for (int i = 0; i < 64; ++i) v[i] = float(((i * 37 % 23) - 11) / 7.0);
    return v;
}

bool close(const std::vector<float>& got, const float* want, size_t n, double tol) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i)
        if (std::fabs(double(got[i]) - want[i]) > tol * (1.0 + std::fabs(want[i]))) {
            std::fprintf(stderr, "  [%zu] got %.9g want %.9g\n", i, got[i], want[i]);
            ok = false;
        }
    return ok;
}

const float kMs37[64] = {1.33296872f, 1.11801654f, -0.205134576f, 1.07130196f, -1.37135916f, -1.27011736f, 1.15120885f, -0.953076833f, 1.3539285f, -0.289110914f, -1.31724102f, 0.814416165f, -0.684382368f, 1.44309278f, 0.245911984f, -1.15654374f, 0.888423286f, -0.449720748f, 1.57434417f, 0.300614582f, -1.00679871f, 1.00434249f, -0.294220566f, -1.57170317f, 0.433403693f, -0.858617476f, 1.14424973f, -0.144369257f, -1.428995f, 0.572200136f, -0.714978313f, 1.28608686f, 0.832749648f, 0.766443459f, -1.09693498f, 0.696816685f, 0.425841861f, -0.669902333f, -0.554941036f, 0.580509348f, 0.0653770404f, 1.54489238f, 0.0139667761f, -0.920583829f, 0.926622574f, -0.201735017f, -1.55891642f, 0.3908188f, -0.824997762f, 1.13493789f, -0.11015229f, -1.42577862f, 0.559790129f, -0.708550938f, 1.28403786f, -0.00517063431f, -1.28435112f, 0.712827176f, -0.569151954f, 1.42867938f, 0.141210991f, -1.14272848f, 0.856827033f, -0.428225563f};
const float kMs1000[64] = {-1.3586076f, 0.076416607f, -0.595659735f, -1.04196701f, -0.4343393f, 1.43943178f, -0.726645078f, 0.179721889f, -1.31538076f, 1.51081212f, -0.842952524f, -0.352753565f, 0.593534229f, 0.271631045f, 1.51223193f, -1.0556371f, 1.18746688f, -0.926432282f, 1.40927673f, 0.672645622f, -1.13106321f, 1.10286416f, -0.509968382f, -1.56930436f, 0.556234925f, -0.894097492f, 1.17622799f, -0.183439932f, -1.43611074f, 0.590964233f, -0.731317251f, 1.29283796f, 0.797793287f, -1.35664696f, 0.946885019f, 0.745310257f, 1.37234924f, 0.00540707875f, -1.05506851f, -1.10412943f, -0.340740233f, 0.446917739f, 1.01645836f, 1.18053329f, -0.990544299f, 1.43518431f, 0.464712937f, -0.619039152f, 0.258818024f, 0.799563869f, 0.718848112f, -1.29656673f, 0.232716379f, -0.549349232f, 1.21806765f, -0.13990195f, -1.23973109f, 0.672303082f, -0.507612391f, 1.42770546f, 0.0978725173f, -1.13663711f, 0.846508616f, -0.418211024f};
const float kTa37[64] = {1.33296872f, 1.11801654f, 1.10559642f, 0.234382052f, 0.878224109f, 0.256421511f, -1.09035201f, -0.627212974f, -1.31772431f, -1.51084746f, 1.2420198f, 0.764562743f, 1.01464749f, -0.119071742f, -0.953928623f, -0.0970322827f, -1.18130093f, -0.980666768f, -1.40867323f, 1.29474343f, 1.15107088f, 0.411108949f, 0.92369857f, 0.433148408f, -1.04487755f, -0.450486077f, -1.27224985f, -1.33412056f, 1.28749426f, 0.94128964f, 1.06012195f, 0.0576551547f, 0.832749648f, 0.766443459f, -0.151667792f, 1.25630666f, -1.13608523f, -1.41287482f, 0.666613743f, -0.923011613f, -0.317803697f, -0.433148408f, 0.438982672f, 0.962388741f, -0.545434768f, 1.45225195f, 1.25726421f, -1.21692954f, 0.272846767f, -0.727066331f, -0.711570673f, 0.668470818f, 0.0452156958f, 1.15833402f, -0.939201745f, -1.51084746f, 0.863497231f, -1.02098425f, -0.120920209f, -0.531121049f, 0.63586616f, 0.8644161f, -0.34855128f, 1.3542793f};
const float kTa1000[64] = {-1.3586076f, 0.076416607f, -0.378425378f, 0.955375709f, 0.601756843f, -1.34453925f, -0.0861741729f, -0.465580152f, 0.894008047f, 0.41337895f, -0.96653471f, 0.428000248f, 0.0136475105f, 1.30695935f, -0.674283505f, -0.992955614f, 0.305898715f, -0.113996512f, 1.28608094f, -0.0993752134f, -0.574461822f, 0.779583889f, 0.405720399f, -1.52033108f, -0.282210617f, -0.641371973f, 0.697971603f, 0.237587129f, -1.16257115f, 0.252208427f, -0.182388934f, 1.13116753f, 0.797793287f, -1.35664696f, 1.05270888f, -0.8534869f, 1.30762448f, 0.514010961f, -1.2781849f, 1.01717102f, -1.02326931f, 1.52033108f, 0.899759525f, -1.15538293f, 1.15467512f, -0.652222877f, -1.43113426f, 0.715274984f, -1.17621866f, 1.21843504f, -0.921303068f, -1.45727897f, 1.00172576f, -0.954118911f, 1.25664136f, 0.41337895f, -1.32916802f, 0.916539007f, -1.07425243f, 1.41969906f, 0.848776406f, -1.25601495f, 1.103692f, -0.752854888f};

}  // namespace

RT_TEST(tppe_matches_owner_reference_tppe_pages_py) {
    // tppe_pages.py pairs (i, i + 32) over 64 dims == HALF_SPLIT, split 32.
    for (uint32_t arm : {RT_TPPE_MULTISCALE_SPIRAL_V3, RT_TPPE_TWO_ANGLE_V2}) {
        rt_tppe_desc d = frozen_tppe(arm);
        TppeTable table(d);
        rt_layer_desc L = rope_layer(64, 64, 32, 64, RT_ROPE_HALF_SPLIT, RT_POS_TPPE);
        const float* g37 = arm == RT_TPPE_MULTISCALE_SPIRAL_V3 ? kMs37 : kTa37;
        const float* g1000 = arm == RT_TPPE_MULTISCALE_SPIRAL_V3 ? kMs1000 : kTa1000;
        std::vector<float> x = golden_input();
        apply_position(x.data(), L, 37, &table);
        CHECK(close(x, g37, 64, 2e-6));
        x = golden_input();
        apply_position(x.data(), L, 1000, &table);
        CHECK(close(x, g1000, 64, 2e-6));
        x = golden_input();
        apply_position(x.data(), L, 0, &table);  // origin: identity
        const std::vector<float> in = golden_input();
        CHECK(close(x, in.data(), 64, 0.0));
    }
}

RT_TEST(tppe_state_matches_tppe_rs_coordinates) {
    TppeTable t(frozen_tppe());
    const TppePoint& p = t.at(1000);
    CHECK(std::fabs(p.fast - 99.9999999999986) < 1e-9);
    CHECK(std::fabs(p.slow - 49.9999999999993) < 1e-9);
    CHECK(std::fabs(p.rho - 0.05217557528725624) < 1e-12);
    const double w = (p.fast + p.slow) / 6.283185307179586;
    CHECK(std::fabs(p.revolutions - w) < 1e-12);
    CHECK(std::fabs(p.radius_h - 0.01 * (0.35 * w + 0.65 * std::log1p(w))) < 1e-12);
    CHECK(std::fabs(p.margin - (1.0 - p.rho)) == 0.0);
}

RT_TEST(tppe_spirals_out_strictly) {
    TppeTable t(frozen_tppe());
    double prev_u = -1.0, prev_rho = -1.0, prev_w = -1.0;
    for (uint32_t p = 0; p <= 5000; ++p) {
        const TppePoint& q = t.at(p);
        CHECK(q.rho >= 0.0 && q.rho < 1.0 && q.margin > 0.0);
        if (q.revolutions > prev_w) CHECK(q.radius_h > prev_u && q.rho > prev_rho);
        prev_u = q.radius_h;
        prev_rho = q.rho;
        prev_w = q.revolutions;
    }
}

RT_TEST(tppe_fails_closed) {
    rt_tppe_desc d = frozen_tppe();
    d.drive_fast = d.drive_slow = -10.0;  // net phase retreat
    TppeTable retreat(d);
    CHECK_FAILS(retreat.at(1), RT_INTERNAL);
    d = frozen_tppe();
    d.radial_span = 1e6;  // rho rounds to 1 within a few steps: reject, never clamp
    TppeTable sat(d);
    bool failed = false;
    try {
        for (uint32_t p = 0; p < 100000; ++p) sat.at(p);
    } catch (const Failure& e) {
        failed = e.status == RT_INTERNAL;
    }
    CHECK(failed);
    for (auto bad : {+[](rt_tppe_desc& x) { x.arm = 9; }, +[](rt_tppe_desc& x) { x.radial_law = 0; },
                     +[](rt_tppe_desc& x) { x.radial_span = 0.0; }, +[](rt_tppe_desc& x) { x.radial_start = -1.0; },
                     +[](rt_tppe_desc& x) { x.radial_gain = -0.1; }, +[](rt_tppe_desc& x) { x.multiscale_base = 1.0; },
                     +[](rt_tppe_desc& x) { x.omega_fast = NAN; }}) {
        rt_tppe_desc b = frozen_tppe();
        bad(b);
        CHECK_FAILS(TppeTable{b}, RT_INVALID_ARGUMENT);
    }
}

RT_TEST(rope_half_split_partial_like_qwen) {
    // head_dim 8, rope_dims 4: pairs (0,2), (1,3); dims 4..7 untouched; exponent over 4.
    rt_layer_desc L = rope_layer(8, 4, 2, 4, RT_ROPE_HALF_SPLIT);
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint32_t pos = 9;
    apply_position(x.data(), L, pos, nullptr);
    for (uint32_t i = 0; i < 2; ++i) {
        const double ang = pos * std::pow(10000.0, -2.0 * i / 4.0);
        const double a = 1 + i, b = 3 + i;
        CHECK(std::fabs(x[i] - (a * std::cos(ang) - b * std::sin(ang))) < 1e-5);
        CHECK(std::fabs(x[i + 2] - (b * std::cos(ang) + a * std::sin(ang))) < 1e-5);
    }
    for (uint32_t d = 4; d < 8; ++d) CHECK(x[d] == float(d + 1));
}

RT_TEST(rope_proportional_like_gemma4_global) {
    // mlx-lm ProportionalRoPE(dims=8, rotated_dims=4): pairs (i, i+4) for i < 2,
    // freqs base^(2i/8): exponent over the full head_dim; dims 2,3,6,7 untouched.
    rt_layer_desc L = rope_layer(8, 4, 4, 8, RT_ROPE_HALF_SPLIT);
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint32_t pos = 5;
    apply_position(x.data(), L, pos, nullptr);
    for (uint32_t i = 0; i < 2; ++i) {
        const double ang = pos * std::pow(10000.0, -2.0 * i / 8.0);
        const double a = 1 + i, b = 5 + i;
        CHECK(std::fabs(x[i] - (a * std::cos(ang) - b * std::sin(ang))) < 1e-5);
        CHECK(std::fabs(x[i + 4] - (b * std::cos(ang) + a * std::sin(ang))) < 1e-5);
    }
    CHECK(x[2] == 3 && x[3] == 4 && x[6] == 7 && x[7] == 8);
}

RT_TEST(rope_interleaved_and_nope) {
    rt_layer_desc L = rope_layer(4, 4, 0, 4, RT_ROPE_INTERLEAVED);
    std::vector<float> x = {1, 0, 0, 1};
    apply_position(x.data(), L, 1, nullptr);  // pair (0,1) by 1 rad, pair (2,3) by 0.01 rad
    CHECK(std::fabs(x[0] - std::cos(1.0)) < 1e-6 && std::fabs(x[1] - std::sin(1.0)) < 1e-6);
    CHECK(std::fabs(x[2] + std::sin(0.01)) < 1e-6 && std::fabs(x[3] - std::cos(0.01)) < 1e-6);
    rt_layer_desc N = rt_attn_layer(4, 2, 4, 0);  // NoPE
    std::vector<float> y = {1, 2, 3, 4};
    apply_position(y.data(), N, 12345, nullptr);
    CHECK(y == (std::vector<float>{1, 2, 3, 4}));
}

RT_TEST(validate_position_rejects_bad_geometry) {
    CHECK_FAILS(validate_position(rope_layer(8, 3, 2, 4, RT_ROPE_HALF_SPLIT), 0, false), RT_INVALID_ARGUMENT);
    CHECK_FAILS(validate_position(rope_layer(8, 4, 1, 4, RT_ROPE_HALF_SPLIT), 0, false), RT_INVALID_ARGUMENT);
    validate_position(rope_layer(8, 4, 6, 4, RT_ROPE_HALF_SPLIT), 0, false);  // pairs (0,6),(1,7) fit
    CHECK_FAILS(validate_position(rope_layer(8, 4, 7, 4, RT_ROPE_HALF_SPLIT), 0, false), RT_INVALID_ARGUMENT);
    CHECK_FAILS(validate_position(rope_layer(8, 4, 1, 4, RT_ROPE_INTERLEAVED), 0, false), RT_INVALID_ARGUMENT);
    CHECK_FAILS(validate_position(rope_layer(8, 4, 2, 0, RT_ROPE_HALF_SPLIT), 0, false), RT_INVALID_ARGUMENT);
    CHECK_FAILS(validate_position(rope_layer(8, 4, 2, 4, 9), 0, false), RT_INVALID_ARGUMENT);
    CHECK_FAILS(validate_position(rope_layer(8, 4, 2, 4, RT_ROPE_HALF_SPLIT, RT_POS_TPPE), 0, false),
                RT_INVALID_ARGUMENT);
    validate_position(rope_layer(8, 4, 2, 4, RT_ROPE_HALF_SPLIT, RT_POS_TPPE), 0, true);
    rt_layer_desc nope = rt_attn_layer(4, 2, 8, 0);
    nope.rope_dims = 2;
    CHECK_FAILS(validate_position(nope, 0, false), RT_INVALID_ARGUMENT);
}

RT_TEST_MAIN()
