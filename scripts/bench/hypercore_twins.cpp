// Provenance: written here for HyperCore. Offline Metal probe, no engine settings changed.
// Time repeated warm products including host construction, MLX evaluation and sync.
// Keep the same input and packed matrix for both routes in every crossover block.
#include "rt_mlx_device.h"
#include "rt_qmv_rows.h"
#include "rt_qmv_rows_few.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

static void cell(int bits, int rows, int cols, int out, const mx::Stream& stream) {
    const auto values = [](int n, int width, int seed) {
        return mx::astype(mx::random::normal({n, width}, mx::float32, mx::random::key(seed)), mx::bfloat16);
    };
    const auto weights = mx::quantize(values(out, cols, 911 + bits), 64, bits);
    const auto x = values(rows, cols, 410 + rows);
    auto product = [&](bool few) {
        return few ? rt::rt_qmv_rows_few(x, weights[0], weights[1], weights[2], bits, stream)
                   : rt::rt_qmv_rows(x, weights[0], weights[1], weights[2], bits, stream);
    };
    std::vector<mx::array> alone;
    for (int r = 0; r < rows; ++r)
        alone.push_back(mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, cols}), weights[0], weights[1],
                                             weights[2], true, 64, bits, "affine", stream));
    const auto oracle = mx::view(mx::concatenate(alone, 0, stream), mx::uint16);
    auto verify = [&](const mx::array& y) {
        if (y.shape() != oracle.shape() || y.dtype() != mx::bfloat16 ||
            mx::any(mx::not_equal(mx::view(y, mx::uint16), oracle)).item<bool>())
            throw std::runtime_error("QMV output differs from single-row bits");
    };
    for (bool few : {false, true}) verify(product(few));
    constexpr int calls = 16;
    for (int block = 0; block < 12; ++block) {
        for (int pos = 0; pos < 4; ++pos) {
            const bool few = (pos == 1 || pos == 2) != (block % 2 == 1);
            std::vector<mx::array> ys;
            ys.reserve(calls);
            mx::synchronize(stream);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < calls; ++i) ys.push_back(product(few));
            mx::eval(ys);
            mx::synchronize(stream);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            for (const auto& y : ys) verify(y);
            std::printf("%d,%d,%d,%d,%d,%d,%s,%d,%lld\n", bits, rows, cols, out, block, pos,
                        few ? "few" : "generic", calls, (long long)ns);
        }
    }
}

int main() {
    if (!rt::kMlxMetal || !mx::is_available(mx::Device::gpu)) {
        std::fprintf(stderr, "Requires MLX Metal. No samples.\n");
        return 2;
    }
    const auto stream = mx::default_stream(rt::mlx_device());
    std::puts("bits,rows,cols,out,block,pos,route,calls,ns");
    for (int bits : {4, 8})
        for (int rows = 2; rows <= 8; ++rows) {
            if (!rt::qmv_rows_few_held(bits, rows)) continue;
            cell(bits, rows, 1024, 1024, stream);
            cell(bits, rows, 1536, 4096, stream);
            cell(bits, rows, 4096, 1536, stream);
        }
}
