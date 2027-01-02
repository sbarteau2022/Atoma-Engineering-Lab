// Provenance: written here to measure the Linux MLX CPU executor's host K/V copy.
// Synthetic, evaluated bf16 arrays, no model. Reports wall ns for one sequence.
// Build with the pinned MLX CPU library as documented in twins/WRITEBACK.txt.
#include "rt_mlx_copy.h"
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace mx = mlx::core;
using Bytes = std::vector<uint16_t>;

static void cell(int layers, int heads, int dim, bool strided) {
    const int step = strided ? 2 : 1;
    const int row = heads * dim;
    const int n = 2 * layers * row;
    // Give each layer, K and V different values. Keep the output edges guarded.
    auto a = mx::reshape(mx::astype(mx::arange(n * step), mx::bfloat16), {2 * layers, heads, 1, dim * step});
    if (strided) a = mx::slice(a, {0, 0, 0, 0}, a.shape(), {1, 1, 1, 2});
    auto inputs = mx::split(a, 2 * layers, 0);
    mx::eval(inputs);
    if (!rt::rt_serial_kv(1, n) || inputs.front().strides(3) != step)
        throw std::runtime_error("unexpected route or stride");
    Bytes want(n + 2, 0xfeed), out = want;
    for (int i = 0; i < 2 * layers; ++i) {
        const auto& x = inputs[i];
        for (int h = 0; h < heads; ++h)
            for (int j = 0; j < dim; ++j)
                want[1 + i * row + h * dim + j] = x.data<uint16_t>()[h * x.strides(1) + j * x.strides(3)];
    }
    auto copy = [&](size_t layer) {
        for (size_t i : {2 * layer, 2 * layer + 1})
            rt::rt_scatter_kv_rows(inputs[i], heads, dim, 0, 1, out.data() + 1 + i * row);
    };
    auto run = [&](bool parallel) {
        if (parallel) rt::rt_parallel_for(layers, [&](size_t i) { copy(i); });
        else for (int i = 0; i < layers; ++i) copy(i);
    };
    constexpr int calls = 32;
    for (int block = 0; block < 12; ++block) {
        for (int pos = 0; pos < 4; ++pos) {
            const bool parallel = (pos == 0 || pos == 3) != (block % 2 == 1);
            std::fill(out.begin() + 1, out.end() - 1, 0xffff);
            run(parallel);
            if (out != want) throw std::runtime_error("warm copy differs");
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < calls; ++i) run(parallel);
            const auto delta = std::chrono::steady_clock::now() - start;
            if (out != want) throw std::runtime_error("timed copy differs");
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
            std::printf("%d,%d,%d,%d,%d,%d,%s,%d,%lld\n", layers, heads, dim, int(strided), block, pos,
                        parallel ? "parallel" : "serial", calls, static_cast<long long>(ns));
        }
    }
}

int main() {
    std::puts("layers,heads,dim,strided,block,pos,mode,calls,ns");
    for (bool strided : {false, true}) {
        cell(2, 2, 128, strided);
        cell(6, 2, 256, strided);
        cell(8, 2, 256, strided);
    }
}
