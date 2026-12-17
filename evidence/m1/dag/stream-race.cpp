// Provenance: written in this repository (2026-12-17) for finding F1 of the PR 80 review; consumer: its fix.
// Build: clang++ -std=c++20 -O2 -I$OM_MLX_ROOT/include -I$OM_MLX_ROOT/include/metal_cpp stream-race.cpp -L$OM_MLX_ROOT/lib -lmlx
//        -Wl,-rpath,$OM_MLX_ROOT/lib -framework Metal -framework Foundation -o race; then: race 0 4 and race 400 4
// Plain MLX: one thread evaluates on its own thread-unsafe stream while another makes such streams.
// argv[1]: streams to make during the run (0 = control). argv[2]: seconds at most.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "mlx/mlx.h"
namespace mx = mlx::core;
int main(int c, char** v) {
    const int make = std::atoi(v[1]); const double limit = std::atof(v[2]);
    const mx::Device gpu(mx::Device::gpu);
    mx::Stream s = mx::new_thread_unsafe_stream(gpu);
    std::atomic<bool> stop{false}; std::atomic<int> made{0}; long evals = 0; int rc = 0;
    std::thread maker([&] { for (int i = 0; i < make && !stop; ++i) { mx::new_thread_unsafe_stream(gpu); ++made; std::this_thread::sleep_for(std::chrono::milliseconds(2)); } });
    const auto t0 = std::chrono::steady_clock::now();
    try {
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < limit) {
            mx::array a = mx::ones({8}, mx::float32, s);
            for (int k = 0; k < 20; ++k) a = mx::add(a, a, s);
            mx::eval(a); ++evals;
        }
    } catch (const std::exception& e) { std::printf("raised after %ld evals, %d streams made: %s\n", evals, made.load(), e.what()); rc = 1; }
    stop = true; maker.join();
    if (!rc) std::printf("no error: %ld evals, %d streams made\n", evals, made.load());
    std::fflush(stdout); std::_Exit(rc);
}
