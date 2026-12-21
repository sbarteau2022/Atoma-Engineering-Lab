// The GPU architecture string MLX reports for this process: the value the
// executor's paged-kernel selection reads (native/rt/rt_mlx_model_executor.cpp,
// member arch_: mx::device_info(mx::Device::gpu)["architecture"]). The engine's
// C interface does not return it, so the PR-MLX-2 runner asks MLX the same
// question in the same process and writes the answer into the run's text file
// (review part 4 of evidence/review/mlx-executor-R15.txt owes that line).
//
// Returns the string's length and copies it, NUL-terminated, into `out`.
// Returns -1 when MLX names no architecture or the call throws, and -2 when
// `out` is too small; nothing is guessed in either case.
#include <cstdint>
#include <cstring>
#include <string>
#include <variant>

#include <mlx/mlx.h>

extern "C" int64_t om_parity_gpu_architecture(char* out, uint64_t cap) noexcept {
    try {
        namespace mx = mlx::core;
        const auto& info = mx::device_info(mx::Device::gpu);
        const auto it = info.find("architecture");
        if (it == info.end()) return -1;
        const auto* text = std::get_if<std::string>(&it->second);
        if (!text || text->empty()) return -1;
        if (!out || text->size() + 1 > cap) return -2;
        std::memcpy(out, text->c_str(), text->size() + 1);
        return static_cast<int64_t>(text->size());
    } catch (...) {
        return -1;
    }
}

// PR-GDN-REPLAY-1 (packet GDN-REPLAY): MLX's peak memory in this process, the engine's included (one libmlx), and
// its reset. Measured around one verify pass; the record states the bytes, nothing is estimated.
extern "C" uint64_t om_parity_peak_memory() noexcept {
    try {
        return static_cast<uint64_t>(mlx::core::get_peak_memory());
    } catch (...) {
        return UINT64_MAX;
    }
}
extern "C" void om_parity_reset_peak_memory() noexcept {
    try {
        mlx::core::reset_peak_memory();
    } catch (...) {
    }
}
