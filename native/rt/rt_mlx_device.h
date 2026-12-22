// Provenance: written in this repository (2026-12-22, packet PORT-0, thread "Make the engine testable without the
// Mac"). No source counterpart.
//
// The one MLX device the executor, the page pool and the embed pool put their arrays on. Before PORT-0 each site
// named mx::Device::gpu, which on macOS is Metal and on Linux is CUDA or nothing. The device is now fixed when the
// engine is compiled, never guessed at run time:
//   - macOS: Metal (the GPU device). The only device the M1 rows were taken on.
//   - elsewhere: RT_MLX_DEVICE_CPU, set by crates/om-engine-sys/build.rs from OM_MLX_DEVICE=cpu. MLX's CPU backend.
// Any other combination stops the compile, so a build cannot run on a device nobody chose.
// mlx_device_check() refuses, by name, a library that does not hold the chosen device (a CPU-only libmlx asked for
// the GPU, for example), before the first array is made.
#pragma once

#include <string>

#include "mlx/mlx.h"
#include "rt_internal.h"

#if defined(__APPLE__) && defined(RT_MLX_DEVICE_CPU)
#error "rt_mlx_device.h: RT_MLX_DEVICE_CPU is for non-Apple builds; macOS builds run MLX on Metal"
#endif
#if !defined(__APPLE__) && !defined(RT_MLX_DEVICE_CPU)
#error "rt_mlx_device.h: a non-Apple MLX build must name its device (OM_MLX_DEVICE=cpu sets RT_MLX_DEVICE_CPU)"
#endif

namespace rt {

#if defined(RT_MLX_DEVICE_CPU)
inline constexpr bool kMlxMetal = false;
inline constexpr const char* kMlxBackendName = "mlx-cpu";
inline mlx::core::Device mlx_device() { return mlx::core::Device(mlx::core::Device::cpu); }
#else
inline constexpr bool kMlxMetal = true;
inline constexpr const char* kMlxBackendName = "mlx-metal";
inline mlx::core::Device mlx_device() { return mlx::core::Device(mlx::core::Device::gpu); }
#endif

inline void mlx_device_check(const char* site) {
    if (!mlx::core::is_available(mlx_device()))
        fail(RT_UNSUPPORTED, Diag(std::string(site) + ": the linked MLX library does not hold this build's device")
                                 .kv("backend", kMlxBackendName));
}

}  // namespace rt
