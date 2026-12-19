// Provenance: written in Atoma-Engineering-Lab for packet T-S1a (ONE_MIND.md 3.4.5.2). No source counterpart. PROPOSED.
//
// The MLX device the engine's arrays live on. On Apple hardware that is the GPU (Metal), as before this file. MLX's
// Linux library (the mlx-cpu wheel of the pinned version) has no GPU: there the same graphs run on its CPU backend.
// That build is the cloud test gate for the executor's graph logic (native/rt/tests/run_tests.sh with OM_MLX_ROOT);
// the Metal kernels (rt_paged_sdpa, rt_qmv_rows) do not exist in it and every timing is the M1's.
#pragma once

#include <mlx/mlx.h>

namespace rt {

inline mlx::core::Device rt_mlx_device() {
#if defined(__APPLE__)
    return mlx::core::Device::gpu;
#else
    return mlx::core::Device::cpu;
#endif
}

}  // namespace rt
