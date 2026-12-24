// Provenance: written in this repository (2026-12-23, thread "Make the engine
// testable without the Mac", agreed with the constants thread for FX-5). No
// source counterpart.
//
// One launcher for the hand-written GPU kernels (pinned math, the exact
// product, the fixed-point ops). Each kernel is one text: a body that uses
// Metal's spellings, and a header that is a backend prelude (rtpm_*_header,
// rtex_*_header) followed by the shared functions, emitted from the same macro
// source the C++ twin compiles.
//   - macOS: mx::fast::metal_kernel with the Metal header, as before.
//   - RT_MLX_DEVICE_CUDA (packet PORT-2): mx::fast::cuda_kernel, the same body
//   behind kCudaMetalShim, which spells
//     Metal's thread indices, address spaces and threadgroup barrier in CUDA.
//     MLX 0.32.5 builds the kernel with NVRTC; its grid is total threads and
//     its threadgroup the block, as metal_kernel's are.
//   - RT_METAL_TEXT (rt_mlx_device.h, no engine build): metal_kernel with the Metal header, whose text a test records.
//   - any other build: no GPU kernel. rt_gpu_math_on() refuses a GPU stream by
//   name; a CPU stream runs the twin.
// The shared functions were written so that the compiler has nothing to
// contract (every fused multiply-add is RTPM_FMA, every flush to zero
// rtpm_ftz), so NVRTC's default --fmad=true leaves the bits alone. That is a
// claim about the text, checked only by running: the gate is the twin's bits on
// CUDA (kernel tests, then PR-MLX-3 under
// --math fixed on the T4 against the cloud CPU).
#pragma once

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <stdexcept>
#include <string>
#include <vector>

// RT_KERNEL_TEXT_CHECK belongs to the offline compile check alone (scripts/fx/cuda_text_check.py): it sends every op
// down its kernel path on any stream. A build that is not a test build must not carry it.
#if defined(RT_KERNEL_TEXT_CHECK) && !defined(RT_TESTING)
#error "rt_mlx_kernel.h: RT_KERNEL_TEXT_CHECK is for scripts/fx/cuda_text_check.py only (it needs RT_TESTING)"
#endif

namespace rt {

// Metal's kernel-body spellings, in CUDA. Function-like threadgroup_barrier
// drops its mem_flags argument. A body may write `device` and `thread` on
// pointers and `threadgroup` on a shared array; `constant` is not used in
// bodies.
inline const char* kCudaMetalShim = R"CUDA(
using uint = unsigned int;
using ushort = unsigned short;
using ulong = unsigned long;
#define device
#define thread
#define threadgroup __shared__
#define threadgroup_barrier(flags) __syncthreads()
#define threadgroup_position_in_grid blockIdx
#define thread_position_in_threadgroup threadIdx
#define threads_per_threadgroup blockDim
#define thread_position_in_grid make_uint3(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z)
)CUDA";

// Whether math kernels run on this stream's GPU: true on a GPU stream of a
// build that has them, false on a CPU stream (the caller runs the C++ twin),
// refused by name on a GPU it has no kernel for.
inline bool rt_gpu_math_on(const mlx::core::Stream& s) {
#if defined(RT_KERNEL_TEXT_CHECK)
    // The offline compile check (tests/cuda_text_dump.cpp, scripts/fx/cuda_text_check.py): every op takes its
    // kernel path on any stream, so the stand-in cuda_kernel sees each kernel's text. Never set in a served build.
    (void)s;
    return true;
#endif
#if defined(RT_METAL_TEXT)
    (void)s;
    return true;
#else
    if (s.device != mlx::core::Device::gpu) return false;
#if defined(__APPLE__) || defined(RT_MLX_DEVICE_CUDA)
    return true;
#else
    throw std::invalid_argument(
        "rt pinned/exact/fixed math: this build names no "
        "GPU backend for its kernels "
        "(Metal on macOS, CUDA with OM_MLX_DEVICE=cuda)");
#endif
#endif
}

// The kernel for this build's GPU. metal_header and cuda_header are the same
// functions behind each backend's prelude.
inline mlx::core::fast::CustomKernelFunction gpu_kernel(const std::string& name, const std::vector<std::string>& inputs,
                                                        const std::vector<std::string>& outputs,
                                                        const std::string& body, const std::string& metal_header,
                                                        const std::string& cuda_header) {
#if defined(__APPLE__) || defined(RT_METAL_TEXT)
    (void)cuda_header;
    return mlx::core::fast::metal_kernel(name, inputs, outputs, body, metal_header);
#else
    (void)metal_header;
    return mlx::core::fast::cuda_kernel(name, inputs, outputs, body, std::string(kCudaMetalShim) + cuda_header);
#endif
}

}  // namespace rt
