// Provenance: written in this repository (2026-12-22, packet PORT-1, thread "Make the engine testable without the
// Mac"). No source counterpart.
//
// rt_accel_describe and rt_accel_arch_describe for a non-Apple build that holds the MLX executor
// (OM_MLX_DEVICE=cpu or cuda; rt_mlx_device.h). The device such a build runs on is fixed when it is compiled, so
// the record states that device as the linked MLX library reports it, and nothing it does not report:
//   - kind: RT_ACCEL_MLX_CPU or RT_ACCEL_CUDA, from the build's device. A library that does not hold the device
//     (a CPU-only libmlx under a CUDA build) is RT_UNSUPPORTED, by name, as rt::mlx_device_check refuses it.
//   - name: mx::device_info's "device_name" (the CPU's model name; the CUDA device's name).
//   - working_set_bytes: mx::get_memory_limit(), the bound MLX's own allocator holds the build's device to
//     (MLX 0.32.5 sets it at start from the device: 0.8 of physical memory on the CPU backend, read in this
//     container as 13,494,815,948 of 16,868,519,936 bytes). It plays the part Metal's
//     recommendedMaxWorkingSetSize plays on the Mac: the budget the server's plan divides.
//   - unified_memory: 1 on the CPU device, whose arrays are host memory; 0 on CUDA, where this probe states no
//     sharing (MLX 0.32.5's device_info does not report one).
//   - max_buffer_bytes: not reported by MLX off Metal; its known bit stays clear.
//   - arch_id (rt_accel_arch_describe): "mlx-cpu:" or "mlx-cuda:" and mx::device_info's "architecture"
//     ("x86_64", "aarch64"; on CUDA "sm_75" and the like). It is the key the device's kernel entries are certified
//     against, read from the library at run time, never written here. No GPU family or shader feature is asked
//     off Metal: families_asked and features_probed are 0.
// Built only by crates/om-engine-sys/build.rs, into the engine library, when OM_MLX_ROOT is set off macOS.
// rt_substrate.cpp answers RT_UNSUPPORTED for these two functions only in a build without the MLX executor.
#if defined(RT_HAVE_MLX_EXECUTOR) && !defined(__APPLE__)

#include <cstdio>
#include <cstring>
#include <string>
#include <variant>

#include "rt_abi.h"
#include "rt_mlx_device.h"

namespace mx = mlx::core;

namespace {

#if defined(RT_MLX_DEVICE_CPU)
constexpr uint32_t kKind = RT_ACCEL_MLX_CPU;
constexpr const char* kArchPrefix = "mlx-cpu:";
#else
constexpr uint32_t kKind = RT_ACCEL_CUDA;
constexpr const char* kArchPrefix = "mlx-cuda:";
#endif

void set_error(rt_error* err, int32_t status, const std::string& message) noexcept {
    if (!err) return;
    err->status = status;
    std::strncpy(err->message, message.c_str(), sizeof(err->message) - 1);
    err->message[sizeof(err->message) - 1] = '\0';
}

void clear_error(rt_error* err) noexcept {
    if (!err) return;
    err->status = RT_OK;
    err->message[0] = '\0';
}

// The string MLX reports under `key` for the build's device, or "" when it reports none.
std::string info_text(const char* key) {
    const mx::Device device = rt::mlx_device();
    const auto& info = mx::device_info(device);  // MLX keeps the map for the process's life
    const auto it = info.find(key);
    if (it == info.end()) return {};
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return {};
}

// Runs `body`; an MLX exception or a refusal of the device becomes the status and text the ABI carries.
template <class F>
int32_t guarded(const char* site, rt_error* err, F&& body) noexcept {
    try {
        rt::mlx_device_check(site);
        body();
        clear_error(err);
        return RT_OK;
    } catch (const rt::Failure& e) {
        set_error(err, e.status, e.what());
        return e.status;
    } catch (const std::exception& e) {
        set_error(err, RT_INTERNAL, std::string(site) + ": MLX refused the device query: " + e.what());
        return RT_INTERNAL;
    } catch (...) {
        set_error(err, RT_INTERNAL, std::string(site) + ": MLX refused the device query");
        return RT_INTERNAL;
    }
}

}  // namespace

extern "C" int32_t rt_accel_describe(rt_accel* out, rt_error* err) {
    if (!out) {
        set_error(err, RT_INVALID_ARGUMENT, "rt_accel_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt_accel a;
    std::memset(&a, 0, sizeof(a));
    const int32_t status = guarded("rt_accel_describe", err, [&] {
        a.kind = kKind;
        a.unified_memory = kKind == RT_ACCEL_MLX_CPU ? 1u : 0u;
        const size_t limit = mx::get_memory_limit();
        if (limit > 0) {
            a.working_set_bytes = uint64_t(limit);
            a.known |= RT_ACCEL_KNOWN_WORKING_SET;
        }
        const std::string name = info_text("device_name");
        if (!name.empty()) {
            std::snprintf(a.name, sizeof(a.name), "%s", name.c_str());
            a.known |= RT_ACCEL_KNOWN_NAME;
        }
    });
    if (status != RT_OK) return status;
    *out = a;
    return RT_OK;
}

extern "C" int32_t rt_accel_arch_describe(rt_accel_arch* out, rt_error* err) {
    if (!out) {
        set_error(err, RT_INVALID_ARGUMENT, "rt_accel_arch_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt_accel_arch a;
    std::memset(&a, 0, sizeof(a));
    const int32_t status = guarded("rt_accel_arch_describe", err, [&] {
        a.kind = kKind;
        const std::string arch = info_text("architecture");
        // An id that would not fit whole is left unreported rather than cut: a cut id could name another device.
        if (!arch.empty() && std::strlen(kArchPrefix) + arch.size() < sizeof(a.arch_id)) {
            std::snprintf(a.arch_id, sizeof(a.arch_id), "%s%s", kArchPrefix, arch.c_str());
            a.known |= RT_ACCEL_ARCH_KNOWN_ID;
        }
    });
    if (status != RT_OK) return status;
    *out = a;
    return RT_OK;
}

#endif  // RT_HAVE_MLX_EXECUTOR && !__APPLE__
