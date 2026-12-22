// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// rt_substrate_describe: what the engine is running on. This is the first,
// read-only half of hardware identification: it reports what the operating
// system states and nothing else. A field the platform does not report is 0
// and its RT_SUBSTRATE_KNOWN_* bit is clear; nothing is guessed.
//
// The accelerator half (rt_accel_describe) lives in rt_accel_metal.mm on
// macOS. On every other platform it is defined at the end of this file and
// answers RT_UNSUPPORTED: no accelerator probe exists there yet (ONE_MIND.md
// 3.4.4, hole H-ACCEL-01). Measured memory bandwidth needs the Metal backend.
//
// Status of the two branches: both have been built and run under
// tests/test_substrate.cpp, Linux in the cloud sandbox and macOS on the M1
// (ONE_MIND.md section 9, R-001 and R-005). The record is consumed by
// AtomaIntelligence through crates/om-engine-sys.
#include "rt_abi.h"
#include "rt_internal.h"

#include <cstdio>
#include <cstring>
#include <string>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace {

#if defined(__APPLE__)
// Integer sysctl of either width (int32 or int64); false if the key is absent.
bool sysctl_u64(const char* name, uint64_t& out) noexcept {
    uint64_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, nullptr, 0) != 0) return false;
    if (len == sizeof(uint32_t)) {
        uint32_t narrow = 0;
        std::memcpy(&narrow, &value, sizeof(narrow));
        out = narrow;
        return true;
    }
    if (len != sizeof(uint64_t)) return false;
    out = value;
    return true;
}
#endif

#if defined(__linux__)
void copy_name(char* dst, size_t cap, const char* src) noexcept {
    size_t i = 0;
    for (; src[i] != '\0' && i + 1 < cap; ++i) dst[i] = src[i];
    dst[i] = '\0';
}

// First "model name" line of /proc/cpuinfo; false if the file or key is absent.
bool linux_cpu_name(char* dst, size_t cap) noexcept {
    std::FILE* f = std::fopen("/proc/cpuinfo", "r");
    if (!f) return false;
    char line[512];
    bool found = false;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "model name", 10) != 0) continue;
        const char* colon = std::strchr(line, ':');
        if (!colon) continue;
        ++colon;
        while (*colon == ' ' || *colon == '\t') ++colon;
        size_t n = std::strlen(colon);
        while (n > 0 && (colon[n - 1] == '\n' || colon[n - 1] == '\r' || colon[n - 1] == ' ')) --n;
        if (n == 0) continue;
        char buf[512];
        std::memcpy(buf, colon, n);
        buf[n] = '\0';
        copy_name(dst, cap, buf);
        found = true;
        break;
    }
    std::fclose(f);
    return found;
}
#endif

}  // namespace

extern "C" int32_t rt_substrate_describe(rt_substrate* out, rt_error* err) {
    if (!out) {
        rt::write_error(err, RT_INVALID_ARGUMENT, "rt_substrate_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt_substrate s{};

#if defined(__x86_64__) || defined(_M_X64)
    s.arch = RT_ARCH_X86_64;
#elif defined(__aarch64__) || defined(__arm64__)
    s.arch = RT_ARCH_ARM64;
#else
    s.arch = RT_ARCH_UNKNOWN;
#endif

    s.backends = RT_BACKEND_REFERENCE;
#ifdef RT_HAVE_MLX_EXECUTOR
    s.backends |= RT_BACKEND_MLX;
#endif

#if defined(__APPLE__)
    s.os = RT_OS_MACOS;
    uint64_t v = 0;
    if (sysctl_u64("hw.logicalcpu", v) && v > 0) {
        s.logical_cores = uint32_t(v);
        s.known |= RT_SUBSTRATE_KNOWN_CORES;
    }
    if (sysctl_u64("hw.perflevel0.logicalcpu", v) && v > 0) {
        s.perf_cores = uint32_t(v);
        s.known |= RT_SUBSTRATE_KNOWN_PERF_CORES;
    }
    if (sysctl_u64("hw.memsize", v) && v > 0) {
        s.memory_bytes = v;
        s.known |= RT_SUBSTRATE_KNOWN_MEMORY;
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 0) s.page_bytes = uint32_t(page);
    size_t name_len = sizeof(s.cpu_name);
    if (sysctlbyname("machdep.cpu.brand_string", s.cpu_name, &name_len, nullptr, 0) == 0 &&
        s.cpu_name[0] != '\0') {
        s.cpu_name[sizeof(s.cpu_name) - 1] = '\0';
        s.known |= RT_SUBSTRATE_KNOWN_CPU_NAME;
    } else {
        s.cpu_name[0] = '\0';
    }
#elif defined(__linux__)
    s.os = RT_OS_LINUX;
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (cores > 0) {
        s.logical_cores = uint32_t(cores);
        s.known |= RT_SUBSTRATE_KNOWN_CORES;
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 0) s.page_bytes = uint32_t(page);
    const long pages = sysconf(_SC_PHYS_PAGES);
    if (pages > 0 && page > 0) {
        s.memory_bytes = uint64_t(pages) * uint64_t(page);
        s.known |= RT_SUBSTRATE_KNOWN_MEMORY;
    }
    if (linux_cpu_name(s.cpu_name, sizeof(s.cpu_name))) s.known |= RT_SUBSTRATE_KNOWN_CPU_NAME;
#else
    // An operating system this engine has never been run on is a hole, not a
    // row of zeros that looks like a measurement.
    rt::write_error(err, RT_UNSUPPORTED,
                    "rt_substrate_describe: no hardware probe for this operating system "
                    "(known: Linux, macOS)");
    return RT_UNSUPPORTED;
#endif

    *out = s;
    rt::clear_error(err);
    return RT_OK;
}

#if !defined(__APPLE__) && !defined(RT_HAVE_MLX_EXECUTOR)
// No accelerator probe is written for this platform. Saying "no device" here
// would be a guess: a CUDA machine has one and this code has not looked.
// A non-Apple build holding the MLX executor states the device it was
// compiled for instead (rt_accel_mlx.cpp, packet PORT-1).
extern "C" int32_t rt_accel_describe(rt_accel* out, rt_error* err) {
    if (!out) {
        rt::write_error(err, RT_INVALID_ARGUMENT, "rt_accel_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt::write_error(err, RT_UNSUPPORTED,
                    "rt_accel_describe: no accelerator probe for this platform (built: macOS Metal)");
    return RT_UNSUPPORTED;
}

// SV-1: the architecture half has the same hole on the same platforms.
extern "C" int32_t rt_accel_arch_describe(rt_accel_arch* out, rt_error* err) {
    if (!out) {
        rt::write_error(err, RT_INVALID_ARGUMENT, "rt_accel_arch_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    std::memset(out, 0, sizeof(*out));
    rt::write_error(err, RT_UNSUPPORTED,
                    "rt_accel_arch_describe: no accelerator architecture probe for this platform (built: macOS Metal)");
    return RT_UNSUPPORTED;
}
#endif
