// Provenance: written in Atoma-Engineering-Lab (ONE_MIND.md 3.4.4, packet P2-15).
// No source counterpart.
//
// rt_accel_describe on macOS: what Metal states about the default device.
// It reports and nothing else: the device name, whether its memory is shared
// with the CPU, the working set the system recommends, and the largest single
// buffer. A value Metal does not report is 0 with its known bit clear. No
// device at all is RT_OK with kind RT_ACCEL_NONE.
//
// This file is Objective-C++ and is built only on macOS, with -fobjc-arc and
// the Metal and Foundation frameworks (tests/run_tests.sh, and the build
// script of crates/om-engine-sys). It cannot be compiled in a Linux session;
// tests/test_substrate.cpp on the Mac is its check.
#include "rt_abi.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Availability.h>
#include <cstring>

// hasUnifiedMemory arrived in macOS 10.15. The check is made here, at compile
// time, and not with @available at run time: @available needs a runtime
// helper from the compiler's own library, which a Rust link line does not
// carry. Every Apple Silicon target is 11.0 or later, so this fires only for
// an Intel build with an old deployment target.
#if !defined(__MAC_OS_X_VERSION_MIN_REQUIRED) || __MAC_OS_X_VERSION_MIN_REQUIRED < 101500
#error "rt_accel_metal.mm: the deployment target must be macOS 10.15 or later (MTLDevice.hasUnifiedMemory); set MACOSX_DEPLOYMENT_TARGET=10.15 or newer"
#endif

namespace {

void set_error(rt_error* err, int32_t status, const char* message) noexcept {
    if (!err) return;
    err->status = status;
    std::strncpy(err->message, message, sizeof(err->message) - 1);
    err->message[sizeof(err->message) - 1] = '\0';
}

}  // namespace

extern "C" int32_t rt_accel_describe(rt_accel* out, rt_error* err) {
    if (!out) {
        set_error(err, RT_INVALID_ARGUMENT, "rt_accel_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt_accel a;
    std::memset(&a, 0, sizeof(a));
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device != nil) {
            a.kind = RT_ACCEL_METAL;
            const uint64_t working_set = device.recommendedMaxWorkingSetSize;
            if (working_set > 0) {
                a.working_set_bytes = working_set;
                a.known |= RT_ACCEL_KNOWN_WORKING_SET;
            }
            a.unified_memory = device.hasUnifiedMemory ? 1u : 0u;
            const uint64_t max_buffer = device.maxBufferLength;
            if (max_buffer > 0) {
                a.max_buffer_bytes = max_buffer;
                a.known |= RT_ACCEL_KNOWN_MAX_BUFFER;
            }
            const char* name = device.name.UTF8String;
            if (name != nullptr && name[0] != '\0') {
                std::strncpy(a.name, name, sizeof(a.name) - 1);
                a.name[sizeof(a.name) - 1] = '\0';
                a.known |= RT_ACCEL_KNOWN_NAME;
            }
        }
    }
    *out = a;
    set_error(err, RT_OK, "");
    return RT_OK;
}
