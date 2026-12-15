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
#include <cstdio>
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

// ---------------------------------------------------------------------------
// rt_accel_arch_describe (packet SV-1, record IR-A-SRVF-01, ONE_MIND.md 3.4.4
// "Hardware-agnostic identification").
//
// Method credit: the raw GPU family values and the probe-by-compile of a
// Metal 4 tensor-op kernel follow llama.cpp ggml/src/ggml-metal/
// ggml-metal-device.m @ 08c00f2becc8 (lines 28-35 for the family and
// language-version values, 1117-1280 for the probe). The kernel texts below
// were written here; the tensor-op one has the shape of llama.cpp's
// dummy_kernel (one 16x16 matmul2d with four simdgroups).
// Changed 2026-12-15 (SV-1 fix): the first text passed the two slices to run()
// as temporaries. run() takes `thread LeftOperandType &`, so on the owner's M1
// (macOS 27.2.1) the kernel could not compile: "no matching member function for
// call to 'run'", "expects an lvalue for 1st argument". The probe then answered
// no on a GPU that has tensor ops. The slices are now named before the call;
// the operation, its size and the language version are the same.
//
// Nothing here uses @available (see the note at the top of this file). The
// architecture is read by key-value coding behind respondsToSelector:, so the
// file builds against an SDK older than macOS 14, and the family values are
// raw integers, which supportsFamily: answers NO to when the OS does not know
// them (llama.cpp relies on the same at line 1362).
// ---------------------------------------------------------------------------
namespace {

constexpr NSInteger kFamilyApple7 = 1007;
constexpr NSInteger kFamilyApple8 = 1008;
constexpr NSInteger kFamilyApple9 = 1009;
constexpr NSInteger kFamilyApple10 = 1010;
constexpr NSInteger kFamilyMetal3 = 5001;
constexpr NSInteger kFamilyMetal4 = 5002;

// MTLLanguageVersion is (major << 16) | minor.
constexpr NSUInteger kLanguage3_1 = (3u << 16) | 1u;
constexpr NSUInteger kLanguage4_0 = 4u << 16;

const char* const kProbeSimdgroupMatrix =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "kernel void om_probe(device const float* a [[buffer(0)]],\n"
    "                     device float* c [[buffer(1)]]) {\n"
    "    simdgroup_float8x8 x;\n"
    "    simdgroup_float8x8 y;\n"
    "    simdgroup_load(x, a, 8);\n"
    "    simdgroup_multiply(y, x, x);\n"
    "    simdgroup_store(y, c, 8);\n"
    "}\n";

const char* const kProbeBf16 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void om_probe(device const bfloat* a [[buffer(0)]],\n"
    "                     device float* c [[buffer(1)]],\n"
    "                     uint i [[thread_position_in_grid]]) {\n"
    "    c[i] = float(a[i]);\n"
    "}\n";

const char* const kProbeTensorOps =
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "kernel void om_probe(tensor<device half, dextents<int32_t, 2>> a [[buffer(0)]],\n"
    "                     tensor<device half, dextents<int32_t, 2>> b [[buffer(1)]],\n"
    "                     device float* c [[buffer(2)]],\n"
    "                     uint2 tg [[threadgroup_position_in_grid]]) {\n"
    "    auto ta = a.slice(0, (int)tg.y);\n"
    "    auto tb = b.slice((int)tg.x, 0);\n"
    "    matmul2d<matmul2d_descriptor(16, 16, dynamic_extent), execution_simdgroups<4>> mm;\n"
    "    auto acc = mm.get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();\n"
    "    auto l = tb.slice(0, 0);\n"
    "    auto r = ta.slice(0, 0);\n"
    "    mm.run(l, r, acc);\n"
    "    auto out = tensor<device float, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(16, 16));\n"
    "    acc.store(out);\n"
    "}\n";

void keep_first_note(rt_accel_arch& a, const char* what, NSError* error) {
    if (a.note[0] != '\0') return;
    const char* reason = error != nil ? error.localizedDescription.UTF8String : "no error reported";
    if (reason == nullptr) reason = "no error reported";
    std::snprintf(a.note, sizeof(a.note), "%s: %s", what, reason);
}

// Compile `source` at `language` (0: the compiler's default) and build a
// compute pipeline from om_probe. Success only when both steps succeed: a
// library that compiles but cannot become a pipeline does not count.
bool probe_compiles(id<MTLDevice> device, const char* source, NSUInteger language, const char* what,
                    rt_accel_arch& a) {
    NSError* error = nil;
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    if (language != 0) options.languageVersion = (MTLLanguageVersion)language;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                  options:options
                                                    error:&error];
    if (library == nil) {
        keep_first_note(a, what, error);
        return false;
    }
    id<MTLFunction> function = [library newFunctionWithName:@"om_probe"];
    if (function == nil) {
        keep_first_note(a, what, nil);
        return false;
    }
    error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
        keep_first_note(a, what, error);
        return false;
    }
    return true;
}

}  // namespace

extern "C" int32_t rt_accel_arch_describe(rt_accel_arch* out, rt_error* err) {
    if (!out) {
        set_error(err, RT_INVALID_ARGUMENT, "rt_accel_arch_describe: out is NULL");
        return RT_INVALID_ARGUMENT;
    }
    rt_accel_arch a;
    std::memset(&a, 0, sizeof(a));
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device != nil) {
            a.kind = RT_ACCEL_METAL;

            // The architecture string (MTLDevice.architecture, macOS 14+).
            NSObject* object = (NSObject*)device;
            if ([object respondsToSelector:@selector(architecture)]) {
                id architecture = [object valueForKey:@"architecture"];
                if (architecture != nil && [architecture respondsToSelector:@selector(name)]) {
                    id name = [architecture valueForKey:@"name"];
                    if ([name isKindOfClass:[NSString class]]) {
                        const char* id_text = ((NSString*)name).UTF8String;
                        if (id_text != nullptr && id_text[0] != '\0' &&
                            std::strlen(id_text) < sizeof(a.arch_id)) {
                            std::memcpy(a.arch_id, id_text, std::strlen(id_text) + 1);
                            a.known |= RT_ACCEL_ARCH_KNOWN_ID;
                        }
                    }
                }
            }

            const struct {
                NSInteger family;
                uint32_t bit;
            } families[] = {
                {kFamilyApple7, RT_GPU_FAMILY_APPLE7}, {kFamilyApple8, RT_GPU_FAMILY_APPLE8},
                {kFamilyApple9, RT_GPU_FAMILY_APPLE9}, {kFamilyApple10, RT_GPU_FAMILY_APPLE10},
                {kFamilyMetal3, RT_GPU_FAMILY_METAL3}, {kFamilyMetal4, RT_GPU_FAMILY_METAL4},
            };
            for (const auto& f : families) {
                a.families_asked |= f.bit;
                if ([device supportsFamily:(MTLGPUFamily)f.family]) a.families |= f.bit;
            }

            // Probes. simdgroup matrices need Apple7 (llama.cpp line 1171);
            // bfloat needs MSL 3.1 and is asked of
            // Metal3 or Apple7 devices (llama.cpp lines 1174-1175 use Metal3
            // or Apple6; this build does not ask about Apple6); tensor ops need the Metal 4 family and
            // MSL 4.0 (llama.cpp lines 208-216, 1117-1120). A probe whose
            // precondition fails is not run, so its bit stays clear in both
            // masks: not probed, not "absent".
            if (a.families & RT_GPU_FAMILY_APPLE7) {
                a.features_probed |= RT_ACCEL_FEATURE_SIMDGROUP_MATRIX;
                if (probe_compiles(device, kProbeSimdgroupMatrix, 0, "simdgroup_matrix", a))
                    a.features |= RT_ACCEL_FEATURE_SIMDGROUP_MATRIX;
            }
            if (a.families & (RT_GPU_FAMILY_METAL3 | RT_GPU_FAMILY_APPLE7)) {
                a.features_probed |= RT_ACCEL_FEATURE_BF16;
                if (probe_compiles(device, kProbeBf16, kLanguage3_1, "bf16", a)) a.features |= RT_ACCEL_FEATURE_BF16;
            }
            if (a.families & RT_GPU_FAMILY_METAL4) {
                a.features_probed |= RT_ACCEL_FEATURE_TENSOR_OPS;
                if (probe_compiles(device, kProbeTensorOps, kLanguage4_0, "tensor_ops", a))
                    a.features |= RT_ACCEL_FEATURE_TENSOR_OPS;
            }
        }
    }
    *out = a;
    set_error(err, RT_OK, "");
    return RT_OK;
}
