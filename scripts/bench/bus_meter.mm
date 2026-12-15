// Provenance: written in this repository for packet K-11 first step (ONE_MIND.md 8.4.7), 2026-12-15.
// Consumer: scripts/bench/bus_share.sh. Measurement only, not part of the engine.
// The memory controller's own byte counters on the M1, read through the system library IOReport
// (no root; the library has no public header, so every symbol is looked up and a missing one stops).
//   bus_meter sample <ms>       every <ms>: "bus <ns> <channel>=<bytes since start> ..." until killed
//   bus_meter known <seconds>   traffic of a known size, to check the counters and find the ceiling:
//                               "known gpu-read|gpu-copy <start ns> <end ns> <bytes read> <bytes written>"
// The clock is CLOCK_UPTIME_RAW, the one the decode loops stamp with.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>

static void stop(const char* why) { fprintf(stderr, "bus_meter: %s\n", why); exit(1); }
static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void* symbol(const char* name) {
    static void* lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
    void* s = lib ? dlsym(lib, name) : nullptr;
    if (!s) stop(name);
    return s;
}

static void sample(int ms) {
    auto copy = (CFMutableDictionaryRef(*)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t))symbol("IOReportCopyChannelsInGroup");
    auto subscribe = (void* (*)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef))symbol("IOReportCreateSubscription");
    auto take = (CFDictionaryRef(*)(void*, CFMutableDictionaryRef, CFTypeRef))symbol("IOReportCreateSamples");
    auto delta = (CFDictionaryRef(*)(CFDictionaryRef, CFDictionaryRef, CFTypeRef))symbol("IOReportCreateSamplesDelta");
    auto each = (void (*)(CFDictionaryRef, int (^)(CFDictionaryRef)))symbol("IOReportIterate");
    auto name = (CFStringRef(*)(CFDictionaryRef))symbol("IOReportChannelGetChannelName");
    auto unit = (CFStringRef(*)(CFDictionaryRef))symbol("IOReportChannelGetUnitLabel");
    auto value = (int64_t(*)(CFDictionaryRef, int))symbol("IOReportSimpleGetIntegerValue");
    CFMutableDictionaryRef channels = copy(CFSTR("AMC Stats"), CFSTR("Perf Counters"), 0, 0, 0), got = nullptr;
    if (!channels) stop("no memory controller counters on this machine");
    void* sub = subscribe(nullptr, channels, &got, 0, nullptr);
    if (!sub) stop("no subscription to the counters");
    CFDictionaryRef first = take(sub, got, nullptr);
    if (!first) stop("no first sample");
    for (;;) {
        @autoreleasepool {
            const uint64_t t0 = now();
            CFDictionaryRef s = take(sub, got, nullptr);
            const uint64_t t1 = now();
            if (!s) stop("no sample");
            CFDictionaryRef d = delta(first, s, nullptr);
            printf("bus %llu", t0 + (t1 - t0) / 2);
            __block int n = 0;
            each(d, ^int(CFDictionaryRef c) {
              NSString* ch = (__bridge NSString*)name(c);
              for (NSString* want in @[ @"DCS RD", @"DCS WR", @"GFX DCS RD", @"GFX DCS WR", @"PCPU DCS RD",
                                        @"PCPU DCS WR", @"ECPU DCS RD", @"ECPU DCS WR", @"DISP DCS RD" ]) {
                  if (![ch isEqualToString:want]) continue;
                  if (![[(__bridge NSString*)unit(c) stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] isEqualToString:@"B"])
                      stop("a counter is not in bytes");
                  printf(" %s=%lld", [want stringByReplacingOccurrencesOfString:@" " withString:@"_"].UTF8String, value(c, 0));
                  n++;
              }
              return 0;
            });
            if (n != 9) stop("not all nine counters are there");
            printf("\n");
            fflush(stdout);
            CFRelease(d);
            CFRelease(s);
        }
        usleep(ms * 1000);
    }
}

static void known(double seconds) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    const NSUInteger size = 512u << 20, groups = 1u << 18;
    id<MTLBuffer> a = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    id<MTLBuffer> sums = [dev newBufferWithLength:groups * 16 options:MTLResourceStorageModeShared];
    if (!a || !b || !sums) stop("no buffers");
    uint64_t x = 88172645463325252ull;
    for (NSUInteger i = 0; i < size / 8; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ((uint64_t*)a.contents)[i] = x; }
    memset(b.contents, 1, size);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void rd(device const uint4* a [[buffer(0)]], device uint4* s [[buffer(1)]], constant uint& n [[buffer(2)]],"
        " uint g [[thread_position_in_grid]]) { uint4 t = 0; for (uint i = g * n; i < (g + 1) * n; i++) t ^= a[i]; s[g] = t; }"
        options:nil error:&err];
    id<MTLComputePipelineState> pipe = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err] : nil;
    if (!pipe) stop(err.localizedDescription.UTF8String);
    const uint32_t per = size / 16 / groups;
    for (int copy = 0; copy < 2; copy++) {
        sleep(1);
        uint64_t t0 = now(), bytes = 0;
        while (now() - t0 < seconds * 1e9) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (int r = 0; r < 8; r++, bytes += size) {
                if (copy) {
                    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                    [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:size];
                    [e endEncoding];
                } else {
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pipe];
                    [e setBuffer:a offset:0 atIndex:0];
                    [e setBuffer:sums offset:0 atIndex:1];
                    [e setBytes:&per length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding];
                }
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) stop(cb.error.localizedDescription.UTF8String);
        }
        printf("known %s %llu %llu %llu %llu\n", copy ? "gpu-copy" : "gpu-read", t0, now(), bytes, copy ? bytes : 0);
        fflush(stdout);
    }
    if (memcmp(a.contents, b.contents, size) != 0) stop("the copy did not copy");
}

int main(int argc, char** argv) {
    if (argc == 3 && !strcmp(argv[1], "sample") && atoi(argv[2]) > 0) sample(atoi(argv[2]));
    if (argc == 3 && !strcmp(argv[1], "known") && atof(argv[2]) > 0) { known(atof(argv[2])); return 0; }
    stop("usage: bus_meter sample <ms> | known <seconds>");
}
