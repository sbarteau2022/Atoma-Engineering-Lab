// Provenance: written in this repository for probe PR-GPU-CLOCK (evidence/metal4/gpu-clock/PREREG.txt), 2026-12-27.
// Consumer: scripts/bench/gpu_clock.sh. Measurement only, on a probe branch.
// A library put into a process that uses Metal (DYLD_INSERT_LIBRARIES), alike for our engine and for mlx-lm. For every
// command buffer it writes a line to the file OM_GPU_CLOCK names, when the process ends:
//   {"commit": <ns>, "gpu": [<start ns>, <end ns>], "barriers": n, "kernels": {"<name>": launches, ..}}
// and first a line {"uptime": <ns>, "real": <ns>}, one moment on both clocks. The others are CLOCK_UPTIME_RAW, the zero
// Metal's GPUStartTime counts from; the tokens' times are of day. It changes no launch.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace {
struct Buffer {
    uint64_t commit = 0, start = 0, end = 0;
    int barriers = 0;
    std::map<const std::string*, int> kernels;
};
struct Encoder {
    std::shared_ptr<Buffer> buffer;
    const std::string* kernel = nullptr;
};
struct State {
    std::mutex mu;
    std::unordered_map<const void*, std::string> names;  // by pipeline; MLX keeps its pipelines
    std::unordered_map<const void*, std::shared_ptr<Buffer>> open;  // by command buffer, until its commit
    std::unordered_map<const void*, Encoder> encoders;
    std::vector<std::shared_ptr<Buffer>> done;
};
State& st() { static State* s = new State; return *s; }  // never freed: handlers may run late

[[noreturn]] void stop(const char* why) { fprintf(stderr, "gpu_clock: %s\n", why); _exit(97); }

template <class F>
F take(Class c, SEL sel, F with) {
    Method m = class_getInstanceMethod(c, sel);
    if (!m) stop(sel_getName(sel));
    F was = reinterpret_cast<F>(method_getImplementation(m));
    class_replaceMethod(c, sel, reinterpret_cast<IMP>(with), method_getTypeEncoding(m));
    return was;
}

typedef id (*NewFn)(id, SEL, id, NSError**) NS_RETURNS_RETAINED;
typedef id (*NewDesc)(id, SEL, id, NSUInteger, void*, NSError**) NS_RETURNS_RETAINED;
using Encode = id (*)(id, SEL, NSUInteger);
using Plain = void (*)(id, SEL);
using SetPipe = void (*)(id, SEL, id);
using Launch = void (*)(id, SEL, MTLSize, MTLSize);
using Barrier = void (*)(id, SEL, NSUInteger);
NewFn new_fn;
NewDesc new_desc;
Encode encode;
Plain commit, end_encoding;
SetPipe set_pipe;
Launch groups, threads;
Barrier barrier;

void name(id pipe, NSString* n) {
    if (!pipe) return;
    std::lock_guard<std::mutex> lk(st().mu);
    st().names[(__bridge void*)pipe] = n ? n.UTF8String : "unnamed";
}
NS_RETURNS_RETAINED id my_new_fn(id self, SEL s, id f, NSError** e) {
    id p = new_fn(self, s, f, e);
    name(p, [(id<MTLFunction>)f name]);
    return p;
}
NS_RETURNS_RETAINED id my_new_desc(id self, SEL s, id d, NSUInteger o, void* r, NSError** e) {
    id p = new_desc(self, s, d, o, r, e);
    name(p, ((MTLComputePipelineDescriptor*)d).computeFunction.name);
    return p;
}
id my_encode(id self, SEL s, NSUInteger type) {
    id e = encode(self, s, type);
    std::lock_guard<std::mutex> lk(st().mu);
    auto& b = st().open[(__bridge void*)self];
    if (!b) b = std::make_shared<Buffer>();
    st().encoders[(__bridge void*)e] = {b, nullptr};
    return e;
}
void my_end(id self, SEL s) {
    { std::lock_guard<std::mutex> lk(st().mu); st().encoders.erase((__bridge void*)self); }
    end_encoding(self, s);
}
void my_pipe(id self, SEL s, id p) {
    {
        std::lock_guard<std::mutex> lk(st().mu);
        auto e = st().encoders.find((__bridge void*)self);
        if (e != st().encoders.end()) e->second.kernel = &st().names[(__bridge void*)p];
    }
    set_pipe(self, s, p);
}
void count(id self, bool launch) {
    std::lock_guard<std::mutex> lk(st().mu);
    auto e = st().encoders.find((__bridge void*)self);
    if (e == st().encoders.end()) return;
    if (launch) ++e->second.buffer->kernels[e->second.kernel];
    else ++e->second.buffer->barriers;
}
void my_groups(id self, SEL s, MTLSize a, MTLSize b) { count(self, true); groups(self, s, a, b); }
void my_threads(id self, SEL s, MTLSize a, MTLSize b) { count(self, true); threads(self, s, a, b); }
void my_barrier(id self, SEL s, NSUInteger scope) { count(self, false); barrier(self, s, scope); }
void my_commit(id self, SEL s) {
    std::shared_ptr<Buffer> b;
    {
        std::lock_guard<std::mutex> lk(st().mu);
        auto it = st().open.find((__bridge void*)self);
        if (it != st().open.end()) { b = it->second; st().open.erase(it); }
    }
    if (b) {
        [(id<MTLCommandBuffer>)self addCompletedHandler:^(id<MTLCommandBuffer> c) {
          b->start = uint64_t(c.GPUStartTime * 1e9);
          b->end = uint64_t(c.GPUEndTime * 1e9);
          std::lock_guard<std::mutex> lk(st().mu);
          st().done.push_back(b);
        }];
        b->commit = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    }
    commit(self, s);
}

void write_out() {
    FILE* f = fopen(getenv("OM_GPU_CLOCK"), "w");
    if (!f) stop("OM_GPU_CLOCK cannot be written");
    std::lock_guard<std::mutex> lk(st().mu);
    fprintf(f, "{\"uptime\": %llu, \"real\": %llu}\n", clock_gettime_nsec_np(CLOCK_UPTIME_RAW), clock_gettime_nsec_np(CLOCK_REALTIME));
    for (const auto& b : st().done) {
        fprintf(f, "{\"commit\": %llu, \"gpu\": [%llu, %llu], \"barriers\": %d, \"kernels\": {", b->commit, b->start, b->end, b->barriers);
        const char* sep = "";
        for (const auto& [k, n] : b->kernels) { fprintf(f, "%s\"%s\": %d", sep, k ? k->c_str() : "none", n); sep = ", "; }
        fprintf(f, "}}\n");
    }
    fclose(f);
}

__attribute__((constructor)) void begin() {
    if (!getenv("OM_GPU_CLOCK")) return;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) stop("no Metal device");
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [e endEncoding];
        Class d = object_getClass(dev), c = object_getClass(cb), k = object_getClass(e);
        new_fn = take(d, @selector(newComputePipelineStateWithFunction:error:), (NewFn)my_new_fn);
        new_desc = take(d, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (NewDesc)my_new_desc);
        encode = take(c, @selector(computeCommandEncoderWithDispatchType:), my_encode);
        commit = take(c, @selector(commit), my_commit);
        end_encoding = take(k, @selector(endEncoding), my_end);
        set_pipe = take(k, @selector(setComputePipelineState:), my_pipe);
        groups = take(k, @selector(dispatchThreadgroups:threadsPerThreadgroup:), my_groups);
        threads = take(k, @selector(dispatchThreads:threadsPerThreadgroup:), my_threads);
        barrier = take(k, @selector(memoryBarrierWithScope:), my_barrier);
        atexit(write_out);
        fprintf(stderr, "gpu_clock: on, %s\n", class_getName(c));
    }
}
}  // namespace
