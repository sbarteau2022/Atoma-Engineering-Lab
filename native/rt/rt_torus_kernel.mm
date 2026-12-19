// Provenance: packet T-K1, ONE_MIND.md §8.4.12.
//
// Host side of the toroidal kernel. Quantizes with from_f64, compiles
// rt_torus_kernel.metal into one pipeline, and launches it. There is no CPU
// copy of the recurrence: the words copied back are the Metal buffer after
// the command completes.

#include "rt_torus_kernel.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Shader Params. Field order is the Metal struct.
struct Params {
    int64_t keep_or_eps;
    int64_t pi;
    uint32_t degree;
    uint32_t width;
    uint32_t mode;
    uint32_t batch;
};
static_assert(sizeof(Params) == 32, "Params must match torus_q");
static_assert(offsetof(Params, pi) == 8, "pi");
static_assert(offsetof(Params, degree) == 16, "degree");

constexpr uint32_t kMaxDegree = 32;
constexpr uint32_t kModePush = 0;
constexpr uint32_t kModeReadout = 1;

int32_t fail_err(char* err, size_t cap, int32_t code, const std::string& msg) {
    std::fprintf(stderr, "%s\n", msg.c_str());
    if (err != nullptr && cap > 0) {
        std::snprintf(err, cap, "%s", msg.c_str());
    }
    return code;
}

const char* ns_text(NSString* text) {
    const char* s = text != nil ? text.UTF8String : nullptr;
    return s != nullptr ? s : "no error reported";
}

// kernel.rs binom, the multiplicative formula, exact for n <= 64.
uint64_t binom(uint32_t n, uint32_t k) {
    if (k > n - k) k = n - k;
    unsigned __int128 c = 1;
    for (uint32_t i = 0; i < k; ++i) {
        c = c * (unsigned __int128)(n - i) / (unsigned __int128)(i + 1);
    }
    return (uint64_t)c;
}

int32_t coeff_sqrt(uint32_t degree, std::vector<int64_t>* out) {
    out->assign(degree + 1, 0);
    const double scale = static_cast<double>(1ull << degree);
    const double c0 = static_cast<double>(binom(2 * degree, degree)) / scale;
    int32_t st = rt_torus_quantize(std::sqrt(c0), &(*out)[0]);
    if (st != RT_TORUS_OK) return st;
    for (uint32_t m = 1; m <= degree; ++m) {
        const double c = 2.0 * static_cast<double>(binom(2 * degree, degree - m)) / scale;
        st = rt_torus_quantize(std::sqrt(c), &(*out)[m]);
        if (st != RT_TORUS_OK) return st;
    }
    return RT_TORUS_OK;
}

int32_t harmonics(uint32_t degree, std::vector<int64_t>* out) {
    out->assign(degree, 0);
    for (uint32_t m = 1; m <= degree; ++m) {
        const int32_t st = rt_torus_quantize(static_cast<double>(m), &(*out)[m - 1]);
        if (st != RT_TORUS_OK) return st;
    }
    return RT_TORUS_OK;
}

int32_t classify_key(double weight, double phase, double value, int64_t* w, int64_t* p, int64_t* v) {
    if (!std::isfinite(weight) || weight < 0.0 || !std::isfinite(phase) || !std::isfinite(value)) {
        return RT_TORUS_INPUT;
    }
    const int32_t sw = rt_torus_quantize(weight, w);
    if (sw != RT_TORUS_OK) return sw;
    const int32_t sp = rt_torus_quantize(phase, p);
    if (sp != RT_TORUS_OK) return sp;
    return rt_torus_quantize(value, v);
}

}  // namespace

const char* rt_torus_status_name(int32_t status) {
    switch (status) {
    case RT_TORUS_OK:
        return "ok";
    case RT_TORUS_OVERFLOW:
        return "overflow";
    case RT_TORUS_EMPTY:
        return "empty";
    case RT_TORUS_DEGREE:
        return "degree";
    case RT_TORUS_INPUT:
        return "input";
    case RT_TORUS_METAL:
        return "metal";
    default:
        return "unknown";
    }
}

int32_t rt_torus_quantize(double x, int64_t* raw) {
    if (raw == nullptr) return RT_TORUS_INPUT;
    // kernel.rs q, then cordic.rs from_f64: round half away from zero.
    if (!std::isfinite(x) || std::fabs(x) >= 4294967296.0) return RT_TORUS_OVERFLOW;
    const double scaled = std::round(x * 2147483648.0);
    if (scaled >= static_cast<double>(INT64_MAX)) {
        *raw = INT64_MAX;
    } else if (scaled <= static_cast<double>(INT64_MIN)) {
        *raw = INT64_MIN;
    } else {
        *raw = static_cast<int64_t>(scaled);
    }
    return RT_TORUS_OK;
}

@interface RtTorusPipe : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@end

@implementation RtTorusPipe
@end

struct rt_torus_pipeline {
    void* obj;
};

int32_t rt_torus_pipeline_create(const char* metal_path, rt_torus_pipeline** out, char* err, size_t err_cap) {
    if (metal_path == nullptr || out == nullptr) {
        return fail_err(err, err_cap, RT_TORUS_INPUT, "input: pipeline create is missing an argument");
    }
    *out = nullptr;
    std::ifstream file(metal_path);
    if (!file) {
        return fail_err(err, err_cap, RT_TORUS_METAL,
                        std::string("metal: cannot read shader source ") + metal_path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string source = buffer.str();
    if (source.empty()) {
        return fail_err(err, err_cap, RT_TORUS_METAL, "metal: shader source is empty");
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL, "metal: no default device");
        }
        NSString* text = [[NSString alloc] initWithBytes:source.data()
                                                   length:source.size()
                                                 encoding:NSUTF8StringEncoding];
        if (text == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL, "metal: shader source is not utf-8");
        }
        NSError* error = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        // No float in the shader. Safe mode refuses the fast-math contract anyway.
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:&error];
        if (library == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL,
                            std::string("metal: shader compile failed: ") + ns_text(error.localizedDescription));
        }
        id<MTLFunction> function = [library newFunctionWithName:@"torus_q"];
        if (function == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL, "metal: torus_q is not in the compiled library");
        }
        error = nil;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL,
                            std::string("metal: pipeline was not created: ") + ns_text(error.localizedDescription));
        }
        if (pipeline.maxTotalThreadsPerThreadgroup == 0) {
            return fail_err(err, err_cap, RT_TORUS_METAL, "metal: maxTotalThreadsPerThreadgroup is 0");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            return fail_err(err, err_cap, RT_TORUS_METAL, "metal: command queue was not created");
        }
        RtTorusPipe* obj = [[RtTorusPipe alloc] init];
        obj.device = device;
        obj.queue = queue;
        obj.library = library;
        obj.pipeline = pipeline;
        auto* pipeline_out = new rt_torus_pipeline;
        pipeline_out->obj = (__bridge_retained void*)obj;
        *out = pipeline_out;
        return RT_TORUS_OK;
    }
}

void rt_torus_pipeline_destroy(rt_torus_pipeline* pipeline) {
    if (pipeline == nullptr) return;
    @autoreleasepool {
        RtTorusPipe* obj = (__bridge_transfer RtTorusPipe*)pipeline->obj;
        obj.device = nil;
        obj.queue = nil;
        obj.library = nil;
        obj.pipeline = nil;
    }
    delete pipeline;
}

uint32_t rt_torus_pipeline_max_threads(const rt_torus_pipeline* pipeline) {
    if (pipeline == nullptr || pipeline->obj == nullptr) return 0;
    RtTorusPipe* obj = (__bridge RtTorusPipe*)pipeline->obj;
    const NSUInteger n = obj.pipeline.maxTotalThreadsPerThreadgroup;
    if (n > UINT32_MAX) return 0;
    return static_cast<uint32_t>(n);
}

namespace {

id<MTLBuffer> buffer_from(id<MTLDevice> device, const void* bytes, size_t length, const char* what) {
    id<MTLBuffer> buffer = [device newBufferWithBytes:bytes
                                                length:length
                                               options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        std::fprintf(stderr, "metal: buffer was not created (%s, %zu bytes)\n", what, length);
    }
    return buffer;
}

int32_t launch(rt_torus_pipeline* pipeline, const Params& params, const std::vector<int64_t>& coeff,
               const std::vector<int64_t>& m_q, const std::vector<int64_t>& inputs,
               const std::vector<int32_t>& enable, int64_t* state, int64_t* raw_out, int32_t* status,
               uint64_t* nanos) {
    RtTorusPipe* obj = (__bridge RtTorusPipe*)pipeline->obj;
    const NSUInteger cap = obj.pipeline.maxTotalThreadsPerThreadgroup;
    if (cap == 0 || cap > UINT32_MAX) {
        std::fprintf(stderr, "metal: maxTotalThreadsPerThreadgroup is outside 1..2^32-1 (value=%lu)\n",
                     static_cast<unsigned long>(cap));
        return RT_TORUS_METAL;
    }
    NSUInteger threads = static_cast<NSUInteger>(params.batch);
    if (threads > cap) threads = cap;
    const uint32_t width = params.width;
    const size_t stride = static_cast<size_t>(2u * width + 2u);
    const size_t state_bytes = static_cast<size_t>(params.batch) * stride * sizeof(int64_t);
    const size_t read_bytes = static_cast<size_t>(params.batch) * sizeof(int64_t);
    const size_t status_bytes = static_cast<size_t>(params.batch) * sizeof(int32_t);
    // The kernel finds a stream's state at sid * (2 * width + 2) in 32-bit
    // unsigned arithmetic (rt_torus_kernel.metal, `base`). A batch whose last
    // offset passes 2^32 - 1 would wrap there and read another stream's
    // state with nothing reporting it, so the host refuses it, and a state
    // buffer above the device's own maximum is refused by that number
    // (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
    if (static_cast<uint64_t>(params.batch) * stride > UINT32_MAX) {
        std::fprintf(stderr,
                     "rt_torus launch: batch * stride passes the kernel's 32-bit state offset "
                     "(batch=%u, stride=%zu, limit=%u)\n",
                     params.batch, stride, UINT32_MAX);
        return RT_TORUS_INPUT;
    }
    if (state_bytes > obj.device.maxBufferLength) {
        std::fprintf(stderr,
                     "rt_torus launch: state buffer is above the device's maximum buffer length "
                     "(bytes=%zu, maxBufferLength=%lu)\n",
                     state_bytes, static_cast<unsigned long>(obj.device.maxBufferLength));
        return RT_TORUS_INPUT;
    }
    std::vector<int64_t> read_init(params.batch, 0);

    @autoreleasepool {
        id<MTLBuffer> state_buf = buffer_from(obj.device, state, state_bytes, "state");
        id<MTLBuffer> coeff_buf = buffer_from(obj.device, coeff.data(), coeff.size() * sizeof(int64_t), "coeff");
        id<MTLBuffer> mq_buf = buffer_from(obj.device, m_q.data(), m_q.size() * sizeof(int64_t), "m_q");
        id<MTLBuffer> in_buf = buffer_from(obj.device, inputs.data(), inputs.size() * sizeof(int64_t), "inputs");
        id<MTLBuffer> enable_buf = buffer_from(obj.device, enable.data(), enable.size() * sizeof(int32_t), "enable");
        id<MTLBuffer> read_buf = buffer_from(obj.device, read_init.data(), read_bytes, "readout");
        id<MTLBuffer> status_buf = buffer_from(obj.device, status, status_bytes, "status");
        if (state_buf == nil || coeff_buf == nil || mq_buf == nil || in_buf == nil || enable_buf == nil ||
            read_buf == nil || status_buf == nil) {
            return RT_TORUS_METAL;
        }
        id<MTLCommandBuffer> command = [obj.queue commandBuffer];
        if (command == nil) {
            std::fprintf(stderr, "metal: command buffer was not created\n");
            return RT_TORUS_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (enc == nil) {
            std::fprintf(stderr, "metal: compute encoder was not created\n");
            return RT_TORUS_METAL;
        }
        [enc setComputePipelineState:obj.pipeline];
        [enc setBuffer:state_buf offset:0 atIndex:0];
        [enc setBuffer:coeff_buf offset:0 atIndex:1];
        [enc setBuffer:mq_buf offset:0 atIndex:2];
        [enc setBuffer:in_buf offset:0 atIndex:3];
        [enc setBuffer:enable_buf offset:0 atIndex:4];
        [enc setBuffer:read_buf offset:0 atIndex:5];
        [enc setBuffer:status_buf offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(params.batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
        const auto t0 = std::chrono::steady_clock::now();
        [command commit];
        [command waitUntilCompleted];
        const auto t1 = std::chrono::steady_clock::now();
        if (command.status != MTLCommandBufferStatusCompleted) {
            const char* why = command.error != nil ? ns_text(command.error.localizedDescription) : "no error reported";
            std::fprintf(stderr, "metal: command buffer did not complete (%s)\n", why);
            return RT_TORUS_METAL;
        }
        std::memcpy(state, state_buf.contents, state_bytes);
        std::memcpy(status, status_buf.contents, status_bytes);
        if (raw_out != nullptr) std::memcpy(raw_out, read_buf.contents, read_bytes);
        if (nanos != nullptr) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            *nanos = ns > 0 ? static_cast<uint64_t>(ns) : 0;
        }
        return RT_TORUS_OK;
    }
}

bool prepare_tables(uint32_t degree, double scale_value, int64_t* scale_raw, std::vector<int64_t>* coeff,
                     std::vector<int64_t>* m_q, int64_t* pi, int32_t* fail_status) {
    const int32_t scale_st = rt_torus_quantize(scale_value, scale_raw);
    if (scale_st != RT_TORUS_OK) {
        *fail_status = scale_st;
        return false;
    }
    const int32_t coeff_st = coeff_sqrt(degree, coeff);
    if (coeff_st != RT_TORUS_OK) {
        *fail_status = coeff_st;
        return false;
    }
    const int32_t harm_st = harmonics(degree, m_q);
    if (harm_st != RT_TORUS_OK) {
        *fail_status = harm_st;
        return false;
    }
    // Same IEEE value as Rust f64::consts::PI, then from_f64.
    const int32_t pi_st = rt_torus_quantize(0x1.921fb54442d18p+1, pi);
    if (pi_st != RT_TORUS_OK) {
        *fail_status = pi_st;
        return false;
    }
    return true;
}

}  // namespace

int32_t rt_torus_push(rt_torus_pipeline* pipeline, uint32_t degree, double leak, uint32_t batch, int64_t* state,
                      const double* weight, const double* phase, const double* value, int32_t* status,
                      uint64_t* nanos) {
    if (pipeline == nullptr || state == nullptr || weight == nullptr || phase == nullptr || value == nullptr ||
        status == nullptr || batch == 0) {
        std::fprintf(stderr, "input: push is missing an argument\n");
        return RT_TORUS_INPUT;
    }
    if (degree == 0 || degree > kMaxDegree) {
        std::fprintf(stderr, "degree: %u is outside 1..=32\n", degree);
        return RT_TORUS_DEGREE;
    }
    if (!std::isfinite(leak) || leak < 0.0 || leak >= 1.0) {
        std::fprintf(stderr, "input: leak is not in [0, 1)\n");
        return RT_TORUS_INPUT;
    }
    int64_t keep = 0;
    std::vector<int64_t> coeff;
    std::vector<int64_t> m_q;
    int64_t pi = 0;
    int32_t failed = RT_TORUS_OK;
    if (!prepare_tables(degree, 1.0 - leak, &keep, &coeff, &m_q, &pi, &failed)) {
        for (uint32_t i = 0; i < batch; ++i) status[i] = failed;
        if (nanos != nullptr) *nanos = 0;
        return RT_TORUS_OK;
    }
    std::vector<int64_t> inputs(static_cast<size_t>(batch) * 3, 0);
    std::vector<int32_t> enable(batch, 1);
    bool any = false;
    for (uint32_t i = 0; i < batch; ++i) {
        int64_t w = 0;
        int64_t p = 0;
        int64_t v = 0;
        const int32_t key = classify_key(weight[i], phase[i], value[i], &w, &p, &v);
        if (key != RT_TORUS_OK) {
            status[i] = key;
            enable[i] = 0;
            continue;
        }
        inputs[static_cast<size_t>(i) * 3] = w;
        inputs[static_cast<size_t>(i) * 3 + 1] = p;
        inputs[static_cast<size_t>(i) * 3 + 2] = v;
        status[i] = RT_TORUS_OK;
        any = true;
    }
    if (!any) {
        if (nanos != nullptr) *nanos = 0;
        return RT_TORUS_OK;
    }
    Params params{};
    params.keep_or_eps = keep;
    params.pi = pi;
    params.degree = degree;
    params.width = 2 * degree + 1;
    params.mode = kModePush;
    params.batch = batch;
    return launch(pipeline, params, coeff, m_q, inputs, enable, state, nullptr, status, nanos);
}

int32_t rt_torus_readout(rt_torus_pipeline* pipeline, uint32_t degree, double eps, uint32_t batch, int64_t* state,
                         const double* phase, int64_t* raw_out, int32_t* status, uint64_t* nanos) {
    if (pipeline == nullptr || state == nullptr || phase == nullptr || raw_out == nullptr || status == nullptr ||
        batch == 0) {
        std::fprintf(stderr, "input: readout is missing an argument\n");
        return RT_TORUS_INPUT;
    }
    if (degree == 0 || degree > kMaxDegree) {
        std::fprintf(stderr, "degree: %u is outside 1..=32\n", degree);
        return RT_TORUS_DEGREE;
    }
    int64_t eps_raw = 0;
    std::vector<int64_t> coeff;
    std::vector<int64_t> m_q;
    int64_t pi = 0;
    int32_t failed = RT_TORUS_OK;
    if (!prepare_tables(degree, eps, &eps_raw, &coeff, &m_q, &pi, &failed)) {
        for (uint32_t i = 0; i < batch; ++i) status[i] = failed;
        if (nanos != nullptr) *nanos = 0;
        return RT_TORUS_OK;
    }
    std::vector<int64_t> inputs(batch, 0);
    std::vector<int32_t> enable(batch, 1);
    bool any = false;
    for (uint32_t i = 0; i < batch; ++i) {
        if (!std::isfinite(phase[i])) {
            status[i] = RT_TORUS_INPUT;
            enable[i] = 0;
            continue;
        }
        const int32_t st = rt_torus_quantize(phase[i], &inputs[i]);
        if (st != RT_TORUS_OK) {
            status[i] = st;
            enable[i] = 0;
            continue;
        }
        status[i] = RT_TORUS_OK;
        any = true;
    }
    if (!any) {
        if (nanos != nullptr) *nanos = 0;
        return RT_TORUS_OK;
    }
    Params params{};
    params.keep_or_eps = eps_raw;
    params.pi = pi;
    params.degree = degree;
    params.width = 2 * degree + 1;
    params.mode = kModeReadout;
    params.batch = batch;
    return launch(pipeline, params, coeff, m_q, inputs, enable, state, raw_out, status, nanos);
}
