// ROWS-CALL-M1 step 2, check (1) of H-ROWS-SPILL: what the Metal compiler states for rt_qmv_rows at ROWS 4 and 8,
// 8 and 4 bit. Part A runs the kernel body through MLX with verbose source printing (the source MLX compiles).
// Part B (argument: a source file and a function name) compiles that source with Metal and prints the public pipeline
// numbers and the driver's `performanceStatistics` of the reflection, a property Apple does not document.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include "rt_qmv_rows.h"
namespace mx = mlx::core;
int main(int argc, char** argv) { @autoreleasepool {
    if (argc == 5) {  // --source rows bits cols : one launch, MLX prints the generated source on stdout
        const int rows = atoi(argv[2]), bits = atoi(argv[3]), cols = atoi(argv[4]), out = 1024;
        auto k = mx::fast::metal_kernel("rt_qmv_rows", {"w", "scales", "biases", "x"}, {"y"}, rt::rt_qmv_rows_body());
        auto w = mx::zeros({out, cols * bits / 32}, mx::uint32);
        auto s = mx::zeros({out, cols / 64}, mx::bfloat16), x = mx::zeros({rows, cols}, mx::bfloat16);
        auto y = k({w, s, s, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, 1}, {32, 2, 1},
                   {{"T", mx::bfloat16}, {"BITS", bits}, {"COLS", cols}, {"OUT", out}, {"ROWS", rows}}, std::nullopt, true,
                   mx::default_stream(mx::Device(mx::Device::gpu)))[0];
        mx::eval(y);
        return 0;
    }
    NSError* e = nil;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSString* body = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    NSString* src = [@"#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n" stringByAppendingString:body];
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:[MTLCompileOptions new] error:&e];
    if (!lib) { printf("library: %s\n", e.description.UTF8String); return 1; }
    for (NSString* name in lib.functionNames) {
        MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = [lib newFunctionWithName:name];
        MTLAutoreleasedComputePipelineReflection refl = nil;
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithDescriptor:pd
            options:(MTLPipelineOption)(MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo) reflection:&refl error:&e];
        if (!p) { printf("pipeline %s: %s\n", name.UTF8String, e.description.UTF8String); return 1; }
        printf("function %s\n  maxTotalThreadsPerThreadgroup=%lu threadExecutionWidth=%lu staticThreadgroupMemoryLength=%lu\n",
               name.UTF8String, (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.threadExecutionWidth,
               (unsigned long)p.staticThreadgroupMemoryLength);
        @try {
            id st = [(NSObject*)refl valueForKey:@"performanceStatistics"];
            printf("  performanceStatistics: %s\n", st ? [st description].UTF8String : "(nil)");
        } @catch (NSException* x) { printf("  performanceStatistics: not available (%s)\n", x.reason.UTF8String); }
    }
    return 0;
} }
