#include "rt_metal4_tensorops.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace rt {
namespace {

static const char* kMetal4MatmulSrc = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// int4 data plane + FP8 UE8M0 scale plane (one scale per 32 elements along dim 0).
// The tensor_blockwise tag is what makes matmul2d apply the scales: with a plain
// tensor<device int4b_format, ...> MPP passes scaleDataType=invalid and the scale plane
// is silently ignored (measured: output == unscaled product).
using rt_q4_e8m0_t = tensor<device int4b_format, dextents<int32_t, 2>, tensor_handle,
                            tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

kernel void rt_m4_block_scaled_int4_matmul(
    tensor<device bfloat, dextents<int32_t, 2>> Q [[buffer(0)]],
    rt_q4_e8m0_t K_q [[buffer(1)]],
    tensor<device float, dextents<int32_t, 2>> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        16,
        32,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mQ = Q.slice(0, int(tgid.y) * 16);
    auto mK = K_q.slice(0, int(tgid.x) * 32);
    auto mC = C.slice(int(tgid.x) * 32, int(tgid.y) * 16);
    op.run(mQ, mK, mC);
}
)METAL";

static const char* kMetal4MoeSrc = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// int4 data plane + FP8 UE8M0 scale plane (one scale per 32 elements along dim 0).
// The tensor_blockwise tag is what makes matmul2d apply the scales: with a plain
// tensor<device int4b_format, ...> MPP passes scaleDataType=invalid and the scale plane
// is silently ignored (measured: output == unscaled product).
using rt_q4_e8m0_t = tensor<device int4b_format, dextents<int32_t, 2>, tensor_handle,
                            tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

kernel void rt_m4_moe_postfix_swiglu_down(
    tensor<device bfloat, dextents<int32_t, 2>> X [[buffer(0)]],
    rt_q4_e8m0_t W_gate [[buffer(1)]],
    rt_q4_e8m0_t W_up [[buffer(2)]],
    rt_q4_e8m0_t W_down [[buffer(3)]],
    tensor<device float, dextents<int32_t, 2>> Out [[buffer(4)]],
    constant uint& I_dim [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int kTileM = 16;
    constexpr int kTileI = 32;
    constexpr int kTileH = 32;

    constexpr auto desc_gu = matmul2d_descriptor(
        kTileM, kTileI, static_cast<int>(dynamic_extent), false, true, false);
    // multiply_accumulate: Down sums over the I tiles of the loop below. The default
    // mode::multiply overwrites the destination, which kept only the last I tile.
    constexpr auto desc_down = matmul2d_descriptor(
        kTileM, kTileH, kTileI, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_gu, execution_simdgroup> op_gu;
    matmul2d<desc_down, execution_simdgroup> op_down;

    using BfTen = tensor<device bfloat, dextents<int32_t, 2>>;
    using Q4Ten = rt_q4_e8m0_t;

    auto mX = X.slice(0, int(tgid.y) * kTileM);
    auto mOut = Out.slice(int(tgid.x) * kTileH, int(tgid.y) * kTileM);

    auto cGate0 = op_gu.get_destination_cooperative_tensor<BfTen, Q4Ten, bfloat>();
    auto cOut = op_down.get_destination_cooperative_tensor<
        decltype(op_down.get_left_input_cooperative_tensor<bfloat, int4b_format, float>(cGate0)),
        Q4Ten,
        float>();
    #pragma unroll
    for (uint16_t i = 0; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    for (uint k_i = 0; k_i < I_dim; k_i += kTileI) {
        auto mWg = W_gate.slice(0, int(k_i));
        auto mWu = W_up.slice(0, int(k_i));
        auto cGate = op_gu.get_destination_cooperative_tensor<BfTen, Q4Ten, bfloat>();
        auto cUp = op_gu.get_destination_cooperative_tensor<BfTen, Q4Ten, bfloat>();
        #pragma unroll
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                cGate[i] = bfloat(0.0f);
                cUp[i] = bfloat(0.0f);
            }
        }
        op_gu.run(mX, mWg, cGate);
        op_gu.run(mX, mWu, cUp);

        #pragma unroll
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                float g = float(cGate[i]);
                float u = float(cUp[i]);
                float sig = 1.0f / (1.0f + metal::exp(-g));
                cGate[i] = bfloat(g * sig * u);
            }
        }

        auto left_in = op_down.get_left_input_cooperative_tensor<bfloat, int4b_format, float>(cGate);
        auto mWd = W_down.slice(int(k_i), int(tgid.x) * kTileH);
        op_down.run(left_in, mWd, cOut);
    }
    cOut.store(mOut);
}
)METAL";

static const char* kMetal4SplitKvSrc = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// int4 data plane + FP8 UE8M0 scale plane (one scale per 32 elements along dim 0).
// The tensor_blockwise tag is what makes matmul2d apply the scales: with a plain
// tensor<device int4b_format, ...> MPP passes scaleDataType=invalid and the scale plane
// is silently ignored (measured: output == unscaled product).
using rt_q4_e8m0_t = tensor<device int4b_format, dextents<int32_t, 2>, tensor_handle,
                            tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

kernel void rt_m4_splitkv_int4_stage1(
    tensor<device bfloat, dextents<int32_t, 2>> Q [[buffer(0)]],
    rt_q4_e8m0_t K_q [[buffer(1)]],
    rt_q4_e8m0_t V_q [[buffer(2)]],
    device float* PartM [[buffer(3)]],
    device float* PartL [[buffer(4)]],
    tensor<device float, dextents<int32_t, 2>> PartO [[buffer(5)]],
    constant uint4& params [[buffer(6)]],
    constant float& attn_scale [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int kTileM = 16;
    constexpr int kSplitN = 64;
    constexpr int kTileD = 64;

    const uint m_off = tgid.y * kTileM;
    const uint sp = tgid.x;
    const uint M_gqa = params.x;
    const uint D_dim = params.y;
    const uint ctx_len = params.z;  // true context length; keys >= ctx_len are padding
    // Each split owns M_pad rows of partials. Without padding, the 16-row tile of the last
    // M tile (M_gqa % 16 != 0) was stored into the first rows of the next split.
    const uint M_pad = (M_gqa + kTileM - 1) / kTileM * kTileM;

    constexpr auto desc_qk = matmul2d_descriptor(
        kTileM, kSplitN, static_cast<int>(dynamic_extent), false, true, false);
    // V is stored as extents (ctx, D) (dim0 = ctx = reduction axis) so its E8M0 blocks run
    // along the reduced dimension; MPP requires transpose_right for a block-scaled right operand.
    constexpr auto desc_pv = matmul2d_descriptor(
        kTileM, kTileD, kSplitN, false, true, false);

    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    using BfTen = tensor<device bfloat, dextents<int32_t, 2>>;
    using Q4Ten = rt_q4_e8m0_t;

    auto mQ = Q.slice(0, int(m_off));
    auto mK = K_q.slice(0, int(sp * kSplitN));

    auto cS = op_qk.get_destination_cooperative_tensor<BfTen, Q4Ten, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) cS[i] = 0.0f;
    }
    op_qk.run(mQ, mK, cS);

    // Mask padded keys of the last split (exp(-inf - max) = 0 in P and in the row sum).
    #pragma unroll
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            const uint key = sp * kSplitN + uint(idx[0]);
            cS[i] = (key < ctx_len) ? cS[i] * attn_scale : -INFINITY;
        }
    }

    auto rMax = op_qk.get_row_reduction_destination_cooperative_tensor<BfTen, Q4Ten, float>();
    reduce_rows(cS, rMax, reduction_operation::max, reduction_operation_identity<float>::max_identity);

    threadgroup float tg_m[kTileM];
    threadgroup float tg_l[kTileM];
    #pragma unroll
    for (uint16_t i = 0; i < rMax.get_capacity(); ++i) {
        if (rMax.is_valid_element(i)) {
            auto idx = rMax.get_multidimensional_index(i);
            tg_m[idx[0]] = rMax[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto cP = op_qk.get_destination_cooperative_tensor<BfTen, Q4Ten, bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            float p = metal::exp(cS[i] - tg_m[idx[1]]);
            cS[i] = p;
            cP[i] = bfloat(p);
        }
    }

    auto rSum = op_qk.get_row_reduction_destination_cooperative_tensor<BfTen, Q4Ten, float>();
    reduce_rows(cS, rSum, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
    #pragma unroll
    for (uint16_t i = 0; i < rSum.get_capacity(); ++i) {
        if (rSum.is_valid_element(i)) {
            auto idx = rSum.get_multidimensional_index(i);
            tg_l[idx[0]] = rSum[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < kTileM && (m_off + lane) < M_gqa) {
        PartM[sp * M_pad + m_off + lane] = tg_m[lane];
        PartL[sp * M_pad + m_off + lane] = tg_l[lane];
    }

    auto left_p = op_pv.get_left_input_cooperative_tensor<bfloat, int4b_format, float>(cP);
    for (uint d_off = 0; d_off < D_dim; d_off += kTileD) {
        auto mV = V_q.slice(int(sp * kSplitN), int(d_off));
        auto cO = op_pv.get_destination_cooperative_tensor<BfTen, Q4Ten, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cO[i] = 0.0f;
        }
        op_pv.run(left_p, mV, cO);
        auto mPartO = PartO.slice(int(d_off), int(sp * M_pad + m_off));
        cO.store(mPartO);
    }
}

kernel void rt_m4_splitkv_reduce(
    device const float* PartM [[buffer(0)]],
    device const float* PartL [[buffer(1)]],
    device const float* PartO [[buffer(2)]],
    device bfloat* Out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint m_idx [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint D [[threads_per_threadgroup]])
{
    const uint M_gqa = dims.x;
    const uint num_splits = dims.y;
    const uint M_pad = (M_gqa + 15u) / 16u * 16u;  // must match stage 1 (kTileM = 16)
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint sp = 0; sp < num_splits; ++sp) {
        float ms = PartM[sp * M_pad + m_idx];
        float ls = PartL[sp * M_pad + m_idx];
        if (ls > 0.0f) {
            float os = PartO[(sp * M_pad + m_idx) * D + d];
            float mn = max(m, ms);
            float a = metal::exp(m - mn);
            float b = metal::exp(ms - mn);
            l = l * a + ls * b;
            acc = acc * a + os * b;
            m = mn;
        }
    }
    Out[m_idx * D + d] = bfloat(acc / l);
}
)METAL";

static const char* kMetal4GdnSrc = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Metal 4.1 Chunkwise NAX GDN Scan (16-token chunk per dispatch, single simdgroup):
// Q, K: [Dk, C] bfloat16
// V_buf: [C, Dv] bfloat16
// S_in: [Dk, Dv] bfloat16
// G (alpha), Beta: [C] float32
// Out_buf: [C, Dv] float32
kernel void rt_m4_gdn_chunkwise_nax(
    tensor<device bfloat, dextents<int32_t, 2>> Q [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> K [[buffer(1)]],
    device const bfloat* V_buf [[buffer(2)]],
    tensor<device bfloat, dextents<int32_t, 2>> S_in [[buffer(3)]],
    device const float* G [[buffer(4)]],
    device const float* Beta [[buffer(5)]],
    device float* Out_buf [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int kChunk = 16;
    const uint Dv = dims.z;
    const uint c_off = dims.w;

    constexpr auto desc_cc = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
    constexpr auto desc_cd = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc_cc, execution_simdgroup> op_cc;
    matmul2d<desc_cd, execution_simdgroup> op_cd;

    using BfTen = tensor<device bfloat, dextents<int32_t, 2>>;
    auto mQ = Q.slice(0, int(c_off));
    auto mK = K.slice(0, int(c_off));

    auto cQK = op_cc.get_destination_cooperative_tensor<BfTen, BfTen, float>();
    auto cKK = op_cc.get_destination_cooperative_tensor<BfTen, BfTen, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cQK.get_capacity(); ++i) {
        if (cQK.is_valid_element(i)) { cQK[i] = 0.0f; cKK[i] = 0.0f; }
    }
    op_cc.run(mQ, mK, cQK);
    op_cc.run(mK, mK, cKK);

    threadgroup float tg_qk[kChunk * kChunk];
    threadgroup float tg_kk[kChunk * kChunk];
    threadgroup float tg_gam[kChunk];
    #pragma unroll
    for (uint16_t i = 0; i < cQK.get_capacity(); ++i) {
        if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            tg_qk[idx[1] * kChunk + idx[0]] = cQK[i];
            tg_kk[idx[1] * kChunk + idx[0]] = cKK[i];
        }
    }
    if (lane == 0u) {
        float prod = 1.0f;
        for (int t = 0; t < kChunk; ++t) {
            prod *= G[c_off + t];
            tg_gam[t] = prod;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dv_off = 0; dv_off < Dv; dv_off += 32) {
        auto mS = S_in.slice(0, int(dv_off));
        auto cSK = op_cd.get_destination_cooperative_tensor<BfTen, BfTen, float>();
        auto cSQ = op_cd.get_destination_cooperative_tensor<BfTen, BfTen, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cSK.get_capacity(); ++i) {
            if (cSK.is_valid_element(i)) { cSK[i] = 0.0f; cSQ[i] = 0.0f; }
        }
        op_cd.run(mK, mS, cSK);
        op_cd.run(mQ, mS, cSQ);

        threadgroup float tg_sk[kChunk * 32];
        threadgroup float tg_sq[kChunk * 32];
        #pragma unroll
        for (uint16_t i = 0; i < cSK.get_capacity(); ++i) {
            if (cSK.is_valid_element(i)) {
                auto idx = cSK.get_multidimensional_index(i);
                tg_sk[idx[1] * 32 + idx[0]] = cSK[i];
                tg_sq[idx[1] * 32 + idx[0]] = cSQ[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint dv = dv_off + lane;
        if (dv < Dv) {
            float u_col[kChunk];
            for (int i = 0; i < kChunk; ++i) {
                float v_i = float(V_buf[(c_off + i) * Dv + dv]);
                float rhs = Beta[c_off + i] * (v_i - tg_gam[i] * tg_sk[i * 32 + lane]);
                for (int j = 0; j < i; ++j) {
                    float a_ij = (tg_gam[i] / tg_gam[j]) * Beta[c_off + i] * tg_kk[i * kChunk + j];
                    rhs -= a_ij * u_col[j];
                }
                u_col[i] = rhs;

                float out_i = tg_gam[i] * tg_sq[i * 32 + lane];
                for (int j = 0; j <= i; ++j) {
                    out_i += (tg_gam[i] / tg_gam[j]) * tg_qk[i * kChunk + j] * u_col[j];
                }
                Out_buf[(c_off + i) * Dv + dv] = out_i;
            }
        }
    }
}
)METAL";

struct Metal4State {
    bool initialized = false;
    Metal4TensorOpsCaps caps;
    id<MTLDevice> device = nil;
    // MTLTensor kernel arguments are dispatched through the Metal 4 command model
    // (MTL4CommandQueue + MTL4ArgumentTable + MTLResidencySet). See M4Pass below.
    id<MTL4CommandQueue> queue4 = nil;
    id<MTL4CommandAllocator> alloc4 = nil;
    id<MTLComputePipelineState> pso_matmul = nil;
    id<MTLComputePipelineState> pso_moe = nil;
    id<MTLComputePipelineState> pso_splitkv_s1 = nil;
    id<MTLComputePipelineState> pso_splitkv_red = nil;
    id<MTLComputePipelineState> pso_gdn = nil;
};

id<MTLComputePipelineState> compile_fn(id<MTLDevice> dev, MTLCompileOptions* opts, const char* src_cstr,
                                       NSString* fn_name, const char* label, Metal4TensorOpsCaps& caps) {
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:src_cstr];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        const char* msg = err ? [[err localizedDescription] UTF8String] : "compile failed";
        const char* epos = std::strstr(msg, "error:");
        std::fprintf(stderr, "Metal 4.1 %s compile error:\n%s\n", label, msg);
        std::snprintf(caps.error, sizeof(caps.error), "%.250s", epos ? epos : msg);
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        const char* msg = err ? [[err localizedDescription] UTF8String] : "PSO failed";
        const char* epos = std::strstr(msg, "error:");
        std::fprintf(stderr, "Metal 4.1 %s PSO error:\n%s\n", label, msg);
        std::snprintf(caps.error, sizeof(caps.error), "%.250s", epos ? epos : msg);
    }
    return pso;
}

Metal4State& get_state() {
    static Metal4State st;
    if (st.initialized) return st;
    st.initialized = true;
    @autoreleasepool {
        st.device = MTLCreateSystemDefaultDevice();
        if (!st.device) {
            std::snprintf(st.caps.error, sizeof(st.caps.error), "No Metal device");
            return st;
        }
        if (@available(macOS 27.0, *)) {
            st.caps.has_mtl_tensor = [st.device respondsToSelector:@selector(newTensorWithDescriptor:error:)];
        }
        if (!st.caps.has_mtl_tensor) {
            std::snprintf(st.caps.error, sizeof(st.caps.error), "Device lacks MTLTensor (requires macOS 27+)");
            return st;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 27.0, *)) {
            st.queue4 = [st.device newMTL4CommandQueue];
            st.alloc4 = [st.device newCommandAllocator];
            opts.languageVersion = MTLLanguageVersion4_1;
        }
        if (!st.queue4 || !st.alloc4) {
            std::snprintf(st.caps.error, sizeof(st.caps.error), "MTL4 command queue/allocator unavailable");
            return st;
        }
        st.pso_matmul = compile_fn(st.device, opts, kMetal4MatmulSrc, @"rt_m4_block_scaled_int4_matmul", "matmul", st.caps);
        if (!st.pso_matmul) return st;
        st.caps.compiled_4_1 = true;
        st.caps.supported = true;

        st.pso_moe = compile_fn(st.device, opts, kMetal4MoeSrc, @"rt_m4_moe_postfix_swiglu_down", "moe", st.caps);
        NSError* err = nil;
        id<MTLLibrary> skv_lib = [st.device newLibraryWithSource:[NSString stringWithUTF8String:kMetal4SplitKvSrc] options:opts error:&err];
        if (skv_lib) {
            id<MTLFunction> f1 = [skv_lib newFunctionWithName:@"rt_m4_splitkv_int4_stage1"];
            id<MTLFunction> f2 = [skv_lib newFunctionWithName:@"rt_m4_splitkv_reduce"];
            st.pso_splitkv_s1 = f1 ? [st.device newComputePipelineStateWithFunction:f1 error:&err] : nil;
            st.pso_splitkv_red = f2 ? [st.device newComputePipelineStateWithFunction:f2 error:&err] : nil;
        }
        if (!st.pso_splitkv_s1 || !st.pso_splitkv_red) {
            // Previously silent; surface it so a -1.0 bench result is never unexplained.
            std::fprintf(stderr, "Metal 4.1 splitkv compile/PSO error:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "function lookup failed");
        }
        st.pso_gdn = compile_fn(st.device, opts, kMetal4GdnSrc, @"rt_m4_gdn_chunkwise_nax", "gdn", st.caps);
    }
    return st;
}

// One synchronous Metal 4 compute pass.
//
// Why this exists: binding an MTLTensor by writing tensor.gpuResourceID with legacy
// -[MTLComputeCommandEncoder setBytes:atIndex:] yields a null tensor handle in the shader
// (macOS 27.2, measured): reads return 0, get_extent() returns 0, writes are silently
// dropped, the command buffer still reports Completed, and API validation aborts in
// validateComputeFunctionArgumentsCommon. Tensors must be bound through an
// MTL4ArgumentTable (setResource:atBufferIndex:) and made resident with an MTLResidencySet.
//
// MTL4 encoders and argument tables do not retain bound objects, so every pipeline,
// table, tensor and buffer is kept alive in keep_ until the GPU finishes.
class API_AVAILABLE(macos(27.0)) M4Pass {
public:
    explicit M4Pass(Metal4State& st) : st_(st) {
        keep_ = [NSMutableArray array];
        NSError* err = nil;
        MTLResidencySetDescriptor* rd = [[MTLResidencySetDescriptor alloc] init];
        rs_ = [st.device newResidencySetWithDescriptor:rd error:&err];
        cb_ = [st.device newCommandBuffer];
        if (!rs_ || !cb_) {
            fail("MTL4 residency set / command buffer creation failed");
            return;
        }
        [cb_ beginCommandBufferWithAllocator:st.alloc4];
        enc_ = [cb_ computeCommandEncoder];
        if (!enc_) fail("MTL4 compute encoder creation failed");
    }

    id<MTL4ArgumentTable> table(NSUInteger bind_count) {
        MTL4ArgumentTableDescriptor* d = [[MTL4ArgumentTableDescriptor alloc] init];
        d.maxBufferBindCount = bind_count;
        NSError* err = nil;
        id<MTL4ArgumentTable> at = [st_.device newArgumentTableWithDescriptor:d error:&err];
        if (!at) fail("MTL4 argument table creation failed");
        else [keep_ addObject:at];
        return at;
    }

    void tensor(id<MTL4ArgumentTable> at, NSUInteger idx, id<MTLTensor> t) {
        if (!at || !t) { fail("nil tensor binding"); return; }
        [at setResource:t.gpuResourceID atBufferIndex:idx];
        [rs_ addAllocation:t];
        if (t.buffer) [rs_ addAllocation:t.buffer];
        [keep_ addObject:t];
    }

    void buffer(id<MTL4ArgumentTable> at, NSUInteger idx, id<MTLBuffer> b, NSUInteger offset = 0) {
        if (!at || !b) { fail("nil buffer binding"); return; }
        [at setAddress:b.gpuAddress + offset atIndex:idx];
        [rs_ addAllocation:b];
        [keep_ addObject:b];
    }

    // MTL4 argument tables have no setBytes; small constants go through a shared buffer.
    void bytes(id<MTL4ArgumentTable> at, NSUInteger idx, const void* p, size_t n) {
        id<MTLBuffer> b = [st_.device newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
        buffer(at, idx, b, 0);
    }

    // barrier_before: wait for all earlier dispatches in this pass (device-visible writes).
    void dispatch(id<MTLComputePipelineState> pso, id<MTL4ArgumentTable> at, MTLSize tgs, MTLSize tpt,
                  bool barrier_before) {
        if (!ok_ || !pso || !at) { fail("dispatch with nil pipeline/table"); return; }
        if (barrier_before) {
            [enc_ barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [enc_ setComputePipelineState:pso];
        [enc_ setArgumentTable:at];
        [enc_ dispatchThreadgroups:tgs threadsPerThreadgroup:tpt];
        [keep_ addObject:pso];
    }

    // Commits and blocks until the GPU reports completion. Returns false on any error.
    bool submit_and_wait(double timeout_s = 30.0) {
        if (enc_) [enc_ endEncoding];
        if (!cb_) return false;
        [rs_ commit];
        [cb_ useResidencySet:rs_];
        [cb_ endCommandBuffer];
        if (!ok_) {
            [st_.alloc4 reset];
            return false;
        }
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSError* gpu_err = nil;
        MTL4CommitOptions* co = [[MTL4CommitOptions alloc] init];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_err = fb.error;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> bufs[1] = {cb_};
        [st_.queue4 commit:bufs count:1 options:co];
        const long timed_out =
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, int64_t(timeout_s * 1e9)));
        if (timed_out) {
            // The allocator is still in use by the GPU; do not reset it.
            fail("GPU completion timeout");
            return false;
        }
        [st_.alloc4 reset];
        if (gpu_err) {
            fail([[gpu_err localizedDescription] UTF8String]);
            return false;
        }
        return true;
    }

    bool ok() const { return ok_; }
    const char* error() const { return err_; }

private:
    void fail(const char* m) {
        if (ok_) {
            ok_ = false;
            std::snprintf(err_, sizeof(err_), "%s", m ? m : "unknown");
        }
    }
    Metal4State& st_;
    id<MTL4CommandBuffer> cb_ = nil;
    id<MTL4ComputeCommandEncoder> enc_ = nil;
    id<MTLResidencySet> rs_ = nil;
    NSMutableArray* keep_ = nil;
    bool ok_ = true;
    char err_[256] = {0};
};

API_AVAILABLE(macos(27.0))
id<MTLTensor> make_bf16_tensor(id<MTLDevice> dev, NSInteger d0, NSInteger d1, NSError** err) {
    MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
    desc.dataType = MTLTensorDataTypeBFloat16;
    desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0, d1}];
    desc.usage = MTLTensorUsageCompute;
    return [dev newTensorWithDescriptor:desc error:err];
}

API_AVAILABLE(macos(27.0))
id<MTLTensor> make_f32_tensor(id<MTLDevice> dev, NSInteger d0, NSInteger d1, NSError** err) {
    MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
    desc.dataType = MTLTensorDataTypeFloat32;
    desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0, d1}];
    desc.usage = MTLTensorUsageCompute;
    return [dev newTensorWithDescriptor:desc error:err];
}

API_AVAILABLE(macos(27.0))
id<MTLTensor> make_int4_e8m0_tensor(id<MTLDevice> dev, NSInteger d0, NSInteger d1, NSInteger block_k, NSError** err) {
    MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
    desc.dataType = MTLTensorDataTypeInt4;
    desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0, d1}];
    desc.usage = MTLTensorUsageCompute;
    MTLTensorAuxiliaryPlaneDescriptor* scPlane = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
    scPlane.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
    scPlane.blockFactors = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){block_k, 1}];
    MTLTensorAuxiliaryPlaneDescriptorMap* aux = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
    [aux setDescriptor:scPlane forPlane:MTLTensorPlaneTypeScales];
    desc.auxiliaryPlanes = aux;
    return [dev newTensorWithDescriptor:desc error:err];
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t(u >> 16);
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);  // inf/nan
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}


// ---- Host-side int4 + E8M0 packing shared by parity checks -------------------------------
// Logical element (i0, i1) of a rank-2 tensor with extents (d0, d1); i0 is the contiguous
// dimension and the E8M0 block axis (32 elements). vals[i1*d0 + i0] in [-8, 7];
// sc[i1*(d0/32) + i0/32] is a biased exponent (value 2^(e-127)). Two's-complement nibbles,
// low nibble first (measured against matmul2d on macOS 27.2).
API_AVAILABLE(macos(27.0))
void fill_q4_e8m0(id<MTLTensor> t, NSInteger d0, NSInteger d1, const std::vector<int8_t>& vals,
                  const std::vector<uint8_t>& sc) {
    std::vector<uint8_t> packed(size_t(d0 / 2) * size_t(d1), 0);
    for (NSInteger i1 = 0; i1 < d1; ++i1) {
        for (NSInteger i0 = 0; i0 < d0; ++i0) {
            const uint8_t nib = uint8_t(vals[size_t(i1 * d0 + i0)] & 0xF);
            uint8_t& b = packed[size_t(i1 * (d0 / 2) + (i0 >> 1))];
            b |= (i0 & 1) ? uint8_t(nib << 4) : nib;
        }
    }
    MTLTensorExtents* org = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){0, 0}];
    [t replaceSliceOrigin:org
          sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0, d1}]
                withBytes:packed.data()
                  strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, d0}]];
    [t replaceSliceOrigin:org
          sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0 / 32, d1}]
                    plane:MTLTensorPlaneTypeScales
                withBytes:sc.data()
                  strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, d0 / 32}]];
}

float e8m0_to_f32(uint8_t e) { return std::ldexp(1.0f, int(e) - 127); }

float bf16_round(float x);  // defined below

API_AVAILABLE(macos(27.0))
void fill_bf16(id<MTLTensor> t, NSInteger d0, NSInteger d1, const std::vector<uint16_t>& h) {
    MTLTensorExtents* org = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){0, 0}];
    [t replaceSliceOrigin:org
          sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){d0, d1}]
                withBytes:h.data()
                  strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, d0}]];
}

struct SplitKvBuffers {
    id<MTLTensor> partO = nil;
    id<MTLBuffer> partOBuf = nil;
    id<MTLBuffer> partM = nil;
    id<MTLBuffer> partL = nil;
    id<MTLBuffer> out = nil;  // bf16 [M_gqa, D]
};

// Allocates Split-KV scratch/output. storage: Private for benches, Shared for parity readback.
API_AVAILABLE(macos(27.0))
bool make_splitkv_buffers(id<MTLDevice> dev, uint32_t M_gqa, uint32_t D, uint32_t num_splits,
                          MTLResourceOptions storage, SplitKvBuffers& b) {
    NSError* err = nil;
    const uint32_t M_pad = (M_gqa + 15u) / 16u * 16u;  // partial rows per split (kernel kTileM)
    MTLTensorDescriptor* poDesc = [[MTLTensorDescriptor alloc] init];
    poDesc.dataType = MTLTensorDataTypeFloat32;
    poDesc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(D), NSInteger(num_splits * M_pad)}];
    poDesc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(D)}];
    poDesc.usage = MTLTensorUsageCompute;
    poDesc.storageMode = (storage == MTLResourceStorageModeShared) ? MTLStorageModeShared : MTLStorageModePrivate;
    b.partOBuf = [dev newBufferWithLength:sizeof(float) * D * num_splits * M_pad options:storage];
    b.partO = b.partOBuf ? [b.partOBuf newTensorWithDescriptor:poDesc offset:0 error:&err] : nil;
    b.partM = [dev newBufferWithLength:sizeof(float) * num_splits * M_pad options:storage];
    b.partL = [dev newBufferWithLength:sizeof(float) * num_splits * M_pad options:storage];
    b.out = [dev newBufferWithLength:2ull * D * M_gqa options:storage];
    return b.partO && b.partOBuf && b.partM && b.partL && b.out;
}

// Encodes stage 1 + reduce into one pass. params.z carries the true context length ctx.
API_AVAILABLE(macos(27.0))
void encode_splitkv(M4Pass& pass, Metal4State& st, id<MTLTensor> qTen, id<MTLTensor> kTen, id<MTLTensor> vTen,
                    const SplitKvBuffers& b, uint32_t M_gqa, uint32_t D, uint32_t ctx, uint32_t num_splits,
                    bool minkowski_4d) {
    struct { uint32_t x, y, z, w; } params = {M_gqa, D, ctx, minkowski_4d ? 1u : 0u};
    const float attn_scale = 1.0f / std::sqrt(float(D));
    struct { uint32_t x, y; } red_dims = {M_gqa, num_splits};

    id<MTL4ArgumentTable> at1 = pass.table(8);
    pass.tensor(at1, 0, qTen);
    pass.tensor(at1, 1, kTen);
    pass.tensor(at1, 2, vTen);
    pass.buffer(at1, 3, b.partM);
    pass.buffer(at1, 4, b.partL);
    pass.tensor(at1, 5, b.partO);
    pass.bytes(at1, 6, &params, sizeof(params));
    pass.bytes(at1, 7, &attn_scale, sizeof(attn_scale));
    pass.dispatch(st.pso_splitkv_s1, at1, MTLSizeMake(num_splits, (M_gqa + 15) / 16, 1),
                  MTLSizeMake(st.pso_splitkv_s1.threadExecutionWidth, 1, 1), false);

    id<MTL4ArgumentTable> at2 = pass.table(5);
    pass.buffer(at2, 0, b.partM);
    pass.buffer(at2, 1, b.partL);
    pass.buffer(at2, 2, b.partOBuf, b.partO.bufferOffset);
    pass.buffer(at2, 3, b.out);
    pass.bytes(at2, 4, &red_dims, sizeof(red_dims));
    // Stage 2 reads stage-1 partials: barrier between the two dispatches.
    pass.dispatch(st.pso_splitkv_red, at2, MTLSizeMake(M_gqa, 1, 1), MTLSizeMake(D, 1, 1), true);
}

// Deterministic 64-bit LCG for parity data (Knuth MMIX constants).
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }
    int irange(int lo, int hi) { return lo + int(next() % uint32_t(hi - lo + 1)); }  // inclusive
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() & 0xFFFFFF) / float(0x1000000); }
};

float bf16_ulp(float x) {
    const float a = std::fabs(x);
    if (a < 1e-30f) return std::ldexp(1.0f, -133);
    int e;
    std::frexp(a, &e);           // a = f * 2^e, f in [0.5, 1)
    return std::ldexp(1.0f, e - 1 - 7);  // 8 significant bits
}

// One preregistered Split-KV parity case. Writes one report line; returns pass/fail.
// Gates (frozen 2026-11-29 before first run): no NaN; every element within 2 bf16 ulps of a
// precision-matched reference (per-split f32 scores, bf16 P, f32 row sums, same combine as
// the reduce kernel, bf16 output); exact global-softmax error <= 1% of max|ref|; max|ref| >= 0.25.
API_AVAILABLE(macos(27.0))
bool splitkv_parity_case(Metal4State& st, const char* name, uint32_t M, uint32_t D, uint32_t ctx,
                         uint64_t seed, char* line, size_t cap) {
    constexpr uint32_t kSplitN = 64;
    if (D % 32 != 0 || D > st.pso_splitkv_red.maxTotalThreadsPerThreadgroup) {
        std::snprintf(line, cap, "  [SKIP] splitkv %s M=%u D=%u ctx=%u: rejected by host guard (D %% 32, D <= %lu)\n",
                      name, M, D, ctx, (unsigned long)st.pso_splitkv_red.maxTotalThreadsPerThreadgroup);
        return true;
    }
    const uint32_t num_splits = (ctx + kSplitN - 1) / kSplitN;
    const uint32_t ctx_pad = num_splits * kSplitN;
    NSError* err = nil;
    id<MTLTensor> qTen = make_bf16_tensor(st.device, D, M, &err);
    id<MTLTensor> kTen = make_int4_e8m0_tensor(st.device, D, ctx_pad, 32, &err);
    id<MTLTensor> vTen = make_int4_e8m0_tensor(st.device, ctx_pad, D, 32, &err);
    SplitKvBuffers bufs;
    if (!qTen || !kTen || !vTen ||
        !make_splitkv_buffers(st.device, M, D, num_splits, MTLResourceStorageModeShared, bufs)) {
        std::snprintf(line, cap, "  [FAIL] splitkv %s allocation failed\n", name);
        return false;
    }
    Lcg rng(seed);
    std::vector<uint16_t> q_h(size_t(M) * D);
    std::vector<float> q_f(size_t(M) * D);
    for (size_t i = 0; i < q_h.size(); ++i) {
        q_h[i] = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        q_f[i] = bf16_to_f32(q_h[i]);
    }
    // K extents (D, ctx_pad): (d, j) at kv[j*D + d], blocks along D. V extents (ctx_pad, D):
    // (j, d) at vv[d*ctx_pad + j], blocks along ctx. V has a non-zero mean so outputs are O(1).
    // Padded positions hold +7 so a missing mask is detected.
    std::vector<int8_t> kv(size_t(ctx_pad) * D), vv(size_t(D) * ctx_pad);
    std::vector<uint8_t> ks(size_t(ctx_pad) * (D / 32)), vs(size_t(D) * (ctx_pad / 32));
    for (uint32_t j = 0; j < ctx_pad; ++j)
        for (uint32_t d = 0; d < D; ++d) kv[size_t(j) * D + d] = (j >= ctx) ? 7 : int8_t(rng.irange(-8, 7));
    for (uint32_t d = 0; d < D; ++d)
        for (uint32_t j = 0; j < ctx_pad; ++j) vv[size_t(d) * ctx_pad + j] = (j >= ctx) ? 7 : int8_t(rng.irange(-4, 7));
    for (auto& e : ks) e = uint8_t(0x7E + rng.irange(0, 1));  // 0.5 or 1.0
    for (auto& e : vs) e = uint8_t(0x7D + rng.irange(0, 2));  // 0.25 .. 1.0
    fill_bf16(qTen, D, M, q_h);
    fill_q4_e8m0(kTen, D, ctx_pad, kv, ks);
    fill_q4_e8m0(vTen, ctx_pad, D, vv, vs);
    for (size_t i = 0; i < size_t(M) * D; ++i) ((uint16_t*)bufs.out.contents)[i] = 0x7FC0;  // bf16 NaN

    M4Pass pass(st);
    encode_splitkv(pass, st, qTen, kTen, vTen, bufs, M, D, ctx, num_splits, false);
    const bool gpu_ok = pass.submit_and_wait();
    const uint16_t* o_gpu = (const uint16_t*)bufs.out.contents;

    auto kdq = [&](uint32_t j, uint32_t d) { return float(kv[size_t(j) * D + d]) * e8m0_to_f32(ks[size_t(j) * (D / 32) + d / 32]); };
    auto vdq = [&](uint32_t j, uint32_t d) { return float(vv[size_t(d) * ctx_pad + j]) * e8m0_to_f32(vs[size_t(d) * (ctx_pad / 32) + j / 32]); };
    const float scale = 1.0f / std::sqrt(float(D));
    float max_ulps = 0.0f, max_err_exact = 0.0f, ref_max = 0.0f, top1_sum = 0.0f;
    bool any_nan = false;
    std::vector<float> s(ctx);
    std::vector<double> acc_x(D), acc_m(D);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < ctx; ++j) {
            float a = 0.0f;
            for (uint32_t d = 0; d < D; ++d) a += q_f[size_t(m) * D + d] * kdq(j, d);
            s[j] = a * scale;
        }
        // exact (double, global softmax)
        double gmx = -INFINITY;
        for (uint32_t j = 0; j < ctx; ++j) gmx = std::max(gmx, double(s[j]));
        double gl = 0.0, top = 0.0;
        std::fill(acc_x.begin(), acc_x.end(), 0.0);
        for (uint32_t j = 0; j < ctx; ++j) {
            const double pj = std::exp(double(s[j]) - gmx);
            gl += pj; top = std::max(top, pj);
            for (uint32_t d = 0; d < D; ++d) acc_x[d] += pj * vdq(j, d);
        }
        top1_sum += float(top / gl);
        // mimic: per split f32 max/sum, bf16 P into PV, same combine as reduce
        float cm = -INFINITY, cl = 0.0f;
        std::vector<float> cacc(D, 0.0f), os(D);
        for (uint32_t sp = 0; sp < num_splits; ++sp) {
            const uint32_t j0 = sp * kSplitN, j1 = std::min(ctx, j0 + kSplitN);
            float ms = -INFINITY;
            for (uint32_t j = j0; j < j1; ++j) ms = std::max(ms, s[j]);
            float ls = 0.0f;
            std::fill(os.begin(), os.end(), 0.0f);
            for (uint32_t j = j0; j < j1; ++j) {
                const float pj = std::exp(s[j] - ms);
                ls += pj;
                const float pb = bf16_round(pj);
                for (uint32_t d = 0; d < D; ++d) os[d] += pb * vdq(j, d);
            }
            if (ls > 0.0f) {
                const float mn = std::max(cm, ms);
                const float a = std::exp(cm - mn), b = std::exp(ms - mn);
                cl = cl * a + ls * b;
                for (uint32_t d = 0; d < D; ++d) cacc[d] = cacc[d] * a + os[d] * b;
                cm = mn;
            }
        }
        for (uint32_t d = 0; d < D; ++d) {
            const float ex = float(acc_x[d] / gl);
            const float mi = bf16_round(cacc[d] / cl);
            const float g = bf16_to_f32(o_gpu[size_t(m) * D + d]);
            if (std::isnan(g)) { any_nan = true; continue; }
            ref_max = std::max(ref_max, std::fabs(ex));
            max_err_exact = std::max(max_err_exact, std::fabs(g - ex));
            max_ulps = std::max(max_ulps, std::fabs(g - mi) / bf16_ulp(mi));
        }
    }
    const float rel = ref_max > 0.0f ? max_err_exact / ref_max : INFINITY;
    const bool ok = gpu_ok && !any_nan && max_ulps <= 2.0f && rel <= 1e-2f && ref_max >= 0.25f;
    std::snprintf(line, cap,
                  "  [%s] splitkv %s M=%u D=%u ctx=%u splits=%u max_ulp_vs_mimic=%.2f exact_rel=%.3g max|ref|=%.3g mean_top1_p=%.3f (gpu=%s%s)\n",
                  ok ? "PASS" : "FAIL", name, M, D, ctx, num_splits, max_ulps, rel, ref_max, top1_sum / float(M),
                  gpu_ok ? "ok" : pass.error(), any_nan ? ", NaN/unwritten" : "");
    return ok;
}

float bf16_round(float x) { return bf16_to_f32(f32_to_bf16_rne(x)); }

}  // namespace

Metal4TensorOpsCaps rt_metal4_probe() {
    return get_state().caps;
}

double rt_metal4_bench_block_scaled_int4(uint32_t M, uint32_t N, uint32_t K, uint32_t block_k) {
    if (block_k != 32) return -4.0;  // MTLTensor E8M0 scale planes require block factor 32
    Metal4State& st = get_state();
    if (!st.caps.supported || !st.pso_matmul) return -1.0;
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            NSError* err = nil;
            id<MTLTensor> qTen = make_bf16_tensor(st.device, NSInteger(K), NSInteger(M), &err);
            id<MTLTensor> kTen = make_int4_e8m0_tensor(st.device, NSInteger(K), NSInteger(N), NSInteger(block_k), &err);
            id<MTLTensor> cTen = make_f32_tensor(st.device, NSInteger(N), NSInteger(M), &err);
            if (!qTen || !kTen || !cTen) return -2.0;

            const auto t0 = std::chrono::steady_clock::now();
            M4Pass pass(st);
            id<MTL4ArgumentTable> at = pass.table(3);
            pass.tensor(at, 0, qTen);
            pass.tensor(at, 1, kTen);
            pass.tensor(at, 2, cTen);
            pass.dispatch(st.pso_matmul, at, MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1),
                          MTLSizeMake(st.pso_matmul.threadExecutionWidth * 4, 1, 1), false);
            if (!pass.submit_and_wait()) {
                std::fprintf(stderr, "int4 matmul bench: %s\n", pass.error());
                return -5.0;
            }
            return elapsed_ms(t0);
        }
    }
    return -1.0;
}

double rt_metal4_bench_moe_postfix(uint32_t M, uint32_t H, uint32_t I, uint32_t block_k) {
    if (block_k != 32) return -4.0;  // MTLTensor E8M0 scale planes require block factor 32
    Metal4State& st = get_state();
    if (!st.caps.supported || !st.pso_moe) return -1.0;
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            NSError* err = nil;
            id<MTLTensor> xTen = make_bf16_tensor(st.device, NSInteger(H), NSInteger(M), &err);
            id<MTLTensor> wgTen = make_int4_e8m0_tensor(st.device, NSInteger(H), NSInteger(I), NSInteger(block_k), &err);
            id<MTLTensor> wuTen = make_int4_e8m0_tensor(st.device, NSInteger(H), NSInteger(I), NSInteger(block_k), &err);
            id<MTLTensor> wdTen = make_int4_e8m0_tensor(st.device, NSInteger(I), NSInteger(H), NSInteger(block_k), &err);
            id<MTLTensor> outTen = make_f32_tensor(st.device, NSInteger(H), NSInteger(M), &err);
            if (!xTen || !wgTen || !wuTen || !wdTen || !outTen) return -2.0;

            const auto t0 = std::chrono::steady_clock::now();
            M4Pass pass(st);
            id<MTL4ArgumentTable> at = pass.table(6);
            pass.tensor(at, 0, xTen);
            pass.tensor(at, 1, wgTen);
            pass.tensor(at, 2, wuTen);
            pass.tensor(at, 3, wdTen);
            pass.tensor(at, 4, outTen);
            pass.bytes(at, 5, &I, sizeof(I));
            pass.dispatch(st.pso_moe, at, MTLSizeMake((H + 31) / 32, (M + 15) / 16, 1),
                          MTLSizeMake(st.pso_moe.threadExecutionWidth, 1, 1), false);
            if (!pass.submit_and_wait()) {
                std::fprintf(stderr, "moe postfix bench: %s\n", pass.error());
                return -5.0;
            }
            return elapsed_ms(t0);
        }
    }
    return -1.0;
}

double rt_metal4_bench_splitkv(uint32_t M_gqa, uint32_t ctx, uint32_t D, uint32_t block_k, bool minkowski_4d) {
    if (block_k != 32) return -4.0;  // MTLTensor E8M0 scale planes require block factor 32
    Metal4State& st = get_state();
    if (!st.caps.supported || !st.pso_splitkv_s1 || !st.pso_splitkv_red) return -1.0;
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            constexpr uint32_t kSplitN = 64;
            const uint32_t num_splits = (ctx + kSplitN - 1) / kSplitN;
            const uint32_t ctx_pad = num_splits * kSplitN;
            NSError* err = nil;
            id<MTLTensor> qTen = make_bf16_tensor(st.device, NSInteger(D), NSInteger(M_gqa), &err);
            id<MTLTensor> kTen = make_int4_e8m0_tensor(st.device, NSInteger(D), NSInteger(ctx_pad), NSInteger(block_k), &err);
            // V layout (ctx_pad, D): E8M0 scale blocks span 32 tokens of one head channel.
            id<MTLTensor> vTen = make_int4_e8m0_tensor(st.device, NSInteger(ctx_pad), NSInteger(D), NSInteger(block_k), &err);

            if (!qTen || !kTen || !vTen) return -2.0;
            SplitKvBuffers bufs;
            if (!make_splitkv_buffers(st.device, M_gqa, D, num_splits, MTLResourceStorageModePrivate, bufs)) return -3.0;

            const auto t0 = std::chrono::steady_clock::now();
            M4Pass pass(st);
            encode_splitkv(pass, st, qTen, kTen, vTen, bufs, M_gqa, D, ctx, num_splits, minkowski_4d);

            if (!pass.submit_and_wait()) {
                std::fprintf(stderr, "split-kv bench: %s\n", pass.error());
                return -5.0;
            }
            return elapsed_ms(t0);
        }
    }
    return -1.0;
}

double rt_metal4_bench_gdn_chunkwise(uint32_t C, uint32_t Dk, uint32_t Dv) {
    Metal4State& st = get_state();
    if (!st.caps.supported || !st.pso_gdn) return -1.0;
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            NSError* err = nil;
            id<MTLTensor> qTen = make_bf16_tensor(st.device, NSInteger(Dk), NSInteger(C), &err);
            id<MTLTensor> kTen = make_bf16_tensor(st.device, NSInteger(Dk), NSInteger(C), &err);
            id<MTLTensor> sTen = make_bf16_tensor(st.device, NSInteger(Dk), NSInteger(Dv), &err);
            if (!qTen || !kTen || !sTen) return -2.0;
            id<MTLBuffer> vBuf = [st.device newBufferWithLength:2ull * C * Dv options:MTLResourceStorageModePrivate];
            id<MTLBuffer> gBuf = [st.device newBufferWithLength:sizeof(float) * C options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bBuf = [st.device newBufferWithLength:sizeof(float) * C options:MTLResourceStorageModePrivate];
            id<MTLBuffer> outBuf = [st.device newBufferWithLength:sizeof(float) * C * Dv options:MTLResourceStorageModePrivate];
            if (!vBuf || !gBuf || !bBuf || !outBuf) return -3.0;

            const auto t0 = std::chrono::steady_clock::now();
            M4Pass pass(st);
            for (uint32_t c_off = 0; c_off < C; c_off += 16) {
                struct { uint32_t x, y, z, w; } dims = {C, Dk, Dv, c_off};
                id<MTL4ArgumentTable> at = pass.table(8);
                pass.tensor(at, 0, qTen);
                pass.tensor(at, 1, kTen);
                pass.buffer(at, 2, vBuf);
                pass.tensor(at, 3, sTen);
                pass.buffer(at, 4, gBuf);
                pass.buffer(at, 5, bBuf);
                pass.buffer(at, 6, outBuf);
                pass.bytes(at, 7, &dims, sizeof(dims));
                // The legacy path used one encoder per chunk (serialized); keep chunks ordered.
                pass.dispatch(st.pso_gdn, at, MTLSizeMake(1, 1, 1),
                              MTLSizeMake(st.pso_gdn.threadExecutionWidth, 1, 1), c_off != 0);
            }
            if (!pass.submit_and_wait()) {
                std::fprintf(stderr, "gdn bench: %s\n", pass.error());
                return -5.0;
            }
            return elapsed_ms(t0);
        }
    }
    return -1.0;
}

// ---- Resident Split-KV decode session (throughput harness) --------------------------------
// Inputs are uploaded once. Call i reads Q from ping-pong buffer i%2 and writes its output into
// buffer (i+1)%2 (the bf16 output [G, D] of one KV head has the same memory layout as that head's
// Q tensor (D, G)), so chained calls are truly dependent, as layers are inside a step graph.
struct M4SplitKvSession {
    uint32_t Hq = 0, Hkv = 0, D = 0, ctx = 0, G = 0, num_splits = 0, ctx_pad = 0;
    std::vector<id<MTLTensor>> k, v;            // per KV head
    std::vector<SplitKvBuffers> part;           // per KV head (partials; .out unused)
    id<MTLBuffer> qo[2] = {nil, nil};           // ping-pong, each Hkv * G * D bf16
    std::vector<id<MTLTensor>> qview[2];        // per head, aliasing qo[p]
    std::vector<id<MTL4ArgumentTable>> at_s1[2], at_red[2];  // [parity][head]
    id<MTLResidencySet> rs = nil;
    NSMutableArray* keep = nil;
    std::vector<uint16_t> q_init;
    uint32_t last_n = 0;
};

namespace {
API_AVAILABLE(macos(27.0))
void m4_session_upload_q(M4SplitKvSession* S, uint32_t parity, const uint16_t* q) {
    std::memcpy(S->qo[parity].contents, q, size_t(S->Hq) * S->D * 2);
}
}  // namespace

M4SplitKvSession* rt_metal4_splitkv_session_create(uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t ctx,
                                                   const uint16_t* q_bf16, const int8_t* k_vals,
                                                   const uint8_t* k_scales, const int8_t* v_vals,
                                                   const uint8_t* v_scales, char* err_buf, uint32_t err_cap) {
    auto fail = [&](const char* m) -> M4SplitKvSession* {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", m);
        return nullptr;
    };
    Metal4State& st = get_state();
    if (!st.caps.supported || !st.pso_splitkv_s1 || !st.pso_splitkv_red) return fail("Split-KV pipelines unavailable");
    if (Hkv == 0 || Hq % Hkv != 0) return fail("Hq must be a multiple of Hkv");
    if (D % 32 != 0 || D > st.pso_splitkv_red.maxTotalThreadsPerThreadgroup) return fail("D must be a multiple of 32 and <= reduce max threads");
    if (ctx == 0) return fail("ctx must be > 0");
    if (@available(macOS 27.0, *)) {
        auto* S = new M4SplitKvSession();
        S->Hq = Hq; S->Hkv = Hkv; S->D = D; S->ctx = ctx; S->G = Hq / Hkv;
        S->num_splits = (ctx + 63) / 64;
        S->ctx_pad = S->num_splits * 64;
        S->keep = [NSMutableArray array];
        S->q_init.assign(q_bf16, q_bf16 + size_t(Hq) * D);
        NSError* err = nil;
        S->rs = [st.device newResidencySetWithDescriptor:[[MTLResidencySetDescriptor alloc] init] error:&err];
        if (!S->rs) { delete S; return fail("residency set creation failed"); }
        const uint32_t kb_in = (ctx + 31) / 32;  // caller's V scale rows
        for (uint32_t h = 0; h < Hkv; ++h) {
            id<MTLTensor> kt = make_int4_e8m0_tensor(st.device, D, S->ctx_pad, 32, &err);
            id<MTLTensor> vt = make_int4_e8m0_tensor(st.device, S->ctx_pad, D, 32, &err);
            if (!kt || !vt) { delete S; return fail("K/V tensor allocation failed"); }
            std::vector<int8_t> kv(size_t(S->ctx_pad) * D, 0), vv(size_t(D) * S->ctx_pad, 0);
            std::vector<uint8_t> ks(size_t(S->ctx_pad) * (D / 32), 0x7F), vs(size_t(D) * (S->ctx_pad / 32), 0x7F);
            for (uint32_t j = 0; j < ctx; ++j)
                for (uint32_t d = 0; d < D; ++d) {
                    kv[size_t(j) * D + d] = k_vals[(size_t(h) * ctx + j) * D + d];
                    vv[size_t(d) * S->ctx_pad + j] = v_vals[(size_t(h) * ctx + j) * D + d];
                }
            for (uint32_t j = 0; j < ctx; ++j)
                for (uint32_t b = 0; b < D / 32; ++b) ks[size_t(j) * (D / 32) + b] = k_scales[(size_t(h) * ctx + j) * (D / 32) + b];
            for (uint32_t d = 0; d < D; ++d)
                for (uint32_t b = 0; b < kb_in; ++b) vs[size_t(d) * (S->ctx_pad / 32) + b] = v_scales[(size_t(h) * kb_in + b) * D + d];
            fill_q4_e8m0(kt, D, S->ctx_pad, kv, ks);
            fill_q4_e8m0(vt, S->ctx_pad, D, vv, vs);
            S->k.push_back(kt);
            S->v.push_back(vt);
            SplitKvBuffers b;
            if (!make_splitkv_buffers(st.device, S->G, D, S->num_splits, MTLResourceStorageModePrivate, b)) {
                delete S; return fail("partials allocation failed");
            }
            S->part.push_back(b);
            [S->rs addAllocation:kt]; [S->rs addAllocation:vt];
            [S->rs addAllocation:b.partOBuf]; [S->rs addAllocation:b.partM]; [S->rs addAllocation:b.partL];
            [S->keep addObject:kt]; [S->keep addObject:vt]; [S->keep addObject:b.partOBuf];
            [S->keep addObject:b.partO]; [S->keep addObject:b.partM]; [S->keep addObject:b.partL];
        }
        for (int p = 0; p < 2; ++p) {
            S->qo[p] = [st.device newBufferWithLength:size_t(Hq) * D * 2 options:MTLResourceStorageModeShared];
            if (!S->qo[p]) { delete S; return fail("q/out buffer allocation failed"); }
            [S->rs addAllocation:S->qo[p]];
            [S->keep addObject:S->qo[p]];
            for (uint32_t h = 0; h < Hkv; ++h) {
                MTLTensorDescriptor* qd = [[MTLTensorDescriptor alloc] init];
                qd.dataType = MTLTensorDataTypeBFloat16;
                qd.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(D), NSInteger(S->G)}];
                qd.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(D)}];
                qd.usage = MTLTensorUsageCompute;
                qd.storageMode = MTLStorageModeShared;
                id<MTLTensor> qt = [S->qo[p] newTensorWithDescriptor:qd offset:size_t(h) * S->G * D * 2 error:&err];
                if (!qt) { delete S; return fail("q view tensor creation failed"); }
                S->qview[p].push_back(qt);
                [S->rs addAllocation:qt];
                [S->keep addObject:qt];
            }
        }
        // Constant inputs and argument tables are built once; their bindings never change.
        struct { uint32_t x, y, z, w; } params = {S->G, D, ctx, 0u};
        const float attn_scale = 1.0f / std::sqrt(float(D));
        struct { uint32_t x, y; } red_dims = {S->G, S->num_splits};
        id<MTLBuffer> pB = [st.device newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sB = [st.device newBufferWithBytes:&attn_scale length:sizeof(attn_scale) options:MTLResourceStorageModeShared];
        id<MTLBuffer> rB = [st.device newBufferWithBytes:&red_dims length:sizeof(red_dims) options:MTLResourceStorageModeShared];
        [S->rs addAllocation:pB]; [S->rs addAllocation:sB]; [S->rs addAllocation:rB];
        [S->keep addObject:pB]; [S->keep addObject:sB]; [S->keep addObject:rB];
        for (int p = 0; p < 2; ++p) {
            for (uint32_t h = 0; h < Hkv; ++h) {
                MTL4ArgumentTableDescriptor* ad = [[MTL4ArgumentTableDescriptor alloc] init];
                ad.maxBufferBindCount = 8;
                id<MTL4ArgumentTable> a1 = [st.device newArgumentTableWithDescriptor:ad error:&err];
                ad.maxBufferBindCount = 5;
                id<MTL4ArgumentTable> a2 = [st.device newArgumentTableWithDescriptor:ad error:&err];
                if (!a1 || !a2) { delete S; return fail("argument table creation failed"); }
                const SplitKvBuffers& b = S->part[h];
                [a1 setResource:S->qview[p][h].gpuResourceID atBufferIndex:0];
                [a1 setResource:S->k[h].gpuResourceID atBufferIndex:1];
                [a1 setResource:S->v[h].gpuResourceID atBufferIndex:2];
                [a1 setAddress:b.partM.gpuAddress atIndex:3];
                [a1 setAddress:b.partL.gpuAddress atIndex:4];
                [a1 setResource:b.partO.gpuResourceID atBufferIndex:5];
                [a1 setAddress:pB.gpuAddress atIndex:6];
                [a1 setAddress:sB.gpuAddress atIndex:7];
                [a2 setAddress:b.partM.gpuAddress atIndex:0];
                [a2 setAddress:b.partL.gpuAddress atIndex:1];
                [a2 setAddress:b.partOBuf.gpuAddress + b.partO.bufferOffset atIndex:2];
                [a2 setAddress:S->qo[1 - p].gpuAddress + size_t(h) * S->G * D * 2 atIndex:3];
                [a2 setAddress:rB.gpuAddress atIndex:4];
                S->at_s1[p].push_back(a1);
                S->at_red[p].push_back(a2);
                [S->keep addObject:a1]; [S->keep addObject:a2];
            }
        }
        [S->rs commit];
        m4_session_upload_q(S, 0, S->q_init.data());
        return S;
    }
    return fail("macOS 27 required");
}

int rt_metal4_splitkv_session_reset_q(M4SplitKvSession* S) {
    if (!S) return -1;
    if (@available(macOS 27.0, *)) {
        m4_session_upload_q(S, 0, S->q_init.data());
        S->last_n = 0;
        return 0;
    }
    return -1;
}

int rt_metal4_splitkv_session_run(M4SplitKvSession* S, uint32_t n_calls, double* gpu_ms, char* err_buf, uint32_t err_cap) {
    if (!S || n_calls == 0) return -1;
    Metal4State& st = get_state();
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            // Each run starts from parity 0; chained runs therefore need an even n to keep
            // the latest output there, which is not required for timing.
            id<MTL4CommandBuffer> cb = [st.device newCommandBuffer];
            [cb beginCommandBufferWithAllocator:st.alloc4];
            [cb useResidencySet:S->rs];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const MTLSize tpt1 = MTLSizeMake(st.pso_splitkv_s1.threadExecutionWidth, 1, 1);
            const MTLSize tg1 = MTLSizeMake(S->num_splits, (S->G + 15) / 16, 1);
            for (uint32_t i = 0; i < n_calls; ++i) {
                const uint32_t p = i & 1u;
                if (i > 0) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [enc setComputePipelineState:st.pso_splitkv_s1];
                for (uint32_t h = 0; h < S->Hkv; ++h) {  // heads are independent: no barrier between
                    [enc setArgumentTable:S->at_s1[p][h]];
                    [enc dispatchThreadgroups:tg1 threadsPerThreadgroup:tpt1];
                }
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                [enc setComputePipelineState:st.pso_splitkv_red];
                for (uint32_t h = 0; h < S->Hkv; ++h) {
                    [enc setArgumentTable:S->at_red[p][h]];
                    [enc dispatchThreadgroups:MTLSizeMake(S->G, 1, 1) threadsPerThreadgroup:MTLSizeMake(S->D, 1, 1)];
                }
            }
            [enc endEncoding];
            [cb endCommandBuffer];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block NSError* gpu_err = nil;
            __block double span = 0.0;
            MTL4CommitOptions* co = [[MTL4CommitOptions alloc] init];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gpu_err = fb.error;
                span = (fb.GPUEndTime - fb.GPUStartTime) * 1e3;
                dispatch_semaphore_signal(sem);
            }];
            id<MTL4CommandBuffer> bufs[1] = {cb};
            [st.queue4 commit:bufs count:1 options:co];
            if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, int64_t(60e9)))) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "GPU timeout");
                return -2;
            }
            [st.alloc4 reset];
            if (gpu_err) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", [[gpu_err localizedDescription] UTF8String]);
                return -3;
            }
            if (gpu_ms) *gpu_ms = span;
            S->last_n = n_calls;
            return 0;
        }
    }
    return -1;
}

int rt_metal4_splitkv_session_read(M4SplitKvSession* S, uint16_t* out_bf16) {
    if (!S || S->last_n == 0) return -1;
    if (@available(macOS 27.0, *)) {
        std::memcpy(out_bf16, S->qo[S->last_n & 1u].contents, size_t(S->Hq) * S->D * 2);
        return 0;
    }
    return -1;
}

void rt_metal4_splitkv_session_destroy(M4SplitKvSession* S) { delete S; }

int rt_metal4_verify_parity(char* report_buf, uint32_t report_cap) {
    Metal4State& st = get_state();
    if (!st.caps.supported) {
        std::snprintf(report_buf, report_cap, "Metal 4.1 unsupported");
        return 0;
    }
    int all_ok = 1;
    size_t pos = 0;
    auto append = [&](const char* fmt, auto... args) {
        if (pos < report_cap) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wformat-security"
            int n = std::snprintf(report_buf + pos, report_cap - pos, fmt, args...);
#pragma clang diagnostic pop
            if (n > 0) pos += size_t(n);
        }
    };
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            // 1. Parity: int4 + E8M0 matmul2d (M=16, N=32, K=64, block_k=32)
            {
                const uint32_t M = 16, N = 32, K = 64, bk = 32;
                NSError* err = nil;
                id<MTLTensor> qTen = make_bf16_tensor(st.device, K, M, &err);
                id<MTLTensor> kTen = make_int4_e8m0_tensor(st.device, K, N, bk, &err);
                MTLTensorDescriptor* cDesc = [[MTLTensorDescriptor alloc] init];
                cDesc.dataType = MTLTensorDataTypeFloat32;
                cDesc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(N), NSInteger(M)}];
                cDesc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(N)}];
                cDesc.usage = MTLTensorUsageCompute;
                cDesc.storageMode = MTLStorageModeShared;
                id<MTLBuffer> cBuf = [st.device newBufferWithLength:sizeof(float) * M * N options:MTLResourceStorageModeShared];
                for (uint32_t i = 0; i < M * N; ++i) ((float*)cBuf.contents)[i] = -999.0f;
                id<MTLTensor> cTen = [cBuf newTensorWithDescriptor:cDesc offset:0 error:&err];
                if (!qTen || !kTen || !cTen) {
                    append("  [FAIL] matmul2d tensor nil: q=%d k=%d c=%d err=%s\n",
                           qTen != nil, kTen != nil, cTen != nil,
                           err ? [[err localizedDescription] UTF8String] : "none");
                    all_ok = 0;
                    return 0;
                }
                std::vector<uint16_t> q_h(M * K);
                std::vector<float> q_f(M * K);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t k = 0; k < K; ++k) {
                        float v = 0.25f * float((int((m * 7 + k * 3) % 11) - 5));
                        q_h[m * K + k] = f32_to_bf16(v);
                        q_f[m * K + k] = bf16_to_f32(q_h[m * K + k]);
                    }
                }
                std::vector<uint8_t> k_p(N * (K / 2), 0);
                std::vector<int8_t> k_i(N * K);
                std::vector<uint8_t> sc(N * (K / bk), 0x7F);
                for (uint32_t n = 0; n < N; ++n) {
                    sc[n * (K / bk) + 1] = 0x80;  // 2.0 on second block
                    for (uint32_t k = 0; k < K; ++k) {
                        int8_t qv = int8_t(((n * 5 + k * 3) % 13) - 6);
                        k_i[n * K + k] = qv;
                        uint8_t nib = uint8_t(qv & 0xF);
                        if ((k & 1u) == 0u) k_p[n * (K / 2) + (k >> 1)] |= nib;
                        else k_p[n * (K / 2) + (k >> 1)] |= uint8_t(nib << 4);
                    }
                }
                MTLTensorExtents* org = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){0, 0}];
                [qTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(K), NSInteger(M)}] withBytes:q_h.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(K)}]];
                [kTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(K), NSInteger(N)}] withBytes:k_p.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(K)}]];
                [kTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(K / bk), NSInteger(N)}] plane:MTLTensorPlaneTypeScales withBytes:sc.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(K / bk)}]];

                M4Pass pass(st);
                id<MTL4ArgumentTable> at = pass.table(3);
                pass.tensor(at, 0, qTen);
                pass.tensor(at, 1, kTen);
                pass.tensor(at, 2, cTen);
                pass.dispatch(st.pso_matmul, at, MTLSizeMake(1, 1, 1),
                              MTLSizeMake(st.pso_matmul.threadExecutionWidth * 4, 1, 1), false);
                const bool gpu_ok = pass.submit_and_wait();

                const float* c_gpu = (const float*)cBuf.contents;
                float max_err = 0.0f, ref_max = 0.0f;
                uint32_t bad_m = 0, bad_n = 0;
                float bad_ref = 0.0f, ref0 = 0.0f;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float ref = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            float s = (k < bk) ? 1.0f : 2.0f;
                            ref += q_f[m * K + k] * (float(k_i[n * K + k]) * s);
                        }
                        if (m == 0 && n == 0) ref0 = ref;
                        ref_max = std::max(ref_max, std::fabs(ref));
                        float err_mn = std::fabs(c_gpu[m * N + n] - ref);
                        if (err_mn > max_err) { max_err = err_mn; bad_m = m; bad_n = n; bad_ref = ref; }
                    }
                }
                if (max_err == 0.0f) bad_ref = ref0;  // no mismatching element: report [0,0]
                const bool ok = gpu_ok && (max_err < 1e-2f);
                if (!ok) all_ok = 0;
                append("  [%s] matmul2d(int4+E8M0) max_err=%.6f max|ref|=%.4f (gpu=%s | gpu[0]=%.4f ref[0]=%.4f | gpu[%u,%u]=%.4f ref=%.4f)\n",
                       ok ? "PASS" : "FAIL", max_err, ref_max, gpu_ok ? "ok" : pass.error(), c_gpu[0], ref0,
                       bad_m, bad_n, c_gpu[bad_m * N + bad_n], bad_ref);
            }

            // 2. Parity: MoE postfix Gate+Up -> SwiGLU -> Down (M=16, H=64, I=64; int4 + E8M0)
            // Precision contract of the kernel: gate/up land in bf16 cooperative tensors, the
            // SwiGLU product is stored as bf16, Down accumulates in f32. The "mimic" reference
            // rounds at exactly those points; the exact-f32 reference is reported for context.
            // Gate (preset before first run): max_err <= 1% of max|ref_mimic|, no NaN.
            if (st.pso_moe) {
                const uint32_t M = 16, H = 64, I = 64;
                NSError* err = nil;
                id<MTLTensor> xTen = make_bf16_tensor(st.device, H, M, &err);
                id<MTLTensor> wgTen = make_int4_e8m0_tensor(st.device, H, I, 32, &err);
                id<MTLTensor> wuTen = make_int4_e8m0_tensor(st.device, H, I, 32, &err);
                id<MTLTensor> wdTen = make_int4_e8m0_tensor(st.device, I, H, 32, &err);
                MTLTensorDescriptor* oDesc = [[MTLTensorDescriptor alloc] init];
                oDesc.dataType = MTLTensorDataTypeFloat32;
                oDesc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(H), NSInteger(M)}];
                oDesc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(H)}];
                oDesc.usage = MTLTensorUsageCompute;
                oDesc.storageMode = MTLStorageModeShared;
                id<MTLBuffer> oBuf = [st.device newBufferWithLength:sizeof(float) * M * H options:MTLResourceStorageModeShared];
                for (uint32_t i = 0; i < M * H; ++i) ((float*)oBuf.contents)[i] = NAN;
                id<MTLTensor> oTen = oBuf ? [oBuf newTensorWithDescriptor:oDesc offset:0 error:&err] : nil;
                if (!xTen || !wgTen || !wuTen || !wdTen || !oTen) {
                    append("  [FAIL] moe_postfix tensor allocation failed\n");
                    all_ok = 0;
                } else {
                    // X[m][h]
                    std::vector<uint16_t> x_h(M * H);
                    std::vector<float> x_f(M * H);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t h = 0; h < H; ++h) {
                            x_h[m * H + h] = f32_to_bf16(0.125f * float(int((m * 3 + h * 5) % 9) - 4));
                            x_f[m * H + h] = bf16_to_f32(x_h[m * H + h]);
                        }
                    // Gate/Up: extents (H, I): element (h, i) at vals[i*H + h]; blocks along H.
                    // Down:    extents (I, H): element (i, h) at vals[h*I + i]; blocks along I.
                    std::vector<int8_t> wg(I * H), wu(I * H), wd(H * I);
                    std::vector<uint8_t> sg(I * (H / 32)), su(I * (H / 32)), sd(H * (I / 32));
                    for (uint32_t i = 0; i < I; ++i)
                        for (uint32_t h = 0; h < H; ++h) {
                            wg[i * H + h] = int8_t(int((i * 7 + h * 3) % 15) - 7);
                            wu[i * H + h] = int8_t(int((i * 5 + h * 11) % 13) - 6);
                        }
                    for (uint32_t h = 0; h < H; ++h)
                        for (uint32_t i = 0; i < I; ++i) wd[h * I + i] = int8_t(int((h * 3 + i * 7) % 11) - 5);
                    for (uint32_t r = 0; r < I; ++r)
                        for (uint32_t b = 0; b < H / 32; ++b) {
                            sg[r * (H / 32) + b] = uint8_t(0x7B + (r + b) % 3);      // 1/16 .. 1/4
                            su[r * (H / 32) + b] = uint8_t(0x7B + (r * 2 + b) % 3);
                        }
                    for (uint32_t r = 0; r < H; ++r)
                        for (uint32_t b = 0; b < I / 32; ++b) sd[r * (I / 32) + b] = uint8_t(0x7C + (r + b) % 2);
                    fill_bf16(xTen, H, M, x_h);
                    fill_q4_e8m0(wgTen, H, I, wg, sg);
                    fill_q4_e8m0(wuTen, H, I, wu, su);
                    fill_q4_e8m0(wdTen, I, H, wd, sd);

                    M4Pass pass(st);
                    id<MTL4ArgumentTable> at = pass.table(6);
                    pass.tensor(at, 0, xTen);
                    pass.tensor(at, 1, wgTen);
                    pass.tensor(at, 2, wuTen);
                    pass.tensor(at, 3, wdTen);
                    pass.tensor(at, 4, oTen);
                    pass.bytes(at, 5, &I, sizeof(I));
                    pass.dispatch(st.pso_moe, at, MTLSizeMake((H + 31) / 32, (M + 15) / 16, 1),
                                  MTLSizeMake(st.pso_moe.threadExecutionWidth, 1, 1), false);
                    const bool gpu_ok = pass.submit_and_wait();

                    const float* o_gpu = (const float*)oBuf.contents;
                    float max_err = 0.0f, max_err_exact = 0.0f, ref_max = 0.0f;
                    bool any_nan = false;
                    std::vector<float> hm(I), he(I);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t i = 0; i < I; ++i) {
                            float g = 0.0f, u = 0.0f;
                            for (uint32_t h = 0; h < H; ++h) {
                                const float xv = x_f[m * H + h];
                                g += xv * float(wg[i * H + h]) * e8m0_to_f32(sg[i * (H / 32) + h / 32]);
                                u += xv * float(wu[i * H + h]) * e8m0_to_f32(su[i * (H / 32) + h / 32]);
                            }
                            const float ge = g / (1.0f + std::exp(-g)) * u;
                            const float gb = bf16_round(g), ub = bf16_round(u);
                            he[i] = ge;
                            hm[i] = bf16_round(gb / (1.0f + std::exp(-gb)) * ub);
                        }
                        for (uint32_t h = 0; h < H; ++h) {
                            float om = 0.0f, oe = 0.0f;
                            for (uint32_t i = 0; i < I; ++i) {
                                const float w = float(wd[h * I + i]) * e8m0_to_f32(sd[h * (I / 32) + i / 32]);
                                om += hm[i] * w;
                                oe += he[i] * w;
                            }
                            const float gv = o_gpu[m * H + h];
                            if (std::isnan(gv)) any_nan = true;
                            ref_max = std::max(ref_max, std::fabs(om));
                            max_err = std::max(max_err, std::fabs(gv - om));
                            max_err_exact = std::max(max_err_exact, std::fabs(gv - oe));
                        }
                    }
                    const float rel = ref_max > 0.0f ? max_err / ref_max : INFINITY;
                    const bool ok = gpu_ok && !any_nan && rel <= 1e-2f;
                    if (!ok) all_ok = 0;
                    append("  [%s] moe_postfix(int4+E8M0) max_err=%.6g rel_err=%.3g max|ref|=%.4g exact_f32_err=%.6g (gpu=%s%s)\n",
                           ok ? "PASS" : "FAIL", max_err, rel, ref_max, max_err_exact,
                           gpu_ok ? "ok" : pass.error(), any_nan ? ", NaN/unwritten" : "");
                }
            }

            // 3. Parity: 2-stage Split-KV shape sweep (preregistered 2026-11-29; gates in
            // splitkv_parity_case). C3/C4 are the Qwen3.6Cyber decode shape (GQA group 8, D=256).
            if (st.pso_splitkv_s1 && st.pso_splitkv_red) {
                struct Case { const char* name; uint32_t M, D, ctx; };
                const Case cases[] = {
                    {"C1", 16, 128, 192}, {"C2", 16, 128, 150}, {"C3", 8, 256, 1},
                    {"C4", 8, 256, 4100}, {"C5", 12, 128, 200}, {"C6", 40, 128, 333},
                    {"C7", 16, 96, 130},
                };
                uint64_t seed = 1;
                for (const Case& c : cases) {
                    char line[320];
                    if (!splitkv_parity_case(st, c.name, c.M, c.D, c.ctx, seed++, line, sizeof(line))) all_ok = 0;
                    append("%s", line);
                }
            }

            // 4. Parity: GDN Chunkwise NAX (C=16, Dk=64, Dv=32)
            if (st.pso_gdn) {
                const uint32_t C = 16, Dk = 64, Dv = 32;
                NSError* err = nil;
                id<MTLTensor> qTen = make_bf16_tensor(st.device, Dk, C, &err);
                id<MTLTensor> kTen = make_bf16_tensor(st.device, Dk, C, &err);
                id<MTLTensor> sTen = make_bf16_tensor(st.device, Dk, Dv, &err);
                std::vector<uint16_t> q_h(C * Dk), k_h(C * Dk), v_h(C * Dv), s_h(Dv * Dk);
                std::vector<float> q_f(C * Dk), k_f(C * Dk), v_f(C * Dv), s_f(Dv * Dk), g_f(C), b_f(C);
                for (uint32_t i = 0; i < C * Dk; ++i) {
                    q_h[i] = f32_to_bf16(0.05f * float((int(i % 9) - 4)));
                    q_f[i] = bf16_to_f32(q_h[i]);
                    k_h[i] = f32_to_bf16(0.04f * float((int((i * 3) % 7) - 3)));
                    k_f[i] = bf16_to_f32(k_h[i]);
                }
                for (uint32_t i = 0; i < C * Dv; ++i) {
                    v_h[i] = f32_to_bf16(0.1f * float((int(i % 5) - 2)));
                    v_f[i] = bf16_to_f32(v_h[i]);
                }
                for (uint32_t i = 0; i < Dv * Dk; ++i) {
                    s_h[i] = f32_to_bf16(0.02f * float((int(i % 7) - 3)));
                    s_f[i] = bf16_to_f32(s_h[i]);
                }
                for (uint32_t t = 0; t < C; ++t) {
                    g_f[t] = 0.9f;
                    b_f[t] = 0.15f;
                }
                MTLTensorExtents* org = [[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){0, 0}];
                [qTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(Dk), NSInteger(C)}] withBytes:q_h.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(Dk)}]];
                [kTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(Dk), NSInteger(C)}] withBytes:k_h.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(Dk)}]];
                [sTen replaceSliceOrigin:org sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){NSInteger(Dk), NSInteger(Dv)}] withBytes:s_h.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:(const NSInteger[]){1, NSInteger(Dk)}]];
                id<MTLBuffer> vBuf = [st.device newBufferWithBytes:v_h.data() length:2 * v_h.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> gBuf = [st.device newBufferWithBytes:g_f.data() length:4 * g_f.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBuf = [st.device newBufferWithBytes:b_f.data() length:4 * b_f.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> outBuf = [st.device newBufferWithLength:4 * C * Dv options:MTLResourceStorageModeShared];
                // NaN sentinel: an unwritten output can never pass.
                for (uint32_t i = 0; i < C * Dv; ++i) ((float*)outBuf.contents)[i] = NAN;
                struct { uint32_t x, y, z, w; } dims = {C, Dk, Dv, 0};

                M4Pass pass(st);
                id<MTL4ArgumentTable> at = pass.table(8);
                pass.tensor(at, 0, qTen);
                pass.tensor(at, 1, kTen);
                pass.buffer(at, 2, vBuf);
                pass.tensor(at, 3, sTen);
                pass.buffer(at, 4, gBuf);
                pass.buffer(at, 5, bBuf);
                pass.buffer(at, 6, outBuf);
                pass.bytes(at, 7, &dims, sizeof(dims));
                pass.dispatch(st.pso_gdn, at, MTLSizeMake(1, 1, 1),
                              MTLSizeMake(st.pso_gdn.threadExecutionWidth, 1, 1), false);
                const bool gpu_ok = pass.submit_and_wait();

                const float* o_gpu = (const float*)outBuf.contents;
                std::vector<float> S_cpu = s_f;
                float max_err = 0.0f, ref_max = 0.0f, zero_err = 0.0f;
                bool any_nan = false;
                for (uint32_t t = 0; t < C; ++t) {
                    for (uint32_t dv = 0; dv < Dv; ++dv) {
                        float sk = 0.0f;
                        for (uint32_t dk = 0; dk < Dk; ++dk) {
                            S_cpu[dv * Dk + dk] *= g_f[t];
                            sk += S_cpu[dv * Dk + dk] * k_f[t * Dk + dk];
                        }
                        float delta = b_f[t] * (v_f[t * Dv + dv] - sk);
                        float o_ref = 0.0f;
                        for (uint32_t dk = 0; dk < Dk; ++dk) {
                            S_cpu[dv * Dk + dk] += delta * k_f[t * Dk + dk];
                            o_ref += S_cpu[dv * Dk + dk] * q_f[t * Dk + dk];
                        }
                        const float g = o_gpu[t * Dv + dv];
                        if (std::isnan(g)) any_nan = true;
                        ref_max = std::max(ref_max, std::fabs(o_ref));
                        max_err = std::max(max_err, std::fabs(g - o_ref));
                    }
                }
                zero_err = ref_max;  // error an all-zero output would have
                // The reference outputs are small (|ref| ~ 1e-2), so an absolute 2e-2 bound alone
                // cannot distinguish a correct kernel from a kernel that wrote zeros. Require the
                // error to also be < 1% of max|ref|, i.e. 100x below the all-zero error.
                const float rel_err = ref_max > 0.0f ? max_err / ref_max : INFINITY;
                const bool ok = gpu_ok && !any_nan && (max_err < 2e-2f) && (rel_err < 1e-2f);
                if (!ok) all_ok = 0;
                append("  [%s] gdn_chunkwise_nax max_err=%.6g rel_err=%.3g max|ref|=%.6g all-zero_err=%.6g (gpu=%s%s)\n",
                       ok ? "PASS" : "FAIL", max_err, rel_err, ref_max, zero_err,
                       gpu_ok ? "ok" : pass.error(), any_nan ? ", unwritten/NaN output" : "");
            }
        }
    }
    return all_ok;
}

}  // namespace rt

extern "C" {
int rt_m4_ffi_probe(char* err_buf, uint32_t err_cap) {
    auto caps = rt::rt_metal4_probe();
    if (err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", caps.error);
    }
    return caps.supported ? 1 : 0;
}

double rt_m4_ffi_bench_int4_matmul(uint32_t M, uint32_t N, uint32_t K, uint32_t block_k) {
    return rt::rt_metal4_bench_block_scaled_int4(M, N, K, block_k);
}

double rt_m4_ffi_bench_moe_postfix(uint32_t M, uint32_t H, uint32_t I, uint32_t block_k) {
    return rt::rt_metal4_bench_moe_postfix(M, H, I, block_k);
}

double rt_m4_ffi_bench_splitkv(uint32_t M_gqa, uint32_t ctx, uint32_t D, uint32_t block_k, int minkowski_4d) {
    return rt::rt_metal4_bench_splitkv(M_gqa, ctx, D, block_k, minkowski_4d != 0);
}

double rt_m4_ffi_bench_gdn_chunkwise(uint32_t C, uint32_t Dk, uint32_t Dv) {
    return rt::rt_metal4_bench_gdn_chunkwise(C, Dk, Dv);
}

int rt_m4_ffi_verify_parity(char* report_buf, uint32_t report_cap) {
    return rt::rt_metal4_verify_parity(report_buf, report_cap);
}
}
