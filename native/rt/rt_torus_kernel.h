// Provenance: packet T-K1, ONE_MIND.md §8.4.12.
//
// RunningQ::push and RunningQ::readout (crates/om-torus/src/kernel.rs) for a
// batch of sequences, one Metal compute pipeline. The host quantizes f64 with
// the body of om_fixed::cordic::from_f64. Every product runs on the device in
// integers. Overflow is a named refusal and does not change that sequence.

#ifndef RT_TORUS_KERNEL_H
#define RT_TORUS_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RT_TORUS_OK = 0,
    RT_TORUS_OVERFLOW = 1,
    RT_TORUS_EMPTY = 2,
    RT_TORUS_DEGREE = 3,
    RT_TORUS_INPUT = 4,
    RT_TORUS_METAL = 5
};

typedef struct rt_torus_pipeline rt_torus_pipeline;

// The word the status code names: "ok", "overflow", "empty", "degree",
// "input", "metal". Unknown codes name themselves "unknown".
const char* rt_torus_status_name(int32_t status);

// cordic.rs from_f64 (lines 134-143), after kernel.rs q (lines 276-281):
// not finite or |x| >= 2^32 is RT_TORUS_OVERFLOW. Otherwise round half away
// from zero and write the Q32.31 raw word.
int32_t rt_torus_quantize(double x, int64_t* raw);

// Compiles the .metal source at `metal_path` into one compute pipeline.
// On failure returns RT_TORUS_METAL and writes the reason into `err`.
int32_t rt_torus_pipeline_create(const char* metal_path, rt_torus_pipeline** out, char* err,
                                 size_t err_cap);

void rt_torus_pipeline_destroy(rt_torus_pipeline* pipeline);

// MTLComputePipelineState maxTotalThreadsPerThreadgroup. Not a constant.
uint32_t rt_torus_pipeline_max_threads(const rt_torus_pipeline* pipeline);

// Push one key into each sequence. `state` is batch * (2*width + 2) raw
// Q32.31 words, width = 2*degree+1, layout z[width], s[width], w, wv.
// `leak` is ρ in [0, 1). A per-sequence refusal is written to `status` and
// that sequence's words are left as they were. `nanos`, when not null, is the
// host wait around that launch; it is not a claim.
int32_t rt_torus_push(rt_torus_pipeline* pipeline, uint32_t degree, double leak, uint32_t batch,
                      int64_t* state, const double* weight, const double* phase, const double* value,
                      int32_t* status, uint64_t* nanos);

// Readout at `phase`. Writes one raw word per sequence when the status is ok.
// Does not change `state` (the buffer is read back so a clobber is visible).
int32_t rt_torus_readout(rt_torus_pipeline* pipeline, uint32_t degree, double eps, uint32_t batch,
                         int64_t* state, const double* phase, int64_t* raw_out, int32_t* status,
                         uint64_t* nanos);

#ifdef __cplusplus
}
#endif

#endif
