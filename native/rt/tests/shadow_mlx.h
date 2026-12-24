// Provenance: written in this repository, 2026-12-24, for check S1 of the om-engine-sys crate audit.
// The MLX executor for shadow.cpp: the small checkpoint and settings of tests/test_mlx_step_program.cpp, unchanged.
#pragma once
#define main step_program_main
#include "tests/test_mlx_step_program.cpp"
#undef main

namespace shadow_mlx {
template <class Setup>
Setup setup() {
    static Open open(write_checkpoint(11));
    Setup s;
    s.model = open.model;
    s.mlx = true;
    s.make = [](const rt_pool_desc& p, rt_complete_fn cb, void* ctx, rt_error* err) {
        rt_pool_desc q = p;
        q.executor = RT_EXECUTOR_MLX;
        return rt_engine_create_mlx_conv(&open.m, &open.w, &open.cv, &open.st, &q, cb, ctx, err);
    };
    return s;
}
}  // namespace shadow_mlx
