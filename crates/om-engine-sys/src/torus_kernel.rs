//! Provenance: packet T-K1, ONE_MIND.md §8.4.12.
//!
//! C entry points of `native/rt/rt_torus_kernel.h`. Compiled only with
//! `--features torus-kernel`, which is not a default feature. `lib.rs`
//! declares the module behind that feature; no Rust code in the workspace
//! calls these functions. A default `cargo test -p om-engine-sys` does not
//! build this module and does not need the Metal shader.

use std::ffi::{c_char, c_void};

/// `RT_TORUS_OK`.
pub const OK: i32 = 0;
/// `RT_TORUS_OVERFLOW`. The state is unchanged.
pub const OVERFLOW: i32 = 1;
/// `RT_TORUS_EMPTY`.
pub const EMPTY: i32 = 2;
/// `RT_TORUS_DEGREE`.
pub const DEGREE: i32 = 3;
/// `RT_TORUS_INPUT`.
pub const INPUT: i32 = 4;
/// `RT_TORUS_METAL`.
pub const METAL: i32 = 5;

extern "C" {
    pub fn rt_torus_status_name(status: i32) -> *const c_char;
    pub fn rt_torus_quantize(x: f64, raw: *mut i64) -> i32;
    pub fn rt_torus_pipeline_create(
        metal_path: *const c_char,
        out: *mut *mut c_void,
        err: *mut c_char,
        err_cap: usize,
    ) -> i32;
    pub fn rt_torus_pipeline_destroy(pipeline: *mut c_void);
    pub fn rt_torus_pipeline_max_threads(pipeline: *const c_void) -> u32;
    pub fn rt_torus_push(
        pipeline: *mut c_void,
        degree: u32,
        leak: f64,
        batch: u32,
        state: *mut i64,
        weight: *const f64,
        phase: *const f64,
        value: *const f64,
        status: *mut i32,
        nanos: *mut u64,
    ) -> i32;
    pub fn rt_torus_readout(
        pipeline: *mut c_void,
        degree: u32,
        eps: f64,
        batch: u32,
        state: *mut i64,
        phase: *const f64,
        raw_out: *mut i64,
        status: *mut i32,
        nanos: *mut u64,
    ) -> i32;
}
