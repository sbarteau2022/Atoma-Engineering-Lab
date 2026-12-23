//! The device record the MLX tests plan on.
//!
//! Provenance: written in this repository, packet INT-2, 2026-12-22.

use om_engine_ir::substrate::{Accelerator, AcceleratorKind};

/// A stated working set for [`om_server::mlx::plan_sourced`], which reads the
/// two byte figures only. It is a test input, not a device anyone probed, and
/// it states no largest buffer.
pub fn stated(working_set_bytes: u64) -> Accelerator {
    Accelerator {
        kind: AcceleratorKind::MlxCpu,
        unified_memory: true,
        working_set_bytes: Some(working_set_bytes),
        max_buffer_bytes: None,
        name: None,
    }
}
