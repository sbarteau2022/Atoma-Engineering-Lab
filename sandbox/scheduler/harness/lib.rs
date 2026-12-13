// Intake IR-A-SCHED-01, stage I2: mounts of unchanged sandbox copies. Not source.
// Each mounted file keeps its source path under ../src/ and is never edited.
#[rustfmt::skip]
#[path = "../src/cordic.rs"]
pub mod cordic;
#[rustfmt::skip]
#[path = "../src/cordic_tables.rs"]
mod cordic_tables;

#[rustfmt::skip]
#[path = "rt_mount.rs"]
pub mod rt;
