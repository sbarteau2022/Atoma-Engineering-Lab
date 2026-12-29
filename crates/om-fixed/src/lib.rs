//! Q32.31 arithmetic and CORDIC (ONE_MIND.md §3.3, packet P6-01).
//!
//! Provenance: written in this repository (packet P6-01). The module `cordic`
//! carries the Q32.31 CORDIC of `sbarteau2022/Rust-TS-Tokio-Inference-Engine`
//! at `e2ef7dc524` (`src/cordic.rs`); its own Provenance names the lines.
//!
//! Used by `om-regulator`, `om-torus` and `om-server`.
//!
//! The data type [`om_ir::q32::Q32_31`] stays in `om-ir`. The functions
//! that lived in `om-regulator` moved here with the same bodies. Circular
//! [`cordic::sin`], [`cordic::cos`] and [`cordic::atan2`] are the source
//! cordic's pi-unit functions, named in radians. No torus constant lives here.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod cordic;
