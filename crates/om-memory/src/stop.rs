//! Provenance: written in this repository (2026-12-29, finding MEM-1).
//!
//! The places between the steps of a write where a test kills the process. In
//! a build that is not the crate's own unit tests this does nothing.

#[cfg(not(test))]
pub(crate) fn point() {}

#[cfg(test)]
pub(crate) use tests::point;

#[cfg(test)]
mod tests;
