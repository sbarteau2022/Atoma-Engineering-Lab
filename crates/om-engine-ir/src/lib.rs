//! The facts the engine crates share (ONE_MIND.md §3.3): what a model is
//! ([`model`]), what a machine is ([`substrate`]), and what a kernel is
//! ([`kernel`]).
//!
//! Seven crates read these types. They are not in `om-ir`, because the harness
//! and memory crates depend on that and read none of them. Types and their
//! encodings only: a decision over these facts belongs to the crate that takes
//! it. No JSON lives here (gate G-BND-1). A string is a display label or an
//! architecture id the device states; every op is an enum.
//!
//! Provenance: written in this repository; the modules moved here from `om-ir`
//! on 2026-12-23.

/// Declares an enum and all that is known of each variant from one row, so a
/// variant cannot be missing from `ALL` or have no name. The number is what a
/// receipt, a digest or the probe holds; two rows with one do not compile.
/// Exported for `om_intel::RuleId`.
#[macro_export]
macro_rules! listed {
    ($(#[$doc:meta])+ $name:ident {
        $($(#[$row:meta])* $variant:ident = $number:literal, $text:literal;)+
    }) => {
        $(#[$doc])+
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u16)]
        pub enum $name {
            $($(#[$row])* $variant = $number,)+
        }

        impl $name {
            /// Every variant, in the order of its rows.
            pub const ALL: &'static [$name] = &[$($name::$variant,)+];

            pub const fn name(self) -> &'static str {
                match self {
                    $($name::$variant => $text,)+
                }
            }
        }
    };
}

pub mod fact;
pub mod ids;
pub mod kernel;
pub mod model;
pub mod substrate;
