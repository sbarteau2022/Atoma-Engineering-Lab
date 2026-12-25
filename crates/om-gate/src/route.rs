//! What an edge says of its routes: their classes and who each opens to.
//!
//! Provenance: written in this repository (2026-12-24, packet GATE). No
//! source file is carried.

use crate::policy::Role;
use std::fmt;

/// The most classes an edge may have: one bit each in a [`RouteMask`].
pub const MAX_CLASSES: usize = 16;

/// The classes of one edge's routes. Every path an edge serves, and every
/// path it does not know, has exactly one class; the edge says which.
///
/// An edge that must never serve everyone names a type with no value as its
/// [`Route::NoGate`], and then has no way to write it down:
///
/// ```
/// use om_gate::{Role, Route};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Class { Public, Read }
///
/// impl Route for Class {
///     const EDGE: &'static str = "an-edge";
///     const ALL: &'static [Class] = &[Class::Public, Class::Read];
///     type NoGate = std::convert::Infallible;
///     fn word(self) -> &'static str {
///         match self { Class::Public => "public", Class::Read => "read" }
///     }
///     fn public(self) -> bool { self == Class::Public }
///     fn opens_to(self, _: Role) -> bool { true }
/// }
/// ```
///
/// ```compile_fail,E0271
/// use om_gate::{Admitted, Route};
/// use std::convert::Infallible;
/// fn past_the_gate<C: Route<NoGate = Infallible>>() -> Admitted<C, ()> {
///     Admitted::ungated((), &())
/// }
/// ```
///
/// ```compile_fail,E0308
/// use om_gate::{Gate, Route};
/// use std::convert::Infallible;
/// fn open<C: Route<NoGate = Infallible>>(log: &std::path::Path) {
///     let _ = Gate::<C>::open_to_all(&(), log);
/// }
/// ```
pub trait Route: Copy + Eq + fmt::Debug + Send + Sync + 'static {
    /// The edge's name, as its policy and its log hold it.
    const EDGE: &'static str;

    /// Every class. A class's tag in the records is its place here, from 1,
    /// so a class is added at the end and none is moved.
    const ALL: &'static [Self];

    /// What the edge shows to say that it serves everyone: a type only the
    /// edge's own crate can make a value of. `std::convert::Infallible` for
    /// an edge that is never open.
    type NoGate;

    /// The class's name in the policy.
    fn word(self) -> &'static str;

    /// Admitted with no credential, and nothing of the request read.
    fn public(self) -> bool;

    /// Whether a principal of `role` may use it. Not asked of a public one.
    fn opens_to(self, role: Role) -> bool;
}

/// The tag of `class`: its place in [`Route::ALL`], from 1. `None` for a
/// class the edge left out of that list.
pub(crate) fn tag_of<C: Route>(class: C) -> Option<u8> {
    let at = C::ALL.iter().position(|c| *c == class)?;
    u8::try_from(at + 1).ok()
}

/// A set of route classes: bit `n - 1` is tag `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteMask(pub(crate) u16);

impl RouteMask {
    /// The classes of `C` that `pick` takes.
    pub(crate) fn of<C: Route>(pick: impl Fn(C) -> bool) -> RouteMask {
        let picked = C::ALL.iter().take(MAX_CLASSES).enumerate();
        RouteMask(picked.fold(0, |m, (i, c)| if pick(*c) { m | 1 << i } else { m }))
    }

    /// The first `classes` classes.
    pub(crate) fn first(classes: usize) -> RouteMask {
        RouteMask(u16::try_from((1u32 << classes.min(MAX_CLASSES)) - 1).unwrap_or(u16::MAX))
    }

    pub(crate) fn holds(self, tag: u8) -> bool {
        (1..=MAX_CLASSES as u8).contains(&tag) && self.0 & (1 << (tag - 1)) != 0
    }

    pub(crate) fn shares(self, other: RouteMask) -> bool {
        self.0 & other.0 != 0
    }

    pub(crate) fn within(self, other: RouteMask) -> bool {
        self.0 & !other.0 == 0
    }
}
