//! Who may ask this server: its route classes, in front of the gate it shares
//! with the other edges ([`om_gate`]).
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1, card
//! evidence/review/sec-r22.txt; the gate itself moved to `om-gate` on
//! 2026-12-25, packet GATE). No source file is carried.
//!
//! What the gate does, what its log holds and what neither does is said there.
//! With a [`Gate`] in the server's configuration no handler reads a body
//! before it was asked: they take [`Admitted`] and nothing else.
//!
//! | Class | Paths | Open to |
//! |---|---|---|
//! | health | `/healthz` | everyone |
//! | describe | `/v1/engine`, `/v1/models` | viewer, operator, owner |
//! | generate | `/v1/generate`, `/v1/completions`, `/v1/chat/completions` | operator, owner |
//! | unknown | every other path | operator, owner, and then a 404 |
//!
//! No route is for an owner alone. One object is: `engine.working_memory` of
//! `/v1/engine` grows with everyone's requests, so an operator and a viewer
//! read there that it is withheld (packet AIN-8).
//!
//! Of this server besides:
//!
//! - It does not hide the token on the way: TLS on the listener does
//!   ([`crate::tls`], SEC-7). A clear-text listener that other machines reach
//!   is refused unless it was asked for by name.
//! - An answer carries its frame's number, which tells a caller how many came
//!   before. A refusal that was counted and not recorded is a 429 and carries
//!   none.
//! - The principals of one server share its engine and its stores. Roles
//!   separate what may be asked, not what an answer or the time it takes may
//!   tell of another's. Cached prompt prefixes are the exception: each is
//!   reused by the principal that filled it and by no other (finding SRV-1).

use om_gate::{Role, Route};
use om_ir::OmError;
use std::path::Path;

/// This server's gate: its principals or everyone, and its log.
pub type Gate = om_gate::Gate<RouteClass>;

/// A request a handler of this server may read. An admission by another
/// edge's gate is none here.
pub type Admitted<R> = om_gate::Admitted<RouteClass, R>;

/// What a path is for. Every path has exactly one class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteClass {
    Health,
    Describe,
    Generate,
    /// Every path the server does not know. Gated like the rest, so that a
    /// route added without a class is refused to a viewer and not open.
    Unknown,
}

impl RouteClass {
    pub fn of(path: &str) -> RouteClass {
        match path {
            "/healthz" => RouteClass::Health,
            "/v1/engine" | "/v1/models" => RouteClass::Describe,
            "/v1/generate" | "/v1/completions" | "/v1/chat/completions" => RouteClass::Generate,
            _ => RouteClass::Unknown,
        }
    }
}

impl Route for RouteClass {
    const EDGE: &'static str = "om-server";
    /// A class is added at the end.
    const ALL: &'static [RouteClass] = &[
        RouteClass::Health,
        RouteClass::Describe,
        RouteClass::Generate,
        RouteClass::Unknown,
    ];
    type NoGate = NoGate;

    fn word(self) -> &'static str {
        match self {
            RouteClass::Health => "health",
            RouteClass::Describe => "describe",
            RouteClass::Generate => "generate",
            RouteClass::Unknown => "unknown",
        }
    }

    fn public(self) -> bool {
        self == RouteClass::Health
    }

    fn opens_to(self, role: Role) -> bool {
        match (self, role) {
            (RouteClass::Health | RouteClass::Describe, _) => true,
            (RouteClass::Generate | RouteClass::Unknown, Role::Viewer) => false,
            (RouteClass::Generate | RouteClass::Unknown, Role::Operator | Role::Owner) => true,
        }
    }
}

/// That this server may serve everyone. Only this module makes one, and no
/// function gives it away, so no other program can pass a request by the gate:
///
/// ```compile_fail,E0603
/// let said = om_server::auth::NoGate(());
/// ```
#[derive(Debug)]
pub struct NoGate(());

/// The gate of `--auth-log` alone: everyone is served and each is recorded.
pub fn open_to_all(log: &Path) -> Result<Gate, OmError> {
    Gate::open_to_all(&NoGate(()), log)
}

/// The request of a server that was given no gate.
pub(crate) fn ungated<R>(request: R) -> Admitted<R> {
    Admitted::ungated(request, &NoGate(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every path the listener routes has a class, and every other path is
    /// `Unknown`, which a gate with principals holds.
    #[test]
    fn auth_classes_cover_the_routes() {
        for (path, class) in [
            ("/healthz", RouteClass::Health),
            ("/v1/engine", RouteClass::Describe),
            ("/v1/models", RouteClass::Describe),
            ("/v1/generate", RouteClass::Generate),
            ("/v1/completions", RouteClass::Generate),
            ("/v1/chat/completions", RouteClass::Generate),
            ("/healthz/", RouteClass::Unknown),
            ("/HEALTHZ", RouteClass::Unknown),
            ("//healthz", RouteClass::Unknown),
            ("/v1/generate/", RouteClass::Unknown),
            ("*", RouteClass::Unknown),
            ("", RouteClass::Unknown),
        ] {
            assert_eq!(RouteClass::of(path), class, "{path:?}");
        }
    }
}
