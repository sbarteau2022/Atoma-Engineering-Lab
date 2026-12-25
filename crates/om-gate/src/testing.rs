//! What this crate's unit tests share: an edge with four classes and an open
//! form, its principals, and a folder of a test's own.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; the edge
//! and its principals 2026-12-25, packet GATE).

use crate::{CredentialDigest, Gate, Principals, Role, Route};
use om_ir::digest::hex;
use om_ir::OmError;
use std::path::{Path, PathBuf};

pub(crate) const TOKEN: &[u8] = b"0123456789abcdef0123456789abcdef";
/// The tokens of the viewer and the owner of [`people`].
pub(crate) const VIEWER: &[u8] = b"a-viewer's-token-0123456789abcdef";
pub(crate) const OWNER: &[u8] = b"an-owner's-token-0123456789abcdef";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Health,
    Describe,
    Generate,
    Unknown,
    /// Left out of [`Route::ALL`], as a new class somebody forgot to list.
    Forgotten,
}

/// That the test edge may serve everyone.
pub(crate) struct Said;

impl Route for Class {
    const EDGE: &'static str = "test-edge";
    const ALL: &'static [Class] = &[
        Class::Health,
        Class::Describe,
        Class::Generate,
        Class::Unknown,
    ];
    type NoGate = Said;

    fn word(self) -> &'static str {
        match self {
            Class::Health => "health",
            Class::Describe => "describe",
            Class::Generate => "generate",
            Class::Unknown => "unknown",
            Class::Forgotten => "forgotten",
        }
    }

    fn public(self) -> bool {
        self == Class::Health
    }

    fn opens_to(self, role: Role) -> bool {
        self == Class::Describe || role != Role::Viewer
    }
}

pub(crate) fn bearer(token: &[u8]) -> Vec<u8> {
    [b"Bearer ", token].concat()
}

/// A principals file's text for these.
pub(crate) fn file_of(lines: &[(Role, &str, &[u8])]) -> String {
    let line = |(role, name, token): &(Role, &str, &[u8])| {
        let digest = CredentialDigest::of(token).digest();
        format!("{} {name} {}\n", role.word(), hex(&digest.0))
    };
    let lines: String = lines.iter().map(line).collect();
    format!("{}\n{lines}", crate::FILE_HEADER)
}

/// The holder of [`TOKEN`] alone, an operator.
pub(crate) fn one() -> Principals {
    Principals::parse(file_of(&[(Role::Operator, "ci", TOKEN)]).as_bytes()).unwrap()
}

/// One principal of each role. The file's order is not the names' order.
pub(crate) fn people() -> Principals {
    let lines = file_of(&[
        (Role::Viewer, "wall", VIEWER),
        (Role::Operator, "ci", TOKEN),
        (Role::Owner, "stand-in", OWNER),
    ]);
    Principals::parse(lines.as_bytes()).unwrap()
}

/// The test edge's gate for [`one`].
pub(crate) fn gated(log: &Path) -> Result<Gate<Class>, OmError> {
    Gate::open(&one(), log)
}

/// The test edge's gate that lets everyone past.
pub(crate) fn for_all(log: &Path) -> Result<Gate<Class>, OmError> {
    Gate::open_to_all(&Said, log)
}

/// A folder of this test's own, removed when it is dropped.
pub(crate) struct Dir(pub(crate) PathBuf);

impl Dir {
    pub(crate) fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("om-gate-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
