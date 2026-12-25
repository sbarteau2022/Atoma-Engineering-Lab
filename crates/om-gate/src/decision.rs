//! What a request showed, what was decided, and the record of it.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; version
//! 2 on 2026-12-24, packet GATE). No source file is carried.

use crate::policy::{printable, CredentialDigest, MAX_TOKEN_BYTES};
use crate::wire::Reader;
use om_ir::digest::Digest32;
use om_ir::OmError;

pub const DECISION_MAGIC: &[u8; 16] = b"om-edge-decision";
pub const DECISION_VERSION: u16 = 2;
pub const MAX_DECISION_BYTES: usize = 158;

const SCHEME: &[u8] = b"Bearer";

/// The `Authorization` field values of one request.
#[derive(Clone, Copy)]
pub enum Shown<'a> {
    Absent,
    One(&'a [u8]),
    Many,
}

/// What a request showed, reduced at once. Never the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presented {
    None,
    Malformed,
    TooLong,
    Bearer(CredentialDigest),
    /// The route is public, so nothing was read. A client that sends its key
    /// for some other service to an open route leaves no trace of it here.
    Unread,
}

/// `Bearer`, compared without case, one space, and one or more printable
/// characters. A value too long to be a token is not hashed.
pub fn presented(shown: Shown<'_>) -> Presented {
    let value = match shown {
        Shown::Absent => return Presented::None,
        Shown::Many => return Presented::Malformed,
        Shown::One(v) => v,
    };
    if value.len() > SCHEME.len() + 1 + MAX_TOKEN_BYTES {
        return Presented::TooLong;
    }
    let Some((scheme, rest)) = value.split_at_checked(SCHEME.len()) else {
        return Presented::Malformed;
    };
    match rest.split_first() {
        Some((b' ', token))
            if scheme.eq_ignore_ascii_case(SCHEME)
                && !token.is_empty()
                && token.iter().all(printable) =>
        {
            Presented::Bearer(CredentialDigest::of(token))
        }
        _ => Presented::Malformed,
    }
}

/// Who an admitted request is, as the log names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Anonymous,
    /// The principal with this credential in the log's policy.
    Principal(CredentialDigest),
}

/// Why a request is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DenyCause {
    NoCredential = 1,
    MalformedCredential = 2,
    CredentialTooLong = 3,
    WrongCredential = 4,
    /// A principal's credential, on a route its role does not open.
    RoleMayNot = 5,
}

impl DenyCause {
    pub const ALL: [DenyCause; 5] = [
        DenyCause::NoCredential,
        DenyCause::MalformedCredential,
        DenyCause::CredentialTooLong,
        DenyCause::WrongCredential,
        DenyCause::RoleMayNot,
    ];

    pub fn words(self) -> &'static str {
        match self {
            DenyCause::NoCredential => "this route needs an Authorization: Bearer credential",
            DenyCause::MalformedCredential => {
                "the Authorization field is not one Bearer credential"
            }
            DenyCause::CredentialTooLong => "the credential is longer than any this server takes",
            DenyCause::WrongCredential => "the credential is not this server's",
            DenyCause::RoleMayNot => "this credential's role may not use this route",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit(Who),
    Deny(DenyCause),
}

/// One decision, as the log holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionBody {
    pub seq: u64,
    pub prev: Digest32,
    pub policy: Digest32,
    /// The tag of the route's class: its place in the policy, from 1.
    pub route: u8,
    pub shown: Presented,
    pub verdict: Verdict,
}

impl DecisionBody {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MAX_DECISION_BYTES);
        out.extend(DECISION_MAGIC);
        out.extend(DECISION_VERSION.to_le_bytes());
        out.extend(self.seq.to_le_bytes());
        out.extend(self.prev.0);
        out.extend(self.policy.0);
        out.push(self.route);
        match self.shown {
            Presented::None => out.push(1),
            Presented::Malformed => out.push(2),
            Presented::TooLong => out.push(3),
            Presented::Bearer(d) => {
                out.push(4);
                out.extend(d.0 .0);
            }
            Presented::Unread => out.push(5),
        }
        match self.verdict {
            Verdict::Admit(Who::Anonymous) => out.extend([1, 1]),
            Verdict::Admit(Who::Principal(credential)) => {
                out.extend([1, 2]);
                out.extend(credential.0 .0);
            }
            Verdict::Deny(cause) => out.extend([2, cause as u8]),
        }
        out
    }

    /// Reads one decision of `version` (1 or 2) for an edge of `classes`
    /// route classes. `base` is where `bytes` starts in its file.
    pub(crate) fn decode_at(
        bytes: &[u8],
        base: usize,
        version: u16,
        classes: usize,
    ) -> Result<DecisionBody, OmError> {
        let mut r = Reader::new(bytes, base);
        r.magic(DECISION_MAGIC, "decision")?;
        r.version(&[version], "decision")?;
        let seq = r.u64()?;
        let prev = r.digest()?;
        let policy = r.digest()?;
        let route = r.u8()?;
        if !(1..=classes).contains(&usize::from(route)) {
            return Err(r.unknown_tag("route"));
        }
        let shown = match r.u8()? {
            1 => Presented::None,
            2 => Presented::Malformed,
            3 => Presented::TooLong,
            4 => Presented::Bearer(CredentialDigest(r.digest()?)),
            5 => Presented::Unread,
            _ => return Err(r.unknown_tag("shown value")),
        };
        let verdict = match r.u8()? {
            1 => match r.u8()? {
                1 => Verdict::Admit(Who::Anonymous),
                2 => Verdict::Admit(Who::Principal(CredentialDigest(r.digest()?))),
                _ => return Err(r.unknown_tag("principal")),
            },
            2 => {
                let tag = r.u8()?;
                let cause = DenyCause::ALL.into_iter().find(|c| *c as u8 == tag);
                match cause {
                    // Version 1 has no roles, so it has no such cause.
                    Some(c) if version > 1 || c != DenyCause::RoleMayNot => Verdict::Deny(c),
                    _ => return Err(r.unknown_tag("cause")),
                }
            }
            _ => return Err(r.unknown_tag("verdict")),
        };
        r.end("decision")?;
        Ok(DecisionBody {
            seq,
            prev,
            policy,
            route,
            shown,
            verdict,
        })
    }
}
