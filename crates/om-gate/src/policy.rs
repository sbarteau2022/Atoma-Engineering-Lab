//! Who may use which routes, and the one rule that says so.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; roles
//! and version 2 on 2026-12-24, packet GATE). No source file is carried.

use crate::decision::{DenyCause, Presented, Verdict, Who};
use crate::principals::Principals;
use crate::route::{Route, RouteMask, MAX_CLASSES};
use crate::wire::{refused, sha256, Reader};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub const CREDENTIAL_TAG: &[u8; 21] = b"om-edge-credential-v1";
pub const POLICY_MAGIC: &[u8; 14] = b"om-edge-policy";
pub const POLICY_VERSION: u16 = 2;
/// Shortest token a principal may have.
pub const MIN_TOKEN_BYTES: usize = 32;
/// Longest token, a principal's or shown.
pub const MAX_TOKEN_BYTES: usize = 512;
/// Longest name of a principal, an edge or a route class.
pub const MAX_NAME_BYTES: usize = 32;
/// The most principals of one edge. Each request is compared with every one.
pub const MAX_PRINCIPALS: usize = 256;

/// A printable character that is not a space.
pub(crate) fn printable(b: &u8) -> bool {
    (0x21..=0x7E).contains(b)
}

/// 1 to 32 of `a-z 0-9 . _ -`, the first a letter or a digit.
pub(crate) fn is_name(text: &[u8]) -> bool {
    let plain = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    (1..=MAX_NAME_BYTES).contains(&text.len())
        && plain(&text[0])
        && text.iter().all(|b| plain(b) || b"._-".contains(b))
}

/// `SHA-256(CREDENTIAL_TAG || token)`: the only form of a credential this
/// process keeps or writes.
#[derive(Clone, Copy, Debug, Eq)]
pub struct CredentialDigest(pub(crate) Digest32);

impl CredentialDigest {
    pub fn of(token: &[u8]) -> CredentialDigest {
        let mut h = Sha256::new();
        h.update(CREDENTIAL_TAG);
        h.update(token);
        CredentialDigest(Digest32(h.finalize().into()))
    }

    /// The digest itself, for a record that names a principal by it.
    pub fn digest(&self) -> Digest32 {
        self.0
    }
}

impl PartialEq for CredentialDigest {
    /// Compares all 32 bytes, with no early exit.
    fn eq(&self, other: &CredentialDigest) -> bool {
        let pairs = self.0 .0.iter().zip(other.0 .0.iter());
        std::hint::black_box(pairs.fold(0u8, |d, (a, b)| d | (a ^ b))) == 0
    }
}

/// What a principal is to an edge. Which routes a role opens is the edge's to
/// say ([`Route::opens_to`]). A role is never a run's grant (ONE_MIND.md §3.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Viewer = 1,
    Operator = 2,
    Owner = 3,
}

impl Role {
    pub const ALL: [Role; 3] = [Role::Viewer, Role::Operator, Role::Owner];

    pub fn word(self) -> &'static str {
        match self {
            Role::Viewer => "viewer",
            Role::Operator => "operator",
            Role::Owner => "owner",
        }
    }

    pub fn from_word(word: &str) -> Option<Role> {
        Role::ALL.into_iter().find(|r| r.word() == word)
    }
}

/// One holder of a token: what it is called, what it is to the edge, and the
/// digest of its token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Principal {
    role: Role,
    name: String,
    credential: CredentialDigest,
}

impl Principal {
    /// `None` when `name` is no name: 1 to 32 of `a-z 0-9 . _ -`, the first
    /// a letter or a digit.
    pub fn new(role: Role, name: &str, credential: CredentialDigest) -> Option<Principal> {
        is_name(name.as_bytes()).then(|| Principal {
            role,
            name: name.to_string(),
            credential,
        })
    }

    pub fn role(&self) -> Role {
        self.role
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn credential(&self) -> CredentialDigest {
        self.credential
    }
}

/// An edge's routes by class, which of them are public, and the principals
/// with the classes each may use. Made from an edge's own table or read back
/// from bytes, and held to the same rules either way, so one policy has one
/// form and one digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policy {
    edge: String,
    classes: Vec<String>,
    public: RouteMask,
    /// Ascending by name.
    principals: Vec<(Arc<Principal>, RouteMask)>,
}

impl Policy {
    /// The policy of the edge `C` for `principals`: public classes for
    /// everyone, every other class for the roles the edge opens it to.
    pub fn of<C: Route>(principals: &Principals) -> Result<Policy, OmError> {
        let of_role = |role| RouteMask::of::<C>(|c| !c.public() && c.opens_to(role));
        let mut all: Vec<_> = principals
            .iter()
            .map(|p| (Arc::new(p.clone()), of_role(p.role())))
            .collect();
        all.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        Policy::made::<C>(RouteMask::of::<C>(|c| c.public()), all).checked()
    }

    /// The policy of an edge that serves everyone. Only the edge can say so:
    /// [`Route::NoGate`].
    pub fn open_to_all<C: Route>(_said: &C::NoGate) -> Result<Policy, OmError> {
        Policy::made::<C>(RouteMask::of::<C>(|_| true), Vec::new()).checked()
    }

    fn made<C: Route>(public: RouteMask, principals: Vec<(Arc<Principal>, RouteMask)>) -> Policy {
        Policy {
            edge: C::EDGE.to_string(),
            classes: C::ALL.iter().map(|c| c.word().to_string()).collect(),
            public,
            principals,
        }
    }

    /// What the server decided under before packet GATE: one credential with
    /// no name and no role, or none. The name and role here fill the fields and
    /// say nothing. For [`crate::verify`] alone; nothing runs or writes it.
    pub(crate) fn version_1(credential: Option<CredentialDigest>) -> Policy {
        let classes = ["health", "describe", "generate", "unknown"];
        let one = |credential| {
            let p = Principal {
                role: Role::Operator,
                name: "operator".to_string(),
                credential,
            };
            (Arc::new(p), RouteMask(0b1110))
        };
        Policy {
            edge: "om-server".to_string(),
            classes: classes.map(str::to_string).to_vec(),
            public: RouteMask(if credential.is_some() { 1 } else { 0b1111 }),
            principals: credential.map(one).into_iter().collect(),
        }
    }

    /// The rules every policy keeps, whoever made it.
    fn checked(self) -> Result<Policy, OmError> {
        let no = |why: &str| Err(refused(format_args!("no policy: {why}")));
        let words = || self.classes.iter().map(String::as_bytes);
        if !is_name(self.edge.as_bytes()) || !words().all(is_name) {
            return no("the edge's name or a route class's word is no name");
        }
        if self.classes.is_empty() || self.classes.len() > MAX_CLASSES {
            return no("an edge has 1 to 16 route classes");
        }
        if (1..self.classes.len()).any(|i| self.classes[..i].contains(&self.classes[i])) {
            return no("two route classes have one word");
        }
        let every = RouteMask::first(self.classes.len());
        if !self.public.within(every) {
            return no("a public class that the edge does not have");
        }
        if self.principals.len() > MAX_PRINCIPALS {
            return no("more than 256 principals");
        }
        if self.is_open() != self.principals.is_empty() {
            return no("principals are named when a class is not public, and only then");
        }
        for (i, (p, routes)) in self.principals.iter().enumerate() {
            if !routes.within(every) || routes.shares(self.public) {
                return no("a principal's class is public, or none the edge has");
            }
            if i > 0 && self.principals[i - 1].0.name >= p.name {
                return no("the principals are not in ascending order by name, each once");
            }
            if (self.principals[..i].iter()).any(|(q, _)| q.credential == p.credential) {
                return no("two principals have one credential");
            }
        }
        Ok(self)
    }

    /// Whether every class is public, so that no credential is read.
    pub fn is_open(&self) -> bool {
        self.public == RouteMask::first(self.classes.len())
    }

    /// The edge it was made for.
    pub fn edge(&self) -> &str {
        &self.edge
    }

    /// The word of the class with this tag ([`crate::DecisionBody::route`]).
    pub fn class(&self, route: u8) -> Option<&str> {
        let at = usize::from(route).checked_sub(1)?;
        self.classes.get(at).map(String::as_str)
    }

    /// How many route classes the edge has: the greatest tag.
    pub(crate) fn classes(&self) -> usize {
        self.classes.len()
    }

    pub(crate) fn is_public(&self, route: u8) -> bool {
        self.public.holds(route)
    }

    /// The principals, ascending by name.
    pub fn principals(&self) -> impl ExactSizeIterator<Item = &Principal> {
        self.principals.iter().map(|(p, _)| &**p)
    }

    /// Whether it names exactly these principals: role, name and credential.
    /// Which classes a role opens is the edge's to say and is not compared.
    pub(crate) fn names(&self, given: &Principals) -> bool {
        self.principals.len() == given.iter().len()
            && given.iter().all(|g| self.principals().any(|p| p == g))
    }

    /// Who may use what, for a person to read: the public classes first, with
    /// no principal, then each principal with the classes it may use.
    pub fn table(&self) -> impl Iterator<Item = (Option<&Principal>, Vec<&str>)> {
        let words = |mask: RouteMask| {
            let tagged = self.classes.iter().zip(1u8..);
            let held = tagged.filter(move |(_, tag)| mask.holds(*tag));
            held.map(|(word, _)| word.as_str()).collect()
        };
        let each = self.principals.iter();
        std::iter::once((None, words(self.public)))
            .chain(each.map(move |(p, routes)| (Some(&**p), words(*routes))))
    }

    /// The holder of `credential`. Every entry is compared, whichever
    /// matches: how long it takes says how many there are and not which.
    fn holder(&self, credential: &CredentialDigest) -> Option<&(Arc<Principal>, RouteMask)> {
        let all = self.principals.iter();
        all.fold(None, |found, entry| {
            if entry.0.credential == *credential {
                Some(entry)
            } else {
                found
            }
        })
    }

    /// The principal whose credential this is.
    pub fn principal(&self, credential: &CredentialDigest) -> Option<&Principal> {
        self.holder(credential).map(|(p, _)| &**p)
    }

    /// [`decide`], and the principal the credential is, whether or not its
    /// role opens the route.
    pub(crate) fn judge(&self, route: u8, shown: &Presented) -> (Verdict, Option<Arc<Principal>>) {
        if self.public.holds(route) {
            return (Verdict::Admit(Who::Anonymous), None);
        }
        let deny = |cause| (Verdict::Deny(cause), None);
        match shown {
            Presented::None | Presented::Unread => deny(DenyCause::NoCredential),
            Presented::Malformed => deny(DenyCause::MalformedCredential),
            Presented::TooLong => deny(DenyCause::CredentialTooLong),
            Presented::Bearer(d) => match self.holder(d) {
                None => deny(DenyCause::WrongCredential),
                Some((p, routes)) => {
                    let verdict = if routes.holds(route) {
                        Verdict::Admit(Who::Principal(p.credential))
                    } else {
                        Verdict::Deny(DenyCause::RoleMayNot)
                    };
                    (verdict, Some(p.clone()))
                }
            },
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        fn name(out: &mut Vec<u8>, text: &str) {
            out.push(text.len() as u8);
            out.extend(text.as_bytes());
        }
        let mut out = POLICY_MAGIC.to_vec();
        out.extend(POLICY_VERSION.to_le_bytes());
        name(&mut out, &self.edge);
        out.push(self.classes.len() as u8);
        for class in &self.classes {
            name(&mut out, class);
        }
        out.extend(self.public.0.to_le_bytes());
        out.extend((self.principals.len() as u16).to_le_bytes());
        for (p, routes) in &self.principals {
            out.push(p.role as u8);
            name(&mut out, &p.name);
            out.extend(p.credential.0 .0);
            out.extend(routes.0.to_le_bytes());
        }
        out
    }

    /// `base` is where `bytes` starts in its file.
    pub(crate) fn decode_at(bytes: &[u8], base: usize) -> Result<Policy, OmError> {
        fn name(r: &mut Reader<'_>, what: &str) -> Result<String, OmError> {
            let at = r.at;
            let len = usize::from(r.u8()?);
            let text = r.take(len)?;
            match std::str::from_utf8(text) {
                Ok(t) if is_name(text) => Ok(t.to_string()),
                _ => Err(r.bad(&format!("no name for {what}"), at)),
            }
        }
        let mut r = Reader::new(bytes, base);
        r.magic(POLICY_MAGIC, "policy")?;
        r.version(&[POLICY_VERSION], "policy")?;
        let edge = name(&mut r, "the edge")?;
        let count = r.u8()?;
        let classes = (0..count)
            .map(|_| name(&mut r, "a route class"))
            .collect::<Result<Vec<_>, _>>()?;
        let public = RouteMask(r.u16()?);
        let count = r.u16()?;
        let mut principals = Vec::new();
        for _ in 0..count {
            let role = match r.u8()? {
                1 => Role::Viewer,
                2 => Role::Operator,
                3 => Role::Owner,
                _ => return Err(r.unknown_tag("role")),
            };
            let p = Principal {
                role,
                name: name(&mut r, "a principal")?,
                credential: CredentialDigest(r.digest()?),
            };
            principals.push((Arc::new(p), RouteMask(r.u16()?)));
        }
        r.end("policy")?;
        Policy {
            edge,
            classes,
            public,
            principals,
        }
        .checked()
    }

    /// SHA-256 of [`Policy::encode`]. Every decision names it.
    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }
}

/// The whole rule. Pure: no clock, no environment, no file. `route` is the
/// class's tag; one the policy does not have opens to nobody.
pub fn decide(policy: &Policy, route: u8, shown: &Presented) -> Verdict {
    policy.judge(route, shown).0
}
