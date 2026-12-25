//! Who may ask: the authentication gate in front of every route (packet SEC-1).
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1, card
//! evidence/review/sec-r22.txt). No source file is carried.
//!
//! With a [`Gate`] in the server's configuration, the first thing a request
//! meets, once its framing and where it was sent have been looked at
//! ([`crate::http`], [`crate::origin`]), is one pure function, [`decide`], over three typed values: the
//! [`EdgePolicy`], the [`RouteClass`] of the path and what the request
//! [`Presented`]. The verdict is appended to a chained log before anything
//! acts on it, and only a recorded admission yields an [`Admitted`] request.
//! The handlers take `Admitted<Request>` and nothing else, so a handler that
//! read a body before the gate was asked would not compile.
//!
//! Records are canonical binary (integers little-endian, every enum one tag
//! byte, tag 0 never used). A decoder refuses an unknown magic, version or
//! tag at its offset, input that ends inside a field, and bytes after the
//! last field.
//!
//! ```text
//! policy   = "om-edge-policy" version:u16 (=1)  public:u8 (bits 0..=3)
//!            0x01 (no credential) | 0x02 digest:32
//! decision = "om-edge-decision" version:u16 (=1)  seq:u64  prev:32
//!            policy:32  route:u8  shown  verdict
//! shown    = 0x01 none | 0x02 malformed | 0x03 too long
//!          | 0x04 digest:32 | 0x05 unread (the route is public)
//! verdict  = 0x01 principal | 0x02 cause:u8
//! principal= 0x01 anonymous | 0x02 digest:32
//! log      = "om-edge-log" version:u16 (=1)  frame*
//! frame    = body_len:u32 (<= 158)  body  SHA-256(body):32
//! ```
//!
//! A decision holds no time, no address and no byte of the request; a token
//! is held and written only as [`CredentialDigest`].
//!
//! # What this does not do
//!
//! - It does not hide the token on the way. Sent in clear text from another
//!   machine it can be read on the path; TLS on the listener is what closes
//!   that ([`crate::tls`], SEC-7). A clear-text listener that other machines
//!   reach is refused unless it was asked for by name.
//! - One credential, one principal: whoever holds the token is the operator.
//! - The chain has no key and its head is written beside it. It detects an
//!   edit, a truncation or a reordering against a head the reader holds
//!   elsewhere, and nothing more (SEC-5).
//! - A refused bearer value is recorded as its digest. A short password sent
//!   by mistake could be guessed from that, so the log is made mode 0600.
//! - Under a token, a caller who shows no right credential cannot make the
//!   log grow faster than [`REFUSALS_PER_SECOND`] frames a second (packet
//!   HARDEN-1): past that rate a refusal is answered 429, counted
//!   ([`Gate::unrecorded`]) and not written, and the public health route is
//!   served and not written. Before, each was a frame of at least 130 bytes,
//!   so anyone who could reach the listener could fill the disk, and a full
//!   disk serves nobody. The count is in memory and is printed at the stop;
//!   it is not in the chain. An admission of the operator is always a frame.
//!   An answer carries its frame's number, which tells a caller how many came
//!   before.
//! - The log is not the record of everything sent here. What the HTTP parser
//!   refuses (400, 414, 431), a transfer coding that is not built (501) and
//!   what [`crate::origin`] refuses (400, 403, 421) never reach the gate and
//!   have no frame.
//! - A frame is written, not synced, before the answer. A crash can lose the
//!   frames the operating system had not yet written.
//! - The variable that held the token stays in the process's environment.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

pub const CREDENTIAL_TAG: &[u8; 21] = b"om-edge-credential-v1";
pub const POLICY_MAGIC: &[u8; 14] = b"om-edge-policy";
pub const POLICY_VERSION: u16 = 1;
pub const DECISION_MAGIC: &[u8; 16] = b"om-edge-decision";
pub const DECISION_VERSION: u16 = 1;
pub const LOG_MAGIC: &[u8; 11] = b"om-edge-log";
pub const LOG_VERSION: u16 = 1;
/// Shortest token a server may be configured with.
pub const MIN_TOKEN_BYTES: usize = 32;
/// Longest token, configured or shown.
pub const MAX_TOKEN_BYTES: usize = 512;
pub const MAX_DECISION_BYTES: usize = 158;
/// Under a token: frames a second, sustained, for decisions about callers who
/// showed no right credential. 32 frames are at most 6 KiB, 500 MiB a day.
pub const REFUSALS_PER_SECOND: u32 = 32;
/// The same, at once, after a quiet time.
pub const REFUSAL_BURST: u32 = 256;

/// How fast the log may grow for callers who showed no right credential.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusalRate {
    /// Frames a second, sustained.
    pub per_second: u32,
    /// Frames at once, after a quiet time.
    pub burst: u32,
}

impl RefusalRate {
    /// The rate the binary runs with.
    pub const STATED: RefusalRate = RefusalRate {
        per_second: REFUSALS_PER_SECOND,
        burst: REFUSAL_BURST,
    };
}

const SCHEME: &[u8] = b"Bearer";

fn refused(what: impl fmt::Display) -> OmError {
    OmError::Refused(format!("edge.auth: {what}"))
}

fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

fn printable(b: &u8) -> bool {
    (0x21..=0x7E).contains(b)
}

/// `SHA-256(CREDENTIAL_TAG || token)`: the only form of a credential this
/// process keeps or writes.
#[derive(Clone, Copy, Debug, Eq)]
pub struct CredentialDigest(Digest32);

impl CredentialDigest {
    pub fn of(token: &[u8]) -> CredentialDigest {
        let mut h = Sha256::new();
        h.update(CREDENTIAL_TAG);
        h.update(token);
        CredentialDigest(Digest32(h.finalize().into()))
    }

    /// Reads the variable `name` once, checks the value, digests it and
    /// overwrites the copy it read. A refusal names the rule, never the value
    /// or its length; and the variable only where one of that name is set: a
    /// token given in the name's place can be a legal name.
    pub fn from_env(name: &str) -> Result<CredentialDigest, OmError> {
        let value = std::env::var_os(name).ok_or_else(|| {
            refused(
                "no variable of the name given is set; the name is not printed, since a key given \
                 in its place would be",
            )
        })?;
        let mut token = value.into_encoded_bytes();
        let fits = (MIN_TOKEN_BYTES..=MAX_TOKEN_BYTES).contains(&token.len());
        let ok = fits && token.iter().all(printable);
        let digest = CredentialDigest::of(&token);
        token.fill(0);
        std::hint::black_box(&token);
        if ok {
            Ok(digest)
        } else {
            Err(refused(format_args!(
                "{name}: need {MIN_TOKEN_BYTES} to {MAX_TOKEN_BYTES} printable ASCII characters \
                 with no space and no line end; the value given is not printed"
            )))
        }
    }

    /// Compares all 32 bytes, with no early exit.
    pub fn same(&self, other: &CredentialDigest) -> bool {
        let pairs = self.0 .0.iter().zip(other.0 .0.iter());
        std::hint::black_box(pairs.fold(0u8, |d, (a, b)| d | (a ^ b))) == 0
    }
}

impl PartialEq for CredentialDigest {
    fn eq(&self, other: &CredentialDigest) -> bool {
        self.same(other)
    }
}

/// What a path is for. Every path has exactly one class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RouteClass {
    Health = 1,
    Describe = 2,
    Generate = 3,
    /// Every path the server does not know. Gated like the rest, so that a
    /// route added without a class is refused and not open.
    Unknown = 4,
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

    fn decode(r: &mut Reader<'_>) -> Result<RouteClass, OmError> {
        match r.tag()? {
            1 => Ok(RouteClass::Health),
            2 => Ok(RouteClass::Describe),
            3 => Ok(RouteClass::Generate),
            4 => Ok(RouteClass::Unknown),
            _ => Err(r.unknown_tag("route")),
        }
    }
}

/// The route classes admitted with no credential: bit `n - 1` is tag `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteMask(u8);

impl RouteMask {
    pub const NONE: RouteMask = RouteMask(0);
    pub const HEALTH: RouteMask = RouteMask(1);
    pub const ALL: RouteMask = RouteMask(0x0F);

    pub fn holds(self, class: RouteClass) -> bool {
        self.0 & (1 << (class as u8 - 1)) != 0
    }
}

/// Which routes are public, and the credential that opens the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgePolicy {
    public: RouteMask,
    credential: Option<CredentialDigest>,
}

impl EdgePolicy {
    /// Every route public, no credential.
    pub fn open() -> EdgePolicy {
        EdgePolicy {
            public: RouteMask::ALL,
            credential: None,
        }
    }

    /// `/healthz` public; every other route needs `credential`.
    pub fn token(credential: CredentialDigest) -> EdgePolicy {
        EdgePolicy {
            public: RouteMask::HEALTH,
            credential: Some(credential),
        }
    }

    pub fn is_open(&self) -> bool {
        self.public == RouteMask::ALL
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = POLICY_MAGIC.to_vec();
        out.extend(POLICY_VERSION.to_le_bytes());
        out.push(self.public.0);
        match self.credential {
            None => out.push(1),
            Some(c) => {
                out.push(2);
                out.extend(c.0 .0);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<EdgePolicy, OmError> {
        let mut r = Reader::new(bytes, 0);
        r.magic(POLICY_MAGIC, "policy")?;
        r.version(POLICY_VERSION, "policy")?;
        let public = RouteMask(r.u8()?);
        if public.0 & !RouteMask::ALL.0 != 0 {
            return Err(r.unknown_tag("public routes"));
        }
        let credential = match r.tag()? {
            1 => None,
            2 => Some(CredentialDigest(r.digest()?)),
            _ => return Err(r.unknown_tag("credential")),
        };
        r.end("policy")?;
        Ok(EdgePolicy { public, credential })
    }

    /// SHA-256 of [`EdgePolicy::encode`]. Every decision names it.
    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }
}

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

/// Who a request is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Principal {
    Anonymous,
    Operator { credential: CredentialDigest },
}

/// Why a request is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DenyCause {
    NoCredential = 1,
    MalformedCredential = 2,
    CredentialTooLong = 3,
    WrongCredential = 4,
}

impl DenyCause {
    pub fn words(self) -> &'static str {
        match self {
            DenyCause::NoCredential => "this route needs an Authorization: Bearer credential",
            DenyCause::MalformedCredential => {
                "the Authorization field is not one Bearer credential"
            }
            DenyCause::CredentialTooLong => "the credential is longer than any this server takes",
            DenyCause::WrongCredential => "the credential is not this server's",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit(Principal),
    Deny(DenyCause),
}

/// The whole rule. Pure: no clock, no environment, no file.
pub fn decide(policy: &EdgePolicy, route: RouteClass, shown: &Presented) -> Verdict {
    if policy.public.holds(route) {
        return Verdict::Admit(Principal::Anonymous);
    }
    match shown {
        Presented::None | Presented::Unread => Verdict::Deny(DenyCause::NoCredential),
        Presented::Malformed => Verdict::Deny(DenyCause::MalformedCredential),
        Presented::TooLong => Verdict::Deny(DenyCause::CredentialTooLong),
        Presented::Bearer(d) => match policy.credential {
            Some(c) if c.same(d) => Verdict::Admit(Principal::Operator { credential: *d }),
            _ => Verdict::Deny(DenyCause::WrongCredential),
        },
    }
}

/// One decision, as the log holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionBody {
    pub seq: u64,
    pub prev: Digest32,
    pub policy: Digest32,
    pub route: RouteClass,
    pub shown: Presented,
    pub verdict: Verdict,
}

impl DecisionBody {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MAX_DECISION_BYTES);
        out.extend(DECISION_MAGIC);
        out.extend(DECISION_VERSION.to_le_bytes());
        out.extend(self.seq.to_le_bytes());
        out.extend(self.prev.0);
        out.extend(self.policy.0);
        out.push(self.route as u8);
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
            Verdict::Admit(Principal::Anonymous) => out.extend([1, 1]),
            Verdict::Admit(Principal::Operator { credential }) => {
                out.extend([1, 2]);
                out.extend(credential.0 .0);
            }
            Verdict::Deny(cause) => out.extend([2, cause as u8]),
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<DecisionBody, OmError> {
        DecisionBody::decode_at(bytes, 0)
    }

    fn decode_at(bytes: &[u8], base: usize) -> Result<DecisionBody, OmError> {
        let mut r = Reader::new(bytes, base);
        r.magic(DECISION_MAGIC, "decision")?;
        r.version(DECISION_VERSION, "decision")?;
        let seq = r.u64()?;
        let prev = r.digest()?;
        let policy = r.digest()?;
        let route = RouteClass::decode(&mut r)?;
        let shown = match r.tag()? {
            1 => Presented::None,
            2 => Presented::Malformed,
            3 => Presented::TooLong,
            4 => Presented::Bearer(CredentialDigest(r.digest()?)),
            5 => Presented::Unread,
            _ => return Err(r.unknown_tag("shown value")),
        };
        let verdict = match r.tag()? {
            1 => match r.tag()? {
                1 => Verdict::Admit(Principal::Anonymous),
                2 => Verdict::Admit(Principal::Operator {
                    credential: CredentialDigest(r.digest()?),
                }),
                _ => return Err(r.unknown_tag("principal")),
            },
            2 => Verdict::Deny(match r.tag()? {
                1 => DenyCause::NoCredential,
                2 => DenyCause::MalformedCredential,
                3 => DenyCause::CredentialTooLong,
                4 => DenyCause::WrongCredential,
                _ => return Err(r.unknown_tag("cause")),
            }),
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

/// A verdict that is in the log. Only [`Gate::check`] makes one:
///
/// ```compile_fail,E0451
/// use om_server::auth::{Principal, Recorded, Verdict};
/// let forged = Recorded { seq: 0, verdict: Verdict::Admit(Principal::Anonymous) };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recorded {
    seq: u64,
    verdict: Verdict,
}

impl Recorded {
    /// The number of its frame in the log.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// The request, if this verdict admits it. Refused, the request is
    /// dropped here with its body unread.
    pub fn pass<R>(self, request: R) -> Result<Admitted<R>, DenyCause> {
        match self.verdict {
            Verdict::Admit(_) => Ok(Admitted {
                request,
                seq: Some(self.seq),
            }),
            Verdict::Deny(cause) => Err(cause),
        }
    }
}

/// A request a handler may read. It comes from a recorded admission, or from
/// a server that was given no gate, and from nowhere else:
///
/// ```compile_fail,E0451
/// use om_server::auth::Admitted;
/// let forged = Admitted { request: (), seq: Some(0) };
/// ```
#[derive(Debug)]
pub struct Admitted<R> {
    request: R,
    seq: Option<u64>,
}

impl<R> Admitted<R> {
    /// The server has no gate: every request passes, none is recorded. For the
    /// one place that reads [`crate::ServerConfig::auth`].
    pub(crate) fn ungated(request: R) -> Admitted<R> {
        Admitted { request, seq: None }
    }

    /// The number of the frame that admitted it, if a gate did.
    pub fn seq(&self) -> Option<u64> {
        self.seq
    }

    pub fn request(&self) -> &R {
        &self.request
    }

    pub fn into_request(self) -> R {
        self.request
    }
}

/// What [`Gate::check`] did with one request.
#[derive(Debug, PartialEq, Eq)]
pub enum Checked {
    /// Decided, and the decision is in the log.
    Recorded(Recorded),
    /// Decided, counted and not written: the caller showed no right
    /// credential, and more such requests arrive than are recorded.
    Spared(Spared),
}

/// A decision that was counted and not written. Only [`Gate::check`] makes
/// one, and it never holds the admission of a credential:
///
/// ```compile_fail,E0451
/// use om_server::auth::Spared;
/// let forged = Spared { refused: None };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spared {
    /// `None`: the route is public and the caller anonymous.
    refused: Option<DenyCause>,
}

impl Spared {
    /// The request, if the route is public. Refused, the request is dropped
    /// here with its body unread.
    pub fn pass<R>(self, request: R) -> Result<Admitted<R>, DenyCause> {
        match self.refused {
            None => Ok(Admitted { request, seq: None }),
            Some(cause) => Err(cause),
        }
    }
}

/// How many frames may still be written for callers with no right credential:
/// a bucket of `rate.burst` that fills at `rate.per_second`.
struct Spare {
    rate: RefusalRate,
    /// Thousandths of a frame.
    milli: u64,
    at: Option<std::time::Instant>,
}

impl Spare {
    fn full(rate: RefusalRate) -> Spare {
        Spare {
            rate,
            milli: u64::from(rate.burst) * 1000,
            at: None,
        }
    }

    fn take(&mut self, now: std::time::Instant) -> bool {
        let since = self
            .at
            .map_or(0, |at| now.saturating_duration_since(at).as_millis());
        let since = u64::try_from(since).unwrap_or(u64::MAX);
        let gained = since.saturating_mul(u64::from(self.rate.per_second));
        let full = u64::from(self.rate.burst) * 1000;
        self.milli = self.milli.saturating_add(gained).min(full);
        // The clock moves on by the whole milliseconds that were counted and
        // no further, so the part of a millisecond a call did not count is
        // counted by a later one. Moving it to `now` dropped that part at
        // every call, and callers asking more than a thousand times a second
        // then gained nothing at all: the log stopped at the burst for as
        // long as the flood ran (HARDEN-1 review, SE-1). A `now` behind the
        // last one counts no time, so it gains nothing and loses nothing.
        self.at = Some(match self.at {
            None => now,
            Some(at) => at
                .checked_add(std::time::Duration::from_millis(since))
                .unwrap_or(now),
        });
        if self.milli < 1000 {
            return false;
        }
        self.milli -= 1000;
        true
    }
}

struct Log {
    spare: Spare,
    /// Decisions counted and not written.
    unrecorded: u64,
    file: File,
    /// Bytes of whole frames and the header.
    len: u64,
    frames: u64,
    head: Digest32,
    /// Why nothing more may be appended: a failed write could not be taken
    /// back, so the file may end inside a frame; or the head is written.
    shut: Option<&'static str>,
}

impl Log {
    /// Whether the file is still what this gate wrote: named somewhere, and as
    /// long as its frames. A log that was removed or cut under the server
    /// takes writes without an error.
    fn stands(&self) -> bool {
        let Ok(there) = self.file.metadata() else {
            return false;
        };
        #[cfg(unix)]
        let named = std::os::unix::fs::MetadataExt::nlink(&there) > 0;
        #[cfg(not(unix))]
        let named = true;
        !there.is_file() || (named && there.len() == self.len)
    }
}

const NOT_OURS: &str = "the log was removed, cut or written to by another";

/// The policy and its log.
pub struct Gate {
    policy: EdgePolicy,
    digest: Digest32,
    path: PathBuf,
    log: Mutex<Log>,
}

impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("policy", &self.digest)
            .field("frames", &self.head().0)
            .finish()
    }
}

/// Two gates are equal only when they are the same gate: each owns its log.
/// (The edge's configuration compares by value.)
impl PartialEq for Gate {
    fn eq(&self, other: &Gate) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Gate {}

fn log_header() -> Vec<u8> {
    let mut out = LOG_MAGIC.to_vec();
    out.extend(LOG_VERSION.to_le_bytes());
    out
}

/// Where the head of the log at `log` is written at shutdown.
pub fn head_path(log: &Path) -> PathBuf {
    let mut name = log.as_os_str().to_owned();
    name.push(".head");
    PathBuf::from(name)
}

/// The log's name without what makes its last part ambiguous: a trailing
/// separator, or a trailing `.`. This is the name the shared rule opens
/// ([`om_private::append_own`]), so the gate looks at, opens and keeps
/// one and the same name (third review, finding R3-1). `auth-verify` takes
/// the name it is given the same way, so the log a server wrote for
/// `--auth-log FILE/` is checked under the name it was started with (fourth
/// review, finding S4-5).
pub fn plain_name(log: &Path) -> PathBuf {
    log.components().collect()
}

fn not_empty(log: &Path) -> OmError {
    refused(format_args!(
        "{}: the file is not empty; a log is written once",
        log.display()
    ))
}

/// The refusal of a log file other accounts have a right on. `what` says
/// what was seen and when.
fn stood_open(log: &Path, what: impl fmt::Display) -> OmError {
    refused(format_args!(
        "{}: {what}; an account that opened it before this start would read every decision \
         written to it; remove it and the gate makes it closed (mode 0600), or name a file \
         that is not there",
        log.display()
    ))
}

/// Second review, findings SP-3 and SP-4. Looks at what stands at the log's
/// name before the file is opened, so that a refusal changes nothing. An
/// earlier log (a file that is not empty) is refused with its mode as it
/// was. Without this look the open came first, and the open sets mode 0600
/// on a file others have a right on, so a refused log was left changed. An
/// empty file of this account's that others have a right on is refused
/// too, not closed and taken: a mode closes a file only to those who open
/// it afterwards, so an account that opened it earlier would read all that
/// is written, and nothing would say so. What is not a regular file, and a
/// file of another account, are left to [`om_private::append_own`],
/// which refuses them unchanged.
fn log_name_is_free(log: &Path) -> Result<(), OmError> {
    let Ok(named) = std::fs::symlink_metadata(log) else {
        // Nothing stands there and the log is made closed, or the open
        // says what is wrong with the name.
        return Ok(());
    };
    if !named.is_file() {
        return Ok(());
    }
    if named.len() != 0 {
        return Err(not_empty(log));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = named.mode() & 0o7777;
        if mode & 0o077 != 0 && om_private::user() == Some(named.uid()) {
            return Err(stood_open(
                log,
                format_args!("the file can be read or written by other accounts (mode {mode:04o})"),
            ));
        }
    }
    Ok(())
}

/// Opens the log as this account's own file ([`om_private::append_own`]:
/// no link, no device, no second name, no file of another account) and
/// refuses one that rule had to close (second review, finding SP-4).
/// [`log_name_is_free`] refuses such a file before it is touched, so this
/// answer means the name changed between that look and the open. The
/// refusal says the file's mode is 0600 now, and that is true whenever it
/// is said: the shared rule reads the mode again after it set it and
/// answers `Kept::Closed` only for a file that shows no right for other
/// accounts (third review, finding R3-9).
fn open_own_log(log: &Path) -> Result<File, OmError> {
    use om_private::Kept;
    match om_private::append_own(log).map_err(refused)? {
        (file, Kept::Made | Kept::Stood) => Ok(file),
        (_, Kept::Closed) => Err(stood_open(
            log,
            "the file could be read or written by other accounts when the gate opened it (its \
             mode is 0600 now)",
        )),
    }
}

impl Gate {
    /// `log` must not exist, or must be an empty file of this account's
    /// that no other account has a right on (mode 0600), and nothing may
    /// stand at the name of its head. A separator after the name is not
    /// part of it: `FILE/` is the log `FILE` (third review, finding R3-1).
    /// The header is written and synced before this returns. Refusals are
    /// recorded at [`RefusalRate::STATED`].
    pub fn open(policy: EdgePolicy, log: &Path) -> Result<Gate, OmError> {
        Gate::open_at_rate(policy, log, RefusalRate::STATED)
    }

    /// As [`Gate::open`], recording refusals at `rate`. Neither number may be
    /// zero: a gate that records no refusal has no record of an attack.
    pub fn open_at_rate(
        policy: EdgePolicy,
        log: &Path,
        rate: RefusalRate,
    ) -> Result<Gate, OmError> {
        if rate.per_second == 0 || rate.burst == 0 {
            return Err(refused(
                "the rate at which refusals are recorded may not be zero",
            ));
        }
        // Third review, finding R3-1. The name is taken once, the way the
        // shared rule takes it ([`om_private::append_own`] opens the
        // name without a trailing separator), and that one name is the
        // head's, the one looked at, the one opened and the one the gate
        // keeps. With the name as given, `FILE/` passed both looks below
        // (the system answers that `FILE` is not a directory), the open then
        // changed the mode of a file the looks would have refused, and the
        // head of a new log was looked for at `FILE/.head`.
        let log = &plain_name(log);
        let say =
            |what: &str, e: std::io::Error| refused(format_args!("{}: {what}: {e}", log.display()));
        // Second review, finding SP-5. The head is made as a new file at
        // shutdown, so anything at its name stops the start, looked at
        // without following a link: a link that points nowhere would let
        // the server serve its whole run and end with a log that has no
        // head. A name that cannot be looked at stops it too (third review,
        // R3-1): every error but "nothing is there" passed before, and a
        // name the system does not take (too long with `.head` added) ended
        // the run in the same way.
        let head = head_path(log);
        match std::fs::symlink_metadata(&head) {
            Ok(found) if found.is_file() => {
                return Err(refused(format_args!(
                    "{}: the head of an earlier log stands there; a log is written once",
                    head.display()
                )));
            }
            Ok(_) => {
                return Err(refused(format_args!(
                    "{}: a link, or something else that is not a file, stands at the name \
                     of this log's head, which is written as a new file at shutdown; remove \
                     it or name another log",
                    head.display()
                )));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(refused(format_args!(
                    "{}: cannot look at the name of this log's head, which is written as a \
                     new file at shutdown ({e}); name a log whose head can be written beside it",
                    head.display()
                )));
            }
        }
        // A log is a file of its own on a disk, and this account's own. A
        // link would put the record where its name does not say; a device
        // (/dev/null) takes every frame and keeps none while the gate goes
        // on admitting; and a file another account made ready at the name
        // stays that account's to read and rewrite (HARDEN-1 review, SE-4).
        // One rule, shared with the harness, refuses the three. Every
        // refusal that can be decided from the name comes first and
        // changes nothing (second review, SP-3 and SP-4): an earlier log
        // keeps its mode and its bytes, and an empty file that stood open
        // to other accounts is refused as it stands, not closed and taken.
        // The length is read again on the open file, which is the one that
        // is written.
        log_name_is_free(log)?;
        let mut file = open_own_log(log)?;
        let there = file
            .metadata()
            .map_err(|e| say("cannot read the log's size", e))?;
        if there.len() != 0 {
            return Err(not_empty(log));
        }
        let header = log_header();
        file.write_all(&header)
            .and_then(|()| file.sync_all())
            .map_err(|e| say("cannot write the log's header", e))?;
        let gate = Gate::over(policy, log, file, header.len() as u64);
        gate.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .spare = Spare::full(rate);
        Ok(gate)
    }

    fn over(policy: EdgePolicy, path: &Path, file: File, len: u64) -> Gate {
        Gate {
            digest: policy.digest(),
            policy,
            path: path.to_path_buf(),
            log: Mutex::new(Log {
                spare: Spare::full(RefusalRate::STATED),
                unrecorded: 0,
                file,
                len,
                frames: 0,
                head: Digest32::ZERO,
                shut: None,
            }),
        }
    }

    pub fn policy(&self) -> &EdgePolicy {
        &self.policy
    }

    /// The name of the log this gate writes: the name it was opened with,
    /// made plain ([`plain_name`]). The head is written beside this name at
    /// shutdown, and the server's start line prints it (fourth review,
    /// finding S4-5): the line was built from the flag and said `FILE/`
    /// where the gate wrote `FILE` and `FILE.head`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn policy_digest(&self) -> Digest32 {
        self.digest
    }

    /// Decides, appends the frame, then returns. An `Err` means no frame
    /// stands in the log for this request, and the caller admits nothing.
    /// Under a token, a decision about a caller who showed no right credential
    /// is written only while the rate has room at `now` ([`Checked::Spared`]
    /// otherwise); the operator's admission always is, and under an open
    /// policy every decision is.
    pub fn check(
        &self,
        route: RouteClass,
        shown: Shown<'_>,
        now: std::time::Instant,
    ) -> Result<Checked, OmError> {
        self.decide_and_write(route, shown, Some(now))
    }

    /// As [`Gate::check`] with no rate, for tests of the log itself.
    #[cfg(test)]
    fn record(&self, route: RouteClass, shown: Shown<'_>) -> Result<Recorded, OmError> {
        match self.decide_and_write(route, shown, None)? {
            Checked::Recorded(r) => Ok(r),
            Checked::Spared(_) => unreachable!("no rate was given"),
        }
    }

    /// The rate at which decisions about callers with no right credential
    /// are written.
    pub fn rate(&self) -> RefusalRate {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.spare.rate
    }

    /// Decisions counted and not written since the start.
    pub fn unrecorded(&self) -> u64 {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.unrecorded
    }

    fn decide_and_write(
        &self,
        route: RouteClass,
        shown: Shown<'_>,
        now: Option<std::time::Instant>,
    ) -> Result<Checked, OmError> {
        let shown = if self.policy.public.holds(route) {
            Presented::Unread
        } else {
            presented(shown)
        };
        let verdict = decide(&self.policy, route, &shown);
        let mut log = self
            .log
            .lock()
            .map_err(|_| refused("the log was lost to a panic; nothing is admitted"))?;
        if let Some(why) = log.shut {
            return Err(refused(format_args!("{why}; nothing is admitted")));
        }
        if !log.stands() {
            log.shut = Some(NOT_OURS);
            return Err(refused(format_args!("{NOT_OURS}; nothing is admitted")));
        }
        let known = matches!(verdict, Verdict::Admit(Principal::Operator { .. }));
        if let (Some(now), false, false) = (now, known, self.policy.is_open()) {
            if !log.spare.take(now) {
                log.unrecorded = log.unrecorded.saturating_add(1);
                return Ok(Checked::Spared(Spared {
                    refused: match verdict {
                        Verdict::Deny(cause) => Some(cause),
                        Verdict::Admit(_) => None,
                    },
                }));
            }
        }
        let seq = log.frames;
        let next = seq
            .checked_add(1)
            .ok_or_else(|| refused("the log's count is at its end; nothing is admitted"))?;
        let body = DecisionBody {
            seq,
            prev: log.head,
            policy: self.digest,
            route,
            shown,
            verdict,
        }
        .encode();
        let digest = sha256(&body);
        let mut frame = Vec::with_capacity(4 + body.len() + 32);
        frame.extend((body.len() as u32).to_le_bytes());
        frame.extend(&body);
        frame.extend(digest.0);
        if let Err(e) = log.file.write_all(&frame) {
            // Part of the frame may be in the file. Take it back, or never
            // append again.
            let whole = log.len;
            if log.file.set_len(whole).is_err() {
                log.shut = Some("an earlier write to the log failed and could not be taken back");
            }
            return Err(refused(format_args!(
                "the decision could not be recorded, so nothing is admitted: {e}"
            )));
        }
        log.len += frame.len() as u64;
        log.frames = next;
        log.head = digest;
        Ok(Checked::Recorded(Recorded { seq, verdict }))
    }

    /// Frames written and the last frame's digest (zero for none).
    pub fn head(&self) -> (u64, Digest32) {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        (log.frames, log.head)
    }

    /// Shuts the gate, syncs the log and writes its head, in hex, beside it.
    /// A request that still arrives is refused, so the head stays the last
    /// decision's. A log that is no longer this gate's, or no longer stands
    /// under its name (a rotation moves it), gets no head and is an error.
    pub fn finish(&self) -> Result<(u64, Digest32), OmError> {
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.shut = Some("the server is stopping and the log is closed");
        let path = head_path(&self.path);
        if !log.stands() || !same_file(&log.file, &self.path) {
            return Err(refused(format_args!(
                "{}: {NOT_OURS}, or moved; no head is written for it. It had {} decisions and \
                 ended at {}",
                self.path.display(),
                log.frames,
                log.head
            )));
        }
        let written = log.file.sync_all().and_then(|()| {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            writeln!(f, "{}", log.head)?;
            f.sync_all()
        });
        written.map_err(|e| refused(format_args!("{}: {e}", path.display())))?;
        Ok((log.frames, log.head))
    }
}

/// Whether `path` names the open file.
fn same_file(file: &File, path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let id = |m: std::fs::Metadata| (m.dev(), m.ino());
        let there = std::fs::metadata(path).map(id).ok();
        there.is_some() && there == file.metadata().map(id).ok()
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        path.exists()
    }
}

/// Checks a whole log and returns its frame count: every frame
/// ([`verify_frames`]), and the last digest equal to `head`.
pub fn verify_log(bytes: &[u8], policy: &EdgePolicy, head: &Digest32) -> Result<u64, OmError> {
    let (seq, last) = verify_frames(bytes, policy)?;
    if last != *head {
        return Err(refused(format_args!(
            "the log ends at {last} after {seq} frames, not at the head given"
        )));
    }
    Ok(seq)
}

/// Checks the frames of a log and returns their count and the last digest: the
/// header; every frame's digest; the chain; `policy` named by every frame;
/// every verdict decided again from its own frame and found equal; nothing
/// read on a public route. A refusal names the frame and the byte. A log cut
/// at the end of a frame passes: only a head from elsewhere shows that.
pub fn verify_frames(bytes: &[u8], policy: &EdgePolicy) -> Result<(u64, Digest32), OmError> {
    let mut r = Reader::new(bytes, 0);
    r.magic(LOG_MAGIC, "log")?;
    r.version(LOG_VERSION, "log")?;
    let digest = policy.digest();
    let (mut seq, mut prev) = (0u64, Digest32::ZERO);
    while r.at < bytes.len() {
        let start = r.at;
        let bad = |what: &str| refused(format_args!("frame {seq}: {what} (offset={start})"));
        let len = r.u32()? as usize;
        if len > MAX_DECISION_BYTES {
            return Err(bad("its length is over a decision's"));
        }
        let at = r.at;
        let body = r.take(len)?;
        let named = r.digest()?;
        if sha256(body) != named {
            return Err(bad("its digest is not its body's"));
        }
        let d = DecisionBody::decode_at(body, at)?;
        if d.seq != seq || d.prev != prev {
            return Err(bad("it does not follow the frame before it"));
        }
        if d.policy != digest {
            return Err(bad("it was decided under another policy"));
        }
        if policy.public.holds(d.route) != (d.shown == Presented::Unread) {
            return Err(bad("what it read does not fit its route"));
        }
        if decide(policy, d.route, &d.shown) != d.verdict {
            return Err(bad("its verdict is not what the policy decides"));
        }
        prev = named;
        seq += 1;
    }
    Ok((seq, prev))
}

/// Reads fields in order. `base` is where `bytes` starts in its file, so a
/// refusal names the byte the reader of the file will find.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Reader<'a> {
        Reader { bytes, at: 0, base }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let rest = &self.bytes[self.at..];
        let Some(field) = rest.get(..n) else {
            return Err(self.bad("the input ends inside a field", self.at));
        };
        self.at += n;
        Ok(field)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], OmError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, OmError> {
        self.array::<1>().map(|[b]| b)
    }

    fn tag(&mut self) -> Result<u8, OmError> {
        self.u8()
    }

    fn u32(&mut self) -> Result<u32, OmError> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, OmError> {
        self.array().map(u64::from_le_bytes)
    }

    fn digest(&mut self) -> Result<Digest32, OmError> {
        self.array().map(Digest32)
    }

    fn magic(&mut self, want: &[u8], what: &str) -> Result<(), OmError> {
        let at = self.at;
        if self.take(want.len())? != want {
            return Err(self.bad(&format!("not a {what}"), at));
        }
        Ok(())
    }

    fn version(&mut self, want: u16, what: &str) -> Result<(), OmError> {
        let at = self.at;
        if self.array().map(u16::from_le_bytes)? != want {
            return Err(self.bad(&format!("unknown {what} version"), at));
        }
        Ok(())
    }

    fn end(&self, what: &str) -> Result<(), OmError> {
        if self.at != self.bytes.len() {
            return Err(self.bad(&format!("bytes after the {what}"), self.at));
        }
        Ok(())
    }

    /// The byte just read is no value of `what`.
    fn unknown_tag(&self, what: &str) -> OmError {
        self.bad(&format!("unknown {what}"), self.at - 1)
    }

    fn bad(&self, what: &str, at: usize) -> OmError {
        refused(format_args!("{what} (offset={})", self.base + at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &[u8] = b"0123456789abcdef0123456789abcdef";
    const CLASSES: [RouteClass; 4] = [
        RouteClass::Health,
        RouteClass::Describe,
        RouteClass::Generate,
        RouteClass::Unknown,
    ];

    fn token_policy() -> EdgePolicy {
        EdgePolicy::token(CredentialDigest::of(TOKEN))
    }

    fn bearer(token: &[u8]) -> Vec<u8> {
        [b"Bearer ", token].concat()
    }

    /// A folder of this test's own, removed when it is dropped.
    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("om-auth-{name}-{}", std::process::id()));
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

    fn every_decision() -> Vec<DecisionBody> {
        let c = CredentialDigest::of(TOKEN);
        let shown = [
            Presented::None,
            Presented::Malformed,
            Presented::TooLong,
            Presented::Bearer(c),
            Presented::Unread,
        ];
        let verdicts = [
            Verdict::Admit(Principal::Anonymous),
            Verdict::Admit(Principal::Operator { credential: c }),
            Verdict::Deny(DenyCause::NoCredential),
            Verdict::Deny(DenyCause::MalformedCredential),
            Verdict::Deny(DenyCause::CredentialTooLong),
            Verdict::Deny(DenyCause::WrongCredential),
        ];
        let mut out = Vec::new();
        for route in CLASSES {
            for shown in shown {
                for verdict in verdicts {
                    out.push(DecisionBody {
                        seq: u64::MAX - out.len() as u64,
                        prev: sha256(b"prev"),
                        policy: sha256(b"policy"),
                        route,
                        shown,
                        verdict,
                    });
                }
            }
        }
        out
    }

    #[test]
    fn auth_records_come_back_as_they_were_and_only_so() {
        for p in [EdgePolicy::open(), token_policy()] {
            let bytes = p.encode();
            assert_eq!(EdgePolicy::decode(&bytes), Ok(p));
            for n in 0..bytes.len() {
                assert!(EdgePolicy::decode(&bytes[..n]).is_err(), "cut at {n}");
            }
            assert!(EdgePolicy::decode(&[&bytes[..], &[0]].concat()).is_err());
        }
        let mut longest = 0;
        for d in every_decision() {
            let bytes = d.encode();
            longest = longest.max(bytes.len());
            assert_eq!(DecisionBody::decode(&bytes), Ok(d));
            for n in 0..bytes.len() {
                assert!(DecisionBody::decode(&bytes[..n]).is_err(), "cut at {n}");
            }
            assert!(DecisionBody::decode(&[&bytes[..], &[1]].concat()).is_err());
        }
        assert_eq!(longest, MAX_DECISION_BYTES);
    }

    #[test]
    fn auth_decoders_name_the_byte_they_refuse() {
        let policy = token_policy().encode();
        let decision = every_decision()[3].encode();
        // (record, byte to write, value, words)
        let at = |bytes: &[u8], i: usize, v: u8| {
            let mut b = bytes.to_vec();
            b[i] = v;
            b
        };
        let says = |e: Result<(), OmError>, words: &str| {
            let text = e.unwrap_err().to_string();
            assert!(text.contains(words), "{text:?} does not say {words:?}");
        };
        let p = |b: Vec<u8>| EdgePolicy::decode(&b).map(drop);
        let d = |b: Vec<u8>| DecisionBody::decode(&b).map(drop);
        says(p(at(&policy, 3, b'x')), "not a policy (offset=0)");
        says(p(at(&policy, 14, 2)), "unknown policy version (offset=14)");
        says(
            p(at(&policy, 16, 0x10)),
            "unknown public routes (offset=16)",
        );
        for tag in [0, 3, 255] {
            says(p(at(&policy, 17, tag)), "unknown credential (offset=17)");
        }
        says(d(at(&decision, 0, b'x')), "not a decision (offset=0)");
        says(
            d(at(&decision, 16, 2)),
            "unknown decision version (offset=16)",
        );
        for tag in [0, 5, 255] {
            says(d(at(&decision, 90, tag)), "unknown route (offset=90)");
        }
        for tag in [0, 6, 255] {
            says(d(at(&decision, 91, tag)), "unknown shown value (offset=91)");
        }
        // `every_decision()[3]` showed nothing and was denied: its verdict
        // and cause are the last two bytes.
        for tag in [0, 3] {
            says(d(at(&decision, 92, tag)), "unknown verdict (offset=92)");
        }
        for tag in [0, 5] {
            says(d(at(&decision, 93, tag)), "unknown cause (offset=93)");
        }
        says(d(at(&decision, 92, 1)), "the input ends inside a field");
        let mut admitted = decision.clone();
        admitted[92..94].copy_from_slice(&[1, 3]);
        says(d(admitted), "unknown principal (offset=93)");
    }

    #[test]
    fn auth_reads_one_bearer_credential_and_nothing_near_it() {
        let ok = Presented::Bearer(CredentialDigest::of(TOKEN));
        assert_eq!(presented(Shown::Absent), Presented::None);
        assert_eq!(presented(Shown::Many), Presented::Malformed);
        for scheme in ["Bearer", "bearer", "BEARER"] {
            let v = [scheme.as_bytes(), b" ", TOKEN].concat();
            assert_eq!(presented(Shown::One(&v)), ok, "{scheme}");
        }
        for bad in [
            &b""[..],
            b"Bearer",
            b"Bearer ",
            b"Bearer  two-spaces",
            b"Bearer a b",
            b"Bearer tab\there",
            b"Bearer caf\xc3\xa9",
            b"Bearer\tx",
            b"BearerX abc",
            b"Basic dXNlcjpwYXNz",
            b"0123456789abcdef0123456789abcdef",
        ] {
            assert_eq!(presented(Shown::One(bad)), Presented::Malformed, "{bad:?}");
        }
        let longest = bearer(&[b'a'; MAX_TOKEN_BYTES]);
        assert!(matches!(
            presented(Shown::One(&longest)),
            Presented::Bearer(_)
        ));
        let over = bearer(&[b'a'; MAX_TOKEN_BYTES + 1]);
        assert_eq!(presented(Shown::One(&over)), Presented::TooLong);
        // The digest is tagged: it is not the plain SHA-256 of the token.
        assert_ne!(CredentialDigest::of(TOKEN).0, sha256(TOKEN));
    }

    /// No token gives a digest this near another's, so the comparison is
    /// tried on digests made for it: one bit apart, at every bit.
    #[test]
    fn auth_digests_are_compared_to_the_last_bit() {
        let c = CredentialDigest::of(TOKEN);
        assert!(c.same(&c) && c == c);
        for bit in 0..256 {
            let mut near = c;
            near.0 .0[bit / 8] ^= 1 << (bit % 8);
            assert!(!c.same(&near) && c != near, "bit {bit}");
        }
    }

    #[test]
    fn auth_decides_by_the_whole_table() {
        let c = CredentialDigest::of(TOKEN);
        // The nearest wrong tokens: the last byte, the first byte, one short.
        let mut near = TOKEN.to_vec();
        near[31] ^= 1;
        let mut first = TOKEN.to_vec();
        first[0] ^= 1;
        let wrong = [&near[..], &first, &TOKEN[..31]].map(CredentialDigest::of);
        let policy = token_policy();
        for route in CLASSES {
            let public = route == RouteClass::Health;
            let expect = |v: Verdict| {
                if public {
                    Verdict::Admit(Principal::Anonymous)
                } else {
                    v
                }
            };
            let table = [
                (Presented::None, Verdict::Deny(DenyCause::NoCredential)),
                (Presented::Unread, Verdict::Deny(DenyCause::NoCredential)),
                (
                    Presented::Malformed,
                    Verdict::Deny(DenyCause::MalformedCredential),
                ),
                (
                    Presented::TooLong,
                    Verdict::Deny(DenyCause::CredentialTooLong),
                ),
                (
                    Presented::Bearer(c),
                    Verdict::Admit(Principal::Operator { credential: c }),
                ),
            ];
            for (shown, verdict) in table {
                assert_eq!(decide(&policy, route, &shown), expect(verdict));
                assert_eq!(
                    decide(&EdgePolicy::open(), route, &shown),
                    Verdict::Admit(Principal::Anonymous)
                );
            }
            for w in wrong {
                assert_eq!(
                    decide(&policy, route, &Presented::Bearer(w)),
                    expect(Verdict::Deny(DenyCause::WrongCredential))
                );
            }
            // A policy that opens nothing and holds no credential, which only
            // a decoder can make, admits nobody.
            let shut = EdgePolicy {
                public: RouteMask::NONE,
                credential: None,
            };
            assert_eq!(
                decide(&shut, route, &Presented::Bearer(c)),
                Verdict::Deny(DenyCause::WrongCredential)
            );
        }
        assert!(EdgePolicy::open().is_open() && !policy.is_open());
    }

    /// Every path the listener routes has a class, and every other path is
    /// `Unknown`, which a token policy gates.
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

    fn fill(gate: &Gate) {
        let right = bearer(TOKEN);
        let wrong = bearer(b"not-it");
        for (route, shown) in [
            (RouteClass::Health, Shown::Absent),
            (RouteClass::Generate, Shown::One(&right)),
            (RouteClass::Generate, Shown::One(&wrong)),
            (RouteClass::Unknown, Shown::Many),
            (RouteClass::Describe, Shown::Absent),
        ] {
            gate.record(route, shown).unwrap();
        }
    }

    #[test]
    fn auth_log_verifies_and_every_changed_byte_is_refused() {
        let dir = Dir::new("log");
        let path = dir.0.join("auth.log");
        let gate = Gate::open(token_policy(), &path).unwrap();
        fill(&gate);
        let (frames, head) = gate.finish().unwrap();
        assert_eq!(frames, 5);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(verify_log(&bytes, &token_policy(), &head), Ok(5));
        assert_eq!(
            std::fs::read_to_string(head_path(&path)).unwrap(),
            format!("{head}\n")
        );
        for i in 0..bytes.len() {
            for flip in [0x01, 0x80] {
                let mut b = bytes.clone();
                b[i] ^= flip;
                assert!(
                    verify_log(&b, &token_policy(), &head).is_err(),
                    "byte {i} ^ {flip:#x}"
                );
            }
        }
        for n in 0..bytes.len() {
            assert!(verify_log(&bytes[..n], &token_policy(), &head).is_err());
        }
        // Another policy, another credential, another head.
        for p in [
            EdgePolicy::open(),
            EdgePolicy::token(CredentialDigest::of(b"other")),
        ] {
            assert!(verify_log(&bytes, &p, &head).is_err());
        }
        assert!(verify_log(&bytes, &token_policy(), &Digest32::ZERO).is_err());
        // An empty log ends at the zero head.
        assert_eq!(
            verify_log(&log_header(), &token_policy(), &Digest32::ZERO),
            Ok(0)
        );
    }

    /// R15, finding 3: one frame in the middle changed and its own digest made
    /// right again. Only the link of the next frame shows it.
    #[test]
    fn auth_log_a_frame_rewritten_whole_breaks_the_chain() {
        let dir = Dir::new("link");
        let path = dir.0.join("auth.log");
        let gate = Gate::open(EdgePolicy::open(), &path).unwrap();
        for route in [
            RouteClass::Generate,
            RouteClass::Health,
            RouteClass::Generate,
        ] {
            gate.record(route, Shown::Absent).unwrap();
        }
        let (_, head) = gate.finish().unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let mut at = log_header().len();
        let mut spans = Vec::new();
        while at < bytes.len() {
            let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            spans.push(at + 4..at + 4 + len);
            at += 4 + len + 32;
        }
        assert_eq!(spans.len(), 3);
        let own = |b: &mut Vec<u8>, n: usize, route: RouteClass| {
            let body = &b[spans[n].clone()];
            let mut d = DecisionBody::decode_at(body, 0).unwrap();
            d.route = route;
            let body = d.encode();
            assert_eq!(body.len(), spans[n].len());
            let end = spans[n].end;
            b[spans[n].clone()].copy_from_slice(&body);
            b[end..end + 32].copy_from_slice(&sha256(&body).0);
        };
        own(&mut bytes, 0, RouteClass::Generate);
        assert_eq!(verify_log(&bytes, &EdgePolicy::open(), &head), Ok(3));
        own(&mut bytes, 0, RouteClass::Describe);
        let e = verify_log(&bytes, &EdgePolicy::open(), &head).unwrap_err();
        let e = e.to_string();
        assert!(e.contains("frame 1: it does not follow"), "{e}");
    }

    /// R15, finding 7: a log that is removed, cut, added to or moved while the
    /// server runs.
    #[cfg(unix)]
    #[test]
    fn auth_a_log_taken_from_under_the_gate_is_noticed() {
        type Take = fn(&Path);
        let cases: [(&str, Take); 4] = [
            ("removed", |p| std::fs::remove_file(p).unwrap()),
            ("cut", |p| {
                let f = OpenOptions::new().write(true).open(p).unwrap();
                f.set_len(0).unwrap();
            }),
            ("added", |p| {
                let mut f = OpenOptions::new().append(true).open(p).unwrap();
                f.write_all(b"x").unwrap();
            }),
            ("moved", |p| {
                std::fs::rename(p, p.with_extension("1")).unwrap();
                std::fs::write(p, b"").unwrap();
            }),
        ];
        for (name, take) in cases {
            let dir = Dir::new(name);
            let path = dir.0.join("auth.log");
            let gate = Gate::open(EdgePolicy::open(), &path).unwrap();
            let ask = || gate.record(RouteClass::Generate, Shown::Absent);
            ask().unwrap();
            take(&path);
            // A moved log is still written to; the stop says that it moved.
            assert_eq!(ask().is_ok(), name == "moved", "{name}");
            let e = gate.finish().unwrap_err().to_string();
            assert!(e.contains("no head is written"), "{name}: {e}");
            assert!(!head_path(&path).exists(), "{name}");
        }
    }

    /// A log whose every digest and link is right, but whose third verdict
    /// admits what the policy denies, or whose frames are swapped: what a
    /// writer with the file could make. It is refused by the rule, not by a
    /// digest.
    #[test]
    fn auth_log_is_decided_again_not_only_hashed() {
        let policy = token_policy();
        let wrong = CredentialDigest::of(b"not-it");
        let build = |edit: &dyn Fn(&mut Vec<DecisionBody>)| {
            let mut frames = vec![
                DecisionBody {
                    seq: 0,
                    prev: Digest32::ZERO,
                    policy: policy.digest(),
                    route: RouteClass::Health,
                    shown: Presented::Unread,
                    verdict: Verdict::Admit(Principal::Anonymous),
                },
                DecisionBody {
                    seq: 1,
                    prev: Digest32::ZERO,
                    policy: policy.digest(),
                    route: RouteClass::Generate,
                    shown: Presented::Bearer(wrong),
                    verdict: Verdict::Deny(DenyCause::WrongCredential),
                },
            ];
            edit(&mut frames);
            let (mut log, mut prev) = (log_header(), Digest32::ZERO);
            for f in &mut frames {
                f.prev = prev;
                let body = f.encode();
                prev = sha256(&body);
                log.extend((body.len() as u32).to_le_bytes());
                log.extend(&body);
                log.extend(prev.0);
            }
            verify_log(&log, &policy, &prev).map_err(|e| e.to_string())
        };
        assert_eq!(build(&|_| {}), Ok(2));
        let says = |r: Result<u64, String>, words: &str| {
            let text = r.unwrap_err();
            assert!(text.contains(words), "{text:?} does not say {words:?}");
        };
        says(
            build(&|f| f[1].verdict = Verdict::Admit(Principal::Operator { credential: wrong })),
            "frame 1: its verdict is not what the policy decides",
        );
        says(
            build(&|f| f.swap(0, 1)),
            "frame 0: it does not follow the frame before it",
        );
        says(
            build(&|f| f[1].seq = 7),
            "frame 1: it does not follow the frame before it",
        );
        says(
            build(&|f| f[0].shown = Presented::Bearer(wrong)),
            "frame 0: what it read does not fit its route",
        );
        says(
            build(&|f| f[1].shown = Presented::Unread),
            "frame 1: what it read does not fit its route",
        );
        says(
            build(&|f| f[1].policy = EdgePolicy::open().digest()),
            "frame 1: it was decided under another policy",
        );
    }

    #[test]
    fn auth_log_is_written_once_and_for_its_owner() {
        let dir = Dir::new("once");
        let path = dir.0.join("auth.log");
        let gate = Gate::open(EdgePolicy::open(), &path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let again = Gate::open(EdgePolicy::open(), &path).unwrap_err();
        assert!(again.to_string().contains("not empty"), "{again}");
        gate.finish().unwrap();
        assert!(gate.finish().is_err(), "a head is written once");
        // A connection that outlived the drain is not decided on any more.
        let late = gate.record(RouteClass::Health, Shown::Absent).unwrap_err();
        assert!(late.to_string().contains("the log is closed"), "{late}");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            verify_log(&bytes, &EdgePolicy::open(), &gate.head().1),
            Ok(0)
        );
        // The log moved away and its head left behind.
        std::fs::remove_file(&path).unwrap();
        let stale = Gate::open(EdgePolicy::open(), &path).unwrap_err();
        assert!(stale.to_string().contains("earlier log"), "{stale}");
        // An empty file no other account has a right on is taken (one that
        // stood open is refused: `auth_log_is_refused_as_it_stands`).
        let empty = dir.0.join("empty.log");
        File::create(&empty).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&empty, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        assert!(Gate::open(EdgePolicy::open(), &empty).is_ok());
        assert!(Gate::open(EdgePolicy::open(), &dir.0).is_err());
    }

    /// Second review, finding SP-5. Anything at the name of the log's head
    /// stops the start, a link that points nowhere too: the head is made as
    /// a new file at shutdown, and a link there let the server serve its
    /// whole run and end with no head. Control: with the link gone the same
    /// log opens.
    #[cfg(unix)]
    #[test]
    fn auth_log_head_name_holds_nothing_at_the_start_not_even_a_link_to_nowhere() {
        let dir = Dir::new("head-link");
        let path = dir.0.join("auth.log");
        let head = head_path(&path);
        let kept = dir.0.join("kept");
        std::fs::write(&kept, b"kept\n").unwrap();
        for target in [dir.0.join("nowhere"), kept.clone()] {
            std::os::unix::fs::symlink(&target, &head).unwrap();
            let e = Gate::open(token_policy(), &path).unwrap_err().to_string();
            assert!(
                e.contains("auth.log.head: a link") && e.contains("remove it or name another log"),
                "{e}"
            );
            // Refused before the log was made, and nothing was written
            // through the link.
            assert!(
                std::fs::symlink_metadata(&path).is_err(),
                "the log was made"
            );
            assert!(std::fs::symlink_metadata(dir.0.join("nowhere")).is_err());
            assert_eq!(std::fs::read(&kept).unwrap(), b"kept\n");
            std::fs::remove_file(&head).unwrap();
        }
        let gate = Gate::open(token_policy(), &path).unwrap();
        gate.finish().unwrap();
        assert!(std::fs::symlink_metadata(&head).unwrap().is_file());
    }

    /// Second review, findings SP-3 and SP-4. A log that is refused is
    /// refused as it stands: an earlier log keeps the mode its operator
    /// gave it (a group's read for a log shipper) and its bytes, and an
    /// empty file that other accounts can read is not closed and taken,
    /// because whoever opened it before the start would go on reading it.
    /// Control: an empty file closed to others is taken, and a name nothing
    /// stands at is made closed.
    #[cfg(unix)]
    #[test]
    fn auth_log_is_refused_as_it_stands() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Dir::new("as-it-stands");
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let with_mode = |name: &str, bytes: &[u8], mode: u32| {
            let path = dir.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            path
        };
        // (a) An earlier log, readable by its group.
        let earlier = with_mode("earlier.log", b"an earlier log\n", 0o640);
        let e = Gate::open(token_policy(), &earlier)
            .unwrap_err()
            .to_string();
        assert!(e.contains("not empty; a log is written once"), "{e}");
        assert_eq!(mode(&earlier), 0o640);
        assert_eq!(std::fs::read(&earlier).unwrap(), b"an earlier log\n");
        // (b) An empty file made ready beforehand, readable by everyone.
        for open in [0o644, 0o660, 0o604] {
            let ready = with_mode(&format!("ready-{open:o}.log"), b"", open);
            let e = Gate::open(token_policy(), &ready).unwrap_err().to_string();
            assert!(
                e.contains(&format!(
                    "the file can be read or written by other accounts (mode {open:04o})"
                )) && e.contains("would read every decision written to it")
                    && e.contains("remove it and the gate makes it closed (mode 0600)"),
                "{e}"
            );
            assert_eq!(mode(&ready), open);
            assert_eq!(std::fs::read(&ready).unwrap(), b"");
            assert!(std::fs::symlink_metadata(head_path(&ready)).is_err());
        }
        // (c) The control: closed to others it is taken, and what is not
        // there is made closed.
        let closed = with_mode("closed.log", b"", 0o600);
        drop(Gate::open(token_policy(), &closed).unwrap());
        assert_eq!(mode(&closed), 0o600);
        assert_eq!(std::fs::read(&closed).unwrap(), log_header());
        let made = dir.0.join("made.log");
        drop(Gate::open(token_policy(), &made).unwrap());
        assert_eq!(mode(&made), 0o600);
    }

    /// Second review, finding SP-4, the case the first look cannot see: the
    /// name changed between that look and the open, and the shared rule
    /// closed a file that stood open. The gate does not take it. The rule
    /// has set its mode by then, which the refusal says. Control: a file
    /// that was closed, and one the rule makes, are handed back.
    #[cfg(unix)]
    #[test]
    fn auth_log_the_rule_had_to_close_is_not_taken() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Dir::new("closed-late");
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let open = dir.0.join("open.log");
        std::fs::write(&open, b"").unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o644)).unwrap();
        let e = open_own_log(&open).unwrap_err().to_string();
        assert!(
            e.contains("could be read or written by other accounts when the gate opened it")
                && e.contains("its mode is 0600 now")
                && e.contains("remove it and the gate makes it closed"),
            "{e}"
        );
        assert_eq!(mode(&open), 0o600);
        // The same file, closed now, and a name nothing stands at.
        assert!(open_own_log(&open).is_ok());
        let new = dir.0.join("new.log");
        assert!(open_own_log(&new).is_ok());
        assert_eq!(mode(&new), 0o600);
    }

    /// Third review, finding R3-1. A log named with a separator after it
    /// (`FILE/`, `FILE/.`) is the log `FILE`, and is held to the same looks.
    /// With the name as given both looks passed, because the system answers
    /// that `FILE` is not a directory: an earlier log and an empty file that
    /// stood open were set to mode 0600 by the open and then refused, and a
    /// new log served its run and ended with no head, which was looked for
    /// at `FILE/.head`. Control: the same three with the plain name, the
    /// first turn of the loop.
    #[cfg(unix)]
    #[test]
    fn auth_log_named_with_a_trailing_separator_is_the_same_log() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Dir::new("trailing");
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let with_mode = |name: String, bytes: &[u8], mode: u32| {
            let path = dir.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            path
        };
        // The name as it is given on the command line.
        let given = |path: &Path, tail: &str| {
            let mut name = path.as_os_str().to_owned();
            name.push(tail);
            PathBuf::from(name)
        };
        for (n, tail) in ["", "/", "/."].into_iter().enumerate() {
            // An earlier log, readable by its group: refused as not empty,
            // by its plain name, with its mode and bytes as they were.
            let earlier = with_mode(format!("earlier-{n}.log"), b"an earlier log\n", 0o640);
            let e = Gate::open(token_policy(), &given(&earlier, tail))
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(&format!(
                    "earlier-{n}.log: the file is not empty; a log is written once"
                )),
                "{tail:?}: {e}"
            );
            assert_eq!(mode(&earlier), 0o640, "{tail:?}");
            assert_eq!(
                std::fs::read(&earlier).unwrap(),
                b"an earlier log\n",
                "{tail:?}"
            );
            // An empty file readable by everyone: refused with its mode
            // named, and not closed.
            let ready = with_mode(format!("ready-{n}.log"), b"", 0o644);
            let e = Gate::open(token_policy(), &given(&ready, tail))
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(&format!(
                    "ready-{n}.log: the file can be read or written by other accounts (mode 0644)"
                )),
                "{tail:?}: {e}"
            );
            assert_eq!(mode(&ready), 0o644, "{tail:?}");
            assert!(
                std::fs::symlink_metadata(head_path(&ready)).is_err(),
                "{tail:?}"
            );
            // A new log: opened, closed to others, and its head is written
            // beside it under the plain name.
            let new = dir.0.join(format!("new-{n}.log"));
            let gate = Gate::open(token_policy(), &given(&new, tail)).unwrap();
            assert_eq!(mode(&new), 0o600, "{tail:?}");
            // The gate says the name it keeps, which is the plain one
            // (fourth review, finding S4-5).
            assert_eq!(gate.path(), new, "{tail:?}");
            fill(&gate);
            let (frames, head) = gate
                .finish()
                .unwrap_or_else(|e| panic!("{tail:?}: no head: {e}"));
            assert_eq!(frames, 5, "{tail:?}");
            assert_eq!(
                std::fs::read_to_string(dir.0.join(format!("new-{n}.log.head"))).unwrap(),
                format!("{head}\n"),
                "{tail:?}"
            );
            let bytes = std::fs::read(&new).unwrap();
            assert_eq!(
                verify_log(&bytes, &token_policy(), &head),
                Ok(5),
                "{tail:?}"
            );
        }
    }

    /// Third review, finding R3-1, the look at the head's name. Every error
    /// but "nothing is there" passed that look. A log whose name the system
    /// takes and whose head's name it does not (251 bytes, 256 with `.head`
    /// where a name has 255 at most) started, served, and ended with no
    /// head. It is refused at the start, by the head's name and with the
    /// system's error, before the log is made. Control: one byte shorter the
    /// head's name fits, the log opens and its head is written.
    ///
    /// Fourth review, finding S4-6. The case stands on a file name of at
    /// most 255 bytes, and the test took that for granted: on a file system
    /// with another limit it failed with the system's error. The limit of
    /// the test's own folder is asked first, with a name of 255 bytes and
    /// one of 256 made there. Where 255 is not the limit the case cannot be
    /// made as written, and the test says so and returns.
    #[cfg(unix)]
    #[test]
    fn auth_log_whose_head_name_cannot_be_looked_at_is_refused_at_the_start() {
        let dir = Dir::new("head-name");
        let made = |bytes: usize| {
            let name = dir.0.join("n".repeat(bytes));
            let made = File::create(&name).map(drop);
            let _ = std::fs::remove_file(&name);
            made
        };
        let (fits, over) = (made(255), made(256));
        let too_long = |e: &std::io::Error| e.kind() == std::io::ErrorKind::InvalidFilename;
        if fits.is_err() || !over.as_ref().is_err_and(too_long) {
            let found = |made: &std::io::Result<()>| match made {
                Ok(()) => "was made".to_string(),
                Err(e) => format!("was refused ({e})"),
            };
            eprintln!(
                "NOT CHECKED (machine): a sign-in log whose head's name the system does not \
                 take is refused at the start. The case needs a folder whose file names end at \
                 255 bytes; in {} a name of 255 bytes {} and a name of 256 bytes {}. Run this \
                 test with its temporary folder (TMPDIR) on a file system with that limit \
                 (ext4, tmpfs, APFS).",
                dir.0.display(),
                found(&fits),
                found(&over)
            );
            return;
        }
        let long = dir.0.join("l".repeat(251));
        let system = std::fs::symlink_metadata(head_path(&long))
            .expect_err("a name of 256 bytes is one this file system takes")
            .to_string();
        let e = Gate::open(token_policy(), &long).unwrap_err().to_string();
        assert!(
            e.contains(".head: cannot look at the name of this log's head")
                && e.contains(&system)
                && e.contains("name a log whose head can be written beside it"),
            "{e} (the system's error: {system})"
        );
        assert!(
            std::fs::symlink_metadata(&long).is_err(),
            "the log was made"
        );
        let fits = dir.0.join("l".repeat(250));
        let gate = Gate::open(token_policy(), &fits).unwrap();
        gate.finish().unwrap();
        assert!(std::fs::symlink_metadata(head_path(&fits))
            .unwrap()
            .is_file());
    }

    /// A panic while the log is held may have left it anywhere.
    #[test]
    fn auth_admits_nothing_after_a_panic_with_the_log() {
        let dir = Dir::new("panic");
        let gate = Gate::open(EdgePolicy::open(), &dir.0.join("auth.log")).unwrap();
        gate.record(RouteClass::Health, Shown::Absent).unwrap();
        std::thread::scope(|s| {
            let held = s.spawn(|| {
                let _log = gate.log.lock().unwrap();
                panic!("this test's own");
            });
            assert!(held.join().is_err());
        });
        let after = gate.record(RouteClass::Health, Shown::Absent).unwrap_err();
        assert!(after.to_string().contains("lost to a panic"), "{after}");
        assert_eq!(gate.head().0, 1);
    }

    /// Packet HARDEN-1. Under a token, callers with no right credential get
    /// `REFUSAL_BURST` frames at once and `REFUSALS_PER_SECOND` a second after
    /// that; the rest are counted. The operator is written through all of it,
    /// and the log still verifies.
    #[test]
    fn auth_a_flood_without_the_credential_is_counted_not_written() {
        use std::time::{Duration, Instant};
        let dir = Dir::new("flood");
        let path = dir.0.join("auth.log");
        let gate = Gate::open(token_policy(), &path).unwrap();
        let (right, wrong) = (
            bearer(TOKEN),
            bearer(b"not-the-token-of-this-server-at-all"),
        );
        let t0 = Instant::now();
        let mut written = 0u64;
        let mut spared = (0u64, 0u64);
        // 4,000 at one instant: refusals on a gated route, and the public one.
        for i in 0..4000u32 {
            let (route, shown) = match i % 4 {
                0 => (RouteClass::Generate, Shown::One(&wrong)),
                1 => (RouteClass::Unknown, Shown::Absent),
                2 => (RouteClass::Describe, Shown::Many),
                _ => (RouteClass::Health, Shown::Absent),
            };
            match gate.check(route, shown, t0).unwrap() {
                Checked::Recorded(r) => {
                    assert_eq!(r.seq(), written);
                    written += 1;
                }
                Checked::Spared(s) => {
                    // A public route is served; anything else is refused.
                    match s.pass(()) {
                        Ok(admitted) => {
                            assert_eq!(route, RouteClass::Health);
                            assert_eq!(admitted.seq(), None);
                            spared.0 += 1;
                        }
                        Err(cause) => {
                            assert_ne!(route, RouteClass::Health);
                            assert_eq!(
                                Verdict::Deny(cause),
                                decide(gate.policy(), route, &presented(shown))
                            );
                            spared.1 += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(written, u64::from(REFUSAL_BURST));
        assert_eq!(spared.0 + spared.1, 4000 - written);
        assert!(spared.0 > 0 && spared.1 > 0);
        assert_eq!(gate.unrecorded(), 4000 - written);

        // The operator is recorded while the rate has no room at all.
        for _ in 0..500 {
            match gate
                .check(RouteClass::Generate, Shown::One(&right), t0)
                .unwrap()
            {
                Checked::Recorded(r) => {
                    assert!(matches!(
                        r.verdict(),
                        Verdict::Admit(Principal::Operator { .. })
                    ));
                    written += 1;
                }
                Checked::Spared(_) => panic!("the operator's admission was not written"),
            }
        }
        assert_eq!(gate.unrecorded(), 4000 - u64::from(REFUSAL_BURST));

        // One second gives back the rate, an hour gives back the burst and no
        // more, and a clock read backwards gives nothing.
        let after = |d: Duration, asks: u32| {
            (0..asks)
                .filter(|_| {
                    let now = t0 + d;
                    matches!(
                        gate.check(RouteClass::Generate, Shown::Absent, now)
                            .unwrap(),
                        Checked::Recorded(_)
                    )
                })
                .count() as u32
        };
        assert_eq!(after(Duration::from_millis(999), 100), 31);
        assert_eq!(after(Duration::from_millis(1000), 100), 1);
        assert_eq!(after(Duration::from_secs(2), 100), REFUSALS_PER_SECOND);
        assert_eq!(after(Duration::from_secs(1), 100), 0);
        assert_eq!(after(Duration::from_secs(3600), 1000), REFUSAL_BURST);

        let (frames, head) = gate.head();
        assert_eq!(frames, written + 31 + 1 + 32 + 256);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(verify_log(&bytes, gate.policy(), &head), Ok(frames));
        assert!(
            (bytes.len() as u64) < 1200 * (4 + MAX_DECISION_BYTES as u64 + 32),
            "a flood of 5,900 requests wrote {} bytes",
            bytes.len()
        );
    }

    /// HARDEN-1 review, SE-1. The rate is kept however often it is asked
    /// for: a caller asking every 100 microseconds, ten times in each
    /// millisecond the bucket counts in, is still written at the stated rate
    /// once the burst is gone. Before the fix every one of those calls dropped
    /// the part of a millisecond it had not counted, and this wrote the burst
    /// and nothing after it.
    #[test]
    fn auth_a_flood_faster_than_the_clock_counts_is_written_at_the_rate() {
        use std::time::{Duration, Instant};
        for (step_us, seconds) in [(100u64, 2u64), (250, 2), (999, 3), (1500, 3), (7, 1)] {
            let dir = Dir::new(&format!("fast-flood-{step_us}"));
            let path = dir.0.join("auth.log");
            let gate = Gate::open(token_policy(), &path).unwrap();
            let t0 = Instant::now();
            let asks = seconds * 1_000_000 / step_us;
            let mut written = 0u64;
            for n in 0..=asks {
                let now = t0 + Duration::from_micros(n * step_us);
                match gate
                    .check(RouteClass::Generate, Shown::Absent, now)
                    .unwrap()
                {
                    Checked::Recorded(r) => {
                        assert_eq!(r.seq(), written);
                        written += 1;
                    }
                    Checked::Spared(s) => assert!(s.pass(()).is_err()),
                }
            }
            // The burst, then the rate for the whole seconds that passed; the
            // last ask falls within one step of the end, so at most one frame
            // of the rate is still owed.
            let owed = u64::from(REFUSAL_BURST) + seconds * u64::from(REFUSALS_PER_SECOND);
            assert!(
                (owed - 1..=owed).contains(&written),
                "every {step_us} us for {seconds} s: {written} written, {owed} owed"
            );
            assert_eq!(gate.unrecorded(), asks + 1 - written);
            let (frames, head) = gate.head();
            assert_eq!(frames, written);
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(verify_log(&bytes, gate.policy(), &head), Ok(frames));
        }
    }

    #[test]
    fn auth_a_rate_of_nothing_is_refused_and_a_stated_one_is_kept() {
        let dir = Dir::new("rate");
        let path = dir.0.join("auth.log");
        for (per_second, burst) in [(0, 1), (1, 0), (0, 0)] {
            let rate = RefusalRate { per_second, burst };
            let e = Gate::open_at_rate(token_policy(), &path, rate).unwrap_err();
            assert!(e.to_string().contains("may not be zero"), "{e}");
            assert!(!path.exists(), "a refused gate made its log");
        }
        let rate = RefusalRate {
            per_second: 2,
            burst: 3,
        };
        let gate = Gate::open_at_rate(token_policy(), &path, rate).unwrap();
        assert_eq!(gate.rate(), rate);
        let now = std::time::Instant::now();
        let written = (0..10)
            .filter(|_| {
                matches!(
                    gate.check(RouteClass::Generate, Shown::Absent, now)
                        .unwrap(),
                    Checked::Recorded(_)
                )
            })
            .count();
        assert_eq!((written, gate.unrecorded()), (3, 7));
        let other = Dir::new("rate-stated");
        let stated = Gate::open(token_policy(), &other.0.join("auth.log")).unwrap();
        assert_eq!(stated.rate(), RefusalRate::STATED);
    }

    /// Under an open policy the record is of everyone who was served, and
    /// serving is what bounds it: no decision is left out.
    #[test]
    fn auth_an_open_gate_writes_every_decision_at_any_rate() {
        let dir = Dir::new("open-rate");
        let gate = Gate::open(EdgePolicy::open(), &dir.0.join("auth.log")).unwrap();
        let now = std::time::Instant::now();
        for i in 0..1000u64 {
            let got = gate
                .check(RouteClass::Generate, Shown::Absent, now)
                .unwrap();
            assert!(matches!(got, Checked::Recorded(r) if r.seq() == i));
        }
        assert_eq!(gate.unrecorded(), 0);
    }

    /// Packet HARDEN-1. A log that is a link, a directory or a device is
    /// refused before anything is written: `/dev/null` would take every frame,
    /// keep none, and the gate would go on admitting.
    #[cfg(unix)]
    #[test]
    fn auth_log_is_a_file_of_its_own() {
        let dir = Dir::new("regular");
        let real = dir.0.join("real.log");
        let link = dir.0.join("link.log");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        for not_a_file in [link.as_path(), dir.0.as_path(), Path::new("/dev/null")] {
            let e = Gate::open(token_policy(), not_a_file)
                .unwrap_err()
                .to_string();
            assert!(e.contains("not a regular file"), "{e}");
        }
        // The link was not followed: nothing was made at its far end.
        assert!(!real.exists());
        std::fs::write(&real, b"").unwrap();
        // Closed to others, so that the file itself is one the gate takes.
        std::fs::set_permissions(&real, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .unwrap();
        let e = Gate::open(token_policy(), &link).unwrap_err().to_string();
        assert!(e.contains("not a regular file"), "{e}");
        assert_eq!(std::fs::read(&real).unwrap(), b"");
        assert!(Gate::open(token_policy(), &real).is_ok());
    }

    /// HARDEN-1 review, SE-4. The log is this account's own file: one it
    /// makes is closed to others from the start, one of its own that others
    /// could read is refused as it stands (second review, SP-4: it was
    /// closed and taken before), and a file with a second name or of
    /// another account is refused, since whoever made it ready at the name
    /// could read who was refused and rewrite it.
    #[cfg(unix)]
    #[test]
    fn auth_log_is_this_accounts_own_and_closed_to_others() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = Dir::new("own");
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let made = dir.0.join("made.log");
        drop(Gate::open(token_policy(), &made).unwrap());
        assert_eq!(mode(&made), 0o600);
        // An empty file the operator made ready, readable by everyone.
        let ready = dir.0.join("ready.log");
        std::fs::write(&ready, b"").unwrap();
        std::fs::set_permissions(&ready, std::fs::Permissions::from_mode(0o644)).unwrap();
        let e = Gate::open(token_policy(), &ready).unwrap_err().to_string();
        assert!(
            e.contains("can be read or written by other accounts (mode 0644)"),
            "{e}"
        );
        assert_eq!(mode(&ready), 0o644);
        // A second name for the file (closed to others, so that the second
        // name is what is refused).
        let (first, second) = (dir.0.join("first.log"), dir.0.join("second.log"));
        std::fs::write(&first, b"").unwrap();
        std::fs::set_permissions(&first, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::hard_link(&first, &second).unwrap();
        let e = Gate::open(token_policy(), &first).unwrap_err().to_string();
        assert!(e.contains("a second name"), "{e}");
        assert_eq!(std::fs::read(&first).unwrap(), b"");
        if om_private::user() == Some(0) {
            for open in [0o600, 0o666] {
                let theirs = dir.0.join(format!("theirs-{open:o}.log"));
                std::fs::write(&theirs, b"").unwrap();
                std::fs::set_permissions(&theirs, std::fs::Permissions::from_mode(open)).unwrap();
                std::os::unix::fs::chown(&theirs, Some(12345), None).unwrap();
                let e = Gate::open(token_policy(), &theirs).unwrap_err().to_string();
                assert!(
                    e.contains("belongs to another account") && e.contains("owner uid 12345"),
                    "{e}"
                );
                let after = std::fs::metadata(&theirs).unwrap();
                assert_eq!((after.uid(), after.len()), (12345, 0));
                assert!(!head_path(&theirs).exists());
            }
        } else {
            eprintln!(
                "NOT CHECKED (not root): a log file of another account is refused. Run as root \
                 to check it (scripts/ci/root_tests.sh)."
            );
        }
    }

    /// `/dev/full` refuses every write: the right credential is not admitted,
    /// the head does not move, and the gate stays shut.
    #[cfg(target_os = "linux")]
    #[test]
    fn auth_admits_nothing_it_cannot_record() {
        let full = Path::new("/dev/full");
        let file = OpenOptions::new().append(true).open(full).unwrap();
        let gate = Gate::over(token_policy(), full, file, 0);
        let right = bearer(TOKEN);
        let first = gate.record(RouteClass::Generate, Shown::One(&right));
        assert!(first
            .unwrap_err()
            .to_string()
            .contains("nothing is admitted"));
        assert_eq!(gate.head(), (0, Digest32::ZERO));
        let second = gate.record(RouteClass::Health, Shown::Absent);
        assert!(second
            .unwrap_err()
            .to_string()
            .contains("could not be taken back"));
        assert!(Gate::open(token_policy(), full).is_err());
    }

    /// The same gate behind the listener: the right credential is answered
    /// 503 `auth_log`, a public route too, and nothing reaches the engine.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn auth_that_cannot_be_recorded_is_answered_503_and_goes_no_further() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let full = Path::new("/dev/full");
        let file = OpenOptions::new().append(true).open(full).unwrap();
        let gate = std::sync::Arc::new(Gate::over(token_policy(), full, file, 0));
        let cfg = crate::ServerConfig {
            auth: Some(gate.clone()),
            ..Default::default()
        };
        let (engine, mut rx) = crate::EngineHandle::channel(4);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(crate::serve(listener, engine, cfg, std::future::pending()));
        let body = r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#;
        for path in ["/v1/generate", "/healthz"] {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            let ask = format!(
                "POST {path} HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {}\r\n\
                 connection: close\r\ncontent-length: {}\r\n\r\n{body}",
                std::str::from_utf8(TOKEN).unwrap(),
                body.len()
            );
            s.write_all(ask.as_bytes()).await.unwrap();
            let mut said = String::new();
            // A request that went on would wait here for an engine.
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                s.read_to_string(&mut said),
            )
            .await
            .expect("an answer that needs no engine")
            .unwrap();
            assert!(said.starts_with("HTTP/1.1 503 "), "{path}: {said}");
            assert!(said.contains(r#""code":"auth_log""#), "{path}: {said}");
            assert!(!said.contains("x-om-auth-seq"), "{path}: {said}");
        }
        assert!(rx.try_recv().is_err(), "an unrecorded request went on");
        assert_eq!(gate.head(), (0, Digest32::ZERO));
    }

    /// A disk that fills inside a frame: the part that was written is taken
    /// back, so the log still ends at its head, and the gate goes on asking
    /// (a disk may be freed). The limit is the shell's `ulimit -f`, put on a
    /// child of this very test binary.
    #[cfg(unix)]
    #[test]
    fn auth_takes_back_a_frame_that_did_not_fit() {
        const LOG: &str = "OM_AUTH_TEST_LOG";
        if let Some(path) = std::env::var_os(LOG) {
            let path = PathBuf::from(path);
            let gate = Gate::open(token_policy(), &path).unwrap();
            let right = bearer(TOKEN);
            let ask = || gate.record(RouteClass::Generate, Shown::One(&right));
            let mut admitted = 0;
            let refused = loop {
                match ask() {
                    Ok(_) => admitted += 1,
                    Err(e) => break e.to_string(),
                }
                assert!(admitted < 100, "the limit was never met");
            };
            assert!(refused.contains("could not be recorded"), "{refused}");
            let again = ask().unwrap_err().to_string();
            assert_eq!(again, refused, "the gate is not shut for good");
            let (frames, head) = gate.head();
            assert!(admitted > 0 && frames == admitted, "{admitted} {frames}");
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(verify_log(&bytes, &token_policy(), &head), Ok(admitted));
            return;
        }
        let dir = Dir::new("limit");
        let out = std::process::Command::new("sh")
            .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "auth::tests::auth_takes_back_a_frame_that_did_not_fit",
            ])
            .env(LOG, dir.0.join("auth.log"))
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }

    #[test]
    fn auth_token_is_read_by_name_and_never_repeated() {
        // Variables of this test's own; no other test reads them. The process
        // is given them by a child of this very test binary.
        const CASE: &str = "OM_AUTH_TEST_CASE";
        if let Ok(case) = std::env::var(CASE) {
            let got = CredentialDigest::from_env("OM_AUTH_TEST_TOKEN");
            match case.as_str() {
                "ok" => assert_eq!(got, Ok(CredentialDigest::of(TOKEN))),
                _ => {
                    let text = got.unwrap_err().to_string();
                    // R15, finding 2: a name nothing is set under may be a key.
                    let named = text.contains("OM_AUTH_TEST_TOKEN");
                    assert_eq!(named, case != "unset", "{text}");
                    let value = std::env::var("OM_AUTH_TEST_TOKEN").unwrap_or_default();
                    assert!(value.is_empty() || !text.contains(value.trim()), "{text}");
                }
            }
            return;
        }
        let token = String::from_utf8(TOKEN.to_vec()).unwrap();
        let cases: [(&str, Option<String>); 8] = [
            ("ok", Some(token.clone())),
            ("unset", None),
            ("empty", Some(String::new())),
            ("short", Some("s".repeat(MIN_TOKEN_BYTES - 1))),
            ("long", Some("l".repeat(MAX_TOKEN_BYTES + 1))),
            ("space", Some(format!("{token} {token}"))),
            ("line end", Some(format!("{token}\n"))),
            ("not ascii", Some(format!("{token}\u{e9}"))),
        ];
        for (case, value) in cases {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args([
                    "--exact",
                    "auth::tests::auth_token_is_read_by_name_and_never_repeated",
                ])
                .env(CASE, case)
                .env_remove("OM_AUTH_TEST_TOKEN");
            if let Some(v) = value {
                child.env("OM_AUTH_TEST_TOKEN", v);
            }
            let out = child.output().unwrap();
            assert!(out.status.success(), "{case}: {out:?}");
        }
    }
}
