//! The gate itself: it decides, writes the decision to its log, and only then
//! lets a request past.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; hardened
//! by packet HARDEN-1 on 2026-12-24; generic over the edge's routes since
//! packet GATE of the same day). No source file is carried.

use crate::decision::{presented, DecisionBody, DenyCause, Presented, Shown, Verdict};
use crate::policy::{Policy, Principal};
use crate::principals::Principals;
use crate::route::{tag_of, Route};
use crate::wire::{refused, sha256};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

pub const LOG_MAGIC: &[u8; 11] = b"om-edge-log";
pub const LOG_VERSION: u16 = 2;

/// How fast the log may grow for callers who showed no right credential,
/// under a policy that names principals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusalRate {
    /// Frames a second, sustained.
    pub per_second: u32,
    /// Frames at once, after a quiet time.
    pub burst: u32,
}

impl RefusalRate {
    /// The rate every edge runs with: at most 6 KiB a second, 500 MiB a day.
    pub const STATED: RefusalRate = RefusalRate {
        per_second: 32,
        burst: 256,
    };
}

/// A verdict that is in the log of a gate of the edge `C`. Only
/// [`Gate::check`] makes one:
///
/// ```compile_fail,E0451
/// use om_gate::{Recorded, Route, Verdict, Who};
/// fn forged<C: Route>(decision: (u64, om_ir::digest::Digest32)) -> Recorded<C> {
///     Recorded { decision, verdict: Verdict::Admit(Who::Anonymous), who: None, edge: Default::default() }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded<C> {
    /// The number and the digest of its frame.
    decision: (u64, Digest32),
    verdict: Verdict,
    who: Option<Arc<Principal>>,
    edge: PhantomData<C>,
}

impl<C: Route> Recorded<C> {
    /// The number and the digest of its frame in the log. The digest covers
    /// every frame before it.
    pub fn decision(&self) -> (u64, Digest32) {
        self.decision
    }

    /// The request, if this verdict admits it. Refused, the request is
    /// dropped here with its body unread.
    pub fn pass<R>(self, request: R) -> Result<Admitted<C, R>, DenyCause> {
        match self.verdict {
            Verdict::Admit(_) => Ok(Admitted {
                request,
                decision: Some(self.decision),
                who: self.who,
                edge: PhantomData,
            }),
            Verdict::Deny(cause) => Err(cause),
        }
    }
}

/// A request a handler of the edge `C` may read. It comes from an admission
/// by a gate of that edge, or from an edge that said it has no gate
/// ([`Route::NoGate`]), and from nowhere else:
///
/// ```compile_fail,E0451
/// use om_gate::{Admitted, Route};
/// fn forged<C: Route>() -> Admitted<C, ()> {
///     Admitted { request: (), decision: None, who: None, edge: Default::default() }
/// }
/// ```
#[derive(Debug)]
pub struct Admitted<C, R> {
    request: R,
    decision: Option<(u64, Digest32)>,
    who: Option<Arc<Principal>>,
    edge: PhantomData<C>,
}

impl<C: Route, R> Admitted<C, R> {
    /// The edge has no gate: every request passes, none is recorded. For the
    /// one place where an edge that was started so says it.
    pub fn ungated(request: R, _said: &C::NoGate) -> Admitted<C, R> {
        Admitted {
            request,
            decision: None,
            who: None,
            edge: PhantomData,
        }
    }

    /// The number and the digest of the frame that admitted it. `None`: no
    /// frame was written, because the edge has no gate or the request was a
    /// public one past the rate.
    pub fn decision(&self) -> Option<(u64, Digest32)> {
        self.decision
    }

    /// Whose credential it carried. `None` on a public route, where nothing
    /// is read, and on an edge with no gate.
    pub fn principal(&self) -> Option<&Principal> {
        self.who.as_deref()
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
pub enum Checked<C> {
    /// Decided, and the decision is in the log.
    Recorded(Recorded<C>),
    /// Decided, counted and not written: the caller showed no right
    /// credential, and more such requests arrive than are recorded.
    Spared(Spared<C>),
}

/// A decision that was counted and not written. Only [`Gate::check`] makes
/// one, and it is never about a principal:
///
/// ```compile_fail,E0451
/// use om_gate::{Route, Spared};
/// fn forged<C: Route>() -> Spared<C> {
///     Spared { refused: None, edge: Default::default() }
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spared<C> {
    /// `None`: the route is public and the caller anonymous.
    refused: Option<DenyCause>,
    edge: PhantomData<C>,
}

impl<C: Route> Spared<C> {
    /// The request, if the route is public. Refused, the request is dropped
    /// here with its body unread.
    pub fn pass<R>(self, request: R) -> Result<Admitted<C, R>, DenyCause> {
        match self.refused {
            None => Ok(Admitted {
                request,
                decision: None,
                who: None,
                edge: PhantomData,
            }),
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
        // The clock moves on by the whole milliseconds that were counted, so
        // the part a call did not count is counted by a later one (SE-1). A
        // `now` behind the last one gains nothing and loses nothing.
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

/// The policy of the edge `C` and its log.
pub struct Gate<C> {
    policy: Policy,
    digest: Digest32,
    path: PathBuf,
    log: Mutex<Log>,
    edge: PhantomData<C>,
}

impl<C: Route> fmt::Debug for Gate<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("policy", &self.digest)
            .field("frames", &self.head().0)
            .finish()
    }
}

/// Two gates are equal only when they are the same gate: each owns its log.
/// (The edge's configuration compares by value.)
impl<C: Route> PartialEq for Gate<C> {
    fn eq(&self, other: &Gate<C>) -> bool {
        std::ptr::eq(self, other)
    }
}

impl<C: Route> Eq for Gate<C> {}

/// What a log begins with: its kind, and the whole policy it runs under.
fn log_header(policy: &Policy) -> Vec<u8> {
    let policy = policy.encode();
    let mut out = LOG_MAGIC.to_vec();
    out.extend(LOG_VERSION.to_le_bytes());
    out.extend((policy.len() as u32).to_le_bytes());
    out.extend(policy);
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

/// Opens the log by the shared rule ([`om_private::append_own`]) and refuses
/// one that rule had to close (SP-4). [`log_name_is_free`] refuses such a file
/// before it is touched, so this answer means that the name changed between
/// that look and the open.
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

impl<C: Route> Gate<C> {
    /// The gate of the edge `C` for `principals`. `log` must not exist, or
    /// must be an empty file of this account's that no other account has a
    /// right on (mode 0600), and nothing may stand at the name of its head.
    /// The name is taken plain ([`plain_name`]). The header is written and
    /// synced before this returns. Refusals are recorded at
    /// [`RefusalRate::STATED`].
    pub fn open(principals: &Principals, log: &Path) -> Result<Gate<C>, OmError> {
        Gate::open_at_rate(principals, log, RefusalRate::STATED)
    }

    /// As [`Gate::open`], recording refusals at `rate`. Neither number may be
    /// zero: a gate that records no refusal has no record of an attack.
    pub fn open_at_rate(
        principals: &Principals,
        log: &Path,
        rate: RefusalRate,
    ) -> Result<Gate<C>, OmError> {
        Gate::over_new_log(Policy::of::<C>(principals)?, log, rate)
    }

    /// A gate that lets everyone past and records it. Only an edge that may
    /// serve everyone has the value this asks for.
    pub fn open_to_all(said: &C::NoGate, log: &Path) -> Result<Gate<C>, OmError> {
        Gate::over_new_log(Policy::open_to_all::<C>(said)?, log, RefusalRate::STATED)
    }

    fn over_new_log(policy: Policy, log: &Path, rate: RefusalRate) -> Result<Gate<C>, OmError> {
        if rate.per_second == 0 || rate.burst == 0 {
            return Err(refused(
                "the rate at which refusals are recorded may not be zero",
            ));
        }
        let log = &plain_name(log);
        let say =
            |what: &str, e: std::io::Error| refused(format_args!("{}: {what}: {e}", log.display()));
        // The head is made as a new file at shutdown, so whatever stands at its
        // name (looked at without following a link), or a name the system does
        // not take, would end a whole run with a log that has no head (SP-5,
        // R3-1).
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
        // Every refusal that can be decided from the name comes first and
        // changes nothing. The length is read again on the open file, which is
        // the one that is written.
        log_name_is_free(log)?;
        let mut file = open_own_log(log)?;
        let there = file
            .metadata()
            .map_err(|e| say("cannot read the log's size", e))?;
        if there.len() != 0 {
            return Err(not_empty(log));
        }
        let header = log_header(&policy);
        file.write_all(&header)
            .and_then(|()| file.sync_all())
            .map_err(|e| say("cannot write the log's header", e))?;
        Ok(Gate::over(policy, log, file, &header, rate))
    }

    fn over(policy: Policy, log: &Path, file: File, header: &[u8], rate: RefusalRate) -> Gate<C> {
        Gate {
            digest: policy.digest(),
            policy,
            path: log.to_path_buf(),
            log: Mutex::new(Log {
                spare: Spare::full(rate),
                unrecorded: 0,
                file,
                len: header.len() as u64,
                frames: 0,
                head: sha256(header),
                shut: None,
            }),
            edge: PhantomData,
        }
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The name of the log this gate writes: the one it was opened with, made
    /// plain ([`plain_name`]). The head is written beside it.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn policy_digest(&self) -> Digest32 {
        self.digest
    }

    /// Decides, appends the frame, then returns. An `Err` means no frame
    /// stands in the log for this request, and the caller admits nothing.
    /// A decision about a principal is always written, and so is every one
    /// under an open policy. One about a caller who showed no right credential
    /// is written only while the rate has room at `now` ([`Checked::Spared`]
    /// otherwise).
    pub fn check(
        &self,
        route: C,
        shown: Shown<'_>,
        now: std::time::Instant,
    ) -> Result<Checked<C>, OmError> {
        let Some(route) = tag_of(route) else {
            return Err(refused(format_args!(
                "the route class {route:?} is not in this edge's list of its classes; nothing is \
                 admitted"
            )));
        };
        let shown = if self.policy.is_public(route) {
            Presented::Unread
        } else {
            presented(shown)
        };
        let (verdict, who) = self.policy.judge(route, &shown);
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
        if who.is_none() && !self.policy.is_open() && !log.spare.take(now) {
            log.unrecorded = log.unrecorded.saturating_add(1);
            return Ok(Checked::Spared(Spared {
                refused: match verdict {
                    Verdict::Deny(cause) => Some(cause),
                    Verdict::Admit(_) => None,
                },
                edge: PhantomData,
            }));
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
        Ok(Checked::Recorded(Recorded {
            decision: (seq, digest),
            verdict,
            who,
            edge: PhantomData,
        }))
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

    /// Frames written and the last frame's digest (for none, the digest of
    /// the log's header).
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

#[cfg(test)]
mod tests;
