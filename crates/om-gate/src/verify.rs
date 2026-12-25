//! Checking a decision log: every frame decided again, by itself or against
//! the principals it should have run under.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; version
//! 2 on 2026-12-24, packet GATE). No source file is carried.
//!
//! A log of version 2 carries its policy, and every digest in it rests on
//! that policy's bytes: a log and a head kept elsewhere need nothing more. A
//! log of version 1 names its policy by digest alone. An open one is known.
//! One under a token is known once the token's digest is: from the principals
//! the caller gives or, given none, from the first admission in the log
//! itself, which holds it.

use crate::decision::{DecisionBody, Presented, Verdict, Who};
use crate::gate::{LOG_MAGIC, LOG_VERSION};
use crate::policy::{CredentialDigest, Policy, POLICY_MAGIC};
use crate::principals::Principals;
use crate::wire::{refused, refused_in, sha256, Reader};
use om_ir::digest::Digest32;
use om_ir::OmError;

/// The version of a log written before packet GATE. It is read here and written
/// by nothing.
const OLD: u16 = 1;
/// How many route classes it had. It lists none.
const OLD_CLASSES: usize = 4;
const RAN_OPEN: &str =
    "the log ran open: it is of a server that served everyone, and names no principal";

/// What a log that verified says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    /// The log's version: 1 or 2.
    pub version: u16,
    /// The digest every frame names its policy by, and the policy. `None`
    /// for a log of version 1 with no frame, which names none.
    pub policy: Option<(Digest32, Policy)>,
    pub frames: u64,
    /// The last frame's digest, which is the log's head if nothing was cut.
    pub last: Digest32,
}

/// Checks a whole log: every frame ([`verify_frames`]), and the last digest
/// equal to `head`.
pub fn verify_log(
    bytes: &[u8],
    given: Option<&Principals>,
    head: &Digest32,
) -> Result<Verified, OmError> {
    let found = verify_frames(bytes, given)?;
    if found.last != *head {
        return Err(refused(format_args!(
            "the log ends at {} after {} frames, not at the head given",
            found.last, found.frames
        )));
    }
    Ok(found)
}

/// Checks the frames of a log: the header; every frame's digest; the chain;
/// one policy named by every frame; every verdict decided again from its own
/// frame and found equal; nothing read on a public route. With `given` the
/// policy must name exactly these principals; for version 1, which knew one
/// token, that token must be one of theirs. A refusal of a frame names the
/// frame and the byte. A log cut at the end of a frame passes: only a head
/// from elsewhere shows that.
pub fn verify_frames(bytes: &[u8], given: Option<&Principals>) -> Result<Verified, OmError> {
    visit_frames(bytes, given, |_, _| {})
}

/// [`verify_frames`], showing `visit` each decision and the digest of its
/// frame, in order. What it was shown counts only if this returns `Ok`: a
/// later frame can still be refused, and the principals are held to `given`
/// apart from the frames. The word of a decision's class and the name of its
/// principal are in [`Verified::policy`].
pub fn visit_frames(
    bytes: &[u8],
    given: Option<&Principals>,
    mut visit: impl FnMut(&DecisionBody, Digest32),
) -> Result<Verified, OmError> {
    let mut r = Reader::new(bytes, 0);
    r.magic(LOG_MAGIC, "log")?;
    let version = r.version(&[OLD, LOG_VERSION], "log")?;
    let (policy, mut last) = if version == OLD {
        (old_policy(bytes, r.at, given)?, Digest32::ZERO)
    } else {
        let len = r.u32()? as usize;
        let at = r.at;
        let policy = Policy::decode_at(r.take(len)?, at)?;
        (Some((policy.digest(), policy)), sha256(&bytes[..r.at]))
    };
    let mut frames = 0;
    // Only a log of version 1 with no frame names no policy.
    if let Some((digest, policy)) = &policy {
        while !r.done() {
            let at = r.at;
            let (d, named) = frame(&mut r, frames, version, policy.classes())?;
            let bad = |what: &str| {
                Err(refused(format_args!(
                    "frame {frames}: {what} (offset={at})"
                )))
            };
            if d.seq != frames || d.prev != last {
                return bad(match frames {
                    0 => {
                        "it does not follow the log's header: one of the two was changed, or \
                         it is not the first frame"
                    }
                    _ => "it does not follow the frame before it",
                });
            }
            if d.policy != *digest {
                return bad("it was decided under another policy");
            }
            if policy.is_public(d.route) != (d.shown == Presented::Unread) {
                return bad("what it read does not fit its route");
            }
            if crate::decide(policy, d.route, &d.shown) != d.verdict {
                return bad("its verdict is not what the policy decides");
            }
            visit(&d, named);
            last = named;
            frames += 1;
        }
        // Asked last: a header that was changed names other principals too, and
        // the first frame has refused it by now as what it is.
        if version != OLD && given.is_some_and(|g| !policy.names(g)) {
            return Err(refused(if policy.is_open() {
                RAN_OPEN
            } else {
                "the log ran under other principals than those given"
            }));
        }
    }
    Ok(Verified {
        version,
        policy,
        frames,
        last,
    })
}

/// The frame `r` stands at, number `seq`: its decision, and its digest,
/// which is checked. A refusal names the frame.
fn frame(
    r: &mut Reader<'_>,
    seq: u64,
    version: u16,
    classes: usize,
) -> Result<(DecisionBody, Digest32), OmError> {
    let start = r.at;
    let mut read = || {
        let len = r.u32()? as usize;
        let at = r.at;
        let body = r.take(len)?;
        let named = r.digest()?;
        if sha256(body) != named {
            return Err(r.bad("its digest is not its body's", start));
        }
        Ok((DecisionBody::decode_at(body, at, version, classes)?, named))
    };
    read().map_err(|e| refused_in(format_args!("frame {seq}"), e))
}

/// The digest version 1 gave the policy of one token, or of no token.
fn old_digest(credential: Option<CredentialDigest>) -> Digest32 {
    let mut out = POLICY_MAGIC.to_vec();
    out.extend(OLD.to_le_bytes());
    match credential {
        None => out.extend([0x0F, 1]),
        Some(c) => {
            out.extend([1, 2]);
            out.extend(c.digest().0);
        }
    }
    sha256(&out)
}

/// The policy a log of version 1 ran under, `None` for one with no frame. Its
/// frames name it by digest, so it is the one candidate that has this digest:
/// a token of the principals given or, given none, no token or the first
/// that was admitted. A frame before that one is read whole, so damage in it
/// is refused as damage.
fn old_policy(
    bytes: &[u8],
    at: usize,
    given: Option<&Principals>,
) -> Result<Option<(Digest32, Policy)>, OmError> {
    let mut r = Reader::new(bytes, 0);
    r.at = at;
    let mut named = None;
    for seq in 0.. {
        if r.done() {
            break;
        }
        let (d, _) = frame(&mut r, seq, OLD, OLD_CLASSES)?;
        let named = *named.get_or_insert(d.policy);
        let is = |c: &Option<CredentialDigest>| old_digest(*c) == named;
        let found = match (given, d.verdict) {
            (Some(_), _) if is(&None) => return Err(refused(RAN_OPEN)),
            (None, _) if is(&None) => Some(None),
            (Some(given), _) => given.iter().map(|p| Some(p.credential())).find(is),
            (None, Verdict::Admit(Who::Principal(c))) => Some(Some(c)).filter(is),
            (None, _) => None,
        };
        match found {
            Some(c) => return Ok(Some((named, Policy::version_1(c)))),
            None if given.is_some() => {
                return Err(refused(
                    "the log (version 1) ran under no token of the principals given",
                ))
            }
            None => {}
        }
    }
    match named {
        None => Ok(None),
        Some(_) => Err(refused(
            "the log (version 1) ran under a token and holds no admission that would show which: \
             give the principals file that names that token's digest",
        )),
    }
}
