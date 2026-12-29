//! Checking a decision log: every frame decided again, by itself or against
//! the principals it should have run under.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; version
//! 2 on 2026-12-24, packet GATE). No source file is carried.
//!
//! A log carries its policy, and every digest in it rests on that policy's
//! bytes: a log and a head kept elsewhere need nothing more.

use crate::decision::{DecisionBody, Presented};
use crate::gate::{LOG_MAGIC, LOG_VERSION};
use crate::policy::{decide, Policy};
use crate::principals::Principals;
use crate::wire::{bad, head, reader, refused, refused_in, sha256};
use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;

/// What a log that verified says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    /// The digest every frame names its policy by, and the policy.
    pub policy: (Digest32, Policy),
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
/// policy must name exactly these principals. A refusal of a frame names the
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
    let mut r = reader(bytes, 0);
    head(&mut r, LOG_MAGIC, LOG_VERSION, "log")?;
    let len = r.u32("policy length")? as usize;
    let at = r.at();
    let policy = Policy::decode_at(r.take(len, "policy")?, at)?;
    let digest = policy.digest();
    let mut last = sha256(&bytes[..r.at()]);
    let mut frames = 0;
    while r.remaining() > 0 {
        let at = r.at();
        let (d, named) = frame(&mut r, frames, policy.classes())?;
        let no = |what: &str| Err(bad(format_args!("frame {frames}: {what}"), at));
        if d.seq != frames || d.prev != last {
            return no(match frames {
                0 => {
                    "it does not follow the log's header: one of the two was changed, or \
                     it is not the first frame"
                }
                _ => "it does not follow the frame before it",
            });
        }
        if d.policy != digest {
            return no("it was decided under another policy");
        }
        if policy.is_public(d.route) != (d.shown == Presented::Unread) {
            return no("what it read does not fit its route");
        }
        if decide(&policy, d.route, &d.shown) != d.verdict {
            return no("its verdict is not what the policy decides");
        }
        visit(&d, named);
        last = named;
        frames += 1;
    }
    // Asked last: a header that was changed names other principals too, and
    // the first frame has refused it by now as what it is.
    if given.is_some_and(|g| !policy.names(g)) {
        return Err(refused(if policy.is_open() {
            "the log ran open: it is of a server that served everyone, and names no principal"
        } else {
            "the log ran under other principals than those given"
        }));
    }
    Ok(Verified {
        policy: (digest, policy),
        frames,
        last,
    })
}

/// The frame `r` stands at, number `seq`: its decision, and its digest,
/// which is checked. A refusal names the frame.
fn frame(
    r: &mut Reader<'_>,
    seq: u64,
    classes: usize,
) -> Result<(DecisionBody, Digest32), OmError> {
    let start = r.at();
    let mut read = || {
        let len = r.u32("frame length")? as usize;
        let at = r.at();
        let body = r.take(len, "frame body")?;
        let named = r.digest("frame digest")?;
        if sha256(body) != named {
            return Err(bad("its digest is not its body's", start));
        }
        Ok((DecisionBody::decode_at(body, at, classes)?, named))
    };
    read().map_err(|e| refused_in(format_args!("frame {seq}"), e))
}
