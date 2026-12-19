//! The lane of a request: its priority class and the agent and workflow it
//! belongs to (packet SC-3, design D5 of
//! `evidence/review/sched-concurrency-r22.txt`).
//!
//! Provenance: written in this repository (2026-12-19, packet SC-3). No
//! source file is carried.
//!
//! A [`Lane`] tells the scheduler which requests are related and how urgent
//! each is, so that a harness's sub-agents are not ten strangers. It is
//! recorded with every submit and hashed into the scheduler's input receipt
//! (`om_sched::record`, input version 3). Nothing in the scheduler acts on it
//! yet: the victim order (packet SC-1) and admission with class quotas
//! (packet SC-2) are its first readers.
//!
//! # The class is a rank, not a closed set
//!
//! [`LaneClass`] is a rank from 0 to [`LaneClass::MAX`] (7), lower is more
//! urgent. Two ranks are named: [`LaneClass::INTERACTIVE`] (0, a person
//! waiting on the reply) and [`LaneClass::BACKGROUND`] (1, a sub-agent's
//! call). The owner's ruling (2026-12-19, "2 is a place to start, is it
//! enough probably not"): start with two, keep room for more. Ranks 2 to 7
//! are valid and unnamed; a rank above 7 is refused by name, never clamped.
//! Widening the range is a change to [`LaneClass::MAX`] and nothing else:
//! the byte is already a full `u8`.
//!
//! # No silent zero
//!
//! An absent agent or workflow is `None`, not 0: the ids are
//! [`NonZeroU64`], so "none" and "id 0" cannot be confused, and the
//! canonical bytes carry an explicit tag for each.
//!
//! # The canonical encoding
//!
//! ```text
//! lane     = class:u8 (0 ..= 7)  agent:opt_id  workflow:opt_id
//! opt_id   = 0x01                 none
//!          | 0x02 id:u64          some; id is not 0
//! ```
//!
//! Integers are little-endian. One value has one byte string: an `0x02` tag
//! followed by id 0 is refused, as is any other tag, a class above 7, a
//! short input and bytes after the last field.

use crate::OmError;
use std::num::NonZeroU64;

/// A priority rank. Lower is more urgent. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaneClass(u8);

impl LaneClass {
    /// A person is waiting on the reply. The default of a request that names
    /// no lane.
    pub const INTERACTIVE: LaneClass = LaneClass(0);
    /// A sub-agent's call: nobody is watching this one stream.
    pub const BACKGROUND: LaneClass = LaneClass(1);
    /// The least urgent rank accepted.
    pub const MAX: LaneClass = LaneClass(7);

    /// The class of rank `rank`, or the refusal naming why not.
    pub fn from_rank(rank: u8) -> Result<LaneClass, OmError> {
        if rank > Self::MAX.0 {
            return Err(OmError::Invalid(format!(
                "lane: the class rank is above the most a lane may have (class={rank}, max={}; {} is interactive, {} background)",
                Self::MAX.0,
                Self::INTERACTIVE.0,
                Self::BACKGROUND.0
            )));
        }
        Ok(LaneClass(rank))
    }

    /// The rank, 0 to [`LaneClass::MAX`].
    pub const fn rank(self) -> u8 {
        self.0
    }

    /// The name of a named rank, `None` for an unnamed one.
    pub const fn name(self) -> Option<&'static str> {
        match self.0 {
            0 => Some("interactive"),
            1 => Some("background"),
            _ => None,
        }
    }
}

/// Which class a request runs in and which agent and workflow sent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lane {
    pub class: LaneClass,
    /// The agent inside the workflow, `None` when the caller names none (a
    /// root agent, or a client with no agents).
    pub agent: Option<NonZeroU64>,
    /// The workflow (one harness run, one chat session), `None` when the
    /// caller names none.
    pub workflow: Option<NonZeroU64>,
}

/// The longest canonical encoding of a lane.
pub const LANE_MAX_BYTES: usize = 1 + 9 + 9;

impl Lane {
    /// Interactive, with no agent and no workflow: what a request that names
    /// no lane is given.
    pub const fn interactive() -> Lane {
        Lane {
            class: LaneClass::INTERACTIVE,
            agent: None,
            workflow: None,
        }
    }

    /// Appends the canonical encoding.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.push(self.class.0);
        for id in [self.agent, self.workflow] {
            match id {
                None => out.push(0x01),
                Some(v) => {
                    out.push(0x02);
                    out.extend_from_slice(&v.get().to_le_bytes());
                }
            }
        }
    }

    /// The canonical encoding.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LANE_MAX_BYTES);
        self.encode_into(&mut out);
        out
    }

    /// Reads one lane from the front of `bytes`, and how many bytes it took.
    /// `base` is the offset of `bytes[0]` in its stream, for the refusal.
    pub fn decode_prefix(bytes: &[u8], base: usize) -> Result<(Lane, usize), OmError> {
        let refuse = |at: usize, what: &str| {
            OmError::Refused(format!("lane.decode: {what} (offset={})", base + at))
        };
        let Some(&rank) = bytes.first() else {
            return Err(refuse(0, "input ends inside the lane class"));
        };
        let class = LaneClass::from_rank(rank).map_err(|_| {
            OmError::Refused(format!(
                "lane.decode: the class rank is above the most a lane may have (offset={base}, class={rank}, max={})",
                LaneClass::MAX.0
            ))
        })?;
        let mut pos = 1;
        let mut ids = [None, None];
        for (slot, field) in ids.iter_mut().zip(["agent", "workflow"]) {
            let Some(&tag) = bytes.get(pos) else {
                return Err(refuse(pos, &format!("input ends inside the {field} tag")));
            };
            match tag {
                0x01 => pos += 1,
                0x02 => {
                    let Some(raw) = bytes.get(pos + 1..pos + 9) else {
                        return Err(refuse(
                            pos + 1,
                            &format!("input ends inside the {field} id"),
                        ));
                    };
                    let mut a = [0u8; 8];
                    a.copy_from_slice(raw);
                    let Some(id) = NonZeroU64::new(u64::from_le_bytes(a)) else {
                        return Err(refuse(
                            pos + 1,
                            &format!("the {field} id is 0 under the some tag; none is tag 0x01"),
                        ));
                    };
                    *slot = Some(id);
                    pos += 9;
                }
                t => {
                    return Err(refuse(pos, &format!("unknown {field} tag {t:#04x}")));
                }
            }
        }
        Ok((
            Lane {
                class,
                agent: ids[0],
                workflow: ids[1],
            },
            pos,
        ))
    }

    /// Reads exactly one lane.
    pub fn decode(bytes: &[u8]) -> Result<Lane, OmError> {
        let (lane, used) = Lane::decode_prefix(bytes, 0)?;
        if used != bytes.len() {
            return Err(OmError::Refused(format!(
                "lane.decode: bytes after the end of the lane (offset={used}, extra={})",
                bytes.len() - used
            )));
        }
        Ok(lane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(v: u64) -> Option<NonZeroU64> {
        NonZeroU64::new(v)
    }

    #[test]
    fn named_ranks_and_the_maximum() {
        assert_eq!(LaneClass::INTERACTIVE.rank(), 0);
        assert_eq!(LaneClass::BACKGROUND.rank(), 1);
        assert!(LaneClass::INTERACTIVE < LaneClass::BACKGROUND);
        assert_eq!(LaneClass::from_rank(7).unwrap(), LaneClass::MAX);
        assert_eq!(LaneClass::from_rank(3).unwrap().name(), None);
        let e = LaneClass::from_rank(8).unwrap_err().to_string();
        assert!(e.contains("class=8") && e.contains("max=7"), "{e}");
    }

    #[test]
    fn round_trip_every_shape() {
        for lane in [
            Lane::interactive(),
            Lane {
                class: LaneClass::BACKGROUND,
                agent: id(3),
                workflow: id(u64::MAX),
            },
            Lane {
                class: LaneClass::MAX,
                agent: None,
                workflow: id(9),
            },
        ] {
            let b = lane.encode();
            assert!(b.len() <= LANE_MAX_BYTES);
            assert_eq!(Lane::decode(&b).unwrap(), lane);
            assert_eq!(Lane::decode(&b).unwrap().encode(), b);
        }
        assert_eq!(Lane::interactive().encode(), vec![0x00, 0x01, 0x01]);
    }

    #[test]
    fn refusals_name_the_hole() {
        let cases: [(&[u8], &str); 6] = [
            (&[], "lane class"),
            (&[8, 1, 1], "class=8"),
            (&[0, 3, 1], "unknown agent tag 0x03"),
            (&[0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0], "workflow id is 0"),
            (&[0, 2, 1, 0], "inside the agent id"),
            (&[0, 1, 1, 0], "bytes after"),
        ];
        for (bytes, want) in cases {
            let e = Lane::decode(bytes).unwrap_err().to_string();
            assert!(e.contains(want), "{bytes:?}: {e}");
        }
    }
}
