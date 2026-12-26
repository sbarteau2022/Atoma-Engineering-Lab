//! One place a stored draft could go, what the pools said there, and what the
//! sequence went on to produce (packet POOLS, ONE_MIND.md §3.7.17). The rule
//! is [`crate::balance`]; the bytes are in [`crate::ir::regulator`].
//!
//! Provenance: written in this repository, 2026-12-26.

use crate::ir::regulator::{Leak, Matched, Mode, ProposerKey, SeqId, Votes, MAX_DRAFTS};
use om_ir::OmError;
use std::fmt;

/// Most lengths one table prices.
pub const MAX_LENGTHS: usize = 4;
/// A plain step, in the unit prices are in.
pub const PLAIN: u32 = 100;

fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("regulator.chance: {what} ({detail})"))
}

/// The kind of evidence held behind a proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub matched: Matched,
    pub votes: Votes,
}

impl Held {
    /// `voters` matches of `longest` tokens, of which `agree` hold the
    /// proposed next token.
    pub fn of(longest: usize, voters: usize, agree: usize) -> Held {
        Held {
            matched: match longest {
                0..=3 => Matched::Three,
                4..=5 => Matched::FourToFive,
                6..=8 => Matched::SixToEight,
                9..=16 => Matched::NineToSixteen,
                _ => Matched::More,
            },
            votes: match voters {
                1 => Votes::One,
                n if n == agree => Votes::Same,
                _ => Votes::Split,
            },
        }
    }
}

/// What a step that verifies `length` drafts costs, in hundredths of a plain
/// step. The caller's own measurement; it cannot be checked here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Price {
    pub length: u8,
    pub hundredths: u32,
}

/// Refuses a table with no length or more than [`MAX_LENGTHS`], lengths
/// outside `1..=16` or not strictly descending, and a price that is below a
/// plain step or that no number of right tokens pays back.
pub fn check_prices(prices: &[Price]) -> Result<(), OmError> {
    if prices.is_empty() || prices.len() > MAX_LENGTHS {
        return Err(refuse(
            "a table prices 1 to 4 lengths",
            format!("count={}", prices.len()),
        ));
    }
    for (i, p) in prices.iter().enumerate() {
        if p.length == 0 || p.length > MAX_DRAFTS {
            return Err(refuse(
                "a priced length is outside 1..=16",
                format!("length={}", p.length),
            ));
        }
        if i > 0 && prices[i - 1].length <= p.length {
            return Err(refuse(
                "the priced lengths are not strictly descending",
                format!("at={i}, length={}", p.length),
            ));
        }
        let most = PLAIN * (1 + u32::from(p.length));
        if p.hundredths < PLAIN || p.hundredths >= most {
            return Err(refuse(
                "a price is below a plain step or can never be paid back",
                format!(
                    "length={}, price={}, need={PLAIN}..{most}",
                    p.length, p.hundredths
                ),
            ));
        }
    }
    Ok(())
}

/// One place a stored draft could go. Built only by [`ChanceBody::new`], which
/// works out both choices, and by decoding, which requires them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChanceBody {
    seq: SeqId,
    key: ProposerKey,
    held: Held,
    mode: Mode,
    leak: Leak,
    count: u8,
    prices: [Price; MAX_LENGTHS],
    says: [i64; MAX_LENGTHS],
    default: u8,
}

impl ChanceBody {
    /// `prices` are the priced lengths that fit the proposal and `says` what
    /// the pool in force says each saves. Refuses a table [`check_prices`]
    /// refuses, another count of answers, a default above 16, and Off, which
    /// neither records nor chooses.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seq: SeqId,
        key: ProposerKey,
        held: Held,
        mode: Mode,
        leak: Leak,
        prices: &[Price],
        says: &[i64],
        default: u8,
    ) -> Result<ChanceBody, OmError> {
        check_prices(prices)?;
        if mode == Mode::Off || says.len() != prices.len() || default > MAX_DRAFTS {
            return Err(refuse(
                "the mode is Off, a length has no answer, or the default is above 16",
                format!(
                    "mode={mode:?}, lengths={}, answers={}, default={default}",
                    prices.len(),
                    says.len()
                ),
            ));
        }
        let mut body = ChanceBody {
            seq,
            key,
            held,
            mode,
            leak,
            count: prices.len() as u8,
            prices: [Price::default(); MAX_LENGTHS],
            says: [0; MAX_LENGTHS],
            default,
        };
        body.prices[..prices.len()].copy_from_slice(prices);
        body.says[..says.len()].copy_from_slice(says);
        Ok(body)
    }
    pub fn seq(&self) -> SeqId {
        self.seq
    }
    pub fn key(&self) -> ProposerKey {
        self.key
    }
    pub fn held(&self) -> Held {
        self.held
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    /// The leak of the pool that answered.
    pub fn leak(&self) -> Leak {
        self.leak
    }
    /// The lengths that fit, longest first.
    pub fn prices(&self) -> &[Price] {
        &self.prices[..usize::from(self.count)]
    }
    /// By [`ChanceBody::prices`]: the steps a draft of that length saves, in
    /// 1/256 hundredths of a plain step.
    pub fn says(&self) -> &[i64] {
        &self.says[..usize::from(self.count)]
    }
    /// The proposed tokens the sequence is compared with: the longest length.
    pub fn most(&self) -> u8 {
        self.prices[0].length
    }
    /// The length the caller drafts without the pools.
    pub fn default(&self) -> u8 {
        self.default
    }
    /// The rule: the length said to save the most, the longer on a tie, and
    /// none when no length is said to save anything.
    pub fn proposed(&self) -> u8 {
        let (mut most, mut length) = (0, 0);
        for (price, says) in self.prices().iter().zip(self.says()) {
            if *says > most {
                (most, length) = (*says, price.length);
            }
        }
        length
    }
    /// What the caller has to draft: the rule's length in Acting, the default
    /// in Shadow.
    pub fn chosen(&self) -> u8 {
        match self.mode {
            Mode::Acting => self.proposed(),
            Mode::Shadow | Mode::Off => self.default,
        }
    }
}

/// What the sequence went on to produce at a chance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettledBody {
    seq: SeqId,
    key: ProposerKey,
    chance: u64,
    held: Held,
    most: u8,
    right: u8,
}

impl SettledBody {
    /// Of the first `most` tokens proposed at the chance with receipt number
    /// `chance`, the first `right` are the ones the sequence produced.
    /// Refuses `most` outside `1..=16` and `right` above it.
    pub fn new(
        seq: SeqId,
        key: ProposerKey,
        chance: u64,
        held: Held,
        most: u8,
        right: u8,
    ) -> Result<SettledBody, OmError> {
        if most == 0 || most > MAX_DRAFTS || right > most {
            return Err(refuse(
                "more tokens are right than were compared, or none or over 16 were",
                format!("chance={chance}, most={most}, right={right}"),
            ));
        }
        Ok(SettledBody {
            seq,
            key,
            chance,
            held,
            most,
            right,
        })
    }
    pub fn seq(&self) -> SeqId {
        self.seq
    }
    pub fn key(&self) -> ProposerKey {
        self.key
    }
    pub fn chance(&self) -> u64 {
        self.chance
    }
    pub fn held(&self) -> Held {
        self.held
    }
    pub fn most(&self) -> u8 {
        self.most
    }
    pub fn right(&self) -> u8 {
        self.right
    }
}
