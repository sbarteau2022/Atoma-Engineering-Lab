//! The served draft lane (packet B1-LANE, ONE_MIND.md §8.4.15): lane S, the
//! session suffix automaton (SPEC-D2), or lane R, the toroidal recall store
//! (packet TORUS-RECALL), its proposals put to the regulator's binding rule,
//! and the per-lane survival and cost tables built from logged events
//! (SPEC-S2, part d).
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). The
//! suffix automaton is the textbook online construction (Blumer et al.,
//! "The smallest automaton recognizing the subwords of a text", 1985); the
//! match rule is LIT-A-SPEC-08 of FRONTIER.md: the most recent earlier
//! occurrence beats the earliest, a match shorter than three tokens is no
//! match, and the lane abstains when it has none. The table cell is the
//! owner's MetaAutomaton cell (`evidence/intake/owner-papers/meta_automaton.py.txt`
//! lines 49-64) without temperature and top-k (AUDIT.txt P9: drafts are
//! asked for greedy decodes only).
//!
//! # What the lane does
//!
//! Off unless the operator asks (`om-server serve --draft lookup` or
//! `--draft recall`, carried as [`EngineSpec::draft`](crate::EngineSpec)), and
//! one lane only ([`DraftSource`]). When on, the scheduler asks the draft rule
//! for a step that holds one greedy decode sequence
//! (`om_sched::policy::DraftView`). Lane R reads its store with everything the
//! sequence holds and proposes what the read offers
//! (`ProposalKind::Recall`). No receipt of the read is kept: the run's record
//! binds what [`crate::recall_source`] needs to read it again. Lane S keeps, per sequence, an
//! automaton over every token the sequence holds (its prompt, what it
//! generated, and the tool results that are part of its prompt). It finds
//! the longest suffix of those tokens that occurred before, at least three
//! tokens long, takes the most recent earlier occurrence, and proposes the
//! tokens that followed it: a fixed operator count, or as many as the match
//! is long, at most the core's cap (16 or fewer).
//!
//! The proposal is typed (`om_regulator::ir::proposal::Proposal`, kind `Lookup`
//! for lane S) and
//! bound to the attached model's identity digest, to the chain hash of the
//! prefix the lane saw, to the regulator's policy digest and to the step.
//! The regulator judges it against the state the core hands the rule (a
//! chain hash recomputed from the core's tokens, not the lane's cache) and
//! receipts the verdict. Only an admitted proposal is planned; the verify is
//! the engine's exact greedy verify (U-1), so the tokens emitted are the
//! tokens of the run without the lane.
//!
//! # Cost
//!
//! For lane S. Amortized over a sequence, the lane's work per token does not
//! grow with the sequence beyond a logarithm (LANE-LINEAR,
//! `evidence/review/lane-linear.txt`): O(n log n) for a reply of n tokens,
//! not O(n). One append can still cost as much as the sequence is long (a
//! single splay); the bound is on the sum. Appending one token to an
//! automaton is amortized O(log V) for its transitions plus amortized
//! O(log n) for the most recent end positions, which are one path assignment
//! on a link-cut forest over the suffix links (`Recency`: at most four
//! splays or accesses per append, each O(log n) amortized by the standard
//! link-cut analysis, and at most two nodes attached as leaves with no
//! access, the new state and a clone, which the same potential charges
//! O(log n) each); a walk of that path was as long as the sequence on
//! periodic text. The prefix chain hash the regulator
//! checks, and the lane's check that the view extends what it holds, start
//! from the core's chain of the sequence's full pages (`DraftView::chain`):
//! at most one page of SHA-256 and under two pages of token compares. The
//! first ask for a sequence (and the first after its pages were given up)
//! builds the automaton over everything the sequence holds, once. All of it
//! is per sequence on the CPU, outside the engine's step.

use crate::policy::{acting_gate, cost, refuse, RegSide, RegulatedPolicy, Shared};
use om_engine_ir::substrate::Backend;
use om_engine_sys::engine::{SeqTops, TOP_IDS};
use om_ir::digest::hex;
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_regulator::counted::{Counted, Lengths, HISTORY};
use om_regulator::ir::chance::{check_prices, Held, Price};
use om_regulator::ir::proposal::{
    Proposal, ProposalBinding, ProposalFields, ProposalKind, ProposalVerdict,
};
use om_regulator::ir::regulator::{
    Calibration, DecisionPoint, EventBody, Mode, ObservationSource, PlanAction, ProposerKey, SeqId,
    Subject, MAX_DRAFTS,
};
use om_regulator::proposal::{lane_key, proposal_digest};
use om_regulator::RegulatorLog;
use om_sched::abi::pages_needed;
use om_sched::log::InputLog;
use om_sched::pages::{BlockHash, BlockManager};
use om_sched::policy::{
    Admission, AdmissionView, DraftView, EvictionView, Policy, PolicyId, PreemptView, SeqView,
    Take, Victim,
};
use om_sched::record::InputEvent;
use om_torus::recall_store::{Rule, ScopeCursor, Store, Verdict};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

/// The shortest suffix match the lane drafts from (LIT-A-SPEC-08).
pub const MIN_MATCH: u32 = 3;

/// The name lane S's proposer key is made from (`om_regulator::proposal::lane_key`).
pub const LOOKUP_LANE: &str = "lookup";

/// The name lane R's proposer key is made from (packet TORUS-RECALL).
pub const RECALL_LANE: &str = "recall";

/// The name lane N's proposer key is made from (packet SPEC-D8).
pub const COUNTED_LANE: &str = "counted";

/// The activation entry that states the draft lane, and its value without
/// one (packet DRAFT-ON).
pub const STATED: &str = "draft";
pub const NO_LANE: &str = "off";

/// The drafts the MLX executor verifies in one pass, longest first: 16, 8, 4
/// and 2 rows, the passes PR-VERIFY-M-1 found equal to single steps (R-036).
pub(crate) const MLX_DRAFTS: [u8; 4] = {
    let [a, b, c, d] = om_intel::VERIFY_ROWS;
    [d as u8 - 1, c as u8 - 1, b as u8 - 1, a as u8 - 1]
};

/// Lane N (packet SPEC-D8, [`om_regulator::counted`]): what a step costs, as
/// the driver measured it when it opened ([`crate::price`]) or the operator
/// did (`--draft-prices`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountedLane {
    /// The lengths a draft can have and the price of a step with each,
    /// longest first.
    pub prices: Vec<Price>,
    /// What a plain step costs more, in hundredths of one, when none was
    /// queued behind the step before it. 0 without the overlapped step.
    pub after: u32,
}

/// As `--draft-prices` takes it.
impl std::fmt::Display for CountedLane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},after={}", in_words(&self.prices), self.after)
    }
}

impl std::str::FromStr for CountedLane {
    type Err = OmError;

    /// The inverse of its `Display`. The lengths and prices are checked by
    /// [`DraftLane::check`].
    fn from_str(v: &str) -> Result<CountedLane, OmError> {
        v.rsplit_once(",after=")
            .and_then(|(prices, after)| {
                Some(CountedLane {
                    prices: parse_prices(prices)?,
                    after: after.parse().ok()?,
                })
            })
            .ok_or_else(|| {
                refuse(
                    "drive.lane",
                    "need lengths and their prices in hundredths of a plain step, then what the step after a draft costs more, as 3=180,1=127,after=36",
                    format!("got={v}"),
                )
            })
    }
}

/// `N=C,...`: draft lengths and what a step with each costs.
pub fn parse_prices(v: &str) -> Option<Vec<Price>> {
    v.split(',')
        .map(|part| {
            let (length, hundredths) = part.split_once('=')?;
            Some(Price {
                length: length.parse().ok()?,
                hundredths: hundredths.parse().ok()?,
            })
        })
        .collect()
}

impl CountedLane {
    fn rule(&self) -> Result<Counted, OmError> {
        Counted::new(&self.prices, self.after, Lengths::Priced, HISTORY)
    }
}

/// Lane R's store and read rule (`om_torus::recall_store`, packet
/// TORUS-RECALL, `evidence/review/toroidal-recall-r22.txt`). Two lanes are
/// equal when their stores have the same digest and their rules agree.
#[derive(Clone)]
pub struct RecallLane {
    pub store: Arc<Store>,
    pub rule: Rule,
    /// Packet POOLS. The lengths a draft can have and what a step with each
    /// costs, longest first, as the operator stated them (`--draft-pools`).
    /// `Some`: the regulator is asked for the length of every offer, from what
    /// drafts of its kind would have saved so far
    /// ([`om_regulator::balance`]). Shadow records the answer and drafts as
    /// without it; Acting drafts that length, and the throttle, which this
    /// takes the place of, is not asked. `None`: the lane as before, byte for
    /// byte.
    pub pools: Option<Vec<Price>>,
}

/// `3=216,1=163`, as `--draft-pools` and `--draft-prices` take them.
fn in_words(prices: &[Price]) -> String {
    let each: Vec<String> = prices
        .iter()
        .map(|p| format!("{}={}", p.length, p.hundredths))
        .collect();
    each.join(",")
}

impl PartialEq for RecallLane {
    fn eq(&self, other: &Self) -> bool {
        self.rule == other.rule
            && self.pools == other.pools
            && self.store.digest() == other.store.digest()
    }
}

impl Eq for RecallLane {}

impl std::fmt::Debug for RecallLane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Recall(store={}, rule={}",
            hex(&self.store.digest()),
            self.rule.name()
        )?;
        if let Some(prices) = &self.pools {
            write!(f, ", pools={}", in_words(prices))?;
        }
        f.write_str(")")
    }
}

/// Where a lane's drafts come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// Lane S: the sequence's own earlier tokens (`--draft lookup`).
    Session,
    /// Lane R: a store of earlier sessions read by the toroidal recall
    /// store's rule (`--draft recall --recall-store FILE`).
    Recall(RecallLane),
    /// Lane N: every repeat, and what the model itself ranked next
    /// (`--draft counted --draft-prices ...`).
    Counted(CountedLane),
    /// Packet DRAFT-ON. Lane N at the prices the driver measures when it
    /// opens ([`crate::price`]): `--draft counted` without prices. Opening
    /// makes it [`DraftSource::Counted`], or no lane where no pass pays for
    /// itself, so no run is recorded under it. With a number, what the MLX
    /// engine is served with by default, no lane either where checking three
    /// drafts costs more than that many hundredths of a plain step. To
    /// [`crate::verify_run`] it says: the lane the run's activation states.
    CountedAtOpen(Option<u32>),
}

/// Checking three drafts, a pass of 4 rows, at more than this many hundredths
/// of a plain step: the default is no lane. Set by the lines of the second
/// timing (`evidence/metal4/draft-on/PREREG-2.txt`): on one chip the 8-bit
/// model paid 162 to 191 there and gained on every kind of prompt, the 4-bit
/// one 255 to 288 and was not shown to.
pub const DEAR: u32 = 225;

/// How many tokens the lane drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftLength {
    /// The operator's count, 1 to 16, or fewer when the core's cap or the
    /// continuation is shorter.
    Fixed(u8),
    /// As many as the match is long, capped as above.
    MatchLength,
}

/// The draft lane an operator turned on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftLane {
    pub length: DraftLength,
    pub source: DraftSource,
    /// Packet J-10e. `β` of the expected free energy, nats per unit of
    /// weighted cost, as the operator stated it (`--efe-beta`). `Some`: every
    /// admitted proposal is a version-2 speculation decision over the
    /// proposal, the proposal cut to the throttle's cap (when lower) and no
    /// draft, scored by `g = (β·c̄ − I) / (1 + E[N])` with `I` and the level
    /// from the stream's acceptance belief. It is uncalibrated until
    /// PR-REG-ACT-1 fixes it, so Shadow records and Acting refuses by name.
    /// `None`: the lane as before, byte for byte.
    pub efe_beta: Option<Q32_31>,
}

impl DraftLane {
    /// Refuses a fixed length outside `1..=16`, a negative `β`, and pools with
    /// prices the regulator refuses, another read rule than the one they were
    /// tested under, a length the lane never drafts, or `β` beside them. Lane
    /// N measures its own lines out by its prices, so it takes neither a fixed
    /// length nor `β`.
    pub fn check(&self) -> Result<(), OmError> {
        if let DraftSource::Counted(c) = &self.source {
            c.rule()?;
        }
        if self.is_counted() && (self.length != DraftLength::MatchLength || self.efe_beta.is_some())
        {
            return Err(refuse(
                "drive.lane",
                "the counted lane chooses its lengths by its prices",
                format!(
                    "length={:?}, efe_beta={}",
                    self.length,
                    self.efe_beta.is_some()
                ),
            ));
        }
        if let Some(prices) = self.pools() {
            check_prices(prices)?;
            let most = match self.length {
                DraftLength::Fixed(n) => n,
                DraftLength::MatchLength => MAX_DRAFTS,
            };
            let freq = matches!(&self.source, DraftSource::Recall(r) if r.rule == Rule::Freq);
            if !freq || self.efe_beta.is_some() || prices[0].length > most {
                return Err(refuse(
                    "drive.lane",
                    "the pools decide under read rule freq, alone, on lengths the lane drafts",
                    format!(
                        "pools={}, lane={:?}, length={:?}, efe_beta={}",
                        in_words(prices),
                        self.source,
                        self.length,
                        self.efe_beta.is_some()
                    ),
                ));
            }
        }
        if let Some(beta) = self.efe_beta {
            if beta.0 < 0 {
                return Err(refuse(
                    "drive.lane",
                    "the expected free energy's beta is negative",
                    format!("beta_raw={}", beta.0),
                ));
            }
        }
        if let DraftLength::Fixed(n) = self.length {
            if n == 0 || n > MAX_DRAFTS {
                return Err(refuse(
                    "drive.lane",
                    "a fixed draft length is outside 1..=16",
                    format!("draft_len={n}"),
                ));
            }
        }
        Ok(())
    }

    /// Lane N at the prices the driver measures when it opens.
    pub fn counted_at_open() -> DraftLane {
        DraftLane {
            length: DraftLength::MatchLength,
            source: DraftSource::CountedAtOpen(None),
            efe_beta: None,
        }
    }

    /// The same, and no lane where checking a draft costs more than [`DEAR`]:
    /// what a server drafts with when nobody asked.
    pub fn counted_where_cheap() -> DraftLane {
        DraftLane {
            source: DraftSource::CountedAtOpen(Some(DEAR)),
            ..DraftLane::counted_at_open()
        }
    }

    /// The driver measures this lane's prices when it opens, and states it.
    pub fn is_measured_at_open(&self) -> bool {
        matches!(self.source, DraftSource::CountedAtOpen(_))
    }

    /// Lane N, whoever measures its prices.
    pub(crate) fn is_counted(&self) -> bool {
        matches!(self.source, DraftSource::Counted(_)) || self.is_measured_at_open()
    }

    /// What a run's activation says under [`STATED`].
    pub fn stated(&self) -> String {
        let source = match &self.source {
            DraftSource::Session => LOOKUP_LANE.to_owned(),
            DraftSource::Recall(_) => RECALL_LANE.to_owned(),
            DraftSource::Counted(c) => format!("{COUNTED_LANE} {c}"),
            DraftSource::CountedAtOpen(_) => format!("{COUNTED_LANE} (not measured yet)"),
        };
        format!("{source} {:?}", self.length)
    }

    /// The lane a run was made under, read from what its activation says
    /// under [`STATED`]: `None` for `off`. Lanes S and R are refused: `S`
    /// has nothing measured in it, and `R` needs its store.
    pub(crate) fn from_stated(said: &str) -> Result<Option<DraftLane>, OmError> {
        if said == NO_LANE {
            return Ok(None);
        }
        let counted = said
            .strip_prefix(COUNTED_LANE)
            .and_then(|v| v.trim_start().split_once(' '));
        let Some((prices, "MatchLength")) = counted else {
            return Err(refuse(
                "drive.verify",
                "the run had a draft lane that its record does not spell out; replay with the run's draft flags",
                format!("draft=\"{said}\""),
            ));
        };
        let lane = DraftLane {
            source: DraftSource::Counted(prices.parse()?),
            ..DraftLane::counted_at_open()
        };
        lane.check()?;
        Ok(Some(lane))
    }

    pub(crate) fn pools(&self) -> Option<&[Price]> {
        match &self.source {
            DraftSource::Recall(r) => r.pools.as_deref(),
            DraftSource::Session | DraftSource::Counted(_) | DraftSource::CountedAtOpen(_) => None,
        }
    }

    /// The draft rule in words, hashed into the scheduler policy's digest.
    /// With `β` stated, the clause that names it is appended, so a run with
    /// and a run without it have different policy digests.
    pub fn rules(&self) -> String {
        let base = self.base_rules();
        match self.efe_beta {
            None => base,
            Some(beta) => format!(
                "{base}; the length is a version-2 speculation decision (expected free energy, \
                 beta raw {} uncalibrated) over the proposal, the proposal cut to the throttle's cap \
                 and no draft, with I and E[N] from the stream's Beta acceptance belief",
                beta.0
            ),
        }
    }

    fn base_rules(&self) -> String {
        if self.is_measured_at_open() {
            return "lane N (counted), its prices not measured yet".to_string();
        }
        if let DraftSource::Counted(c) = &self.source {
            return format!(
                "lane N (counted): the rule of om_regulator::counted over every token of the one greedy decode sequence of a step, \
                 what earlier requests without a salt left, and the {TOP_IDS} tokens the model ranked highest after each token of a step it ran alone in; \
                 drafts its likeliest line at the length its counts and these prices find worth it \
                 (length=hundredths of a plain step): {}, a plain step not queued ahead {} more, \
                 at most {HISTORY} tokens of earlier requests, at most the core's cap, cut before the request's first stop token; \
                 the proposal is bound to the model identity, the prefix chain hash, the regulator policy and the step, \
                 and only a proposal the regulator admits is planned",
                in_words(&c.prices),
                c.after
            );
        }
        if let DraftSource::Recall(r) = &self.source {
            let p = r.store.params();
            let length = match self.length {
                DraftLength::Fixed(n) => format!("at most {n} tokens (fixed by the operator)"),
                DraftLength::MatchLength => "as many tokens as the read offers".to_string(),
            };
            let pools = r.pools.as_ref().map_or(String::new(), |prices| {
                format!(
                    "; how much of an offer is drafted is asked of the regulator's pools, by the longest match and its votes, \
                     at the steps stated for each length (length=hundredths of a plain step): {}",
                    in_words(prices)
                )
            });
            return format!(
                "lane R (recall): the toroidal recall store sha256={} (dims {}, window {}, degree {}, cap {}, seed {:#x}), \
                 read by rule {} over every token of the one greedy decode sequence of a step; \
                 drafts the continuation the read offers, {length}, at most the core's cap, cut before the request's first stop token; \
                 Hold and Miss draft nothing; \
                 the proposal is bound to the model identity, the prefix chain hash, the regulator policy and the step, \
                 and only a proposal the regulator admits is planned{pools}",
                hex(&r.store.digest()),
                p.dims,
                p.window,
                p.degree,
                p.cap,
                p.seed,
                r.rule.name()
            );
        }
        let length = match self.length {
            DraftLength::Fixed(n) => format!("{n} tokens (fixed by the operator)"),
            DraftLength::MatchLength => "as many tokens as the match is long".to_string(),
        };
        format!(
            "lane S (lookup): a suffix automaton over every token of the one greedy decode sequence of a step; \
             the longest suffix that occurred before, at least {MIN_MATCH} tokens, at its most recent earlier occurrence; \
             drafts the tokens that followed it, {length}, at most the core's cap, cut before the request's first stop token; \
             the proposal is bound to the model identity, the prefix chain hash, the regulator policy and the step, \
             and only a proposal the regulator admits is planned"
        )
    }
}

// ------------------------------------------------------------ the automaton

/// No node (the link-cut forest's null).
const NONE: u32 = u32::MAX;

/// The most recent end position of every automaton state, kept as a
/// link-cut forest over the suffix-link tree (LANE-LINEAR, D-4).
///
/// Appending token `i` gives the end `i` to every state on the suffix-link
/// path of the new state: one path-to-root assignment. A walk of that path is
/// as long as the sequence on periodic text; here the path is one splay tree
/// after an `access`, and the assignment is one lazy tag. Amortized
/// O(log states) per operation. The forest is never re-rooted (the automaton's
/// root stays the root), so no path reversal is kept.
#[derive(Clone, Debug, Default)]
struct Recency {
    /// Splay children: `[0]` is toward the root of the path.
    ch: Vec<[u32; 2]>,
    /// Splay parent, or the path's parent when the node is a splay root.
    par: Vec<u32>,
    val: Vec<u32>,
    /// A value assigned to the node and still owed to its splay children.
    tag: Vec<u32>,
    /// Rotations and path hops so far: the count the cost bound is tested on.
    work: u64,
    scratch: Vec<u32>,
}

impl Recency {
    /// A new node under `parent` (`NONE` for the root), holding `val`.
    fn add(&mut self, parent: u32, val: u32) -> u32 {
        self.ch.push([NONE, NONE]);
        self.par.push(parent);
        self.val.push(val);
        self.tag.push(NONE);
        self.ch.len() as u32 - 1
    }

    fn is_splay_root(&self, x: u32) -> bool {
        let p = self.par[x as usize];
        p == NONE || (self.ch[p as usize][0] != x && self.ch[p as usize][1] != x)
    }

    fn apply(&mut self, x: u32, v: u32) {
        self.val[x as usize] = v;
        self.tag[x as usize] = v;
    }

    fn push_down(&mut self, x: u32) {
        let t = self.tag[x as usize];
        if t != NONE {
            for c in self.ch[x as usize] {
                if c != NONE {
                    self.apply(c, t);
                }
            }
            self.tag[x as usize] = NONE;
        }
    }

    fn rotate(&mut self, x: u32) {
        let p = self.par[x as usize];
        let g = self.par[p as usize];
        let d = usize::from(self.ch[p as usize][1] == x);
        let inner = self.ch[x as usize][d ^ 1];
        if !self.is_splay_root(p) {
            let side = usize::from(self.ch[g as usize][1] == p);
            self.ch[g as usize][side] = x;
        }
        self.par[x as usize] = g;
        self.ch[x as usize][d ^ 1] = p;
        self.par[p as usize] = x;
        self.ch[p as usize][d] = inner;
        if inner != NONE {
            self.par[inner as usize] = p;
        }
        self.work += 1;
    }

    fn splay(&mut self, x: u32) {
        let mut stack = std::mem::take(&mut self.scratch);
        stack.clear();
        let mut y = x;
        stack.push(y);
        while !self.is_splay_root(y) {
            y = self.par[y as usize];
            stack.push(y);
        }
        while let Some(y) = stack.pop() {
            self.push_down(y);
        }
        self.scratch = stack;
        while !self.is_splay_root(x) {
            let p = self.par[x as usize];
            if !self.is_splay_root(p) {
                let g = self.par[p as usize];
                let zig_zig = (self.ch[g as usize][0] == p) == (self.ch[p as usize][0] == x);
                self.rotate(if zig_zig { p } else { x });
            }
            self.rotate(x);
        }
    }

    /// Makes the path from the root to `x` one splay tree with `x` at its
    /// top and nothing below `x` on it.
    fn access(&mut self, x: u32) {
        let mut below = NONE;
        let mut y = x;
        while y != NONE {
            self.splay(y);
            self.ch[y as usize][1] = below;
            below = y;
            y = self.par[y as usize];
            self.work += 1;
        }
        self.splay(x);
    }

    fn read(&mut self, x: u32) -> u32 {
        self.splay(x);
        self.val[x as usize]
    }

    /// Gives `v` to `x` and every node above it.
    fn assign_to_root(&mut self, x: u32, v: u32) {
        self.access(x);
        self.apply(x, v);
    }

    /// Moves `x` (with everything under it) from its parent to `parent`.
    fn reparent(&mut self, x: u32, parent: u32) {
        self.access(x);
        let above = self.ch[x as usize][0];
        if above != NONE {
            self.par[above as usize] = NONE;
            self.ch[x as usize][0] = NONE;
        }
        self.par[x as usize] = parent;
    }
}

#[derive(Clone, Debug)]
struct State {
    len: u32,
    link: Option<u32>,
    next: BTreeMap<u32, u32>,
}

/// A suffix automaton over one sequence's tokens, with the chain hash of
/// their full pages.
#[derive(Clone, Debug)]
pub(crate) struct Automaton {
    states: Vec<State>,
    last: u32,
    tokens: Vec<u32>,
    page_tokens: u32,
    salt: Vec<u8>,
    /// Chain hashes of the full pages of `tokens`.
    chain: Vec<BlockHash>,
    /// The most recent end position of each state's strings (node ids are
    /// state ids).
    recency: Recency,
    /// The match as of the last append: see [`Automaton::longest_match`].
    matched: Option<(u32, u32)>,
}

impl Automaton {
    fn new(page_tokens: u32, salt: &[u8]) -> Automaton {
        let mut recency = Recency::default();
        recency.add(NONE, 0);
        Automaton {
            states: vec![State {
                len: 0,
                link: None,
                next: BTreeMap::new(),
            }],
            last: 0,
            tokens: Vec::new(),
            page_tokens,
            salt: salt.to_vec(),
            chain: Vec::new(),
            recency,
            matched: None,
        }
    }

    fn push(&mut self, c: u32) {
        let i = self.tokens.len() as u32;
        self.tokens.push(c);
        let pt = self.page_tokens as usize;
        if self.tokens.len().is_multiple_of(pt) {
            let block = &self.tokens[self.tokens.len() - pt..];
            let h = BlockManager::chain_hash(self.chain.last(), block, &self.salt);
            self.chain.push(h);
        }
        let cur = self.states.len() as u32;
        self.states.push(State {
            len: self.states[self.last as usize].len + 1,
            link: None,
            next: BTreeMap::new(),
        });
        // The new state's strings end at `i` and nowhere else. Its place in
        // the forest is set once its link is known.
        self.recency.add(NONE, i);
        let mut p = Some(self.last);
        while let Some(pp) = p {
            let st = &mut self.states[pp as usize];
            if st.next.contains_key(&c) {
                break;
            }
            st.next.insert(c, cur);
            p = st.link;
        }
        let link = match p {
            None => 0,
            Some(pp) => {
                let q = self.states[pp as usize].next[&c];
                if self.states[pp as usize].len + 1 == self.states[q as usize].len {
                    q
                } else {
                    let clone = self.states.len() as u32;
                    let mut st = self.states[q as usize].clone();
                    st.len = self.states[pp as usize].len + 1;
                    // The clone takes q's place under q's link and holds
                    // every end q's strings have.
                    let above = st.link.unwrap_or(NONE);
                    self.states.push(st);
                    let ends = self.recency.read(q);
                    self.recency.add(above, ends);
                    self.recency.reparent(q, clone);
                    let mut r = Some(pp);
                    while let Some(rr) = r {
                        let st = &mut self.states[rr as usize];
                        if st.next.get(&c) != Some(&q) {
                            break;
                        }
                        st.next.insert(c, clone);
                        r = st.link;
                    }
                    self.states[q as usize].link = Some(clone);
                    clone
                }
            }
        };
        self.states[cur as usize].link = Some(link);
        self.recency.par[cur as usize] = link;
        self.last = cur;
        // The link's strings are the longest suffix that occurred before;
        // what the forest holds for it, before this append reaches it, is
        // the end of the most recent earlier occurrence.
        let len = self.states[link as usize].len;
        self.matched = if link != 0 && len >= MIN_MATCH {
            Some((len, self.recency.read(link)))
        } else {
            None
        };
        // Every proper suffix state of the new token gained the end `i`.
        self.recency.assign_to_root(link, i);
    }

    /// The longest suffix that occurred before, as (length, end of its most
    /// recent earlier occurrence), when it is at least [`MIN_MATCH`] long.
    fn longest_match(&self) -> Option<(u32, u32)> {
        self.matched
    }

    /// The chain hash of `tokens` as the lane has it.
    fn prefix(&self) -> Digest32 {
        let pt = self.page_tokens as usize;
        let tail = &self.tokens[self.chain.len() * pt..];
        if tail.is_empty() {
            Digest32(self.chain.last().copied().unwrap_or([0u8; 32]))
        } else {
            Digest32(BlockManager::chain_hash(
                self.chain.last(),
                tail,
                &self.salt,
            ))
        }
    }

    /// The first token index the lane compares against a view whose core
    /// chain is `core`: everything before it is covered by the last chain
    /// entry both sides hold, or `None` when those entries differ.
    fn agrees_from(&self, core: &[BlockHash]) -> Option<usize> {
        let k = self.chain.len().min(core.len());
        if k > 0 && self.chain[k - 1] != core[k - 1] {
            return None;
        }
        Some(k * self.page_tokens as usize)
    }

    /// Whether `view` shows the tokens the lane holds, then possibly more:
    /// `Some(tokens compared)` when it does, `None` when it does not.
    /// A chain entry commits to every token before it (SHA-256 chain), so
    /// one entry and the tokens after it stand for the whole comparison.
    fn extended_by(&self, view: &DraftView<'_>) -> Option<usize> {
        if self.page_tokens != view.page_tokens
            || self.salt != view.salt
            || self.tokens.len() > view.tokens.len()
        {
            return None;
        }
        let from = self.agrees_from(view.chain)?;
        // Counted where the comparison is made, one per token looked at.
        let mut compared = 0;
        for (mine, theirs) in self.tokens[from..].iter().zip(&view.tokens[from..]) {
            compared += 1;
            if mine != theirs {
                return None;
            }
        }
        Some(compared)
    }
}

/// Lane S's read of one sequence with no engine under it, for a counterfactual
/// on recorded text: the draft the lane makes at [`DraftLength::MatchLength`].
pub struct SessionRead(Automaton);

impl SessionRead {
    /// The read once the sequence holds `tokens`.
    pub fn new(tokens: &[u32]) -> SessionRead {
        let mut read = SessionRead(Automaton::new(u32::MAX, b""));
        tokens.iter().for_each(|&t| read.push(t));
        read
    }

    pub fn push(&mut self, token: u32) {
        self.0.push(token);
    }

    /// The tokens the lane would draft next, at most 16; none on no match.
    pub fn draft(&self) -> &[u32] {
        let Some((len, end)) = self.0.longest_match() else {
            return &[];
        };
        let rest = &self.0.tokens[end as usize + 1..];
        &rest[..rest.len().min(len.min(u32::from(MAX_DRAFTS)) as usize)]
    }
}

/// The chain hash of a prefix: the page chain hash (`BlockManager::chain_hash`,
/// the id the prefix cache and the DAG use) over its full pages, then over
/// the partial last page if there is one. Computed from the tokens given.
pub fn prefix_digest(tokens: &[u32], page_tokens: u32, salt: &[u8]) -> Digest32 {
    let mut parent: Option<BlockHash> = None;
    for block in tokens.chunks(page_tokens.max(1) as usize) {
        parent = Some(BlockManager::chain_hash(parent.as_ref(), block, salt));
    }
    Digest32(parent.unwrap_or([0u8; 32]))
}

/// The same chain hash as [`prefix_digest`], folded from the core's chain of
/// the sequence's full pages (`DraftView::chain`) over the tokens after it:
/// at most one page of hashing when the chain is current (LANE-LINEAR, D-2).
/// Entries of `chain` past the full pages `tokens` holds are not used. The
/// answer rests on the chain entry it starts from being the core's hash of
/// the tokens before it, not on those tokens themselves.
/// The second value is the number of tokens it hashed.
fn fold_prefix(
    chain: &[BlockHash],
    tokens: &[u32],
    page_tokens: u32,
    salt: &[u8],
) -> (Digest32, usize) {
    let pt = page_tokens.max(1) as usize;
    let k = chain.len().min(tokens.len() / pt);
    let mut parent: Option<BlockHash> = k.checked_sub(1).map(|j| chain[j]);
    // Counted where the hashing is done, one per token handed to the hash.
    let mut hashed = 0;
    for block in tokens[k * pt..].chunks(pt) {
        parent = Some(BlockManager::chain_hash(parent.as_ref(), block, salt));
        hashed += block.len();
    }
    (Digest32(parent.unwrap_or([0u8; 32])), hashed)
}

// --------------------------------------------------------------- the tables

/// The table cell: context bucket (prefix tokens / 4096) and draft length
/// bucket (1, 2, 3, then 8, 16), as the owner's MetaAutomaton cell without
/// temperature and top-k.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    pub context_bucket: u32,
    pub length_bucket: u8,
}

/// Tokens per context bucket (owner's `meta_automaton.py`, line 50).
const CONTEXT_BUCKET_TOKENS: u32 = 4096;

impl Cell {
    pub fn of(prefix_len: u32, drafted: u8) -> Cell {
        Cell {
            context_bucket: prefix_len / CONTEXT_BUCKET_TOKENS,
            length_bucket: match drafted {
                0..=3 => drafted,
                4..=8 => 8,
                _ => 16,
            },
        }
    }
}

/// One cell of a lane's cost table: verify passes, tokens drafted and
/// accepted in them, and the engine's measured encode time of those passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CostRow {
    pub passes: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub encode_ns: u64,
}

/// One cell of a lane's survival table: positions drafted and positions
/// that survived the verify.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurvivalRow {
    pub drafted: u64,
    pub survived: u64,
}

/// The survival table (SPEC-S2) and the cost table (part d), per lane key.
/// Integer counts only, built from events the logs hold, so a replay of the
/// logs rebuilds them ([`LaneTables::rebuild`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneTables {
    /// By (lane, cell, draft position 1..=16).
    pub survival: BTreeMap<([u8; 32], Cell, u8), SurvivalRow>,
    /// By (lane, cell).
    pub cost: BTreeMap<([u8; 32], Cell), CostRow>,
}

impl LaneTables {
    /// One verify pass of `drafted` drafts of which `accepted` survived.
    pub fn record(
        &mut self,
        lane: ProposerKey,
        prefix_len: u32,
        drafted: u8,
        accepted: u8,
        encode_ns: u64,
    ) {
        let cell = Cell::of(prefix_len, drafted);
        for pos in 1..=drafted {
            let row = self.survival.entry((lane.0, cell, pos)).or_default();
            row.drafted += 1;
            if pos <= accepted {
                row.survived += 1;
            }
        }
        let row = self.cost.entry((lane.0, cell)).or_default();
        row.passes += 1;
        row.drafted += u64::from(drafted);
        row.accepted += u64::from(accepted);
        row.encode_ns = row.encode_ns.saturating_add(encode_ns);
    }

    /// Rebuilds the tables from a run's regulator log and scheduler input
    /// log. An admitted proposal is a verify pass when the next event of its
    /// (sequence, lane) is an observation of the engine's counts; its time
    /// is the encode time of the step result with that engine receipt. A
    /// failed pass (a Skip) is not in the tables. Refuses, by name, an
    /// admitted proposal with no pass, a pass whose drafted count is not the
    /// proposal's, and a pass with no step result.
    pub fn rebuild(reg: &RegulatorLog, inputs: &InputLog) -> Result<LaneTables, OmError> {
        let results: Vec<([u8; 32], u64)> = inputs
            .receipts()
            .iter()
            .filter_map(|r| match &r.body().event {
                InputEvent::StepResult(s) => Some((s.receipt_sha256, s.encode_ns)),
                _ => None,
            })
            .collect();
        let mut cursor = 0usize;
        let mut pending: BTreeMap<(u64, [u8; 32]), (u32, u8)> = BTreeMap::new();
        let mut tables = LaneTables::default();
        for (n, r) in reg.receipts().iter().enumerate() {
            match &r.body().event {
                EventBody::Propose(b) if b.verdict == ProposalVerdict::Admitted => {
                    let f = b.header.fields();
                    if pending
                        .insert((b.seq.0, b.key.0), (f.prefix_len, b.header.len()))
                        .is_some()
                    {
                        return Err(refuse(
                            "drive.lane.rebuild",
                            "a proposal was admitted before the one before it was verified",
                            format!("receipt={n}, seq={}", b.seq.0),
                        ));
                    }
                }
                EventBody::Observe(b) => {
                    let Some((prefix_len, drafted)) = pending.remove(&(b.seq.0, b.key.0)) else {
                        continue;
                    };
                    let ObservationSource::EngineTelemetry(t) = b.source else {
                        return Err(refuse(
                            "drive.lane.rebuild",
                            "a verify pass is observed from another source than the engine",
                            format!("receipt={n}, seq={}", b.seq.0),
                        ));
                    };
                    if t.drafted() != drafted {
                        return Err(refuse(
                            "drive.lane.rebuild",
                            "a verify pass drafted another count than its proposal",
                            format!(
                                "receipt={n}, seq={}, proposed={drafted}, drafted={}",
                                b.seq.0,
                                t.drafted()
                            ),
                        ));
                    }
                    let Some(at) = results[cursor..]
                        .iter()
                        .position(|(rc, _)| *rc == t.engine_receipt().0)
                    else {
                        return Err(refuse(
                            "drive.lane.rebuild",
                            "a verify pass has no step result with its engine receipt",
                            format!("receipt={n}, engine_receipt={}", t.engine_receipt()),
                        ));
                    };
                    cursor += at;
                    let encode_ns = results[cursor].1;
                    cursor += 1;
                    tables.record(b.key, prefix_len, t.drafted(), t.accepted(), encode_ns);
                }
                EventBody::Skip(b) => {
                    pending.remove(&(b.seq.0, b.key.0));
                }
                EventBody::Release(b) => {
                    if let Some(((seq, _), _)) = pending
                        .range((b.seq.0, [0u8; 32])..=(b.seq.0, [0xff; 32]))
                        .next()
                    {
                        return Err(refuse(
                            "drive.lane.rebuild",
                            "a sequence was released with an admitted proposal never verified",
                            format!("receipt={n}, seq={seq}"),
                        ));
                    }
                }
                _ => {}
            }
        }
        if let Some(((seq, _), _)) = pending.iter().next() {
            return Err(refuse(
                "drive.lane.rebuild",
                "the log ends with an admitted proposal never verified",
                format!("seq={seq}"),
            ));
        }
        Ok(tables)
    }
}

// ------------------------------------------------------------ the live lane

/// The drafts the regulator admitted for the step being planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub challenge: Option<crate::recall_source::Challenge>,
    pub seq: u64,
    pub tokens: Vec<u32>,
    pub prefix_len: u32,
}

/// Packet POOLS. The tokens offered at one chance, and how many of them, from
/// the first, are the ones the sequence went on to produce.
struct Waiting {
    tokens: Vec<u32>,
    right: usize,
    over: bool,
}

/// The lane's live state, kept in the pipeline's shared state.
pub(crate) struct LaneState {
    pub key: ProposerKey,
    pub config: DraftLane,
    /// The attached model's identity digest.
    pub model: Digest32,
    /// The regulator policy's digest the lane makes its proposals under.
    pub policy: Digest32,
    automata: BTreeMap<u64, Automaton>,
    /// Lane R under rule scope: each sequence's scope cursor, so a read
    /// costs the bytes of the tokens committed since the last one.
    cursors: BTreeMap<u64, ScopeCursor>,
    /// Packet POOLS: what stands behind the last proposal, and each sequence's
    /// chances whose tokens do not all exist yet, oldest first.
    held: Option<Held>,
    waiting: BTreeMap<u64, VecDeque<Waiting>>,
    /// Lane N: the rule and all it has seen, and whether the step being
    /// planned is one it wants no other queued behind.
    counted: Option<Counted>,
    pub hold: bool,
    pub planned: Option<Planned>,
    pub tables: LaneTables,
    pub audit: Option<crate::recall_source::RecallAudit>,
    recall_from: Option<u32>,
    /// What the last ask cost, counted where the work is done: tokens
    /// compared against the view (`propose`) and tokens hashed for the
    /// regulator's prefix (`ask`). `None` where that step did not run.
    #[cfg(test)]
    pub last_ask: (Option<usize>, Option<usize>),
    /// Tokens the last ask appended to the sequence's automaton.
    #[cfg(test)]
    pub last_appended: usize,
}

impl LaneState {
    pub fn new(config: DraftLane, model: Digest32, policy: Digest32) -> Result<LaneState, OmError> {
        let (name, counted) = match &config.source {
            DraftSource::Session => (LOOKUP_LANE, None),
            DraftSource::Recall(_) => (RECALL_LANE, None),
            DraftSource::Counted(c) => (COUNTED_LANE, Some(c.rule()?)),
            DraftSource::CountedAtOpen(_) => {
                return Err(refuse(
                    "drive.lane",
                    "the counted lane has no prices yet",
                    "source=CountedAtOpen",
                ))
            }
        };
        Ok(LaneState {
            key: lane_key(name),
            config,
            model,
            policy,
            automata: BTreeMap::new(),
            cursors: BTreeMap::new(),
            held: None,
            waiting: BTreeMap::new(),
            counted,
            hold: false,
            planned: None,
            tables: LaneTables::default(),
            audit: None,
            recall_from: None,
            #[cfg(test)]
            last_ask: (None, None),
            #[cfg(test)]
            last_appended: 0,
        })
    }

    /// Whether this is lane N.
    pub fn is_counted(&self) -> bool {
        self.counted.is_some()
    }

    /// Drops what the lane holds for a sequence that ended or gave up its
    /// pages.
    pub fn forget(&mut self, seq: u64) {
        self.automata.remove(&seq);
        self.cursors.remove(&seq);
        self.waiting.remove(&seq);
        if let Some(rule) = &mut self.counted {
            rule.close(seq);
        }
    }

    /// Lane N: what the step just run brought. `drafted` drafts were planned;
    /// `wrote` names each sequence that wrote tokens, the token before them,
    /// the tokens, and what the model ranked.
    pub fn learn(&mut self, drafted: usize, wrote: &[(u64, u32, Vec<u32>, &SeqTops)]) {
        if let Some(rule) = &mut self.counted {
            rule.pay(drafted, wrote.iter().map(|w| w.2.len()).sum());
            for (seq, before, tokens, tops) in wrote {
                rule.take(*seq, *before, tokens, &tops.rows, &tops.last);
            }
        }
    }

    /// Lane N: the line the rule drafts after what the sequence holds.
    fn propose_counted(&mut self, view: &DraftView<'_>) -> Result<Option<Proposal>, OmError> {
        let Some(rule) = &mut self.counted else {
            return Ok(None);
        };
        if rule.text(view.seq_id) != Some(view.tokens) {
            // A salted request leaves no text and no rows for others.
            rule.open(view.seq_id, view.tokens, !view.salt.is_empty());
        }
        let draft = rule.draft(view.seq_id, view.cap as usize, view.stop_tokens);
        self.hold = draft.hold;
        if draft.tokens.is_empty() {
            return Ok(None);
        }
        let (prefix, _) = fold_prefix(view.chain, view.tokens, view.page_tokens, view.salt);
        let fields = ProposalFields {
            kind: ProposalKind::Counted,
            model: self.model,
            prefix,
            prefix_len: view.tokens.len() as u32,
            policy: self.policy,
            made_at_step: u64::from(view.steps),
            expires_after_steps: 0,
        };
        Proposal::new(fields, draft.tokens).map(Some)
    }

    /// Packet POOLS. Compares `token`, the next one `seq` produced, with what
    /// was offered at each of its open chances.
    pub fn follow(&mut self, seq: u64, token: u32) {
        for w in self.waiting.get_mut(&seq).into_iter().flatten() {
            if !w.over {
                let same = w.tokens[w.right] == token;
                w.right += usize::from(same);
                w.over = !same || w.right == w.tokens.len();
            }
        }
    }

    /// Packet POOLS. Takes the chances of `seq` that are over, oldest first
    /// and up to the first that is not: how many tokens were right at each.
    /// A reply that ends by itself leaves none open: an offer holds neither
    /// its stop token nor its last one (`DraftView::cap`).
    pub fn over(&mut self, seq: u64) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(queue) = self.waiting.get_mut(&seq) {
            while queue.front().is_some_and(|w| w.over) {
                out.extend(queue.pop_front().map(|w| w.right as u8));
            }
        }
        out
    }

    /// Packet POOLS. The proposal cut to the length the pools take in Acting,
    /// `None` for no draft; in Shadow, and without pools, the proposal.
    fn by_pools(
        &mut self,
        reg: &mut RegSide,
        backend: Backend,
        seq: u64,
        proposal: Proposal,
    ) -> Result<Option<Proposal>, OmError> {
        let Some(prices) = self.config.pools() else {
            return Ok(Some(proposal));
        };
        // At most 16: a proposal is no longer.
        let offered = proposal.tokens().len() as u8;
        let fit: Vec<Price> = prices
            .iter()
            .copied()
            .filter(|p| p.length <= offered)
            .collect();
        let mut length = match reg.mode() {
            Mode::Acting => 0,
            Mode::Shadow | Mode::Off => offered,
        };
        if let Some(most) = fit.first() {
            let held = self.held.ok_or_else(|| {
                refuse(
                    "drive.lane",
                    "nothing is known to stand behind an offer the pools are asked about",
                    format!("seq={seq}"),
                )
            })?;
            let mut lengths = vec![offered];
            lengths.extend(fit.iter().map(|p| p.length));
            lengths.push(0);
            let speculate = |&draft_len: &u8| PlanAction::Speculate {
                draft_len,
                lanes: 0,
            };
            let actions: Vec<PlanAction> = lengths.iter().map(speculate).collect();
            acting_gate(reg.mode(), backend, DecisionPoint::Speculation, &actions)?;
            let key = self.key;
            reg.event(|r| {
                let (chosen, receipt) = r.chance(SeqId(seq), key, held, &fit, offered)?;
                length = chosen;
                Ok(receipt)
            })?;
            self.waiting.entry(seq).or_default().push_back(Waiting {
                tokens: proposal.tokens()[..usize::from(most.length)].to_vec(),
                right: 0,
                over: false,
            });
        }
        if length == 0 {
            return Ok(None);
        }
        if length < offered {
            let cut = proposal.tokens()[..usize::from(length)].to_vec();
            return Proposal::new(proposal.fields(), cut).map(Some);
        }
        Ok(Some(proposal))
    }

    /// Lane R: the store's read of everything the sequence holds, as a
    /// proposal of kind `Recall`.
    fn propose_recall(
        &mut self,
        r: &RecallLane,
        view: &DraftView<'_>,
    ) -> Result<Option<Proposal>, OmError> {
        let verdict = if r.rule == Rule::Scope {
            let cur = self
                .cursors
                .entry(view.seq_id)
                .or_insert_with(|| r.store.scope_cursor());
            cur.advance(&r.store, view.tokens);
            r.store.read_scoped(view.tokens, cur, None)
        } else if r.pools.is_some() {
            let (verdict, behind) = r.store.read_freq(view.tokens, None);
            self.held = behind.map(|b| Held::of(b.longest, b.voters, b.agree));
            verdict
        } else {
            r.store.read(view.tokens, r.rule, None)
        };
        let Verdict::Recall { tokens, from } = verdict else {
            return Ok(None);
        };
        if self.audit.is_some() {
            self.recall_from = Some(from);
        }
        let want = match self.config.length {
            DraftLength::Fixed(n) => usize::from(n),
            DraftLength::MatchLength => tokens.len(),
        }
        .min(view.cap as usize)
        .min(usize::from(MAX_DRAFTS))
        .min(tokens.len());
        let take = tokens[..want]
            .iter()
            .position(|t| view.stop_tokens.contains(t))
            .unwrap_or(want);
        if take == 0 {
            return Ok(None);
        }
        let (prefix, _) = fold_prefix(view.chain, view.tokens, view.page_tokens, view.salt);
        let fields = ProposalFields {
            kind: ProposalKind::Recall,
            model: self.model,
            prefix,
            prefix_len: view.tokens.len() as u32,
            policy: self.policy,
            made_at_step: u64::from(view.steps),
            expires_after_steps: 0,
        };
        Proposal::new(fields, tokens[..take].to_vec()).map(Some)
    }

    /// The lane's proposal for the sequence `view` shows, or `None` when the
    /// lane abstains.
    fn propose(&mut self, view: &DraftView<'_>) -> Result<Option<Proposal>, OmError> {
        if let DraftSource::Recall(r) = &self.config.source {
            let r = r.clone();
            return self.propose_recall(&r, view);
        }
        if self.counted.is_some() {
            return self.propose_counted(view);
        }
        let a = self
            .automata
            .entry(view.seq_id)
            .or_insert_with(|| Automaton::new(view.page_tokens, view.salt));
        let compared = a.extended_by(view);
        if compared.is_none() {
            *a = Automaton::new(view.page_tokens, view.salt);
        }
        #[cfg(test)]
        {
            self.last_ask = (compared, None);
            self.last_appended = 0;
        }
        for &t in &view.tokens[a.tokens.len()..] {
            a.push(t);
            #[cfg(test)]
            {
                self.last_appended += 1;
            }
        }
        let Some((len, end)) = a.longest_match() else {
            return Ok(None);
        };
        let want = match self.config.length {
            DraftLength::Fixed(n) => u32::from(n),
            DraftLength::MatchLength => len,
        }
        .min(view.cap)
        .min(u32::from(MAX_DRAFTS));
        let start = end as usize + 1;
        let take = (want as usize).min(a.tokens.len() - start);
        // A stop token ends the request, and the core refuses a draft that
        // holds one: the draft stops before the first.
        let take = a.tokens[start..start + take]
            .iter()
            .position(|t| view.stop_tokens.contains(t))
            .unwrap_or(take);
        if take == 0 {
            return Ok(None);
        }
        let fields = ProposalFields {
            kind: ProposalKind::Lookup,
            model: self.model,
            prefix: a.prefix(),
            prefix_len: a.tokens.len() as u32,
            policy: self.policy,
            made_at_step: u64::from(view.steps),
            expires_after_steps: 0,
        };
        Proposal::new(fields, a.tokens[start..start + take].to_vec()).map(Some)
    }
}

/// The proposal cut to a length `backend` verifies in one pass: any on the
/// reference executor, the longest of [`MLX_DRAFTS`] that fits on MLX.
fn as_verified(backend: Backend, proposal: Proposal) -> Result<Proposal, OmError> {
    let offered = proposal.tokens();
    let fits = MLX_DRAFTS.map(usize::from);
    let n = match fits.into_iter().find(|n| *n <= offered.len()) {
        Some(n) if backend == Backend::Mlx && n < offered.len() => n,
        _ => return Ok(proposal),
    };
    Proposal::new(proposal.fields(), offered[..n].to_vec())
}

/// The regulated policy with the draft lane (S, R or N) as its draft rule. Every
/// other decision point is the regulated policy's.
pub(crate) struct DraftingPolicy {
    inner: RegulatedPolicy,
    shared: Rc<RefCell<Shared>>,
    rules: String,
}

impl DraftingPolicy {
    pub fn new(inner: RegulatedPolicy, shared: Rc<RefCell<Shared>>, lane: DraftLane) -> Self {
        DraftingPolicy {
            inner,
            shared,
            rules: lane.rules(),
        }
    }

    fn ask(&self, view: &DraftView<'_>) -> Result<Vec<u32>, OmError> {
        let mut sh = self.shared.borrow_mut();
        let Shared {
            reg,
            lane,
            know,
            backend,
            ..
        } = &mut *sh;
        let lane = lane.as_mut().ok_or_else(|| {
            refuse(
                "drive.lane",
                "the draft rule was asked with no lane attached",
                format!("seq={}", view.seq_id),
            )
        })?;
        let seq = SeqId(view.seq_id);
        // A sequence admitted in this same input is not in the regulator
        // yet (the driver admits it after the input); the lane abstains.
        if !reg.is_live(seq, lane.key) {
            return Ok(Vec::new());
        }
        let Some(proposal) = lane.propose(view)? else {
            return Ok(Vec::new());
        };
        let proposal = as_verified(*backend, proposal)?;
        // Before the admission: a proposal the regulator admits is verified.
        let Some(proposal) = lane.by_pools(reg, *backend, view.seq_id, proposal)? else {
            return Ok(Vec::new());
        };
        let header = proposal.header(proposal_digest(&proposal));
        let (prefix, _hashed) = fold_prefix(view.chain, view.tokens, view.page_tokens, view.salt);
        #[cfg(test)]
        {
            lane.last_ask.1 = Some(_hashed);
        }
        let at = ProposalBinding {
            model: lane.model,
            prefix,
            prefix_len: view.tokens.len() as u32,
            step: u64::from(view.steps),
        };
        let key = lane.key;
        let mut verdict = None;
        reg.event(|r| {
            let p = r.propose(seq, key, header, at)?;
            verdict = Some(p.verdict);
            Ok(p.receipt)
        })?;
        if verdict != Some(ProposalVerdict::Admitted) {
            return Ok(Vec::new());
        }
        let mut tokens = proposal.tokens().to_vec();
        // Audit 2026-12-21, finding 1: the length is under the regulator's
        // throttle (kappa's caps and the holding governor). When the cap in
        // force is below the proposal, the regulator decides between the
        // proposal (the default) and the proposal cut to the cap. Shadow
        // records it and plans the proposal; Acting plans the cut. A cut
        // draft is lossless on the only executor the lane runs on: the
        // reference verifies 1 + D rows and rolls back bitwise, so the
        // tokens are the same for every D (`REFERENCE_LOSSLESS_DRAFT`);
        // `acting_gate` holds Acting to that set all the same.
        let n = u8::try_from(tokens.len())
            .ok()
            .filter(|n| *n <= MAX_DRAFTS)
            .ok_or_else(|| {
                refuse(
                    "drive.lane",
                    "an admitted proposal is longer than the draft limit",
                    format!(
                        "seq={}, len={}, max={MAX_DRAFTS}",
                        view.seq_id,
                        tokens.len()
                    ),
                )
            })?;
        let cap = if lane.config.pools().is_some() && reg.mode() == Mode::Acting {
            // The length was chosen above.
            n
        } else {
            reg.throttle(seq, key)?.caps_used.draft
        };
        let context = view.tokens.len() as u32;
        let option =
            |draft_len: u8, info_gain: Option<Q32_31>, expected: Option<Q32_31>| {
                // A draft of D is 1 + D rows of the sequence (speculation.rs).
                let rows = 1u32 + u32::from(draft_len);
                let pages = pages_needed(context, rows, view.page_tokens)
                    .saturating_sub(pages_needed(context, 1, view.page_tokens));
                let mut c = cost(u64::from(rows), know.micros(u64::from(rows)), pages);
                c.info_gain = info_gain;
                c.expected_accepted = expected;
                (
                    PlanAction::Speculate {
                        draft_len,
                        lanes: 0,
                    },
                    c,
                )
            };
        if let Some(beta) = lane.config.efe_beta {
            // Packet J-10e: the expected free energy decides the length.
            // Options: the proposal (default), the cut to the cap when it
            // is lower, and no draft. I and the level are the belief's.
            let belief = reg
                .belief(seq, key)
                .ok_or_else(|| not_admitted_lane(seq, key))?;
            let mut lengths = vec![n];
            if cap < n {
                lengths.push(cap);
            }
            if !lengths.contains(&0) {
                lengths.push(0);
            }
            let mut options = Vec::with_capacity(lengths.len());
            for &len in &lengths {
                let gain = belief.information_gain(len).map_err(|r| {
                    refuse(
                        "drive.lane",
                        "the acceptance belief refused the information gain",
                        format!("seq={}, len={len}, refusal={r}", view.seq_id),
                    )
                })?;
                // J-10f: the posterior E[N], not the plug-in sum of the
                // mean's powers (Jensen: the plug-in is low).
                let expected = belief.expected_accepted(len).map_err(|r| {
                    refuse(
                        "drive.lane",
                        "the acceptance belief refused the expected accepted count",
                        format!("seq={}, len={len}, refusal={r}", view.seq_id),
                    )
                })?;
                options.push(option(len, Some(gain), Some(expected)));
            }
            let actions: Vec<PlanAction> = options.iter().map(|(a, _)| *a).collect();
            acting_gate(reg.mode(), *backend, DecisionPoint::Speculation, &actions)?;
            let verdict = reg.decide_objective(
                Subject::Stream { seq, key },
                DecisionPoint::Speculation,
                &options,
                Calibration::Uncalibrated { value: beta },
                Some(belief.mean()),
            )?;
            tokens.truncate(usize::from(lengths[verdict.chosen()]));
            if tokens.is_empty() {
                return Ok(Vec::new());
            }
        } else if cap < n {
            let options = [option(n, None, None), option(cap, None, None)];
            acting_gate(
                reg.mode(),
                *backend,
                DecisionPoint::Speculation,
                &[options[0].0, options[1].0],
            )?;
            let verdict = reg.decide(
                Subject::Stream { seq, key },
                DecisionPoint::Speculation,
                &options,
            )?;
            if verdict.chosen() == 1 {
                tokens.truncate(usize::from(cap));
            }
            if tokens.is_empty() {
                return Ok(Vec::new());
            }
        }
        // Replay only. Use the very same cursor and context, after the
        // regulator has settled the actual length. Never propose this read.
        let challenge = if let (DraftSource::Recall(r), Some(from)) =
            (&lane.config.source, lane.recall_from.take())
        {
            let stream = r
                .store
                .stream_of(from)
                .ok_or_else(|| OmError::Invalid("drive.recall_audit: missing stream".into()))?;
            let without = if let Some(cur) = lane.cursors.get(&view.seq_id) {
                r.store.read_scoped(view.tokens, cur, Some(stream))
            } else {
                r.store.read(view.tokens, r.rule, Some(stream))
            };
            let alternative = match without {
                Verdict::Recall {
                    tokens: other,
                    from: pos,
                } => {
                    let id = r
                        .store
                        .stream_of(pos)
                        .filter(|&id| id != stream)
                        .ok_or_else(|| {
                            OmError::Invalid(
                                "drive.recall_audit: invalid alternative stream".into(),
                            )
                        })?;
                    let alt: Vec<_> = other
                        .into_iter()
                        .take(tokens.len())
                        .take_while(|t| !view.stop_tokens.contains(t))
                        .collect();
                    (!alt.is_empty()).then_some((id, alt))
                }
                Verdict::Hold | Verdict::Miss => None,
            };
            Some(crate::recall_source::Challenge {
                seq: view.seq_id,
                prefix_len: at.prefix_len,
                stream,
                atom: r.store.name_of(from).map(Digest32),
                alternative,
            })
        } else {
            None
        };
        lane.planned = Some(Planned {
            challenge,
            seq: view.seq_id,
            tokens: tokens.clone(),
            prefix_len: at.prefix_len,
        });
        Ok(tokens)
    }
}

/// The lane key of a live sequence has no belief: the regulator's admit and
/// the lane disagree, which is a defect, not an abstention.
fn not_admitted_lane(seq: SeqId, key: ProposerKey) -> OmError {
    refuse(
        "drive.lane",
        "a live lane key has no acceptance belief",
        format!("seq={}, key={key:?}", seq.0),
    )
}

impl Policy for DraftingPolicy {
    fn id(&self) -> PolicyId {
        self.inner.id()
    }
    fn rules(&self) -> &'static str {
        self.inner.rules()
    }
    fn admission(&self, view: &AdmissionView) -> Admission {
        self.inner.admission(view)
    }
    fn admission_order(&self, view: &om_sched::policy::WaitingView<'_>) -> Option<Vec<usize>> {
        self.inner.admission_order(view)
    }

    fn take_order(&self, view: &om_sched::policy::TakeOrderView<'_>) -> Option<Vec<usize>> {
        self.inner.take_order(view)
    }

    fn admission_preempt(
        &self,
        view: &om_sched::policy::AdmissionPreemptView<'_>,
    ) -> Option<usize> {
        self.inner.admission_preempt(view)
    }
    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        self.inner.evict(view)
    }
    fn take(&self, view: &SeqView) -> Take {
        self.inner.take(view)
    }
    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        self.inner.preempt(view)
    }
    fn shrink(&self, view: &om_sched::policy::ShrinkView) -> Option<u32> {
        self.inner.shrink(view)
    }
    fn settled(&self, outcome: &om_sched::policy::Settled) {
        self.inner.settled(outcome)
    }
    fn draft_rules(&self) -> Option<String> {
        Some(self.rules.clone())
    }
    fn draft(&self, view: &DraftView<'_>) -> Vec<u32> {
        let asked = self.ask(view);
        self.inner.settle(Vec::new(), asked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto(tokens: &[u32]) -> Automaton {
        let mut a = Automaton::new(4, b"s");
        for &t in tokens {
            a.push(t);
        }
        a
    }

    /// The longest suffix with an earlier occurrence and that occurrence's
    /// most recent end, by brute force.
    fn brute(tokens: &[u32]) -> Option<(u32, u32)> {
        let n = tokens.len();
        for len in (1..n).rev() {
            let suffix = &tokens[n - len..];
            let ends: Vec<usize> = (len - 1..n - 1)
                .filter(|&e| &tokens[e + 1 - len..=e] == suffix)
                .collect();
            if let Some(&e) = ends.last() {
                return (len as u32 >= MIN_MATCH).then_some((len as u32, e as u32));
            }
        }
        None
    }

    #[test]
    fn the_match_is_the_longest_and_most_recent_on_every_prefix() {
        // A deterministic sweep over small alphabets, where repeats are
        // frequent, against the brute force.
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for alphabet in [1u64, 2, 3, 5] {
            for _ in 0..40 {
                let mut tokens = Vec::new();
                let mut a = Automaton::new(4, b"s");
                for _ in 0..60 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let t = (x % alphabet) as u32;
                    tokens.push(t);
                    a.push(t);
                    assert_eq!(a.longest_match(), brute(&tokens), "tokens={tokens:?}");
                }
            }
        }
    }

    #[test]
    fn most_recent_beats_earliest_and_short_matches_abstain() {
        // "1 2 3 9 ... 1 2 3 7 ... 1 2 3": the continuation is 7, not 9.
        let a = auto(&[1, 2, 3, 9, 5, 1, 2, 3, 7, 6, 1, 2, 3]);
        assert_eq!(a.longest_match(), Some((3, 7)));
        assert_eq!(a.tokens[8], 7);
        // Two tokens repeat: no match.
        assert_eq!(auto(&[1, 2, 5, 1, 2]).longest_match(), None);
    }

    #[test]
    fn the_lane_prefix_is_the_chain_hash_recomputed_from_the_tokens() {
        for n in 1..14 {
            let tokens: Vec<u32> = (0..n).map(|i| i * 7 % 5).collect();
            let a = auto(&tokens);
            assert_eq!(a.prefix(), prefix_digest(&tokens, 4, b"s"), "n={n}");
            assert_ne!(a.prefix(), prefix_digest(&tokens, 4, b"t"), "n={n}: salt");
        }
        assert_ne!(
            prefix_digest(&[1, 2], 4, b""),
            prefix_digest(&[1, 2, 0], 4, b"")
        );
    }

    #[test]
    fn the_cells_bucket_as_the_owner_cell_does() {
        assert_eq!(
            Cell::of(0, 1),
            Cell {
                context_bucket: 0,
                length_bucket: 1
            }
        );
        assert_eq!(Cell::of(4095, 3).length_bucket, 3);
        assert_eq!(
            Cell::of(4096, 4),
            Cell {
                context_bucket: 1,
                length_bucket: 8
            }
        );
        assert_eq!(Cell::of(9000, 9).length_bucket, 16);
        let mut t = LaneTables::default();
        let k = lane_key(LOOKUP_LANE);
        t.record(k, 10, 4, 2, 100);
        t.record(k, 10, 4, 4, 50);
        let c = Cell::of(10, 4);
        assert_eq!(
            t.survival[&(k.0, c, 1)],
            SurvivalRow {
                drafted: 2,
                survived: 2
            }
        );
        assert_eq!(
            t.survival[&(k.0, c, 3)],
            SurvivalRow {
                drafted: 2,
                survived: 1
            }
        );
        assert_eq!(
            t.cost[&(k.0, c)],
            CostRow {
                passes: 2,
                drafted: 8,
                accepted: 6,
                encode_ns: 150
            }
        );
    }

    #[test]
    fn a_fixed_length_outside_the_abi_range_is_refused_by_name() {
        for n in [0u8, 17] {
            let e = DraftLane {
                length: DraftLength::Fixed(n),
                source: DraftSource::Session,
                efe_beta: None,
            }
            .check()
            .unwrap_err()
            .to_string();
            assert!(e.starts_with("drive.lane:"), "{e}");
            assert!(e.contains(&format!("draft_len={n}")), "{e}");
        }
    }

    /// On MLX a proposal is cut to a pass the executor verifies.
    #[test]
    fn a_proposal_is_cut_to_the_longest_verified_pass_on_mlx() {
        let fields = ProposalFields {
            kind: ProposalKind::Lookup,
            model: digest(1),
            prefix: digest(2),
            prefix_len: 9,
            policy: digest(3),
            made_at_step: 4,
            expires_after_steps: 0,
        };
        for n in 1..=MAX_DRAFTS {
            let whole = Proposal::new(fields, (0..u32::from(n)).collect()).unwrap();
            let cut = as_verified(Backend::Mlx, whole.clone()).unwrap();
            let most = [1, 3, 7, 15].into_iter().filter(|m| *m <= n).max().unwrap();
            assert_eq!(cut.tokens(), &whole.tokens()[..usize::from(most)]);
            assert_eq!(cut.fields(), fields);
            assert_eq!(
                as_verified(Backend::Reference, whole.clone()).unwrap(),
                whole
            );
        }
    }

    // ------------------------------------------- what the lane proposes

    /// The chain the core holds when it asks about `tokens`: the full pages
    /// before the query token (`SeqState.hashes` at `computed = len - 1`).
    fn core_chain(tokens: &[u32], pt: usize, salt: &[u8]) -> Vec<BlockHash> {
        let mut chain: Vec<BlockHash> = Vec::new();
        for block in tokens[..tokens.len() - 1].chunks_exact(pt) {
            let h = BlockManager::chain_hash(chain.last(), block, salt);
            chain.push(h);
        }
        chain
    }

    fn view<'a>(
        tokens: &'a [u32],
        chain: &'a [BlockHash],
        stop: &'a [u32],
        cap: u32,
    ) -> DraftView<'a> {
        DraftView {
            seq_id: 1,
            tokens,
            chain,
            salt: b"s",
            stop_tokens: stop,
            page_tokens: 4,
            steps: 3,
            cap,
        }
    }

    /// The tokens lane S proposes for `tokens`, or `None` when it abstains.
    fn proposed(length: DraftLength, tokens: &[u32], stop: &[u32], cap: u32) -> Option<Vec<u32>> {
        let mut lane = LaneState::new(
            DraftLane {
                length,
                source: DraftSource::Session,
                efe_beta: None,
            },
            digest(1),
            digest(2),
        )
        .unwrap();
        let chain = core_chain(tokens, 4, b"s");
        lane.propose(&view(tokens, &chain, stop, cap))
            .unwrap()
            .map(|p| p.tokens().to_vec())
    }

    // The read a counterfactual uses is the draft the served lane makes.
    #[test]
    fn a_session_read_drafts_what_the_lane_proposes() {
        let mut read = super::SessionRead::new(&[]);
        let (mut tokens, mut x, mut drafted) = (Vec::new(), 7u32, 0);
        for _ in 0..600 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            tokens.push((x >> 16) % 3);
            read.push((x >> 16) % 3);
            let lane = proposed(DraftLength::MatchLength, &tokens, &[], 16).unwrap_or_default();
            assert_eq!(read.draft(), lane, "tokens={tokens:?}");
            drafted += lane.len();
        }
        assert!(drafted > 0);
        assert_eq!(super::SessionRead::new(&tokens).draft(), read.draft());
    }

    /// Lane R's proposal for `tokens` over a store of `sessions`.
    fn recalled(
        length: DraftLength,
        sessions: &[Vec<u32>],
        rule: Rule,
        tokens: &[u32],
        stop: &[u32],
        cap: u32,
    ) -> (Option<Proposal>, LaneState) {
        let store = Arc::new(Store::build(om_torus::recall_store::CARD_PARAMS, sessions).unwrap());
        let mut lane = LaneState::new(
            DraftLane {
                length,
                source: DraftSource::Recall(RecallLane {
                    store,
                    rule,
                    pools: None,
                }),
                efe_beta: None,
            },
            digest(1),
            digest(2),
        )
        .unwrap();
        let chain = core_chain(tokens, 4, b"s");
        let p = lane.propose(&view(tokens, &chain, stop, cap)).unwrap();
        (p, lane)
    }

    #[test]
    fn lane_r_proposes_the_recalled_continuation_cut_by_length_cap_and_stop_token() {
        let sessions = vec![vec![9, 1, 2, 3, 4, 5, 6, 7, 8]];
        let t = [7, 1, 2, 3];
        let m = DraftLength::MatchLength;
        let (p, lane) = recalled(m, &sessions, Rule::Freq, &t, &[], 16);
        let p = p.unwrap();
        assert_eq!(p.tokens(), &[4, 5, 6, 7, 8]);
        assert_eq!(p.kind(), ProposalKind::Recall);
        assert_eq!(p.fields().prefix, prefix_digest(&t, 4, b"s"));
        assert_eq!(p.fields().prefix_len, 4);
        assert_eq!(lane.key, lane_key(RECALL_LANE));
        // A fixed length, the core's cap, and a stop token each cut it.
        let tok = |l, stop: &[u32], cap| {
            recalled(l, &sessions, Rule::Freq, &t, stop, cap)
                .0
                .map(|p| p.tokens().to_vec())
        };
        assert_eq!(tok(DraftLength::Fixed(2), &[], 16), Some(vec![4, 5]));
        assert_eq!(tok(m, &[], 3), Some(vec![4, 5, 6]));
        assert_eq!(tok(m, &[6], 16), Some(vec![4, 5]));
        // A stop token first: nothing is proposed.
        assert_eq!(tok(m, &[4], 16), None);
        // Miss and Hold propose nothing.
        assert!(tok(m, &[], 16).is_some());
        assert!(recalled(m, &sessions, Rule::Freq, &[5, 5, 5], &[], 16)
            .0
            .is_none());
        let split = vec![vec![1, 2, 3, 10], vec![1, 2, 3, 11], vec![1, 2, 3, 12]];
        assert!(recalled(m, &split, Rule::Torus, &[1, 2, 3], &[], 16)
            .0
            .is_none());
    }

    #[test]
    fn lane_r_under_scope_keeps_one_cursor_per_sequence_and_reads_as_a_fresh_store_read() {
        use om_torus::recall_store::{Pieces, CARD_PARAMS};
        // Rust-shaped pieces for ids 0..10, as in om-torus's own tests.
        const PIECES: [&[u8]; 10] = [
            b"fn f() ", b"{ ", b"} ", b"x", b"(", b") ", b"; ", b"match ", b"impl T ", b"y",
        ];
        let pieces = Pieces::from_fn(10, |id| PIECES.get(id as usize).copied()).unwrap();
        let sessions = vec![
            vec![0, 1, 9, 4, 3, 5, 6, 9, 4, 3, 5, 6, 2],
            vec![8, 1, 7, 3, 1, 3, 9, 3, 9, 2, 2],
        ];
        let store = Arc::new(Store::build_with_pieces(CARD_PARAMS, &sessions, pieces).unwrap());
        let mut lane = LaneState::new(
            DraftLane {
                length: DraftLength::MatchLength,
                source: DraftSource::Recall(RecallLane {
                    store: Arc::clone(&store),
                    rule: Rule::Scope,
                    pools: None,
                }),
                efe_beta: None,
            },
            digest(1),
            digest(2),
        )
        .unwrap();
        // The sequence grows one token a step; each step's proposal is the
        // store's own fresh read of the whole context (exact key, then scope).
        let text = [0u32, 1, 3, 6, 3, 4, 3];
        let mut proposed_any = false;
        for p in 1..=text.len() {
            let chain = core_chain(&text[..p], 4, b"s");
            let got = lane
                .propose(&view(&text[..p], &chain, &[], 16))
                .unwrap()
                .map(|x| x.tokens().to_vec());
            let want = match store.read(&text[..p], Rule::Scope, None) {
                Verdict::Recall { tokens, .. } => Some(tokens),
                _ => None,
            };
            assert_eq!(got, want, "at {p}");
            proposed_any |= got.is_some();
            assert_eq!(lane.cursors.get(&1).unwrap().fed(), p);
        }
        assert!(proposed_any);
        // The last step had no exact match: the proposal came from the scope key.
        assert!(store.candidates(&text, None).is_empty());
        lane.forget(1);
        assert!(lane.cursors.is_empty());
    }

    #[test]
    fn lane_r_rules_name_the_store_digest_and_the_rule() {
        let a = Arc::new(
            Store::build(om_torus::recall_store::CARD_PARAMS, &[vec![1, 2, 3, 4]]).unwrap(),
        );
        let b = Arc::new(
            Store::build(om_torus::recall_store::CARD_PARAMS, &[vec![1, 2, 3, 5]]).unwrap(),
        );
        let lane = |store: &Arc<Store>, rule| DraftLane {
            length: DraftLength::MatchLength,
            source: DraftSource::Recall(RecallLane {
                store: Arc::clone(store),
                rule,
                pools: None,
            }),
            efe_beta: None,
        };
        let r = lane(&a, Rule::Torus).rules();
        assert!(
            r.starts_with("lane R (recall)")
                && r.contains(&hex(&a.digest()))
                && r.contains("rule torus"),
            "{r}"
        );
        assert_ne!(r, lane(&b, Rule::Torus).rules());
        assert_ne!(r, lane(&a, Rule::Freq).rules());
        assert_eq!(
            lane(&a, Rule::Torus),
            lane(&Arc::new((*a).clone()), Rule::Torus)
        );
        assert_ne!(lane(&a, Rule::Torus), lane(&b, Rule::Torus));
    }

    #[test]
    fn the_lane_proposes_what_followed_the_most_recent_match_and_stops_before_a_stop_token() {
        // "1 2 3" ends the text and occurred twice before; the most recent
        // occurrence (ending at index 8) was followed by 4 5 6 1 2 3.
        let t = [1, 2, 3, 9, 8, 7, 1, 2, 3, 4, 5, 6, 1, 2, 3];
        let m = DraftLength::MatchLength;
        assert_eq!(proposed(m, &t, &[], 16), Some(vec![4, 5, 6]));
        assert_eq!(
            proposed(DraftLength::Fixed(5), &t, &[], 16),
            Some(vec![4, 5, 6, 1, 2])
        );
        // The continuation ends with the text.
        assert_eq!(
            proposed(DraftLength::Fixed(16), &t, &[], 16),
            Some(vec![4, 5, 6, 1, 2, 3])
        );
        assert_eq!(proposed(m, &t, &[], 2), Some(vec![4, 5]));
        // Cut before the first stop token; abstain when it is the first.
        assert_eq!(proposed(m, &t, &[6], 16), Some(vec![4, 5]));
        assert_eq!(proposed(m, &t, &[5, 9], 16), Some(vec![4]));
        assert_eq!(proposed(m, &t, &[4], 16), None);
        // Every stop token of the set counts, not only the one listed first
        // (R15 of B1-LANE, N3): a request may stop on several ids.
        assert_eq!(proposed(m, &t, &[9, 5], 16), Some(vec![4]));
        assert_eq!(proposed(m, &t, &[7, 8, 6], 16), Some(vec![4, 5]));
        // A match shorter than three tokens is no match.
        assert_eq!(proposed(m, &[1, 2, 7, 1, 2], &[], 16), None);
        // The proposal binds the chain hash of the tokens it was made over.
        let mut lane = LaneState::new(
            DraftLane {
                length: m,
                source: DraftSource::Session,
                efe_beta: None,
            },
            digest(1),
            digest(2),
        )
        .unwrap();
        let chain = core_chain(&t, 4, b"s");
        let p = lane.propose(&view(&t, &chain, &[], 16)).unwrap().unwrap();
        let fields = p.header(proposal_digest(&p)).fields();
        assert_eq!(fields.prefix, prefix_digest(&t, 4, b"s"));
        assert_eq!(
            (
                fields.prefix_len,
                fields.made_at_step,
                fields.model,
                fields.policy
            ),
            (15, 3, digest(1), digest(2))
        );
    }

    /// The lane on the live path: a regulator with the lane key admitted
    /// for sequence 1, and the drafting policy over it.
    fn live_lane() -> (DraftingPolicy, Rc<RefCell<Shared>>) {
        live_lane_in(Mode::Shadow)
    }

    fn live_lane_in(mode: Mode) -> (DraftingPolicy, Rc<RefCell<Shared>>) {
        live_lane_with(mode, None)
    }

    fn live_lane_with(
        mode: Mode,
        efe_beta: Option<Q32_31>,
    ) -> (DraftingPolicy, Rc<RefCell<Shared>>) {
        let policy =
            crate::config::lane_regulator_policy(mode, 2, unit_weights().unwrap()).unwrap();
        let lane = DraftLane {
            length: DraftLength::MatchLength,
            source: DraftSource::Session,
            efe_beta,
        };
        let shared = Rc::new(RefCell::new(Shared {
            reg: crate::policy::RegSide::live(policy),
            know: crate::policy::Knowledge::new(),
            fault: None,
            backend: om_engine_ir::substrate::Backend::Reference,
            lane: Some(LaneState::new(lane.clone(), digest(1), policy_digest(&policy)).unwrap()),
        }));
        shared
            .borrow_mut()
            .reg
            .event(|r| r.admit(SeqId(1), &[lane_key(LOOKUP_LANE)]))
            .unwrap();
        let regulated = RegulatedPolicy::over(Rc::clone(&shared), mode, crate::policy::Inner::Lru);
        (
            DraftingPolicy::new(regulated, Rc::clone(&shared), lane),
            shared,
        )
    }

    fn last_verdict(shared: &Rc<RefCell<Shared>>) -> ProposalVerdict {
        let sh = shared.borrow();
        let crate::policy::RegSide::Live { log, .. } = &sh.reg else {
            panic!("a live regulator");
        };
        match &log.receipts().last().unwrap().body().event {
            EventBody::Propose(b) => b.verdict,
            other => panic!("the last receipt is not a proposal: {other:?}"),
        }
    }

    #[test]
    fn a_proposal_over_a_stale_prefix_is_refused_by_the_regulator_and_the_lane_abstains() {
        let (policy, shared) = live_lane();
        // Sixteen tokens of four-token pages: the lane holds four chain
        // entries, the core three (the query token's page is not accounted
        // until its step ends).
        let t = [1, 2, 3, 9, 8, 7, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4];
        let chain = core_chain(&t, 4, b"s");
        assert_eq!(chain.len(), 3);
        let v = view(&t, &chain, &[], 16);
        assert_eq!(policy.draft(&v), vec![5, 6, 1, 2]);
        assert_eq!(last_verdict(&shared), ProposalVerdict::Admitted);
        // Plant a stale cache in the one entry the lane cannot check against
        // the core's chain: its chain hash of the last page no longer
        // matches the tokens. The binding is computed from what the core
        // holds, so the regulator refuses the prefix, receipted.
        {
            let mut sh = shared.borrow_mut();
            let a = sh.lane.as_mut().unwrap().automata.get_mut(&1).unwrap();
            assert_eq!(a.chain.len(), 4);
            *a.chain.last_mut().unwrap() = [0xee; 32];
        }
        assert_eq!(policy.draft(&v), Vec::<u32>::new());
        assert_eq!(
            last_verdict(&shared),
            ProposalVerdict::Refused(om_regulator::ir::proposal::ProposalRefusal::Prefix)
        );
        assert!(shared.borrow().fault.is_none());
    }

    /// Packet J-10e. With `β` stated, every admitted proposal is a version-2
    /// speculation decision over the proposal and no draft, scored by the
    /// expected free energy with `I` and the level from the stream's Beta
    /// belief. Shadow records it and plans the proposal; the log replays to
    /// the same belief; Acting refuses the uncalibrated `β` by name.
    #[test]
    fn with_beta_the_draft_length_is_an_expected_free_energy_decision() {
        use om_regulator::ir::regulator::{DecisionPoint, PlanAction};
        let block: Vec<u32> = (1..=12).collect();
        let t: Vec<u32> = [&block[..], &block[..], &block[..3]].concat();
        let chain = core_chain(&t, 4, b"s");
        let v = view(&t, &chain, &[], 16);
        let key = lane_key(LOOKUP_LANE);
        let (policy, shared) = live_lane_with(Mode::Shadow, Some(Q32_31::ONE));
        // Observed steps move the belief off its prior: 3 of 8 accepted.
        for i in 0..5u8 {
            shared
                .borrow_mut()
                .reg
                .event(|r| r.observe_engine(SeqId(1), key, 8, 3, Digest32([i + 1; 32])))
                .unwrap();
        }
        let planned = policy.draft(&v);
        let sh = shared.borrow();
        assert!(sh.fault.is_none(), "{:?}", sh.fault);
        let crate::policy::RegSide::Live { reg, log } = &sh.reg else {
            panic!("a live regulator");
        };
        let belief = *reg.belief(SeqId(1), key).unwrap();
        assert_eq!(belief.steps(), 5);
        let EventBody::Decide(body) = &log.receipts().last().unwrap().body().event else {
            panic!("the length is decided and receipted");
        };
        let d = body.decision();
        assert_eq!(d.point(), DecisionPoint::Speculation);
        assert!(d.beta().is_some(), "a version-2 decision");
        assert_eq!(d.acceptance(), Some(belief.mean()));
        let n = planned.len() as u8;
        assert!(n >= 8, "Shadow plans the whole proposal: {planned:?}");
        let lens: Vec<u8> = d
            .options()
            .iter()
            .map(|o| match o.action() {
                PlanAction::Speculate {
                    draft_len,
                    lanes: 0,
                } => draft_len,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(lens, vec![n, 0]);
        for (o, &len) in d.options().iter().zip(&lens) {
            assert_eq!(
                o.cost().info_gain,
                Some(belief.information_gain(len).unwrap()),
                "I of a draft of {len} is the belief's"
            );
        }
        for (o, &len) in d.options().iter().zip(&lens) {
            assert_eq!(
                o.cost().expected_accepted,
                Some(belief.expected_accepted(len).unwrap()),
                "E[N] of a draft of {len} is the belief's posterior"
            );
        }
        assert_eq!(d.options()[1].cost().expected_accepted, Some(Q32_31::ZERO));
        let bytes = log.receipts().last().unwrap().body().encode();
        assert_eq!(
            u16::from_le_bytes([bytes[20], bytes[21]]),
            om_regulator::ir::regulator::RECEIPT_VERSION_V4,
            "a decision that carries E[N] is a version-4 receipt"
        );
        assert_eq!(d.options()[1].cost().info_gain, Some(Q32_31::ZERO));
        assert!(d.options()[0].cost().info_gain.unwrap().0 > 0);
        assert_eq!(body.verdict().chosen(), 0, "Shadow plans the default");
        assert!(body.verdict().proposed().is_some());
        // The log replays to the same regulator, beliefs included.
        let replayed = om_regulator::replay(log).unwrap();
        assert_eq!(replayed.belief(SeqId(1), key), Some(&belief));
        drop(sh);

        let (policy, shared) = live_lane_with(Mode::Acting, Some(Q32_31::ONE));
        let planned = policy.draft(&v);
        assert!(planned.is_empty(), "Acting plans nothing it may not decide");
        let fault = format!("{:?}", shared.borrow().fault);
        assert!(
            fault.contains("acting refuses an uncalibrated weight or beta"),
            "{fault}"
        );
    }

    /// Audit 2026-12-21, finding 1: the lane's length is under the
    /// regulator's throttle. A strained lane key (every draft rejected) has
    /// a kappa cap below the proposal; Shadow records the cut and plans the
    /// proposal, Acting plans the cut. On a healthy key nothing is asked.
    #[test]
    fn a_throttled_lane_draft_is_cut_to_the_cap_in_acting_and_recorded_in_shadow() {
        use om_regulator::ir::regulator::{DecisionPoint, PlanAction, Subject};
        // A twelve-token block twice and its first three again: the lane
        // proposes the long continuation of the earlier occurrence.
        let block: Vec<u32> = (1..=12).collect();
        let t: Vec<u32> = [&block[..], &block[..], &block[..3]].concat();
        let chain = core_chain(&t, 4, b"s");
        let v = view(&t, &chain, &[], 16);
        let key = lane_key(LOOKUP_LANE);
        for mode in [Mode::Shadow, Mode::Acting] {
            let (policy, shared) = live_lane_in(mode);
            // Healthy: the proposal is planned whole and no decision is asked.
            let whole = policy.draft(&v);
            assert_eq!(last_verdict(&shared), ProposalVerdict::Admitted);
            let n = whole.len();
            assert!(n >= 8, "{mode:?}: {whole:?}");
            // Lower the lane key's conviction: sixteen-token drafts all
            // accepted, then none (kappa is conviction about acceptance, so
            // the change, not the level, lowers it), until the cap in force
            // is below the proposal.
            let cap_now = |sh: &Rc<RefCell<Shared>>| {
                sh.borrow()
                    .reg
                    .throttle(SeqId(1), key)
                    .unwrap()
                    .caps_used
                    .draft
            };
            let mut i = 0u32;
            while usize::from(cap_now(&shared)) >= n {
                i += 1;
                assert!(i < 1000, "{mode:?}: the cap never fell below {n}");
                let accepted = if i <= 300 { 16 } else { 0 };
                shared
                    .borrow_mut()
                    .reg
                    .event(|r| {
                        r.observe_engine(
                            SeqId(1),
                            key,
                            16,
                            accepted,
                            Digest32([(i % 251) as u8 + 1; 32]),
                        )
                    })
                    .unwrap();
            }
            let cap = cap_now(&shared);
            let planned = policy.draft(&v);
            let sh = shared.borrow();
            assert!(sh.fault.is_none(), "{:?}", sh.fault);
            let crate::policy::RegSide::Live { reg, log } = &sh.reg else {
                panic!("a live regulator");
            };
            let EventBody::Decide(body) = &log.receipts().last().unwrap().body().event else {
                panic!("{mode:?}: a cut is decided and receipted");
            };
            assert_eq!(body.subject(), Subject::Stream { seq: SeqId(1), key });
            assert_eq!(body.decision().point(), DecisionPoint::Speculation);
            let lens: Vec<PlanAction> = body
                .decision()
                .options()
                .iter()
                .map(|o| o.action())
                .collect();
            assert_eq!(
                lens,
                vec![
                    PlanAction::Speculate {
                        draft_len: n as u8,
                        lanes: 0
                    },
                    PlanAction::Speculate {
                        draft_len: cap,
                        lanes: 0
                    },
                ]
            );
            assert_eq!(body.verdict().proposed(), Some(1), "{mode:?}");
            match mode {
                Mode::Shadow => assert_eq!(planned, whole),
                _ => assert_eq!(planned, whole[..usize::from(cap)].to_vec()),
            }
            // The same log read afterwards: the governor series ends where
            // the live one is, and the surprise retired feeds the stream's
            // ledger one step per observation, with ratios.
            let series = crate::ledger::holding_series(log).unwrap();
            assert_eq!(series.len(), i as usize);
            let last = series.last().unwrap();
            let live = reg.holding(SeqId(1), key).unwrap();
            assert_eq!(
                (last.slow_loss, last.fast_loss),
                (live.slow().loss(), live.fast().loss()),
                "{mode:?}"
            );
            let fed = crate::ledger::feed_log(
                log,
                crate::ledger::LedgerParams {
                    rho: 0.1,
                    drive: 0.02,
                    threshold: 5.0,
                    octave: 0.7,
                    amplitude: 1.0,
                },
            )
            .unwrap();
            let stream = fed
                .iter()
                .find(|s| s.seq == SeqId(1) && s.key == key)
                .unwrap();
            assert_eq!(stream.receipts.len(), i as usize);
            assert!(stream.ratio_steps() > 0, "{mode:?}: no ratio was fed");
        }
    }

    /// LANE-LINEAR: a stale entry the core's chain does reach is not
    /// proposed over at all. The lane sees the two chains differ, drops what
    /// it holds, rebuilds from the view and its proposal is admitted.
    #[test]
    fn a_lane_chain_that_differs_from_the_cores_is_rebuilt_from_the_view() {
        let (policy, shared) = live_lane();
        let t = [1, 2, 3, 9, 8, 7, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4];
        let chain = core_chain(&t, 4, b"s");
        let v = view(&t, &chain, &[], 16);
        assert_eq!(policy.draft(&v), vec![5, 6, 1, 2]);
        {
            let mut sh = shared.borrow_mut();
            let a = sh.lane.as_mut().unwrap().automata.get_mut(&1).unwrap();
            a.chain[1] = [0xee; 32];
            a.chain[2] = [0xee; 32];
        }
        assert_eq!(policy.draft(&v), vec![5, 6, 1, 2]);
        assert_eq!(last_verdict(&shared), ProposalVerdict::Admitted);
        let sh = shared.borrow();
        let a = &sh.lane.as_ref().unwrap().automata[&1];
        assert_eq!(a.chain, core_chain(&[&t[..], &[0]].concat(), 4, b"s"));
    }

    // ------------------------------------------------- LANE-LINEAR: cost

    /// The six sequences of H-2, and the Thue-Morse word R15 F4 added.
    fn pattern(kind: usize, n: usize) -> Vec<u32> {
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut gen = |m: u64| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((x >> 33) % m) as u32
        };
        match kind {
            0 => vec![7; n],
            1 => (0..n).map(|i| (i % 2) as u32).collect(),
            2 => (0..n).map(|i| (i % 7) as u32).collect(),
            3 => {
                // The Fibonacci word: a -> ab, b -> a.
                let (mut a, mut b) = (vec![0u32], vec![0u32, 1]);
                while b.len() < n {
                    let next = [&b[..], &a[..]].concat();
                    a = std::mem::replace(&mut b, next);
                }
                b.truncate(n);
                b
            }
            4 => (0..n).map(|_| gen(4)).collect(),
            5 => (0..n).map(|_| gen(1000)).collect(),
            // The Thue-Morse word (R15 F4: the worst found, above Fibonacci).
            _ => (0..n).map(|i| i.count_ones() % 2).collect(),
        }
    }

    const PATTERNS: [&str; 7] = [
        "one repeated token",
        "period 2",
        "period 7",
        "Fibonacci word",
        "generator over 4",
        "generator over 1000",
        "Thue-Morse word",
    ];

    /// H-4a beyond the random sweep: the periodic sequences, whose
    /// suffix-link paths are as long as the sequence.
    #[test]
    fn the_match_is_the_longest_and_most_recent_on_the_periodic_sequences() {
        for (kind, name) in PATTERNS.iter().enumerate() {
            let tokens = pattern(kind, 96);
            let mut a = Automaton::new(4, b"s");
            for (i, &t) in tokens.iter().enumerate() {
                a.push(t);
                assert_eq!(a.longest_match(), brute(&tokens[..=i]), "{name}, i={i}");
            }
        }
    }

    /// H-2: the link-cut steps of n appends grow by at most 6x per 4x of n
    /// and stay under 64 n log2 n, on every pattern. A walk of the
    /// suffix-link path took n^2 / 2 steps on the first two.
    #[test]
    fn the_recency_work_of_n_appends_grows_no_faster_than_n_log_n() {
        for (kind, name) in PATTERNS.iter().enumerate() {
            let mut before: Option<u64> = None;
            for n in [4096usize, 16384, 65536] {
                let mut a = Automaton::new(16, b"s");
                for t in pattern(kind, n) {
                    a.push(t);
                }
                let work = a.recency.work;
                let bound = 64 * n as u64 * u64::from(n.ilog2());
                println!("LANE-LINEAR H-2 {name}: n={n} work={work} bound={bound}");
                assert!(work <= bound, "{name}: n={n} work={work} > {bound}");
                if let Some(b) = before {
                    assert!(work <= 6 * b, "{name}: n={n} work={work} > 6 x {b}");
                }
                before = Some(work);
            }
        }
    }

    /// H-4b and the arithmetic of H-3: with the chain the core holds, the
    /// folded prefix is the prefix digest of the whole sequence, it hashes
    /// at most one page, and the lane compares under two pages, at every
    /// length.
    #[test]
    fn with_the_cores_chain_the_prefix_and_the_compare_cost_a_page_at_any_length() {
        let pt = 16usize;
        let tokens = pattern(4, 5000);
        let mut a = Automaton::new(pt as u32, b"s");
        let mut held = 0usize;
        for n in 1..=tokens.len() {
            let t = &tokens[..n];
            let chain = core_chain(t, pt, b"s");
            assert_eq!(chain.len(), (n - 1) / pt);
            assert_eq!(
                fold_prefix(&chain, t, pt as u32, b"s").0,
                prefix_digest(t, pt as u32, b"s"),
                "n={n}"
            );
            // What the fold hashes, counted by the fold: the tokens after
            // the chain, at most a page; everything without a chain.
            let (digest, hashed) = fold_prefix(&chain, t, pt as u32, b"s");
            assert_eq!(digest, prefix_digest(t, pt as u32, b"s"), "n={n}");
            assert!(
                hashed <= pt && hashed == n - chain.len() * pt,
                "n={n}: {hashed}"
            );
            assert_eq!(fold_prefix(&[], t, pt as u32, b"s").1, n, "n={n}");
            // The lane is asked at some lengths only (here every third).
            if n % 3 == 0 {
                let v = DraftView {
                    seq_id: 1,
                    tokens: t,
                    chain: &chain,
                    salt: b"s",
                    stop_tokens: &[],
                    page_tokens: pt as u32,
                    steps: 0,
                    cap: 16,
                };
                let compared = a.extended_by(&v).unwrap_or_else(|| panic!("n={n}"));
                assert!(compared < 2 * pt, "n={n}: compares {compared}");
                for &x in &t[held..] {
                    a.push(x);
                }
                held = n;
            }
        }
    }

    /// R15 of LANE-LINEAR, F1: the two per-ask counts taken where the work
    /// is done, through the drafting policy's own ask, as a sequence grows to
    /// 6,000 tokens. With the core's chain: under two pages compared and at
    /// most one hashed. With no chain (what the view carried before the core
    /// kept one with the prefix cache off): both are the whole sequence.
    #[test]
    fn an_ask_through_the_policy_compares_and_hashes_a_page_at_any_length() {
        let pt = 4usize;
        let tokens = pattern(2, 6000);
        let (policy, shared) = live_lane();
        let appended = std::cell::Cell::new(0usize);
        let cost = |n: usize, chain: &[BlockHash]| {
            let v = view(&tokens[..n], chain, &[], 16);
            let drafted = policy.draft(&v);
            let lane = shared.borrow();
            let lane = lane.lane.as_ref().unwrap();
            let (compared, hashed) = lane.last_ask;
            appended.set(lane.last_appended);
            (drafted.len(), compared, hashed)
        };
        let mut asked = 0usize;
        // Asked at every third length, as a lane that is not asked every step.
        for n in (30..=tokens.len()).step_by(3) {
            let chain = core_chain(&tokens[..n], pt, b"s");
            let (drafted, compared, hashed) = cost(n, &chain);
            assert!(drafted > 0, "n={n}: period 7 always has a match");
            let (compared, hashed) = (compared.unwrap(), hashed.unwrap());
            assert!(compared < 2 * pt, "n={n}: compared {compared}");
            assert!(hashed <= pt, "n={n}: hashed {hashed}");
            // Only the tokens since the last ask reach the automaton.
            let want = if asked == 0 { n } else { 3 };
            assert_eq!(appended.get(), want, "n={n}: appended");
            asked += 1;
        }
        assert!(asked > 1900);
        // The same ask with no chain costs the sequence: the counts are real.
        let n = tokens.len();
        let (_, compared, hashed) = cost(n, &[]);
        assert_eq!((compared, hashed), (Some(n), Some(n)));
    }

    /// R15 of LANE-LINEAR, F2: below one page there is no chain entry, and
    /// the salt check alone tells two requests with the same tokens apart.
    #[test]
    fn below_one_page_another_salt_is_not_an_extension() {
        let mut a = Automaton::new(4, b"s");
        for t in [1, 2, 3] {
            a.push(t);
        }
        let v = |salt: &'static [u8]| DraftView {
            seq_id: 1,
            tokens: &[1, 2, 3],
            chain: &[],
            salt,
            stop_tokens: &[],
            page_tokens: 4,
            steps: 0,
            cap: 16,
        };
        assert_eq!(a.extended_by(&v(b"s")), Some(3));
        assert_eq!(a.extended_by(&v(b"t")), None);
    }

    #[test]
    fn a_view_that_does_not_extend_what_the_lane_holds_is_seen_through_the_chain() {
        let pt = 4usize;
        let tokens = pattern(5, 41);
        let a = {
            let mut a = Automaton::new(pt as u32, b"s");
            for &t in &tokens[..38] {
                a.push(t);
            }
            a
        };
        let extends = |t: &[u32], salt: &'static [u8], page: u32| {
            let chain = core_chain(t, page as usize, salt);
            a.extended_by(&DraftView {
                seq_id: 1,
                tokens: t,
                chain: &chain,
                salt,
                stop_tokens: &[],
                page_tokens: page,
                steps: 0,
                cap: 16,
            })
            .is_some()
        };
        assert!(extends(&tokens, b"s", 4));
        assert!(extends(&tokens[..38], b"s", 4));
        // Shorter than what the lane holds; another salt; another page size.
        assert!(!extends(&tokens[..37], b"s", 4));
        assert!(!extends(&tokens, b"t", 4));
        assert!(!extends(&tokens, b"s", 8));
        // One token changed, at every position the lane holds: before the
        // last common chain entry (seen in the entry) and after it (seen in
        // the tokens).
        for i in 0..38 {
            let mut t = tokens.clone();
            t[i] ^= 1;
            assert!(!extends(&t, b"s", 4), "i={i}");
        }
        // A change past what the lane holds is an extension.
        let mut t = tokens.clone();
        t[39] ^= 1;
        assert!(extends(&t, b"s", 4));
        // A core chain that lags (fewer entries than full pages) costs more
        // compares and changes no answer.
        let lagging = &core_chain(&tokens, 4, b"s")[..3];
        assert_eq!(a.agrees_from(lagging), Some(12));
        assert_eq!(
            fold_prefix(lagging, &tokens, 4, b"s").0,
            prefix_digest(&tokens, 4, b"s")
        );
        // Entries past the pages the tokens hold are not used.
        let long = core_chain(&tokens, 4, b"s");
        assert_eq!(
            fold_prefix(&long, &tokens[..9], 4, b"s").0,
            prefix_digest(&tokens[..9], 4, b"s")
        );
    }

    // ------------------------------------------- rebuild: planted faults

    use crate::config::{regulator_policy, unit_weights};
    use om_regulator::ir::regulator::{Mode, VerifierReceipt, VerifierVerdict};
    use om_regulator::{policy_digest, Regulator};

    const SEQ: SeqId = SeqId(3);

    fn digest(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    /// A regulator and its log with sequence [`SEQ`] admitted on the lane.
    fn admitted() -> (Regulator, RegulatorLog, ProposerKey) {
        let policy = regulator_policy(Mode::Shadow, 4, unit_weights().unwrap()).unwrap();
        let mut reg = Regulator::new(policy);
        let mut log = RegulatorLog::new(policy);
        let lane = lane_key(LOOKUP_LANE);
        log.append(reg.admit(SEQ, &[lane]).unwrap()).unwrap();
        (reg, log, lane)
    }

    /// Proposes `len` drafts, bound to what the regulator holds: admitted.
    fn propose(reg: &mut Regulator, log: &mut RegulatorLog, lane: ProposerKey, len: u32) {
        let fields = ProposalFields {
            kind: ProposalKind::Lookup,
            model: digest(1),
            prefix: digest(2),
            prefix_len: 8,
            policy: policy_digest(reg.policy()),
            made_at_step: 5,
            expires_after_steps: 0,
        };
        let p = Proposal::new(fields, (0..len).collect()).unwrap();
        let at = ProposalBinding {
            model: digest(1),
            prefix: digest(2),
            prefix_len: 8,
            step: 5,
        };
        let done = reg
            .propose(SEQ, lane, p.header(proposal_digest(&p)), at)
            .unwrap();
        assert_eq!(done.verdict, ProposalVerdict::Admitted);
        log.append(done.receipt).unwrap();
    }

    fn refusal(log: &RegulatorLog) -> String {
        LaneTables::rebuild(log, &InputLog::new())
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn a_rebuild_refuses_every_log_the_live_lane_cannot_write_by_name() {
        // A second admitted proposal before the first was verified.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        propose(&mut reg, &mut log, lane, 2);
        let e = refusal(&log);
        assert!(
            e.starts_with("drive.lane.rebuild:")
                && e.contains("admitted before the one before it was verified")
                && e.contains("receipt=2"),
            "{e}"
        );
        // A verify observed from a verifier, not the engine.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        let v = VerifierReceipt::new(digest(9), VerifierVerdict::Pass).unwrap();
        log.append(
            reg.observe(SEQ, lane, ObservationSource::VerifierReceipt(v))
                .unwrap(),
        )
        .unwrap();
        let e = refusal(&log);
        assert!(
            e.contains("observed from another source than the engine") && e.contains("seq=3"),
            "{e}"
        );
        // A verify of another count than the proposal's.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        log.append(reg.observe_engine(SEQ, lane, 3, 1, digest(9)).unwrap())
            .unwrap();
        let e = refusal(&log);
        assert!(
            e.contains("drafted another count than its proposal")
                && e.contains("proposed=2, drafted=3"),
            "{e}"
        );
        // A verify whose engine receipt no step result of the input log has.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        log.append(reg.observe_engine(SEQ, lane, 2, 1, digest(9)).unwrap())
            .unwrap();
        let e = refusal(&log);
        assert!(
            e.contains("has no step result with its engine receipt")
                && e.contains(&format!("engine_receipt={}", digest(9))),
            "{e}"
        );
        // A release, and the log's end, with a proposal never verified.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        let mut released = log.clone();
        released.append(reg.release(SEQ).unwrap()).unwrap();
        let e = refusal(&released);
        assert!(
            e.contains("released with an admitted proposal never verified") && e.contains("seq=3"),
            "{e}"
        );
        let e = refusal(&log);
        assert!(
            e.contains("the log ends with an admitted proposal never verified")
                && e.contains("seq=3"),
            "{e}"
        );
        // A skipped pass is not pending: the log rebuilds to empty tables.
        let (mut reg, mut log, lane) = admitted();
        propose(&mut reg, &mut log, lane, 2);
        log.append(
            reg.skip(
                SEQ,
                lane,
                om_regulator::ir::regulator::SkipReason::EngineError,
            )
            .unwrap(),
        )
        .unwrap();
        log.append(reg.release(SEQ).unwrap()).unwrap();
        assert_eq!(
            LaneTables::rebuild(&log, &InputLog::new()).unwrap(),
            LaneTables::default()
        );
    }
}

/// Planted faults at the recorder's two draft refusals (packet B1-LANE). The
/// reference engine answers a verify correctly, so each fault is planted in
/// its real report before the recorder reads it.
#[cfg(test)]
mod record_faults {
    use crate::map::{engine_plan, engine_plan_with_drafts, AdmittedDrafts};
    use crate::record::Recorder;
    use crate::test_common::{prompt, request, Fixture};
    use om_engine_ir::model::Dtype;
    use om_engine_sys::engine::{Engine, PageId, PoolConfig, StepReport};
    use om_sched::abi::{PageRef, PlanLimits, Sampling, SeqStep, StepPlan};
    use om_sched::determinism::Mode as DetMode;

    const PT: u32 = 4;
    const PAGES: u32 = 8;
    const VOCAB: u32 = 260;

    fn step(
        seq_id: u64,
        tokens: Vec<u32>,
        context: u32,
        pages: &[PageId],
        drafts: Vec<u32>,
    ) -> SeqStep {
        let rows = context + tokens.len() as u32 + drafts.len() as u32;
        SeqStep {
            seq_id,
            tokens,
            context_len: context,
            pages: pages[..rows.div_ceil(PT) as usize]
                .iter()
                .map(|p| PageRef {
                    index: p.index,
                    generation: p.generation,
                })
                .collect(),
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts,
            emit_logits: false,
            embed_spans: Vec::new(),
        }
    }

    fn plan(plan_id: u64, seqs: Vec<SeqStep>) -> StepPlan {
        let limits = PlanLimits {
            page_tokens: PT,
            page_count: PAGES,
            snapshot_count: 0,
            vocab_size: VOCAB,
            has_recurrent: false,
        };
        StepPlan::build(plan_id, DetMode::Deterministic, seqs, &limits).unwrap()
    }

    #[test]
    fn what_the_mlx_executor_does_not_verify_is_refused_by_name() {
        use crate::config::{lane_regulator_policy, unit_weights, DriveConfig};
        use crate::pipeline::{build_engine, Pipeline};
        use crate::policy::RegSide;
        use om_engine_ir::substrate::Backend;
        use om_regulator::ir::regulator::Mode;
        let f = Fixture::new(false);
        let cfg = |mode| DriveConfig {
            sched: crate::test_common::sched_config(&f, crate::test_common::Shape::small()),
            regulator: lane_regulator_policy(mode, 6, unit_weights().unwrap()).unwrap(),
            ms_per_tick: 1,
            pipeline_depth: 1,
            length_history: crate::LengthHistory::Withheld,
            sched_policy: crate::SchedPolicy::FcfsLazyLru,
            step_cost: crate::StepCost::Reported,
            width_seeds: None,
            activation: None,
        };
        let spec = crate::EngineSpec {
            model: f.spec.model.clone(),
            kv_dtype: Dtype::F32,
            executor: crate::Executor::Reference,
            kernels: None,
            draft: None,
        };
        let lane = |prices: Option<&[(u8, u32)]>| {
            let price = |&(length, hundredths): &(u8, u32)| om_regulator::ir::chance::Price {
                length,
                hundredths,
            };
            let counted = |p: &[(u8, u32)]| super::CountedLane {
                prices: p.iter().map(price).collect(),
                after: 0,
            };
            super::DraftLane {
                length: super::DraftLength::MatchLength,
                source: prices.map_or(crate::DraftSource::Session, |p| {
                    crate::DraftSource::Counted(counted(p))
                }),
                efe_beta: None,
            }
        };
        let open = |mode, backend, lane| {
            let cfg = cfg(mode);
            let engine = build_engine(&cfg, &spec, &f.identity).unwrap();
            let reg = RegSide::live(cfg.regulator);
            Pipeline::open(
                &cfg,
                engine,
                f.identity.clone(),
                reg,
                backend,
                None,
                Some(lane),
            )
            .map(|_| ())
        };
        let (session, passes) = (lane(None), lane(Some(&[(3, 180), (1, 127)])));
        for backend in [Backend::Reference, Backend::Mlx] {
            open(Mode::Shadow, backend, session.clone()).unwrap();
            open(Mode::Shadow, backend, passes.clone()).unwrap();
        }
        // A pass of three rows, which no parity run covers.
        let odd = lane(Some(&[(2, 160)]));
        open(Mode::Shadow, Backend::Reference, odd.clone()).unwrap();
        let e = open(Mode::Shadow, Backend::Mlx, odd)
            .unwrap_err()
            .to_string();
        assert!(e.contains("length=2, verified=[15, 7, 3, 1]"), "{e}");
        // An acting regulator has no lossless set of lengths there, and none
        // of its own for the counted lane anywhere.
        open(Mode::Acting, Backend::Reference, session.clone()).unwrap();
        for (backend, lane) in [
            (Backend::Mlx, session),
            (Backend::Mlx, passes.clone()),
            (Backend::Reference, passes),
        ] {
            let e = open(Mode::Acting, backend, lane).unwrap_err().to_string();
            assert!(e.starts_with("drive.lane: an acting regulator"), "{e}");
        }
    }

    #[test]
    fn the_recorder_refuses_an_engine_answer_that_is_not_the_verify_of_the_plans_drafts() {
        let f = Fixture::new(false);
        let fresh = || {
            let mut e = Engine::reference(
                &f.spec.model,
                Dtype::F32,
                f.identity.record().parts().weights.0,
                PoolConfig {
                    page_tokens: PT,
                    page_count: PAGES,
                    snapshot_count: 0,
                    max_in_flight: 1,
                },
            )
            .unwrap();
            let pages = e.alloc_pages(PAGES).unwrap();
            (e, pages)
        };
        let (mut engine, pages) = fresh();
        let mut rec = Recorder::new(f.identity.clone(), PT, 1, None).unwrap();
        let p = prompt(4, 6);
        rec.submitted(&request(1, p.clone(), 8));
        rec.admitted(1, 0).unwrap();

        // The prompt, recorded as before: one token.
        let prefill = plan(1, vec![step(1, p.clone(), 0, &pages, Vec::new())]);
        let pre = rec.before(&mut engine, &prefill).unwrap();
        let report = engine
            .run_drafted(&engine_plan(&prefill).unwrap(), &[])
            .unwrap();
        let produced = rec
            .record(&mut engine, &prefill, &report, pre, &Default::default())
            .unwrap();
        assert_eq!(produced.len(), 1);
        let y0 = produced[0].1;

        // The solo run's next two tokens, from a second engine: as drafts
        // both are accepted, and their rows (positions 7 and 8) reach a page
        // (positions 8 to 11) the query row (position 6) does not.
        let (mut solo, solo_pages) = fresh();
        let mut ys = vec![];
        let mut last = y0;
        for (n, ctx) in [(0u64, 0u32), (1, 6), (2, 7)] {
            let toks = if n == 0 { p.clone() } else { vec![last] };
            let sp = plan(10 + n, vec![step(1, toks, ctx, &solo_pages, Vec::new())]);
            last = solo
                .run_drafted(&engine_plan(&sp).unwrap(), &[])
                .unwrap()
                .seqs[0]
                .tokens[0];
            ys.push(last);
        }
        assert_eq!(ys[0], y0);
        let drafts = vec![ys[1], ys[2]];
        let verify = plan(2, vec![step(1, vec![y0], 6, &pages, drafts.clone())]);
        let (eplan, d) = engine_plan_with_drafts(
            &verify,
            Some(AdmittedDrafts {
                seq_id: 1,
                tokens: &drafts,
            }),
        )
        .unwrap();
        let report = engine.run_drafted(&eplan, &d).unwrap();
        let real = report.seqs[0].clone();
        assert_eq!(real.accepted_drafts, 2);
        assert_eq!(real.tokens.len(), real.accepted_drafts as usize + 1);

        let planted = |edit: &dyn Fn(&mut StepReport)| {
            let mut r = report.clone();
            edit(&mut r);
            r
        };
        // Tokens and accepted drafts that do not agree.
        let r = planted(&|r| r.seqs[0].accepted_drafts += 1);
        let pre = rec.before(&mut engine, &verify).unwrap();
        let e = rec
            .record(&mut engine, &verify, &r, pre, &Default::default())
            .unwrap_err()
            .to_string();
        assert!(
            e.starts_with("drive.record:")
                && e.contains("the engine returned other than one token for a sequence")
                && e.contains(&format!(
                    "tokens={}, accepted_drafts={}",
                    real.tokens.len(),
                    real.accepted_drafts + 1
                )),
            "{e}"
        );
        // An accepted token that is not the plan's draft.
        let r = planted(&|r| {
            r.seqs[0].accepted_drafts = 1;
            r.seqs[0].tokens = vec![drafts[0] + 1, drafts[1]];
        });
        let pre = rec.before(&mut engine, &verify).unwrap();
        let e = rec
            .record(&mut engine, &verify, &r, pre, &Default::default())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the engine's accepted drafts are not the plan's drafts")
                && e.contains("accepted_drafts=1, drafts=2"),
            "{e}"
        );
        // The real answer records: the query's token and each accepted draft.
        let pre = rec.before(&mut engine, &verify).unwrap();
        let produced = rec
            .record(&mut engine, &verify, &report, pre, &Default::default())
            .unwrap();
        assert_eq!(
            produced.iter().map(|p| p.1).collect::<Vec<_>>(),
            real.tokens
        );
        // The receipt's appended pages are the ones the kept rows landed in:
        // the query row's page and the page only the accepted rows reach.
        let log = rec.log().unwrap();
        let Some(om_core::Entry::Step(last)) = log.entries().last() else {
            panic!("the last entry is not the verify step's receipt");
        };
        let appended: Vec<u64> = last.body().pages_appended.iter().map(|r| r.id).collect();
        assert_eq!(appended, vec![pages[1].packed(), pages[2].packed()]);
        assert_eq!(last.body().input_tokens, vec![y0, ys[1], ys[2]]);
    }
}

/// A planted disagreement at `Pipeline::open`'s cross-check (packet
/// F3-CAPTURE; review N1). The lane is on, so the scheduler's policy drafts;
/// the depth served is decided as if it were not, or on another reason. The
/// open refuses by name instead of running with a depth the scheduler did not
/// decide.
#[cfg(test)]
mod open_faults {
    use crate::config::{lane_regulator_policy, unit_weights, DriveConfig};
    use crate::pipeline::{build_engine, served_depth, ForwardEnv, Pipeline, ServedDepth};
    use crate::policy::RegSide;
    use crate::test_common::{sched_config, Fixture, Shape};
    use om_engine_ir::model::Dtype;
    use om_engine_ir::substrate::Backend;
    use om_regulator::ir::regulator::Mode;
    use om_sched::NoAhead;

    #[test]
    fn a_depth_served_on_another_reason_than_the_schedulers_is_refused_by_name() {
        let f = Fixture::new(false);
        let cfg = DriveConfig {
            sched: sched_config(&f, Shape::small()),
            // Two regulator entries per running sequence: the pooled key's and
            // the lane's.
            regulator: lane_regulator_policy(Mode::Shadow, 6, unit_weights().unwrap()).unwrap(),
            ms_per_tick: 1,
            pipeline_depth: 2,
            length_history: crate::LengthHistory::Withheld,
            sched_policy: crate::SchedPolicy::FcfsLazyLru,
            step_cost: crate::StepCost::Reported,
            width_seeds: None,
            activation: None,
        };
        let lane = super::DraftLane {
            length: super::DraftLength::MatchLength,
            source: super::DraftSource::Session,
            efe_beta: None,
        };
        let spec = crate::EngineSpec {
            model: f.spec.model.clone(),
            kv_dtype: Dtype::F32,
            executor: crate::Executor::Reference,
            kernels: None,
            draft: Some(lane.clone()),
        };
        let env = ForwardEnv::shipped().unwrap();
        let open = |served| {
            let engine = build_engine(&cfg, &spec, &f.identity).unwrap();
            Pipeline::open_served(
                &cfg,
                engine,
                f.identity.clone(),
                RegSide::live(cfg.regulator),
                Backend::Reference,
                &env,
                None,
                Some(lane.clone()),
                served,
            )
        };
        // What `open_with` decides: the lane's reason, one step in flight.
        let honest = served_depth(&cfg, true).unwrap();
        assert_eq!(
            honest,
            ServedDepth {
                asked: 2,
                depth: 1,
                no_ahead: Some(NoAhead::DraftLane)
            }
        );
        assert!(open(honest).is_ok());
        // Planted: decided as if the lane were off (two steps, no reason), and
        // on another reason than the lane's.
        let off = served_depth(&cfg, false).unwrap();
        assert_eq!(off.no_ahead, None);
        let other = ServedDepth {
            no_ahead: Some(NoAhead::RecurrentLayers),
            ..honest
        };
        for (planted, said) in [
            (off, "served=None, scheduler=Some(DraftLane)"),
            (
                other,
                "served=Some(RecurrentLayers), scheduler=Some(DraftLane)",
            ),
        ] {
            let Err(e) = open(planted) else {
                panic!("a depth served on another reason was opened: {planted:?}");
            };
            let e = e.to_string();
            assert!(
                e.starts_with(
                    "drive.open: the depth served was decided on another reason than the scheduler's"
                ) && e.contains(said),
                "{e}"
            );
        }
    }
}
