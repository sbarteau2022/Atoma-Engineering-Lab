//! The work graph of a run (packet CTX-2, R22 card sections 13a and 13b):
//! pure functions over the verified chain and the store, beside
//! [`super::sitrep`], whose facts they read.
//!
//! This is a work graph over the run's own record plus file identity. It is
//! **not** a parsed code graph: no link says one function calls another or
//! one module imports another. Parsed code links are a later packet. The
//! graph is run-local: there is no cross-run graph. It borrows nothing from
//! `om-dag`; an `om-dag` identity would only ever be an observed "cached at"
//! link the server reports, never computed here, and no such link exists
//! yet (the server reports no `om-dag` ids).
//!
//! # Nodes
//!
//! Each node names the chain entry that proves it ([`At`]): the goal (the
//! `Open` entry), each research and hypothesis record, each attempt at the
//! gate, each gate table row, each call, each file version read (a
//! [`file_key`](super::workspace::file_key)), each memory entry the run
//! committed, recalled or committed at a reset, and each reset.
//!
//! # Proven links
//!
//! A link is drawn only when the record proves it, and carries the entries
//! that prove it:
//!
//! - `attempt -answers-> attempt`: the attempt's `answers` field.
//! - `attempt -judged_by-> gate`: the gate row of the same finish call.
//! - `attempt -made_of-> call`: the calls its approach digest is made of
//!   (since the attempt before it, not refused, gated or a finish).
//! - `call -read-> file`: a file read and the key of what it read.
//! - `hypothesis -after-> research`: the newest research record held when
//!   the hypothesis was kept (the phase rule).
//! - `memory -from-> research`: the research records a commit carried.
//! - `memory -recalled_by-> call`: a recall whose answer holds the entry.
//! - `reset -dropped-> call`: the calls whose turns a reset dropped.
//! - `file -same_path-> file`: a newer version of a path to the version
//!   read before it.
//! - `call -for_turn-> user turn` (packet HAR-TURN, only under a turn
//!   policy): the user turn the model was answering when it made the call,
//!   the newest `UserTurn` entry before the call's model turn. A user turn
//!   is a node (`user:<n>`), proven by its entry.
//!
//! **Claimed links** are kept apart and are never walked: a hypothesis or
//! an attempt whose text mentions a path the run read `mentions` the
//! version of that path read before it. The text is the model's claim; the
//! record proves only that the words are there.
//!
//! # The walk
//!
//! Exact, unweighted and over proven links only: breadth first, outgoing
//! links, in the canonical order of nodes (the derived order of [`Node`])
//! and of links (from, type, to). It claims nothing about retrieval
//! quality.
//!
//! # Symbol pins (packet CODE-PIN)
//!
//! Under a plan whose resets pin symbols ([`GraphPolicy::symbol_pins`]),
//! [`at_reset`] hands in each reached file version by the symbols the
//! chain's `SymbolRead` records prove were read in that version, read from
//! the call records themselves (the facts carry no symbol digests), or
//! whole with the case named; the rule is `symbol_rule`'s. The whole
//! file is the floor: no case pins less than what was read.
//!
//! Provenance: written in this repository (packet CTX-2, 2026-12-19, on the
//! R22 card sections 13a and 13b; symbol pins packet CODE-PIN,
//! 2026-12-21). No code from other repositories.

use super::log::LoopLog;
use super::sitrep::{self, At, CallOutcome, OpenItem, SitrepFacts};
use super::workspace;
use crate::digest::sha256;
use crate::ir::harness::{put_bytes, Digest32};
use crate::ir::harness_loop::{
    CallRefusal, CodeFault, Disposition, EntryKind, FilePin, GraphPolicy, LoopPlan, MemoryAnswer,
    ModelReply, PinRule, ResetMemory, SliceRole, SymbolPin, ToolTarget, WholeWhy,
    MAX_SLICE_SYMBOLS, REPORT_BYTES_PER_TOKEN,
};
use crate::store::DeliverableStore;
use om_ir::digest::{hex, unhex};
use om_ir::OmError;

/// The graph encoding's magic and version.
pub const GRAPH_MAGIC: &[u8] = b"om-work-graph";
pub const GRAPH_VERSION: u16 = 1;
/// The graph encoding's version under a slice (packet CTX-3): version 1
/// with a role byte after each file node's facts. A graph without a slice
/// keeps its version 1 bytes.
pub const GRAPH_VERSION_SLICED: u16 = 2;
/// The neighbourhood encoding's magic and version.
pub const NEIGHBOURHOOD_MAGIC: &[u8] = b"om-neighbourhood";
pub const NEIGHBOURHOOD_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.graph: {what} ({detail})"))
}

/// A node of the work graph. The derived order is the canonical order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Node {
    Goal,
    /// From 1, in record order.
    Research(u32),
    Hypothesis(u32),
    Attempt(u32),
    /// A gate table row, by its attempt number (from 1).
    GateRow(u32),
    Call {
        turn: u32,
        index: u32,
    },
    /// One version of one file, by its key.
    File(Digest32),
    /// A memory entry, by its 16-byte id.
    MemoryEntry([u8; 16]),
    Reset(u32),
    /// A user turn of the session, from 1 (packet HAR-TURN; only under a
    /// turn policy).
    UserTurn(u32),
}

impl Node {
    /// The reference the report prints and a graph walk names.
    pub fn reference(&self) -> String {
        match self {
            Node::Goal => "goal".to_string(),
            Node::Research(n) => format!("research:{n}"),
            Node::Hypothesis(n) => format!("hypothesis:{n}"),
            Node::Attempt(n) => format!("attempt:{n}"),
            Node::GateRow(n) => format!("gate:{n}"),
            Node::Call { turn, index } => format!("call:{turn}.{index}"),
            Node::File(k) => format!("file:{k}"),
            Node::MemoryEntry(id) => format!("memory:{}", hex(id)),
            Node::Reset(n) => format!("reset:{n}"),
            Node::UserTurn(n) => format!("user:{n}"),
        }
    }

    /// Reads a reference exactly as [`Node::reference`] prints it: decimal
    /// numbers with no sign or leading zero, lowercase hex.
    pub fn parse(text: &[u8]) -> Option<Node> {
        let text = std::str::from_utf8(text).ok()?;
        if text == "goal" {
            return Some(Node::Goal);
        }
        let (kind, rest) = text.split_once(':')?;
        let number = |t: &str| -> Option<u32> {
            if t.is_empty()
                || !t.bytes().all(|c| c.is_ascii_digit())
                || (t.len() > 1 && t.starts_with('0'))
            {
                return None;
            }
            t.parse::<u32>().ok()
        };
        let positive = |t: &str| number(t).filter(|n| *n > 0);
        Some(match kind {
            "research" => Node::Research(positive(rest)?),
            "hypothesis" => Node::Hypothesis(positive(rest)?),
            "attempt" => Node::Attempt(positive(rest)?),
            "gate" => Node::GateRow(positive(rest)?),
            "reset" => Node::Reset(positive(rest)?),
            "user" => Node::UserTurn(positive(rest)?),
            "call" => {
                let (t, i) = rest.split_once('.')?;
                Node::Call {
                    turn: positive(t)?,
                    index: number(i)?,
                }
            }
            "file" => Node::File(Digest32(unhex::<32>(rest)?)),
            "memory" => Node::MemoryEntry(unhex::<16>(rest)?),
            _ => return None,
        })
    }

    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Node::Goal => out.push(0x01),
            Node::Research(n) => {
                out.push(0x02);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Node::Hypothesis(n) => {
                out.push(0x03);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Node::Attempt(n) => {
                out.push(0x04);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Node::GateRow(n) => {
                out.push(0x05);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Node::Call { turn, index } => {
                out.push(0x06);
                out.extend_from_slice(&turn.to_le_bytes());
                out.extend_from_slice(&index.to_le_bytes());
            }
            Node::File(k) => {
                out.push(0x07);
                out.extend_from_slice(&k.0);
            }
            Node::MemoryEntry(id) => {
                out.push(0x08);
                out.extend_from_slice(id);
            }
            Node::Reset(n) => {
                out.push(0x09);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Node::UserTurn(n) => {
                out.push(0x0a);
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
    }
}

/// The types of proven link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinkKind {
    Answers,
    JudgedBy,
    MadeOf,
    Read,
    After,
    From,
    RecalledBy,
    Dropped,
    SamePath,
    /// Packet HAR-TURN: `call -for_turn-> user turn`, the user turn the
    /// model was answering when it made the call.
    ForTurn,
}

impl LinkKind {
    pub const ALL: [LinkKind; 10] = [
        LinkKind::Answers,
        LinkKind::JudgedBy,
        LinkKind::MadeOf,
        LinkKind::Read,
        LinkKind::After,
        LinkKind::From,
        LinkKind::RecalledBy,
        LinkKind::Dropped,
        LinkKind::SamePath,
        LinkKind::ForTurn,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            LinkKind::Answers => "answers",
            LinkKind::JudgedBy => "judged_by",
            LinkKind::MadeOf => "made_of",
            LinkKind::Read => "read",
            LinkKind::After => "after",
            LinkKind::From => "from",
            LinkKind::RecalledBy => "recalled_by",
            LinkKind::Dropped => "dropped",
            LinkKind::SamePath => "same_path",
            LinkKind::ForTurn => "for_turn",
        }
    }

    pub fn parse(text: &[u8]) -> Option<LinkKind> {
        LinkKind::ALL
            .into_iter()
            .find(|k| k.name().as_bytes() == text)
    }

    fn tag(&self) -> u8 {
        match self {
            LinkKind::Answers => 0x01,
            LinkKind::JudgedBy => 0x02,
            LinkKind::MadeOf => 0x03,
            LinkKind::Read => 0x04,
            LinkKind::After => 0x05,
            LinkKind::From => 0x06,
            LinkKind::RecalledBy => 0x07,
            LinkKind::Dropped => 0x08,
            LinkKind::SamePath => 0x09,
            LinkKind::ForTurn => 0x0a,
        }
    }
}

/// What the record says of a file version (packet CTX-2, PR-MEM-2's
/// ground-truth rule: what the harness handed in and what the agent asked
/// for are kept apart).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileFacts {
    pub path: Vec<u8>,
    pub content: Digest32,
    /// The calls that read this version before it was first handed in.
    pub read_at: Vec<(u32, u32)>,
    /// The resets that handed it in.
    pub handed_in_at: Vec<u32>,
    /// The calls that read it again after it was first handed in.
    pub asked_at: Vec<(u32, u32)>,
    /// Packet CTX-3: under a slice, what the file is to the slice; `None`
    /// when the run has no slice. A file outside the slice is never a node.
    pub role: Option<SliceRole>,
}

/// One node and the entry that proves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeFact {
    pub node: Node,
    pub at: At,
    /// For a file node.
    pub file: Option<FileFacts>,
}

/// One proven link and the entries that prove it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub from: Node,
    pub kind: LinkKind,
    pub to: Node,
    pub proof: Vec<At>,
}

/// One claimed link: never walked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub from: Node,
    /// Always `mentions`.
    pub kind: &'static str,
    pub to: Node,
    /// The entry that holds the claiming text.
    pub at: At,
}

/// The work graph of a chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkGraph {
    /// How many chain entries it was built from, and the head of those.
    pub entries: u64,
    pub head: Digest32,
    /// The plan's declared commit (empty when the plan names no workspace).
    pub commit: Vec<u8>,
    /// Packet CTX-3: the run has a slice (every file node has a role).
    pub sliced: bool,
    /// In canonical order.
    pub nodes: Vec<NodeFact>,
    /// In canonical order (from, type, to).
    pub links: Vec<Link>,
    pub claimed: Vec<Claim>,
}

fn put_at(out: &mut Vec<u8>, at: &At) {
    out.extend_from_slice(&at.seq.to_le_bytes());
    out.extend_from_slice(&at.receipt.0);
}

impl WorkGraph {
    /// The canonical encoding:
    ///
    /// ```text
    /// graph = "om-work-graph" version:u16 (=1, =2 under a slice) entries:u64
    ///   head:digest commit:bytes node_count:u32 node* link_count:u32 link*
    ///   claim_count:u32 claim*
    /// node  = ref at (0x01 | 0x02 path:bytes content:digest
    ///   read_count:u32 (turn:u32 call:u32)* asked_count:u32 (turn:u32 call:u32)*
    ///   handed_count:u32 reset:u32* role)
    /// role  = (version 2 only) 0x01 interior | 0x02 boundary
    /// link  = from:ref type:u8 to:ref proof_count:u32 at*
    /// claim = from:ref to:ref at
    /// ref   = 0x01 goal | 0x02 research:u32 | 0x03 hypothesis:u32
    ///       | 0x04 attempt:u32 | 0x05 gate:u32 | 0x06 turn:u32 call:u32
    ///       | 0x07 file:digest | 0x08 memory:16 | 0x09 reset:u32
    ///       | 0x0a user_turn:u32 (packet HAR-TURN)
    /// at    = seq:u64 receipt:digest
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GRAPH_MAGIC);
        let version = if self.sliced {
            GRAPH_VERSION_SLICED
        } else {
            GRAPH_VERSION
        };
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&self.entries.to_le_bytes());
        out.extend_from_slice(&self.head.0);
        put_bytes(&mut out, &self.commit);
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for n in &self.nodes {
            n.node.put(&mut out);
            put_at(&mut out, &n.at);
            match &n.file {
                None => out.push(0x01),
                Some(f) => {
                    out.push(0x02);
                    put_bytes(&mut out, &f.path);
                    out.extend_from_slice(&f.content.0);
                    for list in [&f.read_at, &f.asked_at] {
                        out.extend_from_slice(&(list.len() as u32).to_le_bytes());
                        for (t, c) in list {
                            out.extend_from_slice(&t.to_le_bytes());
                            out.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    out.extend_from_slice(&(f.handed_in_at.len() as u32).to_le_bytes());
                    for r in &f.handed_in_at {
                        out.extend_from_slice(&r.to_le_bytes());
                    }
                    match (self.sliced, f.role) {
                        (true, Some(SliceRole::Interior)) => out.push(0x01),
                        (true, Some(SliceRole::Boundary)) => out.push(0x02),
                        // Unsliced, or a role the build never leaves out.
                        (false, None | Some(SliceRole::Interior | SliceRole::Boundary))
                        | (true, None) => {}
                    }
                }
            }
        }
        out.extend_from_slice(&(self.links.len() as u32).to_le_bytes());
        for l in &self.links {
            l.from.put(&mut out);
            out.push(l.kind.tag());
            l.to.put(&mut out);
            out.extend_from_slice(&(l.proof.len() as u32).to_le_bytes());
            for at in &l.proof {
                put_at(&mut out, at);
            }
        }
        out.extend_from_slice(&(self.claimed.len() as u32).to_le_bytes());
        for c in &self.claimed {
            c.from.put(&mut out);
            c.to.put(&mut out);
            put_at(&mut out, &c.at);
        }
        out
    }

    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }

    /// The node as the report and a walk print it: its reference, and
    /// under a slice a file's role after it (`file:<hex> [interior]`).
    pub fn shown(&self, node: &Node) -> String {
        match self
            .node(node)
            .and_then(|n| n.file.as_ref())
            .and_then(|f| f.role)
        {
            Some(role) => format!("{} [{}]", node.reference(), role.name()),
            None => node.reference(),
        }
    }

    pub fn node(&self, node: &Node) -> Option<&NodeFact> {
        self.nodes
            .binary_search_by(|n| n.node.cmp(node))
            .ok()
            .map(|i| &self.nodes[i])
    }

    /// The proven links out of `node` of type `kind`, in canonical order.
    pub fn out_links(&self, node: &Node, kind: Option<LinkKind>) -> impl Iterator<Item = &Link> {
        let node = *node;
        self.links
            .iter()
            .filter(move |l| l.from == node && kind.is_none_or(|k| l.kind == k))
    }

    /// The proven links into `node` of type `kind`, in canonical order.
    pub fn in_links(&self, node: &Node, kind: LinkKind) -> impl Iterator<Item = &Link> {
        let node = *node;
        self.links
            .iter()
            .filter(move |l| l.to == node && l.kind == kind)
    }
}

/// The work graph of `log` (all its entries) under `plan`.
pub fn build<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<WorkGraph, OmError> {
    let facts = sitrep::facts_for_reset(log, plan, store)?;
    build_from(&facts, log, plan, store)
}

fn call_key(turn: u32, index: u32) -> (u32, u32) {
    (turn, index)
}

/// The work graph from facts already read from `log`.
pub fn build_from<S: DeliverableStore + ?Sized>(
    facts: &SitrepFacts,
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<WorkGraph, OmError> {
    if facts.head != log.head() || facts.entries != log.len() as u64 {
        return Err(refuse(
            "the facts are not the facts of this chain",
            format!(
                "facts_entries={}, chain_entries={}",
                facts.entries,
                log.len()
            ),
        ));
    }
    let slice = plan.parts().policy.slice.clone();
    let commit = plan
        .parts()
        .policy
        .workspace
        .as_ref()
        .map(|w| w.commit.clone())
        .unwrap_or_default();
    let mut nodes: Vec<NodeFact> = Vec::new();
    let mut links: Vec<Link> = Vec::new();
    let mut claimed: Vec<Claim> = Vec::new();
    let plain = |node: Node, at: At| NodeFact {
        node,
        at,
        file: None,
    };

    nodes.push(plain(Node::Goal, facts.goal.at));
    for r in &facts.phases.research {
        nodes.push(plain(Node::Research(r.number), r.at));
    }
    for h in &facts.phases.hypotheses {
        nodes.push(plain(Node::Hypothesis(h.number), h.at));
        // The newest research record held when it was kept.
        if let Some(r) = facts
            .phases
            .research
            .iter()
            .filter(|r| call_key(r.turn, r.call) < call_key(h.turn, h.call))
            .max_by_key(|r| r.number)
        {
            links.push(Link {
                from: Node::Hypothesis(h.number),
                kind: LinkKind::After,
                to: Node::Research(r.number),
                proof: vec![h.at, r.at],
            });
        }
    }
    for g in &facts.gates.rows {
        nodes.push(plain(Node::GateRow(g.attempt), g.at));
    }
    for c in &facts.calls {
        nodes.push(plain(
            Node::Call {
                turn: c.turn,
                index: c.index,
            },
            c.at,
        ));
    }
    let mut previous: Option<(u32, u32)> = None;
    for a in &facts.attempts {
        let me = Node::Attempt(a.number);
        nodes.push(plain(me, a.at));
        if a.answers > 0 {
            let Some(earlier) = facts.attempts.iter().find(|e| e.number == a.answers) else {
                return Err(refuse(
                    "an attempt answers an attempt the facts do not hold",
                    format!("attempt={}, answers={}", a.number, a.answers),
                ));
            };
            links.push(Link {
                from: me,
                kind: LinkKind::Answers,
                to: Node::Attempt(earlier.number),
                proof: vec![a.at, earlier.at],
            });
        }
        if let Some(row) = a.gate_row {
            let Some(g) = facts.gates.rows.iter().find(|g| g.attempt == row) else {
                return Err(refuse(
                    "an attempt names a gate row the facts do not hold",
                    format!("attempt={}, gate_row={row}", a.number),
                ));
            };
            links.push(Link {
                from: me,
                kind: LinkKind::JudgedBy,
                to: Node::GateRow(row),
                proof: vec![a.at, g.at],
            });
        }
        // Its approach: the calls since the attempt before it that the loop
        // did not refuse or gate, and no finish.
        let here = call_key(a.turn, a.call);
        for c in &facts.calls {
            let k = call_key(c.turn, c.index);
            let after = previous.is_none_or(|p| k > p);
            let counted = match &c.outcome {
                CallOutcome::Refused(_)
                | CallOutcome::Gated(_)
                | CallOutcome::Finished { .. }
                | CallOutcome::FinishRefused { .. } => false,
                CallOutcome::Ran { .. }
                | CallOutcome::ExecutorFailed
                | CallOutcome::Recalled { .. }
                | CallOutcome::Noted { .. }
                | CallOutcome::Memory { .. }
                | CallOutcome::MemoryFailed { .. }
                | CallOutcome::LibraryQueried { .. }
                | CallOutcome::LibraryFailed { .. }
                | CallOutcome::Restated { .. }
                | CallOutcome::ReportRecalled { .. }
                | CallOutcome::FileRead { .. }
                | CallOutcome::GraphWalked { .. }
                | CallOutcome::SymbolRead { .. }
                | CallOutcome::SeamWalked { .. }
                | CallOutcome::Proposed { .. }
                | CallOutcome::Yielded { .. } => true,
            };
            if after && k < here && counted {
                links.push(Link {
                    from: me,
                    kind: LinkKind::MadeOf,
                    to: Node::Call {
                        turn: c.turn,
                        index: c.index,
                    },
                    proof: vec![a.at, c.at],
                });
            }
        }
        previous = Some(here);
    }

    // Files, in read order.
    let handed: Vec<(u32, u64, Vec<Digest32>)> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Handed(h) => Some((h.reset, e.body().seq, h.handed.clone())),
            EntryKind::Open { .. }
            | EntryKind::Input { .. }
            | EntryKind::Intent { .. }
            | EntryKind::Turn(_)
            | EntryKind::Archive { .. }
            | EntryKind::Close { .. }
            | EntryKind::Attempt(_)
            | EntryKind::Served { .. }
            | EntryKind::Sealed { .. }
            | EntryKind::Governed { .. }
            | EntryKind::Reset(_)
            | EntryKind::UserTurn(_)
            | EntryKind::TextYield(_)
            | EntryKind::Redesign { .. }
            | EntryKind::Outbox { .. }
            | EntryKind::Inbox { .. } => None,
        })
        .collect();
    let mut files: Vec<NodeFact> = Vec::new();
    // Per path, the newest key read so far and the call that first read it.
    let mut newest: Vec<(Vec<u8>, Digest32, At)> = Vec::new();
    for c in &facts.calls {
        let CallOutcome::FileRead {
            path, key, content, ..
        } = &c.outcome
        else {
            continue;
        };
        let call = Node::Call {
            turn: c.turn,
            index: c.index,
        };
        links.push(Link {
            from: call,
            kind: LinkKind::Read,
            to: Node::File(*key),
            proof: vec![c.at],
        });
        let first_handed = handed
            .iter()
            .filter(|(_, _, keys)| keys.contains(key))
            .map(|(_, seq, _)| *seq)
            .min();
        let asked = first_handed.is_some_and(|s| s < c.at.seq);
        match files.iter_mut().find(|f| f.node == Node::File(*key)) {
            Some(f) => {
                let ff = f
                    .file
                    .as_mut()
                    .ok_or_else(|| refuse("a file node has no file facts", "internal"))?;
                if asked {
                    ff.asked_at.push((c.turn, c.index));
                } else {
                    ff.read_at.push((c.turn, c.index));
                }
            }
            None => {
                let role = match &slice {
                    None => None,
                    Some(sl) => Some(sl.role_of(path).ok_or_else(|| {
                        refuse(
                            "a file outside the run's slice was read",
                            format!("key={key}"),
                        )
                    })?),
                };
                files.push(NodeFact {
                    node: Node::File(*key),
                    at: c.at,
                    file: Some(FileFacts {
                        role,
                        path: path.clone(),
                        content: *content,
                        read_at: if asked {
                            Vec::new()
                        } else {
                            vec![(c.turn, c.index)]
                        },
                        handed_in_at: Vec::new(),
                        asked_at: if asked {
                            vec![(c.turn, c.index)]
                        } else {
                            Vec::new()
                        },
                    }),
                });
                match newest.iter_mut().find(|(p, _, _)| p == path) {
                    Some(slot) => {
                        links.push(Link {
                            from: Node::File(*key),
                            kind: LinkKind::SamePath,
                            to: Node::File(slot.1),
                            proof: vec![c.at, slot.2],
                        });
                        *slot = (path.clone(), *key, c.at);
                    }
                    None => newest.push((path.clone(), *key, c.at)),
                }
            }
        }
    }
    for (reset, _, keys) in &handed {
        for k in keys {
            let Some(f) = files.iter_mut().find(|f| f.node == Node::File(*k)) else {
                return Err(refuse(
                    "a reset handed in a file no call of the run read",
                    format!("reset={reset}, key={k}"),
                ));
            };
            if let Some(ff) = f.file.as_mut() {
                ff.handed_in_at.push(*reset);
            }
        }
    }
    nodes.extend(files);

    // Memory entries.
    let mut memory_nodes: Vec<NodeFact> = Vec::new();
    let mut add_memory = |id: [u8; 16], at: At| {
        if !memory_nodes.iter().any(|m| m.node == Node::MemoryEntry(id)) {
            memory_nodes.push(plain(Node::MemoryEntry(id), at));
        }
    };
    for m in &facts.memory {
        let Some((_, answer)) = &m.answer else {
            continue;
        };
        match answer {
            MemoryAnswer::Committed { entry, .. } => {
                add_memory(*entry, m.at);
                for r in facts
                    .phases
                    .research
                    .iter()
                    .filter(|r| call_key(r.turn, r.call) < call_key(m.turn, m.call))
                {
                    links.push(Link {
                        from: Node::MemoryEntry(*entry),
                        kind: LinkKind::From,
                        to: Node::Research(r.number),
                        proof: vec![m.at, r.at],
                    });
                }
            }
            MemoryAnswer::Recalled { hits, .. } => {
                for h in hits {
                    add_memory(h.entry, m.at);
                    links.push(Link {
                        from: Node::MemoryEntry(h.entry),
                        kind: LinkKind::RecalledBy,
                        to: Node::Call {
                            turn: m.turn,
                            index: m.call,
                        },
                        proof: vec![m.at],
                    });
                }
            }
        }
    }
    let mut previous_reset: Option<u64> = None;
    for r in &facts.resets {
        nodes.push(plain(Node::Reset(r.number), r.at));
        if let ResetMemory::Committed { answer, .. } = r.memory {
            let bytes = store.get(&answer)?.ok_or_else(|| {
                refuse(
                    "the store does not hold a reset's memory answer",
                    format!("reset={}", r.number),
                )
            })?;
            if let MemoryAnswer::Committed { entry, .. } = MemoryAnswer::decode(&bytes)? {
                add_memory(entry, r.at);
            }
        }
        for c in &facts.calls {
            if c.at.seq < r.at.seq && previous_reset.is_none_or(|p| c.at.seq > p) {
                links.push(Link {
                    from: Node::Reset(r.number),
                    kind: LinkKind::Dropped,
                    to: Node::Call {
                        turn: c.turn,
                        index: c.index,
                    },
                    proof: vec![r.at, c.at],
                });
            }
        }
        previous_reset = Some(r.at.seq);
    }
    nodes.extend(memory_nodes);

    // Packet HAR-TURN: each user turn is a node, and each call links to the
    // user turn the model was answering: the newest one received before the
    // call's model turn (a turn received by a yield of model turn t is
    // answered from turn t + 1 on).
    for u in &facts.user_turns {
        nodes.push(plain(Node::UserTurn(u.index), u.at));
    }
    for c in &facts.calls {
        if let Some(u) = facts
            .user_turns
            .iter()
            .filter(|u| u.after_turn < c.turn)
            .max_by_key(|u| u.index)
        {
            links.push(Link {
                from: Node::Call {
                    turn: c.turn,
                    index: c.index,
                },
                kind: LinkKind::ForTurn,
                to: Node::UserTurn(u.index),
                proof: vec![c.at, u.at],
            });
        }
    }

    // Claimed links: a hypothesis or an attempt that mentions a path read
    // before it. Never walked.
    let mentions = |text: &[u8], before: u64| -> Vec<Digest32> {
        let mut out: Vec<(Vec<u8>, Digest32)> = Vec::new();
        for c in &facts.calls {
            let CallOutcome::FileRead { path, key, .. } = &c.outcome else {
                continue;
            };
            if c.at.seq >= before || path.is_empty() || !contains(text, path) {
                continue;
            }
            match out.iter_mut().find(|(p, _)| p == path) {
                Some(slot) => slot.1 = *key,
                None => out.push((path.clone(), *key)),
            }
        }
        out.into_iter().map(|(_, k)| k).collect()
    };
    for h in &facts.phases.hypotheses {
        let text: Vec<u8> = h.fields.concat();
        for k in mentions(&text, h.at.seq) {
            claimed.push(Claim {
                from: Node::Hypothesis(h.number),
                kind: "mentions",
                to: Node::File(k),
                at: h.at,
            });
        }
    }
    for a in &facts.attempts {
        let text: Vec<u8> = [a.cause_text.as_slice(), a.changes_text.as_slice()].concat();
        for k in mentions(&text, a.at.seq) {
            claimed.push(Claim {
                from: Node::Attempt(a.number),
                kind: "mentions",
                to: Node::File(k),
                at: a.at,
            });
        }
    }

    nodes.sort_by_key(|n| n.node);
    if let Some(w) = nodes.windows(2).find(|w| w[0].node == w[1].node) {
        return Err(refuse("a node is named twice", w[0].node.reference()));
    }
    links.sort_by_key(|l| (l.from, l.kind, l.to));
    links.dedup_by(|a, b| (a.from, a.kind, a.to) == (b.from, b.kind, b.to));
    claimed.sort_by_key(|c| (c.from, c.to));
    for l in &links {
        for end in [&l.from, &l.to] {
            if nodes.binary_search_by(|n| n.node.cmp(end)).is_err() {
                return Err(refuse(
                    "a link names a node the graph does not hold",
                    format!(
                        "{} -{}-> {}",
                        l.from.reference(),
                        l.kind.name(),
                        l.to.reference()
                    ),
                ));
            }
        }
        if l.proof.is_empty() {
            return Err(refuse("a link has no proof", l.kind.name()));
        }
    }
    Ok(WorkGraph {
        entries: facts.entries,
        head: facts.head,
        commit,
        sliced: slice.is_some(),
        nodes,
        links,
        claimed,
    })
}

/// Whether `needle` stands in `haystack` (Knuth, Morris and Pratt): each byte
/// of the text is read once, whatever the two hold. Both can be a model's own
/// words, so a text and a path made to nearly match everywhere must not cost
/// the product of their lengths.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    // For each beginning of the needle, the length of its longest proper
    // beginning that is also its end.
    let mut falls = vec![0; needle.len()];
    let mut held = 0;
    for at in 1..needle.len() {
        while held > 0 && needle[at] != needle[held] {
            held = falls[held - 1];
        }
        held += usize::from(needle[at] == needle[held]);
        falls[at] = held;
    }
    held = 0;
    for byte in haystack {
        if held == needle.len() {
            break;
        }
        while held > 0 && *byte != needle[held] {
            held = falls[held - 1];
        }
        held += usize::from(*byte == needle[held]);
    }
    held == needle.len()
}

/// Builds the graph of `log` again and compares it with `held`, naming the
/// first node or link that differs.
pub fn verify<S: DeliverableStore + ?Sized>(
    held: &WorkGraph,
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<(), OmError> {
    let again = build(log, plan, store)?;
    if (held.entries, held.head) != (again.entries, again.head) {
        return Err(refuse(
            "the graph was built from another chain",
            format!(
                "held_entries={}, chain_entries={}",
                held.entries, again.entries
            ),
        ));
    }
    let n = held.nodes.len().max(again.nodes.len());
    for i in 0..n {
        match (held.nodes.get(i), again.nodes.get(i)) {
            (Some(a), Some(b)) if a == b => {}
            (Some(a), Some(b)) => {
                let named = a.node.min(b.node);
                return Err(refuse(
                    "the graph differs at a node",
                    format!("node={}", named.reference()),
                ));
            }
            (Some(a), None) => {
                return Err(refuse(
                    "the graph holds a node the record does not prove",
                    format!("node={}", a.node.reference()),
                ))
            }
            (None, Some(b)) => {
                return Err(refuse(
                    "the graph lacks a node the record proves",
                    format!("node={}", b.node.reference()),
                ))
            }
            (None, None) => {}
        }
    }
    let n = held.links.len().max(again.links.len());
    for i in 0..n {
        let name = |l: &Link| {
            format!(
                "{} -{}-> {}",
                l.from.reference(),
                l.kind.name(),
                l.to.reference()
            )
        };
        match (held.links.get(i), again.links.get(i)) {
            (Some(a), Some(b)) if a == b => {}
            (Some(a), Some(_) | None) => {
                return Err(refuse(
                    "the graph differs at a link",
                    format!("link={}", name(a)),
                ))
            }
            (None, Some(b)) => {
                return Err(refuse(
                    "the graph lacks a link the record proves",
                    format!("link={}", name(b)),
                ))
            }
            (None, None) => {}
        }
    }
    if held.claimed != again.claimed {
        return Err(refuse(
            "the graph's claimed links differ",
            format!("held={}, again={}", held.claimed.len(), again.claimed.len()),
        ));
    }
    if held.commit != again.commit {
        return Err(refuse("the graph names another commit", "commit"));
    }
    Ok(())
}

// --------------------------------------------------------------- the walk

/// A neighbourhood: the nodes within `depth` proven links of the seeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbourhood {
    pub graph: Digest32,
    pub depth: u32,
    /// In canonical order.
    pub seeds: Vec<Node>,
    /// Each node reached and its distance, in the order reached.
    pub reached: Vec<(Node, u32)>,
    /// The links walked (out of a node nearer than `depth`), in the order
    /// walked, by index in the graph's links.
    pub walked: Vec<usize>,
}

impl Neighbourhood {
    /// `"om-neighbourhood" version:u16 graph:digest depth:u32
    /// seed_count:u32 ref* reached_count:u32 (ref distance:u32)*
    /// walked_count:u32 link_index:u32*`
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(NEIGHBOURHOOD_MAGIC);
        out.extend_from_slice(&NEIGHBOURHOOD_VERSION.to_le_bytes());
        out.extend_from_slice(&self.graph.0);
        out.extend_from_slice(&self.depth.to_le_bytes());
        out.extend_from_slice(&(self.seeds.len() as u32).to_le_bytes());
        for s in &self.seeds {
            s.put(&mut out);
        }
        out.extend_from_slice(&(self.reached.len() as u32).to_le_bytes());
        for (n, d) in &self.reached {
            n.put(&mut out);
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(self.walked.len() as u32).to_le_bytes());
        for i in &self.walked {
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        out
    }

    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }
}

/// The seeds of the walk at a reset: the nodes of the open items, the
/// last attempt, the newest hypothesis, and the calls since the last
/// attempt (all calls when there is none): the work the reset drops.
pub fn seeds(facts: &SitrepFacts, graph: &WorkGraph) -> Vec<Node> {
    let mut out: Vec<Node> = Vec::new();
    for o in &facts.open {
        match o {
            OpenItem::FinishNotAccepted { attempt, .. } => out.push(Node::GateRow(*attempt)),
            OpenItem::CallWithoutResult { turn, call, .. } => out.push(Node::Call {
                turn: *turn,
                index: *call,
            }),
            OpenItem::NoOutcome { .. }
            | OpenItem::ClosedWithoutFinish { .. }
            | OpenItem::Stalled { .. } => {}
        }
    }
    let last = facts.attempts.last();
    if let Some(a) = last {
        out.push(Node::Attempt(a.number));
    }
    if let Some(h) = facts.phases.hypotheses.last() {
        out.push(Node::Hypothesis(h.number));
    }
    for c in &facts.calls {
        if last.is_none_or(|a| (c.turn, c.index) > (a.turn, a.call)) {
            out.push(Node::Call {
                turn: c.turn,
                index: c.index,
            });
        }
    }
    out.retain(|n| graph.node(n).is_some());
    out.sort();
    out.dedup();
    out
}

/// The breadth-first walk from `seeds` to `depth` over proven outgoing
/// links, in canonical order.
pub fn walk(graph: &WorkGraph, seeds: &[Node], depth: u32) -> Neighbourhood {
    let mut seeds: Vec<Node> = seeds.to_vec();
    seeds.sort();
    seeds.dedup();
    let mut reached: Vec<(Node, u32)> = seeds.iter().map(|s| (*s, 0)).collect();
    let mut walked = Vec::new();
    let mut frontier = seeds.clone();
    for d in 0..depth {
        let mut next = Vec::new();
        for n in &frontier {
            for (i, l) in graph.links.iter().enumerate() {
                if l.from != *n {
                    continue;
                }
                walked.push(i);
                if !reached.iter().any(|(r, _)| *r == l.to) {
                    reached.push((l.to, d + 1));
                    next.push(l.to);
                }
            }
        }
        next.sort();
        frontier = next;
    }
    Neighbourhood {
        graph: graph.digest(),
        depth,
        seeds,
        reached,
        walked,
    }
}

/// The work graph section of a reset's report: a title and its items
/// (index, line, the entry that proves it), seeds first, then the links
/// walked in walk order. Never reordered; cut from the end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSection {
    pub title: String,
    pub items: Vec<(usize, String, At)>,
}

pub fn section(graph: &WorkGraph, n: &Neighbourhood, walk_tool: &[u8]) -> GraphSection {
    let mut items = Vec::new();
    // Every seed is a node of the graph and every link has a proof: both
    // are checked when the graph is built.
    for (s, f) in n.seeds.iter().filter_map(|s| graph.node(s).map(|f| (s, f))) {
        items.push((items.len(), format!("  seed {}\n", graph.shown(s)), f.at));
    }
    for l in n.walked.iter().filter_map(|i| graph.links.get(*i)) {
        let seqs: Vec<String> = l.proof.iter().map(|a| a.seq.to_string()).collect();
        let Some(at) = l.proof.iter().max_by_key(|a| a.seq).copied() else {
            continue;
        };
        items.push((
            items.len(),
            format!(
                "  {} -{}-> {} (proof entries {})\n",
                graph.shown(&l.from),
                l.kind.name(),
                graph.shown(&l.to),
                seqs.join(",")
            ),
            at,
        ));
    }
    GraphSection {
        title: format!(
            "work graph: proven links within {} of {} seeds, a work graph over this run's record and file identity, not a parsed code graph (graph sha256={}, {} entries; neighbourhood sha256={}; walk further with {}(node, link))",
            n.depth,
            n.seeds.len(),
            n.graph,
            graph.entries,
            n.digest(),
            String::from_utf8_lossy(walk_tool)
        ),
        items,
    }
}

/// What a reset under a graph policy hands in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handing {
    pub graph: Digest32,
    pub entries: u64,
    pub neighbourhood: Neighbourhood,
    pub section: GraphSection,
    /// The pinned messages' texts, by key, in canonical order.
    pub pinned: Vec<(Digest32, Vec<u8>)>,
    /// Reached file versions not pinned, in canonical order.
    pub cut: Vec<Digest32>,
    pub file_bytes: u64,
    pub budget_bytes: u64,
    /// Packet CODE-PIN, under a plan whose resets pin symbols: how each
    /// pinned file was pinned, one for each of `pinned`, in its order.
    pub pins: Option<Vec<FilePin>>,
}

/// What the chain proves of symbol calls (packet CODE-PIN), read from its
/// call records.
#[derive(Default)]
struct SymbolRecord {
    /// Each successful symbol read: SHA-256 of its path, the key of the
    /// file version read (the one the code graph was built from) and the
    /// span and digests recorded.
    reads: Vec<(Digest32, Digest32, SymbolPin)>,
    /// The keys stale refusals name: file versions the workspace answered
    /// that are not the version the code graph was built from.
    stale: Vec<Digest32>,
    /// The paths of symbol calls the code graph refused as file level only.
    file_level: Vec<Vec<u8>>,
}

fn symbol_record<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    store: &S,
) -> Result<SymbolRecord, OmError> {
    let mut rec = SymbolRecord::default();
    for entry in log.entries() {
        let EntryKind::Turn(t) = &entry.body().kind else {
            continue;
        };
        let mut reply: Option<ModelReply> = None;
        for (i, c) in t.calls.iter().enumerate() {
            match &c.disposition {
                Disposition::SymbolRead {
                    path,
                    name,
                    key,
                    content,
                    start,
                    end,
                    surface,
                    body,
                    ..
                } => rec.reads.push((
                    *path,
                    *key,
                    SymbolPin {
                        name: *name,
                        start: *start,
                        end: *end,
                        content: *content,
                        surface: *surface,
                        body: *body,
                    },
                )),
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::Stale { key, .. },
                    ..
                }) => rec.stale.push(*key),
                Disposition::Refused(CallRefusal::CodeRefused {
                    fault: CodeFault::FileLevelOnly,
                    ..
                }) => {
                    let place = || format!("turn={}, call={i}", t.turn);
                    if reply.is_none() {
                        let Some(r) = &t.reply else {
                            return Err(refuse("a code refusal in a turn with no reply", place()));
                        };
                        let bytes = store.get(&r.digest)?.ok_or_else(|| {
                            refuse("the store does not hold a turn's reply", place())
                        })?;
                        reply = Some(ModelReply::decode(&bytes)?);
                    }
                    let Some(path) = reply
                        .as_ref()
                        .and_then(|r| r.calls.get(i))
                        .and_then(|n| sitrep::text_value(n, b"path"))
                    else {
                        return Err(refuse(
                            "a file level only refusal whose call names no path",
                            place(),
                        ));
                    };
                    rec.file_level.push(path.to_vec());
                }
                _ => {}
            }
        }
    }
    Ok(rec)
}

/// The symbol pin rule for one reached file version (packet CODE-PIN):
/// path `path`, key `key`, bytes `text`. In this order: stale if a symbol
/// of the path was read in another version, or a stale refusal names this
/// version (the graph's spans are not proven of these bytes); else the
/// symbols read in this version, each once, the outermost only (a symbol
/// inside another is shown by it), ascending, each span checked against
/// these bytes; else whole, file level only if a symbol call of the path
/// was refused so, and no symbol read otherwise.
fn symbol_rule(
    rec: &SymbolRecord,
    path: &[u8],
    key: &Digest32,
    text: &str,
) -> Result<PinRule, OmError> {
    let path_digest = sha256(path);
    let of_path: Vec<&(Digest32, Digest32, SymbolPin)> =
        rec.reads.iter().filter(|r| r.0 == path_digest).collect();
    if of_path.iter().any(|r| r.1 != *key) || rec.stale.contains(key) {
        return Ok(PinRule::Whole(WholeWhy::Stale));
    }
    if of_path.is_empty() {
        return Ok(PinRule::Whole(
            if rec.file_level.iter().any(|p| p == path) {
                WholeWhy::FileLevelOnly
            } else {
                WholeWhy::NoSymbolRead
            },
        ));
    }
    let mut spans: Vec<SymbolPin> = of_path.iter().map(|r| r.2).collect();
    spans.sort_by(|a, b| {
        (a.start, std::cmp::Reverse(a.end)).cmp(&(b.start, std::cmp::Reverse(b.end)))
    });
    let mut kept: Vec<SymbolPin> = Vec::new();
    for s in spans {
        let cut = text
            .as_bytes()
            .get(s.start as usize..s.end as usize)
            .filter(|_| s.start < s.end);
        if cut.map(sha256) != Some(s.content) {
            return Err(refuse(
                "a recorded symbol read's span is not its content in the bytes it was read from",
                format!("key={key}, start={}, end={}", s.start, s.end),
            ));
        }
        match kept.last() {
            Some(k) if s.end <= k.end => continue,
            Some(k) if s.start < k.end => {
                return Err(refuse(
                    "two recorded symbol reads of one file version overlap without one holding the other",
                    format!(
                        "key={key}, spans={}..{} and {}..{}",
                        k.start, k.end, s.start, s.end
                    ),
                ))
            }
            _ => kept.push(s),
        }
    }
    if kept.len() > MAX_SLICE_SYMBOLS {
        return Err(refuse(
            "a file version holds more symbols read than a pin may hold",
            format!("key={key}, symbols={}, max={MAX_SLICE_SYMBOLS}", kept.len()),
        ));
    }
    Ok(PinRule::Symbols(kept))
}

/// The neighbourhood at a reset and the files it hands in: for each path
/// reached, its newest version read, from the stored bytes, in canonical
/// order (path bytes, then file key), while the file budget
/// (`window * file_budget_permille / 1000` tokens at
/// [`REPORT_BYTES_PER_TOKEN`] bytes each) holds them; the first that does
/// not fit and every one after it are cut and named by key, as are older
/// versions of a reached path. Each is pinned whole, or, under a plan whose
/// resets pin symbols ([`GraphPolicy::symbol_pins`], packet CODE-PIN), by
/// the rule of `symbol_rule`: a symbol pin is kept only if its message is
/// smaller than the whole message (else whole, no saving), and the budget
/// is spent on the message pinned. The whole file is the floor: no case
/// pins less than the symbols the record proves were read.
pub fn at_reset<S: DeliverableStore + ?Sized>(
    facts: &SitrepFacts,
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
    policy: GraphPolicy,
    window: u32,
) -> Result<Handing, OmError> {
    let graph = build_from(facts, log, plan, store)?;
    let seeds = seeds(facts, &graph);
    let neighbourhood = walk(&graph, &seeds, policy.depth);
    let walk_tool = plan
        .parts()
        .tools
        .iter()
        .find(|t| matches!(t.target, ToolTarget::GraphWalk))
        .map(|t| t.offer.name.clone())
        .unwrap_or_default();
    let mut section = section(&graph, &neighbourhood, &walk_tool);
    let budget_bytes =
        u64::from(window) * u64::from(policy.file_budget_permille) / 1000 * REPORT_BYTES_PER_TOKEN;
    let record = if policy.symbol_pins {
        Some(symbol_record(log, store)?)
    } else {
        None
    };
    // The newest version of each reached path; the rest are cut.
    let mut reached: Vec<(&NodeFact, &FileFacts)> = neighbourhood
        .reached
        .iter()
        .filter_map(|(n, _)| graph.node(n))
        .filter_map(|f| f.file.as_ref().map(|ff| (f, ff)))
        .collect();
    reached.sort_by(|a, b| (&a.1.path, a.0.node).cmp(&(&b.1.path, b.0.node)));
    let newest_of = |path: &[u8]| -> Option<Node> {
        graph
            .nodes
            .iter()
            .filter(|n| n.file.as_ref().is_some_and(|f| f.path == path))
            .max_by_key(|n| {
                n.file
                    .as_ref()
                    .and_then(|f| f.read_at.iter().chain(&f.asked_at).max().copied())
            })
            .map(|n| n.node)
    };
    let mut pinned = Vec::new();
    let mut pins = Vec::new();
    let mut pin_lines = Vec::new();
    let mut cut = Vec::new();
    let mut file_bytes: u64 = 0;
    let mut full = false;
    for (node, ff) in reached {
        let Node::File(key) = node.node else {
            continue;
        };
        if newest_of(&ff.path) != Some(node.node) || full {
            cut.push(key);
            continue;
        }
        let bytes = store.get(&ff.content)?.ok_or_else(|| {
            refuse(
                "the store does not hold a reached file's bytes",
                format!("key={key}"),
            )
        })?;
        let (Ok(path), Ok(text)) = (std::str::from_utf8(&ff.path), std::str::from_utf8(&bytes))
        else {
            return Err(refuse(
                "a reached file's path or bytes are not UTF-8",
                format!("key={key}"),
            ));
        };
        let whole = workspace::pinned_text(path, &graph.commit, &key, text);
        let (message, pin) = match &record {
            None => (whole, None),
            Some(rec) => {
                let rule = symbol_rule(rec, &ff.path, &key, text)?;
                let (message, rule) = match rule {
                    PinRule::Symbols(symbols) => {
                        let mut names = Vec::with_capacity(symbols.len());
                        for s in &symbols {
                            let name = store.get(&s.name)?.ok_or_else(|| {
                                refuse(
                                    "the store does not hold a pinned symbol's name",
                                    format!("key={key}, name={}", s.name),
                                )
                            })?;
                            names.push(String::from_utf8(name).map_err(|_| {
                                refuse(
                                    "a pinned symbol's stored name is not UTF-8",
                                    format!("key={key}, name={}", s.name),
                                )
                            })?);
                        }
                        let shown: Vec<workspace::PinnedSymbol<'_>> = symbols
                            .iter()
                            .zip(&names)
                            .map(|(s, n)| workspace::PinnedSymbol {
                                name: n,
                                start: s.start,
                                end: s.end,
                                surface: s.surface,
                                body: s.body,
                            })
                            .collect();
                        let Some(m) =
                            workspace::symbol_pinned_text(path, &graph.commit, &key, text, &shown)
                        else {
                            return Err(refuse(
                                "a pinned symbol's span is not a text span of its file",
                                format!("key={key}"),
                            ));
                        };
                        if m.len() < whole.len() {
                            (m, PinRule::Symbols(symbols))
                        } else {
                            (whole.clone(), PinRule::Whole(WholeWhy::NoSaving))
                        }
                    }
                    PinRule::Whole(why) => (whole.clone(), PinRule::Whole(why)),
                };
                let pin = FilePin {
                    whole_bytes: whole.len() as u64,
                    pinned_bytes: message.len() as u64,
                    rule,
                };
                (message, Some(pin))
            }
        };
        if file_bytes + message.len() as u64 > budget_bytes {
            full = true;
            cut.push(key);
            continue;
        }
        file_bytes += message.len() as u64;
        if let Some(pin) = pin {
            pin_lines.push((pin_line(path, &key, &pin), node.at));
            pins.push(pin);
        }
        pinned.push((key, message));
    }
    if record.is_some() {
        // The pin of each file first, so a cut of the section keeps them.
        let mut items: Vec<(usize, String, At)> = pin_lines
            .into_iter()
            .map(|(line, at)| (0, line, at))
            .collect();
        items.append(&mut section.items);
        for (i, item) in items.iter_mut().enumerate() {
            item.0 = i;
        }
        section.items = items;
    }
    Ok(Handing {
        graph: neighbourhood.graph,
        entries: graph.entries,
        neighbourhood,
        section,
        pinned,
        cut,
        file_bytes,
        budget_bytes,
        pins: record.map(|_| pins),
    })
}

/// The report's line for one file a reset pinned under a symbol pin rule.
fn pin_line(path: &str, key: &Digest32, pin: &FilePin) -> String {
    let rule = match &pin.rule {
        PinRule::Symbols(s) => format!("{} symbols", s.len()),
        PinRule::Whole(WholeWhy::NoSymbolRead) => "whole, no symbol of it was read".to_string(),
        PinRule::Whole(WholeWhy::FileLevelOnly) => {
            "whole, the code graph holds it at file level only".to_string()
        }
        PinRule::Whole(WholeWhy::Stale) => {
            "whole, its symbols were read in another version (stale graph)".to_string()
        }
        PinRule::Whole(WholeWhy::NoSaving) => "whole, its symbols would not be smaller".to_string(),
    };
    format!(
        "  pinned {path} (key sha256={key}): {rule}, {} of {} bytes, {} saved\n",
        pin.pinned_bytes,
        pin.whole_bytes,
        pin.whole_bytes - pin.pinned_bytes
    )
}

/// The answer of a graph walk: the proven links of type `kind` out of and
/// into `node`, each with its proof entries.
pub fn walk_answer(graph: &WorkGraph, node: &Node, kind: LinkKind) -> String {
    let mut out = format!(
        "graph sha256={} ({} chain entries): {} links {} of {}\n",
        graph.digest(),
        graph.entries,
        kind.name(),
        "out and in",
        graph.shown(node)
    );
    let line = |l: &Link, other: &Node, dir: &str| {
        let seqs: Vec<String> = l.proof.iter().map(|a| a.seq.to_string()).collect();
        format!(
            "  {dir} {} (proof entries {})\n",
            graph.shown(other),
            seqs.join(",")
        )
    };
    let mut any = false;
    for l in graph.out_links(node, Some(kind)) {
        out.push_str(&line(l, &l.to, "out"));
        any = true;
    }
    for l in graph.in_links(node, kind) {
        out.push_str(&line(l, &l.from, "in"));
        any = true;
    }
    if !any {
        out.push_str("  none\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    const TEXT: &str = "fn a() {}\nfn b() {}\nfn c() {}\n";

    /// A recorded symbol read of `p.rs` at key `key`, span `start..end` of
    /// `TEXT`, with the content digest of that span.
    fn read(key: Digest32, start: u32, end: u32) -> (Digest32, Digest32, SymbolPin) {
        (
            sha256(b"p.rs"),
            key,
            SymbolPin {
                name: d(start as u8),
                start,
                end,
                content: sha256(&TEXT.as_bytes()[start as usize..end as usize]),
                surface: d(1),
                body: d(2),
            },
        )
    }

    fn rule(rec: &SymbolRecord) -> Result<PinRule, String> {
        symbol_rule(rec, b"p.rs", &d(9), TEXT).map_err(|e| e.to_string())
    }

    /// The search as it was, one comparison of the whole needle per place.
    fn window_by_window(haystack: &[u8], needle: &[u8]) -> bool {
        needle.len() <= haystack.len() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    /// Every text of up to 10 and every needle of 1 to 6 letters over two
    /// letters: the search finds what it found before.
    #[test]
    fn a_path_is_found_where_it_was_found_before() {
        let words = |longest: u32| -> Vec<Vec<u8>> {
            (0..=longest)
                .flat_map(|len| {
                    (0..1_u32 << len)
                        .map(move |bits| (0..len).map(|i| b'a' + (bits >> i & 1) as u8).collect())
                })
                .collect()
        };
        let needles = words(6);
        let (mut found, mut asked) = (0, 0);
        for text in words(10) {
            for needle in needles.iter().filter(|n| !n.is_empty()) {
                let now = contains(&text, needle);
                assert_eq!(now, window_by_window(&text, needle), "{text:?} {needle:?}");
                found += usize::from(now);
                asked += 1;
            }
        }
        assert_eq!(asked, 2_047 * 126);
        assert!(found > 50_000 && asked - found > 50_000, "{found}");
    }

    /// 4 MiB of one letter and a path of 64 KiB of it that ends in another:
    /// every place nearly matches. Window by window this compares 256 GiB.
    #[test]
    fn a_text_that_nearly_matches_everywhere_is_read_once() {
        let text = vec![b'a'; 4 << 20];
        let mut path = vec![b'a'; 64 << 10];
        *path.last_mut().unwrap() = b'b';
        let start = std::time::Instant::now();
        assert!(!contains(&text, &path));
        assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
    }

    /// The order of the rule: stale first (another version read, or a stale
    /// refusal of this one), then the symbols (outermost, each once,
    /// ascending), then file level only, then no symbol read.
    #[test]
    fn the_symbol_rule_decides_in_its_order() {
        let mut rec = SymbolRecord::default();
        assert_eq!(rule(&rec), Ok(PinRule::Whole(WholeWhy::NoSymbolRead)));
        rec.file_level.push(b"other.rs".to_vec());
        assert_eq!(rule(&rec), Ok(PinRule::Whole(WholeWhy::NoSymbolRead)));
        rec.file_level.push(b"p.rs".to_vec());
        assert_eq!(rule(&rec), Ok(PinRule::Whole(WholeWhy::FileLevelOnly)));
        // Reads of this version, out of order, one twice, one inside
        // another: the outer ones, once, ascending.
        rec.reads = vec![
            read(d(9), 20, 29),
            read(d(9), 0, 19),
            read(d(9), 10, 19),
            read(d(9), 0, 19),
        ];
        rec.reads.push((sha256(b"q.rs"), d(8), read(d(8), 0, 9).2));
        let got = rule(&rec).unwrap();
        assert_eq!(
            got,
            PinRule::Symbols(vec![read(d(9), 0, 19).2, read(d(9), 20, 29).2])
        );
        // A stale refusal of this version wins over the reads.
        rec.stale.push(d(9));
        assert_eq!(rule(&rec), Ok(PinRule::Whole(WholeWhy::Stale)));
        rec.stale = vec![d(7)];
        assert!(matches!(rule(&rec), Ok(PinRule::Symbols(_))));
        // So does a read of this path in another version.
        rec.reads.push(read(d(7), 0, 9));
        assert_eq!(rule(&rec), Ok(PinRule::Whole(WholeWhy::Stale)));
    }

    /// A recorded span whose content is not those bytes, a span past the
    /// file, and two spans that overlap without one holding the other stop
    /// the reset, named.
    #[test]
    fn the_symbol_rule_refuses_spans_the_bytes_do_not_prove() {
        let mut rec = SymbolRecord::default();
        let mut wrong = read(d(9), 0, 9);
        wrong.2.content = d(5);
        rec.reads = vec![wrong];
        let e = rule(&rec).unwrap_err();
        assert!(
            e.contains("is not its content in the bytes it was read from"),
            "{e}"
        );
        let mut past = read(d(9), 0, 9);
        past.2.end = 31;
        rec.reads = vec![past];
        let e = rule(&rec).unwrap_err();
        assert!(
            e.contains("is not its content in the bytes it was read from"),
            "{e}"
        );
        rec.reads = vec![read(d(9), 0, 15), read(d(9), 10, 19)];
        let e = rule(&rec).unwrap_err();
        assert!(e.contains("overlap without one holding the other"), "{e}");
    }
}
