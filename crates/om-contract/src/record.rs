//! The three records and the closed sets of words in them.
//!
//! Provenance: part of `lib.rs` of this crate (packet WHY-1), split off on
//! 2026-12-29; no source carried.

use crate::text::bad;
use om_ir::digest::Digest32;
use om_ir::OmError;

/// A closed set of words: its variants, their names and the parser.
macro_rules! words {
    ($(#[$m:meta])* $name:ident { $($(#[$v:meta])* $var:ident = $word:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name { $($(#[$v])* $var),+ }
        impl $name {
            pub fn name(self) -> &'static str {
                match self { $($name::$var => $word),+ }
            }
            pub(crate) fn parse(s: &str, line: usize) -> Result<Self, OmError> {
                match s {
                    $($word => Ok($name::$var),)+
                    _ => Err(bad(line, format_args!(
                        "{s:?} is none of {}", [$($word),+].join(", ")
                    ))),
                }
            }
        }
    };
}

words! {
    /// Which way a place is tied to the touched symbols.
    Side {
        /// The place depends on a touched symbol.
        Caller = "caller",
        /// A touched symbol depends on the place.
        Dependency = "dependency",
    }
}

words! {
    /// What kind of limit was met.
    BoundKind {
        Measured = "measured",
        Derived = "derived",
        Frozen = "frozen",
        Resource = "resource",
    }
}

words! {
    /// Why the limit holds. The first six say where to push.
    Cause {
        /// The measuring tool answers wrongly.
        Instrument = "instrument",
        /// The tool answers rightly, to another question than the one meant.
        Question = "question",
        /// A premise of the derivation does not hold here.
        Assumption = "assumption",
        /// What is measured does not carry the thing looked for.
        Representation = "representation",
        /// Something already there says the same.
        Redundant = "redundant",
        /// Time, memory, a tool or a grant is missing.
        Resource = "resource",
        /// Nothing above: it holds as stated.
        Law = "law",
    }
}

words! {
    Standing { Held = "held", Broken = "broken", Untested = "untested" }
}

words! {
    /// How a context node was taken account of.
    Taken {
        Uses = "uses",
        /// It speaks against the work, and the reason says what was done.
        Meets = "meets",
        SetsAside = "sets-aside",
    }
}

/// One spot of a place: a line and the bytes of the site on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    pub line: u32,
    pub start: u32,
    pub end: u32,
}

/// Everything in one enclosing symbol of one file that is tied to the touched
/// symbols in one direction.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place {
    pub side: Side,
    /// How the graph is sure of it (`use`, `hard`, `soft`, `abi`, `claimed`,
    /// `file`, or a link kind for a dependency).
    pub class: String,
    pub path: String,
    /// The enclosing symbol; `-` when the graph knows only the file, or when
    /// no symbol encloses the sites.
    pub within: String,
    /// Empty when the graph knows only the file.
    pub sites: Vec<Site>,
    /// For a whole file: which of the names it was issued for it writes.
    pub writes: Vec<String>,
}

/// What the orchestrator hands down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub packet: String,
    pub base: String,
    pub graph: Digest32,
    /// How many places may come back `unread`, each with its reason.
    pub may_leave: u32,
    /// What the graph could not tie, so that both sides see it: claimed links
    /// inside the touched symbols, and files that write a touched name and
    /// that no chain of links ties to it.
    pub unresolved: u32,
    pub untied: u32,
    /// Path and in-file symbol name, ascending.
    pub touched: Vec<(String, String)>,
    pub places: Vec<Place>,
    /// References of the typed record: `R-050`, `PR-MEM-2E`, `attempt:3`.
    pub context: Vec<String>,
}

/// The answer to one place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// This change edits it.
    Changed,
    /// It stays true as it is. One quote a site, in their order: the site's
    /// whole line. One quote for a definition or a file: a whole line of it,
    /// and for a definition a line of code that does not write its name.
    Holds {
        quotes: Vec<String>,
        because: String,
    },
    Unread {
        because: String,
    },
}

/// What the subagent hands up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handback {
    /// The digest of the contract it answers.
    pub contract: Digest32,
    /// One per place, in the contract's order.
    pub places: Vec<Answer>,
    /// One per context node, in the contract's order.
    pub context: Vec<(Taken, String)>,
    /// Files that differ in more than the touched symbols, ascending, each
    /// with what changed in it and why.
    pub also: Vec<(String, String)>,
    /// Path and name of every symbol that was to be touched and was not, each
    /// with why.
    pub untouched: Vec<(String, String, String)>,
    pub bounds: Vec<Bound>,
}

/// A share of worlds, and the evidence file it was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub hits: u32,
    pub worlds: u32,
    pub evidence: String,
}

/// Where a redesign stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Proposed,
    /// Tried, and it moved the goal. The evidence file.
    Kept(String),
    /// Tried, and it did not. The evidence file.
    Refuted(String),
}

/// One push against a limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Redesign {
    pub attacks: Cause,
    pub approach: String,
    pub predicts: String,
    pub fails_if: String,
    pub found_on: String,
    pub judged_on: String,
    pub state: State,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ends {
    /// Go on with this redesign (from 1).
    Iterate(u32),
    Law,
    Owner(String),
}

/// A limit the work met.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound {
    pub name: String,
    pub kind: BoundKind,
    /// What was wanted.
    pub goal: String,
    /// What the limit says cannot be had.
    pub claim: String,
    pub null: Option<Share>,
    pub power: Option<Share>,
    pub assumptions: Vec<(Standing, String)>,
    /// One or more: an instrument can be broken and the question wrong too.
    pub causes: Vec<Cause>,
    pub why: String,
    /// Files and their SHA-256.
    pub evidence: Vec<(String, Digest32)>,
    /// Where else the reason holds, and what it says there.
    pub applies: Vec<(String, String)>,
    pub redesigns: Vec<Redesign>,
    pub ends: Ends,
}
