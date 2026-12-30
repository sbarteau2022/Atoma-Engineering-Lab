//! The toroidal recall read over a store of earlier token streams (packet
//! TORUS-RECALL, `evidence/review/toroidal-recall-r22.txt` parts 3 and 5).
//!
//! Provenance: written in this repository, 2026-12-19. The kernel is the D-2
//! kernel of Part K (`k(Δ) = (1 + cos Δ)^n`, normalised by `2^n`); the store
//! and its read rules are this packet's design, measured against the
//! published lookup drafters named in the card (REST and prompt lookup as
//! [`Rule::Recent`], SuffixDecoding's frequency consensus as [`Rule::Freq`]).
//! No source file is carried.
//!
//! Caller on the served path: draft lane R in `om-drive` (`lane.rs`), turned
//! on with `om-server serve --draft recall --recall-store FILE`.
//!
//! # The second key: typed scope (card part 7, TORUS-REL)
//!
//! A store built with the tokenizer's byte table ([`Pieces`]) also gives each
//! position a SCOPE address: the typed containment path of
//! [`crate::scope::Tracker`] (which scopes enclose the token and what opened
//! each) folded onto the same torus. [`Rule::Scope`] reads the exact key
//! first, as [`Rule::Freq`]; when no stored context shares the last three
//! tokens it falls back to the most recent [`Params::cap`] positions that
//! share the last token and lets the [`SCOPE_VOTERS`] nearest by scope vote,
//! weighted by the kernel. Near means "enclosed by the same kinds of scope",
//! not "the same words" (part 7: +11.8% tokens per step over freq on held-out
//! code, +3.9% over the same fallback with the token address).
//!
//! # What it answers
//!
//! Given the tokens a sequence holds, the continuation that recall offers, as
//! a [`Verdict`]: `Recall` with up to [`MAX_DRAFT`] tokens, `Hold` when
//! stored contexts exist but agree on no next token, `Miss` when nothing in
//! the store shares the last [`MIN_MATCH`] tokens (under [`Rule::Scope`],
//! when its fallback finds no position that shares the last token either). A recalled continuation is
//! a draft: the served lane hands it to the regulator and then to the
//! engine's exact greedy verify, so nothing recalled is emitted unchecked
//! (Q12: lossless first).
//!
//! # The address (closes POSTULATE P-KV of `recall.rs` for token contexts)
//!
//! A context's address is a point of the torus `T^D`, one 32-bit angle per
//! dimension in units of a whole turn:
//! `θ_j = Σ_{i=0}^{L-1} (u_j(t_{-i}) >> i)  (mod 2^32)`, with `u_j(t)` a
//! fixed hash of `(seed, j, t)`. A token `i` steps back moves the angle by at
//! most `2^-i` of a turn, so the recent tokens place the point and older ones
//! bend it less and less. It is a token address, not a semantic one: near
//! means "agrees on recent tokens" (card part 2, F-4).
//!
//! # Exactness
//!
//! Every quantity is an integer. The angle difference of two addresses is the
//! wrapped `u32` difference; its top 16 bits index a table of
//! `((1 + cos πa) / 2)^n` in Q32.31 built once from `om_fixed`'s CORDIC; the
//! score of a candidate is the `i64` sum over the dimensions. A read gives the
//! same answer, bit for bit, on any machine. The table quantizes the angle to
//! `2^-16` of a turn (card part 5, deviation V-1).

#![forbid(unsafe_code)]

use om_fixed::cordic::{mul, sin_cos_pi};
use om_ir::q32::Q32_31;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

/// The shortest exact match recall reads from (LIT-A-SPEC-08): the store's
/// typed link is the last three tokens. [`Rule::Scope`]'s fallback reads from
/// a match of the last token alone.
pub const MIN_MATCH: usize = 3;

/// The longest continuation one read offers (the core's draft cap).
pub const MAX_DRAFT: usize = 16;

/// Longest backward comparison [`Rule::Recent`] and [`Rule::Freq`] make.
pub const MAX_COMPARE: usize = 64;

/// Voters [`Rule::Scope`]'s fallback keeps (card part 7.3).
pub const SCOPE_VOTERS: usize = 16;

/// Folded into the seed for scope addresses ("scope"), card part 7.2.
pub const SCOPE_SEED_XOR: u64 = 0x0073_636f_7065;

/// The file magic of an encoded store.
pub const MAGIC: &[u8; 8] = b"OMRSTORE";

/// The file version of a store without a byte table; [`VERSION_PIECES`] is
/// the same layout followed by the table, and [`VERSION_NAMED`] adds the
/// stream names after that. This build writes and reads all three.
pub const VERSION: u32 = 1;

/// The file version of a store that carries the tokenizer's byte table.
pub const VERSION_PIECES: u32 = 2;

/// The file version of a store that carries the byte table and a 32-byte
/// name for each stream (packet CIRC-3: the digest of the atom the stream
/// was read from). A read of a named store binds the name of the stream it
/// recalled from into its receipt ([`Chain::record`]).
pub const VERSION_NAMED: u32 = 3;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// A parameter was outside its range; the field names it.
    Param(&'static str),
    /// The bytes are not a store of a version this build reads; the text says
    /// where.
    Format(String),
    /// The inputs to a build do not fit each other (a token or id the byte
    /// table does not cover, a name count that differs from the stream
    /// count); the text says which.
    Input(String),
    /// A token, stream or byte count does not fit in `u32`.
    TooLarge,
}

impl std::fmt::Display for Refuse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refuse::Param(p) => write!(f, "recall store parameter out of range: {p}"),
            Refuse::Format(s) => write!(
                f,
                "not a recall store of version {VERSION}, {VERSION_PIECES} or {VERSION_NAMED}: {s}"
            ),
            Refuse::Input(s) => write!(f, "recall store inputs do not fit: {s}"),
            Refuse::TooLarge => write!(f, "recall store larger than u32 positions"),
        }
    }
}

/// The store's fixed parameters. Each is bound into the store's digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// `D`, dimensions of the address torus, 1 to 16.
    pub dims: u32,
    /// `L`, tokens folded into an address, 1 to 32.
    pub window: u32,
    /// `n`, the kernel's degree, 1 to [`crate::kernel::MAX_DEGREE`].
    pub degree: u32,
    /// `M`, most recent candidates of a bucket read per ask, 1 to 65,536.
    pub cap: u32,
    /// The hash seed of `u_j`.
    pub seed: u64,
}

/// The parameters the card fixed before any measurement (part 3).
pub const CARD_PARAMS: Params = Params {
    dims: 8,
    window: 16,
    degree: 4,
    cap: 1024,
    seed: 0x6f6d_2d72_6563_616c, // "om-recal"
};

impl Params {
    pub fn check(&self) -> Result<(), Refuse> {
        if !(1..=16).contains(&self.dims) {
            return Err(Refuse::Param("dims"));
        }
        if !(1..=32).contains(&self.window) {
            return Err(Refuse::Param("window"));
        }
        if !(1..=crate::kernel::MAX_DEGREE).contains(&self.degree) {
            return Err(Refuse::Param("degree"));
        }
        if !(1..=65_536).contains(&self.cap) {
            return Err(Refuse::Param("cap"));
        }
        Ok(())
    }
}

/// How a read chooses its continuation (card part 3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    /// Longest exact backward match, ties to the most recent; as many tokens
    /// as the match is long (prompt lookup / REST form; PR-RECALL-1 arm D).
    Recent,
    /// Candidates with the longest exact match vote one each, token by
    /// token, while the top token holds half (SuffixDecoding form).
    Freq,
    /// Every candidate votes with its toroidal score, token by token, while
    /// the top token holds half of the weight (the toroidal read).
    Torus,
    /// [`Rule::Torus`] with every weight 1 (its ablation).
    Flat,
    /// [`Rule::Freq`], and where the exact key misses, the scope key (module
    /// docs). Needs a store built with [`Pieces`]; on one without, it reads
    /// as [`Rule::Freq`], and `om-server` refuses that pairing before it
    /// serves.
    Scope,
}

impl Rule {
    pub const ALL: [Rule; 5] = [
        Rule::Recent,
        Rule::Freq,
        Rule::Torus,
        Rule::Flat,
        Rule::Scope,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Rule::Recent => "recent",
            Rule::Freq => "freq",
            Rule::Torus => "torus",
            Rule::Flat => "flat",
            Rule::Scope => "scope",
        }
    }

    pub fn parse(s: &str) -> Option<Rule> {
        Rule::ALL.into_iter().find(|r| r.name() == s)
    }

    pub fn tag(self) -> u8 {
        match self {
            Rule::Recent => 1,
            Rule::Freq => 2,
            Rule::Torus => 3,
            Rule::Flat => 4,
            Rule::Scope => 5,
        }
    }
}

/// What stands behind the tokens a read under [`Rule::Freq`] offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Behind {
    /// Tokens the longest matches share with the context.
    pub longest: usize,
    /// How many matches are that long.
    pub voters: usize,
    /// How many of them hold the first token offered.
    pub agree: usize,
}

/// What one read found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// A continuation of 1 to [`MAX_DRAFT`] tokens, and the store position
    /// of the last token of the context it was read from (the most recent
    /// candidate that agrees with every recalled token).
    Recall { tokens: Vec<u32>, from: u32 },
    /// Candidates exist, and none of their next tokens holds the share.
    Hold,
    /// No stored context ends with the last [`MIN_MATCH`] tokens. Under
    /// [`Rule::Scope`] on a store with a byte table: its fallback found no
    /// position ending in the last token either.
    Miss,
}

impl Verdict {
    pub fn tag(&self) -> u8 {
        match self {
            Verdict::Recall { .. } => 1,
            Verdict::Hold => 3,
            Verdict::Miss => 2,
        }
    }
}

/// The bytes each token id stands for (the tokenizer's table), so a store can
/// read the text of a context it is asked about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces {
    /// End offset in `bytes` of each id's piece.
    ends: Vec<u32>,
    bytes: Vec<u8>,
}

impl Pieces {
    /// The table for ids `0..count`, from the tokenizer's `bytes_of`. An id the
    /// tokenizer has no bytes for is refused by number.
    pub fn from_fn<'a>(
        count: usize,
        bytes_of: impl Fn(u32) -> Option<&'a [u8]>,
    ) -> Result<Pieces, Refuse> {
        if count >= u32::MAX as usize {
            return Err(Refuse::TooLarge);
        }
        let mut ends = Vec::with_capacity(count);
        let mut bytes = Vec::new();
        for id in 0..count as u32 {
            let b = bytes_of(id).ok_or_else(|| Refuse::Input(format!("no bytes for id {id}")))?;
            bytes.extend_from_slice(b);
            if bytes.len() >= u32::MAX as usize {
                return Err(Refuse::TooLarge);
            }
            ends.push(bytes.len() as u32);
        }
        Ok(Pieces { ends, bytes })
    }

    /// The bytes of `id`, or `None` outside the table.
    pub fn get(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        let end = *self.ends.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        Some(&self.bytes[start..end])
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
}

/// Folds a scope path onto the torus: `θ_j = Σ_i (u'_j(k_i) >> i)`, with the
/// seed of [`address`] xor [`SCOPE_SEED_XOR`].
pub fn scope_address(p: &Params, path: &[u32], out: &mut [u32]) {
    let seed = p.seed ^ SCOPE_SEED_XOR;
    for (j, slot) in out.iter_mut().enumerate().take(p.dims as usize) {
        let mut theta = 0u32;
        for (i, &k) in path.iter().enumerate() {
            theta = theta.wrapping_add(unit(seed, j as u32, k) >> i);
        }
        *slot = theta;
    }
}

/// One asker's scope state: the tracker fed the bytes of the context so far,
/// so each read costs the new tokens' bytes, not the whole context.
#[derive(Clone, Debug)]
pub struct ScopeCursor {
    tracker: crate::scope::Tracker,
    /// Every token fed so far, in order: what a later context must begin
    /// with for the tracker's state to still be its prefix's.
    seen: Vec<u32>,
    addr: Vec<u32>,
    path: Vec<u32>,
}

impl ScopeCursor {
    /// Feeds `ctx`'s tokens past those already fed. A context that does not
    /// begin with every token fed before, in order, restarts the tracker from
    /// the first token, so a kept cursor always reads as a fresh one would
    /// (found by the audit of 2026-12-19: comparing only the length and the
    /// last fed token let a context that differed earlier keep stale state).
    /// A token outside the store's byte table has no bytes; `om-server`
    /// refuses a table that is not the tokenizer's before it serves.
    pub fn advance(&mut self, store: &Store, ctx: &[u32]) {
        let extends = ctx.len() >= self.seen.len() && ctx[..self.seen.len()] == self.seen[..];
        if !extends {
            *self = store.scope_cursor();
        }
        if let Some(pieces) = &store.pieces {
            for &t in &ctx[self.seen.len()..] {
                for &b in pieces.get(t).unwrap_or(&[]) {
                    self.tracker.push(b);
                }
            }
        }
        self.seen.extend_from_slice(&ctx[self.seen.len()..]);
        self.tracker.path(&mut self.path);
        scope_address(&store.params, &self.path, &mut self.addr);
    }

    /// Tokens fed so far.
    pub fn fed(&self) -> usize {
        self.seen.len()
    }
}

/// The store: token streams, their addresses and the exact three-token index.
#[derive(Clone, Debug)]
pub struct Store {
    params: Params,
    tokens: Vec<u32>,
    /// The stream each position belongs to.
    stream: Vec<u32>,
    /// First position of each stream, then the total length.
    starts: Vec<u32>,
    /// The address of the context ending at each position, `dims` words each.
    addr: Vec<u32>,
    /// Last three tokens -> positions of the third, oldest first.
    index: HashMap<[u32; 3], Vec<u32>>,
    /// `((1 + cos πa) / 2)^n` at the top 16 bits of the signed angle.
    table: Vec<i64>,
    digest: [u8; 32],
    /// The tokenizer's byte table, when the store was built with one.
    pieces: Option<Pieces>,
    /// The scope address of each position, `dims` words each (empty without
    /// pieces).
    scope_addr: Vec<u32>,
    /// Last token -> positions with a stored token after them, oldest first
    /// (empty without pieces).
    by_last: HashMap<u32, Vec<u32>>,
    /// One name per stream (packet CIRC-3), when the store was built named.
    names: Option<Vec<[u8; 32]>>,
}

/// A fixed 32-bit hash of `(seed, j, t)` (splitmix64's finaliser). Public so a
/// caller can fold another kind of context (for example a typed scope path)
/// onto the torus the same way [`address`] folds token ids.
pub fn unit(seed: u64, j: u32, t: u32) -> u32 {
    let mut z = seed ^ ((j as u64) << 32 | t as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as u32
}

/// The address of the context `ctx` (its last `window` tokens count), into
/// `out` (`dims` words).
pub fn address(p: &Params, ctx: &[u32], out: &mut [u32]) {
    let take = ctx.len().min(p.window as usize);
    for (j, slot) in out.iter_mut().enumerate().take(p.dims as usize) {
        let mut theta = 0u32;
        for i in 0..take {
            let t = ctx[ctx.len() - 1 - i];
            theta = theta.wrapping_add(unit(p.seed, j as u32, t) >> i);
        }
        *slot = theta;
    }
}

fn kernel_table(degree: u32) -> Vec<i64> {
    (0..65_536u32)
        .map(|k| {
            // The signed angle whose top 16 bits are `k`, at the bucket's
            // centre, as a Q32.31 word in units of π (2^31 = π).
            let a = ((k << 16) | 0x8000) as i32 as i64;
            let (_, c) = sin_cos_pi(Q32_31(a));
            let h = Q32_31((Q32_31::ONE.0 + c.0) >> 1);
            let mut v = Q32_31::ONE;
            for _ in 0..degree {
                v = mul(v, h);
            }
            v.0
        })
        .collect()
}

impl Store {
    /// Builds a store from streams of token ids, in the order given (later
    /// streams are more recent).
    pub fn build(params: Params, streams: &[Vec<u32>]) -> Result<Store, Refuse> {
        Store::build_inner(params, streams, None, None)
    }

    /// [`Store::build`] with the tokenizer's byte table, which turns on the
    /// scope key ([`Rule::Scope`]). The table is part of the store's bytes and
    /// so of its digest.
    pub fn build_with_pieces(
        params: Params,
        streams: &[Vec<u32>],
        pieces: Pieces,
    ) -> Result<Store, Refuse> {
        Store::build_inner(params, streams, Some(pieces), None)
    }

    /// [`Store::build_with_pieces`] with one 32-byte name per stream (packet
    /// CIRC-3): the digest of the atom each stream was read from. The names
    /// are part of the store's bytes and so of its digest, and a read that
    /// recalls from a stream binds that stream's name into its receipt.
    pub fn build_named(
        params: Params,
        streams: &[Vec<u32>],
        pieces: Pieces,
        names: Vec<[u8; 32]>,
    ) -> Result<Store, Refuse> {
        Store::build_inner(params, streams, Some(pieces), Some(names))
    }

    fn build_inner(
        params: Params,
        streams: &[Vec<u32>],
        pieces: Option<Pieces>,
        names: Option<Vec<[u8; 32]>>,
    ) -> Result<Store, Refuse> {
        params.check()?;
        if let Some(n) = &names {
            if n.len() != streams.len() {
                return Err(Refuse::Input(format!(
                    "{} names for {} streams; a named store names every stream once",
                    n.len(),
                    streams.len()
                )));
            }
        }
        let total: usize = streams.iter().map(Vec::len).sum();
        if total >= u32::MAX as usize || streams.len() >= u32::MAX as usize {
            return Err(Refuse::TooLarge);
        }
        let d = params.dims as usize;
        let mut tokens = Vec::with_capacity(total);
        let mut stream = Vec::with_capacity(total);
        let mut starts = Vec::with_capacity(streams.len() + 1);
        let mut addr = vec![0u32; total * d];
        let mut index: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
        for (s, toks) in streams.iter().enumerate() {
            let begin = tokens.len();
            starts.push(begin as u32);
            for (k, &t) in toks.iter().enumerate() {
                let pos = tokens.len();
                tokens.push(t);
                stream.push(s as u32);
                address(&params, &toks[..=k], &mut addr[pos * d..(pos + 1) * d]);
                if k + 1 >= MIN_MATCH {
                    index
                        .entry([toks[k - 2], toks[k - 1], t])
                        .or_default()
                        .push(pos as u32);
                }
            }
            debug_assert_eq!(tokens.len() - begin, toks.len());
        }
        starts.push(tokens.len() as u32);
        let mut scope_addr = Vec::new();
        let mut by_last: HashMap<u32, Vec<u32>> = HashMap::new();
        if let Some(pc) = &pieces {
            scope_addr = vec![0u32; total * d];
            let mut path = Vec::new();
            let mut pos = 0usize;
            for toks in streams {
                let mut tr = crate::scope::Tracker::default();
                for (k, &t) in toks.iter().enumerate() {
                    let Some(piece) = pc.get(t) else {
                        return Err(Refuse::Input(format!(
                            "stream token id {t} is outside the byte table of {} ids",
                            pc.len()
                        )));
                    };
                    for &b in piece {
                        tr.push(b);
                    }
                    tr.path(&mut path);
                    scope_address(&params, &path, &mut scope_addr[pos * d..(pos + 1) * d]);
                    if k + 1 < toks.len() {
                        by_last.entry(t).or_default().push(pos as u32);
                    }
                    pos += 1;
                }
            }
        }
        let digest = digest_of(&params, streams, pieces.as_ref(), names.as_deref());
        Ok(Store {
            table: kernel_table(params.degree),
            params,
            tokens,
            stream,
            starts,
            addr,
            index,
            digest,
            pieces,
            scope_addr,
            by_last,
            names,
        })
    }

    /// Index used by the leave-one-stream-out read of this store.
    pub fn stream_of(&self, pos: u32) -> Option<u32> {
        self.stream.get(pos as usize).copied()
    }

    /// The name of the stream position `pos` belongs to, in a named store
    /// (packet CIRC-3). `None` in an unnamed store or past the end.
    pub fn name_of(&self, pos: u32) -> Option<[u8; 32]> {
        let names = self.names.as_ref()?;
        let s = *self.stream.get(pos as usize)?;
        names.get(s as usize).copied()
    }

    /// The stream names, in stream order, in a named store.
    pub fn names(&self) -> Option<&[[u8; 32]]> {
        self.names.as_deref()
    }

    pub fn params(&self) -> Params {
        self.params
    }

    /// The byte table, when the store carries one.
    pub fn pieces(&self) -> Option<&Pieces> {
        self.pieces.as_ref()
    }

    /// A fresh scope cursor (nothing fed) for this store.
    pub fn scope_cursor(&self) -> ScopeCursor {
        ScopeCursor {
            tracker: crate::scope::Tracker::default(),
            seen: Vec::new(),
            addr: vec![0u32; self.params.dims as usize],
            path: Vec::new(),
        }
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn streams(&self) -> usize {
        self.starts.len() - 1
    }

    /// The tokens of stream `s`.
    pub fn stream_tokens(&self, s: usize) -> &[u32] {
        &self.tokens[self.starts[s] as usize..self.starts[s + 1] as usize]
    }

    /// End of the stream holding `pos` (exclusive).
    fn stream_end(&self, pos: usize) -> usize {
        self.starts[self.stream[pos] as usize + 1] as usize
    }

    /// The toroidal score of the stored context ending at `pos` against the
    /// query address: the sum over dimensions of the kernel table.
    pub fn score(&self, query: &[u32], pos: usize) -> i64 {
        let d = self.params.dims as usize;
        let key = &self.addr[pos * d..(pos + 1) * d];
        query
            .iter()
            .zip(key)
            .map(|(q, k)| self.table[(q.wrapping_sub(*k) >> 16) as usize])
            .sum()
    }

    /// The kernel weight of an angle difference `delta` (a 32-bit turn): the
    /// table entry [`Store::score`] sums per dimension.
    pub fn kernel(&self, delta: u32) -> i64 {
        self.table[(delta >> 16) as usize]
    }

    /// Exact backward match of `ctx` against the stored context ending at
    /// `pos`, within its stream, up to [`MAX_COMPARE`].
    fn match_len(&self, ctx: &[u32], pos: usize) -> usize {
        let first = self.starts[self.stream[pos] as usize] as usize;
        let mut m = 0;
        while m < MAX_COMPARE && m < ctx.len() && m <= pos - first {
            if ctx[ctx.len() - 1 - m] != self.tokens[pos - m] {
                break;
            }
            m += 1;
        }
        m
    }

    /// The candidates of a read: the most recent `cap` positions whose last
    /// three tokens are the context's, outside stream `exclude`, that have at
    /// least one stored token after them. Most recent first.
    pub fn candidates(&self, ctx: &[u32], exclude: Option<u32>) -> Vec<u32> {
        if ctx.len() < MIN_MATCH {
            return Vec::new();
        }
        let n = ctx.len();
        let Some(bucket) = self.index.get(&[ctx[n - 3], ctx[n - 2], ctx[n - 1]]) else {
            return Vec::new();
        };
        bucket
            .iter()
            .rev()
            .filter(|&&p| Some(self.stream[p as usize]) != exclude)
            .filter(|&&p| (p as usize) + 1 < self.stream_end(p as usize))
            .take(self.params.cap as usize)
            .copied()
            .collect()
    }

    /// One read of `ctx` under `rule`. `exclude` leaves out one stream's
    /// candidates (a store asked about one of its own streams).
    pub fn read(&self, ctx: &[u32], rule: Rule, exclude: Option<u32>) -> Verdict {
        if rule == Rule::Scope {
            let mut cur = self.scope_cursor();
            cur.advance(self, ctx);
            return self.read_scoped(ctx, &cur, exclude);
        }
        if rule == Rule::Freq {
            return self.read_freq(ctx, exclude).0;
        }
        let cands = self.candidates(ctx, exclude);
        if cands.is_empty() {
            return Verdict::Miss;
        }
        match rule {
            Rule::Recent => {
                let mut best = (0usize, 0u32);
                for &p in &cands {
                    let m = self.match_len(ctx, p as usize);
                    // Most recent first: a later candidate wins only by length.
                    if m > best.0 {
                        best = (m, p);
                    }
                }
                let (m, p) = best;
                let p = p as usize;
                let end = self.stream_end(p);
                let take = m.min(MAX_DRAFT).min(end - p - 1);
                Verdict::Recall {
                    tokens: self.tokens[p + 1..p + 1 + take].to_vec(),
                    from: p as u32,
                }
            }
            Rule::Torus => {
                let mut q = vec![0u32; self.params.dims as usize];
                address(&self.params, ctx, &mut q);
                let voters = cands
                    .iter()
                    .map(|&p| (p, self.score(&q, p as usize)))
                    .collect();
                self.consensus(voters)
            }
            Rule::Flat => self.consensus(cands.iter().map(|&p| (p, 1)).collect()),
            Rule::Freq | Rule::Scope => unreachable!("read answers both before this match"),
        }
    }

    /// [`Store::read`] under [`Rule::Freq`], with what stands behind the
    /// tokens it offers; `None` with no offer.
    pub fn read_freq(&self, ctx: &[u32], exclude: Option<u32>) -> (Verdict, Option<Behind>) {
        let cands = self.candidates(ctx, exclude);
        if cands.is_empty() {
            return (Verdict::Miss, None);
        }
        let lens: Vec<usize> = cands
            .iter()
            .map(|&p| self.match_len(ctx, p as usize))
            .collect();
        let longest = *lens.iter().max().unwrap_or(&0);
        let voters: Vec<(u32, i64)> = cands
            .iter()
            .zip(&lens)
            .filter(|(_, &m)| m == longest)
            .map(|(&p, _)| (p, 1))
            .collect();
        // Every candidate has a token after it.
        let next: Vec<u32> = voters
            .iter()
            .map(|v| self.tokens[v.0 as usize + 1])
            .collect();
        let verdict = self.consensus(voters);
        let behind = match &verdict {
            Verdict::Recall { tokens, .. } => Some(Behind {
                longest,
                voters: next.len(),
                agree: next.iter().filter(|t| **t == tokens[0]).count(),
            }),
            Verdict::Hold | Verdict::Miss => None,
        };
        (verdict, behind)
    }

    /// [`Rule::Scope`]'s read with a cursor the caller keeps and has advanced
    /// to `ctx` (so a served sequence pays only its new tokens' bytes).
    pub fn read_scoped(&self, ctx: &[u32], cur: &ScopeCursor, exclude: Option<u32>) -> Verdict {
        debug_assert_eq!(
            cur.seen.len(),
            ctx.len(),
            "scope cursor not advanced to the context"
        );
        if !self.candidates(ctx, exclude).is_empty() || self.pieces.is_none() {
            return self.read(ctx, Rule::Freq, exclude);
        }
        let Some(&last) = ctx.last() else {
            return Verdict::Miss;
        };
        let Some(bucket) = self.by_last.get(&last) else {
            return Verdict::Miss;
        };
        let d = self.params.dims as usize;
        let mut scored: Vec<(u32, i64)> = bucket
            .iter()
            .rev()
            .filter(|&&p| Some(self.stream[p as usize]) != exclude)
            .take(self.params.cap as usize)
            .map(|&p| {
                let key = &self.scope_addr[p as usize * d..(p as usize + 1) * d];
                let s = cur
                    .addr
                    .iter()
                    .zip(key)
                    .map(|(q, k)| self.kernel(q.wrapping_sub(*k)))
                    .sum();
                (p, s)
            })
            .collect();
        if scored.is_empty() {
            return Verdict::Miss;
        }
        // The nearest by scope; on a tie the more recent. Then most recent
        // first, as the consensus expects.
        scored.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
        scored.truncate(SCOPE_VOTERS);
        scored.sort_by_key(|b| std::cmp::Reverse(b.0));
        self.consensus(scored)
    }

    /// Token by token, the next token with the most weight among the voters
    /// that agree so far, while it holds at least half of their weight.
    /// Voters are most recent first; a tie on weight goes to the token whose
    /// most recent voter is the latest. Voters are store positions; public so a
    /// caller that chose voters by another address votes the same way.
    pub fn consensus(&self, mut voters: Vec<(u32, i64)>) -> Verdict {
        let mut out = Vec::new();
        let mut from = voters.first().map(|v| v.0).unwrap_or(0);
        for k in 0..MAX_DRAFT {
            let total: i64 = voters.iter().map(|v| v.1).sum();
            // token -> (weight, most recent voter position)
            let mut tally: BTreeMap<u32, (i64, u32)> = BTreeMap::new();
            for &(p, w) in &voters {
                let at = p as usize + 1 + k;
                if at < self.stream_end(p as usize) {
                    let e = tally.entry(self.tokens[at]).or_insert((0, p));
                    e.0 += w;
                    e.1 = e.1.max(p);
                }
            }
            let Some((&tok, &(w, recent))) = tally
                .iter()
                .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then(a.1 .1.cmp(&b.1 .1)))
            else {
                break;
            };
            if total <= 0 || w * 2 < total {
                break;
            }
            out.push(tok);
            from = recent;
            voters.retain(|&(p, _)| {
                let at = p as usize + 1 + k;
                at < self.stream_end(p as usize) && self.tokens[at] == tok
            });
        }
        if out.is_empty() {
            Verdict::Hold
        } else {
            Verdict::Recall { tokens: out, from }
        }
    }

    /// The store as bytes: magic, version, the parameters, the stream count,
    /// then each stream as its length and its ids; then the byte table and the
    /// stream names, when the store has them. Integers are little-endian.
    pub fn encode(&self) -> Vec<u8> {
        let streams: Vec<Vec<u32>> = (0..self.streams())
            .map(|s| self.stream_tokens(s).to_vec())
            .collect();
        encode(
            &self.params,
            &streams,
            self.pieces.as_ref(),
            self.names.as_deref(),
        )
    }

    /// Reads [`Store::encode`]'s bytes. Anything else is refused by name.
    pub fn decode(bytes: &[u8]) -> Result<Store, Refuse> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err(Refuse::Format("magic".into()));
        }
        let version = r.u32()?;
        if version != VERSION && version != VERSION_PIECES && version != VERSION_NAMED {
            return Err(Refuse::Format(format!("version {version}")));
        }
        let params = Params {
            dims: r.u32()?,
            window: r.u32()?,
            degree: r.u32()?,
            cap: r.u32()?,
            seed: r.u64()?,
        };
        params.check()?;
        let n = r.u32()? as usize;
        let mut streams = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let len = r.u32()? as usize;
            let raw = r.take(len.checked_mul(4).ok_or(Refuse::TooLarge)?)?;
            streams.push(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect(),
            );
        }
        let mut pieces = None;
        if version == VERSION_PIECES || version == VERSION_NAMED {
            let count = r.u32()? as usize;
            let mut ends = Vec::with_capacity(count.min(1 << 22));
            let mut table = Vec::new();
            for _ in 0..count {
                let len = r.u32()? as usize;
                table.extend_from_slice(r.take(len)?);
                if table.len() >= u32::MAX as usize {
                    return Err(Refuse::TooLarge);
                }
                ends.push(table.len() as u32);
            }
            pieces = Some(Pieces { ends, bytes: table });
        }
        let mut names = None;
        if version == VERSION_NAMED {
            let count = r.u32()? as usize;
            let mut list = Vec::with_capacity(count.min(1 << 20));
            for _ in 0..count {
                let mut n = [0u8; 32];
                n.copy_from_slice(r.take(32)?);
                list.push(n);
            }
            names = Some(list);
        }
        if r.at != bytes.len() {
            return Err(Refuse::Format(format!(
                "{} trailing bytes",
                bytes.len() - r.at
            )));
        }
        Store::build_inner(params, &streams, pieces, names)
    }
}

fn encode(
    p: &Params,
    streams: &[Vec<u32>],
    pieces: Option<&Pieces>,
    names: Option<&[[u8; 32]]>,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    // A named store always carries its byte table (build_named takes one).
    let version = match (pieces.is_some(), names.is_some()) {
        (_, true) => VERSION_NAMED,
        (true, false) => VERSION_PIECES,
        (false, false) => VERSION,
    };
    for w in [version, p.dims, p.window, p.degree, p.cap] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&p.seed.to_le_bytes());
    b.extend_from_slice(&(streams.len() as u32).to_le_bytes());
    for s in streams {
        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        for t in s {
            b.extend_from_slice(&t.to_le_bytes());
        }
    }
    if let Some(pc) = pieces {
        b.extend_from_slice(&(pc.len() as u32).to_le_bytes());
        for id in 0..pc.len() as u32 {
            let piece = pc.get(id).unwrap_or(&[]);
            b.extend_from_slice(&(piece.len() as u32).to_le_bytes());
            b.extend_from_slice(piece);
        }
    }
    if let Some(names) = names {
        b.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for n in names {
            b.extend_from_slice(n);
        }
    }
    b
}

/// SHA-256 of the encoded store: the identity a lane and a replay bind.
fn digest_of(
    p: &Params,
    streams: &[Vec<u32>],
    pieces: Option<&Pieces>,
    names: Option<&[[u8; 32]]>,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(encode(p, streams, pieces, names)));
    out
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Refuse> {
        let end = self.at.checked_add(n).ok_or(Refuse::TooLarge)?;
        if end > self.b.len() {
            return Err(Refuse::Format(format!("truncated at byte {}", self.at)));
        }
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, Refuse> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, Refuse> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
}

/// The receipt chain of one asker: each read binds the store, the rule, the
/// length of the context it was asked about and that context's last
/// [`Params::window`] tokens (not the earlier ones), the verdict and, for a
/// recall, its position, tokens and stream name (named stores). It chains
/// from the previous read's digest (32 zero bytes first).
#[derive(Clone, Debug, Default)]
pub struct Chain {
    prev: [u8; 32],
    index: u64,
}

impl Chain {
    pub fn head(&self) -> [u8; 32] {
        self.prev
    }

    pub fn count(&self) -> u64 {
        self.index
    }

    /// Chains one read and returns its digest.
    pub fn record(&mut self, store: &Store, rule: Rule, ctx: &[u32], v: &Verdict) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"om-torus-recall-store 1");
        h.update(self.prev);
        h.update(self.index.to_le_bytes());
        h.update(store.digest());
        h.update([rule.tag(), v.tag()]);
        h.update((ctx.len() as u64).to_le_bytes());
        let tail = &ctx[ctx.len().saturating_sub(store.params().window as usize)..];
        for t in tail {
            h.update(t.to_le_bytes());
        }
        if let Verdict::Recall { tokens, from } = v {
            h.update(from.to_le_bytes());
            h.update((tokens.len() as u32).to_le_bytes());
            for t in tokens {
                h.update(t.to_le_bytes());
            }
            // Packet CIRC-3: a named store's read names the atom it recalled
            // from. An unnamed store's receipts keep their bytes.
            if let Some(name) = store.name_of(*from) {
                h.update(name);
            }
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&h.finalize());
        self.prev = out;
        self.index += 1;
        out
    }
}
