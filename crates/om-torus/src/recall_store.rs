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
//! # What it answers
//!
//! Given the tokens a sequence holds, the continuation that recall offers, as
//! a [`Verdict`]: `Recall` with up to [`MAX_DRAFT`] tokens, `Hold` when
//! stored contexts exist but agree on no next token, `Miss` when nothing in
//! the store shares the last [`MIN_MATCH`] tokens. A recalled continuation is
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
use om_ir::regulator::Q32_31;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

/// The shortest exact match recall reads from (LIT-A-SPEC-08): the store's
/// typed link is the last three tokens.
pub const MIN_MATCH: usize = 3;

/// The longest continuation one read offers (the core's draft cap).
pub const MAX_DRAFT: usize = 16;

/// Longest backward comparison [`Rule::Recent`] and [`Rule::Freq`] make.
pub const MAX_COMPARE: usize = 64;

/// The file magic of an encoded store.
pub const MAGIC: &[u8; 8] = b"OMRSTORE";

/// The file version this build writes and reads.
pub const VERSION: u32 = 1;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// A parameter was outside its range; the field names it.
    Param(&'static str),
    /// The bytes are not a store of this version; the text says where.
    Format(String),
    /// A stream id or token count does not fit in `u32`.
    TooLarge,
}

impl std::fmt::Display for Refuse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refuse::Param(p) => write!(f, "recall store parameter out of range: {p}"),
            Refuse::Format(s) => write!(f, "not a recall store of version {VERSION}: {s}"),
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
}

impl Rule {
    pub const ALL: [Rule; 4] = [Rule::Recent, Rule::Freq, Rule::Torus, Rule::Flat];

    pub fn name(self) -> &'static str {
        match self {
            Rule::Recent => "recent",
            Rule::Freq => "freq",
            Rule::Torus => "torus",
            Rule::Flat => "flat",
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
        }
    }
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
    /// No stored context ends with the last [`MIN_MATCH`] tokens.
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
}

/// A fixed 32-bit hash of `(seed, j, t)` (splitmix64's finaliser).
fn unit(seed: u64, j: u32, t: u32) -> u32 {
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
        params.check()?;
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
        let digest = digest_of(&params, streams);
        Ok(Store {
            table: kernel_table(params.degree),
            params,
            tokens,
            stream,
            starts,
            addr,
            index,
            digest,
        })
    }

    pub fn params(&self) -> Params {
        self.params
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
            Rule::Freq => {
                let lens: Vec<usize> = cands
                    .iter()
                    .map(|&p| self.match_len(ctx, p as usize))
                    .collect();
                let top = *lens.iter().max().unwrap_or(&0);
                let voters: Vec<(u32, i64)> = cands
                    .iter()
                    .zip(&lens)
                    .filter(|(_, &m)| m == top)
                    .map(|(&p, _)| (p, 1))
                    .collect();
                self.consensus(voters)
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
        }
    }

    /// Token by token, the next token with the most weight among the voters
    /// that agree so far, while it holds at least half of their weight.
    /// Voters are most recent first; a tie on weight goes to the token whose
    /// most recent voter is the latest.
    fn consensus(&self, mut voters: Vec<(u32, i64)>) -> Verdict {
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

    /// The store as bytes: magic, version, the parameters, then each stream
    /// as its length and its ids, little-endian.
    pub fn encode(&self) -> Vec<u8> {
        let streams: Vec<Vec<u32>> = (0..self.streams())
            .map(|s| self.stream_tokens(s).to_vec())
            .collect();
        encode(&self.params, &streams)
    }

    /// Reads [`Store::encode`]'s bytes. Anything else is refused by name.
    pub fn decode(bytes: &[u8]) -> Result<Store, Refuse> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err(Refuse::Format("magic".into()));
        }
        let version = r.u32()?;
        if version != VERSION {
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
        if r.at != bytes.len() {
            return Err(Refuse::Format(format!(
                "{} trailing bytes",
                bytes.len() - r.at
            )));
        }
        Store::build(params, &streams)
    }
}

fn encode(p: &Params, streams: &[Vec<u32>]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    for w in [VERSION, p.dims, p.window, p.degree, p.cap] {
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
    b
}

/// SHA-256 of the encoded store: the identity a lane and a replay bind.
fn digest_of(p: &Params, streams: &[Vec<u32>]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(encode(p, streams)));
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
/// context it was asked about, the verdict and the tokens, and chains from
/// the previous read's digest (32 zero bytes first).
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
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&h.finalize());
        self.prev = out;
        self.index += 1;
        out
    }
}
