//! The DAG: nodes by span identity, the reuse rule, pins and eviction.
//!
//! Provenance: written in this repository (§3.5.2). `insert_prompt` and
//! `import` follow `insert_path` and `import` of `ctx_trie.rs` (see the crate
//! head), with two changes: a node records who wrote its state, and a record
//! that does not verify is refused with its index instead of being counted.

use crate::policy::Policy;
use om_ir::text::{check_tiling, Span, SpanId, SpanKind, TokenId};
use om_ir::OmError;
use om_transduce::{span_identities, span_identity};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// The number of span kinds: the length of the per-kind count arrays,
/// indexed by `SpanKind::index`.
pub const KINDS: usize = SpanKind::ALL.len();

/// Who wrote a node's stored state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// Prefill chunks under [`crate::next_cut`]: the bytes a fresh prefill
    /// of any prompt through this node writes. Reusable.
    Prefill,
    /// Decode steps, one id a step. Found, not reusable, until a request
    /// prefills the node.
    Decode,
}

/// One span of a request's path: its identity, kind and end. Computed once
/// when the text is tokenized ([`path_of`]); lookup reads nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathSpan {
    pub id: SpanId,
    pub kind: SpanKind,
    pub end: u32,
}

/// The path of a prompt tiled by `spans` over `ids` under `salt`. This is the
/// one place the ids are read; it refuses spans that do not tile `ids`.
pub fn path_of(spans: &[Span], ids: &[TokenId], salt: &[u8]) -> Result<Vec<PathSpan>, OmError> {
    check_tiling(spans, ids.len())?;
    Ok(spans
        .iter()
        .zip(span_identities(spans, ids, salt))
        .map(|(s, id)| PathSpan {
            id,
            kind: s.kind,
            end: s.end,
        })
        .collect())
}

/// A node of the DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: SpanId,
    pub parent: Option<SpanId>,
    pub kind: SpanKind,
    /// The node's id positions in any prompt that holds it.
    pub start: u32,
    pub end: u32,
    /// 1 for a first span.
    pub depth: u32,
    pub writer: Writer,
    /// Nodes whose parent this is. Only a node with none can be evicted.
    pub children: u32,
    /// Running requests that hold this node. A pinned node is not evicted.
    pub pins: u32,
    /// Times the node's state was reused.
    pub hits: u64,
    /// Logical time of the last insert or reuse.
    pub last_use: u64,
}

impl Node {
    fn len(&self) -> u32 {
        self.end - self.start
    }
}

/// What a restart needs to rebuild a node; the ids re-derive its identity.
/// Pins are not kept: the requests that held them did not survive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeRecord {
    pub parent: Option<SpanId>,
    pub kind: SpanKind,
    pub start: u32,
    pub salt: Vec<u8>,
    pub ids: Vec<TokenId>,
    pub writer: Writer,
    pub id: SpanId,
    pub hits: u64,
    pub last_use: u64,
    /// [`record_digest`] of the fields above, written by [`Dag::export`].
    pub digest: [u8; 32],
}

/// Domain of [`record_digest`].
const RECORD_DOMAIN: &[u8] = b"om-dag-record-v1";

/// Packet DAG-2b (ONE_MIND.md §3.5.2, item d). SHA-256 over every field of a
/// record but the digest itself, in a fixed order with lengths: the span
/// identity covers the parent, kind, salt and ids, and this also covers the
/// start, the writer, the hits and the last use, so a record whose writer was
/// flipped from decode to prefill is refused before it can be reused. It
/// finds a changed record, not a forged one: whoever can write the store can
/// write the digest too (a keyed tag is SV-7b's).
pub fn record_digest(r: &NodeRecord) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(RECORD_DOMAIN);
    match &r.parent {
        None => h.update([0u8]),
        Some(p) => {
            h.update([1u8]);
            h.update(p.as_bytes());
        }
    }
    h.update(r.kind.index().to_le_bytes());
    h.update(r.start.to_le_bytes());
    h.update((r.salt.len() as u64).to_le_bytes());
    h.update(&r.salt);
    h.update((r.ids.len() as u64).to_le_bytes());
    for id in &r.ids {
        h.update(id.to_le_bytes());
    }
    h.update([match r.writer {
        Writer::Prefill => 0u8,
        Writer::Decode => 1,
    }]);
    h.update(r.id.as_bytes());
    h.update(r.hits.to_le_bytes());
    h.update(r.last_use.to_le_bytes());
    h.finalize().into()
}

impl NodeRecord {
    /// The record with its digest written.
    pub fn sealed(mut self) -> NodeRecord {
        self.digest = record_digest(&self);
        self
    }
}

/// Everything [`Dag::from_store`] needs to rebuild the DAG exactly: the
/// chunk length its stored state was written under, the logical clock, the
/// per-kind counts the `Value` policy reads, and the nodes, parents first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    pub chunk: u32,
    pub clock: u64,
    pub seen: [u64; KINDS],
    pub reused: [u64; KINDS],
    pub records: Vec<NodeRecord>,
}

/// The result of [`Dag::lookup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Hit {
    /// Leading spans of the path that are nodes.
    pub found: usize,
    /// Ids those spans cover.
    pub found_ids: u32,
    /// Leading spans whose stored state may stand in for a fresh prefill:
    /// found, and every one of them prefill-written.
    pub reusable: usize,
    /// Ids those spans cover: where the request's prefill starts.
    pub reusable_ids: u32,
}

/// The typed context DAG.
#[derive(Clone, Debug)]
pub struct Dag {
    /// The chunk length of [`crate::next_cut`] the stored state was
    /// written under. State written under another length is other bytes.
    chunk: u32,
    nodes: BTreeMap<SpanId, Node>,
    records: BTreeMap<SpanId, NodeRecord>,
    clock: u64,
    held_ids: u64,
    /// Nodes ever inserted, by kind index.
    seen: [u64; KINDS],
    /// Nodes reused at least once, by kind index.
    reused: [u64; KINDS],
}

fn refused(what: &str, detail: String) -> OmError {
    OmError::Refused(format!("dag: {what} ({detail})"))
}

impl Dag {
    /// An empty DAG whose state is written in chunks of `chunk` ids.
    pub fn new(chunk: u32) -> Result<Self, OmError> {
        if chunk == 0 {
            return Err(refused("the chunk length is 0", "chunk=0".to_string()));
        }
        Ok(Self {
            chunk,
            nodes: BTreeMap::new(),
            records: BTreeMap::new(),
            clock: 0,
            held_ids: 0,
            seen: [0; KINDS],
            reused: [0; KINDS],
        })
    }

    pub fn chunk(&self) -> u32 {
        self.chunk
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, id: &SpanId) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// Ids held by every node: the quantity the eviction ceiling bounds.
    pub fn held_ids(&self) -> u64 {
        self.held_ids
    }

    /// Nodes inserted and nodes reused at least once, for one kind.
    pub fn kind_counts(&self, kind: SpanKind) -> (u64, u64) {
        let k = kind.index() as usize;
        (self.seen[k], self.reused[k])
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Adds a node, or checks the one already under `id` against the caller.
    #[allow(clippy::too_many_arguments)]
    fn put(
        &mut self,
        id: SpanId,
        parent: Option<SpanId>,
        kind: SpanKind,
        start: u32,
        salt: &[u8],
        ids: &[TokenId],
        writer: Writer,
        now: u64,
    ) -> Result<(), OmError> {
        let end = u32::try_from(ids.len())
            .ok()
            .and_then(|len| start.checked_add(len))
            .ok_or_else(|| {
                refused(
                    "a node ends past the id range",
                    format!("node={id:?}, start={start}, len={}", ids.len()),
                )
            })?;
        // Prefill state under decode state is not what a prefill writes: the
        // parent's bytes feed the child's. insert_prompt upgrades a path
        // parents first, so only a broken caller or store reaches this.
        if writer == Writer::Prefill {
            if let Some(p) = parent {
                if self.nodes.get(&p).map(|pn| pn.writer) == Some(Writer::Decode) {
                    return Err(refused(
                        "a prefill-written node under a decode-written parent",
                        format!("node={id:?}, parent={p:?}"),
                    ));
                }
            }
        }
        if let Some(n) = self.nodes.get_mut(&id) {
            if n.parent != parent || n.kind != kind || n.start != start || n.end != end {
                return Err(refused(
                    "a node's identity names a different span",
                    format!(
                        "node={id:?}, held={}..{}, asked={start}..{end}",
                        n.start, n.end
                    ),
                ));
            }
            if writer == Writer::Prefill && n.writer == Writer::Decode {
                n.writer = Writer::Prefill;
                if let Some(r) = self.records.get_mut(&id) {
                    r.writer = Writer::Prefill;
                }
            }
            n.last_use = now;
            return Ok(());
        }
        let depth = match parent {
            None => 1,
            Some(p) => {
                let pn = self.nodes.get_mut(&p).ok_or_else(|| {
                    refused(
                        "a node's parent is not in the DAG",
                        format!("node={id:?}, parent={p:?}"),
                    )
                })?;
                if pn.end != start {
                    return Err(refused(
                        "a node does not start where its parent ends",
                        format!("node={id:?}, start={start}, parent_end={}", pn.end),
                    ));
                }
                pn.children += 1;
                pn.depth + 1
            }
        };
        self.nodes.insert(
            id,
            Node {
                id,
                parent,
                kind,
                start,
                end,
                depth,
                writer,
                children: 0,
                pins: 0,
                hits: 0,
                last_use: now,
            },
        );
        self.records.insert(
            id,
            NodeRecord {
                parent,
                kind,
                start,
                salt: salt.to_vec(),
                ids: ids.to_vec(),
                writer,
                id,
                hits: 0,
                last_use: now,
                // Written by `export`, where hits and use times are final.
                digest: [0; 32],
            },
        );
        self.seen[kind.index() as usize] += 1;
        self.held_ids += u64::from(end - start);
        Ok(())
    }

    /// Records a prompt whose state the request now holds, every span of it
    /// written by prefill (a span it reused was prefill-written already).
    /// A node first written by decode becomes reusable here. Returns the path.
    pub fn insert_prompt(
        &mut self,
        spans: &[Span],
        ids: &[TokenId],
        salt: &[u8],
    ) -> Result<Vec<SpanId>, OmError> {
        let path = path_of(spans, ids, salt)?;
        let now = self.tick();
        let mut parent = None;
        for (s, p) in spans.iter().zip(&path) {
            let span_ids = &ids[s.start as usize..s.end as usize];
            self.put(
                p.id,
                parent,
                s.kind,
                s.start,
                salt,
                span_ids,
                Writer::Prefill,
                now,
            )?;
            parent = Some(p.id);
        }
        Ok(path.iter().map(|p| p.id).collect())
    }

    /// Records a reply generated after `parent` (the prompt's last node), its
    /// state written by decode steps.
    pub fn insert_reply(
        &mut self,
        parent: &SpanId,
        kind: SpanKind,
        ids: &[TokenId],
        salt: &[u8],
    ) -> Result<SpanId, OmError> {
        if ids.is_empty() {
            return Err(refused("a reply has no ids", format!("parent={parent:?}")));
        }
        let start = self
            .nodes
            .get(parent)
            .ok_or_else(|| {
                refused(
                    "a reply's parent is not in the DAG",
                    format!("parent={parent:?}"),
                )
            })?
            .end;
        let id = span_identity(Some(parent), kind, salt, ids);
        let now = self.tick();
        self.put(
            id,
            Some(*parent),
            kind,
            start,
            salt,
            ids,
            Writer::Decode,
            now,
        )?;
        Ok(id)
    }

    /// The longest found and the longest reusable prefix of `path`: one map
    /// probe per span, no id read. Refuses a path that disagrees with a node
    /// it finds (a broken caller or a broken store).
    pub fn lookup(&self, path: &[PathSpan]) -> Result<Hit, OmError> {
        let mut hit = Hit::default();
        let mut parent: Option<SpanId> = None;
        let mut reusable = true;
        for (i, p) in path.iter().enumerate() {
            let Some(n) = self.nodes.get(&p.id) else {
                break;
            };
            if n.parent != parent || n.kind != p.kind || n.end != p.end {
                return Err(refused(
                    "a path disagrees with a node it finds",
                    format!(
                        "span={i}, node={:?}, held_end={}, path_end={}, held_kind={}, path_kind={}",
                        p.id,
                        n.end,
                        p.end,
                        n.kind.name(),
                        p.kind.name()
                    ),
                ));
            }
            hit.found = i + 1;
            hit.found_ids = n.end;
            reusable &= n.writer == Writer::Prefill;
            if reusable {
                hit.reusable = i + 1;
                hit.reusable_ids = n.end;
            }
            parent = Some(p.id);
        }
        Ok(hit)
    }

    /// The shared starts of a span (packet DAG-2b, owner 2026-12-17: a block
    /// reused whole or not at all loses a whole document to one changed
    /// word). Every prefill-written node that follows `parent` with `span`'s
    /// kind, start and `salt` and shares at least one id with
    /// `ids[span.start..span.end]`, with the end of the shared ids: longest
    /// first, ties to the smaller identity, so the order does not depend on
    /// the order of inserts. The node of `span` itself, when it is in the DAG
    /// and prefill-written, is among them and shares all of it.
    ///
    /// All of them, not only the longest (review N4 of DAG-2b, packet
    /// B1-DAG): the DAG holds no pages, so it cannot say which start is still
    /// cached; the caller asks that of each, and a shorter start whose pages
    /// are cached is then not lost to a longer one whose pages are gone.
    /// Unlike [`Dag::lookup`] this reads ids: a span that differs has no
    /// identity to probe. It scans the records, which the page pool bounds
    /// (the ceiling of [`Dag::evict`]).
    pub fn shared_starts(
        &self,
        parent: Option<SpanId>,
        span: &Span,
        ids: &[TokenId],
        salt: &[u8],
    ) -> Result<Vec<(SpanId, u32)>, OmError> {
        let (s, e) = (span.start as usize, span.end as usize);
        if s > e || e > ids.len() {
            return Err(refused(
                "a span to match lies outside its prompt",
                format!("start={s}, end={e}, ids={}", ids.len()),
            ));
        }
        let ours = &ids[s..e];
        let mut found: Vec<(SpanId, u32)> = Vec::new();
        for (id, r) in &self.records {
            let Some(n) = self.nodes.get(id) else {
                continue;
            };
            if r.parent != parent
                || r.kind != span.kind
                || r.start != span.start
                || r.salt != salt
                || n.writer != Writer::Prefill
            {
                continue;
            }
            let shared = r.ids.iter().zip(ours).take_while(|(a, b)| a == b).count() as u32;
            if shared > 0 {
                found.push((*id, span.start + shared));
            }
        }
        found.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(found)
    }

    /// Marks the first `count` spans of `path` as reused by a request. They
    /// must be reusable now.
    pub fn record_reuse(&mut self, path: &[PathSpan], count: usize) -> Result<(), OmError> {
        let hit = self.lookup(path)?;
        if count > hit.reusable {
            return Err(refused(
                "more spans reused than are reusable",
                format!("count={count}, reusable={}", hit.reusable),
            ));
        }
        let now = self.tick();
        for p in &path[..count] {
            let n = self.nodes.get_mut(&p.id).expect("found by lookup");
            if n.hits == 0 {
                self.reused[n.kind.index() as usize] += 1;
            }
            n.hits += 1;
            n.last_use = now;
        }
        Ok(())
    }

    /// Holds every node of `ids` against eviction (a running request). An id
    /// named twice is held twice. Checks every id before changing any.
    pub fn pin(&mut self, ids: &[SpanId]) -> Result<(), OmError> {
        let counts = count_ids(ids);
        for (id, c) in &counts {
            match self.nodes.get(id) {
                Some(n) if n.pins.checked_add(*c).is_some() => {}
                Some(n) => {
                    return Err(refused(
                        "a node's pin count would overflow",
                        format!("node={id:?}, pins={}, asked={c}", n.pins),
                    ))
                }
                None => {
                    return Err(refused(
                        "a pinned node is not in the DAG",
                        format!("node={id:?}"),
                    ))
                }
            }
        }
        for (id, c) in counts {
            self.nodes.get_mut(&id).expect("checked").pins += c;
        }
        Ok(())
    }

    /// Releases one hold on every node of `ids`, an id named twice twice.
    /// Checks every id before changing any.
    pub fn unpin(&mut self, ids: &[SpanId]) -> Result<(), OmError> {
        let counts = count_ids(ids);
        for (id, c) in &counts {
            match self.nodes.get(id) {
                Some(n) if n.pins >= *c => {}
                Some(n) => {
                    return Err(refused(
                        "a node is released more times than it is pinned",
                        format!("node={id:?}, pins={}, released={c}", n.pins),
                    ))
                }
                None => {
                    return Err(refused(
                        "an unpinned node is not in the DAG",
                        format!("node={id:?}"),
                    ))
                }
            }
        }
        for (id, c) in counts {
            self.nodes.get_mut(&id).expect("checked").pins -= c;
        }
        Ok(())
    }

    /// Every node, in identity order: what an eviction order outside this
    /// crate reads (packet DAG-3, `om-reuse`).
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// The logical clock: the time of the last insert or reuse.
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// The fewest ids eviction can leave: every pinned node and its
    /// ancestors, which keep a child that cannot go.
    pub fn floor_ids(&self) -> u64 {
        let mut kept: BTreeMap<SpanId, u32> = BTreeMap::new();
        for n in self.nodes.values().filter(|n| n.pins > 0) {
            let mut at = Some(n.id);
            while let Some(id) = at {
                if kept.contains_key(&id) {
                    break;
                }
                let m = &self.nodes[&id];
                kept.insert(id, m.len());
                at = m.parent;
            }
        }
        kept.values().map(|&l| u64::from(l)).sum()
    }

    /// Evicts leaves, lowest first under `policy`, until the DAG holds at
    /// most `ceiling_ids` ids. Returns the evicted nodes in order. Refuses,
    /// evicting nothing, when the pinned nodes and their ancestors alone hold
    /// more than `ceiling_ids`.
    pub fn evict(&mut self, policy: Policy, ceiling_ids: u64) -> Result<Vec<SpanId>, OmError> {
        let (seen, reused) = (self.seen, self.reused);
        self.evict_by(ceiling_ids, |a, b| policy.order(a, b, &seen, &reused))
    }

    /// [`Dag::evict`] under any order of leaves (lower goes first), for
    /// orders that read state the DAG does not keep: the session-aware arm
    /// and the clairvoyant headroom arm of PR-MEM-1 (packet DAG-3,
    /// `om-reuse`). Same leaf rule, same floor, same refusal. The order must
    /// be total; ties a caller leaves are broken by identity here, so the
    /// victim never depends on map order.
    pub fn evict_by(
        &mut self,
        ceiling_ids: u64,
        mut order: impl FnMut(&Node, &Node) -> Ordering,
    ) -> Result<Vec<SpanId>, OmError> {
        let floor = self.floor_ids();
        if floor > ceiling_ids {
            return Err(refused(
                "the pinned nodes and their ancestors alone are above the ceiling",
                format!(
                    "held_ids={}, floor_ids={floor}, ceiling_ids={ceiling_ids}",
                    self.held_ids
                ),
            ));
        }
        let mut out = Vec::new();
        while self.held_ids > ceiling_ids {
            // Above the floor some unpinned leaf exists: a node outside the
            // kept set with no child outside it has no child at all.
            let victim = self
                .nodes
                .values()
                .filter(|n| n.children == 0 && n.pins == 0)
                .min_by(|a, b| order(a, b).then(a.id.cmp(&b.id)))
                .map(|n| n.id)
                .expect("held above the floor leaves an unpinned leaf");
            let n = self.nodes.remove(&victim).expect("chosen from the map");
            self.records.remove(&victim);
            self.held_ids -= u64::from(n.len());
            if let Some(p) = n.parent {
                self.nodes
                    .get_mut(&p)
                    .expect("a parent outlives its children")
                    .children -= 1;
            }
            out.push(victim);
        }
        Ok(out)
    }

    /// The whole DAG for a restart: records parents before children (by
    /// depth, then id), with the clock and counts.
    pub fn export(&self) -> Store {
        let mut v: Vec<(u32, SpanId)> = self.nodes.values().map(|n| (n.depth, n.id)).collect();
        v.sort();
        let records = v
            .into_iter()
            .map(|(_, id)| {
                let n = &self.nodes[&id];
                NodeRecord {
                    hits: n.hits,
                    last_use: n.last_use,
                    ..self.records[&id].clone()
                }
                .sealed()
            })
            .collect();
        Store {
            chunk: self.chunk,
            clock: self.clock,
            seen: self.seen,
            reused: self.reused,
            records,
        }
    }

    /// Rebuilds a DAG from a store written under chunk length `chunk`. Every
    /// identity is derived again from the record's ids; the first record that
    /// does not verify is refused by index and nothing is returned. Counts,
    /// hits and use times come back exactly as exported.
    pub fn from_store(store: &Store, chunk: u32) -> Result<Dag, OmError> {
        if store.chunk != chunk {
            return Err(refused(
                "a store was written under another chunk length",
                format!("stored={}, asked={chunk}", store.chunk),
            ));
        }
        let mut dag = Dag::new(chunk)?;
        for (i, r) in store.records.iter().enumerate() {
            if record_digest(r) != r.digest {
                return Err(refused(
                    "a record's digest does not match its fields",
                    format!("record={i}, node={:?}", r.id),
                ));
            }
            let id = span_identity(r.parent.as_ref(), r.kind, &r.salt, &r.ids);
            if r.ids.is_empty() || id != r.id {
                return Err(refused(
                    "a record's identity does not match its ids",
                    format!("record={i}, held={:?}, derived={id:?}", r.id),
                ));
            }
            if r.parent.is_none() && r.start != 0 {
                return Err(refused(
                    "a first span does not start at 0",
                    format!("record={i}, start={}", r.start),
                ));
            }
            if dag.nodes.contains_key(&r.id) {
                return Err(refused(
                    "a record is held twice",
                    format!("record={i}, node={:?}", r.id),
                ));
            }
            if r.last_use > store.clock {
                return Err(refused(
                    "a record was used after the store's clock",
                    format!("record={i}, last_use={}, clock={}", r.last_use, store.clock),
                ));
            }
            dag.put(
                r.id, r.parent, r.kind, r.start, &r.salt, &r.ids, r.writer, r.last_use,
            )
            .map_err(|e| refused("a record does not fit the DAG", format!("record={i}, {e}")))?;
            let n = dag.nodes.get_mut(&r.id).expect("just put");
            n.hits = r.hits;
            if r.hits > 0 {
                dag.reused[r.kind.index() as usize] += 1;
            }
        }
        // `dag.seen` and `dag.reused` now count the held nodes; the store's
        // counts also cover evicted ones, so they can only be larger.
        for k in 0..KINDS {
            let (s, u) = (store.seen[k], store.reused[k]);
            if u > s || s < dag.seen[k] || u < dag.reused[k] {
                return Err(refused(
                    "a store's counts do not cover its records",
                    format!(
                        "kind={}, seen={s}, reused={u}, held={}, held_reused={}",
                        SpanKind::ALL[k].name(),
                        dag.seen[k],
                        dag.reused[k]
                    ),
                ));
            }
        }
        dag.seen = store.seen;
        dag.reused = store.reused;
        dag.clock = store.clock;
        Ok(dag)
    }
}

fn count_ids(ids: &[SpanId]) -> BTreeMap<SpanId, u32> {
    let mut m = BTreeMap::new();
    for id in ids {
        *m.entry(*id).or_insert(0u32) += 1;
    }
    m
}
