//! The DAG: nodes by span identity, shared starts, pins and eviction.
//!
//! Provenance: written in this repository (§3.5.2). `insert_prompt` follows
//! `insert_path` of `ctx_trie.rs` (see the crate head).

use crate::policy::Policy;
use om_ir::text::{check_tiling, Span, SpanId, SpanKind, TokenId};
use om_ir::OmError;
use om_transduce::span_identities;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

/// The number of span kinds: the length of the per-kind count arrays,
/// indexed by `SpanKind::index`.
pub const KINDS: usize = SpanKind::ALL.len();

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: SpanId,
    pub parent: Option<SpanId>,
    pub kind: SpanKind,
    /// The node's id positions in any prompt that holds it.
    pub start: u32,
    pub end: u32,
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

/// The ids a node was made from, ordered so that the siblings that begin with
/// the same ids lie together: what [`Dag::shared_starts`] reads.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Siblings {
    parent: Option<SpanId>,
    kind: SpanKind,
    start: u32,
    salt: Vec<u8>,
    ids: Vec<TokenId>,
}

/// The result of [`Dag::lookup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Hit {
    /// Leading spans of the path that are nodes: their stored state may stand
    /// in for a fresh prefill.
    pub reusable: usize,
    /// Ids those spans cover: where the request's prefill starts.
    pub reusable_ids: u32,
}

/// The typed context DAG.
#[derive(Clone, Debug, Default)]
pub struct Dag {
    /// Each node, with its key in `starts`.
    nodes: BTreeMap<SpanId, (Node, Arc<Siblings>)>,
    starts: BTreeMap<Arc<Siblings>, SpanId>,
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
    /// An empty DAG.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, id: &SpanId) -> Option<&Node> {
        self.nodes.get(id).map(|(n, _)| n)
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

    /// Records a prompt whose state the request now holds, every span of it
    /// written by prefill (a span it reused was written so already). Only
    /// prefilled state may be recorded: what decode steps write is not what a
    /// prefill of the same ids writes. Returns the path.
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
            // The identity fixes the parent, kind, salt and ids, so a node
            // already held under it is this span.
            if let Some((n, _)) = self.nodes.get_mut(&p.id) {
                n.last_use = now;
            } else {
                let key = Arc::new(Siblings {
                    parent,
                    kind: s.kind,
                    start: s.start,
                    salt: salt.to_vec(),
                    ids: ids[s.start as usize..s.end as usize].to_vec(),
                });
                self.starts.insert(Arc::clone(&key), p.id);
                let node = Node {
                    id: p.id,
                    parent,
                    kind: s.kind,
                    start: s.start,
                    end: s.end,
                    children: 0,
                    pins: 0,
                    hits: 0,
                    last_use: now,
                };
                self.nodes.insert(p.id, (node, key));
                if let Some(up) = parent {
                    self.node_mut(&up).children += 1;
                }
                self.seen[s.kind.index() as usize] += 1;
                self.held_ids += u64::from(s.end - s.start);
            }
            parent = Some(p.id);
        }
        Ok(path.iter().map(|p| p.id).collect())
    }

    fn node_mut(&mut self, id: &SpanId) -> &mut Node {
        &mut self.nodes.get_mut(id).expect("the caller holds its id").0
    }

    /// The longest prefix of `path` whose spans are nodes: one map probe per
    /// span, no id read. Refuses a path that disagrees with a node it finds (a
    /// broken caller).
    pub fn lookup(&self, path: &[PathSpan]) -> Result<Hit, OmError> {
        let mut hit = Hit::default();
        let mut parent: Option<SpanId> = None;
        for (i, p) in path.iter().enumerate() {
            let Some(n) = self.get(&p.id) else {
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
            hit.reusable = i + 1;
            hit.reusable_ids = n.end;
            parent = Some(p.id);
        }
        Ok(hit)
    }

    /// The shared starts of a span (packet DAG-2b, owner 2026-12-17: a block
    /// reused whole or not at all loses a whole document to one changed
    /// word). Every node that follows `parent` with `span`'s
    /// kind, start and `salt` and shares at least one id with
    /// `ids[span.start..span.end]`, with the end of the shared ids: longest
    /// first, ties to the smaller identity, so the order does not depend on
    /// the order of inserts. The node of `span` itself, when it is in the
    /// DAG, is among them and shares all of it.
    ///
    /// All of them, not only the longest (review N4 of DAG-2b, packet
    /// B1-DAG): the DAG holds no pages, so it cannot say which start is still
    /// cached; the caller asks that of each, and a shorter start whose pages
    /// are cached is then not lost to a longer one whose pages are gone.
    /// Unlike [`Dag::lookup`] this reads ids: a span that differs has no
    /// identity to probe. It reads the siblings that begin with the span's
    /// first id and no other node.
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
        let Some(&first) = ours.first() else {
            return Ok(Vec::new());
        };
        // The least key of the siblings that begin with `first`.
        let from = Siblings {
            parent,
            kind: span.kind,
            start: span.start,
            salt: salt.to_vec(),
            ids: vec![first],
        };
        let mut found: Vec<(SpanId, u32)> = self
            .starts
            .range::<Siblings, _>((Bound::Included(&from), Bound::Unbounded))
            .take_while(|(k, _)| {
                (k.parent, k.kind, k.start) == (parent, span.kind, span.start)
                    && k.salt == salt
                    && k.ids.first() == Some(&first)
            })
            .map(|(k, id)| {
                let shared = k.ids.iter().zip(ours).take_while(|(a, b)| a == b).count();
                (*id, span.start + shared as u32)
            })
            .collect();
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
            let n = &mut self.nodes.get_mut(&p.id).expect("found by lookup").0;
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
            match self.get(id) {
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
            self.node_mut(&id).pins += c;
        }
        Ok(())
    }

    /// Releases one hold on every node of `ids`, an id named twice twice.
    /// Checks every id before changing any.
    pub fn unpin(&mut self, ids: &[SpanId]) -> Result<(), OmError> {
        let counts = count_ids(ids);
        for (id, c) in &counts {
            match self.get(id) {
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
            self.node_mut(&id).pins -= c;
        }
        Ok(())
    }

    /// Every node, in identity order: what an eviction order outside this
    /// crate reads (packet DAG-3, `om-reuse`).
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values().map(|(n, _)| n)
    }

    /// The logical clock: the time of the last insert or reuse.
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// The fewest ids eviction can leave: every pinned node and its
    /// ancestors, which keep a child that cannot go.
    pub fn floor_ids(&self) -> u64 {
        let mut kept: BTreeMap<SpanId, u32> = BTreeMap::new();
        for n in self.nodes().filter(|n| n.pins > 0) {
            let mut at = Some(n.id);
            while let Some(id) = at {
                if kept.contains_key(&id) {
                    break;
                }
                let m = &self.nodes[&id].0;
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
        let mut out = Vec::new();
        if self.held_ids <= ceiling_ids {
            return Ok(out);
        }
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
        let mut before = |a: &Node, b: &Node| order(a, b).then(a.id.cmp(&b.id)).is_lt();
        // Above the floor some unpinned leaf exists: a node outside the kept
        // set with no child outside it has no child at all.
        let can_go = |n: &&Node| n.children == 0 && n.pins == 0;
        // One victim is the usual case and needs one pass and no copy.
        let first = self.nodes().filter(can_go).min_by(|a, b| {
            if before(a, b) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        });
        let first = *first.expect("held above the floor leaves an unpinned leaf");
        self.remove(&first);
        out.push(first.id);
        if self.held_ids <= ceiling_ids {
            return Ok(out);
        }
        // For more, a binary heap of the leaves with the next victim at its
        // root, so that they are read once however many of them go.
        let mut leaves: Vec<Node> = self.nodes().filter(can_go).copied().collect();
        for i in (0..leaves.len() / 2).rev() {
            sink(&mut leaves, i, &mut before);
        }
        while self.held_ids > ceiling_ids {
            let victim = leaves[0];
            out.push(victim.id);
            match self.remove(&victim) {
                Some(parent) => leaves[0] = parent,
                None => {
                    leaves.swap_remove(0);
                }
            }
            sink(&mut leaves, 0, &mut before);
        }
        Ok(out)
    }

    /// Removes a leaf. Returns its parent when that is now a leaf that may go.
    fn remove(&mut self, leaf: &Node) -> Option<Node> {
        let (_, key) = self.nodes.remove(&leaf.id).expect("a leaf is held");
        self.starts.remove(&key);
        self.held_ids -= u64::from(leaf.len());
        let n = self.node_mut(&leaf.parent?);
        n.children -= 1;
        (n.children == 0 && n.pins == 0).then_some(*n)
    }
}

/// Moves the item at `i` down a binary heap until neither child is before it.
fn sink(heap: &mut [Node], mut i: usize, before: &mut impl FnMut(&Node, &Node) -> bool) {
    loop {
        let mut least = i;
        for child in [2 * i + 1, 2 * i + 2] {
            if child < heap.len() && before(&heap[child], &heap[least]) {
                least = child;
            }
        }
        if least == i {
            return;
        }
        heap.swap(i, least);
        i = least;
    }
}

fn count_ids(ids: &[SpanId]) -> BTreeMap<SpanId, u32> {
    let mut m = BTreeMap::new();
    for id in ids {
        *m.entry(*id).or_insert(0u32) += 1;
    }
    m
}
