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
use std::collections::BTreeMap;

const KINDS: usize = SpanKind::ALL.len();

/// Who wrote a node's stored state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// Prefill chunks under [`crate::chunk_ends`]: the bytes a fresh prefill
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeRecord {
    pub parent: Option<SpanId>,
    pub kind: SpanKind,
    pub start: u32,
    pub salt: Vec<u8>,
    pub ids: Vec<TokenId>,
    pub writer: Writer,
    pub id: SpanId,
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
#[derive(Clone, Debug, Default)]
pub struct Dag {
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
        let end = start + ids.len() as u32;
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

    /// Holds every node of `ids` against eviction (a running request).
    pub fn pin(&mut self, ids: &[SpanId]) -> Result<(), OmError> {
        for id in ids {
            if !self.nodes.contains_key(id) {
                return Err(refused(
                    "a pinned node is not in the DAG",
                    format!("node={id:?}"),
                ));
            }
        }
        for id in ids {
            self.nodes.get_mut(id).expect("checked").pins += 1;
        }
        Ok(())
    }

    /// Releases one hold on every node of `ids`.
    pub fn unpin(&mut self, ids: &[SpanId]) -> Result<(), OmError> {
        for id in ids {
            match self.nodes.get(id) {
                Some(n) if n.pins > 0 => {}
                _ => {
                    return Err(refused(
                        "an unpinned node is not pinned",
                        format!("node={id:?}"),
                    ))
                }
            }
        }
        for id in ids {
            self.nodes.get_mut(id).expect("checked").pins -= 1;
        }
        Ok(())
    }

    /// Evicts leaves, lowest first under `policy`, until the DAG holds at
    /// most `ceiling_ids` ids. Returns the evicted nodes in order. Refuses,
    /// evicting nothing more, when no leaf is free to go.
    pub fn evict(&mut self, policy: Policy, ceiling_ids: u64) -> Result<Vec<SpanId>, OmError> {
        let mut out = Vec::new();
        while self.held_ids > ceiling_ids {
            let victim = self
                .nodes
                .values()
                .filter(|n| n.children == 0 && n.pins == 0)
                .min_by(|a, b| policy.order(a, b, &self.seen, &self.reused))
                .map(|n| n.id)
                .ok_or_else(|| {
                    refused(
                        "the DAG is above its ceiling and every leaf is pinned",
                        format!("held_ids={}, ceiling_ids={ceiling_ids}", self.held_ids),
                    )
                })?;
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

    /// Every node's record, parents before children (by depth, then id).
    pub fn export(&self) -> Vec<NodeRecord> {
        let mut v: Vec<(u32, SpanId)> = self.nodes.values().map(|n| (n.depth, n.id)).collect();
        v.sort();
        v.into_iter()
            .map(|(_, id)| self.records[&id].clone())
            .collect()
    }

    /// Rebuilds nodes from records, parents first. Every identity is derived
    /// again from the record's ids; the first record that does not verify is
    /// refused by index and nothing after it is read. Counts and use times
    /// start again from zero.
    pub fn import(&mut self, records: &[NodeRecord]) -> Result<(), OmError> {
        for (i, r) in records.iter().enumerate() {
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
            self.put(
                r.id, r.parent, r.kind, r.start, &r.salt, &r.ids, r.writer, 0,
            )?;
        }
        Ok(())
    }
}
