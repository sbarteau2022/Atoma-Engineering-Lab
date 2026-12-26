//! The typed-DAG prefix index of the scheduling core (packet DAG-2a and the
//! shared-start reuse of DAG-2b and B1-DAG; ONE_MIND.md §3.5.2 and §8.4.13).
//!
//! Under `PrefixIndex::Dag` a request carries the typed spans that tile its
//! prompt. The core computes the request's path (one identity per span) once,
//! at submit. Then:
//! - **Lookup** walks the path through the DAG (one map probe per span, no
//!   id read), gathers the cached blocks that end inside the reusable spans
//!   (or, past a span that is no node or lists no block, inside a shared
//!   start of a sibling, which does compare ids; [`TypedIndex::lookup`]),
//!   and reuses up to the deepest point that is a cut of the chunk plan
//!   (`om_dag::next_cut`), a page edge, at most the prompt length less one, with every block
//!   before it cached and, for a recurrent model, a checkpoint at it.
//! - **Prefill** runs whole planned chunks (`SeqView::cut`): the state at a
//!   cut is then the state a fresh prefill writes whatever the load, and the
//!   cuts are those of a run with no prefix cache.
//! - **Insert** happens as prefill passes a span's end. Only prompt spans are
//!   inserted, so every node is prefill-written; generated replies are not
//!   stored (§3.5.2, "Found by the outside review of DAG-1", item a).
//!
//! - **Writer.** A node lists a block only when this request's own page was
//!   the one registered for it, written by this request's planned prefill.
//!   The page cache keeps the first page registered under a token hash,
//!   whoever wrote it, so a hash alone says nothing about the writer: a page a
//!   decode step wrote, or one written under another chunk plan, has the same
//!   hash. The listing names the page; it is dropped when that page leaves
//!   the cache ([`TypedIndex::forget`]), so a hash registered again later (by
//!   a decode step, by adoption) is never listed. A recurrent checkpoint is
//!   stored only by the request whose page was registered in the same step,
//!   so the listed page's checkpoint has the listed writer too. (Outside
//!   review of DAG-2a, B1.)
//!
//! The DAG is bounded by the ids the page pool can hold, plus one page of
//! ids for each page spilled to disk ([`TypedIndex::page_on_disk`]; the count
//! only rises), and evicted least recently used first (arm H0). A listing is
//! dropped when its block leaves the cache without a copy on disk.
//!
//! Provenance: written in this repository for packet DAG-2. No source file.

use crate::abi::PageRef;
use crate::pages::{BlockHash, BlockManager};
use om_dag::{next_turn_cut, path_of, turn_edges, Dag, Node, PathSpan, Policy};
use om_ir::text::{Span, SpanId, SpanKind, TokenId};
use om_ir::OmError;
use std::borrow::Cow;
use std::collections::BTreeMap;

/// What the index keeps for one live request.
struct ReqPath {
    spans: Vec<Span>,
    path: Vec<PathSpan>,
    orig_len: u32,
    /// Where its pieces end besides the multiples of the chunk.
    edges: Vec<u32>,
    /// Leading spans already inserted into the DAG.
    inserted: usize,
}

pub(super) struct TypedIndex {
    dag: Dag,
    chunk: u32,
    /// Pieces also end at the last page edge inside every span.
    turns: bool,
    page_tokens: u32,
    ceiling_ids: u64,
    /// Stage OFF, page runs: ids whose pages are on disk. The DAG indexes
    /// them too, or a spilled run could never be found again (the ceiling
    /// is the cache's ids, and without this the run's node went first).
    disk_ids: u64,
    /// Packet MEM-2. The disk has a budget, so `disk_ids` falls as well as
    /// rises, and no node that lists a block goes.
    bounded: bool,
    /// Ids held after the last eviction under a budget.
    kept_ids: u64,
    reqs: BTreeMap<u64, ReqPath>,
    /// For each node, the cached blocks that end inside it and that a planned
    /// prefill under this node's path wrote, by block index: hash and page.
    node_blocks: BTreeMap<SpanId, BTreeMap<u32, (BlockHash, PageRef)>>,
    /// Which node lists a hash, and under which block index.
    owner: BTreeMap<BlockHash, (SpanId, u32)>,
    /// Blocks the lookups took from a listing other than the span's own
    /// node, for the random test's coverage count.
    #[cfg(test)]
    from_sibling: std::cell::Cell<u64>,
}

/// One reuse the lookup found.
pub(super) struct TypedHit {
    /// Block hashes of the reused prefix, in order, `ids / page_tokens` long.
    pub hashes: Vec<BlockHash>,
}

impl TypedIndex {
    pub(super) fn new(chunk: u32, page_tokens: u32, ceiling_ids: u64) -> Result<Self, OmError> {
        Ok(TypedIndex {
            dag: Dag::new(chunk)?,
            chunk,
            turns: false,
            page_tokens,
            ceiling_ids,
            disk_ids: 0,
            bounded: false,
            kept_ids: 0,
            reqs: BTreeMap::new(),
            node_blocks: BTreeMap::new(),
            owner: BTreeMap::new(),
            #[cfg(test)]
            from_sibling: std::cell::Cell::new(0),
        })
    }

    pub(super) fn with_turns(self, turns: bool) -> Self {
        TypedIndex { turns, ..self }
    }

    /// The single untyped span (`SpanKind::Span`) an untyped prompt is read as.
    pub(super) fn raw_span(len: usize) -> Vec<Span> {
        vec![Span {
            kind: SpanKind::Span,
            start: 0,
            end: len as u32,
        }]
    }

    /// Whether `spans` tile a prompt of `len` ids. Checked before any change.
    pub(super) fn tiles(spans: &[Span], len: usize) -> bool {
        om_ir::text::check_tiling(spans, len).is_ok()
    }

    /// Records a request's path. The spans tile the prompt.
    pub(super) fn add(
        &mut self,
        id: u64,
        spans: Vec<Span>,
        prompt: &[TokenId],
        salt: &[u8],
    ) -> Result<(), OmError> {
        let path = path_of(&spans, prompt, salt)?;
        let edges = match self.turns {
            true => turn_edges(&spans, self.page_tokens),
            false => Vec::new(),
        };
        self.reqs.insert(
            id,
            ReqPath {
                spans,
                path,
                orig_len: prompt.len() as u32,
                edges,
                inserted: 0,
            },
        );
        Ok(())
    }

    /// Drops a finished or cancelled request's path. The block lists stay:
    /// they name cached pages and go when those pages go.
    pub(super) fn remove(&mut self, id: u64) {
        self.reqs.remove(&id);
    }

    /// The page registered under `hash` has left the cache: whoever lists it
    /// stops listing it.
    pub(super) fn forget(&mut self, hash: &BlockHash) {
        if let Some((node, b)) = self.owner.remove(hash) {
            if let Some(list) = self.node_blocks.get_mut(&node) {
                list.remove(&b);
                if list.is_empty() {
                    self.node_blocks.remove(&node);
                }
            }
        }
    }

    /// Stage OFF, page runs. One more page is on disk: the DAG keeps a
    /// page's ids more before it evicts.
    pub(super) fn page_on_disk(&mut self) {
        self.disk_ids = self.disk_ids.saturating_add(u64::from(self.page_tokens));
    }

    /// Packet MEM-2. So many pages are on disk: some were dropped.
    pub(super) fn pages_on_disk(&mut self, pages: usize) {
        self.disk_ids = u64::from(self.page_tokens).saturating_mul(pages as u64);
        self.bounded = true;
    }

    /// The ceiling allows for the pages on disk, no fewer and no more.
    #[cfg(test)]
    pub(super) fn check_pages_on_disk(&self, pages: usize) {
        assert_eq!(self.disk_ids, u64::from(self.page_tokens) * pages as u64);
    }

    /// Ids the DAG holds, for the test that it is bounded.
    #[cfg(test)]
    pub(super) fn held_ids(&self) -> u64 {
        self.dag.held_ids()
    }

    /// Stage OFF, page runs. A spilled block the index still lists came
    /// back into the cache on `page`: its listing names that page now.
    pub(super) fn relist(&mut self, hash: &BlockHash, page: PageRef) {
        if let Some((node, b)) = self.owner.get(hash) {
            if let Some(entry) = self.node_blocks.get_mut(node).and_then(|l| l.get_mut(b)) {
                entry.1 = page;
            }
        }
    }

    /// The end of the planned chunk that starts at `computed`, for a request
    /// whose tokens are `total` long: its prompt, and for a preempted request
    /// what it had generated.
    pub(super) fn next_cut(&self, id: u64, computed: u32, total: u32) -> Option<u32> {
        let r = self.reqs.get(&id)?;
        Some(next_turn_cut(computed, total, self.chunk, &r.edges))
    }

    /// What block `b` of request `id` is hashed with besides its ids. Where
    /// pieces end at spans, the same ids can be computed in pieces that end
    /// at different places, and their bytes then differ, so the end of the
    /// piece that computes the block goes into its name, and through the
    /// chain into the names of all blocks after it.
    pub(super) fn block_salt<'a>(&self, id: u64, b: u32, salt: &'a [u8]) -> Cow<'a, [u8]> {
        let Some(r) = self.reqs.get(&id).filter(|_| self.turns) else {
            return Cow::Borrowed(salt);
        };
        let end = next_turn_cut(b * self.page_tokens, u32::MAX, self.chunk, &r.edges);
        Cow::Owned([salt, &end.to_le_bytes()].concat())
    }

    /// The deepest reusable prefix for request `id` whose tokens are `total`
    /// long. `cached` says whether a block is cached now on the listed page;
    /// `checkpoint` whether a recurrent checkpoint is stored at the end of a
    /// block (always true for a model with no recurrent layer).
    ///
    /// The walk goes span by span along the request's path, and takes block
    /// after block, contiguous from 0, while one is listed and cached. A
    /// block ending inside span `i` is taken from the listing of the span's
    /// own node, or else from a shared start of the span
    /// ([`Dag::shared_starts`]: a prefill-written sibling under the same
    /// parent, kind, start and salt) that shares this prompt's ids to the
    /// block's end. Such a listing names this prompt's own chain: the parent
    /// identity fixes every id before the span, the shared start the ids in
    /// it. The listing is the one its writer made (the writer rule holds),
    /// and the core re-derives the chain of every block it is given.
    /// Review N4 of DAG-2b (packet B1-DAG): the cached length is asked of
    /// every shared start, not only of the one that shares the most ids, so
    /// a start whose pages are gone does not hide a shorter one still cached;
    /// and a block listed under a sibling (whose request wrote it first) is
    /// found from a span that is a node too. The walk goes past span `i`
    /// only when the span is reusable whole; the span after the last
    /// reusable one is the last walked. The reuse point is then the deepest
    /// cut of the chunk plan that is a page edge, at or below the shared ids
    /// and below the prompt's last id, with a checkpoint for a recurrent
    /// model: a cut of both the writer's plan and this one.
    pub(super) fn lookup(
        &self,
        id: u64,
        prompt: &[TokenId],
        salt: &[u8],
        cached: impl Fn(&BlockHash, &PageRef) -> bool,
        checkpoint: impl Fn(&BlockHash) -> bool,
    ) -> Result<TypedHit, OmError> {
        let none = TypedHit { hashes: Vec::new() };
        let Some(r) = self.reqs.get(&id) else {
            return Ok(none);
        };
        let total = prompt.len() as u32;
        let hit = self.dag.lookup(&r.path)?;
        let pt = u64::from(self.page_tokens);
        let mut blocks: Vec<BlockHash> = Vec::new();
        // The end of the ids this prompt is known to share with what was
        // walked: a reusable span's end, or a shared start's.
        let mut shared_ids = 0u32;
        'spans: for (i, span) in r.spans.iter().enumerate().take(hit.reusable + 1) {
            let whole = i < hit.reusable;
            let own = whole.then(|| self.node_blocks.get(&r.path[i].id)).flatten();
            let parent = i.checked_sub(1).map(|j| r.path[j].id);
            // Asked once per span, and only when the span's own listing
            // cannot give the next block.
            let mut starts: Option<Vec<(SpanId, u32)>> = None;
            if whole {
                shared_ids = span.end;
            }
            loop {
                let b = blocks.len() as u32;
                if (u64::from(b) + 1) * pt > u64::from(span.end) {
                    break;
                }
                // A sibling's block may have been computed in another piece:
                // it is this prompt's only under the name this one gives it.
                let name = self.turns.then(|| {
                    let at = b as usize * pt as usize;
                    let ids = &prompt[at..at + pt as usize];
                    BlockManager::chain_hash(blocks.last(), ids, &self.block_salt(id, b, salt))
                });
                if let Some((h, page)) = own.and_then(|l| l.get(&b)) {
                    if cached(h, page) {
                        blocks.push(*h);
                        continue;
                    }
                }
                if starts.is_none() {
                    let s = self.dag.shared_starts(parent, span, prompt, salt)?;
                    if !whole {
                        shared_ids = s.first().map_or(span.start, |&(_, end)| end);
                    }
                    starts = Some(s);
                }
                let end = (u64::from(b) + 1) * pt;
                let found = starts
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .filter(|&&(_, shared_end)| end <= u64::from(shared_end))
                    .find_map(|(node, _)| {
                        let listed = self.node_blocks.get(node)?.get(&b)?;
                        let ours = name.is_none_or(|n| n == listed.0);
                        (ours && cached(&listed.0, &listed.1)).then_some((node, listed.0))
                    });
                match found {
                    Some((_node, h)) => {
                        #[cfg(test)]
                        if !whole || *_node != r.path[i].id {
                            self.from_sibling.set(self.from_sibling.get() + 1);
                        }
                        blocks.push(h);
                    }
                    None => break 'spans,
                }
            }
        }
        let limit = shared_ids.min(total.saturating_sub(1));
        let page_tokens = self.page_tokens;
        let cuts = std::iter::successors(Some(0), |&at| {
            let cut = next_turn_cut(at, u32::MAX, self.chunk, &r.edges);
            (cut <= limit).then_some(cut)
        });
        let cuts: Vec<u32> = cuts.skip(1).collect();
        for c in cuts.into_iter().rev() {
            if !c.is_multiple_of(page_tokens) {
                continue;
            }
            let n = (c / page_tokens) as usize;
            if n <= blocks.len() && checkpoint(&blocks[n - 1]) {
                blocks.truncate(n);
                return Ok(TypedHit { hashes: blocks });
            }
        }
        Ok(none)
    }

    /// Counts the spans a request reused (those ending at or before `ids`).
    pub(super) fn record_reuse(&mut self, id: u64, ids: u32) -> Result<(), OmError> {
        let Some(r) = self.reqs.get(&id) else {
            return Ok(());
        };
        // A shared start can end at this prompt's span end (its span is a
        // start of a longer stored one); that span is no node yet, so only
        // the spans the DAG holds are counted.
        let reusable = self.dag.lookup(&r.path)?.reusable;
        let count = r
            .path
            .iter()
            .take_while(|p| p.end <= ids)
            .count()
            .min(reusable);
        if count > 0 {
            self.dag.record_reuse(&r.path, count)?;
        }
        Ok(())
    }

    /// The span of `r` that lists its block `b`, `computed` ids into it.
    fn ends_in<'a>(&self, r: &'a ReqPath, b: u32, computed: u32) -> Option<&'a PathSpan> {
        let end = (b + 1) * self.page_tokens;
        let cut = next_turn_cut(end - 1, u32::MAX, self.chunk, &r.edges);
        r.path.iter().find(|p| p.end >= end && cut <= computed)
    }

    /// Whether [`TypedIndex::note_block`] would list a kept block.
    pub(super) fn lists(&self, id: u64, b: u32, computed: u32) -> bool {
        self.reqs
            .get(&id)
            .is_some_and(|r| self.ends_in(r, b, computed).is_some())
    }

    /// Notes that block `b` of request `id` (ids `b*pt .. (b+1)*pt`) became
    /// full. It is listed, under the span it ends in, only when `kept`: this
    /// request's own `page` was registered under `hash` just now. A block
    /// that ends past the original prompt ends in no span (the path ends at
    /// `orig_len`), so only blocks written by planned prefill are listed.
    /// Nor is a block listed whose last chunk stopped short of its cut
    /// because the prompt ended there (`computed` is where the step ended): a
    /// longer prompt would not have written it so. That needs a chunk longer
    /// than a page.
    /// A kept hash that is still listed is a fault: it was registered twice.
    pub(super) fn note_block(
        &mut self,
        id: u64,
        b: u32,
        hash: BlockHash,
        page: PageRef,
        kept: bool,
        computed: u32,
    ) -> Result<(), OmError> {
        let Some(r) = self.reqs.get(&id) else {
            return Ok(());
        };
        let Some(p) = self.ends_in(r, b, computed).filter(|_| kept) else {
            return Ok(());
        };
        if self.owner.contains_key(&hash) {
            return Err(OmError::Refused(format!(
                "typed index: a newly registered block hash is already listed (request={id} block={b})"
            )));
        }
        self.owner.insert(hash, (p.id, b));
        self.node_blocks
            .entry(p.id)
            .or_default()
            .insert(b, (hash, page));
        Ok(())
    }

    /// Inserts every span of request `id` that prefill has now passed
    /// (`computed` ids of `tokens`), then evicts nodes above the ceiling.
    pub(super) fn progress(
        &mut self,
        id: u64,
        computed: u32,
        tokens: &[TokenId],
        salt: &[u8],
    ) -> Result<(), OmError> {
        let Some(r) = self.reqs.get(&id) else {
            return Ok(());
        };
        let done = r
            .spans
            .iter()
            .take_while(|s| s.end <= computed.min(r.orig_len))
            .count();
        if done <= r.inserted {
            return Ok(());
        }
        let spans = r.spans[..done].to_vec();
        let end = spans[done - 1].end as usize;
        self.dag.insert_prompt(&spans, &tokens[..end], salt)?;
        if let Some(r) = self.reqs.get_mut(&id) {
            r.inserted = done;
        }
        // An evicted node's block list stays: it names cached pages, and the
        // node may be inserted again while they are cached.
        let ceiling = self.ceiling_ids.saturating_add(self.disk_ids);
        if self.bounded {
            // What must stay is counted over every block listed, so it is
            // counted again only when the DAG has grown by an eighth.
            let held = self.dag.held_ids();
            if held <= ceiling || held <= self.kept_ids + self.kept_ids / 8 {
                return Ok(());
            }
            let needed = self.needed();
            let ids: u64 = needed.values().map(|&n| u64::from(n)).sum();
            let key = |n: &Node| (needed.contains_key(&n.id), n.last_use);
            self.dag
                .evict_by(ceiling.max(ids), |a, b| key(a).cmp(&key(b)))?;
            self.kept_ids = self.dag.held_ids();
        } else {
            self.dag.evict(Policy::Lru, ceiling)?;
        }
        Ok(())
    }

    /// The nodes that list a block, in the cache or on disk, and their
    /// ancestors, with their lengths. There are no more of the first than
    /// such blocks, so keeping them all still bounds the DAG.
    fn needed(&self) -> BTreeMap<SpanId, u32> {
        let mut kept = BTreeMap::new();
        for id in self.node_blocks.keys() {
            let mut at = Some(*id);
            while let Some(n) = at.and_then(|id| self.dag.get(&id)) {
                if kept.insert(n.id, n.end - n.start).is_some() {
                    break;
                }
                at = n.parent;
            }
        }
        kept
    }

    /// The block lists, for tests that plant a fault in them.
    #[cfg(test)]
    pub(super) fn blocks_mut(
        &mut self,
    ) -> &mut BTreeMap<SpanId, BTreeMap<u32, (BlockHash, PageRef)>> {
        &mut self.node_blocks
    }

    /// The path of a live request, for tests that plant a fault in it.
    #[cfg(test)]
    pub(super) fn path_mut(&mut self, id: u64) -> Option<&mut Vec<PathSpan>> {
        self.reqs.get_mut(&id).map(|r| &mut r.path)
    }

    /// Blocks the lookups took from a sibling's listing so far, for tests.
    #[cfg(test)]
    pub(super) fn sibling_blocks(&self) -> u64 {
        self.from_sibling.get()
    }

    /// Live request paths, block listings, and the DAG's export, for tests.
    #[cfg(test)]
    pub(super) fn sizes(&self) -> (usize, usize, om_dag::Store) {
        (self.reqs.len(), self.owner.len(), self.dag.export())
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests of the index alone: states the core's tests cannot reach
    //! without a fault, and the eviction window between two requests.
    use super::*;

    fn sp(kind: SpanKind, start: u32, end: u32) -> Span {
        Span { kind, start, end }
    }

    /// System 0..4, document 4..12, and a user turn after it when `user`.
    fn prompt(first: u32, user: bool) -> (Vec<TokenId>, Vec<Span>) {
        let mut ids: Vec<TokenId> = (first..first + 12).collect();
        let mut spans = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 12)];
        if user {
            ids.push(99);
            spans.push(sp(SpanKind::UserTurn, 12, 13));
        }
        (ids, spans)
    }

    /// Notes the chain hashes of the first `n` blocks of `ids` for `id`.
    fn note(t: &mut TypedIndex, id: u64, ids: &[TokenId], n: u32) -> Vec<BlockHash> {
        let mut out: Vec<BlockHash> = Vec::new();
        for b in 0..n {
            let blk = &ids[(b * 4) as usize..((b + 1) * 4) as usize];
            let h = BlockManager::chain_hash(out.last(), blk, b"s");
            let page = PageRef {
                index: id as u32 * 100 + b,
                generation: 1,
            };
            t.note_block(id, b, h, page, true, 12).unwrap();
            out.push(h);
        }
        out
    }

    fn hit(t: &TypedIndex, id: u64, prompt: &[TokenId]) -> usize {
        t.lookup(id, prompt, b"s", |_, _| true, |_| true)
            .unwrap()
            .hashes
            .len()
    }

    #[test]
    fn a_gap_in_a_block_list_stops_the_reuse_before_it() {
        // Chunk 4 = page: every page edge is a cut.
        let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
        let (a, a_spans) = prompt(1, false);
        t.add(1, a_spans, &a, b"s").unwrap();
        note(&mut t, 1, &a, 3);
        t.progress(1, 12, &a, b"s").unwrap();
        let (b, b_spans) = prompt(1, true);
        t.add(2, b_spans, &b, b"s").unwrap();
        assert_eq!(hit(&t, 2, &b), 3);
        for list in t.blocks_mut().values_mut() {
            list.remove(&1);
        }
        assert_eq!(hit(&t, 2, &b), 1, "block 1 is missing: only block 0");
    }

    #[test]
    fn a_node_evicted_from_the_dag_keeps_the_listings_of_its_cached_pages() {
        // Ceiling 12 ids: one prompt's two nodes fit, two prompts' do not.
        let mut t = TypedIndex::new(6, 4, 12).unwrap();
        let (a, a_spans) = prompt(1, false);
        t.add(1, a_spans.clone(), &a, b"s").unwrap();
        note(&mut t, 1, &a, 3);
        t.progress(1, 12, &a, b"s").unwrap();
        // Request 2 holds the same path; request 1 finishes.
        t.add(2, a_spans.clone(), &a, b"s").unwrap();
        t.remove(1);
        // Another prompt evicts request 1's nodes; their pages stay cached.
        let (c, c_spans) = prompt(50, false);
        t.add(3, c_spans, &c, b"s").unwrap();
        note(&mut t, 3, &c, 3);
        t.progress(3, 12, &c, b"s").unwrap();
        assert_eq!(hit(&t, 2, &a), 0, "the nodes are gone");
        // Request 2 passes its spans: they are inserted again.
        t.progress(2, 12, &a, b"s").unwrap();
        let (d, d_spans) = prompt(1, true);
        t.add(4, d_spans, &d, b"s").unwrap();
        assert_eq!(hit(&t, 4, &d), 3, "request 1's cached pages are found");
    }

    #[test]
    fn only_a_kept_page_is_listed_and_a_forgotten_one_is_not_reused() {
        let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
        let (a, a_spans) = prompt(1, false);
        t.add(1, a_spans.clone(), &a, b"s").unwrap();
        let hs = note(&mut t, 1, &a, 3);
        t.progress(1, 12, &a, b"s").unwrap();
        // Request 2, same path: its page for block 0 was not the one kept.
        t.add(2, a_spans, &a, b"s").unwrap();
        let other = PageRef {
            index: 999,
            generation: 1,
        };
        t.note_block(2, 0, hs[0], other, false, 12).unwrap();
        // Listing the same hash again as kept is a fault.
        assert!(t.note_block(2, 0, hs[0], other, true, 12).is_err());
        let (d, d_spans) = prompt(1, true);
        t.add(3, d_spans, &d, b"s").unwrap();
        assert_eq!(hit(&t, 3, &d), 3);
        // Block 1's page leaves the cache: reuse stops before it, and stays
        // stopped even if the hash is later cached again by another writer.
        t.forget(&hs[1]);
        assert_eq!(hit(&t, 3, &d), 1);
        assert_eq!(t.sizes().1, 2);
    }

    #[test]
    fn a_span_that_differs_reuses_the_blocks_of_its_longest_shared_start() {
        // Packet DAG-2b (owner 2026-12-17). Request 1: system 0..4 and a
        // document 4..12, its three blocks listed. Request 2's document
        // differs from id `at` on: the blocks that end at or before `at` are
        // reused, at a cut of its own plan (chunk 4 = page).
        for (at, want) in [(4u32, 1usize), (5, 1), (8, 2), (11, 2)] {
            let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
            let (a, a_spans) = prompt(1, false);
            t.add(1, a_spans, &a, b"s").unwrap();
            note(&mut t, 1, &a, 3);
            t.progress(1, 12, &a, b"s").unwrap();
            let (mut b, b_spans) = prompt(1, true);
            b[at as usize] = 500;
            t.add(2, b_spans, &b, b"s").unwrap();
            assert_eq!(hit(&t, 2, &b), want, "document differs at {at}");
        }
    }

    #[test]
    fn a_shared_start_under_another_kind_salt_or_parent_is_not_reused() {
        let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
        let (a, a_spans) = prompt(1, false);
        t.add(1, a_spans, &a, b"s").unwrap();
        note(&mut t, 1, &a, 3);
        t.progress(1, 12, &a, b"s").unwrap();
        // The document differs at 10, so blocks 0 and 1 would be reused.
        let (mut b, mut b_spans) = prompt(1, true);
        b[10] = 500;
        // Another kind for the second span: only the system span's block.
        b_spans[1].kind = SpanKind::ToolResult;
        t.add(2, b_spans.clone(), &b, b"s").unwrap();
        assert_eq!(hit(&t, 2, &b), 1, "another kind");
        // Another first span (parent): nothing, since the first span is no
        // node and no first-span node shares its start (it differs at 0).
        let (mut c, c_spans) = prompt(1, true);
        c[0] = 400;
        c[10] = 500;
        t.add(3, c_spans, &c, b"s").unwrap();
        assert_eq!(hit(&t, 3, &c), 0, "another parent");
        // Another salt: the lookup is asked under it and finds nothing.
        let (mut d, d_spans) = prompt(1, true);
        d[10] = 500;
        t.add(4, d_spans, &d, b"x").unwrap();
        let h = t.lookup(4, &d, b"x", |_, _| true, |_| true).unwrap();
        assert!(h.hashes.is_empty(), "another salt");
    }

    /// System `[1, 2, 3, 4]` (block 0), then a document of eight ids
    /// (blocks 1 and 2), then a user turn `[99]` when `user`.
    fn doc(d: [u32; 8], user: bool) -> (Vec<TokenId>, Vec<Span>) {
        let mut ids: Vec<TokenId> = vec![1, 2, 3, 4];
        ids.extend(d);
        let mut spans = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 12)];
        if user {
            ids.push(99);
            spans.push(sp(SpanKind::UserTurn, 12, 13));
        }
        (ids, spans)
    }

    /// Notes blocks `0..n` of `ids` for request `id` as the core would: a
    /// block whose hash is listed already was not this request's page (the
    /// cache kept the first), every other one was. Returns the chain.
    fn note_as_core(t: &mut TypedIndex, id: u64, ids: &[TokenId], n: u32) -> Vec<BlockHash> {
        let mut out: Vec<BlockHash> = Vec::new();
        for b in 0..n {
            let blk = &ids[(b * 4) as usize..((b + 1) * 4) as usize];
            let h = BlockManager::chain_hash(out.last(), blk, b"s");
            let page = PageRef {
                index: id as u32 * 100 + b,
                generation: 1,
            };
            let kept = !t.owner.contains_key(&h);
            t.note_block(id, b, h, page, kept, 12).unwrap();
            out.push(h);
        }
        out
    }

    #[test]
    fn a_longest_shared_start_gone_from_the_cache_leaves_a_shorter_one_that_is_cached() {
        // Packet B1-DAG (review N4 of DAG-2b). X's document is d0..d7, its
        // three blocks listed. X's block 1 leaves the cache. Y's document
        // shares X's first four ids: Y finds nothing past block 0, prefills
        // block 1 again and lists it under its own node. Z's document shares
        // six ids with X and four with Y. X is the longest shared start, but
        // its block 1 is gone; Y's is cached, so Z reuses two blocks.
        let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
        let (x, x_spans) = doc([10, 11, 12, 13, 14, 15, 16, 17], false);
        t.add(1, x_spans, &x, b"s").unwrap();
        let xs = note_as_core(&mut t, 1, &x, 3);
        t.progress(1, 12, &x, b"s").unwrap();
        t.forget(&xs[1]);
        let (y, y_spans) = doc([10, 11, 12, 13, 30, 31, 32, 33], true);
        t.add(2, y_spans, &y, b"s").unwrap();
        assert_eq!(hit(&t, 2, &y), 1, "Y: X's block 1 is gone");
        let ys = note_as_core(&mut t, 2, &y, 3);
        assert_eq!(ys[1], xs[1], "the same ids, the same chain");
        t.progress(2, 13, &y, b"s").unwrap();
        let (z, z_spans) = doc([10, 11, 12, 13, 14, 15, 98, 97], true);
        t.add(3, z_spans, &z, b"s").unwrap();
        let got = t.lookup(3, &z, b"s", |_, _| true, |_| true).unwrap();
        assert_eq!(got.hashes, xs[..2].to_vec(), "Z: blocks 0 and 1, Y's");
        // A recurrent model reuses only to a stored checkpoint: none at the
        // end of block 1 leaves block 0.
        let got = t.lookup(3, &z, b"s", |_, _| true, |h| *h != xs[1]).unwrap();
        assert_eq!(got.hashes, xs[..1].to_vec(), "no checkpoint at block 1");
        // Y's block 1 not cached on its listed page: X's listing is gone
        // too, so block 0 only.
        let got = t.lookup(3, &z, b"s", |h, _| *h != xs[1], |_| true).unwrap();
        assert_eq!(got.hashes, xs[..1].to_vec(), "block 1 cached nowhere");
    }

    #[test]
    fn a_block_listed_under_a_sibling_is_found_from_a_span_that_is_a_node() {
        // X's document is d0..d7. Y's shares its first four ids, so Y reuses
        // blocks 0 and 1 (X's listings) and lists only its own block 2. Z
        // asks Y's whole document again with a user turn: Y's node is
        // reusable whole, but its listing starts at block 2; block 1 is X's,
        // found through X, a shared start of the document that shares its
        // ids up to the block's end.
        let mut t = TypedIndex::new(4, 4, 1 << 20).unwrap();
        let (x, x_spans) = doc([10, 11, 12, 13, 14, 15, 16, 17], false);
        t.add(1, x_spans, &x, b"s").unwrap();
        let xs = note_as_core(&mut t, 1, &x, 3);
        t.progress(1, 12, &x, b"s").unwrap();
        let (y, y_spans) = doc([10, 11, 12, 13, 30, 31, 32, 33], false);
        t.add(2, y_spans, &y, b"s").unwrap();
        assert_eq!(hit(&t, 2, &y), 2, "Y reuses X's blocks 0 and 1");
        let ys = note_as_core(&mut t, 2, &y, 3);
        t.progress(2, 12, &y, b"s").unwrap();
        let (z, z_spans) = doc([10, 11, 12, 13, 30, 31, 32, 33], true);
        t.add(3, z_spans, &z, b"s").unwrap();
        let got = t.lookup(3, &z, b"s", |_, _| true, |_| true).unwrap();
        assert_eq!(got.hashes, vec![xs[0], xs[1], ys[2]], "Z: all three");
        // Y's own listing of block 2 is no longer its page in the cache: it is
        // not taken (behind `forget`, which drops such a listing first).
        let got = t.lookup(3, &z, b"s", |h, _| *h != ys[2], |_| true).unwrap();
        assert_eq!(got.hashes, vec![xs[0], xs[1]], "block 2 not cached");
        // Y's block 2 leaves the cache. X lists a block 2 too, but X's
        // document parts from Z's inside it: it is not Z's chain and is not
        // taken.
        t.forget(&ys[2]);
        assert_eq!(hit(&t, 3, &z), 2, "Z: blocks 0 and 1");
    }

    #[test]
    fn inside_a_partly_shared_span_reuse_stops_at_a_chunk_edge() {
        // Chunk 8, page 4. Request 1: system 0..4, document 4..16, cut at 4,
        // 8 and 16. Request 2's document is its first eight ids, 4..12, then
        // a user turn: its own plan cuts at 12, the stored prefill did not,
        // so the reuse stops at 8.
        let mut t = TypedIndex::new(8, 4, 1 << 20).unwrap();
        let a: Vec<TokenId> = (1..17).collect();
        let a_spans = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 16)];
        t.add(1, a_spans, &a, b"s").unwrap();
        note(&mut t, 1, &a, 4);
        t.progress(1, 16, &a, b"s").unwrap();
        let mut b: Vec<TokenId> = (1..13).collect();
        b.push(99);
        let b_spans = vec![
            sp(SpanKind::System, 0, 4),
            sp(SpanKind::Document, 4, 12),
            sp(SpanKind::UserTurn, 12, 13),
        ];
        t.add(2, b_spans, &b, b"s").unwrap();
        assert_eq!(hit(&t, 2, &b), 2);
    }
}
