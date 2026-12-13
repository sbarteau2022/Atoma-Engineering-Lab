//! Exact-prefix block index and page refcounts (scheduler side).
//! Evidence label: PROPOSED (first-draft structure; nothing qualified).
//!
//! The C++ engine owns page memory; this module only tracks which device page
//! holds which full block of a token prefix, and how many live sequences
//! reference each page, so the policy layer knows what may be evicted.
//!
//! Reuse is exact-prefix only. A block's identity is a chain hash over every
//! token before it, so two blocks match only when their whole prefixes match.
//! There is no reuse across different prefixes: RoPE positions and causal
//! attention state bind a page's K/V to the exact prefix that produced it.
//! Eviction policies (`policy.rs`) change placement and eviction, never what
//! is reusable.
//!
//! Only complete `page_tokens`-sized blocks are hashed and cached; a partial
//! tail block is never cached because it will still be written to.

use super::abi;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

/// SHA-256 chain hash identifying one full block and its entire prefix.
pub type BlockHash = [u8; 32];

/// Domain separator mixed into every chain hash.
const CHAIN_DOMAIN: &[u8] = b"rt-block-v1";

/// `ceil((context_len + query_len) / page_tokens)` computed in u64.
///
/// Callers validate inputs: the result saturates at `u32::MAX` when it does
/// not fit, and `page_tokens == 0` (invalid pool shape) returns `u32::MAX`,
/// a count no allocator can satisfy.
pub fn pages_needed(context_len: u32, query_len: u32, page_tokens: u32) -> u32 {
    if page_tokens == 0 {
        return u32::MAX;
    }
    let span = u64::from(context_len) + u64::from(query_len);
    let pt = u64::from(page_tokens);
    let n = span / pt + u64::from(span % pt != 0);
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Key for ordered iteration: (index, generation).
fn key(page: abi::rt_page_ref) -> (u32, u32) {
    (page.index, page.generation)
}

#[derive(Clone, Copy, Debug, Default)]
struct PageEntry {
    refcount: u32,
    hash: Option<BlockHash>,
}

/// Exact-prefix chain-hash index plus per-page refcounts and built-in
/// [`VisionFeatureCache`] for GPU-resident `rt_embed_ref` handles.
#[derive(Clone, Debug)]
pub struct BlockManager {
    page_tokens: u32,
    by_hash: HashMap<BlockHash, abi::rt_page_ref>,
    /// Every page known to the manager, ordered by (index, generation).
    pages: BTreeMap<(u32, u32), PageEntry>,
    /// Built-in LRU/refcounted cache for `rt_embed_ref` vision feature handles.
    pub features: VisionFeatureCache,
}

impl BlockManager {
    /// `page_tokens` must match the engine pool. With `page_tokens == 0`
    /// no block is ever complete, so `lookup_prefix` always returns empty.
    pub fn new(page_tokens: u32) -> Self {
        Self {
            page_tokens,
            by_hash: HashMap::new(),
            pages: BTreeMap::new(),
            features: VisionFeatureCache::new(),
        }
    }

    /// `SHA-256(parent or [0u8; 32] || b"rt-block-v1" || (extra.len() as u64) LE
    ///  || extra || each token as u32 LE)`.
    ///
    /// `extra` carries anything else that changes the block's K/V (model or
    /// adapter identity, multimodal content hashes); it is length-prefixed so
    /// `extra` and tokens cannot alias.
    pub fn chain_hash(parent: Option<&BlockHash>, tokens: &[u32], extra: &[u8]) -> BlockHash {
        let mut h = Sha256::new();
        h.update(parent.copied().unwrap_or([0u8; 32]));
        h.update(CHAIN_DOMAIN);
        h.update((extra.len() as u64).to_le_bytes());
        h.update(extra);
        for t in tokens {
            h.update(t.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Longest run of cached full blocks at the start of `tokens`, in order.
    ///
    /// Walks complete `page_tokens`-sized blocks only (a partial tail is never
    /// looked up) and stops at the first miss: a hit after a miss is not
    /// usable because its prefix is not resident.
    pub fn lookup_prefix(&self, tokens: &[u32], extra: &[u8]) -> Vec<(BlockHash, abi::rt_page_ref)> {
        let mut out = Vec::new();
        if self.page_tokens == 0 {
            return out;
        }
        let mut parent: Option<BlockHash> = None;
        for block in tokens.chunks_exact(self.page_tokens as usize) {
            let h = Self::chain_hash(parent.as_ref(), block, extra);
            match self.by_hash.get(&h) {
                Some(&page) => out.push((h, page)),
                None => break,
            }
            parent = Some(h);
        }
        out
    }

    /// Record that `page` holds the full block identified by `hash`.
    ///
    /// First registration wins: if `hash` is already mapped (to any page), or
    /// `page` already holds a different hash, the call returns without any
    /// change. The page's refcount is not touched (a new page starts at 0).
    pub fn register_full_block(&mut self, hash: BlockHash, page: abi::rt_page_ref) {
        if self.by_hash.contains_key(&hash) {
            return;
        }
        let entry = self.pages.entry(key(page)).or_default();
        if entry.hash.is_some() {
            return;
        }
        entry.hash = Some(hash);
        self.by_hash.insert(hash, page);
    }

    /// Add one reference to `page` (a sequence's block table now names it).
    /// Unknown pages become known with refcount 1. Saturates at `u32::MAX`.
    pub fn acquire(&mut self, page: abi::rt_page_ref) {
        let entry = self.pages.entry(key(page)).or_default();
        entry.refcount = entry.refcount.saturating_add(1);
    }

    /// Drop one reference to `page`.
    ///
    /// Releasing a page whose refcount is already 0, or a page the manager
    /// does not know, is a no-op and never panics (in debug builds too), so a
    /// double release in teardown cannot abort the scheduler. Such a call is
    /// still a scheduler bug.
    pub fn release(&mut self, page: abi::rt_page_ref) {
        if let Some(entry) = self.pages.get_mut(&key(page)) {
            entry.refcount = entry.refcount.saturating_sub(1);
        }
    }

    /// Current refcount; 0 for unknown pages.
    pub fn refcount(&self, page: abi::rt_page_ref) -> u32 {
        self.pages.get(&key(page)).map_or(0, |e| e.refcount)
    }

    /// Known pages with refcount 0, ordered by (index, generation), with the
    /// block hash each holds (None for pages never registered as full).
    pub fn evictable(&self) -> Vec<(Option<BlockHash>, abi::rt_page_ref)> {
        self.pages
            .iter()
            .filter(|(_, e)| e.refcount == 0)
            .map(|(&(index, generation), e)| (e.hash, abi::rt_page_ref { index, generation }))
            .collect()
    }

    /// Remove `page` from the hash index and refcounts (after the engine
    /// freed or spilled it; its ref is stale from then on). Unknown pages
    /// are ignored.
    pub fn forget(&mut self, page: abi::rt_page_ref) {
        if let Some(entry) = self.pages.remove(&key(page)) {
            if let Some(h) = entry.hash {
                if self.by_hash.get(&h) == Some(&page) {
                    self.by_hash.remove(&h);
                }
            }
        }
    }
}

/// SHA-256 content digest identifying one cached vision/embedding feature slot.
pub type FeatureHash = [u8; 32];

#[derive(Clone, Copy, Debug, Default)]
struct FeatureEntry {
    rows: u32,
    refcount: u32,
    last_access: u64,
    hash: Option<FeatureHash>,
}

/// Refcounted, LRU-evictable cache of GPU-resident `rt_embed_ref` handles.
#[derive(Clone, Debug, Default)]
pub struct VisionFeatureCache {
    tick: u64,
    by_hash: HashMap<FeatureHash, abi::rt_embed_ref>,
    entries: BTreeMap<(u32, u32), FeatureEntry>,
}

impl VisionFeatureCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn embed_key(embed: abi::rt_embed_ref) -> (u32, u32) {
        (embed.index, embed.generation)
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    /// Register `embed` holding `rows` rows for `hash` (first registration wins).
    pub fn register(&mut self, hash: FeatureHash, embed: abi::rt_embed_ref, rows: u32) {
        if self.by_hash.contains_key(&hash) {
            return;
        }
        let t = self.bump_tick();
        let entry = self.entries.entry(Self::embed_key(embed)).or_default();
        if entry.hash.is_some() {
            return;
        }
        entry.hash = Some(hash);
        entry.rows = rows;
        entry.last_access = t;
        self.by_hash.insert(hash, embed);
    }

    /// Look up cached `(embed, rows)` by content digest and refresh its LRU tick.
    pub fn lookup(&mut self, hash: &FeatureHash) -> Option<(abi::rt_embed_ref, u32)> {
        let embed = *self.by_hash.get(hash)?;
        let t = self.bump_tick();
        let entry = self.entries.get_mut(&Self::embed_key(embed))?;
        entry.last_access = t;
        Some((embed, entry.rows))
    }

    /// Increment refcount when a turn/sequence uses `embed`.
    pub fn acquire(&mut self, embed: abi::rt_embed_ref) {
        let t = self.bump_tick();
        let entry = self.entries.entry(Self::embed_key(embed)).or_default();
        entry.refcount = entry.refcount.saturating_add(1);
        entry.last_access = t;
    }

    /// Decrement refcount when a turn/sequence finishes using `embed`.
    pub fn release(&mut self, embed: abi::rt_embed_ref) {
        if let Some(entry) = self.entries.get_mut(&Self::embed_key(embed)) {
            entry.refcount = entry.refcount.saturating_sub(1);
        }
    }

    pub fn refcount(&self, embed: abi::rt_embed_ref) -> u32 {
        self.entries.get(&Self::embed_key(embed)).map_or(0, |e| e.refcount)
    }

    /// All refcount-0 entries ordered least-recently-used first.
    pub fn evictable_lru(&self) -> Vec<(Option<FeatureHash>, abi::rt_embed_ref)> {
        let mut cands: Vec<(u64, u32, u32, Option<FeatureHash>)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.refcount == 0)
            .map(|(&(index, generation), e)| (e.last_access, index, generation, e.hash))
            .collect();
        cands.sort_unstable_by_key(|&(t, i, g, _)| (t, i, g));
        cands
            .into_iter()
            .map(|(_, index, generation, hash)| (hash, abi::rt_embed_ref { index, generation }))
            .collect()
    }

    /// Pick and forget the single least-recently-used refcount-0 handle.
    pub fn evict_lru(&mut self) -> Option<(Option<FeatureHash>, abi::rt_embed_ref)> {
        let victim = self.evictable_lru().into_iter().next()?;
        self.forget(victim.1);
        Some(victim)
    }

    /// Remove `embed` from the cache after freeing it on the engine.
    pub fn forget(&mut self, embed: abi::rt_embed_ref) {
        if let Some(entry) = self.entries.remove(&Self::embed_key(embed)) {
            if let Some(h) = entry.hash {
                if self.by_hash.get(&h) == Some(&embed) {
                    self.by_hash.remove(&h);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pg(index: u32) -> abi::rt_page_ref {
        abi::rt_page_ref { index, generation: 1 }
    }

    /// Register every full block of `tokens` on pages starting at `first`.
    fn register_all(bm: &mut BlockManager, tokens: &[u32], extra: &[u8], first: u32) -> Vec<BlockHash> {
        let mut parent: Option<BlockHash> = None;
        let mut hashes = Vec::new();
        for (k, block) in tokens.chunks_exact(bm.page_tokens as usize).enumerate() {
            let h = BlockManager::chain_hash(parent.as_ref(), block, extra);
            bm.register_full_block(h, pg(first + k as u32));
            hashes.push(h);
            parent = Some(h);
        }
        hashes
    }

    #[test]
    fn pages_needed_rounds_up_in_u64() {
        assert_eq!(pages_needed(0, 1, 4), 1);
        assert_eq!(pages_needed(4, 0, 4), 1);
        assert_eq!(pages_needed(4, 1, 4), 2);
        assert_eq!(pages_needed(0, 0, 4), 0);
        // (2^33 - 2) / 2^31 rounds up to 4; the sum overflows u32 but not u64.
        assert_eq!(pages_needed(u32::MAX, u32::MAX, 1 << 31), 4);
        assert_eq!(pages_needed(u32::MAX, u32::MAX, 1), u32::MAX);
        assert_eq!(pages_needed(1, 1, 0), u32::MAX);
    }

    #[test]
    fn identical_prefixes_share_hashes() {
        let t: Vec<u32> = (0..8).collect();
        let a = BlockManager::chain_hash(None, &t[..4], b"m");
        let b = BlockManager::chain_hash(None, &t[..4], b"m");
        assert_eq!(a, b);
        assert_eq!(
            BlockManager::chain_hash(Some(&a), &t[4..], b"m"),
            BlockManager::chain_hash(Some(&b), &t[4..], b"m")
        );
        // Parent None is the same as an all-zero parent.
        assert_eq!(a, BlockManager::chain_hash(Some(&[0u8; 32]), &t[..4], b"m"));
    }

    #[test]
    fn extra_or_one_token_changes_all_later_hashes() {
        let t: Vec<u32> = (0..12).collect();
        let mut u = t.clone();
        u[1] = 99;
        let mut bm_t = BlockManager::new(4);
        let mut bm_u = BlockManager::new(4);
        let mut bm_x = BlockManager::new(4);
        let ht = register_all(&mut bm_t, &t, b"", 0);
        let hu = register_all(&mut bm_u, &u, b"", 0);
        let hx = register_all(&mut bm_x, &t, b"x", 0);
        for k in 0..3 {
            assert_ne!(ht[k], hu[k], "block {k}");
            assert_ne!(ht[k], hx[k], "block {k}");
        }
        // A difference only in block 1 leaves block 0 shared.
        let mut v = t.clone();
        v[5] = 99;
        let hv = register_all(&mut BlockManager::new(4), &v, b"", 0);
        assert_eq!(ht[0], hv[0]);
        assert_ne!(ht[1], hv[1]);
        assert_ne!(ht[2], hv[2]);
        // Length prefix: extra bytes cannot be confused with token bytes.
        assert_ne!(
            BlockManager::chain_hash(None, &[1], &[]),
            BlockManager::chain_hash(None, &[], &1u32.to_le_bytes())
        );
    }

    #[test]
    fn lookup_returns_longest_consecutive_hit_run() {
        let t: Vec<u32> = (0..16).collect();
        let mut bm = BlockManager::new(4);
        let h = register_all(&mut bm, &t, b"", 10);
        let hits = bm.lookup_prefix(&t, b"");
        assert_eq!(hits, vec![(h[0], pg(10)), (h[1], pg(11)), (h[2], pg(12)), (h[3], pg(13))]);
        // A diverging request reuses only the shared leading blocks.
        let mut u = t.clone();
        u[9] = 77;
        assert_eq!(bm.lookup_prefix(&u, b"").len(), 2);
        // Different extra: nothing reused.
        assert!(bm.lookup_prefix(&t, b"other").is_empty());
        // A hole stops the run even if later blocks are cached.
        bm.forget(pg(11));
        assert_eq!(bm.lookup_prefix(&t, b""), vec![(h[0], pg(10))]);
    }

    #[test]
    fn partial_tail_block_not_cached() {
        let t: Vec<u32> = (0..6).collect();
        let mut bm = BlockManager::new(4);
        let h = register_all(&mut bm, &t, b"", 0);
        assert_eq!(h.len(), 1);
        assert_eq!(bm.lookup_prefix(&t, b"").len(), 1);
        assert_eq!(bm.lookup_prefix(&t[..3], b"").len(), 0);
        assert!(BlockManager::new(0).lookup_prefix(&t, b"").is_empty());
    }

    #[test]
    fn first_registration_wins() {
        let mut bm = BlockManager::new(4);
        let h = BlockManager::chain_hash(None, &[1, 2, 3, 4], b"");
        let g = BlockManager::chain_hash(None, &[5, 6, 7, 8], b"");
        bm.register_full_block(h, pg(1));
        bm.register_full_block(h, pg(2));
        assert_eq!(bm.lookup_prefix(&[1, 2, 3, 4], b""), vec![(h, pg(1))]);
        // Page 1 already holds h; a second hash on it is ignored.
        bm.register_full_block(g, pg(1));
        assert!(bm.lookup_prefix(&[5, 6, 7, 8], b"").is_empty());
    }

    #[test]
    fn refcount_lifecycle() {
        let mut bm = BlockManager::new(4);
        let p = pg(3);
        assert_eq!(bm.refcount(p), 0);
        bm.acquire(p);
        bm.acquire(p);
        assert_eq!(bm.refcount(p), 2);
        assert!(bm.evictable().is_empty());
        bm.release(p);
        assert_eq!(bm.refcount(p), 1);
        bm.release(p);
        assert_eq!(bm.refcount(p), 0);
        assert_eq!(bm.evictable(), vec![(None, p)]);
        // Release below zero and release of an unknown page are no-ops.
        bm.release(p);
        bm.release(pg(42));
        assert_eq!(bm.refcount(p), 0);
        assert_eq!(bm.evictable(), vec![(None, p)]);
        bm.forget(p);
        assert!(bm.evictable().is_empty());
        assert_eq!(bm.refcount(p), 0);
    }

    #[test]
    fn evictable_ordered_by_page_index_with_hashes() {
        let mut bm = BlockManager::new(4);
        let h = BlockManager::chain_hash(None, &[1, 2, 3, 4], b"");
        for i in [9, 2, 7, 5] {
            bm.acquire(pg(i));
        }
        bm.register_full_block(h, pg(7));
        for i in [9, 7, 2] {
            bm.release(pg(i));
        }
        assert_eq!(bm.evictable(), vec![(None, pg(2)), (Some(h), pg(7)), (None, pg(9))]);
        // forget removes the hash from the index too.
        bm.forget(pg(7));
        assert!(bm.lookup_prefix(&[1, 2, 3, 4], b"").is_empty());
        assert_eq!(bm.evictable(), vec![(None, pg(2)), (None, pg(9))]);
    }

    #[test]
    fn vision_feature_cache_refcount_and_lru() {
        let mut bm = BlockManager::new(4);
        let e0 = abi::rt_embed_ref { index: 0, generation: 1 };
        let e1 = abi::rt_embed_ref { index: 1, generation: 1 };
        let h0 = [0xAA; 32];
        let h1 = [0xBB; 32];

        bm.features.register(h0, e0, 12);
        bm.features.register(h1, e1, 8);
        assert_eq!(bm.features.lookup(&h0), Some((e0, 12)));
        assert_eq!(bm.features.lookup(&h1), Some((e1, 8)));

        // Touch h0 so e1 becomes the LRU victim.
        assert_eq!(bm.features.lookup(&h0), Some((e0, 12)));
        assert_eq!(bm.features.evictable_lru(), vec![(Some(h1), e1), (Some(h0), e0)]);

        // Pin e1 via refcount; only e0 is evictable.
        bm.features.acquire(e1);
        assert_eq!(bm.features.refcount(e1), 1);
        assert_eq!(bm.features.evict_lru(), Some((Some(h0), e0)));
        assert!(bm.features.lookup(&h0).is_none());
        assert!(bm.features.evict_lru().is_none());

        bm.features.release(e1);
        assert_eq!(bm.features.evict_lru(), Some((Some(h1), e1)));
    }
}
