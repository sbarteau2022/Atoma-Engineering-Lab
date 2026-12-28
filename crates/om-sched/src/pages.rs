//! Exact-prefix block index and page reference counts.
//!
//! Provenance: `sandbox/scheduler/src/rt/pages.rs` at commit e2ef7dc524,
//! `BlockManager` (lines 55-190; each function below names its own lines). The block
//! identity is carried byte for byte: changing the domain string or the
//! hashed layout invalidates every persisted block. Changed: `by_hash` is a
//! `BTreeMap`, not a `HashMap` (no hash-ordered container in the decision
//! path); the built-in vision feature cache is not carried, because nothing
//! in the scheduler core reads it and a continuous-input cache is not a
//! scheduling decision.
//!
//! The engine owns page memory. This module tracks which page holds which
//! full block of a token prefix and how many live sequences name each page.
//! Reuse is exact-prefix only: a block's identity is a chain hash over every
//! token before it, so two blocks match only when their whole prefixes match.
//! Only complete `page_tokens`-sized blocks are hashed; a partial tail is
//! never cached, because it will still be written to.

use crate::abi::PageRef;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// SHA-256 chain hash identifying one full block and its entire prefix.
pub type BlockHash = [u8; 32];

/// Domain separator mixed into every chain hash (persisted identity).
const CHAIN_DOMAIN: &[u8] = b"rt-block-v1";

/// Key for ordered iteration: `(index, generation)`. Source `key`, `pages.rs:44`.
pub(crate) fn key(page: PageRef) -> (u32, u32) {
    (page.index, page.generation)
}

#[derive(Clone, Copy, Debug, Default)]
struct PageEntry {
    refcount: u32,
    hash: Option<BlockHash>,
}

/// Exact-prefix chain-hash index plus per-page reference counts.
#[derive(Clone, Debug)]
pub struct BlockManager {
    page_tokens: u32,
    by_hash: BTreeMap<BlockHash, PageRef>,
    /// Every page known to the manager, ordered by `(index, generation)`.
    pages: BTreeMap<(u32, u32), PageEntry>,
}

impl BlockManager {
    /// Source `BlockManager::new`, `pages.rs:69`. `page_tokens` must match the engine pool. With `page_tokens == 0` no
    /// block is ever complete, so `lookup_prefix` always returns empty.
    pub fn new(page_tokens: u32) -> Self {
        Self {
            page_tokens,
            by_hash: BTreeMap::new(),
            pages: BTreeMap::new(),
        }
    }

    /// Source `BlockManager::chain_hash`, `pages.rs:84`.
    ///
    /// `SHA-256(parent or [0u8; 32] || b"rt-block-v1" || (extra.len() as u64) LE
    ///  || extra || each token as u32 LE)`.
    ///
    /// `extra` carries anything else that changes the block's K/V (model or
    /// adapter identity). It is length-prefixed so `extra` and tokens cannot
    /// alias.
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

    /// Source `lookup_prefix`, `pages.rs:101`. The longest run of cached full blocks at the start of `tokens`, in
    /// order. Walks complete blocks only and stops at the first miss: a hit
    /// after a miss is not usable, because its prefix is not resident.
    pub fn lookup_prefix(&self, tokens: &[u32], extra: &[u8]) -> Vec<(BlockHash, PageRef)> {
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

    /// The page that holds block `hash`.
    pub fn page_of(&self, hash: &BlockHash) -> Option<PageRef> {
        self.by_hash.get(hash).copied()
    }

    /// The block `page` holds.
    pub fn hash_of(&self, page: PageRef) -> Option<BlockHash> {
        self.pages.get(&key(page)).and_then(|e| e.hash)
    }

    /// Every block with its page, in hash order.
    pub fn cached(&self) -> impl Iterator<Item = (BlockHash, PageRef)> + '_ {
        self.by_hash.iter().map(|(h, p)| (*h, *p))
    }

    /// Source `register_full_block`, `pages.rs:123`. Records that `page` holds the full block identified by `hash`. First
    /// registration wins: if `hash` is already mapped, or `page` already holds
    /// a different hash, nothing changes. The refcount is not touched.
    pub fn register_full_block(&mut self, hash: BlockHash, page: PageRef) {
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

    /// Source `acquire`, `pages.rs:137`. Adds one reference to `page`. Unknown pages become known with count 1.
    pub fn acquire(&mut self, page: PageRef) {
        let entry = self.pages.entry(key(page)).or_default();
        entry.refcount = entry.refcount.saturating_add(1);
    }

    /// Source `release`, `pages.rs:148`. Drops one reference to `page`. Releasing a page at 0, or an unknown
    /// page, changes nothing and never panics; such a call is still a
    /// scheduler bug, which `check_conservation` and the tests are there to
    /// find.
    pub fn release(&mut self, page: PageRef) {
        if let Some(entry) = self.pages.get_mut(&key(page)) {
            entry.refcount = entry.refcount.saturating_sub(1);
        }
    }

    #[cfg(test)]
    /// Source `refcount`, `pages.rs:155`. Current refcount; 0 for unknown pages.
    pub(crate) fn refcount(&self, page: PageRef) -> u32 {
        self.pages.get(&key(page)).map_or(0, |e| e.refcount)
    }

    /// Source `evictable`, `pages.rs:161`. Known pages with refcount 0 in `(index, generation)` order, each with
    /// the block hash it holds.
    pub(crate) fn evictable(&self) -> Vec<(Option<BlockHash>, PageRef)> {
        self.pages
            .iter()
            .filter(|(_, e)| e.refcount == 0)
            .map(|(&(index, generation), e)| (e.hash, PageRef { index, generation }))
            .collect()
    }

    /// Added here (not in the source): how many known pages have refcount 0,
    /// without building the list `evictable` builds (finding F20, the part
    /// that is cheap to avoid).
    pub fn evictable_count(&self) -> usize {
        self.pages.values().filter(|e| e.refcount == 0).count()
    }

    /// Source `forget`, `pages.rs:172`. Removes `page` from the hash index and the refcounts (after the engine
    /// freed or spilled it). Unknown pages are ignored.
    pub fn forget(&mut self, page: PageRef) {
        if let Some(entry) = self.pages.remove(&key(page)) {
            if let Some(h) = entry.hash {
                if self.by_hash.get(&h) == Some(&page) {
                    self.by_hash.remove(&h);
                }
            }
        }
    }
}

/// Packet SV-2, ONE_MIND.md §8.4.9.
/// Each entry is one layer group's hit, in pages: the matched page prefix for
/// the page group, the deepest stored checkpoint for the recurrent group.
/// `None` is a group with no checkpoint and contributes 0. The prefix hit is
/// the minimum. No groups is 0.
pub(crate) fn prefix_hit_pages(groups: &[Option<u32>]) -> u32 {
    groups.iter().map(|g| g.unwrap_or(0)).min().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chain hash is pinned to the source's layout. The expected digest
    /// was produced by an independent Python implementation of the documented
    /// layout (`sha256(parent32 || "rt-block-v1" || len(extra) u64 LE || extra
    /// || tokens u32 LE)`), not by this crate.
    #[test]
    fn chain_hash_layout_is_the_persisted_identity() {
        let h0 = BlockManager::chain_hash(None, &[1, 2, 3, 4], b"test");
        let hex: String = h0.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, CHAIN_GOLDEN_0, "root block");
        let h1 = BlockManager::chain_hash(Some(&h0), &[5, 6, 7, 8], b"test");
        let hex: String = h1.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, CHAIN_GOLDEN_1, "child block");
        assert_ne!(
            BlockManager::chain_hash(None, &[1, 2, 3, 4], b"other"),
            h0,
            "the salt is part of the identity"
        );
    }

    const CHAIN_GOLDEN_0: &str = "3da6af042a24925ef520a0d0e87fe9049248c29419f5ea6a94e8d23d18531ddd";
    const CHAIN_GOLDEN_1: &str = "0a43623781a55cc2ded6276c96f3cb0f60d3d13a9e9f3e08e679dfb0cfa40b55";

    #[test]
    fn lookup_stops_at_the_first_miss_and_forget_unindexes() {
        let mut m = BlockManager::new(4);
        let a = PageRef {
            index: 0,
            generation: 1,
        };
        let b = PageRef {
            index: 1,
            generation: 1,
        };
        let h0 = BlockManager::chain_hash(None, &[1, 2, 3, 4], b"s");
        let h1 = BlockManager::chain_hash(Some(&h0), &[5, 6, 7, 8], b"s");
        m.register_full_block(h0, a);
        m.register_full_block(h1, b);
        let toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9];
        assert_eq!(m.lookup_prefix(&toks, b"s").len(), 2);
        m.forget(a);
        assert!(
            m.lookup_prefix(&toks, b"s").is_empty(),
            "no hit after a miss"
        );
        m.acquire(b);
        m.release(b);
        m.release(b);
        assert_eq!(m.refcount(b), 0, "release at zero is a no-op");
        assert_eq!(m.evictable_count(), 1);
    }

    #[test]
    fn refcount_returns_the_acquired_count() {
        let mut m = BlockManager::new(4);
        let p = PageRef {
            index: 0,
            generation: 1,
        };
        m.acquire(p);
        m.acquire(p);
        assert_eq!(m.refcount(p), 2, "refcount must reflect acquisitions");
        m.release(p);
        assert_eq!(m.refcount(p), 1, "release must decrement the count");
    }

    #[test]
    fn prefix_hit_is_the_minimum_across_groups_and_a_missing_group_is_zero() {
        assert_eq!(super::prefix_hit_pages(&[]), 0);
        assert_eq!(super::prefix_hit_pages(&[None]), 0);
        assert_eq!(super::prefix_hit_pages(&[Some(4), None]), 0);
        assert_eq!(super::prefix_hit_pages(&[Some(5), Some(2), Some(9)]), 2);
        assert_eq!(super::prefix_hit_pages(&[Some(0), Some(3)]), 0);
    }
}
