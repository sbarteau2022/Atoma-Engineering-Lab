//! [`ShardMemory`]: the one real [`om_harness::MemoryPort`], over the embedded
//! short-term memory of `om-memory` (packet LOOP-2, H-LIB-2).
//!
//! Provenance: written in this repository (packet LOOP-2, 2026-12-18),
//! against `om-memory`'s public API as it is on this branch (`open`,
//! `Memory::{identity, commit, recall, flush}`, `Entry::new`). No code is
//! carried from another repository.
//!
//! The store itself is behind `om-memory`'s Cargo feature `edge`, which this
//! crate forwards as its own feature `edge`. Without it [`ShardMemory::open`]
//! refuses before touching the disk and names the feature, so `om-loop`
//! refuses a run that asks for a memory at start.
//!
//! # Durability rule
//!
//! `om-memory` writes a committed entry to its shard but makes it durable
//! only at `flush` (or drop). The port flushes after every commit and before
//! it answers, so an entry the run's record names is on disk. That holds for
//! an entry already held too: the flush that should have taken it there may
//! have failed. A flush costs a synced write (about 2.4 ms on the M1, MEM-1's
//! measurement).
//!
//! The run's record never depends on the shard: every answer is kept in the
//! run's own store by digest and replay reads it from there (the loop does
//! that, not this port). Losing the shard loses what a later run can recall,
//! never what an earlier run recorded.
//!
//! # Identity
//!
//! SHA-256 over the scheme text `om-harness-model-memory-v1`, one 0x00 byte,
//! the shard's schema version (u32 little-endian), the shard's configuration
//! digest and the name the plan gives the memory (u32 little-endian length,
//! then the bytes). The directory's path is not in it: the same shard moved
//! is the same memory.

use om_harness::ir::harness_loop::{MemoryAnswer, MemoryHit};
use om_harness::{sha256, MemoryPort};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::Path;

/// Hashed first in a memory port's identity.
pub const SHARD_MEMORY_SCHEME: &str = "om-harness-model-memory-v1";

/// The embedded short-term memory, as a port.
pub struct ShardMemory {
    memory: om_memory::Memory,
    identity: Digest32,
}

impl std::fmt::Debug for ShardMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardMemory")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

/// The port identity of a shard of `identity` named `name` by a plan.
pub fn shard_memory_identity(identity: om_memory::Identity, name: &[u8]) -> Digest32 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(SHARD_MEMORY_SCHEME.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&identity.schema.to_le_bytes());
    bytes.extend_from_slice(&identity.config_digest.0);
    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
    bytes.extend_from_slice(name);
    sha256(&bytes)
}

impl ShardMemory {
    /// Opens (or makes) the shard at `dir` for the memory the plan calls
    /// `name`. Refused, naming the feature, when this build has no `edge`.
    pub fn open(dir: &Path, name: &[u8]) -> Result<ShardMemory, OmError> {
        if !cfg!(feature = "edge") {
            return Err(OmError::Refused(format!(
                "om-loop memory: this build has no memory store; rebuild om-harness-model with \
                 `--features edge` (feature=edge, dir={})",
                dir.display()
            )));
        }
        let memory = om_memory::open(dir)?;
        let identity = shard_memory_identity(memory.identity(), name);
        Ok(ShardMemory { memory, identity })
    }

    /// The entries a shard of an earlier version held, if this open gave it its
    /// ledger ([`om_memory::Memory::migrated`]).
    pub fn migrated(&self) -> Option<usize> {
        self.memory.migrated()
    }
}

impl MemoryPort for ShardMemory {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn commit(
        &mut self,
        summary: &[u8],
        receipt: Digest32,
        sources: &[Digest32],
    ) -> Result<MemoryAnswer, OmError> {
        let text = std::str::from_utf8(summary).map_err(|_| {
            OmError::Invalid(format!(
                "om-loop memory commit: the summary is not UTF-8 (bytes={})",
                summary.len()
            ))
        })?;
        let entry = om_memory::Entry::new(text, receipt, sources.to_vec())?;
        let committed = self.memory.commit(&entry)?;
        self.memory.flush()?;
        Ok(MemoryAnswer::Committed {
            entry: committed.id.0,
            content: entry.content_digest(),
            already_present: committed.already_present,
        })
    }

    fn recall(&mut self, query: &[u8], k: u32) -> Result<MemoryAnswer, OmError> {
        let text = std::str::from_utf8(query).map_err(|_| {
            OmError::Invalid(format!(
                "om-loop memory recall: the query is not UTF-8 (bytes={})",
                query.len()
            ))
        })?;
        let answer = self.memory.recall(text, k as usize)?;
        let hits = answer
            .hits()
            .iter()
            .map(|hit| MemoryHit {
                entry: hit.id.0,
                receipt: hit.entry.receipt(),
                text: hit.entry.summary().as_bytes().to_vec(),
            })
            .collect();
        Ok(MemoryAnswer::Recalled {
            answer: answer.digest(),
            hits,
        })
    }
}
