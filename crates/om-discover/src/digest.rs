//! The identity of a checkpoint's weights: one SHA-256 over every tensor's
//! name, element type, shape, byte length and data.
//!
//! `manifest_fingerprint` hashes configuration bytes, file names and file
//! sizes only (audit finding D13), so two different sets of weights can share
//! it. This digest is what a persistent store can key on (ONE_MIND.md
//! §3.4.5).
//!
//! Provenance: ours; the source has no weights digest. First submitted by
//! another agent, then rewritten after review: the submitted form hashed
//! tensor data only, per file, and gave a checkpoint with no weight file the
//! hash of nothing (`evidence/review/weights-digest-R15.txt`).
//!
//! The scheme, `om-weights-digest-v1`. Every integer is a u64, little-endian.
//!
//! ```text
//! SHA-256(
//!   "om-weights-digest-v1" 0x00
//!   tensor_count
//!   for each tensor of the checkpoint, all weight files together,
//!   in byte order of name:
//!     len(name) name  len(dtype) dtype  rank dim[0] .. dim[rank-1]
//!     data_bytes data
//! )
//! ```
//!
//! What it binds: which tensors there are, what each is called, its element
//! type, its shape and its bytes. What it leaves out on purpose: which file a
//! tensor is in, the order of entries in a header, and `__metadata__`. The
//! same weights split over a different number of files have the same digest.
//! A change to the scheme takes a new tag, so an old digest can never be
//! mistaken for a new one.

use crate::cfg::refuse;
use crate::checkpoint::Checkpoint;
use crate::safetensors::{parse_header, Tensor};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// The tag hashed first; it names the scheme.
pub const WEIGHTS_DIGEST_SCHEME: &str = "om-weights-digest-v1";

const CHUNK: usize = 1 << 20;

fn put(hasher: &mut Sha256, n: u64) {
    hasher.update(n.to_le_bytes());
}

fn put_text(hasher: &mut Sha256, text: &str) {
    put(hasher, text.len() as u64);
    hasher.update(text.as_bytes());
}

impl Checkpoint {
    /// The digest of this checkpoint's weights under `om-weights-digest-v1`.
    /// Reads every byte of tensor data, so nothing calls it unasked.
    ///
    /// Refuses a checkpoint with no tensor to identify, a tensor name that
    /// occurs in two files, and a weight file whose size or header is not
    /// what discovery read. A same-length edit of the header is a different
    /// file: size and header length alone do not make it the same one.
    pub fn weights_digest(&self) -> Result<[u8; 32], OmError> {
        let order = self.ordered_tensors()?;
        let mut files = self.verified_shard_files()?;
        self.hash_ordered_tensors(&order, &mut files)
    }

    /// The tensors of every shard, in byte order of name, with the checks
    /// that there is at least one shard, at least one tensor, and no name
    /// shared by two files.
    fn ordered_tensors(&self) -> Result<Vec<(usize, &Tensor)>, OmError> {
        if self.shards.is_empty() {
            return Err(refuse(
                "weights_digest",
                "the checkpoint has no weight file, so there are no weights to identify",
                format!("dir={}", self.dir.display()),
            ));
        }
        let mut order: Vec<(usize, &Tensor)> = self
            .shards
            .iter()
            .enumerate()
            .flat_map(|(at, shard)| shard.header.tensors.iter().map(move |t| (at, t)))
            .collect();
        order.sort_by(|a, b| a.1.name.as_bytes().cmp(b.1.name.as_bytes()));
        if order.is_empty() {
            return Err(refuse(
                "weights_digest",
                "the checkpoint's weight files hold no tensor, so there are no weights to identify",
                format!(
                    "dir={}, weight_files={}",
                    self.dir.display(),
                    self.shards.len()
                ),
            ));
        }
        if let Some(pair) = order.windows(2).find(|w| w[0].1.name == w[1].1.name) {
            return Err(refuse(
                "weights_digest",
                "a tensor name occurs in two weight files",
                format!(
                    "name={:?}, files={:?} and {:?}",
                    pair[0].1.name, self.shards[pair[0].0].name, self.shards[pair[1].0].name
                ),
            ));
        }
        Ok(order)
    }

    /// Open every weight file and check that it is still the file discovery
    /// read: same size, same header length, and a header that parses to the
    /// stored one.
    fn verified_shard_files(&self) -> Result<Vec<(File, String)>, OmError> {
        let mut files = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let path = self.dir.join(&shard.name);
            let shown = path.display().to_string();
            let io = |what: &str, e: std::io::Error| {
                refuse(
                    "weights_digest",
                    &format!("cannot {what} a weight file"),
                    format!("path={shown}, error=\"{e}\""),
                )
            };
            let mut file = File::open(&path).map_err(|e| io("open", e))?;
            let file_bytes = file.metadata().map_err(|e| io("stat", e))?.len();
            let mut length = [0u8; 8];
            file.read_exact(&mut length)
                .map_err(|e| io("read the header length of", e))?;
            let header_bytes = u64::from_le_bytes(length);
            if file_bytes != shard.file_bytes || header_bytes != shard.header.header_bytes {
                return Err(refuse(
                    "weights_digest",
                    "a weight file is not the file whose header discovery read",
                    format!(
                        "path={shown}, file_bytes={file_bytes}, discovered_file_bytes={}, \
                         header_bytes={header_bytes}, discovered_header_bytes={}",
                        shard.file_bytes, shard.header.header_bytes
                    ),
                ));
            }
            let mut header = vec![0u8; header_bytes as usize];
            file.read_exact(&mut header)
                .map_err(|e| io("read the header of", e))?;
            // The same checks discovery used. A header that still parses, but
            // is not the one discovery stored, would otherwise be hashed
            // under the old names.
            let parsed = parse_header(&shown, file_bytes, &header)?;
            if parsed != shard.header {
                return Err(refuse(
                    "weights_digest",
                    "a weight file is not the file whose header discovery read",
                    format!(
                        "path={shown}, file_bytes={file_bytes}, header_bytes={header_bytes}, \
                         header_matches=false"
                    ),
                ));
            }
            files.push((file, shown));
        }
        Ok(files)
    }

    /// Hash the scheme tag, the tensor count, and every tensor's metadata and
    /// data bytes, in `order`.
    fn hash_ordered_tensors(
        &self,
        order: &[(usize, &Tensor)],
        files: &mut [(File, String)],
    ) -> Result<[u8; 32], OmError> {
        let mut hasher = Sha256::new();
        hasher.update(WEIGHTS_DIGEST_SCHEME.as_bytes());
        hasher.update([0u8]);
        put(&mut hasher, order.len() as u64);
        let mut buf = vec![0u8; CHUNK];
        for (at, tensor) in order {
            put_text(&mut hasher, &tensor.name);
            put_text(&mut hasher, &tensor.dtype);
            put(&mut hasher, tensor.shape.len() as u64);
            for dim in &tensor.shape {
                put(&mut hasher, *dim);
            }
            put(&mut hasher, tensor.bytes);

            let (file, shown) = &mut files[*at];
            let start = 8 + self.shards[*at].header.header_bytes + tensor.offset;
            let io = |what: &str, e: std::io::Error| {
                refuse(
                    "weights_digest",
                    &format!("cannot {what} a weight file"),
                    format!("path={shown}, tensor={:?}, error=\"{e}\"", tensor.name),
                )
            };
            file.seek(SeekFrom::Start(start))
                .map_err(|e| io("seek in", e))?;
            let mut remaining = tensor.bytes;
            while remaining > 0 {
                let want = remaining.min(CHUNK as u64) as usize;
                file.read_exact(&mut buf[..want])
                    .map_err(|e| io("read the tensor data of", e))?;
                hasher.update(&buf[..want]);
                remaining -= want as u64;
            }
        }
        Ok(hasher.finalize().into())
    }
}
