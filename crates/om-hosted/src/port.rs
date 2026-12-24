//! The hosted research library behind the loop's library port (packet
//! LIB-PORT).
//!
//! Provenance: written in this repository (2026-12-21, packet LIB-PORT; the
//! client it wraps is [`crate::library`], R22 card
//! `evidence/review/harness-r22.txt` section 11, A-1). No source file is
//! carried.
//!
//! [`HostedLibrary`] is `om_harness::agent::LibraryPort` over a
//! [`Library`]: a query the model makes goes to the hosted collection once,
//! and comes back as the loop's typed answer or as a fault of a closed
//! kind. It is the loop's read path only. There is no way from here to a
//! write: the port has one method that reaches the wire, and it calls
//! [`Library::query_recorded`], which sends the query and the superseding
//! scroll and nothing else. The orchestrator's write-back stays where it
//! was, in [`crate::queue`], behind `om-loop library send`.
//!
//! # What crosses
//!
//! Each hit crosses as the library gave it: its source, the date it was
//! read, the receipt of the pull that admitted it, and its text. No score
//! crosses (a float the server computed) and nothing of this machine's
//! clock is added. The raw reply's digest is the one
//! [`Library::query_recorded`] gives. Hits another point supersedes are
//! already taken out by the client.
//!
//! # The key
//!
//! The port never holds the key's value in anything it returns: an error's
//! words come from [`crate::library`] and [`crate::http`], which scrub
//! every text of the key before it leaves them.

use crate::endpoint::{Endpoint, Secret};
use crate::http::Client;
use crate::library::{Library, KEY_HEADER};
use om_harness::agent::{LibraryError, LibraryPort};
use om_harness::ir::harness_loop::{LibraryAnswer, LibraryFault, LibraryItem};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::Path;
use std::time::Duration;

/// The hosted library as the loop's port. See the module docs.
#[derive(Debug)]
pub struct HostedLibrary {
    library: Library,
    asked: u32,
}

impl HostedLibrary {
    pub fn new(library: Library) -> HostedLibrary {
        HostedLibrary { library, asked: 0 }
    }

    /// The port for the collection `collection` at `url`, under the rules
    /// of `om-loop library`: `url` follows the TLS rule of
    /// [`crate::endpoint`] (`flag` names the option in a refusal),
    /// `key_env` names the variable holding the key (the `api-key` header;
    /// never its value), `ca` adds a PEM file of trust roots and is refused
    /// for a plain endpoint. Nothing is sent: the first byte on the wire is
    /// the first query's.
    pub fn open(
        url: &str,
        flag: &str,
        collection: &str,
        key_env: Option<&str>,
        ca: Option<&Path>,
        timeout: Duration,
    ) -> Result<HostedLibrary, OmError> {
        let endpoint = Endpoint::parse(url, flag)?;
        let key = match key_env {
            Some(name) => Some((KEY_HEADER.to_string(), Secret::from_env(name)?)),
            None => None,
        };
        let client = Client::new(endpoint, key, timeout, ca)?;
        Ok(HostedLibrary::new(Library::new(client, collection)?))
    }

    /// The library asked.
    pub fn library(&self) -> &Library {
        &self.library
    }

    /// How many queries reached [`Library::query_recorded`].
    pub fn asked(&self) -> u32 {
        self.asked
    }
}

impl LibraryPort for HostedLibrary {
    fn identity(&self) -> Digest32 {
        self.library.identity()
    }

    fn query(&mut self, query: &[u8], k: u32) -> Result<LibraryAnswer, LibraryError> {
        let Ok(text) = std::str::from_utf8(query) else {
            return Err(LibraryError::new(
                LibraryFault::NotAsked,
                format!(
                    "om-hosted port: the query is not UTF-8 and was not sent (bytes={})",
                    query.len()
                ),
            ));
        };
        self.asked += 1;
        let (answer, raw) = self
            .library
            .query_recorded(text, k)
            .map_err(|e| LibraryError::new(e.fault, e.error.to_string()))?;
        Ok(LibraryAnswer {
            library: answer.library,
            raw,
            hits: answer
                .hits
                .into_iter()
                .map(|h| LibraryItem {
                    source: h.source.into_bytes(),
                    date_read: h.date_read.into_bytes(),
                    receipt: h.receipt,
                    text: h.text.into_bytes(),
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::entry::{MAX_SOURCE_BYTES, MAX_TEXT_BYTES};
    use crate::library::MAX_K;
    use om_harness::ir::harness_loop::{
        MAX_LIBRARY_HITS, MAX_LIBRARY_QUERY_BYTES, MAX_LIBRARY_SOURCE_BYTES, MAX_LIBRARY_TEXT_BYTES,
    };

    /// The loop's bounds on a library answer are this crate's bounds on a
    /// point: a hit this crate's checks pass is one the loop's encoding
    /// takes, and a query or a hit bound the plan check passes is one this
    /// crate sends.
    #[test]
    fn the_loop_s_bounds_are_this_crate_s() {
        assert_eq!(MAX_LIBRARY_HITS, MAX_K);
        assert_eq!(MAX_LIBRARY_TEXT_BYTES, MAX_TEXT_BYTES);
        assert_eq!(MAX_LIBRARY_SOURCE_BYTES, MAX_SOURCE_BYTES);
        assert_eq!(MAX_LIBRARY_QUERY_BYTES, 4096);
    }
}
