//! TLS 1.3 on the listener (packet XPORT-3, ONE_MIND.md §8.4.56).
//!
//! Provenance: written in this repository (2026-12-25, packet XPORT-3). No
//! code from other repositories. The protocol is `rustls` 0.23 over
//! `aws-lc-rs`; this module says which part of it is spoken and reads the two
//! files. The rules cited were read in the texts of RFC 9846 (TLS 1.3, July
//! 2026, which replaces RFC 8446), RFC 10024 (the hybrid group), RFC 9113
//! (HTTP/2) and RFC 7301 (ALPN).
//!
//! What is spoken. The version, the groups, the ciphers and the protocols are
//! stated here and not left to a default; which of the groups in common is
//! taken is the library's ranking, and `tests/tls.rs` holds it:
//!
//! - **TLS 1.3 and nothing older.** A client that has only 1.2 is refused in
//!   the handshake. The version is named, not left to the build: another crate
//!   of the build may turn the library's TLS 1.2 on.
//! - **Every key exchange is new.** No session ticket is given out, none is
//!   taken and no session is kept, so no connection rests on the secrets of
//!   another. The price is one full handshake for each connection; a client
//!   that keeps its connection (HTTP/2 does) pays it once.
//! - **No early data.** A request sent with the first flight can be replayed
//!   by whoever recorded it, and a request here runs the engine or spends an
//!   upstream's key. It is not taken, and nothing is sent before the client's
//!   last handshake message has come.
//! - **The hybrid group first** ([`listener_groups`]): with a client that has
//!   it, X25519MLKEM768 is the exchange even where the client's first message
//!   offers a share of a curve only; that costs such a client one round trip.
//!   A recording of the connection is then not opened by breaking the curve
//!   alone. A client that has only curves is served with X25519 or secp256r1.
//! - **HTTP/2 or HTTP/1.1 by ALPN**, and the connection speaks the one that
//!   was agreed (RFC 7301, 3.2). A client that offers neither is refused; one
//!   that does not say speaks HTTP/1.1.
//!
//! The port speaks TLS alone. There is no redirect and no clear text beside it:
//! a client that sends its token to the port in the clear has already shown it.
//!
//! # The two files
//!
//! The certificate file holds the chain in PEM, the server's own first. The
//! key file holds one private key in PEM and is held to the rule PostgreSQL
//! uses for the same file: it belongs to this process's account and nobody
//! else has any right on it, or the process has another account than root and
//! the file is root's with a group that may read it (at most 0640). Links are
//! followed, because the tools that renew a
//! certificate give links. No byte of the file is ever printed. Both are read
//! again by [`TlsEdge::reload`]; a pair that is refused then leaves the one in
//! use where it was.
//!
//! # What this does not do
//!
//! - It does not know its clients: no certificate is asked of them. Who may
//!   ask is the gate's to say ([`crate::auth`]).
//! - It has one certificate and gives it whatever name the client asks for; a
//!   client that wanted another name refuses it.
//! - It does not read the certificate's dates or names. One that has run out
//!   is given out, and every client refuses it.
//! - No revocation answer is stapled.
//! - The key stays in this process's memory while it serves. The program
//!   `om-server` closes that memory to the other processes of its account, not
//!   to root, on Linux (`om_private::hide_from_other_processes`); on another
//!   system, or in a program that does not ask for it, nothing closes it.
//! - Connections that end before a request could be made on them (a handshake
//!   that fails, HTTP/2 agreed on and not begun in time) are counted and the
//!   last reason is said at every doubling of the count, so that a scanner
//!   cannot fill the error stream.
//!   They are not recorded in the gate's log: no request was made.

use std::fmt;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, Chain, Join, ReadHalf, WriteHalf};
use tokio::net::TcpStream;
use tokio_rustls::rustls;
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;

use rustls::crypto::aws_lc_rs::{cipher_suite, default_provider, kx_group};
use rustls::crypto::{CryptoProvider, SupportedKxGroup};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::{ClientHello, NoServerSessionStorage, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls::ServerConfig;

/// Most bytes either file may have.
const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// The names of the two protocols (RFC 9113, 3.2; RFC 7301, 6), in the order
/// this server takes them.
const ALPN_H2: &[u8] = b"h2";
const ALPN_H1: &[u8] = b"http/1.1";

/// The key exchange groups the relay offers its upstream, in this order:
/// ML-KEM-768 with X25519 first, so that a recording of the connection cannot
/// be read by breaking the curve alone, then the curves for a peer that has
/// no such pair. Said here so that an upgrade of the library cannot take the
/// first one away unseen.
#[cfg(feature = "upstream-tls")]
pub(crate) fn upstream_groups() -> Vec<&'static dyn SupportedKxGroup> {
    vec![
        kx_group::X25519MLKEM768,
        kx_group::SECP384R1,
        kx_group::X25519,
        kx_group::SECP256R1,
    ]
}

/// The key exchange groups the listener takes. secp256r1 is the one every TLS
/// 1.3 program must have (RFC 9846, 9.1).
///
/// The order of this list decides nothing: of the groups both sides have, the
/// library takes the hybrid one, then secp384r1, then whichever of the other
/// two the client names first. secp384r1 is therefore left out. With it in,
/// every client that names it behind a share of X25519, as OpenSSL 3.0 does,
/// would be asked for a second first message on each connection. A client that
/// has secp384r1 and no other group is refused in the handshake.
fn listener_groups() -> Vec<&'static dyn SupportedKxGroup> {
    vec![
        kx_group::X25519MLKEM768,
        kx_group::X25519,
        kx_group::SECP256R1,
    ]
}

/// What the listener's handshakes are made with. The server's order of the
/// ciphers holds: AES-256-GCM first, whose key keeps 128 bits of strength
/// against a quantum search.
fn provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: vec![
            cipher_suite::TLS13_AES_256_GCM_SHA384,
            cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
            cipher_suite::TLS13_AES_128_GCM_SHA256,
        ],
        kx_groups: listener_groups(),
        ..default_provider()
    }
}

/// Why a certificate and its key were not taken. None of these repeats what
/// the key file holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TlsRefusal {
    /// The file could not be opened or read.
    Read {
        path: PathBuf,
        why: String,
    },
    /// A directory, a pipe or a device.
    NotAFile {
        path: PathBuf,
    },
    TooLarge {
        path: PathBuf,
    },
    /// Another account can read or change the key file, or owns it.
    KeyOpen {
        path: PathBuf,
        mode: u32,
        owner: u32,
    },
    /// Not PEM, or no certificate in it.
    NoCertificate {
        path: PathBuf,
    },
    /// Not PEM, no private key in it, or only an encrypted one.
    NoKey {
        path: PathBuf,
    },
    ManyKeys {
        path: PathBuf,
        count: usize,
    },
    /// The library does not take the pair: the key is not the certificate's,
    /// or one of them is of a kind it does not know.
    Pair {
        why: String,
    },
}

impl fmt::Display for TlsRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("server.tls: ")?;
        match self {
            Self::Read { path, why } => write!(f, "{}: cannot read it ({why})", path.display()),
            Self::NotAFile { path } => write!(f, "{}: it is not a file", path.display()),
            Self::TooLarge { path } => {
                write!(f, "{}: more than {MAX_FILE_BYTES} bytes", path.display())
            }
            Self::KeyOpen { path, mode, owner } => write!(
                f,
                "{}: other accounts can reach the private key (mode {mode:03o}, owner {owner}). It \
                 must belong to this process's account with no right for group or others (chmod \
                 600), or, where the server does not run as root, to root with at most 640",
                path.display()
            ),
            Self::NoCertificate { path } => {
                write!(f, "{}: no certificate in PEM", path.display())
            }
            Self::NoKey { path } => write!(
                f,
                "{}: no private key in PEM that is not encrypted",
                path.display()
            ),
            Self::ManyKeys { path, count } => write!(
                f,
                "{}: {count} private keys, and one is needed",
                path.display()
            ),
            Self::Pair { why } => {
                write!(f, "the certificate and the key are not taken ({why})")
            }
        }
    }
}

impl std::error::Error for TlsRefusal {}

/// Whether nobody but this process's account, or root for it, reaches a key
/// file with these rights: PostgreSQL's rule for its `server.key`.
fn key_is_closed(mode: u32, owner: u32, me: u32) -> bool {
    if owner == me {
        mode & 0o077 == 0
    } else {
        owner == 0 && mode & 0o037 == 0
    }
}

/// The bytes of one of the two files. `key`: it is held to [`key_is_closed`],
/// asked of the file that was opened and not of the name.
fn read(path: &Path, key: bool) -> Result<Vec<u8>, TlsRefusal> {
    let failed = |e: io::Error| TlsRefusal::Read {
        path: path.into(),
        why: e.to_string(),
    };
    // Before it is opened: opening a pipe waits for a writer.
    if !std::fs::metadata(path).map_err(failed)?.is_file() {
        return Err(TlsRefusal::NotAFile { path: path.into() });
    }
    let file = std::fs::File::open(path).map_err(failed)?;
    let meta = file.metadata().map_err(failed)?;
    if !meta.is_file() {
        return Err(TlsRefusal::NotAFile { path: path.into() });
    }
    #[cfg(unix)]
    if key {
        use std::os::unix::fs::MetadataExt;
        let (mode, owner) = (meta.mode() & 0o777, meta.uid());
        let me = om_private::user().unwrap_or(owner);
        if !key_is_closed(mode, owner, me) {
            return Err(TlsRefusal::KeyOpen {
                path: path.into(),
                mode,
                owner,
            });
        }
    }
    #[cfg(not(unix))]
    let _ = key;
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(TlsRefusal::TooLarge { path: path.into() });
    }
    Ok(bytes)
}

/// Reads the chain and the key and sees that they belong together.
fn pair(cert: &Path, key: &Path) -> Result<CertifiedKey, TlsRefusal> {
    // The library's reasons are not passed on for either file: they repeat
    // lines of it, and the wrong file may have been named.
    let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&read(cert, false)?)
        .collect::<Result<_, _>>()
        .unwrap_or_default();
    if chain.is_empty() {
        return Err(TlsRefusal::NoCertificate { path: cert.into() });
    }
    let mut keys: Vec<PrivateKeyDer<'static>> = PrivateKeyDer::pem_slice_iter(&read(key, true)?)
        .collect::<Result<_, _>>()
        .unwrap_or_default();
    match (keys.len(), keys.pop()) {
        (1, Some(k)) => CertifiedKey::from_der(chain, k, &provider())
            .map_err(|e| TlsRefusal::Pair { why: e.to_string() }),
        (0, _) | (_, None) => Err(TlsRefusal::NoKey { path: key.into() }),
        (count, _) => Err(TlsRefusal::ManyKeys {
            path: key.into(),
            count,
        }),
    }
}

/// The pair in use; every handshake takes the one that stands when it comes.
#[derive(Debug)]
struct InUse(RwLock<Arc<CertifiedKey>>);

impl InUse {
    fn now(&self) -> Arc<CertifiedKey> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl ResolvesServerCert for InUse {
    fn resolve(&self, _hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.now())
    }
}

/// Bytes of the client's connection preface (RFC 9113, 3.4). What they are is
/// the HTTP library's to judge.
const H2_PREFACE_BYTES: u64 = 24;

/// A connection past its handshake: what the client has said already, then
/// what it says next.
pub(crate) type Opened = Join<
    Chain<io::Cursor<Vec<u8>>, ReadHalf<TlsStream<TcpStream>>>,
    WriteHalf<TlsStream<TcpStream>>,
>;

/// What a connection speaks after its handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreed {
    H1,
    H2,
}

/// The listener's TLS: one certificate with its key, and what is spoken.
pub struct TlsEdge {
    cert: PathBuf,
    key: PathBuf,
    in_use: Arc<InUse>,
    acceptor: TlsAcceptor,
    failed: AtomicU64,
}

/// The files' names and the certificate's digest; nothing of the key.
impl fmt::Debug for TlsEdge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsEdge")
            .field("cert", &self.cert)
            .field("key", &self.key)
            .field("certificate", &self.certificate())
            .finish()
    }
}

/// Two are equal only when they are the same one: each holds its own pair.
/// (The edge's configuration compares by value.)
impl PartialEq for TlsEdge {
    fn eq(&self, other: &TlsEdge) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for TlsEdge {}

impl TlsEdge {
    /// Reads the two files, or says why the pair is not taken.
    pub fn load(cert: &Path, key: &Path) -> Result<TlsEdge, TlsRefusal> {
        let in_use = Arc::new(InUse(RwLock::new(Arc::new(pair(cert, key)?))));
        let mut config = ServerConfig::builder_with_provider(Arc::new(provider()))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|e| TlsRefusal::Pair { why: e.to_string() })?
            .with_no_client_auth()
            .with_cert_resolver(in_use.clone());
        config.ignore_client_order = true;
        config.alpn_protocols = vec![ALPN_H2.to_vec(), ALPN_H1.to_vec()];
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
        config.max_tls13_tickets = 0;
        config.max_early_data_size = 0;
        config.send_half_rtt_data = false;
        Ok(TlsEdge {
            cert: cert.into(),
            key: key.into(),
            in_use,
            acceptor: TlsAcceptor::from(Arc::new(config)),
            failed: AtomicU64::new(0),
        })
    }

    /// Reads the two files again, for a certificate that was renewed: the
    /// connections made from now on are given the new one. A pair that is
    /// refused changes nothing.
    pub fn reload(&self) -> Result<(), TlsRefusal> {
        let fresh = Arc::new(pair(&self.cert, &self.key)?);
        *self.in_use.0.write().unwrap_or_else(|e| e.into_inner()) = fresh;
        Ok(())
    }

    /// SHA-256 of the server's own certificate, as `openssl x509 -fingerprint
    /// -sha256` makes it.
    pub fn certificate(&self) -> Digest32 {
        let own = self.in_use.now();
        Digest32(Sha256::digest(own.cert.first().map_or(&[][..], |c| c.as_ref())).into())
    }

    /// Handshakes that did not finish, and connections on which HTTP/2 was
    /// agreed and then not begun in time.
    pub fn failed(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    /// One handshake and, where HTTP/2 was agreed, the client's preface after
    /// it, which is the first thing such a client sends (RFC 9113, 3.4) and
    /// which the HTTP library would wait for without a clock. An error is
    /// counted by [`TlsEdge::missed`], which the caller tells, because it holds
    /// the clock.
    pub(crate) async fn accept(&self, stream: TcpStream) -> io::Result<(Opened, Agreed)> {
        let mut stream = self.acceptor.accept(stream).await?;
        let agreed = match stream.get_ref().1.alpn_protocol() {
            Some(ALPN_H2) => Agreed::H2,
            _ => Agreed::H1,
        };
        let mut said = Vec::new();
        if agreed == Agreed::H2 {
            let mut first = (&mut stream).take(H2_PREFACE_BYTES);
            // Cut short, it is the HTTP library's to end, as on HTTP/1.1.
            let _ = first.read_to_end(&mut said).await;
        }
        let (rest, to) = tokio::io::split(stream);
        let from = AsyncReadExt::chain(io::Cursor::new(said), rest);
        Ok((tokio::io::join(from, to), agreed))
    }

    /// Counts a connection that ended in [`TlsEdge::accept`], and says why at
    /// every doubling of the count.
    pub(crate) fn missed(&self, why: &dyn fmt::Display) {
        let n = self.failed.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            // `eprintln!` panics where the error stream is gone.
            let _ = writeln!(
                io::stderr(),
                "om-server: tls: {n} connections ended before a request could be made; the last: {why}"
            );
        }
    }

    /// What `GET /v1/engine` says of it.
    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "versions": ["TLSv1.3"],
            "groups": listener_groups().iter().map(|g| format!("{:?}", g.name())).collect::<Vec<_>>(),
            "ciphers": provider()
                .cipher_suites
                .iter()
                .map(|c| format!("{:?}", c.suite()))
                .collect::<Vec<_>>(),
            "early_data": false,
            "resumption": false,
            "client_certificates": false,
            "certificate_sha256": self.certificate().to_string(),
            "connections_not_opened": self.failed(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PostgreSQL's rule for `server.key`: the process's own file is closed to
    /// everybody else, and one of root's may be read by its group.
    #[test]
    fn a_key_is_closed_when_only_its_owner_or_roots_group_reads_it() {
        const ME: u32 = 1000;
        for (mode, owner, closed) in [
            (0o400, ME, true),
            (0o600, ME, true),
            (0o700, ME, true),
            (0o640, ME, false),
            (0o610, ME, false),
            (0o604, ME, false),
            (0o600, 0, true),
            (0o640, 0, true),
            (0o660, 0, false),
            (0o650, 0, false),
            (0o644, 0, false),
            (0o641, 0, false),
            // Another account's file is not the process's to serve with,
            // whatever its rights say.
            (0o600, 1001, false),
            (0o000, 1001, false),
        ] {
            assert_eq!(key_is_closed(mode, owner, ME), closed, "{mode:o} {owner}");
        }
        // As root, its own file is held to the owner's line, not the group's.
        assert!(key_is_closed(0o600, 0, 0));
        assert!(!key_is_closed(0o640, 0, 0));
    }
}
