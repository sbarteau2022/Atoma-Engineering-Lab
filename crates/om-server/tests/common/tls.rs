//! A client of the TLS listener and the test certificates, shared by the
//! tests of TLS and of streaming (packet XPORT-3).
//!
//! The client is the same library as the server's, set up here by hand. The
//! certificates are test certificates, made by `tests/fixtures/tls/make.sh`.
//!
//! Provenance: written in this repository (2026-12-25, packet XPORT-3).

use super::serve::WAIT;
use super::Dir;
use bytes::Bytes;
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::{Request, Response, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use om_server::tls::TlsEdge;
use om_server::ServerConfig;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::rustls::crypto::aws_lc_rs::default_provider;
use tokio_rustls::rustls::crypto::{CryptoProvider, SupportedKxGroup};
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
use tokio_rustls::rustls::version::TLS13;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tls")
        .join(name)
}

/// Copies a fixture to `to` with these rights.
pub fn lay(name: &str, to: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::remove_file(to);
    std::fs::write(to, std::fs::read(fixture(name)).unwrap()).unwrap();
    std::fs::set_permissions(to, std::fs::Permissions::from_mode(mode)).unwrap();
}

/// A folder with `cert.pem` and `key.pem` of the named pair, the key closed.
pub fn files(pair: &str) -> (Dir, PathBuf, PathBuf) {
    let dir = Dir::new("tls");
    let (cert, key) = (dir.file("cert.pem"), dir.file("key.pem"));
    lay(&format!("{pair}.pem"), &cert, 0o644);
    lay(&format!("{pair}.key"), &key, 0o600);
    (dir, cert, key)
}

pub fn edge(pair: &str) -> (Dir, Arc<TlsEdge>) {
    let (dir, cert, key) = files(pair);
    let edge = TlsEdge::load(&cert, &key).unwrap_or_else(|e| panic!("{e}"));
    (dir, Arc::new(edge))
}

pub fn over_tls(edge: &Arc<TlsEdge>) -> ServerConfig {
    ServerConfig {
        tls: Some(edge.clone()),
        ..ServerConfig::default()
    }
}

pub fn own_certificate(pair: &str) -> CertificateDer<'static> {
    CertificateDer::from_pem_file(fixture(&format!("{pair}.pem"))).unwrap()
}

/// A client that trusts the test authority, with these groups (or the
/// library's own) and these protocol names.
pub fn client(groups: Option<&[&'static dyn SupportedKxGroup]>, alpn: &[&[u8]]) -> ClientConfig {
    let mut provider = default_provider();
    if let Some(groups) = groups {
        provider.kx_groups = groups.to_vec();
    }
    client_with(provider, alpn)
}

/// The same with this choice of groups and ciphers.
pub fn client_with(provider: CryptoProvider, alpn: &[&[u8]]) -> ClientConfig {
    let mut roots = RootCertStore::empty();
    roots.add(own_certificate("root")).unwrap();
    let mut config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
    config
}

pub fn named(v: Version) -> &'static [u8] {
    if v == Version::HTTP_2 {
        b"h2"
    } else {
        b"http/1.1"
    }
}

pub async fn connect(
    addr: SocketAddr,
    config: impl Into<Arc<ClientConfig>>,
) -> std::io::Result<TlsStream<TcpStream>> {
    let tcp = TcpStream::connect(addr).await.unwrap();
    let name = ServerName::try_from("localhost").unwrap();
    tokio::time::timeout(WAIT, TlsConnector::from(config.into()).connect(name, tcp))
        .await
        .expect("the handshake ends")
}

/// One request on a connection of its own, over the protocol `v`.
pub async fn ask<S>(
    stream: S,
    v: Version,
    req: Request<Full<Bytes>>,
) -> hyper::Result<Response<Incoming>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let io = TokioIo::new(stream);
    if v == Version::HTTP_2 {
        let (mut to, conn) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), io).await?;
        tokio::spawn(conn);
        to.send_request(req).await
    } else {
        let (mut to, conn) = hyper::client::conn::http1::handshake(io).await?;
        tokio::spawn(conn);
        to.send_request(req).await
    }
}

/// A request as `v` writes it: HTTP/2 has the scheme and the host in its
/// target, HTTP/1.1 has a path and a `Host` field.
pub fn request(v: Version, scheme: &str, path: &str, body: &str) -> Request<Full<Bytes>> {
    let method = if body.is_empty() { "GET" } else { "POST" };
    let b = Request::builder().method(method);
    let b = if v == Version::HTTP_2 {
        b.uri(format!("{scheme}://localhost{path}"))
    } else {
        b.uri(path).header("host", "localhost")
    };
    b.header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap()
}
