//! The way out: one POST per connection, to the model endpoint and nowhere
//! else, through the evaluator's proxy when there is one.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The response reader is `om_hosted::http1`'s.
//!
//! An `https` endpoint is reached by `CONNECT` through `HTTPS_PROXY`, with
//! TLS inside the tunnel against the platform's roots, or directly when no
//! proxy is set. An `http` endpoint is reached by an absolute-form request
//! to `HTTP_PROXY`; with no proxy only a loopback one is allowed, because
//! the request carries the key. A loopback host, and a host `NO_PROXY`
//! names, is never sent through a proxy.

use crate::session::LOOK_EVERY;
use om_hosted::http1::{
    read_response, read_response_timed, write_all, Arrivals, Deadline, HttpError, Response, Timed,
    Wire,
};
use rustls::pki_types::ServerName;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The largest reply body read.
const MAX_REPLY: usize = 48 << 20;
/// A connection not made in this time is given up.
const CONNECT_WAIT: Duration = Duration::from_secs(30);

/// An `http` or `https` address: where, and the path.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Address {
    tls: bool,
    /// The user part, only ever of a proxy.
    user: Option<String>,
    host: String,
    port: u16,
    path: String,
}

impl Address {
    /// Reads a URL. Its text is never in a refusal: a proxy's may hold a
    /// password.
    fn parse(url: &str) -> Result<Address, String> {
        let (tls, rest) = if let Some(rest) = url.strip_prefix("https://") {
            (true, rest)
        } else if let Some(rest) = url.strip_prefix("http://") {
            (false, rest)
        } else {
            return Err("the URL is neither http nor https".to_string());
        };
        let cut = rest.find('/').unwrap_or(rest.len());
        let (authority, path) = rest.split_at(cut);
        let (user, place) = match authority.rsplit_once('@') {
            Some((user, place)) => (Some(user.to_string()), place),
            None => (None, authority),
        };
        let (host, port) = match place.rsplit_once(':') {
            Some((host, port)) if !port.contains(']') => {
                let port = port
                    .parse::<u16>()
                    .map_err(|_| "the URL's port is not a number")?;
                (host, port)
            }
            _ => (place, if tls { 443 } else { 80 }),
        };
        let host = host.trim_start_matches('[').trim_end_matches(']');
        let bad = |c: char| c.is_whitespace() || c.is_control();
        if host.is_empty() || host.contains(bad) || path.contains(bad) {
            return Err("the URL has no usable host and path".to_string());
        }
        Ok(Address {
            tls,
            user,
            host: host.to_string(),
            port,
            path: path.to_string(),
        })
    }

    fn authority(&self) -> String {
        om_hosted::endpoint::authority(&self.host, self.port)
    }

    fn is_loopback(&self) -> bool {
        self.host == "localhost"
            || self
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    }
}

/// The proxies and exceptions of an environment.
#[derive(Clone, Debug, Default)]
pub struct Proxies {
    /// `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` (or lower case). `none_for`
    /// is a comma list of hosts or domain suffixes; `*` is every host.
    pub https: Option<String>,
    pub http: Option<String>,
    pub none_for: Option<String>,
}

impl Proxies {
    pub fn from_env() -> Proxies {
        let read = |names: [&str; 2]| {
            names
                .iter()
                .find_map(|n| std::env::var(n).ok().filter(|v| !v.trim().is_empty()))
        };
        Proxies {
            https: read(["HTTPS_PROXY", "https_proxy"]),
            http: read(["HTTP_PROXY", "http_proxy"]),
            none_for: read(["NO_PROXY", "no_proxy"]),
        }
    }

    fn excepts(&self, host: &str) -> bool {
        self.none_for.iter().flat_map(|l| l.split(',')).any(|e| {
            let e = e.trim().trim_start_matches('.');
            !e.is_empty()
                && (e == "*" || host == e || host.strip_suffix(e).is_some_and(|h| h.ends_with('.')))
        })
    }
}

/// How long a connection may bring nothing before it is given up. In 1,179
/// recorded calls no reply let more than 12 s pass (ONE_MIND §8.4.79). On a
/// real task (2027-01-02) a model thought for 179 s behind a proxy that drops
/// the keep-alives, and what it thinks is paid for again when it is asked again.
const PATIENCE: Duration = Duration::from_secs(600);

/// Posts to one endpoint.
pub struct Egress {
    to: Address,
    proxy: Option<Address>,
    tls: Option<Arc<rustls::ClientConfig>>,
    /// Header lines, the key's among them. Never shown.
    headers: String,
    /// Doubles with each silent connection: some models think without a sign.
    patience: Duration,
}

enum Conn {
    Plain(TcpStream),
    Tls(Box<TlsStream>),
}

/// `om-hosted`'s own TLS stays behind its feature `tls`. This crate does not
/// turn it on: features join across a workspace build, and `om-loop` is to
/// refuse `https://` unless it was asked for.
struct TlsStream(rustls::StreamOwned<rustls::ClientConnection, Timed>);

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl Wire for TlsStream {
    fn read_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.0.sock.read_within(limit)
    }

    fn write_within(&mut self, limit: Duration) -> std::io::Result<()> {
        self.0.sock.write_within(limit)
    }
}

/// A wire whose reads end when what they wait for is no longer wanted.
struct Watched<'a> {
    wire: &'a mut dyn Wire,
    /// How long the next read may wait.
    within: Duration,
    /// How long it waits for a sign, and whether that passed without one.
    patience: Duration,
    silent: bool,
    over: &'a dyn Fn() -> bool,
}

impl Read for Watched<'_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        let until = Instant::now() + self.within.min(self.patience);
        loop {
            if (self.over)() {
                return Err(std::io::ErrorKind::ConnectionAborted.into());
            }
            let left = until.saturating_duration_since(Instant::now());
            let look = left.clamp(Duration::from_millis(1), LOOK_EVERY);
            self.wire.read_within(look)?;
            match self.wire.read(into) {
                Err(e)
                    if !left.is_zero()
                        && matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) if left.is_zero() && self.patience < self.within => {
                    self.silent = true;
                    let secs = self.patience.as_secs();
                    return Err(std::io::Error::other(format!("nothing came for {secs} s")));
                }
                done => return done,
            }
        }
    }
}

impl Write for Watched<'_> {
    fn write(&mut self, from: &[u8]) -> std::io::Result<usize> {
        self.wire.write(from)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.wire.flush()
    }
}

impl Wire for Watched<'_> {
    fn read_within(&mut self, within: Duration) -> std::io::Result<()> {
        self.within = within;
        Ok(())
    }

    fn write_within(&mut self, within: Duration) -> std::io::Result<()> {
        self.wire.write_within(within)
    }
}

impl Egress {
    pub fn new(url: &str, key: &str, proxies: &Proxies) -> Result<Egress, String> {
        let to = Address::parse(url).map_err(|e| format!("the model endpoint: {e}"))?;
        if to.user.is_some() {
            return Err("the model endpoint's URL holds a user part".to_string());
        }
        let proxy = if to.is_loopback() || proxies.excepts(&to.host) {
            None
        } else if to.tls {
            proxies.https.as_deref()
        } else {
            proxies.http.as_deref()
        };
        let proxy = proxy
            .map(Address::parse)
            .transpose()
            .map_err(|e| format!("the proxy: {e}"))?;
        if proxy.as_ref().is_some_and(|p| p.tls) {
            return Err("a proxy reached over https is not supported".to_string());
        }
        if !to.tls && proxy.is_none() && !to.is_loopback() {
            return Err(
                "a plain http endpoint that is not loopback needs a proxy: the request carries the key"
                    .to_string(),
            );
        }
        if key.chars().any(|c| c.is_control()) {
            return Err("the model key holds a control character".to_string());
        }
        let mut headers = format!(
            "Host: {}\r\nConnection: close\r\nContent-Type: application/json\r\nAccept: text/event-stream, application/json\r\nAccept-Encoding: identity\r\n",
            to.authority()
        );
        if !key.is_empty() {
            headers.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        let tls = if to.tls { Some(tls_config()?) } else { None };
        Ok(Egress {
            to,
            proxy,
            tls,
            headers,
            patience: PATIENCE,
        })
    }

    /// One POST of `body`, its whole answer read within `wall`, and in `when`
    /// the moments its parts came. It is given up once `over` says so, and when
    /// nothing comes for as long as this endpoint's patience.
    pub fn post(
        &mut self,
        body: &[u8],
        wall: Duration,
        when: &mut Arrivals,
        over: &dyn Fn() -> bool,
    ) -> Result<Response, HttpError> {
        let deadline = Deadline::after(wall);
        let mut conn = self.connect(&deadline)?;
        let wire: &mut dyn Wire = match &mut conn {
            Conn::Plain(s) => s,
            Conn::Tls(s) => &mut **s,
        };
        let through = !self.to.tls && self.proxy.is_some();
        let mut head = if through {
            format!(
                "POST http://{}{} HTTP/1.1\r\n",
                self.to.authority(),
                self.to.path
            ) + &self.proxy_auth()
        } else {
            format!("POST {} HTTP/1.1\r\n", self.to.path)
        };
        head.push_str(&self.headers);
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        write_all(wire, head.as_bytes(), &deadline)?;
        write_all(wire, body, &deadline)?;
        let mut wire = Watched {
            wire,
            within: wall,
            patience: self.patience,
            silent: false,
            over,
        };
        let got = read_response_timed(&mut wire, &deadline, MAX_REPLY, true, when);
        if wire.silent {
            self.patience *= 2;
        }
        got
    }

    fn proxy_auth(&self) -> String {
        use base64::Engine as _;
        match self.proxy.as_ref().and_then(|p| p.user.as_ref()) {
            Some(user) => format!(
                "Proxy-Authorization: Basic {}\r\n",
                base64::engine::general_purpose::STANDARD.encode(user)
            ),
            None => String::new(),
        }
    }

    fn connect(&self, deadline: &Deadline) -> Result<Conn, HttpError> {
        let via = self.proxy.as_ref().unwrap_or(&self.to);
        let mut tcp = dial(via, deadline)?;
        let Some(config) = &self.tls else {
            return Ok(Conn::Plain(tcp));
        };
        if self.proxy.is_some() {
            let to = self.to.authority();
            let ask = format!(
                "CONNECT {to} HTTP/1.1\r\nHost: {to}\r\n{}\r\n",
                self.proxy_auth()
            );
            write_all(&mut tcp, ask.as_bytes(), deadline)?;
            let said = read_response(&mut tcp, deadline, 0, false)?;
            if said.status != 200 {
                return Err(HttpError::Connect(format!(
                    "the proxy refused a tunnel to {to} (status={})",
                    said.status
                )));
            }
        }
        let name = ServerName::try_from(self.to.host.clone())
            .map_err(|e| HttpError::Url(format!("the host is not a TLS server name: {e}")))?;
        let mut conn = rustls::ClientConnection::new(config.clone(), name)
            .map_err(|e| HttpError::Url(format!("TLS setup failed: {e}")))?;
        let mut sock = Timed::new(tcp, deadline);
        while conn.is_handshaking() {
            conn.complete_io(&mut sock).map_err(|e| match e.kind() {
                // The certificate or the protocol: no retry mends it.
                std::io::ErrorKind::InvalidData => {
                    HttpError::Url(format!("the TLS handshake failed: {e}"))
                }
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
                    HttpError::TimedOut
                }
                _ => HttpError::Io(format!("the TLS handshake broke: {e}")),
            })?;
        }
        Ok(Conn::Tls(Box::new(TlsStream(rustls::StreamOwned::new(
            conn, sock,
        )))))
    }
}

fn dial(to: &Address, deadline: &Deadline) -> Result<TcpStream, HttpError> {
    let mut last = "no address".to_string();
    let addresses = (to.host.as_str(), to.port)
        .to_socket_addrs()
        .map_err(|e| HttpError::Connect(format!("cannot resolve {}: {e}", to.authority())))?;
    for address in addresses {
        match TcpStream::connect_timeout(&address, deadline.left()?.min(CONNECT_WAIT)) {
            Ok(tcp) => {
                let _ = tcp.set_nodelay(true);
                return Ok(tcp);
            }
            Err(e) => last = e.to_string(),
        }
    }
    Err(HttpError::Connect(format!(
        "cannot connect to {}: {last}",
        to.authority()
    )))
}

fn tls_config() -> Result<Arc<rustls::ClientConfig>, String> {
    let mut roots = rustls::RootCertStore::empty();
    let found = rustls_native_certs::load_native_certs();
    for cert in found.certs {
        // A root this build cannot read is skipped; none at all is refused.
        let _ = roots.add(cert);
    }
    if roots.is_empty() {
        return Err(format!(
            "the platform gave no TLS roots (errors={})",
            found.errors.len()
        ));
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS setup failed: {e}"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn urls_are_read_and_a_refusal_never_shows_one() {
        let a = Address::parse("http://u:p@proxy:3128").unwrap();
        assert_eq!(
            (a.host.as_str(), a.port, a.path.as_str()),
            ("proxy", 3128, "")
        );
        assert_eq!(a.user.as_deref(), Some("u:p"));
        let a = Address::parse("https://api.example/v1/chat/completions").unwrap();
        assert_eq!((a.port, a.path.as_str()), (443, "/v1/chat/completions"));
        let e = Address::parse("socks5://u:hunter2@proxy").unwrap_err();
        assert!(!e.contains("hunter2"));
    }

    #[test]
    fn a_key_never_goes_out_in_the_clear_without_a_proxy() {
        assert!(Egress::new("http://models.example/v1", "k", &Proxies::default()).is_err());
        assert!(Egress::new("http://127.0.0.1:1/v1", "k", &Proxies::default()).is_ok());
    }

    #[test]
    fn no_proxy_names_a_host_and_its_subdomains() {
        let p = Proxies {
            none_for: Some("a.example, .b.example".to_string()),
            ..Proxies::default()
        };
        assert!(p.excepts("a.example") && p.excepts("x.b.example"));
        assert!(!p.excepts("xa.example"));
    }

    /// A server that sends its handshake a byte at a time does not stretch the
    /// call's time.
    #[test]
    fn a_trickled_handshake_ends_with_the_call() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0; 4096]);
            // The head of a 4096 byte handshake record, then its bytes.
            let _ = s.write_all(&[0x16, 3, 3, 0x10, 0]);
            for _ in 0..40 {
                std::thread::sleep(Duration::from_millis(100));
                if s.write_all(&[0]).is_err() {
                    break;
                }
            }
        });
        let url = format!("https://127.0.0.1:{port}/v1");
        let mut to = Egress::new(&url, "k", &Proxies::default()).unwrap();
        let started = Instant::now();
        let got = to.post(
            b"{}",
            Duration::from_millis(500),
            &mut Arrivals::default(),
            &|| false,
        );
        assert_eq!(got.unwrap_err(), HttpError::TimedOut);
        let took = started.elapsed();
        assert!(took < Duration::from_secs(2), "{took:?}");
    }

    /// An answer that comes in pieces with pauses longer than one look is read
    /// whole; one that is no longer wanted is given up in the middle.
    #[test]
    fn a_reply_is_waited_for_and_given_up_when_its_agent_is_stopped() {
        let ask = |stops: bool| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nab")
                    .unwrap();
                std::thread::sleep(LOOK_EVERY * 3);
                // The other end may be gone.
                let _ = s.write_all(b"cd");
                let _ = s.read(&mut [0; 1024]);
            });
            let url = format!("http://127.0.0.1:{port}/v1");
            let started = Instant::now();
            let got = Egress::new(&url, "k", &Proxies::default()).unwrap().post(
                b"{}",
                Duration::from_secs(5),
                &mut Arrivals::default(),
                &|| stops && started.elapsed() > LOOK_EVERY,
            );
            let took = started.elapsed();
            server.join().unwrap();
            (got, took)
        };
        assert_eq!(ask(false).0.unwrap().body, b"abcd");
        let (got, took) = ask(true);
        assert!(got.is_err() && took < LOOK_EVERY * 3, "{took:?}");
    }

    /// A connection that stays open and says nothing is given up, and the next
    /// request waits twice as long: a model may think that long in silence.
    #[test]
    fn a_silent_connection_is_given_up_and_the_next_waits_twice_as_long() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let patience = LOOK_EVERY * 4;
        let server = std::thread::spawn(move || {
            // The second connection waits to be taken while the first is
            // still quiet: that wait counts too, so it ends well inside it.
            for quiet in [patience * 2, patience * 3 / 2] {
                let (mut s, _) = listener.accept().unwrap();
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nab")
                    .unwrap();
                std::thread::sleep(quiet);
                // The other end may be gone.
                let _ = s.write_all(b"cd");
                let _ = s.read(&mut [0; 1024]);
            }
        });
        let url = format!("http://127.0.0.1:{port}/v1");
        let mut out = Egress::new(&url, "k", &Proxies::default()).unwrap();
        assert_eq!(out.patience, PATIENCE);
        out.patience = patience;
        let mut ask = || {
            let wall = Duration::from_secs(30);
            out.post(b"{}", wall, &mut Arrivals::default(), &|| false)
        };
        let gone = ask().unwrap_err();
        assert!(gone.to_string().contains("nothing came for"), "{gone}");
        assert_eq!(ask().unwrap().body, b"abcd");
        server.join().unwrap();
    }

    /// One accepted connection: what it read up to the blank line, after
    /// answering `answer`.
    fn once(answer: &'static str) -> (u16, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut got = Vec::new();
            let mut byte = [0u8; 1];
            while !got.ends_with(b"\r\n\r\n") {
                s.read_exact(&mut byte).unwrap();
                got.push(byte[0]);
            }
            s.write_all(answer.as_bytes()).unwrap();
            String::from_utf8(got).unwrap()
        });
        (port, seen)
    }

    #[test]
    fn https_asks_the_proxy_for_a_tunnel_and_a_refusal_is_a_connection_failure() {
        let (port, seen) = once("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n");
        let proxies = Proxies {
            https: Some(format!("http://u:p@127.0.0.1:{port}")),
            ..Proxies::default()
        };
        let mut out = Egress::new("https://models.example/v1", "secret", &proxies).unwrap();
        let e = out
            .post(
                b"{}",
                Duration::from_secs(5),
                &mut Arrivals::default(),
                &|| false,
            )
            .unwrap_err();
        assert!(matches!(e, HttpError::Connect(_)), "{e}");
        let seen = seen.join().unwrap();
        assert!(seen.starts_with("CONNECT models.example:443 HTTP/1.1\r\n"));
        assert!(seen.contains("Proxy-Authorization: Basic dTpw\r\n"));
        // The key is for the endpoint, not for the proxy.
        assert!(!seen.contains("secret"));
    }

    #[test]
    fn http_goes_to_the_proxy_in_absolute_form() {
        let (port, seen) = once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let proxies = Proxies {
            http: Some(format!("http://127.0.0.1:{port}")),
            ..Proxies::default()
        };
        let mut out = Egress::new("http://gateway:4000/v1/x", "k", &proxies).unwrap();
        let answer = out
            .post(
                b"",
                Duration::from_secs(5),
                &mut Arrivals::default(),
                &|| false,
            )
            .unwrap();
        assert_eq!((answer.status, answer.body.as_slice()), (200, &b"ok"[..]));
        assert!(seen
            .join()
            .unwrap()
            .starts_with("POST http://gateway:4000/v1/x HTTP/1.1\r\n"));
    }

    #[test]
    fn a_url_gives_its_host_and_port_or_is_refused() {
        for (url, host, port) in [
            ("http://[::1]/v1", "::1", 80),
            ("https://[::1]:8443/v1", "::1", 8443),
        ] {
            let a = Address::parse(url).unwrap();
            assert_eq!((a.host.as_str(), a.port), (host, port), "{url}");
        }
        for url in [
            "http://:80/v1",
            "http://a b/v1",
            "http://a\u{7}/v1",
            "http://host/a b",
            "http://host:x/",
            "http://",
        ] {
            assert!(Address::parse(url).is_err(), "{url:?}");
        }
    }

    /// The request's head, as a listener saw it.
    fn head_of(proxied: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let (mut got, mut part) = (Vec::new(), [0; 1024]);
            while !got.ends_with(b"{}") {
                let n = s.read(&mut part).unwrap();
                assert!(n > 0);
                got.extend(&part[..n]);
            }
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .unwrap();
            String::from_utf8(got).unwrap()
        });
        let (url, proxies) = if proxied {
            let proxies = Proxies {
                http: Some(format!("http://u:p@127.0.0.1:{port}")),
                ..Proxies::default()
            };
            ("http://models.example/v1".to_string(), proxies)
        } else {
            (format!("http://127.0.0.1:{port}/v1"), Proxies::default())
        };
        Egress::new(&url, "k", &proxies)
            .unwrap()
            .post(
                b"{}",
                Duration::from_secs(5),
                &mut Arrivals::default(),
                &|| false,
            )
            .unwrap();
        server.join().unwrap()
    }

    #[test]
    fn only_a_proxy_is_asked_for_a_whole_url() {
        assert!(head_of(false).starts_with("POST /v1 HTTP/1.1\r\n"));
        let head = head_of(true);
        assert!(head.starts_with("POST http://models.example:80/v1 HTTP/1.1\r\n"));
        assert!(
            head.contains("\r\nProxy-Authorization: Basic dTpw\r\n"),
            "{head}"
        );
    }

    #[test]
    fn what_does_not_speak_tls_is_not_tried_again() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0; 4096]);
            let _ = s.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n");
            let _ = s.read(&mut [0; 4096]);
        });
        let url = format!("https://127.0.0.1:{port}/v1");
        let got = Egress::new(&url, "k", &Proxies::default()).unwrap().post(
            b"{}",
            Duration::from_secs(5),
            &mut Arrivals::default(),
            &|| false,
        );
        assert!(matches!(got, Err(HttpError::Url(_))), "{got:?}");
    }

    /// A wire whose every read fails in one way.
    struct Fails(ErrorKind);
    impl Read for Fails {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            std::thread::sleep(Duration::from_millis(1));
            Err(self.0.into())
        }
    }
    impl Write for Fails {
        fn write(&mut self, from: &[u8]) -> std::io::Result<usize> {
            Ok(from.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl Wire for Fails {
        fn read_within(&mut self, _: Duration) -> std::io::Result<()> {
            Ok(())
        }
        fn write_within(&mut self, _: Duration) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn only_a_wait_longer_than_the_patience_counts_as_silence() {
        // The wire's failure, the call's time and the patience in ms.
        let cases = [
            (ErrorKind::WouldBlock, 500, 20, true),
            (ErrorKind::WouldBlock, 20, 500, false),
            (ErrorKind::WouldBlock, 20, 20, false),
            (ErrorKind::ConnectionReset, 500, 20, false),
        ];
        for (kind, within, patience, silent) in cases {
            let mut wire = Fails(kind);
            let mut watched = Watched {
                wire: &mut wire,
                within: Duration::from_secs(60),
                patience: Duration::from_millis(patience),
                silent: false,
                over: &|| false,
            };
            watched.read_within(Duration::from_millis(within)).unwrap();
            let started = Instant::now();
            let e = watched.read(&mut [0; 4]).unwrap_err();
            assert_eq!(watched.silent, silent, "{kind:?} {within} {patience}");
            let expected = if silent { ErrorKind::Other } else { kind };
            assert_eq!(e.kind(), expected, "{kind:?} {within} {patience}");
            assert!(started.elapsed() < Duration::from_secs(5));
        }
    }

    /// The environment is read in a process of its own, which is given one.
    #[test]
    fn the_environment_names_the_proxies() {
        if std::env::var_os("OM_PLE_PROXY_PROBE").is_some() {
            let p = Proxies::from_env();
            println!("got {:?} {:?} {:?}", p.https, p.http, p.none_for);
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "egress::tests::the_environment_names_the_proxies",
            ])
            .arg("--nocapture")
            .env_clear()
            .env("OM_PLE_PROXY_PROBE", "1")
            .env("HTTPS_PROXY", " ")
            .env("https_proxy", "lower")
            .env("HTTP_PROXY", "upper")
            .env("http_proxy", "second")
            .output()
            .unwrap();
        let said = String::from_utf8(out.stdout).unwrap();
        let want = r#"got Some("lower") Some("upper") None"#;
        assert!(said.contains(want), "{said}");
    }
}
