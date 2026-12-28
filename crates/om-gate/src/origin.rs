//! Where a request says it is going, and where it came from (packet HARDEN-1,
//! ONE_MIND.md §8.4.48; the check XPORT-1 named as owed, XPORT-4).
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1; moved
//! here from `om-server` by packet GATE). No code from other repositories.
//!
//! A server on loopback is not out of reach of the network: any web page open
//! in a browser on the same machine can make that browser send it a request.
//! Two things tell such a request from the operator's own client, and both are
//! judged here by one pure function, [`judge`], before the gate and before any
//! route:
//!
//! - **The name it was sent to.** A page that points its own name at
//!   127.0.0.1 (DNS rebinding) is answered as the server until the browser is
//!   told otherwise; its requests carry that name in `Host` (HTTP/1.1) or
//!   `:authority` (HTTP/2). A request is taken only when that is an address
//!   written as an address, `localhost`, or a name the operator gave with
//!   `--allow-host`. An address cannot be re-pointed, so any address passes.
//! - **What sent it.** A browser marks a request a page made: it carries
//!   `Origin`, and `Sec-Fetch-Site` says how the page relates to the server.
//!   A server that serves no page has no page as its client: a request with
//!   `Origin`, or with a `Sec-Fetch-Site` other than `none` or
//!   `same-origin`, is refused. One that serves a page itself
//!   ([`HostPolicy::serve_a_page`]) has that page as a client and no other:
//!   `Origin` must be the listener's own scheme and the host the request was
//!   sent to, byte for byte. No CORS preflight is answered anywhere.
//!
//! A refusal is an answer of the transport, like the parser's 400: it is made
//! before the gate, so it is no decision of [`crate::Gate`] and has no frame.
//!
//! # What this does not do
//!
//! - It is no authentication. A program on the machine that is not a browser
//!   writes any `Host` it likes and sends no `Origin`; only a token
//!   ([`crate::Gate`]) tells it from the operator.
//! - A cross-site `GET` that sends no `Origin` and no `Sec-Fetch-Site` is
//!   stopped by the name alone. A browser older than that field sends none,
//!   and no browser sends it in clear text to an address off loopback.
//! - A page of another origin cannot be a client: there is no flag that lets
//!   an origin in. That holds for this server's own page behind a front that
//!   ends TLS, whose origin is `https` while this listener speaks `http`.
//! - It cannot tell the page from another one that was served at the same
//!   name and port: a service worker that a page of an earlier program left
//!   there answers in this page's place.
//! - A target that names one host and a `Host` field that names another are
//!   refused (400), where RFC 9112, 3.2.2 has an origin server ignore the
//!   field. A client that follows the RFC sends the same name twice, so the
//!   refusal meets no such client, and two names for one request are what a
//!   disagreement between two servers on the way is made of.
//! - A listener that speaks TLS ([`Seen::tls`]) takes `https` targets alone
//!   and one in clear text takes `http` (421 for the other, RFC 9110, 7.4),
//!   but for one case: in clear text an `https` target is refused over
//!   HTTP/1.1 and taken over HTTP/2. Every request there carries a scheme, and
//!   a front that ends TLS and speaks clear HTTP/2 to this server passes on
//!   the `https` it was asked for; whether there was any on the way is the
//!   front's to know.
//! - The port in `Host` is not compared with the listener's: behind a
//!   forwarded port the two differ, and a name is what rebinding needs.

use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};

/// Longest name `--allow-host` takes (a DNS name's limit).
const MAX_HOST_NAME_BYTES: usize = 253;

/// The names, beside addresses and `localhost`, this server answers to.
/// Lower case, each a DNS name and not an address.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostPolicy {
    names: Vec<String>,
    page: bool,
}

/// Why `--allow-host` did not take a name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameRefusal {
    Empty,
    TooLong,
    /// A port, a scheme, a path, a space or any byte a DNS name has not.
    NotAName,
    /// Every address already passes; a flag for one would say nothing.
    AnAddress,
}

impl fmt::Display for NameRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            NameRefusal::Empty => "need a host name",
            NameRefusal::TooLong => "a host name has at most 253 characters",
            NameRefusal::NotAName => {
                "need a bare host name: letters, digits, '-' and '.', with no port, scheme or path"
            }
            NameRefusal::AnAddress => {
                "an address written as an address is always answered to; give a name"
            }
        })
    }
}

fn name_bytes(s: &[u8]) -> bool {
    !s.is_empty()
        && s.iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'.')
        && !s.starts_with(b".")
        && !s.ends_with(b".")
        && !s.starts_with(b"-")
}

impl HostPolicy {
    /// Addresses and `localhost` only.
    pub fn local() -> HostPolicy {
        HostPolicy::default()
    }

    /// Adds one name. A name given twice is held once.
    pub fn allow(&mut self, name: &str) -> Result<(), NameRefusal> {
        if name.is_empty() {
            return Err(NameRefusal::Empty);
        }
        if name.len() > MAX_HOST_NAME_BYTES {
            return Err(NameRefusal::TooLong);
        }
        if !name_bytes(name.as_bytes()) {
            return Err(NameRefusal::NotAName);
        }
        if name.parse::<Ipv4Addr>().is_ok() {
            return Err(NameRefusal::AnAddress);
        }
        let name = name.to_ascii_lowercase();
        if !self.names.contains(&name) {
            self.names.push(name);
        }
        Ok(())
    }

    /// This server serves a page, which may then be its client.
    pub fn serve_a_page(&mut self) {
        self.page = true;
    }

    /// The names added, in the order given.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    fn answers_to(&self, name: &str) -> bool {
        name == "localhost" || self.names.iter().any(|n| n == name)
    }
}

/// The values of one header field of a request: none, one, or more than one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field<'a> {
    Absent,
    One(&'a [u8]),
    Many,
}

/// What of a request [`judge`] looks at, and nothing else of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen<'a> {
    /// Whether the protocol asks for a `Host` field whatever the target says:
    /// HTTP/1.1 does (RFC 9112, 3.2), and a request without one is refused.
    pub host_required: bool,
    /// Whether this listener speaks TLS, and so `https` and nothing else.
    pub tls: bool,
    /// The scheme the target asks for, where it is one to judge: `None` for a
    /// target without one, and for `https` over HTTP/2 in clear text.
    pub scheme: Option<&'a str>,
    /// The authority of the request target: `:authority` on HTTP/2, the
    /// absolute form on HTTP/1.1. `None` for the usual HTTP/1.1 target.
    pub authority: Option<&'a [u8]>,
    pub host: Field<'a>,
    pub origin: Field<'a>,
    pub fetch_site: Field<'a>,
}

/// Why a request is not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Neither `Host` nor an authority, or no `Host` where one is required.
    NoHost,
    /// The target asks for another scheme than the one this listener speaks,
    /// which is `https` where it speaks TLS.
    OtherScheme { tls: bool },
    /// More than one `Host` field.
    ManyHosts,
    /// `Host` and the target's authority name different places.
    HostsDiffer,
    /// Not `name[:port]`, `a.b.c.d[:port]` or `[v6][:port]`.
    HostUnreadable,
    /// A readable name that is not this server's. The name is a DNS name in
    /// lower case, so it can be said back.
    HostNotServed(String),
    /// The request carries an `Origin` that is not one of a page this server
    /// serves; `page` says whether it serves any.
    CrossOrigin { page: bool },
    /// `Sec-Fetch-Site` says another site made it, or says something this
    /// server does not know.
    CrossSite,
}

impl Refusal {
    /// The short code of the answer's `error.code`.
    pub fn code(&self) -> &'static str {
        match self {
            Refusal::NoHost | Refusal::ManyHosts | Refusal::HostsDiffer => "host_invalid",
            Refusal::HostUnreadable => "host_invalid",
            Refusal::OtherScheme { .. } => "scheme_not_served",
            Refusal::HostNotServed(_) => "host_not_served",
            Refusal::CrossOrigin { .. } | Refusal::CrossSite => "cross_origin",
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NoHost => f.write_str("edge.origin: the request has no Host field"),
            Refusal::OtherScheme { tls: false } => f.write_str(
                "edge.origin: the request target asks for a scheme other than http, and this \
                 listener speaks plain HTTP",
            ),
            Refusal::OtherScheme { tls: true } => f.write_str(
                "edge.origin: the request target asks for a scheme other than https, and this \
                 listener speaks HTTP over TLS alone",
            ),
            Refusal::ManyHosts => {
                f.write_str("edge.origin: the request has more than one Host field")
            }
            Refusal::HostsDiffer => f.write_str(
                "edge.origin: the Host field and the request target name different hosts",
            ),
            Refusal::HostUnreadable => f.write_str(
                "edge.origin: the host is not a name or an address, with or without a port",
            ),
            Refusal::HostNotServed(name) => write!(
                f,
                "edge.origin: this server does not answer to the name {name}. Reach it by its \
                 address or as localhost, or start it with --allow-host {name}"
            ),
            Refusal::CrossOrigin { page: false } => f.write_str(
                "edge.origin: the request carries Origin, so a web page made it. This server \
                 serves no page and answers no CORS preflight; a page cannot be its client",
            ),
            Refusal::CrossOrigin { page: true } => f.write_str(
                "edge.origin: the request carries an Origin that is not this listener's own, so \
                 a page this server does not serve made it. No other page can be its client",
            ),
            Refusal::CrossSite => f.write_str(
                "edge.origin: Sec-Fetch-Site says another site made this request, and this \
                 server takes none from a web page",
            ),
        }
    }
}

/// A host as a request wrote it.
#[derive(Debug, PartialEq, Eq)]
enum Host {
    Address,
    Name(String),
}

/// Reads `name[:port]`, `a.b.c.d[:port]` or `[v6][:port]`. Strict: an IPv4
/// address in any other spelling (leading zeros, one number, hex) is a name,
/// and a name passes only if it is allowed.
fn host_of(value: &[u8]) -> Option<Host> {
    let text = std::str::from_utf8(value).ok()?;
    let port_ok = |p: &str| p.is_empty() || (p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()));
    if let Some(rest) = text.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        inside.parse::<Ipv6Addr>().ok()?;
        let port = match after.strip_prefix(':') {
            Some(p) if !p.is_empty() => p,
            Some(_) => return None,
            None if after.is_empty() => "",
            None => return None,
        };
        return port_ok(port).then_some(Host::Address);
    }
    let (name, port) = match text.rsplit_once(':') {
        Some((_, "")) => return None,
        Some((n, p)) => (n, p),
        None => (text, ""),
    };
    if !port_ok(port) || name.len() > MAX_HOST_NAME_BYTES || !name_bytes(name.as_bytes()) {
        return None;
    }
    if name.parse::<Ipv4Addr>().is_ok() {
        return Some(Host::Address);
    }
    Some(Host::Name(name.to_ascii_lowercase()))
}

/// The whole rule. Pure: no clock, no environment, no file.
pub fn judge(policy: &HostPolicy, seen: &Seen<'_>) -> Result<(), Refusal> {
    let field = match seen.host {
        Field::Many => return Err(Refusal::ManyHosts),
        Field::One(v) => Some(v),
        Field::Absent => None,
    };
    let named = match (seen.authority, field) {
        (None, None) => return Err(Refusal::NoHost),
        (Some(_), None) if seen.host_required => return Err(Refusal::NoHost),
        (Some(a), Some(h)) if !a.eq_ignore_ascii_case(h) => return Err(Refusal::HostsDiffer),
        (Some(v), _) | (None, Some(v)) => v,
    };
    let own = if seen.tls { "https" } else { "http" };
    if seen.scheme.is_some_and(|s| !s.eq_ignore_ascii_case(own)) {
        return Err(Refusal::OtherScheme { tls: seen.tls });
    }
    match host_of(named).ok_or(Refusal::HostUnreadable)? {
        Host::Address => {}
        Host::Name(name) if policy.answers_to(&name) => {}
        Host::Name(name) => return Err(Refusal::HostNotServed(name)),
    }
    // The scheme is the listener's and the host is the one judged above, so
    // nothing the request says of itself decides what its own origin is.
    let ours = [own.as_bytes(), b"://", named].concat();
    let from_page = match seen.origin {
        Field::Absent => false,
        Field::One(v) if policy.page && v == ours => true,
        _ => return Err(Refusal::CrossOrigin { page: policy.page }),
    };
    match seen.fetch_site {
        Field::Absent => Ok(()),
        Field::One(b"same-origin") => Ok(()),
        Field::One(b"none") if !from_page => Ok(()),
        _ => Err(Refusal::CrossSite),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(host: &'static str) -> Seen<'static> {
        Seen {
            host_required: true,
            tls: false,
            scheme: None,
            authority: None,
            host: Field::One(host.as_bytes()),
            origin: Field::Absent,
            fetch_site: Field::Absent,
        }
    }

    #[test]
    fn origin_an_address_and_localhost_pass_in_every_spelling_that_is_one() {
        let local = HostPolicy::local();
        for ok in [
            "127.0.0.1",
            "127.0.0.1:4800",
            "10.1.2.3:9000",
            "0.0.0.0:1",
            "localhost",
            "LocalHost:4800",
            "[::1]",
            "[::1]:4800",
            "[fe80::1]:65535",
        ] {
            assert_eq!(judge(&local, &plain(ok)), Ok(()), "{ok}");
        }
    }

    /// Each of these is a name some resolver may read as 127.0.0.1, or no host
    /// at all. None is an address as this server reads one.
    #[test]
    fn origin_a_name_is_not_an_address_however_it_is_spelled() {
        let local = HostPolicy::local();
        for name in [
            "evil.example",
            "127.0.0.1.evil.example:4800",
            "0127.0.0.1",
            "2130706433",
            "0x7f.0.0.1",
            "127.1",
            "localhost.evil.example",
            "x",
        ] {
            let want = name.split(':').next().unwrap().to_string();
            assert_eq!(
                judge(&local, &plain(name)),
                Err(Refusal::HostNotServed(want)),
                "{name}"
            );
        }
        for unreadable in [
            "",
            ":4800",
            "localhost:",
            "localhost:80a",
            "localhost:123456",
            "localhost.",
            ".localhost",
            "local host",
            "user@localhost",
            "localhost/x",
            "[::1",
            "[::1]x",
            "[::1]:",
            "[127.0.0.1]",
            "::1",
            "local\u{e9}",
        ] {
            assert_eq!(
                judge(&local, &plain(unreadable)),
                Err(Refusal::HostUnreadable),
                "{unreadable:?}"
            );
        }
        let not_text = Seen {
            host: Field::One(&[0xff, 0xfe]),
            ..plain("")
        };
        assert_eq!(judge(&local, &not_text), Err(Refusal::HostUnreadable));
    }

    #[test]
    fn origin_an_allowed_name_passes_and_only_that_name() {
        let mut policy = HostPolicy::local();
        policy.allow("Host.Docker.Internal").unwrap();
        policy.allow("host.docker.internal").unwrap();
        assert_eq!(policy.names(), ["host.docker.internal"]);
        assert_eq!(judge(&policy, &plain("HOST.docker.internal:4800")), Ok(()));
        assert_eq!(
            judge(&policy, &plain("docker.internal")),
            Err(Refusal::HostNotServed("docker.internal".into()))
        );
        assert_eq!(
            judge(&policy, &plain("x.host.docker.internal")),
            Err(Refusal::HostNotServed("x.host.docker.internal".into()))
        );
    }

    #[test]
    fn origin_allow_host_takes_a_bare_name_only() {
        let mut p = HostPolicy::local();
        assert_eq!(p.allow(""), Err(NameRefusal::Empty));
        assert_eq!(p.allow(&"a".repeat(254)), Err(NameRefusal::TooLong));
        for bad in [
            "a:80", "http://a", "a/b", "a b", "*", "*.a", ".a", "a.", "-a", "[::1]",
        ] {
            assert_eq!(p.allow(bad), Err(NameRefusal::NotAName), "{bad}");
        }
        assert_eq!(p.allow("10.0.0.1"), Err(NameRefusal::AnAddress));
        assert!(p.names().is_empty());
        for (why, words) in [
            (NameRefusal::Empty, "need a host name"),
            (NameRefusal::TooLong, "at most 253"),
            (NameRefusal::NotAName, "bare host name"),
            (NameRefusal::AnAddress, "written as an address"),
        ] {
            assert!(why.to_string().contains(words), "{why:?}");
        }
    }

    #[test]
    fn origin_a_name_of_253_characters_is_the_longest() {
        let longest: &'static str = "a".repeat(253).leak();
        let over: &'static str = "a".repeat(254).leak();
        let mut p = HostPolicy::local();
        p.allow(longest).unwrap();
        assert_eq!(judge(&p, &plain(longest)), Ok(()));
        assert_eq!(judge(&p, &plain(over)), Err(Refusal::HostUnreadable));
    }

    #[test]
    fn origin_host_and_target_must_agree_and_one_of_them_must_be_there() {
        let local = HostPolicy::local();
        // HTTP/2 and HTTP/1.0, which ask for no Host field.
        let seen = |authority: Option<&'static str>, host| Seen {
            host_required: false,
            tls: false,
            scheme: None,
            authority: authority.map(str::as_bytes),
            host,
            origin: Field::Absent,
            fetch_site: Field::Absent,
        };
        assert_eq!(
            judge(&local, &seen(None, Field::Absent)),
            Err(Refusal::NoHost)
        );
        assert_eq!(
            judge(&local, &seen(None, Field::Many)),
            Err(Refusal::ManyHosts)
        );
        assert_eq!(
            judge(&local, &seen(Some("localhost"), Field::Many)),
            Err(Refusal::ManyHosts)
        );
        assert_eq!(
            judge(&local, &seen(Some("localhost:1"), Field::Absent)),
            Ok(())
        );
        assert_eq!(
            judge(
                &local,
                &seen(Some("LOCALHOST:1"), Field::One(b"localhost:1"))
            ),
            Ok(())
        );
        // The target's authority is the one a server routes by; a Host that
        // passes must not carry a target that would not.
        assert_eq!(
            judge(
                &local,
                &seen(Some("evil.example"), Field::One(b"localhost"))
            ),
            Err(Refusal::HostsDiffer)
        );
        assert_eq!(
            judge(&local, &seen(Some("evil.example"), Field::Absent)),
            Err(Refusal::HostNotServed("evil.example".into()))
        );
    }

    /// RFC 9112, 3.2: a 400 for an HTTP/1.1 request without a Host field,
    /// also when its target names a host.
    #[test]
    fn origin_an_absolute_target_does_not_stand_in_for_a_required_host_field() {
        let local = HostPolicy::local();
        let absolute = |host| Seen {
            scheme: Some("http"),
            authority: Some(b"127.0.0.1:4800"),
            host,
            ..plain("")
        };
        assert_eq!(
            judge(&local, &absolute(Field::Absent)),
            Err(Refusal::NoHost)
        );
        assert_eq!(
            judge(&local, &absolute(Field::One(b"127.0.0.1:4800"))),
            Ok(())
        );
    }

    #[test]
    fn origin_a_target_of_another_scheme_is_refused_whatever_host_it_names() {
        let local = HostPolicy::local();
        for (tls, scheme, taken) in [
            (false, None, true),
            (false, Some("http"), true),
            (false, Some("HTTP"), true),
            (false, Some("https"), false),
            (false, Some("ftp"), false),
            (true, None, true),
            (true, Some("https"), true),
            (true, Some("HTTPS"), true),
            (true, Some("http"), false),
            (true, Some("ftp"), false),
        ] {
            let seen = Seen {
                tls,
                scheme,
                ..plain("127.0.0.1:4800")
            };
            let want = if taken {
                Ok(())
            } else {
                Err(Refusal::OtherScheme { tls })
            };
            assert_eq!(judge(&local, &seen), want, "tls {tls} {scheme:?}");
        }
    }

    #[test]
    fn origin_a_request_a_page_made_is_refused_whatever_its_host() {
        let local = HostPolicy::local();
        let with = |origin, fetch_site| Seen {
            origin,
            fetch_site,
            ..plain("127.0.0.1:4800")
        };
        for origin in [
            Field::One(b"http://evil.example".as_slice()),
            Field::One(b"http://127.0.0.1:4800"),
            Field::One(b"null"),
            Field::One(b""),
            Field::Many,
        ] {
            assert_eq!(
                judge(&local, &with(origin, Field::Absent)),
                Err(Refusal::CrossOrigin { page: false }),
                "{origin:?}"
            );
        }
        for site in [b"none".as_slice(), b"same-origin"] {
            assert_eq!(
                judge(&local, &with(Field::Absent, Field::One(site))),
                Ok(())
            );
        }
        for site in [
            Field::One(b"cross-site".as_slice()),
            Field::One(b"same-site"),
            Field::One(b"None"),
            Field::One(b""),
            Field::One(b"something-new"),
            Field::Many,
        ] {
            assert_eq!(
                judge(&local, &with(Field::Absent, site)),
                Err(Refusal::CrossSite),
                "{site:?}"
            );
        }
        // The host is judged first: a page on a re-pointed name is told the
        // name is not served, which is the more useful word to an operator.
        let both = Seen {
            origin: Field::One(b"http://evil.example"),
            ..plain("evil.example")
        };
        assert_eq!(
            judge(&local, &both),
            Err(Refusal::HostNotServed("evil.example".into()))
        );
    }

    #[test]
    fn origin_every_refusal_has_a_code_and_words() {
        for r in [
            Refusal::NoHost,
            Refusal::OtherScheme { tls: false },
            Refusal::OtherScheme { tls: true },
            Refusal::ManyHosts,
            Refusal::HostsDiffer,
            Refusal::HostUnreadable,
            Refusal::HostNotServed("a.example".into()),
            Refusal::CrossOrigin { page: false },
            Refusal::CrossOrigin { page: true },
            Refusal::CrossSite,
        ] {
            assert!(r.to_string().starts_with("edge.origin: "), "{r:?}");
            assert!(!r.code().is_empty());
        }
        assert!(Refusal::HostNotServed("a.example".into())
            .to_string()
            .contains("--allow-host a.example"));
    }

    /// A server that serves a page takes a request of that page, and none of
    /// any other origin.
    #[test]
    fn origin_a_page_this_server_serves_is_a_client_and_no_other_page() {
        let mut policy = HostPolicy::local();
        policy.allow("ares.example").unwrap();
        let from = |origin: &'static str, host| Seen {
            origin: Field::One(origin.as_bytes()),
            fetch_site: Field::One(b"same-origin"),
            ..plain(host)
        };
        let own = [
            ("http://127.0.0.1:4811", "127.0.0.1:4811"),
            ("http://localhost:4811", "localhost:4811"),
            ("http://[::1]:4811", "[::1]:4811"),
            ("http://ares.example", "ares.example"),
        ];
        for (origin, host) in own {
            let no = Err(Refusal::CrossOrigin { page: false });
            assert_eq!(judge(&policy, &from(origin, host)), no, "{origin}");
        }
        policy.serve_a_page();
        for (origin, host) in own {
            let seen = from(origin, host);
            assert_eq!(judge(&policy, &seen), Ok(()), "{origin}");
            let old = Seen {
                fetch_site: Field::Absent,
                ..seen
            };
            assert_eq!(judge(&policy, &old), Ok(()), "{origin}");
            for site in [&b"none"[..], b"same-site", b"cross-site", b"", b"x"] {
                let seen = Seen {
                    fetch_site: Field::One(site),
                    ..seen
                };
                assert_eq!(judge(&policy, &seen), Err(Refusal::CrossSite), "{site:?}");
            }
            let twice = Seen {
                fetch_site: Field::Many,
                ..seen
            };
            assert_eq!(judge(&policy, &twice), Err(Refusal::CrossSite));
            // The scheme is the listener's: over TLS a clear-text page is
            // another origin.
            let tls = Seen { tls: true, ..seen };
            let no = Err(Refusal::CrossOrigin { page: true });
            assert_eq!(judge(&policy, &tls), no, "{origin}");
        }
        for other in [
            "null",
            "",
            "http://127.0.0.1",
            "http://127.0.0.1:4812",
            "https://127.0.0.1:4811",
            "http://localhost:4811",
            "HTTP://127.0.0.1:4811",
            "http://127.0.0.1:4811/",
            "http://127.0.0.1:4811 http://127.0.0.1:4811",
            "http://x@127.0.0.1:4811",
            "127.0.0.1:4811",
        ] {
            let seen = from(other, "127.0.0.1:4811");
            let no = Err(Refusal::CrossOrigin { page: true });
            assert_eq!(judge(&policy, &seen), no, "{other}");
        }
        let twice = Seen {
            origin: Field::Many,
            ..from("", "127.0.0.1:4811")
        };
        let no = Err(Refusal::CrossOrigin { page: true });
        assert_eq!(judge(&policy, &twice), no);
        // A name that is pointed here is refused though page and host agree.
        let rebound = from("http://evil.example:4811", "evil.example:4811");
        let not_served = Refusal::HostNotServed("evil.example".into());
        assert_eq!(judge(&policy, &rebound), Err(not_served));
        // What is no page's stays as it was.
        let typed = Seen {
            fetch_site: Field::One(b"none"),
            ..plain("127.0.0.1:4811")
        };
        assert_eq!(judge(&policy, &typed), Ok(()));
        assert_eq!(judge(&policy, &plain("127.0.0.1:4811")), Ok(()));
        for words in [
            Refusal::CrossOrigin { page: true },
            Refusal::CrossOrigin { page: false },
        ] {
            assert_eq!(words.code(), "cross_origin");
            let says_none = words.to_string().contains("serves no page");
            assert_eq!(says_none, words == Refusal::CrossOrigin { page: false });
        }
    }
}
