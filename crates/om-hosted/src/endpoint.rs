//! Where a hosted call goes, the TLS rule, and the key.
//!
//! Provenance: written in this repository (2026-12-20, the hosted library
//! client and the telemetry export of the R22 card
//! `evidence/review/harness-r22.txt`, sections 11 (R-3) and 14a). No source
//! file is carried.
//!
//! # The TLS rule (binding, R-3 and 14a)
//!
//! An endpoint is `https://HOST[:PORT][/PREFIX]`, or `http://` to a loopback
//! host only. Loopback is an IP literal in `127.0.0.0/8` or `::1`, or the name
//! `localhost` when every address it resolves to is loopback. Any other
//! `http://` host is refused at parse, naming the rule and the host; nothing is
//! sent. A URL with user information (`user:pass@`), a query or a fragment is
//! refused: a key never travels in a URL. There is no proxy support and no
//! redirect is followed.
//!
//! # The key
//!
//! A key is read from the environment variable whose *name* a flag gives
//! ([`Secret::from_env`]). The value is held in a [`Secret`], which has no
//! `Display`, whose `Debug` prints the variable's name and never the value,
//! and whose value is read in two places: [`crate::http`] writes it into the
//! one header (the model edge writes the same header through
//! [`Secret::bearer_header`]), and `om-loop library submit` screens the entry
//! text so that it does not hold the key. Every error
//! text this crate builds while a key is in play passes through
//! a scrub of the value, and no error carries a request's bytes.

use om_ir::OmError;
use std::net::{IpAddr, Ipv6Addr, SocketAddr, ToSocketAddrs};

/// An endpoint a hosted call may go to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    /// `true` for `https://`.
    pub tls: bool,
    /// The host as written (an IPv6 literal without its brackets).
    pub host: String,
    /// The port written, else 443 for `https` and 80 for `http`.
    pub port: u16,
    /// The path before every request path, without a trailing `/` (empty for
    /// none).
    pub prefix: String,
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted endpoint: {what} ({detail})"))
}

/// Whether `host` is a loopback IP literal.
pub fn is_loopback_literal(host: &str) -> bool {
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether `host` is loopback: a loopback literal, or `localhost` resolving to
/// loopback addresses only.
fn is_loopback(host: &str, port: u16) -> bool {
    if is_loopback_literal(host) {
        return true;
    }
    if !host.eq_ignore_ascii_case("localhost") {
        return false;
    }
    (host, port)
        .to_socket_addrs()
        .is_ok_and(|addrs| loopback_only(&addrs.collect::<Vec<_>>()))
}

fn loopback_only(addrs: &[SocketAddr]) -> bool {
    !addrs.is_empty() && addrs.iter().all(|a| a.ip().is_loopback())
}

impl Endpoint {
    /// Parses `url` under the TLS rule. `what` names the flag, for the error.
    pub fn parse(url: &str, what: &str) -> Result<Endpoint, OmError> {
        let (tls, rest) = if let Some(r) = url.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = url.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(refuse(
                "the scheme is not https:// (or http:// to a loopback host)",
                format!("flag={what}"),
            ));
        };
        if rest.contains(['?', '#']) {
            return Err(refuse(
                "a query or a fragment is not allowed in an endpoint",
                format!("flag={what}"),
            ));
        }
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if authority.contains('@') {
            return Err(refuse(
                "user information is not allowed in an endpoint: a key is given by --key-env, never in a URL",
                format!("flag={what}"),
            ));
        }
        let (host, port) = split_host_port(authority, tls, what)?;
        if host.is_empty() {
            return Err(refuse("the host is empty", format!("flag={what}")));
        }
        if !host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':'))
        {
            return Err(refuse(
                "the host holds a character outside letters, digits, '.', '-' and ':'",
                format!("flag={what}"),
            ));
        }
        if !path
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_'))
        {
            return Err(refuse(
                "the path prefix holds a character outside letters, digits, '/', '.', '-' and '_'",
                format!("flag={what}"),
            ));
        }
        let prefix = path.trim_end_matches('/').to_string();
        if !tls && !is_loopback(&host, port) {
            return Err(refuse(
                "plain http:// is allowed to a loopback host only; a remote host needs https://",
                format!("flag={what}, host={host}"),
            ));
        }
        if tls && !cfg!(feature = "tls") {
            return Err(refuse(
                "this build has no TLS; rebuild with the cargo feature `tls` (om-hosted) or `hosted-tls` (om-harness-model)",
                format!("flag={what}, feature=tls, host={host}"),
            ));
        }
        Ok(Endpoint {
            tls,
            host,
            port,
            prefix,
        })
    }

    /// `host:port` as written in a `Host` header (an IPv6 literal bracketed).
    pub fn authority(&self) -> String {
        authority(&self.host, self.port)
    }

    /// The bytes that name this endpoint in an identity digest: scheme, host,
    /// port and prefix. No key, ever.
    pub(crate) fn identity_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(if self.tls { b"https" } else { b"http" });
        out.push(0);
        out.extend_from_slice(self.host.as_bytes());
        out.push(0);
        out.extend_from_slice(&self.port.to_le_bytes());
        out.extend_from_slice(self.prefix.as_bytes());
        out
    }
}

fn split_host_port(authority: &str, tls: bool, what: &str) -> Result<(String, u16), OmError> {
    let default = if tls { 443 } else { 80 };
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err(refuse(
                "an IPv6 literal is not closed by ']'",
                format!("flag={what}"),
            ));
        };
        let after = &rest[end + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => Some(p),
            None if after.is_empty() => None,
            None => {
                return Err(refuse(
                    "text after an IPv6 literal that is not a port",
                    format!("flag={what}"),
                ))
            }
        };
        let host = &rest[..end];
        if host.parse::<Ipv6Addr>().is_err() {
            return Err(refuse(
                "brackets hold something that is not an IPv6 address",
                format!("flag={what}"),
            ));
        }
        (host.to_string(), port)
    } else {
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        };
        if host.contains(':') {
            return Err(refuse(
                "a host with a ':' is an IPv6 address and stands in brackets",
                format!("flag={what}"),
            ));
        }
        (host.to_string(), port)
    };
    let port = match port {
        None => default,
        Some(p) => p.parse::<u16>().ok().filter(|p| *p != 0).ok_or_else(|| {
            refuse(
                "the port is not a number in 1..=65535",
                format!("flag={what}"),
            )
        })?,
    };
    Ok((host, port))
}

/// A key value, read from the environment. See the module docs.
pub struct Secret {
    env: String,
    value: String,
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Secret(env={}, value=withheld)", self.env)
    }
}

/// The text that stands where a key value was found in an error.
const WITHHELD: &str = "[key withheld]";

impl Secret {
    /// Reads the key from the variable `name`. A missing, empty or non-UTF-8
    /// variable is refused naming the variable, never its value.
    pub fn from_env(name: &str) -> Result<Secret, OmError> {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(refuse(
                "the key's variable name is not letters, digits and '_'",
                format!("len={}", name.len()),
            ));
        }
        match std::env::var(name) {
            Ok(v) if !v.is_empty() => Secret::new(name, v),
            Ok(_) => Err(refuse("the key's variable is empty", format!("env={name}"))),
            Err(std::env::VarError::NotPresent) => Err(refuse(
                "the key's variable is not set",
                format!("env={name}"),
            )),
            Err(std::env::VarError::NotUnicode(_)) => Err(refuse(
                "the key's variable is not UTF-8",
                format!("env={name}"),
            )),
        }
    }

    fn new(env: &str, value: String) -> Result<Secret, OmError> {
        // A key goes into one header line; a byte that could end or fold the
        // line is refused (without the value).
        if value.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(refuse(
                "the key holds a control byte and cannot be a header value",
                format!("env={env}"),
            ));
        }
        Ok(Secret {
            env: env.to_string(),
            value,
        })
    }

    /// The variable's name.
    pub fn env(&self) -> &str {
        &self.env
    }

    /// The value, for the header line [`crate::http`] writes and for the
    /// screen of `om-loop library submit`.
    pub(crate) fn value(&self) -> &str {
        &self.value
    }

    /// The `Authorization` header that carries this key as a bearer token
    /// (packet HARDEN-1): its name and its value. For the client of the model
    /// edge (`om-harness-model`), which writes its own request head and
    /// holds its token in this type so that the harness has one. It is the
    /// only public way to the value; the caller writes it into a request head
    /// and nowhere else.
    pub fn bearer_header(&self) -> (String, String) {
        (
            "Authorization".to_string(),
            format!("Bearer {}", self.value),
        )
    }

    /// `text` with every occurrence of the value replaced by [`WITHHELD`],
    /// also where it is escaped: a server may write it as JSON does, and an
    /// error quotes that again ([`om_json::spelled`]).
    fn scrub(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            let found = om_json::spelled(rest.as_bytes(), &self.value);
            match found {
                Some(_) => out.push_str(WITHHELD),
                None => out.push(c),
            }
            rest = &rest[found.unwrap_or(c.len_utf8())..];
        }
        out
    }
}

/// `host:port` as written in a `Host` header (an IPv6 literal bracketed).
pub fn authority(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// A secret built from a value in a unit test (the environment is shared by
/// the test threads, so unit tests do not set variables).
#[cfg(test)]
pub(crate) fn tests_secret(env: &str, value: &str) -> Secret {
    Secret::new(env, value.to_string()).expect("a test key without control bytes")
}

/// Scrubs `text` of `secret`'s value when there is a secret.
pub(crate) fn scrub(secret: Option<&Secret>, text: String) -> String {
    match secret {
        Some(s) => s.scrub(&text),
        None => text,
    }
}

/// Scrubs every text of an error.
pub(crate) fn scrub_error(secret: Option<&Secret>, e: OmError) -> OmError {
    match e {
        OmError::Invalid(t) => OmError::Invalid(scrub(secret, t)),
        OmError::Refused(t) => OmError::Refused(scrub(secret, t)),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_loopback_only_when_all_its_addresses_are() {
        let at = |a: &str| a.parse::<SocketAddr>().unwrap();
        assert!(loopback_only(&[at("127.0.0.1:1"), at("[::1]:1")]));
        assert!(!loopback_only(&[at("127.0.0.1:1"), at("10.0.0.1:1")]));
        assert!(!loopback_only(&[]));
    }

    #[test]
    fn a_key_value_never_shows() {
        let s = Secret::new("LIB_KEY", "sk-very-secret-value".to_string()).unwrap();
        let debug = format!("{s:?}");
        assert!(!debug.contains("sk-very-secret-value"), "{debug}");
        assert!(debug.contains("LIB_KEY"));
        let scrubbed = s.scrub("server said: bad key sk-very-secret-value here");
        assert!(!scrubbed.contains("sk-very-secret-value"));
        assert!(scrubbed.contains(WITHHELD));
        // Escaped by the server and again by who quotes it, in mid-sentence.
        let s2 = Secret::new("LIB_KEY", "a\"b\\c-secret".to_string()).unwrap();
        let twice = r#"said a\\\"b\\\\c-secret here"#;
        assert_eq!(s2.scrub(twice), format!("said {WITHHELD} here"));
        // As a web server's writer escapes a slash.
        let s3 = Secret::new("LIB_KEY", "ab/cd\u{e9}<ef".to_string()).unwrap();
        let once = r"said ab\/cd\u00e9\u003cef here";
        assert_eq!(s3.scrub(once), format!("said {WITHHELD} here"));
        let twice = format!("{once:?}");
        assert_eq!(s3.scrub(&twice), format!("\"said {WITHHELD} here\""));
        let e = scrub_error(
            Some(&s),
            OmError::Refused("x sk-very-secret-value y".to_string()),
        );
        assert!(!e.to_string().contains("sk-very-secret-value"));
        let bad = Secret::new("LIB_KEY", "line\r\nX-Evil: 1".to_string()).unwrap_err();
        assert!(!bad.to_string().contains("X-Evil"), "{bad}");
    }
}
