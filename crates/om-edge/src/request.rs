//! What the gate ([`om_gate`]) and the host and origin rule
//! ([`om_gate::origin`]) look at of one `hyper` request, read in one place.
//! Nothing here reads a body.
//!
//! Provenance: written in this repository (packets SEC-1 and HARDEN-1), moved
//! here from `om-server` on 2026-12-25 (packet EDGE-2).

use hyper::{Request, Version};
use om_gate::origin::{Field, Seen};
use om_gate::Shown;

/// Whether the request names a transfer coding other than one `chunked`.
/// hyper reads such a body by its last coding alone, so `gzip, chunked` came
/// to a route as if nothing but the chunks had to be undone (RFC 9112, 6.1:
/// a coding the server does not understand is 501).
pub fn other_transfer_coding<B>(req: &Request<B>) -> bool {
    match field(req, "transfer-encoding") {
        Field::Absent => false,
        Field::One(v) => !v.trim_ascii().eq_ignore_ascii_case(b"chunked"),
        Field::Many => true,
    }
}

/// One header field's values, for [`om_gate::origin::judge`].
pub fn field<'a, B>(req: &'a Request<B>, name: &'static str) -> Field<'a> {
    let mut all = req.headers().get_all(name).iter();
    match (all.next(), all.next()) {
        (None, _) => Field::Absent,
        (Some(v), None) => Field::One(v.as_bytes()),
        (Some(_), Some(_)) => Field::Many,
    }
}

/// What [`om_gate::origin::judge`] looks at of one request.
pub fn seen<B>(req: &Request<B>, tls: bool) -> Seen<'_> {
    Seen {
        // HTTP/2 carries the host as `:authority` and HTTP/1.0 may name none.
        host_required: req.version() == Version::HTTP_11,
        tls,
        // On HTTP/2 every request has a scheme, and a front that ends TLS
        // passes on the `https` it was asked for.
        scheme: match (req.version(), req.uri().scheme_str()) {
            (Version::HTTP_2, Some("https")) if !tls => None,
            (_, scheme) => scheme,
        },
        authority: req.uri().authority().map(|a| a.as_str().as_bytes()),
        host: field(req, "host"),
        origin: field(req, "origin"),
        fetch_site: field(req, "sec-fetch-site"),
    }
}

/// The credential a request shows: its one `Authorization` field.
pub fn shown<B>(req: &Request<B>) -> Shown<'_> {
    match field(req, "authorization") {
        Field::Absent => Shown::Absent,
        Field::One(v) => Shown::One(v),
        Field::Many => Shown::Many,
    }
}
