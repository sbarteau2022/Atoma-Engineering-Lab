//! One request before the gate, and what a caller is told when it is not
//! let in: the status, the word, the header fields. Each edge writes them in
//! its own JSON.
//!
//! Provenance: written in this repository (packets SEC-1, HARDEN-1, GATE),
//! moved here from `om-server` on 2026-12-25 (packet EDGE-2).

use std::io::{stderr, Write};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use hyper::header::{HeaderName, HeaderValue, RETRY_AFTER, WWW_AUTHENTICATE};
use hyper::{Request, StatusCode};
use om_gate::origin::{judge, HostPolicy, Refusal};
use om_gate::{Admitted, DenyCause, Gate, Route};

use crate::request::{other_transfer_coding, seen, shown};

/// The number of the decision's frame in the gate's log.
pub const AUTH_SEQ: &str = "x-om-auth-seq";

/// Whether it was said that the gate cannot decide: a fault that lasts is one
/// line, however many ask.
static SAID: AtomicBool = AtomicBool::new(false);

/// Why a request goes no further.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Denied {
    pub status: StatusCode,
    pub code: &'static str,
    pub detail: String,
    pub headers: Vec<(HeaderName, HeaderValue)>,
}

impl Denied {
    fn new(status: StatusCode, code: &'static str, detail: String) -> Denied {
        Denied {
            status,
            code,
            detail,
            headers: Vec::new(),
        }
    }

    /// 501 for [`other_transfer_coding`]. The body is not read, so the
    /// connection ends with this answer.
    fn transfer_coding() -> Denied {
        Denied::new(
            StatusCode::NOT_IMPLEMENTED,
            "transfer_coding",
            "the only transfer coding this server reads is chunked".into(),
        )
    }

    /// 403 for a request a page made, 421 for a name that is not served, 400
    /// for a host that cannot be read. The body of the request is not read.
    fn misdirected(refusal: &Refusal) -> Denied {
        let status = match refusal {
            Refusal::CrossOrigin { .. } | Refusal::CrossSite => StatusCode::FORBIDDEN,
            Refusal::HostNotServed(_) | Refusal::OtherScheme { .. } => {
                StatusCode::MISDIRECTED_REQUEST
            }
            _ => StatusCode::BAD_REQUEST,
        };
        Denied::new(status, refusal.code(), refusal.to_string())
    }
}

/// How the message is framed, where it was sent and what sent it, asked
/// before who asks: a request a web page made is not one, and costs the gate
/// no frame.
pub fn meant_for_us<B>(req: &Request<B>, hosts: &HostPolicy, tls: bool) -> Result<(), Denied> {
    if other_transfer_coding(req) {
        return Err(Denied::transfer_coding());
    }
    judge(hosts, &seen(req, tls)).map_err(|refusal| Denied::misdirected(&refusal))
}

/// Asks the gate about one request of the class `class`. Nothing of it but
/// its `Authorization` fields is looked at.
pub fn admit<C: Route, B>(
    gate: &Gate<C>,
    class: C,
    req: Request<B>,
) -> Result<Admitted<C, Request<B>>, Box<Denied>> {
    let checked = gate
        .check(class, shown(&req), std::time::Instant::now())
        .map_err(|e| {
            // The error may hold the machine's own words; the caller has shown
            // nothing yet and is told the outcome alone.
            if !SAID.swap(true, Relaxed) {
                let _ = writeln!(stderr(), "{e}");
            }
            Box::new(Denied::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "auth_log",
                "edge.auth: the sign-in could not be recorded, so nothing is admitted".into(),
            ))
        })?;
    let decision = checked.decision();
    if decision.is_some() {
        // Written again. An answer with no frame does not show that.
        SAID.store(false, Relaxed);
    }
    checked.pass(req).map_err(|cause| {
        // No frame: over the rate at which callers with no right credential
        // are recorded, the refusal is answered at once.
        let Some((seq, _)) = decision else {
            let mut denied = Denied::new(
                StatusCode::TOO_MANY_REQUESTS,
                "refusals_over_rate",
                format!(
                    "edge.auth: refused and not recorded: more requests without a right \
                     credential arrive than this server records ({} a second)",
                    gate.rate().per_second
                ),
            );
            denied
                .headers
                .push((RETRY_AFTER, HeaderValue::from_static("1")));
            return Box::new(denied);
        };
        // Who they are is known and is not the question (RFC 9110, 15.5.4).
        let (status, code) = match cause {
            DenyCause::RoleMayNot => (StatusCode::FORBIDDEN, "forbidden"),
            _ => (StatusCode::UNAUTHORIZED, "unauthenticated"),
        };
        let mut denied = Denied::new(status, code, format!("edge.auth: {}", cause.words()));
        if let Ok(v) = HeaderValue::from_str(&challenge(C::EDGE, cause)) {
            denied.headers.push((WWW_AUTHENTICATE, v));
        }
        denied
            .headers
            .push((HeaderName::from_static(AUTH_SEQ), HeaderValue::from(seq)));
        Box::new(denied)
    })
}

/// The challenge of a 401 or a 403 (RFC 6750, 3): the realm always, and that
/// the token is not a right one, or not enough, only when one token was
/// shown. A credential of another scheme, or one that cannot be read as a
/// token, gets the realm alone. The body says which it was.
fn challenge(realm: &str, cause: DenyCause) -> String {
    let error = match cause {
        DenyCause::NoCredential | DenyCause::MalformedCredential => "",
        DenyCause::CredentialTooLong | DenyCause::WrongCredential => r#", error="invalid_token""#,
        DenyCause::RoleMayNot => r#", error="insufficient_scope""#,
    };
    format!(r#"Bearer realm="{realm}"{error}"#)
}
