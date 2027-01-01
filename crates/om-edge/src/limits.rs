//! Every transport limit of the listener, as one checked record (packet
//! XPORT-1, ONE_MIND.md §3.4.2).
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1, card
//! `evidence/review/xport-r22.txt` on the branch of packet XPORT-0). No code
//! from other repositories. Moved here from `om-server` on 2026-12-25 (packet
//! EDGE-2).
//!
//! Before this record the edge stated three of its HTTP/2 limits and left the
//! rest to the defaults of `hyper` and `h2`. A default is a limit nobody here
//! chose, nobody here reads and an upgrade can move. [`EdgeLimits`] names each
//! one; [`EdgeLimits::check`] refuses a value the protocol or the libraries
//! cannot honour, before anything is accepted; `EdgeLimits::apply` is the one
//! place that sets the two protocol builders; and `om-server` reports at
//! `GET /v1/engine` every field by [`LimitField::name`], but for the fields that
//! say nothing of the server asked: `tls_handshake_timeout_ms` in clear text
//! and `sse_keep_alive_ms` / `stream_stall_timeout_ms` on a relay, which streams nothing.
//!
//! Left to the libraries, and so moved by an upgrade. The builder used here
//! (`hyper-util` 0.1, which serves both protocols on one port) passes no
//! option for the size of `h2`'s HPACK table and for `hyper`'s 16 KiB of
//! trailers. `hyper` 1.13 itself has none for its 16 KiB of chunk extensions,
//! for the 65,534 bytes of a request target (414 above it),
//! for `h2`'s budget for DATA frames that carry little and for the count and
//! time for which it remembers a reset stream. The budget and the count follow
//! from numbers stated here: half of `h2_connection_window_bytes` and twice
//! `h2_max_concurrent_streams`. So do two more of `h2`'s: how many frames one
//! header block may be cut into (about one and a quarter times what
//! `h2_max_header_list_bytes` needs, at least five and the last), and four
//! times that field as the size past which a header list ends the connection
//! and not the request alone. The kernel's queue behind `max_connections`
//! holds 128, which is `mio`'s number.
//!
//! A stalled reader that stops pulling from an in-flight stream is ended after
//! `stream_stall_timeout_ms` without write progress (packet XPORT-2).
//! It does not know who a client is: 256 idle connections from one peer keep
//! everybody else waiting.

use hyper_util::rt::{TokioExecutor, TokioTimer};
use hyper_util::server::conn::auto::Builder;
use std::fmt;
use std::time::Duration;

macro_rules! limits {
    ($($(#[$doc:meta])* $field:ident: $ty:ty, $variant:ident, $name:literal, $as:path;)+) => {
        /// Every transport limit of the listener that the libraries let us
        /// set. What they keep to themselves is named in the module's text.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct EdgeLimits { $($(#[$doc])* pub $field: $ty),+ }

        /// One field of the record.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub enum LimitField { $($variant),+ }

        impl LimitField {
            pub const ALL: &'static [LimitField] = &[$(LimitField::$variant),+];

            /// The name `GET /v1/engine` reports it under; a time ends in
            /// `_ms`.
            pub const fn name(self) -> &'static str {
                match self { $(LimitField::$variant => $name),+ }
            }
        }

        impl EdgeLimits {
            /// The field as a number: a count, bytes, or milliseconds.
            pub fn get(&self, field: LimitField) -> u64 {
                match field { $(LimitField::$variant => $as(self.$field)),+ }
            }
        }
    };
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

limits! {
    /// Connections open at once. The next one waits in the kernel's queue.
    max_connections: u32, MaxConnections, "max_connections", u64::from;
    /// TLS: time for a connection's whole handshake and, where HTTP/2 was
    /// agreed, the client's preface after it; then it is closed. The
    /// connection holds its place meanwhile. Nothing in clear text.
    tls_handshake_timeout: Duration, TlsHandshakeTimeout, "tls_handshake_timeout_ms", millis;
    /// HTTP/1.1: time to receive a request head. The same clock runs while a
    /// kept connection waits for its next request, so it is also the idle
    /// time after which one is closed, and while the first bytes of a
    /// connection decide between the two protocols. A client that keeps
    /// connections, or a proxy in front, sets its own idle time below it.
    h1_header_read_timeout: Duration, H1HeaderReadTimeout, "h1_header_read_timeout_ms", millis;
    /// HTTP/1.1: header fields in one head (431 above it).
    h1_max_headers: u32, H1MaxHeaders, "h1_max_headers", u64::from;
    /// HTTP/1.1: the read buffer, which bounds a head's bytes.
    h1_max_buf_bytes: u32, H1MaxBufBytes, "h1_max_buf_bytes", u64::from;
    /// HTTP/2: streams open at once on one connection.
    h2_max_concurrent_streams: u32, H2MaxConcurrentStreams, "h2_max_concurrent_streams", u64::from;
    /// HTTP/2: the decoded header list of one request.
    h2_max_header_list_bytes: u32, H2MaxHeaderListBytes, "h2_max_header_list_bytes", u64::from;
    /// HTTP/2: one frame's payload.
    h2_max_frame_bytes: u32, H2MaxFrameBytes, "h2_max_frame_bytes", u64::from;
    /// HTTP/2: what a peer may send on one stream before we read it.
    h2_stream_window_bytes: u32, H2StreamWindowBytes, "h2_stream_window_bytes", u64::from;
    /// HTTP/2: the same for the whole connection.
    h2_connection_window_bytes: u32, H2ConnectionWindowBytes, "h2_connection_window_bytes", u64::from;
    /// HTTP/2: what we hold for a stream the peer does not read.
    h2_max_send_buf_bytes: u32, H2MaxSendBufBytes, "h2_max_send_buf_bytes", u64::from;
    /// HTTP/2: streams the peer reset before we took them (Rapid Reset).
    h2_max_pending_accept_resets: u32, H2MaxPendingAcceptResets, "h2_max_pending_accept_resets", u64::from;
    /// HTTP/2: resets the peer's errors make us send (MadeYouReset).
    h2_max_local_error_resets: u32, H2MaxLocalErrorResets, "h2_max_local_error_resets", u64::from;
    /// HTTP/2: PING interval that finds dead peers during long generations.
    h2_keep_alive_interval: Duration, H2KeepAliveInterval, "h2_keep_alive_interval_ms", millis;
    /// HTTP/2: time for the PING's reply before the connection closes.
    h2_keep_alive_timeout: Duration, H2KeepAliveTimeout, "h2_keep_alive_timeout_ms", millis;
    /// An event stream that has sent nothing for this long sends a comment
    /// line, which a client ignores and a proxy counts as traffic.
    sse_keep_alive: Duration, SseKeepAlive, "sse_keep_alive_ms", millis;
    /// Time an in-flight streaming write may stall without progress before
    /// the server closes the connection (packet XPORT-2).
    stream_stall_timeout: Duration, StreamStallTimeout, "stream_stall_timeout_ms", millis;
    /// Time for a whole request body to arrive (408 after it).
    body_read_timeout: Duration, BodyReadTimeout, "body_read_timeout_ms", millis;
    /// Bytes of request bodies the process holds at once (429 above it):
    /// what has arrived, at the size of the buffers it is in.
    body_budget_bytes: u64, BodyBudgetBytes, "body_budget_bytes", u64::from;
}

/// Bytes one permit of the body budget stands for.
pub const BODY_UNIT: u64 = 4096;

/// Why a record is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitRefusal {
    Zero {
        field: LimitField,
    },
    Below {
        field: LimitField,
        least: u64,
        got: u64,
    },
    Above {
        field: LimitField,
        most: u64,
        got: u64,
    },
    BudgetBelowBody {
        budget_bytes: u64,
        max_body_bytes: u64,
    },
}

impl fmt::Display for LimitRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("edge.limits: ")?;
        match self {
            Self::Zero { field } => write!(f, "a limit of zero (field={})", field.name()),
            Self::Below { field, least, got } => {
                write!(
                    f,
                    "too low (field={}, least={least}, got={got})",
                    field.name()
                )
            }
            Self::Above { field, most, got } => {
                write!(
                    f,
                    "too high (field={}, most={most}, got={got})",
                    field.name()
                )
            }
            Self::BudgetBelowBody {
                budget_bytes,
                max_body_bytes,
            } => write!(
                f,
                "one body does not fit the budget (body_budget_bytes={budget_bytes}, \
                 max_body_bytes={max_body_bytes})"
            ),
        }
    }
}

impl std::error::Error for LimitRefusal {}

impl EdgeLimits {
    /// The record `om-server` and `om-ares` run with. Streams per connection stay at the
    /// 256 they had: the card proposes 64, which is the owner's to say
    /// (ONE_MIND.md §8.4.44).
    pub const STATED: EdgeLimits = EdgeLimits {
        max_connections: 256,
        tls_handshake_timeout: Duration::from_secs(10),
        h1_header_read_timeout: Duration::from_secs(10),
        h1_max_headers: 100,
        h1_max_buf_bytes: 65_536,
        h2_max_concurrent_streams: 256,
        h2_max_header_list_bytes: 16_384,
        h2_max_frame_bytes: 16_384,
        h2_stream_window_bytes: 1_048_576,
        h2_connection_window_bytes: 1_048_576,
        h2_max_send_buf_bytes: 409_600,
        h2_max_pending_accept_resets: 20,
        h2_max_local_error_resets: 128,
        h2_keep_alive_interval: Duration::from_secs(20),
        h2_keep_alive_timeout: Duration::from_secs(20),
        sse_keep_alive: Duration::from_secs(15),
        stream_stall_timeout: Duration::from_secs(30),
        body_read_timeout: Duration::from_secs(30),
        body_budget_bytes: 64 * 1024 * 1024,
    };

    /// Refuses a record the protocol or the libraries cannot honour.
    pub fn check(&self, max_body_bytes: usize) -> Result<(), LimitRefusal> {
        for &field in LimitField::ALL {
            let got = self.get(field);
            // RFC 9113 §6.5.2 (frame size) and §6.9.1 (windows); `hyper`
            // panics on a read buffer under 8,192 and tokio on a semaphore
            // over its own most.
            let (least, most) = match field {
                LimitField::H1MaxBufBytes => (8_192, u64::MAX),
                LimitField::H2MaxFrameBytes => (16_384, 16_777_215),
                LimitField::H2StreamWindowBytes | LimitField::H2ConnectionWindowBytes => {
                    (1, 2_147_483_647)
                }
                LimitField::BodyBudgetBytes => (1, u64::from(u32::MAX) * BODY_UNIT),
                // `hyper` sets aside a table of this many fields for a head.
                LimitField::H1MaxHeaders => (1, 32_768),
                // Under this a request's own pseudo-fields may not fit: at 1, no
                // HTTP/2 request is served.
                LimitField::H2MaxHeaderListBytes => (1_024, u64::MAX),
                // Added to the clock, which panics past its end.
                LimitField::TlsHandshakeTimeout
                | LimitField::H1HeaderReadTimeout
                | LimitField::H2KeepAliveInterval
                | LimitField::H2KeepAliveTimeout
                | LimitField::SseKeepAlive
                | LimitField::StreamStallTimeout
                | LimitField::BodyReadTimeout => (1, 86_400_000),
                _ => (1, u64::MAX),
            };
            if got == 0 {
                return Err(LimitRefusal::Zero { field });
            }
            if got < least {
                return Err(LimitRefusal::Below { field, least, got });
            }
            if got > most {
                return Err(LimitRefusal::Above { field, most, got });
            }
        }
        let max_body_bytes = max_body_bytes as u64;
        if self.body_budget_bytes / BODY_UNIT < max_body_bytes.div_ceil(BODY_UNIT) {
            return Err(LimitRefusal::BudgetBelowBody {
                budget_bytes: self.body_budget_bytes,
                max_body_bytes,
            });
        }
        Ok(())
    }

    /// Sets every option of both protocol builders that bounds a resource.
    pub fn apply(&self, builder: &mut Builder<TokioExecutor>) {
        builder
            .http1()
            .timer(TokioTimer::new())
            .header_read_timeout(self.h1_header_read_timeout)
            .max_headers(self.h1_max_headers as usize)
            .max_buf_size(self.h1_max_buf_bytes as usize);
        builder
            .http2()
            .timer(TokioTimer::new())
            .max_concurrent_streams(self.h2_max_concurrent_streams)
            .max_header_list_size(self.h2_max_header_list_bytes)
            .max_frame_size(self.h2_max_frame_bytes)
            .adaptive_window(false)
            .initial_stream_window_size(self.h2_stream_window_bytes)
            .initial_connection_window_size(self.h2_connection_window_bytes)
            .max_send_buf_size(self.h2_max_send_buf_bytes as usize)
            .max_pending_accept_reset_streams(self.h2_max_pending_accept_resets as usize)
            .max_local_error_reset_streams(self.h2_max_local_error_resets as usize)
            .keep_alive_interval(self.h2_keep_alive_interval)
            .keep_alive_timeout(self.h2_keep_alive_timeout);
    }

    /// Every field by the name it is reported under, with its number.
    pub fn shown(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        LimitField::ALL.iter().map(|&f| (f.name(), self.get(f)))
    }
}
