//! The record of limits: what it refuses, and that every record it lets
//! through can be applied and served over HTTP/1.1 and HTTP/2 (PREREG A1).
//!
//! Provenance: written in this repository (2026-12-28, crate audit of
//! om-edge). The refusals were in `src/limits.rs` (packet XPORT-1).

mod common;

use common::{get, listen, ANSWER, WAIT};
use hyper::Version;
use om_edge::limits::{EdgeLimits, LimitField, LimitRefusal, BODY_UNIT};
use std::collections::BTreeSet;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const BODY: usize = 8 * 1024 * 1024;

type Set = fn(&mut EdgeLimits, u64);

macro_rules! count {
    ($variant:ident, $field:ident, $least:expr, $most:expr) => {
        (
            LimitField::$variant,
            (|l, v| l.$field = v.try_into().unwrap()) as Set,
            $least,
            $most,
        )
    };
}

macro_rules! millis {
    ($variant:ident, $field:ident) => {
        (
            LimitField::$variant,
            (|l, v| l.$field = Duration::from_millis(v)) as Set,
            1,
            86_400_000,
        )
    };
}

/// Every field with the least and the most `check` takes.
fn bounds() -> [(LimitField, Set, u64, u64); 19] {
    let all = u64::from(u32::MAX);
    let window = 2_147_483_647;
    [
        count!(MaxConnections, max_connections, 1, all),
        millis!(TlsHandshakeTimeout, tls_handshake_timeout),
        millis!(H1HeaderReadTimeout, h1_header_read_timeout),
        count!(H1MaxHeaders, h1_max_headers, 1, 32_768),
        count!(H1MaxBufBytes, h1_max_buf_bytes, 8_192, all),
        count!(H2MaxConcurrentStreams, h2_max_concurrent_streams, 1, all),
        count!(H2MaxHeaderListBytes, h2_max_header_list_bytes, 1_024, all),
        count!(H2MaxFrameBytes, h2_max_frame_bytes, 16_384, 16_777_215),
        count!(H2StreamWindowBytes, h2_stream_window_bytes, 1, window),
        count!(
            H2ConnectionWindowBytes,
            h2_connection_window_bytes,
            1,
            window
        ),
        count!(H2MaxSendBufBytes, h2_max_send_buf_bytes, 1, all),
        count!(
            H2MaxPendingAcceptResets,
            h2_max_pending_accept_resets,
            1,
            all
        ),
        count!(H2MaxLocalErrorResets, h2_max_local_error_resets, 1, all),
        millis!(H2KeepAliveInterval, h2_keep_alive_interval),
        millis!(H2KeepAliveTimeout, h2_keep_alive_timeout),
        millis!(SseKeepAlive, sse_keep_alive),
        millis!(StreamStallTimeout, stream_stall_timeout),
        millis!(BodyReadTimeout, body_read_timeout),
        count!(BodyBudgetBytes, body_budget_bytes, 1, all * BODY_UNIT),
    ]
}

fn with(set: Set, v: u64) -> EdgeLimits {
    let mut l = EdgeLimits::STATED;
    set(&mut l, v);
    l
}

#[test]
fn each_field_is_refused_one_past_what_it_takes() {
    let table = bounds();
    let fields: Vec<_> = table.iter().map(|row| row.0).collect();
    assert_eq!(fields, LimitField::ALL);
    let names: BTreeSet<_> = LimitField::ALL.iter().map(|f| f.name()).collect();
    assert_eq!(names.len(), 19);
    assert_eq!(EdgeLimits::STATED.check(BODY), Ok(()));
    assert_eq!(EdgeLimits::STATED.get(LimitField::BodyReadTimeout), 30_000);

    for (field, set, least, most) in table {
        for v in [least, most] {
            assert_eq!(with(set, v).check(0), Ok(()), "{field:?} {v}");
            assert_eq!(with(set, v).get(field), v, "{field:?}");
        }
        assert_eq!(
            with(set, 0).check(0),
            Err(LimitRefusal::Zero { field }),
            "{field:?}"
        );
        if least > 1 {
            let got = least - 1;
            let refused = LimitRefusal::Below { field, least, got };
            assert_eq!(with(set, got).check(0), Err(refused));
        }
        // A field of 32 bits that takes all of them has nothing past it.
        if most != u64::from(u32::MAX) {
            let got = most + 1;
            let refused = LimitRefusal::Above { field, most, got };
            assert_eq!(with(set, got).check(0), Err(refused));
        }
    }
    let mut l = EdgeLimits::STATED;
    l.body_read_timeout = Duration::from_micros(900);
    let field = LimitField::BodyReadTimeout;
    assert_eq!(l.check(BODY), Err(LimitRefusal::Zero { field }));
    l.body_read_timeout = Duration::MAX;
    assert!(matches!(l.check(BODY), Err(LimitRefusal::Above { .. })));
}

#[test]
fn a_refusal_says_the_field_and_the_numbers() {
    let mut l = EdgeLimits::STATED;
    l.h1_max_buf_bytes = 8_191;
    assert_eq!(
        l.check(BODY).unwrap_err().to_string(),
        "edge.limits: too low (field=h1_max_buf_bytes, least=8192, got=8191)"
    );
    l.h1_max_buf_bytes = 0;
    assert_eq!(
        l.check(BODY).unwrap_err().to_string(),
        "edge.limits: a limit of zero (field=h1_max_buf_bytes)"
    );
    l = EdgeLimits::STATED;
    l.h1_max_headers = 32_769;
    assert_eq!(
        l.check(BODY).unwrap_err().to_string(),
        "edge.limits: too high (field=h1_max_headers, most=32768, got=32769)"
    );
}

#[test]
fn the_budget_holds_at_least_one_whole_body() {
    let mut l = EdgeLimits::STATED;
    l.body_budget_bytes = BODY as u64;
    assert_eq!(l.check(BODY), Ok(()));
    assert_eq!(
        l.check(BODY + 1).unwrap_err().to_string(),
        "edge.limits: one body does not fit the budget (body_budget_bytes=8388608, \
         max_body_bytes=8388609)"
    );
    // Counted in units: a budget that is not a whole number of them rounds
    // down, a body rounds up.
    l.body_budget_bytes = BODY as u64 + BODY_UNIT - 1;
    assert!(l.check(BODY + 1).is_err());
}

#[test]
fn every_field_is_shown_by_its_name_with_its_number() {
    let shown: Vec<_> = EdgeLimits::STATED.shown().collect();
    assert_eq!(shown.len(), 19);
    assert_eq!(shown[0], ("max_connections", 256));
    assert_eq!(shown[18], ("body_budget_bytes", 64 * 1024 * 1024));
}

#[tokio::test]
async fn what_is_applied_is_what_the_listener_holds_to() {
    let mut limits = EdgeLimits::STATED;
    limits.h1_max_headers = 1;
    let (addr, _stop) = listen(limits).await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    let two = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Two: 2\r\n\r\n";
    s.write_all(two).await.unwrap();
    let mut said = String::new();
    let heard = tokio::time::timeout(WAIT, s.read_to_string(&mut said));
    heard.await.unwrap().unwrap();
    assert!(said.starts_with("HTTP/1.1 431 "), "{said}");
}

#[tokio::test]
async fn every_record_that_passes_is_applied_and_served() {
    let mut failed = Vec::new();
    for (field, set, least, most) in bounds() {
        for v in [least, most] {
            let limits = with(set, v);
            limits.check(0).unwrap();
            let (addr, _stop) = listen(limits).await;
            for version in [Version::HTTP_11, Version::HTTP_2] {
                // Only a clock of a millisecond may run out on a busy machine
                // before the request is written. Every other record serves the
                // first time.
                let most_tries = if v == 1 && field.name().ends_with("_ms") {
                    50
                } else {
                    1
                };
                let mut tries = 0;
                loop {
                    tries += 1;
                    match get(addr, version).await {
                        Ok((200, body)) if body == ANSWER.as_bytes() => break,
                        _ if tries < most_tries => {}
                        other => {
                            failed.push(format!("{}={v} {version:?}: {other:?}", field.name()));
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
