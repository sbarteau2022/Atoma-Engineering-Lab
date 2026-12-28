//! A log file that somebody else changed: every single bit of a real one, and
//! every count in one made to claim more than there is. The second runs under
//! a counting allocator, so this is a test binary of its own.
//!
//! Provenance: written in this repository (2026-12-27, crate audit of om-core,
//! predictions A1, A4 and A5 of evidence/crate-audit/om-core/PREREG.txt).
#![allow(unsafe_code)]

#[path = "../../../../crates/om-core/tests/common/mod.rs"]
mod common;

use common::*;
use om_core::ir::{RequestMeasured, SamplingRule, StopReason};
use om_core::{CoreLog, RequestOpen};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// Bytes this thread holds, and the most it held at once.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

fn count(bytes: isize) {
    let _ = HELD.try_with(|h| {
        let now = h.get().0 + bytes;
        h.set((now, h.get().1.max(now)));
    });
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One request of `steps` steps, as plain data.
fn log(steps: u32) -> CoreLog {
    let dir = Dir::new("hostile-log");
    let mut l = CoreLog::new(&Inputs::new(&dir).attach().unwrap());
    l.begin(RequestOpen {
        request_id: 1,
        prompt: vec![1, 2, 3],
        sampling: SamplingRule::GREEDY,
        token_budget: steps,
        time_budget_ms: 1000,
        pages_restored: vec![],
        snapshots_restored: vec![],
    })
    .unwrap();
    for i in 0..steps {
        l.record_step(1, draft(i, i % 7, (i + 1) % 7), measured(10))
            .unwrap();
    }
    l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 99 },
    )
    .unwrap();
    l
}

#[test]
fn no_log_with_one_bit_changed_is_accepted() {
    let l = log(2);
    let mut bytes = l.encode().unwrap();
    CoreLog::decode_verified(&bytes, l.head()).unwrap();
    for bit in 0..bytes.len() * 8 {
        bytes[bit / 8] ^= 1 << (bit % 8);
        assert!(
            CoreLog::decode_verified(&bytes, l.head()).is_err(),
            "bit {bit} of {} changed, and the log was accepted",
            bytes.len() * 8
        );
        bytes[bit / 8] ^= 1 << (bit % 8);
    }
}

/// The digests and links are made anew, so the counts themselves are read.
#[test]
fn a_count_with_nothing_behind_it_reserves_little_memory() {
    const MOST: isize = 16 << 20;
    let l = log(2);
    let bytes = l.encode().unwrap();
    let (header, frames) = split(&bytes);
    let mut largest = (0, String::new());
    let mut read = |file: &[u8], head, what: String| {
        HELD.with(|h| h.set((0, 0)));
        drop(CoreLog::decode_verified(file, head));
        let peak = HELD.with(Cell::get).1;
        if peak > largest.0 {
            largest = (peak, what);
        }
    };
    for claim in (8..32).map(|n| 1u32 << n).chain([u32::MAX]) {
        for at in 0..bytes.len() - 3 {
            let mut file = bytes.clone();
            file[at..at + 4].copy_from_slice(&claim.to_le_bytes());
            read(&file, l.head(), format!("{claim} at byte {at}"));
        }
        for (f, forged) in frames.iter().enumerate() {
            for (part, len) in [
                ("body", forged.body.len()),
                ("measured", forged.measured.len()),
            ] {
                for at in 0..len.saturating_sub(3) {
                    let mut again = split(&bytes).1;
                    let target = &mut again[f];
                    let field = if part == "body" {
                        &mut target.body
                    } else {
                        &mut target.measured
                    };
                    field[at..at + 4].copy_from_slice(&claim.to_le_bytes());
                    target.digest = sha256(&target.body);
                    let (file, head) = reassemble(&header, l.identity().digest(), &again);
                    read(
                        &file,
                        head,
                        format!("{claim} in frame {f}, {part}, byte {at}"),
                    );
                }
            }
        }
    }
    println!("most held: {} bytes, for {}", largest.0, largest.1);
    assert!(
        largest.0 <= MOST,
        "{} bytes held for {}",
        largest.0,
        largest.1
    );
}

/// `cargo test --release -- --ignored --nocapture`
#[test]
#[ignore = "a measurement; it asserts nothing about time"]
fn reading_a_long_log_against_hashing_its_bytes() {
    let l = log(100_000);
    let bytes = l.encode().unwrap();
    let best = |work: &dyn Fn()| {
        (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                work();
                t.elapsed()
            })
            .min()
            .unwrap()
    };
    let read = best(&|| {
        drop(std::hint::black_box(
            CoreLog::decode_verified(&bytes, l.head()).unwrap(),
        ))
    });
    let hash = best(&|| {
        std::hint::black_box(sha256(&bytes));
    });
    println!("{} bytes: read {read:?}, hashed {hash:?}", bytes.len());
}
