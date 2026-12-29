//! PR-RESTORE-PARTS, a probe branch's file, never merged: the wall time of
//! named parts of the driver's thread (and, `w-`, of the store's writer).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

type Parts = BTreeMap<&'static str, (u64, u64)>;
static PARTS: Mutex<Parts> = Mutex::new(BTreeMap::new());

pub fn part<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    let ns = t.elapsed().as_nanos() as u64;
    let mut p = PARTS.lock().unwrap();
    let e = p.entry(name).or_default();
    *e = (e.0 + ns, e.1 + 1);
    out
}

/// What was added since the last call: nanoseconds and calls by name.
pub fn take() -> Parts {
    std::mem::take(&mut PARTS.lock().unwrap())
}
