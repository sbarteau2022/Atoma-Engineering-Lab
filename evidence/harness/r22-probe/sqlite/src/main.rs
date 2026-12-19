//! Provenance: written in this repository, 2026-12-18, for the R22 card
//! `evidence/review/harness-r22.txt` (section 10). Not part of the workspace
//! and not a benchmark of the harness: it sizes what ten rows in one WAL
//! transaction of an embedded SQLite file cost, for hypothesis H-OBS-2.
//! Usage: `cargo run --release -- FILE [NORMAL|FULL]`.
use rusqlite::{Connection, params};
use std::time::Instant;
fn main() -> rusqlite::Result<()> {
    let path = std::env::args().nth(1).expect("db path");
    let _ = std::fs::remove_file(&path);
    let mut db = Connection::open(&path)?;
    db.pragma_update(None, "journal_mode", "WAL")?;
    let sync = std::env::args().nth(2).unwrap_or_else(|| "NORMAL".into());
    db.pragma_update(None, "synchronous", &sync)?;
    db.execute_batch("CREATE TABLE entry(run BLOB NOT NULL, seq INTEGER NOT NULL, kind INTEGER NOT NULL, digest BLOB NOT NULL, turn INTEGER, millis INTEGER, PRIMARY KEY(run, seq)) WITHOUT ROWID; CREATE INDEX entry_kind ON entry(kind, turn);")?;
    let run = [7u8; 32];
    let turns = 2000u64;
    let mut worst = 0u128;
    let t = Instant::now();
    for turn in 0..turns {
        let one = Instant::now();
        let tx = db.transaction()?;
        for i in 0..10u64 {
            let seq = turn * 10 + i;
            let mut d = [0u8; 32];
            d[..8].copy_from_slice(&seq.to_le_bytes());
            tx.execute(
                "INSERT INTO entry VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    &run[..],
                    seq as i64,
                    (i % 6) as i64,
                    &d[..],
                    turn as i64,
                    (seq * 3) as i64
                ],
            )?;
        }
        tx.commit()?;
        worst = worst.max(one.elapsed().as_micros());
    }
    let total = t.elapsed().as_micros();
    println!(
        "synchronous {sync} turns {turns} rows {} mean_us_per_turn {} worst_us {}",
        turns * 10,
        total / turns as u128,
        worst
    );
    Ok(())
}
