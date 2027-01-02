//! A sealed run reported with the records of the servers that answered it:
//! om-seal's two recorded server runs, each with a times log written here, so
//! that every number a report takes from one is known.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

// om-seal's writer of a sealed harness run. Its `fixture` paths are that
// crate's own, so the folders are found here.
#[path = "../../om-seal/tests/common/mod.rs"]
mod seal;

use om_report::{check, compile};
use om_seal::{LoopRun, ServerRun};
use om_times::{Side, What, Writer};
use seal::{unrecorded, write_loop, Call, TempDir};
use std::path::{Path, PathBuf};

/// A copy of the server run `name` under `at`, and the call it served.
fn server(at: &Path, name: &str) -> (PathBuf, Call) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../om-seal/tests/fixtures")
        .join(name);
    let dir = at.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for file in std::fs::read_dir(fixture.join("server")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
    }
    let run = ServerRun::open(&dir).unwrap();
    let frame = &run.edge.frames[0];
    let call = Call {
        at: Some((run.id.record, frame.ticket)),
        request_id: Some(frame.edge_id),
        request: std::fs::read(fixture.join("request.bin")).unwrap(),
    };
    (dir, call)
}

fn ticket(call: &Call) -> u64 {
    call.at.unwrap().1
}

fn admitted(ticket: u64) -> What {
    What::Admitted { ticket }
}

fn step(plan: u64, tokens: &[(u64, u32)]) -> What {
    What::Step {
        plan,
        status: 0,
        engine: None,
        tokens: tokens.to_vec(),
    }
}

/// Writes the server's times log again, each frame some milliseconds after
/// the one before, and gives when each was written.
fn times(dir: &Path, said: &[(u64, What)]) -> Vec<u64> {
    let identity = ServerRun::open(dir).unwrap().id.identity;
    std::fs::remove_file(dir.join("times.log")).unwrap();
    let mut log = Writer::create(dir, Side::Server, identity).unwrap();
    for (after, what) in said {
        std::thread::sleep(std::time::Duration::from_millis(*after));
        log.append(what).unwrap();
    }
    log.close().unwrap();
    let read = om_times::read(dir).unwrap().unwrap();
    read.frames.iter().map(|f| f.at).collect()
}

#[test]
fn each_call_is_given_its_own_requests_steps() {
    let t = TempDir::new("report-served");
    let ((a, one), (b, two)) = (server(&t.0, "a"), server(&t.0, "b"));
    let (ta, tb) = (ticket(&one), ticket(&two));
    let other = ta + 7;
    // Another request runs beside the first. A step that gives a request no
    // token is none of its steps, and may name one the log never admitted.
    let at = times(
        &a,
        &[
            (20, admitted(ta)),
            (1, admitted(other)),
            (30, step(1, &[(ta, 2), (other, 5), (999, 0)])),
            (10, step(2, &[(ta, 0), (other, 1)])),
            (5, step(3, &[(ta, 3)])),
            (50, step(4, &[(ta, 4)])),
            (20, What::Ended { ticket: ta }),
            (1, What::Ended { ticket: other }),
        ],
    );
    let bt = times(
        &b,
        &[
            (25, admitted(tb)),
            (15, step(1, &[(tb, 11)])),
            (5, What::Ended { ticket: tb }),
        ],
    );
    let run = t.0.join("loop");
    write_loop(&run, &[one, two, unrecorded()]);
    let records = [a.clone(), b.clone()];
    let out = t.0.join("out");
    compile(&run, &records, &out).unwrap();
    check(&run, &records, &out).unwrap();

    let log = std::fs::read_to_string(out.join("agents/loop.json")).unwrap();
    let mut gaps = [at[4] - at[2], at[5] - at[4]];
    gaps.sort_unstable();
    let [short, long] = gaps;
    let first = format!(
        r#"{{"ticket": {ta}, "tokens": 9, "first_token_ns": {}, "ended_ns": {}, "gap_ns": {{"count": 2, "median": {short}, "p95": {long}, "longest": {long}}}}}"#,
        at[2] - at[0],
        at[6] - at[0],
    );
    let second = format!(
        r#"{{"ticket": {tb}, "tokens": 11, "first_token_ns": {}, "ended_ns": {}, "gap_ns": {{"absent": "#,
        bt[1] - bt[0],
        bt[2] - bt[0],
    );
    // The log breaks a long object over lines.
    let tight = |text: &str| text.split_whitespace().collect::<String>();
    assert!(tight(&log).contains(&tight(&first)), "{first}\n{log}");
    assert!(tight(&log).contains(&tight(&second)), "{second}\n{log}");

    let servers = records.map(|d| ServerRun::open(&d).unwrap());
    let body = om_seal::build(&LoopRun::open(&run).unwrap(), &servers).unwrap();
    let sealed = format!(r#""seal_body": "{}""#, body.digest());
    assert!(log.contains(&sealed), "{sealed}\n{log}");
}

#[test]
fn a_record_that_does_not_fit_the_seal_is_refused() {
    let t = TempDir::new("report-unfit");
    let ((a, one), (b, two)) = (server(&t.0, "a"), server(&t.0, "b"));
    let (ta, tb) = (ticket(&one), ticket(&two));
    let run = t.0.join("loop");
    write_loop(&run, &[one, two]);
    let both = [a.clone(), b];
    let refused = |records: &[PathBuf]| {
        let out = t.0.join("out");
        let why = compile(&run, records, &out).unwrap_err();
        assert!(!out.exists(), "{why}");
        why
    };
    // One server's record is not given.
    let why = refused(&both[..1]);
    assert!(why.contains("no given directory holds"), "{why}");
    // The times log does not hold the call's request.
    times(&a, &[(1, admitted(ta + 7)), (1, step(1, &[(ta + 7, 1)]))]);
    let why = refused(&both);
    assert!(why.contains("lacks a request of its record"), "{why}");
    // It gives tokens to, or ends, a request it never admitted.
    for stray in [step(1, &[(tb + 9, 1)]), What::Ended { ticket: tb + 9 }] {
        times(&a, &[(1, admitted(ta)), (1, stray)]);
        let why = refused(&both);
        assert!(why.contains("never admitted"), "{why}");
    }
}

/// BOARD-1: with the server's record the board holds its frames, each at the
/// log's own reading; with an untimed one it says not recorded, and with none
/// no access.
#[test]
fn the_board_holds_the_servers_frames_or_says_which_kind_of_lack() {
    let t = TempDir::new("report-board");
    let (a, one) = server(&t.0, "a");
    let ticket = ticket(&one);
    let at = times(
        &a,
        &[
            (2, admitted(ticket)),
            (3, step(1, &[(ticket, 1)])),
            (3, step(2, &[(ticket, 3)])),
            (1, What::Ended { ticket }),
        ],
    );
    let run = t.0.join("loop");
    write_loop(&run, &[one]);
    let page = |name: &str, records: &[PathBuf]| {
        let out = t.0.join(name);
        compile(&run, records, &out).unwrap();
        check(&run, records, &out).unwrap();
        let text = std::fs::read_to_string(out.join("board.html")).unwrap();
        text.split_whitespace().collect::<String>()
    };
    let records = [a.clone()];
    let text = page("timed", &records);
    let request = format!("[[{ticket},{},{},{},4]]", at[0], at[1], at[3]);
    let steps = format!("[[{},[0,1],[]],[{},[0,3],[]]]", at[1], at[2]);
    assert!(text.contains(&format!(r#""requests":{request}"#)), "{text}");
    assert!(text.contains(&format!(r#""steps":{steps}"#)), "{text}");
    assert!(page("none", &[]).contains(r#""servers":{"no_access":"#));
    std::fs::remove_file(a.join("times.log")).unwrap();
    assert!(page("untimed", &records).contains(r#""servers":[{"not_recorded":"#));
}

/// BOARD-1 (night review 2027-01-02): a step the engine ran stands with its
/// three engine times, each the gap between two stamps, and the memory held
/// after it with every reading, the most ever in use included.
#[test]
fn the_board_holds_the_engine_times_and_the_memory_of_a_step() {
    let t = TempDir::new("report-board-engine");
    let (a, one) = server(&t.0, "a");
    let ticket = ticket(&one);
    let ran = What::Step {
        plan: 1,
        status: 0,
        engine: Some(om_times::EngineStamps {
            submit: 10,
            start: 13,
            exec_end: 20,
            done: 26,
        }),
        tokens: vec![(ticket, 2)],
    };
    let held = What::Memory(om_times::Held {
        active: Some(5),
        cache: None,
        peak: Some(99),
        pages_used: 1,
        pages: 8,
        states_used: 2,
        states: 4,
    });
    let at = times(
        &a,
        &[
            (2, admitted(ticket)),
            (2, ran),
            (1, held),
            (1, What::Ended { ticket }),
        ],
    );
    let run = t.0.join("loop");
    write_loop(&run, &[one]);
    let out = t.0.join("report");
    let records = [a.clone()];
    compile(&run, &records, &out).unwrap();
    let text = std::fs::read_to_string(out.join("board.html")).unwrap();
    let text: String = text.split_whitespace().collect();
    let steps = format!(r#""steps":[[{},[0,2],[3,7,6]]]"#, at[1]);
    assert!(text.contains(&steps), "{text}");
    let held = format!(r#""held":[[{},1,8,2,4,5,-1,99]]"#, at[2]);
    assert!(text.contains(&held), "{text}");
}
