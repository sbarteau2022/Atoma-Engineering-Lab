//! Packet SYS (ONE_MIND.md §8.4.50, gate G-SYS-0): the system gate's crash
//! and verify legs, SYS-3 to SYS-5. `om-loop --seal` with the jailed shell
//! and the MCP test server runs against this repository's server (the CPU
//! reference executor, regulator in shadow) in a process of its own. The
//! server is killed (SIGKILL) while it serves a request; a second server
//! process takes its address with a new run directory; the harness retries
//! and finishes. Then every log is checked: the loop log replays, the killed
//! run verifies by replay to its last whole checkpoint, the second run
//! verifies by replay against its manifest, the seal joins the loop to both,
//! and the request the kill cut is the one the second server served. Last,
//! one fault is planted in each of the four logs (loop log, edge log, input
//! log, core log) and each is refused by name.
//!
//! The server process is this test binary started again on the ignored test
//! `system_gate_server_child`, so the kill is a real process kill and not a
//! dropped task. The model is the small checkpoint of `reference_model.rs`,
//! so what it says is noise: the gate proves the path (every byte served is
//! recorded, survives a crash to its last checkpoint and replays), not a
//! model. Stated limits, printed by the test: the noise model calls no tool,
//! so the shell and MCP tools are offered and not used; `om-loop dispatch
//! --coord` (two slices) is not run here (owed, §8.4.50).
//!
//! Provenance: written in this repository (packet SYS, 2026-12-24).

use super::common::*;
use super::reference_model::{template, vocabulary, write_model};
use om_harness::ir::harness_loop::EntryKind;
use om_seal::{build, verify, LoopRun, Requirement, Seal, ServerRun};
use om_server::backend::RegulatorChoice;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, ServerConfig, TextEdge};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "OM_SYSTEM_GATE_CHILD";

/// The server process. Reads `model_dir \t run_dir \t port \t port_file \t
/// stop_file` from [`CHILD_ENV`], serves until killed or until `stop_file`
/// exists, then drains and closes its run record.
#[test]
#[ignore = "the system gate's server process: started by the system gate test, not by hand"]
fn system_gate_server_child() {
    let spec = std::env::var(CHILD_ENV).unwrap_or_else(|_| {
        panic!("{CHILD_ENV} is not set: this test is the server process the system gate test starts (the_system_gate_survives_a_server_kill_and_every_log_verifies)")
    });
    let f: Vec<&str> = spec.split('\t').collect();
    let [model_dir, run_dir, port, port_file, stop_file] = f[..] else {
        panic!(
            "{CHILD_ENV} needs five tab-separated fields, found {}",
            f.len()
        );
    };
    let (identity, engine_spec) = attach(
        om_discover::discover(Path::new(model_dir)).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let cfg = ReferenceConfig {
        // 8,192 tokens, the context window the loop below is told. The
        // default 256 pages hold half of it, and the prompt (the tools'
        // descriptions at a token a byte) with 2,048 tokens of answer was
        // within a page of that: one sentence more in a description and the
        // engine refused the first request.
        pages: 512,
        regulator: RegulatorChoice::Shadow,
        ..ReferenceConfig::default()
    };
    let (backend, engine) = {
        let _guard = rt.enter();
        start_reference(identity, engine_spec, cfg, Path::new(run_dir)).unwrap()
    };
    let text = Arc::new(TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    ));
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(format!("127.0.0.1:{port}")))
        .unwrap();
    let bound = listener.local_addr().unwrap().port();
    let tmp = format!("{port_file}.tmp");
    std::fs::write(&tmp, bound.to_string()).unwrap();
    std::fs::rename(&tmp, port_file).unwrap();
    let stop = PathBuf::from(stop_file);
    let server = rt.spawn(serve(
        listener,
        engine,
        ServerConfig {
            text: Some(text),
            ..ServerConfig::default()
        },
        async move {
            while !stop.exists() {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        },
    ));
    rt.block_on(server).unwrap().unwrap();
    rt.block_on(backend.shutdown()).unwrap();
}

struct ServerProc {
    child: Child,
    port: u16,
    stop: PathBuf,
}

/// A test that fails leaves no server behind: it would hold the test's
/// output open, and a caller that reads to its end would wait for ever.
impl Drop for ServerProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_server(model: &Path, run_dir: &Path, port: u16, tag: &Path) -> ServerProc {
    let port_file = tag.with_extension("port");
    let stop = tag.with_extension("stop");
    let spec = [
        model.to_str().unwrap(),
        run_dir.to_str().unwrap(),
        &port.to_string(),
        port_file.to_str().unwrap(),
        stop.to_str().unwrap(),
    ]
    .join("\t");
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "system_gate::system_gate_server_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, spec)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("the server process did not start");
    let start = Instant::now();
    let port = loop {
        if let Ok(t) = std::fs::read_to_string(&port_file) {
            break t.trim().parse::<u16>().unwrap();
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the server process wrote no port in 60 s: {}",
            port_file.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    ServerProc { child, port, stop }
}

fn file_len(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

fn edge_frames(run_dir: &Path) -> u64 {
    let len = file_len(&run_dir.join(om_server::edge_log::FILE_EDGE_LOG));
    len.saturating_sub(om_server::edge_log::EDGE_HEADER_LEN as u64)
        / om_server::edge_log::EDGE_FRAME_LEN as u64
}

fn checkpoints(run_dir: &Path) -> u64 {
    // Packet WAL-2: the journal holds frames and checkpoints, so count the
    // whole checkpoints it holds (none before it exists).
    om_drive::journal::read_checkpoints(run_dir).map_or(0, |c| c.all.len() as u64)
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let t = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &t);
        } else {
            std::fs::copy(e.path(), t).unwrap();
        }
    }
}

fn flip(path: &Path, at: usize) {
    let mut b = std::fs::read(path).unwrap();
    assert!(at < b.len(), "{} has {} bytes", path.display(), b.len());
    b[at] ^= 1;
    std::fs::write(path, b).unwrap();
}

fn refused<T>(r: Result<T, om_ir::OmError>) -> String {
    match r {
        Ok(_) => panic!("a planted fault was accepted"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn the_system_gate_survives_a_server_kill_and_every_log_verifies() {
    let dir = TempDir::new("system-gate");
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    write_model(&model);
    let (run_a, run_b) = (dir.path().join("server-a"), dir.path().join("server-b"));
    let out = dir.path().join("loop");
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "List the files in the shared folder, then say ab.").unwrap();
    let mcp = mcp_server_path();
    let mcp_digest = om_harness_mcp::file_sha256(&mcp).unwrap().to_string();

    // Leg 2: the harness on the engine, over HTTP, in processes of their own.
    let mut a = start_server(&model, &run_a, 0, &dir.path().join("a"));
    let port = a.port;
    let mut lp = Command::new(recorder_path())
        .args(["--endpoint", &format!("http://127.0.0.1:{port}")])
        .args(["--model", "reference", "--out"])
        .arg(&out)
        .args([
            "--context-window",
            "8192",
            "--max-output-tokens",
            "2048",
            "--max-turns",
            "2",
            "--seal",
            "--tokens-unlimited",
            "--shell-write",
            shared.to_str().unwrap(),
            "--mcp-server",
            mcp.to_str().unwrap(),
            "--mcp-server-sha256",
            &mcp_digest,
            "--mcp-tool",
            "echo",
        ])
        .arg(&task)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("om-loop did not start");

    // Leg 3: the kill lands while the server is generating for an admitted
    // request: one edge frame, and two more checkpoints after it was seen.
    let start = Instant::now();
    let mut seen_at: Option<u64> = None;
    loop {
        if let Some(status) = lp.try_wait().unwrap() {
            let o = lp.wait_with_output().unwrap();
            panic!(
                "om-loop ended ({status}) before the kill could land: edge frames={}, checkpoints={}\n{}\n{}",
                edge_frames(&run_a),
                checkpoints(&run_a),
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
        }
        let c = checkpoints(&run_a);
        match seen_at {
            None if edge_frames(&run_a) >= 1 => seen_at = Some(c),
            Some(s) if c >= s + 2 => break,
            _ => {}
        }
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "no admitted request in 120 s: edge frames={}, checkpoints={c}",
            edge_frames(&run_a)
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    a.child.kill().unwrap();
    a.child.wait().unwrap();
    let killed_at = (edge_frames(&run_a), checkpoints(&run_a));
    let mut b = start_server(&model, &run_b, port, &dir.path().join("b"));
    assert_eq!(b.port, port);
    let o = lp.wait_with_output().unwrap();
    let say = format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    std::fs::write(&b.stop, b"").unwrap();
    assert!(b.child.wait().unwrap().success(), "server b did not close");
    assert!(
        out.join("loop.head").is_file(),
        "om-loop left no run: {say}"
    );

    // Leg 4: every log verifies.
    let run = LoopRun::open(&out).expect("the loop log replays");
    let (identity, spec) = attach(
        om_discover::discover(&model).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let _ = identity;
    let attached = om_server::reference::attached_entries().unwrap();
    let attached = Some(&attached[..]);
    let ua = om_drive::verify_unclosed(&run_a, &spec, attached).expect("the killed run replays");
    assert!(ua.fault.is_none(), "a kill leaves no fault text");
    let sa = ServerRun::open_unclosed(&run_a).unwrap();
    let sb = ServerRun::open(&run_b).unwrap();
    om_drive::verify_run(&run_b, sb.manifest.digest(), &spec, attached)
        .expect("the second run replays");
    assert_eq!(sa.unclosed.unwrap().digest(), ua.checkpoint_digest);

    // The attempt the kill cut is the one the second server served: the
    // same request bytes reached both, and the loop recorded no ticket for
    // the cut one.
    let sealed: Vec<_> = run
        .log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Sealed {
                turn, attempt, at, ..
            } => Some((*turn, *attempt, *at)),
            _ => None,
        })
        .collect();
    let cut = sa
        .edge
        .frames
        .last()
        .expect("the killed server admitted a request");
    assert!(
        sa.closed(cut.ticket).is_none(),
        "the cut request has no receipt in the killed run"
    );
    let retried = sb
        .edge
        .frames
        .iter()
        .find(|f| f.body == cut.body)
        .unwrap_or_else(|| panic!("no request the second server admitted has the cut request's body: {sealed:?}\n{say}"));
    let at_b = sealed
        .iter()
        .find(|(_, _, at)| *at == Some((sb.id.record, retried.ticket)))
        .unwrap_or_else(|| {
            panic!("the loop recorded no attempt served by the second server: {sealed:?}")
        });
    assert!(
        sealed
            .iter()
            .any(|(t, k, at)| *t == at_b.0 && *k < at_b.1 && at.is_none()),
        "the cut attempt is recorded before the retry with no ticket: {sealed:?}"
    );

    // The seal joins the loop to both server runs.
    let servers = vec![sa, sb];
    let body = build(&run, &servers).unwrap();
    assert!(body.records[0].unclosed && !body.records[1].unclosed);
    let seal = Seal {
        body,
        auth: Vec::new(),
    };
    let bytes = seal.encode();
    let v = verify(&bytes, &run, &servers, Requirement::Unsigned, &[]).unwrap();
    println!(
        "system gate: killed at edge_frames={} checkpoints={}; unclosed run verified to checkpoint {} ({} checkpoints, torn {} bytes); seal calls={} served={} closed={}; loop entries={}",
        killed_at.0,
        killed_at.1,
        ua.checkpoint.seq,
        ua.checkpoints,
        ua.torn_checkpoint_bytes,
        v.calls,
        v.served,
        v.closed,
        run.log.entries().len()
    );
    println!("system gate: not run here: tools called (the noise model calls none); om-loop dispatch --coord with two slices");

    // Planted faults, one per log, each on a copy.
    let plant = |name: &str, from: &Path| {
        let to = dir.path().join(format!("fault-{name}"));
        copy_dir(from, &to);
        to
    };
    // Loop log: one byte of the first entry after the header.
    let f = plant("loop", &out);
    let log = std::fs::read_dir(&f)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.file_name().is_some_and(|n| n == "loop.log"))
        .expect("loop.log");
    flip(&log, file_len(&log) as usize - 40);
    let e = refused(LoopRun::open(&f));
    assert!(
        e.contains("harness.loop.log") && e.contains("entry="),
        "{e}"
    );
    println!("planted loop log fault: {e}");
    // Edge log of the closed run.
    let f = plant("edge", &run_b);
    flip(
        &f.join(om_server::edge_log::FILE_EDGE_LOG),
        om_server::edge_log::EDGE_HEADER_LEN + 20,
    );
    let e = refused(ServerRun::open(&f));
    assert!(e.contains("frame=1"), "{e}");
    println!("planted edge log fault: {e}");
    // Input log of the killed run, inside a checkpoint before its last.
    let f = plant("inputs", &run_a);
    // Packet WAL-2: an unclosed run's input frames live in the journal. A
    // record is five u64 tails, then each log's new frames (inputs first),
    // then its checkpoint; flip a byte inside the input frames of the last
    // record but one that has any.
    let journal = f.join(om_drive::journal::FILE_CHECKPOINTS);
    let found = om_drive::journal::read_checkpoints(&f).unwrap();
    let bytes = std::fs::read(&journal).unwrap();
    let input_frames = |s: u64| {
        let s = s as usize;
        let tail = u64::from_le_bytes(bytes[s..s + 8].try_into().unwrap()) as usize;
        (tail > 0).then_some(s + 40 + tail - 9)
    };
    let last = found.starts.len() - 1;
    let at = found.starts[..last]
        .iter()
        .rev()
        .find_map(|&s| input_frames(s))
        .expect("a record before the last with input frames");
    flip(&journal, at);
    let e = refused(om_drive::verify_unclosed(&f, &spec, attached));
    assert!(e.contains("file=inputs.log"), "{e}");
    println!("planted input log fault: {e}");
    // The last record, however damaged, reads as a write that did not finish:
    // it is dropped and counted, and the run verifies up to the one before.
    let f = plant("last-record", &run_a);
    let journal = f.join(om_drive::journal::FILE_CHECKPOINTS);
    flip(&journal, found.ends[last] as usize - 1);
    let u = om_drive::verify_unclosed(&f, &spec, attached).unwrap();
    assert_eq!(u.checkpoints, last);
    assert!(u.torn_checkpoint_bytes > 0);
    // Core log of the closed run.
    let f = plant("core", &run_b);
    let core = f.join(om_drive::run::FILE_CORE);
    flip(&core, file_len(&core) as usize - 9);
    let e = refused(om_drive::verify_run(
        &f,
        servers[1].manifest.digest(),
        &spec,
        attached,
    ));
    assert!(e.contains("file=core.log"), "{e}");
    println!("planted core log fault: {e}");
}
