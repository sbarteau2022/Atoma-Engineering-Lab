//! What a socket cannot show: the class of each path, the caps on streams,
//! and that no answer of a route is made without an admission.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25).

use super::*;

#[test]
fn a_path_has_the_class_of_its_row_and_everything_else_is_unknown() {
    use hyper::Method as M;
    let of = |m: &M, p: &str| class_of(named(m, p));
    let id = "a".repeat(64);
    for (method, pattern, class) in ROUTES {
        let path = pattern.replace("{run}", &id).replace("{digest}", &id);
        let (m, other) = match method {
            Method::Get => (M::GET, M::DELETE),
            Method::Post => (M::POST, M::PUT),
        };
        assert_eq!(of(&m, &path), Class::from(*class), "{pattern}");
        assert_eq!(of(&other, &path), Class::Unknown, "{pattern}");
        assert!(matches!(named(&other, &path), Named::OtherMethod(_)));
        for near in [format!("{path}/"), format!("/{path}"), format!("{path}x/y")] {
            assert_eq!(of(&m, &near), Class::Unknown, "{near}");
        }
    }
    assert_eq!(of(&M::HEAD, "/v1/runs"), Class::Read);
    assert_eq!(
        named(&M::PUT, "/v1/runs"),
        Named::OtherMethod("GET, HEAD, POST")
    );
    for p in [
        "",
        "*",
        "/app",
        "/V1/runs",
        "/v1//runs",
        "/v1/runs/%2e%2e/events/x",
    ] {
        assert_eq!(of(&M::GET, p), Class::Unknown, "{p}");
    }
}

#[test]
fn the_roles_open_what_the_design_says() {
    let opens = |c: Class| Role::ALL.map(|r| c.opens_to(r));
    assert_eq!(opens(Class::Read), [true, true, true]);
    assert_eq!(opens(Class::Act), [false, true, true]);
    assert_eq!(opens(Class::Unknown), [false, true, true]);
    assert_eq!(opens(Class::Own), [false, false, true]);
    assert_eq!(Role::ALL, [Role::Viewer, Role::Operator, Role::Owner]);
    let public: Vec<_> = Class::ALL.iter().filter(|c| c.public()).collect();
    assert_eq!(public, [&Class::Public]);
}

#[test]
fn one_place_too_many_of_one_and_of_all_is_refused_until_one_ends() {
    let s = Places::new("streams", MAX_STREAMS_EACH, MAX_STREAMS);
    let refused = |who, words: &str| {
        let f = s.take([who; 32]).err().unwrap();
        assert_eq!((f.status.as_u16(), f.code), (429, "streams"));
        assert!(f.detail.contains(words), "{}", f.detail);
    };
    let mut open: Vec<Place> = (0..8).map(|_| s.take([1; 32]).unwrap()).collect();
    refused(1, "this principal has as many streams open as allowed (8)");
    for who in 2..=8 {
        open.extend((0..8).map(|_| s.take([who; 32]).unwrap()));
    }
    refused(9, "the edge has as many streams open as allowed (64)");
    drop(open.remove(0));
    let again = s.take([1; 32]).unwrap();
    // An answer that is dropped half sent gives its place back.
    let answer = Answer::Events {
        rest: Vec::new().into_iter(),
        _place: again,
    };
    assert!(s.take([1; 32]).is_err());
    drop(answer);
    assert!(s.take([1; 32]).is_ok());
    drop(open);
    assert!(s.open.lock().unwrap().is_empty());
}

#[test]
fn a_query_is_the_run_lists_alone_and_exact() {
    let runs = named(&hyper::Method::GET, "/v1/runs");
    let id = "0f".repeat(32);
    let ok = |q: &str| page(runs, Some(q)).unwrap();
    assert_eq!(page(runs, None).unwrap().limit, 100);
    assert_eq!(ok("limit=7").limit, 7);
    let both = ok(&format!("after={id}&limit=1"));
    assert_eq!((both.after, both.limit), (Some(RunId([15; 32])), 1));
    let upper = id.to_uppercase();
    for q in [
        "",
        "limit=0",
        "limit=101",
        "limit=07",
        "limit=+7",
        "limit=",
        "limit=1&limit=1",
        "after=",
        "after=x",
        &format!("after={upper}"),
        "limit=1&",
        "access_token=s3cret",
        "x",
        &format!("after={id}&after={id}"),
    ] {
        let e = page(runs, Some(q)).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST, "{q}");
        assert!(!e.detail.contains("s3cret"));
    }
    let post = named(&hyper::Method::POST, "/v1/runs");
    for other in [post, named(&hyper::Method::GET, "/healthz"), Named::Nothing] {
        assert!(page(other, Some("limit=1")).is_err());
    }
}

/// An edge over a root of its own with one committed run in it, and the
/// folder all of it is in.
fn edge(tag: &str) -> (Arc<Edge>, PathBuf) {
    edge_with(tag, None)
}

fn edge_with(tag: &str, library: Option<Library>) -> (Arc<Edge>, PathBuf) {
    let dir = std::env::temp_dir().join(format!("om-ares-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    om_private::keep(&dir).unwrap();
    let file = dir.join("principals");
    let digest = |t: &str| om_gate::CredentialDigest::of(t.as_bytes()).digest();
    let text = format!(
        "{}\noperator ann {}\nowner olga {}\n",
        om_gate::FILE_HEADER,
        digest(ANN),
        digest(OLGA)
    );
    let mut own = om_private::new_own(&file).unwrap();
    std::io::Write::write_all(&mut own, text.as_bytes()).unwrap();
    let principals = om_gate::Principals::read(&file).unwrap();
    let root = dir.join("root");
    let run = root.join("runs/one");
    std::fs::create_dir_all(run.join("store")).unwrap();
    let from = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../evidence/m1/harness/three-step"
    );
    let from = Path::new(from);
    for f in ["loop.log", "loop.head", "plan.bin"] {
        std::fs::copy(from.join(f), run.join(f)).unwrap();
    }
    for f in std::fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), run.join("store").join(f.file_name())).unwrap();
    }
    crate::root::add(&root, &principals, "ann", "one").unwrap();
    let (edge, said) = Edge::open(Config {
        root,
        principals,
        log: dir.join("auth.log"),
        hosts: HostPolicy::local(),
        facts: None,
        library,
        app: None,
    })
    .unwrap();
    assert_eq!(said, Vec::<String>::new());
    (Arc::new(edge), dir)
}

const ANN: &str = "an-operator-of-the-app-edge-0123456789ab";
const OLGA: &str = "an-owner-of-the-app-edge-0123456789abcde";

async fn ask_replay(edge: &Arc<Edge>, token: &str) -> (u16, Bytes) {
    let id = Digest(edge.all()[0].id.0);
    let req = Request::post(format!("/v1/runs/{id}/replay"))
        .header("host", "127.0.0.1")
        .header("authorization", format!("Bearer {token}"))
        .body(String::new())
        .unwrap();
    let resp = served(edge, req).await.unwrap_or_else(Response::from);
    let status = resp.status().as_u16();
    let Answer::Whole(body) = resp.into_body() else {
        panic!("not one document")
    };
    (status, body)
}

fn code(body: &Bytes) -> String {
    from_json::<EdgeError>(body).unwrap().code
}

#[test]
fn a_second_replay_of_one_and_a_third_of_all_wait_for_none() {
    let (edge, dir) = edge("caps");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let ann = om_gate::CredentialDigest::of(ANN.as_bytes()).digest().0;
        let hers = edge.replays.take(ann).unwrap();
        let (status, body) = ask_replay(&edge, ANN).await;
        assert_eq!((status, code(&body)), (429, "replays".into()));
        assert_eq!(ask_replay(&edge, OLGA).await.0, 200);
        let other = edge.replays.take([1; 32]).unwrap();
        assert_eq!(ask_replay(&edge, OLGA).await.0, 429);
        drop((hers, other));
        // Each gives its place back when it is done.
        for _ in 0..3 {
            assert_eq!(ask_replay(&edge, ANN).await.0, 200);
        }
    });
    assert!(edge.replays.open.lock().unwrap().is_empty());
    assert_eq!(edge.acts.lock().unwrap().replays().len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The caller goes away while the replay runs: the work keeps its place and
/// is written down.
#[test]
fn a_replay_whose_caller_is_gone_keeps_its_place_and_is_written_down() {
    let (edge, dir) = edge("gone");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // Held, so that the work cannot end before it was looked at.
        let acts = edge.acts.lock().unwrap();
        let mut asked = Box::pin(ask_replay(&edge, ANN));
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(asked.as_mut().poll(&mut cx).is_pending());
        drop(asked);
        assert_eq!(edge.replays.open.lock().unwrap().len(), 1);
        drop(acts);
        while !edge.replays.open.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    });
    assert_eq!(edge.acts.lock().unwrap().replays().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Entries were cut under the running edge, and the record still verifies.
#[test]
fn a_receipt_is_not_given_for_a_place_that_holds_another_entry() {
    let (edge, dir) = edge("moved");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (entry, at) = {
        let all = edge.entries.read().unwrap();
        let (d, at) = all.iter().find(|(_, at)| at.2 == 1).unwrap();
        (Digest(*d), *at)
    };
    let ask = || runtime.block_on(receipt(&edge, Some(&entry.to_string())));
    assert!(ask().is_ok());
    for place in [0, 2, 10_000] {
        edge.entries
            .write()
            .unwrap()
            .insert(entry.0, (at.0, at.1, place));
        let Err(e) = ask() else {
            panic!("a receipt at {place}")
        };
        assert_eq!(
            (e.status, e.code),
            (StatusCode::CONFLICT, "record_does_not_verify")
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_verdict_that_cannot_be_written_down_is_not_given() {
    let (edge, dir) = edge("unwritten");
    let log = dir.join("root/edge.log");
    edge.acts.lock().unwrap().unwritable(&log);
    let before = std::fs::read(&log).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for words in ["cannot write the entry", "no act is taken"] {
        let (status, body) = runtime.block_on(ask_replay(&edge, OLGA));
        assert_eq!((status, code(&body)), (503, "not_recorded".into()));
        let e: EdgeError = from_json(&body).unwrap();
        assert!(e.detail.contains(words), "{}", e.detail);
    }
    assert_eq!(std::fs::read(&log).unwrap(), before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_replay_did_not_pass_by_what_nobody_looked_at() {
    use crate::view::{LegVerdict as V, ReplayLeg};
    let of = |all: &[V]| {
        let legs: Vec<_> = all
            .iter()
            .map(|v| ReplayLeg {
                name: "x".into(),
                verdict: *v,
                first_fault: None,
            })
            .collect();
        verdict(&legs)
    };
    assert_eq!(of(&[V::Pass, V::Pass]), V::Pass);
    assert_eq!(of(&[V::Pass, V::NotRun]), V::NotRun);
    assert_eq!(of(&[V::NotRun, V::Fail, V::Pass]), V::Fail);
    assert_eq!(of(&[]), V::NotRun);
}

/// The command refuses the address before this is asked; this is asked of
/// the socket that is really there.
#[test]
fn a_socket_that_is_not_loopback_is_not_served() {
    let (edge, dir) = edge("any");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = runtime.block_on(async {
        let any = TcpListener::bind("0.0.0.0:0").await.unwrap();
        serve(any, edge, std::future::ready(())).await
    });
    assert!(e.unwrap_err().contains("not a loopback address"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A library whose one plan is run by `program`, which is no `om-loop`: it
/// shows what the edge does when the program does not do its work.
fn library(program: &Path, seat: bool) -> (Library, String) {
    let bytes = b"a plan".to_vec();
    let digest = Digest(crate::sha256(&[&bytes]));
    let plan = Plan {
        name: "one".into(),
        digest,
        bytes,
        wall: Duration::from_secs(30),
        coordinated: seat,
        seat,
    };
    let ask = format!(r#"{{"plan":"{digest}","task":"x","seat":false}}"#);
    (Library::of(program, vec![plan], vec!["/kept".into()]), ask)
}

async fn ask_start(edge: &Arc<Edge>, body: &str) -> (u16, Bytes) {
    ask_act(edge, "/v1/runs", body).await
}

async fn ask_act(edge: &Arc<Edge>, path: &str, body: &str) -> (u16, Bytes) {
    let req = Request::post(path)
        .header("host", "127.0.0.1")
        .header("authorization", format!("Bearer {ANN}"))
        .header("content-type", "application/json; charset=utf-8")
        .body(body.to_string())
        .unwrap();
    let resp = served(edge, req).await.unwrap_or_else(Response::from);
    let status = resp.status().as_u16();
    let Answer::Whole(body) = resp.into_body() else {
        panic!("not one document")
    };
    (status, body)
}

/// What the edge says of its last run once that is over.
fn last(edge: &Edge) -> RunState {
    while edge.live().count > 0 {
        std::thread::sleep(Duration::from_millis(2));
    }
    let runs = edge.all();
    unclosed(&edge.root, &runs.last().unwrap().stand)
}

fn now<T>(work: impl Future<Output = T>) -> T {
    let mut runtime = tokio::runtime::Builder::new_current_thread();
    runtime.enable_all().build().unwrap().block_on(work)
}

#[test]
fn a_program_that_does_not_run_or_leaves_no_record_failed() {
    let failed = |hole: &str| RunState::Failed { hole: hole.into() };
    let cannot = std::env::temp_dir().join(format!("om-ares-program-{}", std::process::id()));
    std::fs::write(&cannot, "no program").unwrap();
    for (tag, program, want) in [
        ("false", Path::new("/usr/bin/false"), "not_closed"),
        ("true", Path::new("/usr/bin/true"), "not_closed"),
        ("cannot", &cannot, "not_started"),
    ] {
        let (library, ask) = library(program, false);
        let (edge, dir) = edge_with(tag, Some(library));
        let (status, body) = now(ask_start(&edge, &ask));
        assert_eq!(status, 202, "{body:?}");
        assert_eq!(last(&edge), failed(want));
        assert!(edge.started.open.lock().unwrap().is_empty());
        // The run is there, by the entry and by its id.
        assert_eq!(edge.runs(), 2);
        let ended = edge.acts().started()[0].ended.unwrap();
        assert_eq!(ended == How::NotStarted, want == "not_started");
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::remove_file(cannot).unwrap();
}

#[test]
fn nothing_is_started_that_could_not_be_written_down_or_ended() {
    let (library, ask) = library(Path::new("/usr/bin/true"), false);
    let (edge, dir) = edge_with("unstarted", Some(library));
    // All of the edge's places are taken, by others.
    let taken: Vec<_> = (0..16)
        .map(|n| edge.started.take([n; 32]).unwrap())
        .collect();
    let (status, body) = now(ask_start(&edge, &ask));
    assert_eq!((status, code(&body)), (429, "runs".into()));
    drop(taken);
    let log = dir.join("root/edge.log");
    edge.acts().unwritable(&log);
    for _ in 0..2 {
        let (status, body) = now(ask_start(&edge, &ask));
        assert_eq!((status, code(&body)), (503, "not_recorded".into()));
    }
    edge.end_runs();
    let (status, body) = now(ask_start(&edge, &ask));
    assert_eq!((status, code(&body)), (503, "stopping".into()));
    assert_eq!((edge.runs(), edge.live().count), (1, 0));
    assert!(edge.started.open.lock().unwrap().is_empty());
    assert!(!dir.join("root/starts").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The coordinator of a run, as the run's own process has it: the spool it
/// reads the seat from and the journal the edge reads.
type Coordinator = om_coord::Coordinator<'static, om_harness::DirStore>;

fn coordinator(run: &Path) -> (Coordinator, om_coord::SpoolCoordinator) {
    use om_harness::ir::harness_loop::bus::CoordinatorPolicy;
    // Its process makes the folder, and is refused one that is there.
    while !run.exists() {
        std::thread::sleep(Duration::from_millis(2));
    }
    std::fs::create_dir(run.join("coord")).unwrap();
    let agents = [b"a".to_vec()];
    let policy = CoordinatorPolicy {
        seat: true,
        ..CoordinatorPolicy::with_defaults(3)
    };
    let spool = om_coord::SpoolCoordinator::open(&run.join("spool"), &agents)
        .and_then(om_coord::SpoolCoordinator::with_seat)
        .unwrap();
    let journal = run.join("coord/coord.log");
    let store = om_harness::DirStore::open(run.join("coord/store")).unwrap();
    let c = Coordinator::open_journaled(policy, &agents, store, None, &journal).unwrap();
    (c, spool)
}

/// A model that gives no reply, so that a proposal it is asked about stays
/// without an answer.
struct NoReply;

impl om_harness::agent::ports::ModelPort for NoReply {
    fn identity(&self) -> om_ir::digest::Digest32 {
        om_ir::digest::Digest32([9; 32])
    }

    fn context_window(&self) -> Option<u32> {
        None
    }

    fn complete(
        &mut self,
        _: &om_harness::ir::harness_loop::ModelRequest,
        _: u64,
    ) -> Result<om_harness::ir::harness_loop::ModelReply, om_harness::agent::ports::ModelError>
    {
        Err(om_harness::agent::ports::ModelError {
            kind: om_harness::ir::harness_loop::ModelFailureKind::Connection,
            detail: "no reply".into(),
        })
    }
}

/// A proposal is shown while a person can answer it: not once its agent's
/// chain has closed, and not where a model answers in a person's place.
#[test]
fn only_what_a_person_can_answer_is_shown_as_open() {
    use om_harness::agent::ports::BusPort;
    use om_harness::ir::harness_loop::bus::{
        AnswererPolicy, BusBody, BusMessage, CoordinatorPolicy, Proposal, Trigger,
    };
    use om_harness::ir::harness_loop::Sampling;
    use om_ir::digest::Digest32;
    let (edge, dir) = edge("asks");
    let one = dir.join("root/runs/one");
    let head = std::fs::read_to_string(one.join("loop.head")).unwrap();
    let head = Digest32(
        from_json::<Digest>(format!("{:?}", head.trim()).as_bytes())
            .unwrap()
            .0,
    );
    let log = om_harness::LoopLog::read_verified(&one.join("loop.log"), head).unwrap();
    let whole = log.entries().len();
    let agents = [b"a".to_vec()];
    for (folder, seat) in [("seat", true), ("model", false)] {
        let run = dir.join("root/runs").join(folder);
        std::fs::create_dir_all(run.join("coord")).unwrap();
        let mut model = NoReply;
        let policy = CoordinatorPolicy {
            seat,
            answerer: match seat {
                true => AnswererPolicy::Seat,
                false => AnswererPolicy::Model {
                    identity: Digest32([9; 32]),
                },
            },
            ..CoordinatorPolicy::with_defaults(3)
        };
        let sampling = Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 64,
            seed: None,
        };
        let ask = om_coord::ModelAnswerer::new(&mut model, sampling, 10);
        let mut spool = om_coord::SpoolCoordinator::open(&run.join("spool"), &agents).unwrap();
        if seat {
            spool = spool.with_seat().unwrap();
        }
        let mut a = om_coord::SpoolEndpoint::open(&run.join("spool"), b"a").unwrap();
        let store = om_harness::DirStore::open(run.join("coord/store")).unwrap();
        let journal = run.join("coord/coord.log");
        let mut c = om_coord::Coordinator::open_journaled(
            policy,
            &agents,
            store,
            (!seat).then_some(ask),
            &journal,
        )
        .unwrap();
        for e in &log.entries()[..whole - 1] {
            a.sealed(e).unwrap();
        }
        let digest = |n| Digest32([n; 32]);
        let proposal = BusMessage {
            agent: b"a".to_vec(),
            run: log.entries()[0].digest(),
            seq: 1,
            body: BusBody::Proposal(Box::new(Proposal {
                goal: digest(1),
                number: 1,
                trigger: Trigger::StallLimit { stalled: 2 },
                tried: vec![(1, digest(3))],
                findings: vec![digest(4)],
                failed_calls: vec![],
                known: vec![],
                why: b"why".to_vec(),
                approach: b"approach".to_vec(),
                research: None,
                hypothesis: None,
                ask: None,
                grant: None,
            })),
        };
        a.send(&proposal.encode().unwrap()).unwrap();
        c.pump(&mut spool).unwrap();
        let open = || {
            let log = crate::seat::journal(&edge.root, folder).unwrap().unwrap();
            crate::seat::asks(&edge.root, folder, &log).unwrap().0
        };
        let shown = open();
        assert_eq!(shown.len(), usize::from(seat), "{folder}");
        if let [p] = &shown[..] {
            assert_eq!((&p.agent[..], &p.why[..]), ("a", "why"));
            // Its receipt is the entry that took it.
            let took = c.log().entries().iter().find(|e| {
                matches!(
                    e.body().kind,
                    om_harness::ir::harness_loop::bus::CoordKind::Took { .. }
                )
            });
            assert_eq!(p.entry.0, took.unwrap().digest().0);
        }
        a.sealed(&log.entries()[whole - 1]).unwrap();
        assert_eq!(open().len(), usize::from(seat), "{folder}: not read yet");
        c.pump(&mut spool).unwrap();
        assert_eq!(open(), [], "{folder}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A run under way is followed from its coordinator's chain; its stream ends
/// with the edge, and with a run that leaves no record, and gives no `end`.
#[test]
fn a_run_is_followed_as_its_chain_grows_and_its_stream_ends_without_an_end() {
    let program = std::env::temp_dir().join(format!("om-ares-goes-{}", std::process::id()));
    std::fs::write(
        &program,
        "#!/bin/sh\nmkdir \"$5\"\nwhile [ ! -e \"$7\" ] && [ ! -e \"$5/over\" ]; do sleep 0.05; done\n",
    )
    .unwrap();
    let may = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700);
    std::fs::set_permissions(&program, may).unwrap();
    let (library, ask) = library(&program, true);
    let ask = ask.replace("false", "true");
    let (edge, dir) = edge_with("live", Some(library));
    let start = || {
        let (status, body) = now(ask_start(&edge, &ask));
        assert_eq!(status, 202, "{body:?}");
        Digest(edge.all().last().unwrap().id.0).to_string()
    };
    let follow = |id: &str, last: Option<&str>| {
        let mut req = Request::get(format!("/v1/runs/{id}/events"))
            .header("host", "127.0.0.1")
            .header("authorization", format!("Bearer {ANN}"));
        if let Some(last) = last {
            req = req.header("last-event-id", last);
        }
        let req = req.body(String::new()).unwrap();
        let resp = now(served(&edge, req)).unwrap_or_else(Response::from);
        (resp.status().as_u16(), resp.into_body())
    };
    let no = |id: &str, last: Option<&str>| match follow(id, last) {
        (status, Answer::Whole(body)) => (status, code(&body)),
        _ => panic!("a stream"),
    };
    // The next event of a stream, waited for; `None` at its end.
    let next = |a: &mut Answer| {
        let mut a = Pin::new(a);
        let frame = now(async {
            let frame = std::future::poll_fn(|cx| a.as_mut().poll_frame(cx));
            tokio::time::timeout(Duration::from_secs(20), frame).await
        });
        frame.unwrap().map(|f| {
            let data = f.unwrap().into_data().unwrap();
            String::from_utf8(data.to_vec()).unwrap()
        })
    };
    let one = start();
    let of = |id: &str| dir.join("root/runs").join(id);
    // Opened before there is anything to show, and no place to go on from.
    let (status, mut stream) = follow(&one, None);
    assert_eq!(status, 200);
    assert_eq!(no(&one, Some("0")), (400, "last_event_id".into()));
    let (mut c, mut spool) = coordinator(&of(&one));
    let first = next(&mut stream).unwrap();
    assert!(first.starts_with("id: 0\n") && first.contains(r#""entry":"open""#));
    for bad in ["1", "x", "00"] {
        assert_eq!(no(&one, Some(bad)), (400, "last_event_id".into()), "{bad}");
    }
    // What the coordinator writes comes while one waits, and it stands in the
    // run's log before.
    let body = r#"{"kind":"cancel","agent":"a"}"#;
    let path = format!("/v1/runs/{one}/seat");
    std::thread::scope(|s| {
        let caller = s.spawn(|| now(ask_act(&edge, &path, body)));
        while c.seat_taken() < 1 {
            c.pump(&mut spool).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        let (status, refused) = caller.join().unwrap();
        assert_eq!(status, 409);
        let why = String::from_utf8(refused.to_vec()).unwrap();
        assert!(why.contains("the agent has not started"), "{why}");
    });
    for word in [r#""kind":"seat_act""#, r#""entry":"seat_refused""#] {
        let e = next(&mut stream).unwrap();
        assert!(e.contains(word), "{e}");
        // The person's act names its agent in the agent's own letters.
        assert!(!word.contains("act") || e.contains(r#""agent":"a""#), "{e}");
        let log = std::fs::read(of(&one).join(crate::record::EVENTS_LOG)).unwrap();
        let held = crate::events::verify(&log).unwrap().events;
        assert!(held.iter().any(|h| e.as_bytes() == &sse(h)[..]));
    }
    // From the last that was read.
    let (_, mut again) = follow(&one, Some("1"));
    assert!(next(&mut again).unwrap().starts_with("id: 2\n"));
    assert_eq!(edge.streams.open.lock().unwrap().values().sum::<usize>(), 2);
    // Its coordinator closed, and its dispatch wrote no record of its own, so
    // the run has none: its streams end, and it is no longer followed.
    let head = c.close().unwrap().log.head();
    std::fs::write(of(&one).join("coord/coord.head"), format!("{head}\n")).unwrap();
    std::fs::write(of(&one).join("over"), "").unwrap();
    for stream in [&mut stream, &mut again] {
        while let Some(e) = next(stream) {
            assert!(!e.contains(r#""kind":"end""#), "{e}");
        }
    }
    assert!(crate::record::read(&of(&one)).is_ok());
    assert!(edge.streams.open.lock().unwrap().is_empty());
    assert_eq!(no(&one, None), (409, "not_closed".into()));

    // Nor does one stay open when the run's thread goes wrong or never is.
    let feed = Arc::new(Feed::default());
    let mut follows = feed.follow(0);
    let ends = Ends(feed);
    std::thread::spawn(move || {
        let _held = ends;
        std::panic::resume_unwind(Box::new(()));
    })
    .join()
    .unwrap_err();
    let ended = now(std::future::poll_fn(|cx| follows.poll_next(cx)));
    assert!(ended.is_none());

    // An edge that is told to stop ends the streams before the runs.
    let two = start();
    let _held = coordinator(&of(&two));
    let (_, mut stream) = follow(&two, None);
    assert!(next(&mut stream).is_some());
    edge.stopping();
    assert_eq!(next(&mut stream), None);
    let (status, body) = now(ask_start(&edge, &ask));
    assert_eq!((status, code(&body)), (503, "stopping".into()));
    if let (200, mut late) = follow(&two, Some("0")) {
        assert_eq!(next(&mut late), None);
    }
    edge.end_runs();
    std::fs::remove_file(program).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a real run is too quick, or too well, to show: an act before there is
/// a coordinator, one that nobody takes, too many, and one that cannot be
/// written down.
#[test]
fn an_act_that_is_not_taken_in_says_so_and_is_written_down_first() {
    let program = std::env::temp_dir().join(format!("om-ares-waits-{}", std::process::id()));
    std::fs::write(
        &program,
        "#!/bin/sh\nprintf '%s ' \"$8\" \"$9\" > given\nmkdir \"$5\"\nwhile [ ! -e \"$7\" ]; do sleep 0.05; done\n",
    )
    .unwrap();
    let may = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700);
    std::fs::set_permissions(&program, may).unwrap();
    let (library, ask) = library(&program, true);
    let ask = ask.replace("false", "true");
    let (edge, dir) = edge_with("seat", Some(library));
    let start = || {
        let (status, body) = now(ask_start(&edge, &ask));
        assert_eq!(status, 202, "{body:?}");
        let run = edge.all().last().unwrap().clone();
        let folder = Digest(run.id.0).to_string();
        (run, format!("/v1/runs/{folder}/seat"), folder)
    };
    let act = |path: &str, agent: &str| {
        let body = format!(r#"{{"kind":"cancel","agent":"{agent}"}}"#);
        let (status, body) = now(ask_act(&edge, path, &body));
        (status, code(&body))
    };
    let (run, path, folder) = start();
    assert_eq!(act(&path, "a"), (409, "starting".into()));
    let of = dir.join("root/runs").join(&folder);
    let (mut c, mut spool) = coordinator(&of);
    let given = dir.join("root/starts").join(&folder);
    let given = std::fs::read_to_string(given.join("given")).unwrap();
    assert_eq!(given, "--keep-out /kept ");
    assert_eq!(act(&path, "b"), (404, "no_such_agent".into()));
    assert_eq!(edge.acts().seated(), []);

    // Nobody takes it, and while one waits its principal has no other place.
    let body = r#"{"kind":"cancel","agent":"a"}"#;
    let (one, other) = now(async {
        tokio::join!(ask_act(&edge, &path, body), async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            // It is in the edge's log and in the queue by now.
            assert_eq!(edge.acts().seated().len(), 1);
            ask_act(&edge, &path, body).await
        })
    });
    assert_eq!((one.0, code(&one.1)), (504, "not_taken".into()));
    // By what it is found again.
    let said = from_json::<EdgeError>(&one.1).unwrap().detail;
    let act_of = edge.acts().seated()[0].clone();
    for name in [format!("entry {} ", act_of.seq), act_of.act.to_string()] {
        assert!(said.contains(&name), "{said}");
    }
    assert_eq!((other.0, code(&other.1)), (429, "seat acts".into()));
    let queued = |of: &Path| {
        let of = of.join("spool/.seat/in");
        std::fs::read_dir(of).unwrap().count()
    };
    assert_eq!((edge.acts().seated().len(), queued(&of)), (1, 1));
    // It is taken later, and the next one while its caller waits.
    assert_eq!(c.pump(&mut spool).unwrap().seat, 1);
    let taken = std::thread::scope(|s| {
        let caller = s.spawn(|| act(&path, "a"));
        while c.seat_taken() < 2 {
            c.pump(&mut spool).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        caller.join().unwrap()
    });
    assert_eq!(taken, (409, "seat_refused".into()));

    // A queue that is gone: nothing is written down, for nothing was asked.
    let seat = of.join("spool/.seat");
    std::fs::rename(&seat, of.join("away")).unwrap();
    assert_eq!(act(&path, "a"), (503, "not_delivered".into()));
    std::fs::rename(of.join("away"), &seat).unwrap();
    assert_eq!(edge.acts().seated().len(), 2);

    // One run's acts are counted; another's are its own.
    let who = (Digest([7; 32]), "olga".to_string());
    let cancel = seat::act(&SeatAct::Cancel { agent: "a".into() }, who.0 .0, 1).unwrap();
    for _ in 2..MAX_SEAT_ACTS {
        edge.put(&run, &folder, who.clone(), cancel.clone())
            .unwrap_or_else(|f| panic!("{}", f.detail));
    }
    assert_eq!(act(&path, "a"), (429, "seat_acts".into()));
    assert_eq!(edge.acts().seated().len(), MAX_SEAT_ACTS as usize);
    let one_folder = folder;
    let (_, path, folder) = start();
    let of = dir.join("root/runs").join(folder);
    let _held = coordinator(&of);
    // One that is written down and cannot be put in the queue: the same act as
    // the first of the other run, so its file has the same name.
    let first = std::fs::read_dir(
        dir.join("root/runs")
            .join(&one_folder)
            .join("spool/.seat/in"),
    );
    let name = |e: std::fs::DirEntry| e.file_name().into_string().unwrap();
    let mut names: Vec<_> = first.unwrap().map(|e| name(e.unwrap())).collect();
    names.sort();
    let stop = of.join("spool/.seat/in").join(format!(".tmp-{}", names[0]));
    std::fs::create_dir(&stop).unwrap();
    let cancel = r#"{"kind":"cancel","agent":"a"}"#;
    let (status, body) = now(ask_act(&edge, &path, cancel));
    assert_eq!((status, code(&body)), (503, "not_delivered".into()));
    let said = from_json::<EdgeError>(&body).unwrap().detail;
    let act_of = edge.acts().seated().last().unwrap().clone();
    for name in [format!("entry {} ", act_of.seq), act_of.act.to_string()] {
        assert!(said.contains(&name), "{said}");
    }
    std::fs::remove_dir(&stop).unwrap();
    // One that is queued while the coordinator's chain stops reading: it may
    // be taken, so it is not an act that was refused.
    let journal = of.join("coord/coord.log");
    let whole = std::fs::read(&journal).unwrap();
    let (status, body) = std::thread::scope(|s| {
        let caller = s.spawn(|| now(ask_act(&edge, &path, cancel)));
        while queued(&of) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut bad = whole.clone();
        bad[0] ^= 1;
        std::fs::write(&journal, bad).unwrap();
        caller.join().unwrap()
    });
    assert_eq!((status, code(&body)), (504, "not_taken".into()));
    let said = from_json::<EdgeError>(&body).unwrap().detail;
    assert!(said.contains("does not read"), "{said}");
    assert!(!said.contains(dir.to_str().unwrap()), "{said}");
    std::fs::write(&journal, whole).unwrap();
    edge.acts().unwritable(&dir.join("root/edge.log"));
    assert_eq!(act(&path, "a"), (503, "not_recorded".into()));
    assert_eq!(queued(&of), 1);
    edge.end_runs();
    last(&edge);
    std::fs::remove_file(program).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A body whose size nothing says before it comes, in these pieces.
struct Pieces(std::collections::VecDeque<Bytes>);

impl Body for Pieces {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        Poll::Ready(self.0.pop_front().map(|b| Ok(Frame::data(b))))
    }
}

/// A request's body is 65536 bytes at most, said beforehand or not.
#[test]
fn a_body_of_the_largest_size_is_read_and_one_byte_more_is_not() {
    let read = |pieces: &[usize], said: bool| {
        let pieces: Vec<Bytes> = pieces.iter().map(|n| Bytes::from(vec![b'a'; *n])).collect();
        let post = Request::post("/v1/runs").header("content-type", "application/json");
        let got = match said {
            true => now(body_of(
                post.body(String::from_utf8(pieces.concat()).unwrap())
                    .unwrap(),
            )),
            false => now(body_of(post.body(Pieces(pieces.into())).unwrap())),
        };
        got.map(|b| b.len()).map_err(|f| f.status.as_u16())
    };
    for said in [true, false] {
        assert_eq!(read(&[65536], said), Ok(65536), "{said}");
        assert_eq!(read(&[65537], said), Err(413), "{said}");
    }
    assert_eq!(read(&[65000, 536], false), Ok(65536));
    assert_eq!(read(&[65536, 1], false), Err(413));
    // What an answer says of itself before it is sent.
    let whole = Answer::Whole(Bytes::from_static(b"four"));
    assert_eq!(whole.size_hint().exact(), Some(4));
    assert!(!whole.is_end_stream());
    assert!(Answer::Empty.is_end_stream());
    assert_eq!(Answer::Empty.size_hint().exact(), Some(0));
}

/// A facts sheet is a file of 1048576 bytes at most that names the commit it
/// was made from: 40 or 64 hex digits.
#[test]
fn a_facts_sheet_is_bounded_and_names_a_commit() {
    let path = std::env::temp_dir().join(format!("om-ares-facts-{}", std::process::id()));
    let sheet = |commit: &str, size: usize| {
        let mut text = format!("from ONE_MIND.md at commit `{commit}`.\n").into_bytes();
        text.resize(size.max(text.len()), b'\n');
        std::fs::write(&path, text).unwrap();
        facts_sheet(&path).map(|f| (f.body.len(), f.generated_from))
    };
    let commit = "a1".repeat(20);
    assert_eq!(sheet(&commit, 1_048_576), Ok((1_048_576, commit.clone())));
    let e = sheet(&commit, 1_048_577).unwrap_err();
    assert!(e.contains("at most 1 MiB"), "{e}");
    for bad in ["g".repeat(40), "a".repeat(41), "a".repeat(39)] {
        let e = sheet(&bad, 0).unwrap_err();
        assert!(e.contains("does not name the commit"), "{bad}: {e}");
    }
    std::fs::remove_file(path).unwrap();
}

/// Of a plan without a coordinator nothing is followed while it runs, and
/// nobody acts on it; an edge that ends its runs waits for them.
#[test]
fn a_run_without_a_coordinator_is_not_followed_and_is_waited_for() {
    let program =
        std::env::temp_dir().join(format!("om-ares-alone-program-{}", std::process::id()));
    std::fs::write(
        &program,
        "#!/bin/sh\nwhile [ ! -e \"$7\" ]; do sleep 0.05; done\n",
    )
    .unwrap();
    let may = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700);
    std::fs::set_permissions(&program, may).unwrap();
    let (library, ask) = library(&program, false);
    let digest = library.program().unwrap().1;
    let (edge, dir) = edge_with("alone", Some(library));
    assert_eq!(edge.plans(), 1);
    {
        let runs = edge.all();
        assert!(
            !edge.has_seat(&runs[0]),
            "a run that has closed has no seat"
        );
        let listed = runs[0].summary(RunState::Running);
        assert_eq!(listed.plan, Some(edge.acts().added()[0].plan));
    }
    let (status, body) = now(ask_start(&edge, &ask));
    assert_eq!(status, 202, "{body:?}");
    assert_eq!(edge.acts().started()[0].program, digest);
    {
        let runs = edge.all();
        assert!(!edge.has_seat(&runs[1]));
        assert_eq!(runs[1].summary(RunState::Running).plan, None);
    }
    let id = Digest(edge.all()[1].id.0);
    let req = Request::get(format!("/v1/runs/{id}/events"))
        .header("host", "127.0.0.1")
        .header("authorization", format!("Bearer {ANN}"))
        .body(String::new())
        .unwrap();
    let resp = now(served(&edge, req)).unwrap_or_else(Response::from);
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "text/event-stream; charset=utf-8"
    );
    edge.stopping();
    edge.end_runs();
    assert_eq!(edge.live().count, 0);
    std::fs::remove_file(program).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let (none, dir) = edge_with("no-plans", None);
    assert_eq!(none.plans(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_run_whose_events_log_stops_early_is_not_loaded() {
    let (edge, dir) = edge("early");
    let act = edge.acts().added()[0].clone();
    crate::root::load(&edge.root, &act).unwrap();
    // Another plan under the same head is another run.
    let other = Added {
        plan: Digest([0; 32]),
        ..act.clone()
    };
    let e = crate::root::load(&edge.root, &other).err().unwrap();
    assert!(e.contains("another run"), "{e}");
    let log = edge.root.join("runs/one").join(crate::record::EVENTS_LOG);
    let bytes = std::fs::read(&log).unwrap();
    std::fs::write(&log, &bytes[..bytes.len() - 1]).unwrap();
    let e = crate::root::load(&edge.root, &act).err().unwrap();
    assert!(e.contains("is not finished"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
