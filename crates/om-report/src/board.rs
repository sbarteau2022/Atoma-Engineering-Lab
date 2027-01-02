//! The board of a finished run: `board.html` in a report, and
//! `om-report board` for one page of its own.
//!
//! The page holds its records as data and replays them: what a dial shows at
//! a moment is what the record held by then. Two sides, each on its own
//! clock, because nothing subtracts one log's reading from another's: the
//! server's steps from its `times.log`, and the agent's calls from its chain.
//! Each agent's log stands in the page byte for byte as in `agents/NAME.json`,
//! so a number here is the report's number.
//!
//! What a side cannot show is told apart by kind, and not by its words
//! ([`Lack`]): a record that was not given is no access; a reading the record
//! was given without is not recorded.
//!
//! The numbers in the page are whole and written here. The page's script
//! divides them for the eye and writes none back.
//!
//! No text of the run is in a report's board. `om-report board --text` puts
//! the replies, arguments and results in, for the person who owns the run.
//!
//! Provenance: written in this repository (packet BOARD-1, 2027-01-02).

use crate::served::by_ticket;
use om_harness::ir::harness_loop::{CallArgs, ModelReply};
use om_harness::{DeliverableStore, DirStore};
use om_ir::digest::Digest32;
use om_task::agent::{fault, Agent, Recorded};
use om_task::json::Json;
use om_task::{allowed, Task};
use om_times::{Side, Times, What};
use std::collections::BTreeMap;
use std::path::Path;

/// The board's name in a report's folder.
pub const FILE_BOARD: &str = "board.html";
const STYLE: &str = include_str!("board.css");
const SCRIPT: &str = include_str!("board.js");

/// Why a side of the board has nothing to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lack {
    /// Nobody gave this build the record: it may exist.
    NoAccess,
    /// The record was given and holds no such reading.
    NotRecorded,
}

fn lack(kind: Lack, why: &str) -> Json {
    let key = match kind {
        Lack::NoAccess => "no_access",
        Lack::NotRecorded => "not_recorded",
    };
    Json::Obj(vec![(key, why.into())])
}

/// A reading that may not be there, as the page's short form of it.
fn or_null(v: Option<u64>) -> Json {
    // -1 stands for none: every reading is a count or a time from zero.
    Json::Num(v.map_or(-1, i128::from))
}

fn row(all: impl IntoIterator<Item = u64>) -> Json {
    Json::List(all.into_iter().map(Json::from).collect())
}

/// A server's times log: its requests, and each step with its stages, the
/// engine's own times and what was held after it.
pub(crate) fn server(times: &Times) -> Result<Json, String> {
    if times.side != Side::Server {
        return Err("the times log is a harness's: it holds no step".into());
    }
    let said = by_ticket(times)?;
    let mut admitted = BTreeMap::new();
    for f in &times.frames {
        if let What::Admitted { ticket } = f.what {
            admitted.insert(ticket, f.at);
        }
    }
    let place: BTreeMap<u64, u64> = admitted.keys().copied().zip(0..).collect();
    let requests = said.iter().map(|(ticket, s)| {
        let at = admitted[ticket];
        let on = |v: Option<u64>| or_null(v.map(|v| at + v));
        Json::List(vec![
            (*ticket).into(),
            at.into(),
            on(s.first),
            on(s.ended),
            s.tokens.into(),
        ])
    });
    // The stages and the memory of a step come in frames after it, so each
    // stands at its own frame's time and not at the step's.
    let (mut steps, mut stages, mut held) = (Vec::new(), Vec::new(), Vec::new());
    for f in &times.frames {
        match &f.what {
            What::Step { engine, tokens, .. } => {
                let given = tokens.iter().filter(|(_, n)| *n > 0);
                let given = given.flat_map(|(t, n)| [place[t], u64::from(*n)]);
                let engine = engine.map(|e| {
                    [
                        e.start.saturating_sub(e.submit),
                        e.exec_end.saturating_sub(e.start),
                        e.done.saturating_sub(e.exec_end),
                    ]
                });
                steps.push(Json::List(vec![
                    f.at.into(),
                    row(given),
                    row(engine.into_iter().flatten()),
                ]));
            }
            What::Stages { stages: s, .. } => stages.push(row([f.at].into_iter().chain(s.each()))),
            What::Memory(h) => held.push(Json::List(vec![
                f.at.into(),
                h.pages_used.into(),
                h.pages.into(),
                h.states_used.into(),
                h.states.into(),
                or_null(h.active),
                or_null(h.cache),
                or_null(h.peak),
            ])),
            What::Admitted { .. } | What::Ended { .. } | What::Call(_) | What::Closed => {}
        }
    }
    Ok(Json::Obj(vec![
        ("log", times.head.into()),
        ("closed", times.closed.into()),
        ("span", times.frames.last().map_or(0, |f| f.at).into()),
        ("requests", Json::List(requests.collect())),
        ("steps", Json::List(steps)),
        ("stages", Json::List(stages)),
        ("held", Json::List(held)),
    ]))
}

/// Where a call stands on the loop's clock: `[from, to, kind]`, `from` the
/// reading named `point` of the call's own turn. `kind` 0 is an end the loop
/// read itself, 1 an end no later than `to` (the first reading after it
/// began), 2 a call after which the clock was not read again, 3 a call whose
/// start was not read (one the loop refused before it read its clock for it):
/// `to` is then the first reading after the turn's entry, by which it was
/// known. A turn's calls stand in the chain in one entry written when the last
/// of them has ended, so the entry's place says nothing of a call's start.
fn stretch(
    r: &Recorded,
    (entry, turn): (u64, u32),
    point: (&str, Option<u32>),
    took: Option<u64>,
) -> Json {
    let inputs = &r.rows.inputs;
    let after = inputs.partition_point(|i| i.entry_seq <= entry);
    let began = inputs[..after]
        .iter()
        .rposition(|i| i.turn == turn && (i.point.as_str(), i.point_arg) == point);
    let at = |n: usize| inputs.get(n).map(|i| i.elapsed_millis);
    let (from, to, kind) = match (began, took) {
        (None, _) => (None, at(after), 3),
        (Some(b), Some(took)) => (at(b), at(b).map(|from| from + took), 0),
        (Some(b), None) => match at(b + 1) {
            Some(next) => (at(b), Some(next), 1),
            None => (at(b), None, 2),
        },
    };
    Json::List(vec![or_null(from), or_null(to), Json::Num(kind)])
}

/// What the agent's own log does not say: where its rows stand on the loop's
/// clock, in the log's order, and each timed call's readings from its request.
fn clock(r: &Recorded) -> Json {
    let inputs = &r.rows.inputs;
    let calls = r.calls.iter().map(|c| {
        let point = match c.attempt.checked_sub(1) {
            None | Some(0) => ("turn_start", None),
            before => ("after_wait", before),
        };
        stretch(r, (c.entry_seq, c.turn), point, c.latency_millis)
    });
    let mut tools: Vec<_> = r.rows.tool_calls.iter().collect();
    tools.sort_by_key(|t| (t.turn, t.call_index));
    let tools = tools.iter().map(|t| {
        let point = ("before_call", Some(t.call_index));
        stretch(r, (t.entry_seq, t.turn), point, t.latency_millis)
    });
    let mut decided: Vec<_> = r.rows.decisions.iter().collect();
    decided.sort_by_key(|d| (d.entry_seq, d.ordinal));
    // The readings on both sides of the decision's entry: it was taken no
    // earlier than the one and was in the chain by the other.
    let decided = decided.iter().map(|d| {
        let next = inputs.partition_point(|i| i.entry_seq <= d.entry_seq);
        let at = |n: Option<usize>| or_null(n.and_then(|n| Some(inputs.get(n)?.elapsed_millis)));
        Json::List(vec![at(next.checked_sub(1)), at(Some(next))])
    });
    let wire = r.times.iter().flat_map(Times::calls).map(|(_, c)| {
        let since = |at: u64| at.saturating_sub(c.sent);
        Json::List(vec![
            or_null(c.answered.map(since)),
            row(c.pieces.iter().map(|p| since(*p))),
        ])
    });
    let reads = || inputs.iter().map(|i| i.elapsed_millis);
    Json::Obj(vec![
        ("from", or_null(reads().min())),
        ("to", or_null(reads().max())),
        ("calls", Json::List(calls.collect())),
        ("tools", Json::List(tools.collect())),
        ("decisions", Json::List(decided.collect())),
        ("wire", Json::List(wire.collect())),
    ])
}

fn plain(bytes: &[u8]) -> Json {
    String::from_utf8_lossy(bytes).into_owned().into()
}

/// The words of a run, from its store: each is held to the digest the chain
/// has for it by the store that reads it.
fn words(r: &Recorded, dir: &Path) -> Result<Json, String> {
    let store = DirStore::open_recorded(dir.join("store")).map_err(|e| e.to_string())?;
    let get = |d: &Digest32| store.get(d).map_err(|e| e.to_string());
    let gone = || Json::Absent("the run's store does not hold it".into());
    let mut replies: BTreeMap<u32, ModelReply> = BTreeMap::new();
    let mut calls = Vec::new();
    for c in &r.calls {
        let kept = match &c.reply {
            None => None,
            Some(d) => get(d)?,
        };
        let Some(bytes) = kept else {
            calls.push(Json::List(vec![gone(), gone()]));
            continue;
        };
        let reply = ModelReply::decode(&bytes).map_err(|e| e.to_string())?;
        let thought = match &reply.reasoning {
            Some(t) => plain(t),
            None => Json::Absent("the endpoint sent no reasoning beside the reply".into()),
        };
        calls.push(Json::List(vec![plain(&reply.text), thought]));
        replies.insert(c.turn, reply);
    }
    let mut all: Vec<_> = r.rows.tool_calls.iter().collect();
    all.sort_by_key(|t| (t.turn, t.call_index));
    let mut tools = Vec::new();
    for t in all {
        let asked = replies
            .get(&t.turn)
            .and_then(|r| r.calls.get(t.call_index as usize));
        let asked = match asked.map(|c| &c.args) {
            Some(CallArgs::Parsed { forward, .. }) => plain(forward),
            Some(CallArgs::Malformed(why)) => Json::Absent(format!("not in form: {why:?}")),
            None => gone(),
        };
        let shown = get(&t.shown)?.map_or_else(gone, |b| plain(&b));
        tools.push(Json::List(vec![asked, shown]));
    }
    // Why a tool did not run is in no entry of the chain, only in run.txt,
    // which no digest holds; the page says so beside it.
    let notes = match om_private::read_regular(&dir.join("run.txt"), 1 << 24) {
        Ok(b) => String::from_utf8_lossy(&b)
            .lines()
            .filter_map(|l| l.strip_prefix("fault: "))
            .map(Json::from)
            .collect(),
        Err(_) => Vec::new(),
    };
    Ok(Json::Obj(vec![
        ("calls", Json::List(calls)),
        ("tools", Json::List(tools)),
        ("notes", Json::List(notes)),
    ]))
}

/// The servers' side: what their times logs hold, or which kind of lack.
pub(crate) fn servers<'a>(given: impl Iterator<Item = Option<&'a Times>>) -> Json {
    let given: Vec<_> = given.collect();
    if given.is_empty() {
        return lack(
            Lack::NoAccess,
            "No record of the server that answered was given. If it was one of ours, compile with --record and its folder; another company's server keeps its own.",
        );
    }
    // One that cannot be shown stands in its place with the reason: a record
    // that was given is never passed over in silence.
    let each = |t: &Option<&Times>| match t.map(server) {
        Some(Ok(side)) => side,
        Some(Err(why)) => lack(Lack::NotRecorded, &why),
        None => lack(
            Lack::NotRecorded,
            "The server's record was given and it was not timed: there is no times.log beside it.",
        ),
    };
    Json::List(given.iter().map(each).collect())
}

/// The data of a board, written so that no byte of it can end the element it
/// stands in.
fn data(head: &str, servers: Json, agents: Vec<(Vec<u8>, Json, Json)>, text: bool) -> String {
    let said = |j: &Json| String::from_utf8_lossy(&j.bytes()).into_owned();
    let agents: Vec<String> = agents
        .iter()
        .map(|(log, clock, words)| {
            let log = String::from_utf8_lossy(log);
            format!(
                "{{\"log\":{log},\"clock\":{},\"words\":{}}}",
                said(clock),
                said(words)
            )
        })
        .collect();
    format!(
        "{{\"format\":\"om-report board v1\",\"head\":\"{head}\",\"text\":{text},\"servers\":{},\"agents\":[{}]}}",
        said(&servers),
        agents.join(",")
    )
    .replace('<', "\\u003c")
}

fn page(data: &str) -> Vec<u8> {
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src {}; script-src {}; base-uri 'none'; form-action 'none'\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>Ares telemetry</title>\n<style>{STYLE}</style>\n</head>\n<body>\n\
<noscript><p>This board replays a record and needs its script. The same record as tables is index.html beside it.</p></noscript>\n\
<script type=\"application/json\" id=\"data\">{data}</script>\n<script>{SCRIPT}</script>\n</body>\n</html>\n",
        allowed(STYLE),
        allowed(SCRIPT),
    )
    .into_bytes()
}

/// The board of `task`. `files` are its report's, whose logs the page holds;
/// `texts` gives the folder of an agent's run when its words are to be in it.
pub(crate) fn board<'a>(
    task: &Task,
    files: &BTreeMap<String, Vec<u8>>,
    times: impl Iterator<Item = Option<&'a Times>>,
    texts: Option<&dyn Fn(&Agent) -> std::path::PathBuf>,
) -> Result<Vec<u8>, String> {
    let none = || Json::Absent("not in this page".into());
    let mut agents = Vec::new();
    for a in &task.agents {
        let log = files
            .get(&format!("agents/{}.json", a.name))
            .ok_or_else(|| fault("the report holds no log of an agent", &a.name))?;
        let (clock, words) = match (&a.record, texts) {
            (Err(why), _) => (Json::Absent(why.clone()), none()),
            (Ok(r), None) => (clock(r), none()),
            (Ok(r), Some(dir)) => (clock(r), words(r, &dir(a))?),
        };
        agents.push((log.clone(), clock, words));
    }
    let head = task.head.to_string();
    Ok(page(&data(&head, servers(times), agents, texts.is_some())))
}

/// The board of a server's times log alone: a benchmark, or a server whose
/// callers kept no record.
pub(crate) fn of_server(times: &Times) -> Result<Vec<u8>, String> {
    let servers = Json::List(vec![server(times)?]);
    Ok(page(&data(
        &times.head.to_string(),
        servers,
        Vec::new(),
        false,
    )))
}
