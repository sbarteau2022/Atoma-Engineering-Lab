//! `om-loop --papers DIR` end to end (packet CITE-1, ONE_MIND.md §8.4.85):
//! a run over the protocol peer reads the pinned library and cites from it.
//! A quote that stands in the text is recorded at its bytes; a statement
//! with a number its quote lacks is refused and the model is told why; the
//! run folder names the library; the chain replays; and a library whose
//! text no longer matches its manifest stops the run before it starts.
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried.

use super::common::*;
use om_harness::ir::harness::Ended;
use om_harness::ir::harness_loop::{Disposition, LoopOutcome, ToolTarget};
use om_harness::sha256;
use om_harness_model::papers::{self, Library};
use std::path::Path;

const ABSTRACT: &str = "We study rotary position codes in attention and measure them on 3 tasks.\nOn the long-range task the error falls from 12.5 to 9.1 percent with 1,024 positions.\n";
const ID: &str = "arxiv:2401.00001v2/abstract";
const QUOTE: &str = "the error falls from 12.5 to 9.1 percent with 1,024 positions";

/// A library of one abstract in `dir`.
fn library(dir: &Path) {
    let digest = sha256(ABSTRACT.as_bytes());
    std::fs::create_dir_all(dir.join(papers::DIR_TEXTS)).unwrap();
    std::fs::write(
        dir.join(papers::DIR_TEXTS).join(format!("{digest}.txt")),
        ABSTRACT,
    )
    .unwrap();
    let manifest = format!(
        "{}\ntext {ID} {digest} {} 2 CC0-1.0 https://arxiv.org/abs/2401.00001v2\n\
         title arxiv:2401.00001v2 Rotary codes, measured\n",
        papers::FIRST_LINE,
        ABSTRACT.len()
    );
    std::fs::write(dir.join(papers::FILE_MANIFEST), manifest).unwrap();
}

fn call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

/// What the model was shown for the call `id`, in the peer's request `n`.
fn shown(peer: &Peer, n: usize, id: &str) -> String {
    messages(&peer.request_body(n))
        .iter()
        .rev()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
        .unwrap_or_else(|| panic!("no tool message for {id} in request {n}"))["content"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn a_run_reads_the_library_and_cites_from_it_and_a_number_the_quote_lacks_is_refused() {
    let dir = TempDir::new("papers-run");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let cite = |id: &str, statement: &str| {
        call(
            id,
            "cite",
            serde_json::json!({"paper": ID, "quote": QUOTE, "statement": statement}),
        )
    };
    let peer = Peer::start(&[
        &call(
            "p1",
            "paper",
            serde_json::json!({"first": 1, "last": 9, "paper": ID}),
        ),
        &cite("c1", "Error drops to 9.1 percent at 1024 positions."),
        &cite("c2", "Error drops to 8.0 percent."),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    let lib_arg = lib_dir.to_str().unwrap();
    ok(&om_loop_unlimited(
        &peer,
        &out,
        &task_file(&dir),
        &["--papers", lib_arg],
    ));

    let lib = Library::open(&lib_dir).unwrap();
    let identity = papers::executor_identity(&lib).unwrap();
    let (plan, log) = read_run(&out);
    assert_eq!(log.closed(), Some(LoopOutcome::Finished));

    // The plan: both tools declared last, each granted to the library's
    // executor, and the system message says what they are.
    let parts = plan.parts();
    let names: Vec<_> = parts.tools.iter().map(|t| t.offer.name.clone()).collect();
    assert_eq!(
        names[names.len() - 2..],
        [b"paper".to_vec(), b"cite".to_vec()]
    );
    for (decl, tool) in parts.tools[names.len() - 2..]
        .iter()
        .zip([papers::paper_tool(), papers::cite_tool()])
    {
        assert_eq!(decl.target, ToolTarget::Tool(tool));
        let (_, grant) = parts.capabilities.find(&tool).unwrap();
        assert_eq!(grant.executor, identity);
    }
    assert!(parts.system.ends_with(papers::SYSTEM.as_bytes()));

    // The chain: the text as it stands, the citation at its bytes, and the
    // refusal, which is a tool failure the model reads.
    let t = turns(&log);
    let ran = |turn: usize| match &t[turn].calls[0].disposition {
        Disposition::Ran {
            executor,
            ended,
            output,
            ..
        } => {
            assert_eq!(*executor, identity);
            (*ended, *output)
        }
        other => panic!("turn {turn}: {other:?}"),
    };
    let text = format!("{ID} lines 1-2 of 2 (CC0-1.0)\n{ABSTRACT}");
    assert_eq!(ran(0), (Ended::ToolReturned, sha256(text.as_bytes())));
    let at = ABSTRACT.find(QUOTE).unwrap();
    let cited = format!(
        "cited {ID} sha256 {} bytes {at}-{} licence CC0-1.0\n",
        sha256(ABSTRACT.as_bytes()),
        at + QUOTE.len()
    );
    assert_eq!(ran(1), (Ended::ToolReturned, sha256(cited.as_bytes())));
    assert_eq!(ran(2).0, Ended::ToolFailed);
    assert!(shown(&peer, 2, "p1").contains("On the long-range task the error falls"));
    assert!(shown(&peer, 3, "c1").contains(cited.trim_end()));
    let refused = shown(&peer, 4, "c2");
    assert!(
        refused.contains("the statement says 8.0, which the quote does not"),
        "{refused}"
    );

    // The run folder names the library, and so does run.txt.
    let named = papers::open_for_run(&out).unwrap().unwrap();
    assert_eq!(named.manifest(), lib.manifest());
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(
        run_txt.contains(&format!(
            "papers: manifest {} texts 1 bytes {}",
            lib.manifest(),
            ABSTRACT.len()
        )),
        "{run_txt}"
    );
}

#[test]
fn a_library_whose_text_is_not_the_manifest_s_stops_the_run_before_it_starts() {
    let dir = TempDir::new("papers-changed");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let text = lib_dir
        .join(papers::DIR_TEXTS)
        .join(format!("{}.txt", sha256(ABSTRACT.as_bytes())));
    std::fs::write(&text, ABSTRACT.replace("12.5", "12.4")).unwrap();
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run");
    let result = om_loop_unlimited(
        &peer,
        &out,
        &task_file(&dir),
        &["--papers", lib_dir.to_str().unwrap()],
    );
    let said = refused(&result, 1);
    assert!(
        said.contains("is not the manifest's: its SHA-256 is"),
        "{said}"
    );
    // No model call was made and no plan was written.
    assert!(!out.join("plan.bin").exists());
    assert!(!peer.dir.path().join("requests/request-1.bin").exists());
}

#[test]
fn the_check_command_reads_every_text_and_prints_the_manifest_s_digest() {
    let dir = TempDir::new("papers-check");
    library(dir.path());
    let lib = Library::open(dir.path()).unwrap();
    let said = ok_stdout(&om_loop_args(&[
        "papers",
        "check",
        "--dir",
        dir.path().to_str().unwrap(),
    ]));
    assert_eq!(
        said,
        format!(
            "manifest {}\npapers 1 held-out 0\ntexts 1 full 0 bytes {}\n",
            lib.manifest(),
            ABSTRACT.len()
        )
    );
    let result = om_loop_args(&["papers", "check"]);
    assert!(refused(&result, 1).contains("usage: om-loop papers check --dir DIR"));
}
