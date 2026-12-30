//! `om-loop --papers DIR --cite-judge FILE` end to end (packet CITE-1,
//! ONE_MIND.md §8.4.87): a run cites two statements from the pinned
//! library; at its close a second run, on another model, is shown each
//! statement and its quote and gives a verdict; and the enrolment makes an
//! atom of the supported statement alone, with both runs named in the
//! receipt. Without a judge every cited statement is named and none is an
//! atom. A judge with the first run's model name is refused before the run
//! starts.
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried.

use super::common::*;
use om_cite::{judge, papers};
use om_harness::ir::harness_loop::LoopOutcome;
use om_harness::sha256;
use om_harness_model::enrol::{self, Kind};
use std::path::{Path, PathBuf};

const ABSTRACT: &str = "We study rotary position codes in attention and measure them on 3 tasks.\nOn the long-range task the error falls from 12.5 to 9.1 percent with 1,024 positions.\n";
const ID: &str = "arxiv:2401.00001v2/abstract";
const QUOTE: &str = "the error falls from 12.5 to 9.1 percent with 1,024 positions";
const HELD: &str = "Error drops to 9.1 percent at 1024 positions.";
const OVERSTATED: &str = "Rotary codes are the best position codes for every task.";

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

fn cite(id: &str, statement: &str) -> String {
    call(
        id,
        "cite",
        serde_json::json!({"paper": ID, "quote": QUOTE, "statement": statement}),
    )
}

/// A first run's peer: it cites the two statements and finishes.
fn teacher() -> Peer {
    Peer::start(&[&cite("c1", HELD), &cite("c2", OVERSTATED), "finish-call"])
}

/// The settings of a judge's run on `peer`, under the model name `model`.
fn template(dir: &TempDir, peer: &Peer, model: &str) -> PathBuf {
    let mut text = String::from("om-loop dispatch template v2\nwall-seconds 60\n");
    for arg in [
        "--endpoint",
        &peer.base(),
        "--model",
        model,
        "--context-window",
        "8192",
        "--tokens-unlimited",
    ] {
        text.push_str(&format!("arg {arg}\n"));
    }
    let file = dir.path().join(format!("judge-{model}.template"));
    std::fs::write(&file, text).unwrap();
    file
}

#[test]
fn a_second_model_judges_what_a_run_cited_and_only_the_supported_statement_is_an_atom() {
    let dir = TempDir::new("cite-judge");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let first = teacher();
    let second = Peer::start(&[
        &call(
            "v1",
            "verdict",
            serde_json::json!({"item": 1, "supported": true, "why": "the quote gives both figures"}),
        ),
        &call(
            "v2",
            "verdict",
            serde_json::json!({"item": 2, "supported": false, "why": "the quote names one task"}),
        ),
        // A second verdict of an item is refused: the first one stands.
        &call(
            "v3",
            "verdict",
            serde_json::json!({"item": 2, "supported": true, "why": "on reflection"}),
        ),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    let judged_by = template(&dir, &second, "judge-model");
    ok(&om_loop_unlimited(
        &first,
        &out,
        &task_file(&dir),
        &[
            "--papers",
            lib_dir.to_str().unwrap(),
            "--cite-judge",
            judged_by.to_str().unwrap(),
        ],
    ));

    // The judge's folder: the items, its task, and its own closed run.
    let judge_dir = out.join(judge::DIR_JUDGE);
    let items = judge::decode(&std::fs::read(judge_dir.join(judge::FILE_ITEMS)).unwrap()).unwrap();
    let said: Vec<_> = items.iter().map(|i| i.statement.as_str()).collect();
    assert_eq!(said, [HELD, OVERSTATED]);
    assert!(items.iter().all(|i| i.quote == QUOTE));
    let task = std::fs::read(judge_dir.join(judge::FILE_TASK)).unwrap();
    assert_eq!(task, judge::task(&items));
    let (judge_plan, judge_log) = read_run(&judge_dir.join(judge::DIR_RUN));
    assert_eq!(judge_log.closed(), Some(LoopOutcome::Finished));
    assert_eq!(judge_plan.parts().task, task);

    // What the judge was sent: each statement and its quote, and neither
    // the first run's model, nor the text's name, nor the first run's task.
    let sent = String::from_utf8(second.request_body(1)).unwrap();
    assert!(sent.contains(HELD) && sent.contains(OVERSTATED) && sent.contains("12.5 to 9.1"));
    for hidden in ["peer-model", "arxiv:2401.00001", "Rotary codes, measured"] {
        assert!(!sent.contains(hidden), "the judge was sent {hidden:?}");
    }

    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.contains("cite-judge: items "), "{run_txt}");
    assert!(run_txt.contains(" asked 2 of 2 run "), "{run_txt}");

    // The enrolment: both statements named with their verdicts, one atom.
    let e = enrol::enrol(&out, None).unwrap();
    let receipt = String::from_utf8(e.receipt.clone()).unwrap();
    assert!(receipt.starts_with("om-enrol 2\n"), "{receipt}");
    assert!(receipt.contains(" peer-model\npapers "), "{receipt}");
    assert!(
        receipt.contains("citations accepted 2 refused 0 repeated 0\njudge run "),
        "{receipt}"
    );
    assert!(
        receipt.contains(" judge-model\ncited 1 turn 1 "),
        "{receipt}"
    );
    assert!(
        receipt.contains("verdicts supported 1 unsupported 1 none 0\nwork none: "),
        "{receipt}"
    );
    assert!(
        receipt.ends_with(
            "count verified-result 0\ncount invariant 0\ncount failure-with-reason 0\n\
             count sourced-statement 1\nminted 1\n"
        ),
        "{receipt}"
    );
    assert_eq!(e.atoms.len(), 1);
    assert_eq!(e.atoms[0].kind, Kind::SourcedStatement);
    let atom = String::from_utf8(e.atoms[0].payload.clone()).unwrap();
    assert!(atom.contains(HELD) && atom.contains(QUOTE), "{atom}");
    assert!(
        atom.contains(&sha256(ABSTRACT.as_bytes()).to_string()),
        "{atom}"
    );
    assert!(!atom.contains(OVERSTATED), "{atom}");
    // The atom's line and its `cited` line name the same payload.
    let digest = sha256(&e.atoms[0].payload).to_string();
    assert_eq!(receipt.matches(&digest).count(), 2, "{receipt}");

    // The same run folder gives the same receipt again.
    assert_eq!(enrol::enrol(&out, None).unwrap().receipt, e.receipt);

    // A library whose text changed since the run gives a fault, not an atom.
    let text = lib_dir
        .join(papers::DIR_TEXTS)
        .join(format!("{}.txt", sha256(ABSTRACT.as_bytes())));
    std::fs::write(&text, ABSTRACT.replace("9.1", "9.2")).unwrap();
    let fault = enrol::enrol(&out, None).unwrap_err();
    assert!(
        fault.contains("sha256") || fault.contains("manifest"),
        "{fault}"
    );
}

#[test]
fn without_a_judge_every_cited_statement_is_named_and_none_is_an_atom() {
    let dir = TempDir::new("cite-no-judge");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let first = teacher();
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(
        &first,
        &out,
        &task_file(&dir),
        &["--papers", lib_dir.to_str().unwrap()],
    ));
    assert!(!out.join(judge::DIR_JUDGE).exists());
    let e = enrol::enrol(&out, None).unwrap();
    let receipt = String::from_utf8(e.receipt).unwrap();
    assert!(
        receipt.contains("citations accepted 2 refused 0 repeated 0\njudge none\ncited 1 "),
        "{receipt}"
    );
    assert_eq!(
        receipt.matches(" verdict none atom ").count(),
        2,
        "{receipt}"
    );
    assert!(
        receipt.contains("verdicts supported 0 unsupported 0 none 2\n"),
        "{receipt}"
    );
    assert!(
        receipt.ends_with("count sourced-statement 0\nminted 0\n"),
        "{receipt}"
    );
    assert!(e.atoms.is_empty());
}

#[test]
fn a_judge_needs_a_library_and_another_model_and_a_judges_run_cites_nothing() {
    let dir = TempDir::new("cite-judge-refused");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let peer = teacher();
    let out = dir.path().join("run");
    let task = task_file(&dir);
    let lib = lib_dir.to_str().unwrap();

    let same = template(&dir, &peer, "peer-model");
    let same = same.to_str().unwrap();
    let refusal = refused(
        &om_loop_unlimited(&peer, &out, &task, &["--papers", lib, "--cite-judge", same]),
        2,
    );
    assert!(
        refusal.contains("the judge's model has this run's name (peer-model)"),
        "{refusal}"
    );

    let other = template(&dir, &peer, "judge-model");
    let other = other.to_str().unwrap();
    let refusal = refused(
        &om_loop_unlimited(&peer, &out, &task, &["--cite-judge", other]),
        2,
    );
    assert!(refusal.contains("--cite-judge needs --papers"), "{refusal}");

    let items = dir.path().join("items.txt");
    let one = [judge::Item {
        statement: HELD.to_string(),
        quote: QUOTE.to_string(),
    }];
    std::fs::write(&items, judge::encode(&one).unwrap()).unwrap();
    let items = items.to_str().unwrap();
    let refusal = refused(
        &om_loop_unlimited(
            &peer,
            &out,
            &task,
            &["--cite-items", items, "--papers", lib],
        ),
        2,
    );
    assert!(refusal.contains("--cite-items and --papers"), "{refusal}");

    // A template that gives a library is no judge's.
    let with_library = dir.path().join("with-library.template");
    std::fs::write(
        &with_library,
        format!("om-loop dispatch template v2\nwall-seconds 60\narg --papers\narg {lib}\n"),
    )
    .unwrap();
    let refusal = refused(
        &om_loop_unlimited(
            &peer,
            &out,
            &task,
            &[
                "--papers",
                lib,
                "--cite-judge",
                with_library.to_str().unwrap(),
            ],
        ),
        2,
    );
    assert!(refusal.contains("--papers"), "{refusal}");
    // Nothing was written and nothing was asked of the model.
    assert!(!out.exists());
    let asked = std::fs::read_dir(peer.dir.path().join("requests")).unwrap();
    assert_eq!(asked.count(), 0);
}

/// A payload in the mind's text form, written here on its own so that the
/// test pins the form `cite-check` reads.
fn payload(kind: &str, fields: &[(&str, &str)]) -> Vec<u8> {
    let mut out = format!("om-atom 1 {kind}\n");
    for (name, value) in fields {
        out.push_str(&format!("field {name} {}\n{value}\n", value.len()));
    }
    out.into_bytes()
}

/// A folder of the form `om-loop mind export` writes, holding `payloads`.
/// Returns each atom's id.
fn export(dir: &Path, payloads: &[Vec<u8>]) -> Vec<String> {
    std::fs::create_dir_all(dir).unwrap();
    let (mut manifest, mut ids) = (String::new(), Vec::new());
    for (n, p) in payloads.iter().enumerate() {
        let id = sha256(format!("atom {n}").as_bytes()).to_string();
        std::fs::write(dir.join(format!("{id}.txt")), p).unwrap();
        manifest.push_str(&format!(
            "atom {id} run {} receipt {} payload {} {}\n",
            sha256(b"run"),
            sha256(b"receipt"),
            sha256(p),
            p.len()
        ));
        ids.push(id);
    }
    std::fs::write(dir.join("atoms.txt"), manifest).unwrap();
    ids
}

#[test]
fn stored_statements_are_put_to_the_library_again_with_no_run_and_no_model() {
    let dir = TempDir::new("cite-check");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let lib = lib_dir.to_str().unwrap();
    let manifest = papers::Library::open(&lib_dir).unwrap().manifest();

    // One atom as a judged run made it.
    let first = teacher();
    let second = Peer::start(&[
        &call(
            "v1",
            "verdict",
            serde_json::json!({"item": 1, "supported": true, "why": "both figures"}),
        ),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    let judged_by = template(&dir, &second, "judge-model");
    ok(&om_loop_unlimited(
        &first,
        &out,
        &task_file(&dir),
        &["--papers", lib, "--cite-judge", judged_by.to_str().unwrap()],
    ));
    let e = enrol::enrol(&out, None).unwrap();
    assert_eq!(e.atoms.len(), 1);
    let made = e.atoms[0].payload.clone();

    // The same atom written by hand is the same bytes: the form is pinned.
    let digest = sha256(ABSTRACT.as_bytes()).to_string();
    let start = ABSTRACT.find(QUOTE).unwrap();
    let span = format!("{start}-{}", start + QUOTE.len());
    let sourced = |statement: &str, span: &str| {
        payload(
            "sourced-statement",
            &[
                ("statement", statement),
                ("quote", QUOTE),
                ("text", ID),
                ("sha256", &digest),
                ("bytes", span),
                ("licence", "CC0-1.0"),
                ("url", "https://arxiv.org/abs/2401.00001v2"),
            ],
        )
    };
    assert_eq!(made, sourced(HELD, &span));

    // It stands; an atom of another kind is counted and not judged.
    let other = payload(
        "verified-result",
        &[("task", "a task"), ("check", "cargo test")],
    );
    let good = dir.path().join("export-good");
    export(&good, &[made.clone(), other.clone()]);
    let check = |atoms: &Path| {
        om_loop_args(&[
            "mind",
            "cite-check",
            "--atoms",
            atoms.to_str().unwrap(),
            "--papers",
            lib,
        ])
    };
    assert_eq!(
        ok_stdout(&check(&good)),
        format!("library {manifest}\natoms 2 sourced 1\nstand 1\nfailed 0\n")
    );

    // A statement with a number its quote lacks, and one whose bytes are not
    // where the quote stands, do not: each is named, and the status is 1.
    let bad = dir.path().join("export-bad");
    let ids = export(
        &bad,
        &[
            made.clone(),
            sourced("Error drops to 9.3 percent.", &span),
            sourced(HELD, "0-61"),
            other,
        ],
    );
    let result = check(&bad);
    assert_eq!(result.status.code(), Some(1));
    let said = String::from_utf8(result.stdout.clone()).unwrap();
    assert!(
        said.starts_with(&format!(
            "library {manifest}\natoms 4 sourced 3\nstand 1\nfailed 2\n"
        )),
        "{said}"
    );
    assert!(
        said.contains(&format!("failed atom {}: ", ids[1])) && said.contains("9.3"),
        "{said}"
    );
    assert!(
        said.contains(&format!(
            "failed atom {}: the atom's `bytes` is 0-61, and the library gives {span}",
            ids[2]
        )),
        "{said}"
    );
    assert_eq!(said.lines().count(), 6, "{said}");

    // A file changed since the export is a fault, and so is a library whose
    // text is not the manifest's.
    std::fs::write(good.join(format!("{}.txt", sha256(b"atom 0"))), b"changed").unwrap();
    let fault = refused(&check(&good), 1);
    assert!(
        fault.contains("the file is not the payload atoms.txt names"),
        "{fault}"
    );
    let text = lib_dir
        .join(papers::DIR_TEXTS)
        .join(format!("{digest}.txt"));
    std::fs::write(&text, ABSTRACT.replace("9.1", "9.2")).unwrap();
    let fault = refused(&check(&bad), 1);
    assert!(fault.starts_with("om-loop mind cite-check: "), "{fault}");
    assert!(
        refused(&om_loop_args(&["mind", "cite-check", "--atoms", "x"]), 1)
            .contains("usage: om-loop mind cite-check --atoms DIR --papers DIR")
    );
}

/// The whole path with the mind store: a judged run mints its supported
/// statement at close, the mind exports it, and the export is put to the
/// library again.
/// A chat (`om-loop acp`) is one recorded run, so what it cites is judged and
/// enrolled when that run closes: here when the editor leaves, with no
/// `finish`. The statement the judge supported is an atom; the person's words
/// are in no atom, and a run that did not finish gives no work atom.
#[test]
fn a_chat_that_cites_is_judged_and_enrolled_when_its_run_closes() {
    use super::acp_edge::{open_session, prompt, updates, Editor};
    let dir = TempDir::new("cite-chat");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let first = Peer::start(&[
        &cite("c1", HELD),
        "text\tRecorded.",
        &cite("c2", OVERSTATED),
        "text\tRecorded that too.",
    ]);
    let second = Peer::start(&[
        &call(
            "v1",
            "verdict",
            serde_json::json!({"item": 1, "supported": true, "why": "the quote gives both figures"}),
        ),
        &call(
            "v2",
            "verdict",
            serde_json::json!({"item": 2, "supported": false, "why": "the quote names one task"}),
        ),
        "finish-call",
    ]);
    let judged_by = template(&dir, &second, "judge-model");
    #[cfg_attr(not(feature = "mind"), allow(unused_mut))]
    let mut extra = vec![
        "--papers",
        lib_dir.to_str().unwrap(),
        "--cite-judge",
        judged_by.to_str().unwrap(),
    ];
    #[cfg(feature = "mind")]
    let mind = dir.path().join("mind");
    #[cfg(feature = "mind")]
    extra.extend(["--enrol-mind", mind.to_str().unwrap()]);
    let mut editor = Editor::start(&first, &sessions, &extra);
    let session = open_session(&mut editor, &project);

    const ASKED: &str = "What does the paper measure at 1024 positions?";
    prompt(&mut editor, 2, &session, ASKED);
    let (done, notes) = editor.until(2, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    // The editor is shown the call, and the model's words after it.
    assert_eq!(updates(&notes, "tool_call").len(), 1, "{notes:#?}");
    let said: Vec<_> = updates(&notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(said, ["Recorded."]);
    prompt(
        &mut editor,
        3,
        &session,
        "Is it the best code for every task?",
    );
    let (done, _) = editor.until(3, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    // Nothing is judged or enrolled while the chat goes on.
    let out = sessions.join(&session).join("run-1");
    assert!(!out.join(judge::DIR_JUDGE).exists());
    assert!(!out.join("enrol").exists());
    editor.close();

    let (_plan, log) = read_run(&out);
    assert_eq!(log.closed(), Some(LoopOutcome::TurnsDone));
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.contains("cite-judge: items "), "{run_txt}");
    assert!(run_txt.contains(" asked 2 of 2 run "), "{run_txt}");

    let e = enrol::enrol(&out, None).unwrap();
    let receipt = String::from_utf8(e.receipt.clone()).unwrap();
    assert!(receipt.starts_with("om-enrol 2\n"), "{receipt}");
    assert!(
        receipt.contains("verdicts supported 1 unsupported 1 none 0\nwork none: "),
        "{receipt}"
    );
    assert!(
        receipt.ends_with(
            "count verified-result 0\ncount invariant 0\ncount failure-with-reason 0\n\
             count sourced-statement 1\nminted 1\n"
        ),
        "{receipt}"
    );
    assert_eq!(e.atoms.len(), 1);
    assert_eq!(e.atoms[0].kind, Kind::SourcedStatement);
    let atom = String::from_utf8(e.atoms[0].payload.clone()).unwrap();
    assert!(atom.contains(HELD) && atom.contains(QUOTE), "{atom}");
    assert!(
        !atom.contains(ASKED) && !atom.contains(OVERSTATED),
        "{atom}"
    );
    assert!(!receipt.contains(ASKED), "{receipt}");

    // With a mind, the close minted that one atom from the files it wrote.
    #[cfg(feature = "mind")]
    {
        assert!(run_txt.contains("enrol: 1 atoms into "), "{run_txt}");
        assert_eq!(
            std::fs::read(out.join("enrol").join("receipt.txt")).unwrap(),
            e.receipt
        );
        let export = dir.path().join("export");
        let exported = ok_stdout(&om_loop_args(&[
            "mind",
            "export",
            "--dir",
            mind.to_str().unwrap(),
            "--out",
            export.to_str().unwrap(),
        ]));
        assert!(exported.contains("exported 1\n"), "{exported}");
    }
}

#[cfg(feature = "mind")]
#[test]
fn a_judged_run_mints_its_supported_statement_and_the_minds_export_is_rechecked() {
    let dir = TempDir::new("cite-mind");
    let lib_dir = dir.path().join("library");
    library(&lib_dir);
    let lib = lib_dir.to_str().unwrap();
    let mind = dir.path().join("mind");
    let first = teacher();
    let second = Peer::start(&[
        &call(
            "v1",
            "verdict",
            serde_json::json!({"item": 1, "supported": true, "why": "both figures"}),
        ),
        &call(
            "v2",
            "verdict",
            serde_json::json!({"item": 2, "supported": false, "why": "one task"}),
        ),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    let judged_by = template(&dir, &second, "judge-model");
    ok(&om_loop_unlimited(
        &first,
        &out,
        &task_file(&dir),
        &[
            "--papers",
            lib,
            "--cite-judge",
            judged_by.to_str().unwrap(),
            "--enrol-mind",
            mind.to_str().unwrap(),
        ],
    ));
    let run_txt = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run_txt.contains("enrol: 1 atoms into "), "{run_txt}");
    let receipt = std::fs::read(out.join("enrol/receipt.txt")).unwrap();
    let text = String::from_utf8(receipt.clone()).unwrap();
    assert!(
        text.starts_with("om-enrol 2\n") && text.ends_with("minted 1\n"),
        "{text}"
    );

    let export = dir.path().join("export");
    let said = ok_stdout(&om_loop_args(&[
        "mind",
        "export",
        "--dir",
        mind.to_str().unwrap(),
        "--out",
        export.to_str().unwrap(),
    ]));
    assert!(said.contains("exported 1\n"), "{said}");
    let listed = std::fs::read_to_string(export.join("atoms.txt")).unwrap();
    let head = std::fs::read_to_string(out.join("loop.head")).unwrap();
    assert!(
        listed.contains(&format!(" run {} ", head.trim())),
        "{listed}"
    );
    assert!(
        listed.contains(&format!(" receipt {} ", sha256(&receipt))),
        "{listed}"
    );
    let manifest = papers::Library::open(&lib_dir).unwrap().manifest();
    assert_eq!(
        ok_stdout(&om_loop_args(&[
            "mind",
            "cite-check",
            "--atoms",
            export.to_str().unwrap(),
            "--papers",
            lib,
        ])),
        format!("library {manifest}\natoms 1 sourced 1\nstand 1\nfailed 0\n")
    );

    // ONE_MIND.md §3.7.25 Part 4: the statement was minted in the well of
    // reading, at the point over its quote in the paper's abstract, and is
    // found by the text, by the paper and in the whole well, and not under
    // the paper's other text or in the well of work.
    let find = |mind: &Path, by: &[&str]| {
        let dir = mind.to_str().unwrap();
        ok_stdout(&om_loop_args(
            &[&["mind", "find", "--dir", dir], by].concat(),
        ))
    };
    let paper = ID.strip_suffix("/abstract").unwrap();
    let (_, _, [x, y]) = om_mind::place::text_cell(ID).unwrap();
    let (_, _, [px, py]) = om_mind::place::paper_cell(paper).unwrap();
    let start = ABSTRACT.find(QUOTE).unwrap() as u64;
    let placed = om_mind::place::address(
        &om_ir::digest::Digest32([0; 32]),
        &om_mind::place::Place::Text {
            id: ID.to_string(),
            start,
            end: start + QUOTE.len() as u64,
            of: ABSTRACT.len() as u64,
        },
    )
    .unwrap()
    .well
    .unwrap();
    let ((_, octave, [cx, cy]), [r, s, t]) = (placed.key(), placed.residual());
    let id = listed.split(' ').nth(1).unwrap();
    let atom = format!("atom {id} well 0 octave {octave} cell {cx} {cy} fraction {r} {s} {t}\n");
    assert_eq!(
        find(&mind, &["--text", ID]),
        format!("cell 0 0 {x} {y} atoms 1\n{atom}")
    );
    assert_eq!(
        find(&mind, &["--paper", paper]),
        format!("cell 0 1 {px} {py} atoms 1\n{atom}")
    );
    assert_eq!(
        find(&mind, &["--well", "0"]),
        format!("well 0 atoms 1\n{atom}")
    );
    assert_eq!(
        find(&mind, &["--text", &format!("{paper}/full")]),
        format!("cell 0 0 {} {y} atoms 0\n", x + 1)
    );
    assert_eq!(find(&mind, &["--well", "1"]), "well 1 atoms 0\n");

    // The stored run read again mints the same atom at the same place, into
    // a new mind and into the one that holds it.
    for (n, into) in [dir.path().join("mind-again"), mind.clone()]
        .iter()
        .enumerate()
    {
        let again = dir.path().join(format!("enrol-again-{n}"));
        ok_stdout(&om_loop_args(&[
            "mind",
            "enrol",
            "--run-dir",
            out.to_str().unwrap(),
            "--out",
            again.to_str().unwrap(),
            "--dir",
            into.to_str().unwrap(),
        ]));
        assert_eq!(
            find(into, &["--well", "0"]),
            format!("well 0 atoms 1\n{atom}")
        );
    }
}

/// The chat of the minting pilot (PR-DISTILL-X1, ONE_MIND.md §6): `om-loop
/// acp` is sent the prompts of a file, one a line, each when the one before
/// has ended, and asks a served model. Ignored: it needs
/// `OM_MODEL_ENDPOINT`, `OM_MODEL_NAME`, `OM_MODEL_CONTEXT_WINDOW`,
/// `OM_CITE_CHAT_ROOT` (an existing folder that holds `prompts.txt`; the
/// project and the sessions are made in it and kept) and
/// `OM_CITE_CHAT_OPTIONS` (the other options of `om-loop acp`, one a line:
/// the run's bounds, `--papers`, `--cite-judge`, `--enrol-mind`). It asserts
/// what the edge owes: every prompt ends with a stop reason and the agent
/// closes with status 0, which it does only when the chat's run was
/// written, judged and enrolled. What the model did is printed as measured,
/// one `cite-chat` line a prompt, and `OM_CITE_CHAT_ROOT/session.txt` names
/// the session.
#[test]
#[ignore]
fn live_chat_from_a_prompts_file() {
    use super::acp_edge::{open_session, prompt, updates, Editor};
    let need = |name: &str| {
        std::env::var(name)
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| panic!("this test needs {name} (see its doc)"))
    };
    let model = [
        "--endpoint".to_string(),
        need("OM_MODEL_ENDPOINT"),
        "--model".to_string(),
        need("OM_MODEL_NAME"),
        "--context-window".to_string(),
        need("OM_MODEL_CONTEXT_WINDOW"),
    ];
    let root = PathBuf::from(need("OM_CITE_CHAT_ROOT"));
    let options = need("OM_CITE_CHAT_OPTIONS");
    let options: Vec<&str> = options.lines().collect();
    let prompts = std::fs::read_to_string(root.join("prompts.txt")).unwrap();
    let (project, sessions) = (root.join("project"), root.join("sessions"));
    std::fs::create_dir_all(&project).unwrap();
    let mut editor = Editor::start_served(
        &model,
        &sessions,
        &options,
        std::time::Duration::from_secs(1800),
    );
    let session = open_session(&mut editor, &project);
    std::fs::write(root.join("session.txt"), format!("{session}\n")).unwrap();
    for (n, text) in prompts.lines().enumerate() {
        let id = n as i64 + 2;
        prompt(&mut editor, id, &session, text);
        // The chat needs no change to the project: a call that asks is refused.
        let (done, notes) = editor.until(id, Some("reject-once"));
        let stop = done["result"]["stopReason"]
            .as_str()
            .unwrap_or_else(|| panic!("prompt {} ended with no stop reason: {done}", n + 1));
        println!(
            "cite-chat prompt {} stop {stop} calls {} message-chunks {}",
            n + 1,
            updates(&notes, "tool_call").len(),
            updates(&notes, "agent_message_chunk").len()
        );
    }
    editor.close();
}
