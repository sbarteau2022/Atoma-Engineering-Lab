//! The kit: what its ledger, its reader and its commands refuse.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no test noticed.

use super::common::*;
use om_harness_model::kit::{read_tree, MAX_SKILLS};
use om_harness_model::kit_pack::chosen;
use om_harness_model::kit_pack::MAX_PACK_LIST;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn om_kit(args: &[&str]) -> Output {
    let mut c = Command::new(recorder_path());
    c.arg("kit").args(args).output().unwrap()
}

/// A skill, pack or tool folder under `kind`, with what a good one holds.
fn entry(draft: &Path, kind: &str, name: &str) {
    let front = |f: &str| format!("---\nname: {name}\ndescription: says so\n---\n{f}\n");
    let file = match kind {
        "skills" => "SKILL.md",
        "packs" => "PACK.md",
        _ => "TOOL.md",
    };
    write(draft, &format!("{kind}/{name}/{file}"), &front("Body."));
    if kind == "tools" {
        let plan = r#"{"params":[],"plan":{"order":"one_at_a_time","scope":["out"],"solutions":[{"steps":[{"kind":"change","run":"echo a > out"},{"kind":"check","run":"test -f out","expect":[]}]}]}}"#;
        write(draft, &format!("{kind}/{name}/plan.json"), plan);
    }
}

#[test]
fn a_kit_takes_names_only_in_their_form_and_no_more_than_its_bounds() {
    let dir = TempDir::new("kit-names");
    let long = "a".repeat(65);
    let tool_long = "a".repeat(49);
    for (i, (kind, name)) in [
        ("skills", "a b"),
        ("skills", long.as_str()),
        ("tools", "1ab"),
        ("tools", "aB"),
        ("tools", tool_long.as_str()),
    ]
    .iter()
    .enumerate()
    {
        let draft = dir.path().join(format!("bad{i}"));
        entry(&draft, kind, name);
        let why = read_tree(&draft, false).unwrap_err();
        assert!(why.contains("name is 1 to"), "{kind}/{name}: {why}");
    }
    let good = dir.path().join("good");
    entry(&good, "skills", "A.b-c_1");
    entry(&good, "packs", "A.b-c_1");
    entry(&good, "packs", "other");
    entry(&good, "tools", "a_1");
    entry(&good, "tools", &"b".repeat(48));
    for i in 1..MAX_SKILLS {
        entry(&good, "skills", &format!("s{i}"));
    }
    let tree = read_tree(&good, false).unwrap();
    let listing = dir.path().join("listing");
    let front = "---\nname: p\ndescription: says so\nmcp: a b\n---\nBody.\n";
    write(&listing, "packs/p/PACK.md", front);
    let why = read_tree(&listing, false).unwrap_err();
    assert!(why.contains("which is not 1 to 64 bytes"), "{why}");
    let out = ok_stdout(&om_kit(&["check", s(&good)]));
    assert!(
        out.contains(&format!("skills={MAX_SKILLS} tools=2")),
        "{out}"
    );
    let two = ["A.b-c_1".to_string(), "other".to_string()];
    assert_eq!(chosen(&tree, &two).unwrap().len(), 2);
    let twice = [two[1].clone(), two[1].clone()];
    let why = chosen(&tree, &twice).unwrap_err();
    assert!(why.contains("is named twice"), "{why}");
    entry(&good, "skills", "one-too-many");
    let why = read_tree(&good, false).unwrap_err();
    assert!(why.contains("skills, more than"), "{why}");
}

#[test]
fn a_trial_is_repeated_at_least_once_and_no_more_than_the_bound() {
    let dir = TempDir::new("kit-repeats");
    let held = dir.path().join("held");
    fs::write(&held, "x\n").unwrap();
    for repeats in ["0", "65"] {
        let o = om_kit(&[
            "trial",
            "nowhere",
            "p",
            "--runner",
            "r",
            "--template",
            s(&held),
            "--task-set",
            s(&held),
            "--out",
            "o",
            "--repeats",
            repeats,
        ]);
        let why = refused(&o, 1);
        assert!(why.contains("--repeats is 1 to 64"), "{repeats}: {why}");
    }
    let o = om_kit(&[
        "trial",
        "nowhere",
        "p",
        "--runner",
        "r",
        "--template",
        s(&held),
        "--task-set",
        s(&held),
        "--out",
        "o",
        "--repeats",
        "64",
    ]);
    let why = refused(&o, 1);
    assert!(!why.contains("--repeats is"), "{why}");
    // `--parallel` is a number from 1.
    for (n, code) in [("0", 2), ("1", 1), ("2", 1)] {
        let o = om_kit(&[
            "trial",
            "nowhere",
            "p",
            "--runner",
            "r",
            "--template",
            s(&held),
            "--task-set",
            s(&held),
            "--out",
            "o",
            "--parallel",
            n,
        ]);
        let why = refused(&o, code);
        assert_eq!(
            why.contains("--parallel is a number from 1"),
            code == 2,
            "{n}: {why}"
        );
    }
}

/// The ledger's entries as they stand, from `kit.record`.
fn bodies(record: &str) -> Vec<String> {
    let mut rest = record.split_once('\n').unwrap().1;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let (line, after) = rest.split_once('\n').unwrap();
        let len: usize = line.rsplit(' ').next().unwrap().parse().unwrap();
        out.push(after[..len].to_string());
        rest = &after[len + 1..];
    }
    out
}

/// Writes the entries as a ledger whose chain holds, head and all.
fn chain(kit: &Path, entries: &[String]) {
    let put = |b: &mut Vec<u8>, x: &[u8]| {
        b.extend_from_slice(&(x.len() as u32).to_le_bytes());
        b.extend_from_slice(x);
    };
    let mut text = "om-kit record v1\n".to_string();
    let mut prev = om_harness::ir::harness::Digest32([0; 32]);
    for (i, body) in entries.iter().enumerate() {
        let n = i as u32 + 1;
        text += &format!("entry {n} {prev} {}\n{body}\n", body.len());
        let mut b = Vec::new();
        put(&mut b, b"om-kit-entry-v1");
        b.extend_from_slice(&n.to_le_bytes());
        b.extend_from_slice(&prev.0);
        put(&mut b, body.as_bytes());
        prev = sha(&b);
    }
    fs::write(kit.join("kit.record"), text).unwrap();
    fs::write(kit.join("kit.head"), format!("{prev}\n")).unwrap();
}

/// `body` with the value of its `key` line replaced.
fn with(body: &str, key: &str, value: &str) -> String {
    let mut found = false;
    let out: Vec<String> = body
        .split('\n')
        .map(|l| match l.split_once(' ') {
            Some((k, _)) if k == key && !found => {
                found = true;
                format!("{key} {value}")
            }
            _ => l.to_string(),
        })
        .collect();
    assert!(found, "no {key} line in {body}");
    out.join("\n")
}

/// Every entry of an applied and reverted kit is held to what it stands
/// for: a ledger whose chain holds but whose entry says otherwise is refused.
/// `kit` is a kit with a trial, an apply and a revert behind it.
pub fn a_changed_ledger_entry_is_refused(kit: &Path) {
    let verify = || om_kit(&["verify", s(kit)]);
    let record = fs::read_to_string(kit.join("kit.record")).unwrap();
    let good = bodies(&record);
    chain(kit, &good);
    assert_eq!(fs::read_to_string(kit.join("kit.record")).unwrap(), record);
    let first = |kind: &str| {
        let line = format!("kind {kind}");
        let at = good.iter().position(|b| b.lines().any(|l| l == line));
        at.unwrap_or_else(|| panic!("no {kind} entry"))
    };
    let other = "0".repeat(64);
    // The first trial's receipt, saying another base, kept by its name.
    let trial = &good[first("trial")];
    let named = trial
        .lines()
        .find_map(|l| l.strip_prefix("trial-file "))
        .unwrap();
    let receipt = fs::read_to_string(kit.join("evidence").join(named)).unwrap();
    let base = receipt.lines().find(|l| l.starts_with("base ")).unwrap();
    let changed = receipt.replacen(base, &format!("base {other}"), 1);
    let digest = sha(changed.as_bytes()).to_string();
    fs::write(kit.join("evidence").join(&digest), changed).unwrap();
    let not_its = "that is not its intent's";
    for (kind, key, value, says) in [
        (
            "applying",
            "to",
            other.as_str(),
            "not its proposal's change",
        ),
        (
            "reverting",
            "to",
            other.as_str(),
            "not from the live version",
        ),
        ("applied", "from", other.as_str(), not_its),
        ("applied", "to", other.as_str(), not_its),
        ("review", "reviewer", "someone", "review entry is not what"),
        ("trial", "runner", "someone", "trial entry is not what"),
        ("trial", "verdict", "void", "trial entry is not what"),
        (
            "trial",
            "trial-file",
            digest.as_str(),
            "trial entry is not what",
        ),
    ] {
        let mut entries = good.clone();
        let at = first(kind);
        entries[at] = with(&entries[at], key, value);
        chain(kit, &entries);
        let why = refused(&verify(), 1);
        assert!(why.contains(says), "{kind} {key}: {why}");
    }
    // An apply that follows a reject, both as the ledger recorded them.
    let rejected = good
        .iter()
        .find(|b| b.lines().any(|l| l == "verdict reject"))
        .expect("the kit holds a rejected review");
    let mut entries = good.clone();
    entries.insert(first("applying"), rejected.clone());
    chain(kit, &entries);
    let why = refused(&verify(), 1);
    assert!(why.contains("is a reject"), "{why}");
    chain(kit, &good);
    ok(&verify());
}

/// A pack's list is bounded, and no kit file holds a carriage return.
#[test]
fn a_pack_s_list_and_a_kit_file_s_bytes_are_bounded() {
    let dir = TempDir::new("kit-lists");
    let draft = dir.path().join("long");
    let names: Vec<String> = (0..MAX_PACK_LIST + 2).map(|i| format!("m{i}")).collect();
    let front = format!(
        "---\nname: p\ndescription: says so\nmcp: {}\n---\nBody.\n",
        names.join(", ")
    );
    write(&draft, "packs/p/PACK.md", &front);
    let why = read_tree(&draft, false).unwrap_err();
    assert!(why.contains("tools or skills, more than"), "{why}");
    for (i, body) in ["Bo\rdy.", "Bo\0dy."].iter().enumerate() {
        let draft = dir.path().join(format!("byte{i}"));
        let text = format!("---\nname: s\ndescription: says so\n---\n{body}\n");
        write(&draft, "skills/s/SKILL.md", &text);
        let why = read_tree(&draft, false).unwrap_err();
        assert!(why.contains("a carriage return or a NUL byte"), "{why}");
    }
}

/// A description is 1 to 1024 bytes, a pack's list holds its bound, `revert`
/// wants its reason, and a kit's identity is the recorded bytes: domain,
/// count, then each path with its length and its file's SHA-256.
#[test]
fn a_kit_s_bounds_are_exact_and_its_identity_is_the_recorded_bytes() {
    let dir = TempDir::new("kit-exact");
    for (len, taken) in [(0, false), (1, true), (1024, true), (1025, false)] {
        let draft = dir.path().join(format!("d{len}"));
        let front = format!(
            "---\nname: s\ndescription: {}\n---\nBody.\n",
            "d".repeat(len)
        );
        write(&draft, "skills/s/SKILL.md", &front);
        match read_tree(&draft, false) {
            Ok(_) => assert!(taken, "{len}"),
            Err(why) => assert!(!taken && why.contains("empty or longer"), "{len}: {why}"),
        }
    }
    let draft = dir.path().join("full");
    let names: Vec<String> = (0..MAX_PACK_LIST).map(|i| format!("m{i}")).collect();
    let pack = format!(
        "---\nname: p\ndescription: says so\nmcp: {}\n---\nBody.\n",
        names.join(", ")
    );
    write(&draft, "packs/p/PACK.md", &pack);
    let mut recorded = Vec::new();
    for part in [b"om-kit-manifest-v1".as_slice(), b"packs/p/PACK.md"] {
        recorded.extend_from_slice(&(part.len() as u64).to_le_bytes());
        recorded.extend_from_slice(part);
        if part.starts_with(b"om-") {
            recorded.extend_from_slice(&1u64.to_le_bytes());
        }
    }
    recorded.extend_from_slice(&sha(pack.as_bytes()).0);
    let out = ok_stdout(&om_kit(&["check", s(&draft)]));
    assert!(
        out.starts_with(&format!("kit: {} ", sha(&recorded))),
        "{out}"
    );
    let o = om_kit(&[
        "revert", "nowhere", "--to", "x", "--by", "me", "--reason", "",
    ]);
    let why = refused(&o, 1);
    assert!(why.contains("--reason is one line"), "{why}");
}
