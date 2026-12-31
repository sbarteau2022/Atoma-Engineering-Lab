//! The whole output of every command on real input: the committed corpus c1
//! (its corpus file and its recorded sessions), and the committed graph of
//! `evidence/mem/mem2b/ktrace2`. Where a slice of a recorded file can be
//! compared directly it is; elsewhere the SHA-256 of the bytes the code wrote
//! when the records last reproduced is pinned, with a few lines of them.
//!
//! The session commands read the sessions under a tokenizer of bytes made
//! here (the checkpoint's 20 MB are not in the tree) and the checkpoint's own
//! chat template (`fixtures/chat_template.jinja`, the file of the branch
//! `fixtures/qwen35-tokenizer`, known by its digest). Their token counts are
//! therefore byte counts, not the records' counts.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, planted faults).

use om_ir::text::SplitPattern;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("om-reuse-out-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
    fn file(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn evidence(name: &str) -> String {
    repo()
        .join("evidence/mem")
        .join(name)
        .to_str()
        .unwrap()
        .to_string()
}

fn text_of(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Standard output of a run that ends well, from the repository root.
fn run(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_om-reuse"))
        .args(args)
        .current_dir(repo())
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "{args:?}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// How well a fit went, as a fit prints it. It hangs on the last bit of the
/// platform's `exp`, `ln` and `cos`, and glibc has one of each for processors with FMA
/// and one for those without (0.000464 and 0.000466 for the first here).
const LOSSES: [f64; 10] = [
    0.000464, 0.011359, 0.000459, 0.018707, 0.066785, 0.000491, 0.015372, 0.000436, 0.007083,
    0.003811,
];

/// `got` is the pinned bytes, but for the losses, each written `~` and near
/// one of [`LOSSES`]; `lines` are lines of them, for the reader.
#[track_caller]
fn pinned(got: &str, sha: &str, lines: &[&str]) {
    for l in lines {
        assert!(got.lines().any(|g| g == *l), "no line `{l}` in\n{got}");
    }
    let mut parts = got.split_inclusive("loss");
    let mut kept = parts.next().unwrap_or("").to_string();
    for part in parts {
        let (sign, rest) = part.split_at(1);
        let end = rest.find([' ', '\n']).unwrap_or(rest.len());
        match rest[..end].parse::<f64>() {
            Ok(loss) => {
                let near = |want: &f64| (loss / want - 1.0).abs() < 0.02;
                assert!(LOSSES.iter().any(near), "loss {loss} in\n{got}");
                kept.extend([sign, "~", &rest[end..]]);
            }
            Err(_) => kept.push_str(part),
        }
    }
    assert_eq!(hex(kept.as_bytes()), sha, "\n{got}");
}

// ---------------------------------------------------------------------------
// The corpus file of c1.

fn corpus_c1() -> String {
    let o = Command::new("gunzip")
        .arg("-c")
        .arg(evidence("corpus-c1/corpus.txt.gz"))
        .output()
        .unwrap();
    assert!(o.status.success());
    String::from_utf8(o.stdout).unwrap()
}

/// The header of `corpus` and its sessions `names`, as they stand.
fn slice(corpus: &str, names: &[&str]) -> String {
    let mut keep = true;
    let mut out = String::new();
    for l in corpus.lines() {
        if let Some(rest) = l.strip_prefix("session ") {
            keep = names.contains(&rest.split(' ').next().unwrap());
        }
        if keep {
            out.push_str(l);
            out.push('\n');
        }
    }
    out
}

/// PR-MEM-1's command on `corpus`, at its recorded settings.
fn mem1(corpus: &str, arms: &str, ids: &str, more: &[&str]) -> String {
    let mut a = vec!["mem1", "--corpus", corpus, "--split", "all", "--arms", arms];
    a.extend(["--capacity", ids]);
    a.extend("--mean-gap-ms 15000 --slots 4".split(' '));
    a.extend("--prefill-us 1040 --decode-us 20000 --seeds 45285,54707".split(' '));
    a.extend_from_slice(more);
    run(&a)
}

/// Two of the ten recorded seeds: their rows are the record's.
#[test]
fn mem1_prints_the_rows_of_its_record() {
    let d = Dir::new("mem1");
    let c = d.file("c1.txt", &corpus_c1());
    let out = mem1(&c, "H0,S0,R1,V1,ORACLE,INF", "131072", &[]);
    let record = text_of(&evidence("mem1/precondition.txt"));
    let rows: Vec<&str> = out.lines().filter(|l| l.starts_with("seed ")).collect();
    assert_eq!(rows.len(), 2);
    for r in rows {
        assert!(record.lines().any(|l| l == r), "not in the record: {r}");
    }
    // The first line names the corpus file.
    pinned(
        out.split_once('\n').unwrap().1,
        "aa8544b825116f3ceee3fee7e2015b19d4a8a2a8cda1916e30d3b322bb367666",
        &[],
    );
}

/// The power table costs the same whatever the corpus and grows with the
/// pairs of arms, so it is asked of one pair.
#[test]
fn mem1_power_of_two_sessions() {
    let d = Dir::new("power");
    let c = d.file("two.txt", &slice(&corpus_c1(), &["s10", "s23"]));
    let out = mem1(&c, "H0,ORACLE", "49152", &["--power"]);
    pinned(
        out.split_once('\n').unwrap().1,
        "3c97b0ce415f33f3a9028cc5ef9414814ac55728eb2954363106b5c9ccce795c",
        &[],
    );
}

/// Seeds from a commit id: the first two groups of four hex digits are the
/// first two seeds.
#[test]
fn mem1_takes_its_seeds_from_a_commit() {
    let d = Dir::new("commit");
    let c = d.file("two.txt", &slice(&corpus_c1(), &["s10", "s23"]));
    let id = "00010002000300040005000600070008000900a0";
    let out = run(&[
        "mem1",
        "--corpus",
        &c,
        "--arms",
        "INF",
        "--seeds-from-commit",
        id,
    ]);
    let seeds: Vec<&str> = out
        .lines()
        .filter_map(|l| l.strip_prefix("seed ")?.split(' ').next())
        .collect();
    assert_eq!(seeds, ["1", "2", "3", "4", "5", "6", "7", "8", "9", "160"]);
}

#[test]
fn mem4_and_pieces_of_corpus_c1() {
    let d = Dir::new("mem4");
    let c = d.file("c1.txt", &corpus_c1());
    pinned(
        &run(&["mem4", "--corpus", &c]),
        "5161fff25ae80fb027df3613d0fc55280cd34da99fc4712b48f6ff6e3c5134a5",
        &[],
    );
    let ms = "64:6061.0,256:4323.3,512:4106.5,1024:4048.5";
    let out = run(&["pieces", "--corpus", &c, "--tokens", "4028", "--ms", ms]);
    pinned(
        &out,
        "ec522d915e383ae1b521be66b572b9aac06fc9d59d4f4e8ea139a2d6e8a19e06",
        &[],
    );
}

/// One session of each split, so a run takes seconds.
#[test]
fn mem4_sched_of_two_sessions() {
    let d = Dir::new("sched");
    let c = d.file("two.txt", &slice(&corpus_c1(), &["s10", "s23"]));
    let base = ["mem4-sched", "--corpus", &c, "--budget-gb", "4"];
    let at_32 = ["--from-stride", "32", "--to-stride", "32"];
    for (flags, strides, sha) in [
        (
            "",
            &[][..],
            "f13d837c2c46e97fd072a49cf80afaf0e032c7a4b0ebd53d3b92f8b76a3f3299",
        ),
        (
            "--disk --from-stride 16 --to-stride 32",
            &[],
            "a90795c107455430994c897b0205e6f68f9e8ceef7131f9ed84ec123afd588b3",
        ),
        (
            "--replies --no-think",
            &at_32[..],
            "da71afddd1bfedf0dbf1f12e154e22e7185e67dc315a3bdd9619137a92e537e2",
        ),
        (
            "--decoded --valued",
            &at_32,
            "28b0a4b9846f03d0b836fc9ada728aa7c6236405808e768133c1de038dde74ff",
        ),
        (
            "--shared --in-turn 3 --piece 1024",
            &at_32,
            "ae7e96c65a7d3509a95be4bb6c43d53bb27a8d4d9c7c077527bb9e9c5ee7acfc",
        ),
    ] {
        let mut args = base.to_vec();
        args.extend(flags.split_whitespace());
        args.extend_from_slice(strides);
        pinned(&run(&args), sha, &[]);
    }
}

#[test]
fn sig2_reads_its_committed_fits_as_recorded() {
    let dir = evidence("mem2b/ktrace2");
    let out = run(&["sig2", "read", &dir]);
    assert_eq!(out, text_of(&format!("{dir}/sig2/read.txt")));
}

/// The index of the files linked in three crates, asked with their source
/// files. The lines of times are left out, as are the times in the rest.
#[test]
fn well_probe_of_three_crates() {
    let d = Dir::new("well");
    let code = code_repo(&d);
    let ls = Command::new("git")
        .arg("-C")
        .arg(&code)
        .args(["ls-files", "*.rs"])
        .output()
        .unwrap();
    let files = String::from_utf8(ls.stdout).unwrap();
    // c2 asks for every source file, c3 for those of om-server.
    let c2: String = files.lines().map(|f| format!("c2 {f}\n")).collect();
    let c3: String = files
        .lines()
        .filter(|f| f.starts_with("crates/om-server/"))
        .map(|f| format!("c3 {f}\n"))
        .collect();
    let paths = d.file("paths.txt", &(c2 + &c3));
    let o = Command::new(env!("CARGO_BIN_EXE_om-reuse"))
        .args(["well-probe", "HEAD", &paths])
        .current_dir(&code)
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    let out: String = String::from_utf8(o.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.contains("median_ns"))
        .map(|l| {
            let kept: Vec<&str> = l
                .split(' ')
                .filter(|w| !w.contains("_ms=") && !w.contains("_us="))
                .collect();
            kept.join(" ") + "\n"
        })
        .collect();
    let said = String::from_utf8(o.stderr).unwrap();
    pinned(
        &format!("{said}{out}"),
        "fea6ea382567f98f761981ee1b787ebe84316b6c5d8b5fda566635d541e548bb",
        &["linked_files=36 edges=50 largest=18"],
    );
}

// ---------------------------------------------------------------------------
// The recorded sessions of c1.

/// The byte-level spelling of a byte, by the rule of the tokenizer file.
fn spelled(b: u8) -> char {
    let prints = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if prints(b) {
        return char::from(b);
    }
    let before = (0..b).filter(|&x| !prints(x)).count() as u32;
    char::from_u32(0x100 + before).unwrap()
}

/// A checkpoint folder whose vocabulary is the 256 bytes and the added tokens of turns.
fn tokenizer(d: &Dir) -> String {
    let dir = d.0.join("tok");
    std::fs::create_dir_all(&dir).unwrap();
    let vocab: Map<String, Value> = (0..=255u8)
        .map(|b| (spelled(b).to_string(), json!(b)))
        .collect();
    let level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
    });
    // The added tokens of the checkpoint that the template's turns are made
    // of, the first three special as there.
    let added: Vec<Value> = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    ]
    .iter()
    .enumerate()
    .map(|(i, content)| {
        json!({
            "id": 256 + i, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": i < 3
        })
    })
    .collect();
    let tok = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {
                "type": "Split", "behavior": "Isolated", "invert": false,
                "pattern": {"Regex": SplitPattern::ContractionWordDigitPunctSpace.source_text()}
            },
            level
        ]},
        "post_processor": level,
        "decoder": level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": []
        }
    });
    let config = json!({
        "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": null,
        "add_prefix_space": false
    });
    let template = include_str!("fixtures/chat_template.jinja");
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
    dir.to_str().unwrap().to_string()
}

/// A repository of three crates as they stood at c1's pin, committed in `d`:
/// the whole repository's graph takes a test build 45 s a run.
fn code_repo(d: &Dir) -> PathBuf {
    let code = d.0.join("code");
    std::fs::create_dir_all(&code).unwrap();
    let tree = d.path("code.tar");
    let git = |at: &Path, args: &[&str]| {
        let o = Command::new("git")
            .arg("-C")
            .arg(at)
            .args(["-c", "user.name=t", "-c", "user.email=t@t"])
            .args(args)
            .output()
            .unwrap();
        assert!(o.status.success(), "git {args:?}: {o:?}");
    };
    let out = format!("--output={tree}");
    let crates = ["crates/om-ir", "crates/om-server", "crates/om-transduce"];
    git(
        &repo(),
        &[&["archive", &out, "661ec0e5"][..], &crates].concat(),
    );
    let unpacked = Command::new("tar")
        .arg("-C")
        .arg(&code)
        .args(["-xf", &tree])
        .status()
        .unwrap();
    assert!(unpacked.success());
    // SHA-256 as this repository: the pin check hashes files so.
    git(&code, &["init", "-q", "--object-format=sha256"]);
    git(&code, &["add", "-A"]);
    git(&code, &["commit", "-qm", "code"]);
    code
}

/// Four recorded sessions of c1, unpacked: s20 reads files s02 read, and s23
/// files s10 read, and both walk seams.
const SESSIONS: [&str; 4] = ["s02", "s10", "s20", "s23"];

/// s02 and s20 alone, for the commands that fit a graph at every lookup.
const PAIR: [&str; 2] = ["s02", "s20"];

struct Load {
    d: Dir,
    args: Vec<String>,
}

impl Load {
    fn new(name: &str, sessions: &[&str]) -> Load {
        let d = Dir::new(name);
        let s = d.0.join("sessions");
        std::fs::create_dir_all(&s).unwrap();
        let tar = Command::new("tar")
            .arg("-C")
            .arg(&s)
            .arg("-xzf")
            .arg(evidence("corpus-c1/sessions.tgz"))
            .args(sessions.iter().map(|n| format!("./{n}")))
            .status()
            .unwrap();
        assert!(tar.success());
        let split: String = text_of(&evidence("corpus-c1/split.txt"))
            .lines()
            .filter(|l| sessions.iter().any(|n| l.split(' ').next() == Some(*n)))
            .map(|l| format!("{l}\n"))
            .collect();
        let tok = tokenizer(&d);
        let split = d.file("split.txt", &split);
        let code = code_repo(&d);
        let args = [
            "--sessions",
            s.to_str().unwrap(),
            "--tokenizer",
            &tok,
            "--code-repo",
            code.to_str().unwrap(),
            "--split",
            &split,
            "--code-commit",
            "HEAD",
        ]
        .map(str::to_string)
        .to_vec();
        Load { d, args }
    }

    fn run(&self, cmd: &str, more: &[&str]) -> String {
        let mut a = vec![cmd];
        a.extend(self.args.iter().map(String::as_str));
        a.extend_from_slice(more);
        run(&a)
    }
}

#[test]
fn corpus_of_four_sessions() {
    let l = Load::new("corpus", &SESSIONS);
    let out = l.d.path("corpus.txt");
    let dirs = SESSIONS.map(|n| l.d.path(&format!("sessions/{n}")));
    let mut args = vec!["corpus"];
    args.extend(l.args[2..4].iter().map(String::as_str));
    args.extend(l.args[6..8].iter().map(String::as_str));
    args.extend(["--out", &out]);
    args.extend(dirs.iter().map(String::as_str));
    assert_eq!(run(&args), "");
    pinned(
        &text_of(&out),
        "95470d87410edbbc6886949bc5d49726dc15f9d9d3512c5c0e78eb598e35db98",
        &[],
    );

    // A session of c3 as well: c1's record holds no tool times, c3's does.
    let c3 = l.d.0.join("c3");
    std::fs::create_dir_all(&c3).unwrap();
    let tar = Command::new("tar")
        .arg("-C")
        .arg(&c3)
        .arg("-xJf")
        .arg(evidence("corpus-c3/sessions.tar.xz"))
        .arg("sessions/s006")
        .status()
        .unwrap();
    assert!(tar.success());
    let split = evidence("corpus-c3/split.txt");
    let dir = l.d.path("c3/sessions/s006");
    let mut args = vec!["corpus"];
    args.extend(l.args[2..4].iter().map(String::as_str));
    args.extend(["--split", &split, "--out", &out, &dir]);
    run(&args);
    pinned(
        &text_of(&out),
        "3507b7cb614b1ccd74b19aa076b62d279f8f376925b825ba351979166f4304bd",
        &[],
    );
}

#[test]
fn mem2_of_four_sessions() {
    let l = Load::new("mem2", &SESSIONS);
    pinned(
        &l.run("mem2", &[]),
        "a12562bf23bdc405f361fa3a7edcc2a4a5c5050761cd6bf34492700bfbffffc6",
        &["budget 9216 median_candidate_ids 21258.0 median_pressure 2.3066 scored_lookups 17"],
    );
    pinned(
        &l.run("mem2", &["--arms"]),
        "76490c8ed825955effb7f7bc5fb4907d04a30bcaa299f2ca194f3bb71108a0bc",
        &[],
    );
    pinned(
        &l.run("mem2", &["--arms", "--diag"]),
        "f14db4726eef2946eea5323660441cca1cce24f6d8e99d52f1ade106bd7d0ea7",
        &[],
    );
    // A shell call read as the pinned files its script names.
    let tree = l.args[5].clone();
    let out = l.run("mem2", &["--shell-root", "/app", "--pin-tree", &tree]);
    pinned(
        &out,
        "0de8ccaedd4b0085eec4b4bcc1e51dc6a4ec7ca2bb99e87f277fd4b4159e7aac",
        &[],
    );
}

#[test]
fn mem2x_of_two_sessions() {
    let l = Load::new("mem2x", &PAIR);
    pinned(
        &l.run("mem2x", &[]),
        "8c196fe5359e5061dedd9fa3c8c8163a92e9ddb54513f014e1136b474c5f0e35",
        &["budget 19456 median_candidate_ids 47548.0 median_pressure 2.4439 scored_lookups 5"],
    );
    pinned(
        &l.run("mem2x", &["--arms"]),
        "4432fdace9ddc4f92b3ea2c3fa6bd6fdd5e0c23fe1984a8fd0fffefe6557e6e0",
        &[],
    );
}

#[test]
fn the_graph_files_of_four_sessions() {
    let l = Load::new("ktrace", &SESSIONS);
    for (cmd, sha) in [
        (
            "ktrace",
            "86756503accda7ee65be642610cd9287f5c45d990911ff5847fc036fb22949b9",
        ),
        (
            "ktrace2",
            "03ea1fee1a9c16371c7c91affc66c0f5c315fdf3535f4688eabdca52309a4374",
        ),
    ] {
        let out = l.d.path(cmd);
        std::fs::create_dir_all(&out).unwrap();
        let said = l.run(cmd, &["--out", &out]);
        let mut names: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let files: String = names
            .iter()
            .map(|n| {
                format!(
                    "{} {n}\n",
                    hex(&std::fs::read(format!("{out}/{n}")).unwrap())
                )
            })
            .collect();
        pinned(&format!("{said}{files}"), sha, &[]);
    }
}

#[test]
fn mem2c_and_mem2p_of_two_sessions() {
    let l = Load::new("mem2c", &PAIR);
    let c = l.run("mem2c", &[]);
    pinned(
        &c,
        "2c708146c302d454830fb51ac9783bfbe2bf99daebb4965079c5fbd598a18571",
        &[],
    );
    pinned(
        &l.run("mem2c", &["--budget-ids", "ruled"]),
        "fd0b0693a4dabc8694f96d9978f9abe362583c48fd2e1d543617d21a77ec6b9c",
        &[],
    );
    let lookup = l.d.file("lookup.txt", &c);
    pinned(
        &l.run("mem2p", &["--recorded", &lookup]),
        "c20ac11e92871ef4c1fb0a8dcf9dcbd4d7d5db78deff7e3561e7fceb6375a5d5",
        &[],
    );
    // At the work budget the arms keep files: the same lookups against a
    // recorded line that agrees with them, with its two arms and its walk cost.
    let code = l.args[5].clone();
    let recorded = l.d.file(
        "recorded.txt",
        "session s20 held lookups 5 W=5/12 (x) MRU=4/12 (x) BM25=1/12 (x) POP=4/12 (x) \
         TH=3/12 (x) SP=6/12 (x)\ncost session s20 W 10.5 W_edge_ends 200.5\n",
    );
    let shell = [
        "--shell-root",
        "/app",
        "--pin-tree",
        &code,
        "--recorded",
        &recorded,
    ];
    pinned(
        &l.run("mem2p", &shell),
        "c1377d71fbf0a738d17a3c0453e93247722adb2416ca9b2ac8b58e3886142ca9",
        &[],
    );
}

#[test]
fn mem2d_of_two_sessions() {
    let l = Load::new("mem2d", &PAIR);
    let ruled = l.d.path("ruled.txt");
    pinned(
        &l.run("mem2d", &["--ruled-out", &ruled]),
        "cd66beac0b0f87059b74661d7ef9ce48c89eae9a5e49ac2c79dc90d77235e60b",
        &[],
    );
    pinned(
        &text_of(&ruled),
        "2ad2c3578e5b838104d37104d66f3122266a740bb00f0acf79c24eefc2235c32",
        &[],
    );
    // With a shell root the work budget, and with `--timing` how many lookups
    // each arm was timed on, on standard error.
    let o = Command::new(env!("CARGO_BIN_EXE_om-reuse"))
        .current_dir(repo())
        .arg("mem2d")
        .args(&l.args)
        .args(["--shell-root", "/app", "--pin-tree", &l.args[5], "--timing"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
    let (out, said) = (
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr),
    );
    assert!(out.contains("budget_used 32768\n"), "{out}");
    // All of it but the line that names the folders of this run.
    let kept: String = out
        .lines()
        .filter(|l| !l.starts_with("code_commit "))
        .map(|l| format!("{l}\n"))
        .collect();
    pinned(
        &kept,
        "d2c9ca0c4e75f1f056d5d8bd8968267e27ebc115eb26bf63e3128a8a638e7916",
        &[],
    );
    let timed: Vec<&str> = said.lines().filter(|l| l.starts_with("timing ")).collect();
    assert_eq!(
        timed.iter().filter(|l| l.starts_with("timing TH ")).count(),
        1,
        "{said}"
    );
    assert!(timed.iter().all(|l| !l.contains("lookups 0 ")), "{said}");
}

#[test]
fn helix0_of_four_sessions() {
    let l = Load::new("helix", &SESSIONS);
    let rows = l.d.path("rows.tsv");
    let out = l.run("helix0", &["--rows", &rows]);
    pinned(
        &out,
        "05ab866aa0b1dd7e7d66bf11f5b4ef775dcc6c48d05faef6ec53d677b9e9a87a",
        &[],
    );
    pinned(
        &text_of(&rows),
        "441d81627bdce27e6296417e58ad4c1ebc2e5deee578ae578e2e9e076a1df8e0",
        &[],
    );
}

/// With `--excluded`, a session the loader refuses is left out and said; a
/// quarter of the split is still allowed. Without it, and for a pinned tree
/// that is not the pin, the run stops.
#[test]
fn a_session_the_loader_refuses() {
    let l = Load::new("tolerant", &["s02", "s10", "s20"]);
    std::fs::create_dir_all(l.d.0.join("sessions/x/record")).unwrap();
    // A comment and an empty line of the split file name no session.
    let split = std::fs::read_to_string(&l.args[7]).unwrap() + "# x\n\nx held\n";
    std::fs::write(&l.args[7], split).unwrap();
    let none = l.d.file("excluded.txt", "");
    let out = l.run("helix0", &["--excluded", &none]);
    assert!(out.contains("left_out x loader "), "{out}");
    assert!(out.contains("left_out_total 1 of 4"), "{out}");

    let stops = |more: &[&str], why: &str| {
        let o = Command::new(env!("CARGO_BIN_EXE_om-reuse"))
            .current_dir(repo())
            .arg("helix0")
            .args(&l.args)
            .args(more)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && said.contains(why), "{said}");
    };
    stops(&[], "");
    let empty = l.d.path("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let pin = [
        "--excluded",
        &none,
        "--shell-root",
        "/app",
        "--pin-tree",
        &empty,
    ];
    stops(&pin, "pin-tree");
}

/// A relay record of one session, written here: each element of `turns` is
/// what one request adds to the history.
fn record(dir: &Path, turns: &[Vec<Value>]) {
    let record = dir.join("record");
    std::fs::create_dir_all(record.join("exchanges")).unwrap();
    let reply = json!({"choices": [{"message": {"role": "assistant"}}]}).to_string();
    let mut messages: Vec<Value> = Vec::new();
    let mut log = String::from("om-relay-v1\ttest\n");
    for (i, turn) in turns.iter().enumerate() {
        messages.extend(turn.iter().cloned());
        let seq = i + 1;
        let request = json!({ "messages": messages }).to_string();
        let ex = record.join("exchanges");
        std::fs::write(ex.join(format!("{seq:06}.request.json")), &request).unwrap();
        std::fs::write(ex.join(format!("{seq:06}.response.body")), &reply).unwrap();
        log.push_str(&format!(
            "seq={seq}\toutcome=status:200\trequest={}\tresponse={}\tchain=c{seq}\n",
            hex(request.as_bytes()),
            hex(reply.as_bytes())
        ));
    }
    std::fs::write(record.join("relay.log"), log).unwrap();
    std::fs::write(record.join("relay.head"), format!("c{}\n", turns.len())).unwrap();
}

/// One call of `tool` and its result.
fn call(id: &str, tool: &str, script: &str, result: &str) -> Vec<Value> {
    let args = json!({ "script": script }).to_string();
    vec![
        json!({"role": "assistant", "tool_calls": [
            {"id": id, "function": {"name": tool, "arguments": args}}]}),
        json!({"role": "tool", "tool_call_id": id, "content": result}),
    ]
}

/// A shell call is a read of the pinned files its script names, when it ran;
/// one that did not run reads nothing. The graph, the lookups and their acts
/// say so.
#[test]
fn shell_reads_of_sessions_written_here() {
    let l = Load::new("shell", &["s10"]);
    let repo = PathBuf::from(&l.args[5]);
    let files: Vec<String> = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(["ls-files", "crates/om-server/src"])
        .output()
        .map(|o| String::from_utf8(o.stdout).unwrap())
        .unwrap()
        .lines()
        .take(3)
        .map(str::to_string)
        .collect();
    let [a, b, c] = [&files[0], &files[1], &files[2]];
    let user = vec![json!({"role": "user", "content": "go"})];
    let ran = "exit_code=0\nran";
    let sessions = l.d.0.join("written");
    record(
        &sessions.join("one"),
        &[
            user.clone(),
            call(
                "1",
                "shell",
                &format!("cat /app/{a} /app/{b}; cargo test"),
                ran,
            ),
            call("2", "file_read", "", &format!("file {c}\nbody")),
            user.clone(),
        ],
    );
    record(
        &sessions.join("two"),
        &[
            user.clone(),
            call("1", "shell", &format!("git diff {c}"), ran),
            call(
                "2",
                "shell",
                &format!("cargo test; cat {b}"),
                "error: not run",
            ),
            call("3", "file_read", "", &format!("file {a}\nbody")),
            call("4", "shell", &format!("sed -i s/x/y/ {b}"), ran),
            user,
        ],
    );
    let split = l.d.file("written.txt", "one dev\ntwo held\n");
    let mut args: Vec<String> = l.args.clone();
    args[1] = sessions.to_str().unwrap().to_string();
    args[7] = split;
    args.extend(["--shell-root", "/app", "--pin-tree", &l.args[5]].map(str::to_string));
    let ask = |cmd: &str, more: &[&str]| {
        let mut all = vec![cmd];
        all.extend(args.iter().map(String::as_str));
        all.extend_from_slice(more);
        run(&all)
    };
    let graph = l.d.path("graph");
    std::fs::create_dir_all(&graph).unwrap();
    let said = ask("ktrace2", &["--out", &graph]);
    let rows = l.d.path("rows.tsv");
    let lookups = ask("helix0", &["--rows", &rows]);
    // The first line of the lookups names the folders of this run.
    let kept: String = lookups
        .lines()
        .filter(|x| !x.contains(l.d.0.to_str().unwrap()))
        .map(|x| format!("{x}\n"))
        .collect();
    let edges = text_of(&format!("{graph}/trace2-c1.edges"));
    pinned(
        &format!("{said}{edges}{kept}{}", text_of(&rows)),
        "7f1a89e32e05a146304f061fbcd884883ae639fc2375ee5ff3caf9d1b07a1757",
        &["nodes 5 edges 7 sessions 2 files 3 symbols 0"],
    );
}
