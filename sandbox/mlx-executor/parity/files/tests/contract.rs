//! The runner's side of PR-MLX-2's file contract, its decode loops and its
//! case file reader, on CONSTRUCTED inputs (no engine, no model; no figure
//! here is a result).
//!
//! Provenance: ours, written for review part 6 of
//! evidence/review/mlx-executor-R15.txt.

use sandbox_mlx_executor_parity_files::*;
use std::path::PathBuf;

const V: usize = 11;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("mlx2-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Constructed logits that depend on every id fed so far.
fn constructed(history: &[u32]) -> Answer {
    let h = history
        .iter()
        .fold(5u64, |h, &t| h.wrapping_mul(131).wrapping_add(t as u64 + 3));
    let row: Vec<f32> = (0..V as u64)
        .map(|id| ((h + id * 13) % 23) as f32)
        .collect();
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let t = row.iter().position(|&v| v == max).unwrap() as u32;
    (row, t)
}

fn case(name: &str, ids: &[u32]) -> Case {
    Case {
        name: name.into(),
        ids: ids.to_vec(),
    }
}

fn cases_text() -> String {
    cases_text_of(&CRITERIA[0])
}

fn cases_text_of(criterion: &Criterion) -> String {
    let mut t = format!(
        "{} cases\nsource_reference_sha256 00\nsource_ids_sha256 11\n",
        criterion.name
    );
    for (i, n) in criterion.cases.iter().enumerate() {
        t += &format!("case {n}\nids 2 {} {}\nend\n", i + 1, i + 2);
    }
    t
}

fn head<'a>(setting: &'a str, sha: &'a str, none: &'a [String]) -> Head<'a> {
    Head {
        criterion: &CRITERIA[0],
        label: "8bit",
        weights_digest: "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
        setting,
        commit: "0123456789abcdef0123456789abcdef01234567",
        cases_sha256: sha,
        vocab: V,
        arch: "applegpu_g13g",
        ignored_prefixes: none,
        moe_path: "decode-fast",
        page_tokens: 64,
    }
}

/// A full run, written the way mlx2.rs writes it.
fn full_run(dir: &Dir, setting: &str) -> (String, Vec<(String, Vec<u32>, String)>) {
    full_run_of(&CRITERIA[0], dir, setting)
}

fn full_run_of(
    which: &Criterion,
    dir: &Dir,
    setting: &str,
) -> (String, Vec<(String, Vec<u32>, String)>) {
    let (criterion, cases, sha) = read_cases(cases_text_of(which).as_bytes()).unwrap();
    assert_eq!(criterion, which);
    let prefixes = vec!["vision_tower.".to_string()];
    let mut h = head(setting, &sha, &prefixes);
    h.criterion = criterion;
    let mut run = Run::new(&dir.0, &h, false).unwrap();
    let mut seen = Vec::new();
    for c in &cases {
        let mut hist = Vec::new();
        let (rows, fed) = free_run(c, V, |t| {
            hist.extend_from_slice(t);
            Ok(constructed(&hist))
        })
        .unwrap();
        run.case(&c.name, &rows, &fed).unwrap();
        seen.push((c.name.clone(), fed, sha256_hex(&le_bytes(&rows))));
    }
    let find = |n: &str| cases.iter().find(|c| c.name == n).unwrap();
    let mut hist = [Vec::new(), Vec::new()];
    let both = joint_run(find(JOINT[0]), find(JOINT[1]), V, |t| {
        hist[0].extend_from_slice(t[0]);
        hist[1].extend_from_slice(t[1]);
        Ok([constructed(&hist[0]), constructed(&hist[1])])
    })
    .unwrap();
    for (n, (rows, _)) in JOINT.iter().zip(&both) {
        run.joint(n, rows).unwrap();
    }
    let (path, same) = run.finish().unwrap();
    assert_eq!(
        same,
        vec![("p1-64".into(), true), ("chat-b02".into(), true)]
    );
    (std::fs::read_to_string(path).unwrap(), seen)
}

#[test]
fn the_text_file_is_the_judges_contract_line_for_line() {
    let dir = Dir::new("text");
    let (text, seen) = full_run(&dir, "paged-decode");
    let sha = sha256_hex(cases_text().as_bytes());
    // Written out from the head of scripts/verify/pr_mlx2.py (FILES, "ours"),
    // then the four lines of ours the judge compares with nothing.
    let mut want = format!(
        "PR-MLX-2 ours\ncheckpoint_label 8bit\n\
         weights_digest 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93\n\
         setting paged-decode\ncommit 0123456789abcdef0123456789abcdef01234567\n\
         cases_sha256 {sha}\nvocab {V}\narch applegpu_g13g\nignored_prefixes vision_tower.\n\
         moe_path decode-fast\npage_tokens 64\n"
    );
    for (name, fed, rows_sha) in &seen {
        let ids: Vec<String> = fed.iter().map(u32::to_string).collect();
        want += &format!(
            "case {name}\nfed32 {}\nOURS_sha256 {rows_sha}\nend\n",
            ids.join(" ")
        );
    }
    for n in JOINT {
        let s = &seen.iter().find(|(m, _, _)| m == n).unwrap().2;
        want += &format!("joint {n} JOINT_sha256 {s}\n");
    }
    assert_eq!(text, want);
    for (name, _, rows_sha) in &seen {
        let raw = std::fs::read(dir.0.join(format!("8bit-{name}.OURS.f32"))).unwrap();
        assert_eq!(raw.len(), ROWS * V * 4);
        assert_eq!(&sha256_hex(&raw), rows_sha);
        // Little-endian float32, row 0 first.
        let first = f32::from_le_bytes(raw[..4].try_into().unwrap());
        assert_eq!(first.to_bits(), {
            let c = read_cases(cases_text().as_bytes()).unwrap().1;
            let ids = &c.iter().find(|c| &c.name == name).unwrap().ids;
            constructed(ids).0[0].to_bits()
        });
    }
}

#[test]
fn decode_is_free_running_each_step_feeds_the_token_chosen_at_the_step_before() {
    let c = case("one", &[4, 9, 2]);
    let mut fed_in: Vec<Vec<u32>> = Vec::new();
    let mut hist = Vec::new();
    let (rows, fed) = free_run(&c, V, |t| {
        fed_in.push(t.to_vec());
        hist.extend_from_slice(t);
        Ok(constructed(&hist))
    })
    .unwrap();
    assert_eq!(rows.len(), ROWS * V);
    assert_eq!(fed_in.len(), ROWS);
    assert_eq!(
        fed_in[0],
        vec![4, 9, 2],
        "row 0 is one step over the whole case"
    );
    for j in 0..FED {
        assert_eq!(
            fed_in[j + 1],
            vec![fed[j]],
            "step {} feeds the id chosen at row {j}",
            j + 1
        );
        let row = &rows[j * V..(j + 1) * V];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(
            row[fed[j] as usize], max,
            "the id fed after row {j} is its maximum"
        );
    }
}

#[test]
fn the_joint_run_is_the_criterions_two_cases_both_in_every_plan() {
    let a = case("p1-64", &[1, 2, 3, 4]);
    let b = case("chat-b02", &[7, 8]);
    let mut plans: Vec<[Vec<u32>; 2]> = Vec::new();
    let mut hist = [Vec::new(), Vec::new()];
    let both = joint_run(&a, &b, V, |t| {
        plans.push([t[0].to_vec(), t[1].to_vec()]);
        hist[0].extend_from_slice(t[0]);
        hist[1].extend_from_slice(t[1]);
        Ok([constructed(&hist[0]), constructed(&hist[1])])
    })
    .unwrap();
    assert_eq!(plans.len(), ROWS, "33 plans, each holding both sequences");
    assert_eq!(plans[0], [vec![1, 2, 3, 4], vec![7, 8]]);
    for j in 0..FED {
        assert_eq!(plans[j + 1], [vec![both[0].1[j]], vec![both[1].1[j]]]);
    }
    // Each alone gives the same rows: the joint loop itself adds nothing.
    for (i, c) in [&a, &b].into_iter().enumerate() {
        let mut h = Vec::new();
        let (rows, fed) = free_run(c, V, |t| {
            h.extend_from_slice(t);
            Ok(constructed(&h))
        })
        .unwrap();
        assert_eq!(rows, both[i].0);
        assert_eq!(fed, both[i].1);
    }
    // Any other pair, or the pair the other way round, is refused.
    let swapped = joint_run(&b, &a, V, |_| unreachable!());
    assert!(swapped.unwrap_err().contains("criterion's two cases"));
    let other = joint_run(&a, &case("one", &[1]), V, |_| unreachable!());
    assert!(other.is_err());
}

#[test]
fn a_token_that_is_not_the_rows_maximum_or_a_logit_not_finite_is_refused() {
    let mut row = vec![0.0f32; V];
    row[3] = 2.0;
    assert!(check_row(&row, 3, V, "t").is_ok());
    assert!(check_row(&row, 4, V, "t")
        .unwrap_err()
        .contains("does not attain"));
    assert!(check_row(&row, V as u32, V, "t").is_err());
    assert!(check_row(&row[..V - 1], 3, V, "t").is_err());
    row[5] = f32::NAN;
    assert!(check_row(&row, 3, V, "t")
        .unwrap_err()
        .contains("not finite"));
    // free_run passes the engine's refusal and a non-greedy token on as errors.
    let c = case("one", &[1]);
    assert!(free_run(&c, V, |_| Err("refused".into())).is_err());
    assert!(free_run(&c, V, |_| {
        let (r, t) = constructed(&[1]);
        Ok((r, (t + 1) % V as u32))
    })
    .is_err());
}

#[test]
fn the_writer_refuses_what_the_judge_would_and_writes_a_run_once() {
    let dir = Dir::new("refuse");
    let (_, _, sha) = read_cases(cases_text().as_bytes()).unwrap();
    let none: Vec<String> = Vec::new();
    for setting in ["gather", "", "paged-decode "] {
        assert!(
            Run::new(&dir.0, &head(setting, &sha, &none), false).is_err(),
            "{setting:?}"
        );
    }
    let mut bad = head("gather-sdpa", &sha, &none);
    bad.commit = "0123";
    assert!(Run::new(&dir.0, &bad, false).is_err());
    let mut bad = head("gather-sdpa", &sha, &none);
    bad.weights_digest = "none";
    assert!(
        Run::new(&dir.0, &bad, false).is_err(),
        "a run of ours states a real digest"
    );

    let mut run = Run::new(&dir.0, &head("gather-sdpa", &sha, &none), false).unwrap();
    let (rows, fed) = {
        let mut h = Vec::new();
        free_run(&case("chat-b04", &[3]), V, |t| {
            h.extend_from_slice(t);
            Ok(constructed(&h))
        })
        .unwrap()
    };
    assert!(run.case("chat-b04", &rows, &fed).is_err(), "out of order");
    assert!(
        run.case("chat-b02", &rows[..V * FED], &fed).is_err(),
        "32 rows"
    );
    assert!(
        run.case("chat-b02", &rows, &fed[..FED - 1]).is_err(),
        "31 ids"
    );
    let mut wrong = fed.clone();
    wrong[7] = (wrong[7] + 1) % V as u32;
    assert!(
        run.case("chat-b02", &rows, &wrong).is_err(),
        "a fed id not its row's maximum"
    );
    assert!(run.joint("p1-64", &rows).is_err(), "joint before the nine");
    run.case("chat-b02", &rows, &fed).unwrap();
    assert!(
        run.finish().is_err(),
        "a full run with one case writes no text file"
    );
    assert!(!dir.0.join("8bit-ours.txt").exists());

    drop(full_run(&dir, "gather-sdpa"));
    let again = Run::new(&dir.0, &head("gather-sdpa", &sha, &none), false);
    assert!(again.err().unwrap().contains("written once"));
    // A partial run goes to a name the judge does not read.
    let mut part = Run::new(&dir.0, &head("gather-sdpa", &sha, &none), true).unwrap();
    part.case("one", &rows, &fed).unwrap();
    assert!(part.joint("p1-64", &rows).is_err());
    let (path, _) = part.finish().unwrap();
    assert!(path.ends_with("8bit-ours.partial.txt"));
}

#[test]
fn the_case_file_reader_refuses_and_does_not_skip() {
    let good = cases_text();
    assert!(read_cases(good.as_bytes()).is_ok());
    let edits: [(&str, &str); 6] = [
        ("PR-MLX-2 cases", "PR-MLX-2 case"),
        (
            "case one\nids 2 6 7\nend\n",
            "case one\nids 2 6 7\nidz 1 1\nend\n",
        ),
        ("case one\nids 2 6 7\n", "case one\nids 2 6 7\nids 2 6 7\n"),
        ("ids 2 6 7", "ids 3 6 7"),
        ("ids 2 6 7", "ids 0"),
        ("case new-c", "case new-d"),
    ];
    for (old, new) in edits {
        assert_eq!(good.matches(old).count(), 1, "{old}");
        assert!(
            read_cases(good.replace(old, new).as_bytes()).is_err(),
            "{new}"
        );
    }
    let swapped = good
        .replace("case p1-64", "case X")
        .replace("case p1-256", "case p1-64")
        .replace("case X", "case p1-256");
    assert!(read_cases(swapped.as_bytes()).is_err());
}

/// PR-MLX-3 is the same contract over its thirteen cases, under its own name:
/// what it writes for the nine is what PR-MLX-2 writes, and a file that names
/// one criterion with the other's cases is refused.
#[test]
fn a_run_of_pr_mlx_3_holds_the_thirteen_cases_under_its_own_name() {
    let (two, three) = (&CRITERIA[0], &CRITERIA[1]);
    assert_eq!(three.cases[..9], *two.cases);
    let (a, b) = (Dir::new("two"), Dir::new("three"));
    let (text2, seen2) = full_run_of(two, &a, "gather-sdpa");
    let (text3, seen3) = full_run_of(three, &b, "gather-sdpa");
    assert!(text2.starts_with("PR-MLX-2 ours\n"));
    assert!(text3.starts_with("PR-MLX-3 ours\n"));
    assert_eq!(seen3[..9], seen2[..]);
    let names: Vec<&str> = text3
        .lines()
        .filter_map(|l| l.strip_prefix("case "))
        .collect();
    assert_eq!(names, three.cases);

    let wrong2 = cases_text_of(three).replace("PR-MLX-3 cases", "PR-MLX-2 cases");
    assert!(read_cases(wrong2.as_bytes()).is_err());
    let wrong3 = cases_text_of(two).replace("PR-MLX-2 cases", "PR-MLX-3 cases");
    assert!(read_cases(wrong3.as_bytes()).is_err());

    // A run that stops after the nine writes no text file.
    let c = Dir::new("short");
    let mut h = head("gather-sdpa", "00", &[]);
    h.criterion = three;
    let mut run = Run::new(&c.0, &h, false).unwrap();
    let (rows, fed) = free_run(&case("x", &[1]), V, |t| Ok(constructed(t))).unwrap();
    for n in two.cases {
        run.case(n, &rows, &fed).unwrap();
    }
    assert!(run.joint("p1-64", &rows).is_err());
    assert!(run.finish().is_err());
}

#[test]
fn a_development_file_may_hold_no_judged_case() {
    let judged = [case("held-a", &[5, 6, 7])];
    let file = |name: &str, ids: &str| {
        format!("PR-VERIFY-M-1 development cases\nsource here\ncase {name}\nids {ids}\nend\n")
    };
    let read = |t: &str| read_development(t.as_bytes(), &judged).map(|(c, _)| c.len());
    assert_eq!(read(&file("dev", "2 5 6")), Ok(1));
    for bad in [
        file("dev", "3 5 6 7"),
        file("held-a", "2 5 6"),
        file("dev", "3 5 6"),
        "PR-MLX-3 cases\ncase dev\nids 1 5\nend\n".to_string(),
        "PR-VERIFY-M-1 development cases\n".to_string(),
    ] {
        assert!(read(&bad).is_err(), "taken: {bad}");
    }
}

/// The ground's text file for `cases`, as `reference.py iex-g32` writes it.
fn ground(cases: &[Case], sha: &str) -> String {
    let mut t = format!("{GROUND}\nkind development\ncases_sha256 {sha}\nvocab {V}\n");
    for (i, c) in cases.iter().enumerate() {
        let ids: Vec<String> = (0..FED).map(|j| ((i + j) % V).to_string()).collect();
        t += &format!("case {}\nfed32 {}\nend\n", c.name, ids.join(" "));
    }
    t
}

#[test]
fn the_fed_ids_are_taken_only_for_the_same_cases() {
    let cases = [case("a", &[1, 2]), case("b", &[3])];
    let read = |t: &str| read_fed(t.as_bytes(), &cases, "c0");
    let good = ground(&cases, "c0");
    let fed = read(&good).unwrap();
    assert_eq!(fed.len(), 2);
    assert_eq!(fed[1][..3], [1, 2, 3]);
    let other = [case("b", &[3]), case("a", &[1, 2])];
    for (bad, says) in [
        (ground(&cases, "c1"), "another case file"),
        (
            good.replacen("cases_sha256 c0\n", "", 1),
            "another case file",
        ),
        (ground(&other, "c0"), "other cases"),
        (ground(&cases[..1], "c0"), "other cases"),
        (good.replacen("fed32 0 ", "fed32 ", 1), "31 fed ids"),
        (good.replacen("fed32 0 ", "fed32 x ", 1), "no number"),
        (good.replacen("fed32 0 ", "other 0 ", 1), "no fed ids"),
        (good.replacen(GROUND, "PR-IEX-1 arm", 1), "does not start"),
        // Certifier's additions (evidence/review/iex-1-step3-R15.txt, F4 and F7).
        (
            good.replacen(
                "end\n",
                "fed32 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9 9\nend\n",
                1,
            ),
            "twice",
        ),
        (
            good.replacen("vocab", "cases_sha256 c0\nvocab", 1),
            "names its cases twice",
        ),
    ] {
        let e = read(&bad).unwrap_err();
        assert!(e.contains(says), "{e}");
    }
}

#[test]
fn a_fed_run_feeds_the_given_ids_and_on_its_own_ids_is_the_free_run() {
    let c = case("a", &[1, 2, 3]);
    let engine = |log: &mut Vec<Vec<u32>>, t: &[u32]| {
        log.push(t.to_vec());
        Ok(constructed(&log.concat()))
    };
    let mut log = Vec::new();
    let (free, own) = free_run(&c, V, |t| engine(&mut log, t)).unwrap();
    let mut log = Vec::new();
    let (rows, chose) = fed_run(&c, &own, V, |t| engine(&mut log, t)).unwrap();
    assert_eq!(rows, free);
    assert_eq!(chose[..FED], own[..]);
    // Ids the engine would not have chosen are fed all the same.
    let given: Vec<u32> = own.iter().map(|t| (t + 1) % V as u32).collect();
    let mut log = Vec::new();
    let (other, _) = fed_run(&c, &given, V, |t| engine(&mut log, t)).unwrap();
    assert_eq!(log[0], c.ids);
    assert_eq!(log[1..].concat(), given);
    assert_eq!(other[..V], free[..V]);
    assert_ne!(other, free);
    let mut none = |_: &[u32]| -> Result<Answer, String> { panic!("no step may run") };
    assert!(fed_run(&c, &given[1..], V, &mut none).is_err());
    let mut outside = given.clone();
    outside[31] = V as u32;
    assert!(fed_run(&c, &outside, V, &mut none).is_err());
    // Every row is checked as it comes (certifier's addition, F6): a token
    // that does not attain its row's maximum, or a row that is not finite.
    let mut liar = |t: &[u32]| -> Result<Answer, String> {
        let (row, tok) = constructed(t);
        Ok((row, (tok + 1) % V as u32))
    };
    let e = fed_run(&c, &given, V, &mut liar).unwrap_err();
    assert!(e.contains("does not attain"), "{e}");
    let mut nan = |_: &[u32]| -> Result<Answer, String> { Ok((vec![f32::NAN; V], 0)) };
    let e = fed_run(&c, &given, V, &mut nan).unwrap_err();
    assert!(e.contains("not finite"), "{e}");
}
