//! The M1 verify cost table (PR-SPEC-S1, ONE_MIND.md §6; ledger R-042).
//!
//! Provenance: written in this repository, 2026-12-19, for the decision of
//! the frozen block PR-SPEC-S1: "With H4 holding and no VOID cell, the
//! thresholds enter `om-intel` as the M1 verify cost table for these two
//! checkpoints and contexts, with this block and the ledger row as their
//! evidence." H4 held and no cell was VOID.
//!
//! The table is not transcribed. It is read from the frozen reader's own
//! output (`evidence/m1/spec-s1/summary.txt`) and from the two records the
//! reader read (for each checkpoint's weights digest), compiled into the
//! crate and pinned by SHA-256: a changed file is refused by name, not read.
//!
//! What it answers: for a checkpoint (by weights digest), a context at the
//! start of the pass, a number of rows and an arm, the pass's time in single
//! steps, the step after it, the cost `c` = (pass + the step after it) / `t`
//! minus 1, and the accepted drafts above which the pass pays (`c` - 1).
//! Every value is in hundredths, as the reader printed it.
//!
//! What code it describes: the executor at the sitting's commit, before
//! `linear_rows` launched the row kernel 4 rows at a time (2026-12-19,
//! H-ROWS-SPILL) and before the kernel was rebuilt so a thread's state does
//! not grow with the rows (2026-12-21). Every cell is the old kernel's cost;
//! a re-sitting under a new block replaces them. No cell measures the rebuilt
//! kernel, so `linear_rows` reads none and launches every row at once.
//!
//! What it refuses: anything that was not sat. No interpolation between
//! contexts or row counts, no other checkpoint, no other machine. The
//! measured cells are the only answers; a context of 700 tokens is refused,
//! not rounded to 512, because the block measured 128, 512 and 1,024 only.
//!
//! What it is not: a cost model of the pass. The table measures the served
//! MLX executor at commit `659464b` with the row kernel of `rt_qmv_rows.h`
//! as it stood; at 8 and 16 rows that kernel is the suspected cause of the
//! pass's cost (§6, PR-SPEC-S1 result, DIAGNOSTIC), so a change of kernel
//! needs a new sitting before this table says anything about it.
//!
//! Reader: `om-server intel --model` prints the cells for the sat
//! architecture and weights. No decision reads them: the MLX executor refuses
//! drafts on the served path (`om-drive`, `drive.lane`), and the decision that would
//! read the table (SPEC-S3, the verify-width governor; the PR-SPEC-1 gain
//! equation) is not built. ONE_MIND §8.7 has the wiring row.

use sha2::{Digest, Sha256};
use std::fmt;
use std::sync::OnceLock;

const SUMMARY: &str = include_str!("../../../evidence/m1/spec-s1/summary.txt");
const RECORD_8BIT: &str = include_str!("../../../evidence/m1/spec-s1/8bit.txt");
const RECORD_4BIT: &str = include_str!("../../../evidence/m1/spec-s1/4bit.txt");

/// SHA-256 of the three files the table is read from, as committed with
/// ledger row R-042.
const PINS: [(&str, &str, &str); 3] = [
    (
        "evidence/m1/spec-s1/summary.txt",
        SUMMARY,
        "ba080d2d593eee1c24d2070f422f8dc7da8bc0e90c2461cef027d992ff5c452e",
    ),
    (
        "evidence/m1/spec-s1/8bit.txt",
        RECORD_8BIT,
        "6176b558baad2291e5a3bbdd6fc688d82c6777575f69e3908e9d840023df9f41",
    ),
    (
        "evidence/m1/spec-s1/4bit.txt",
        RECORD_4BIT,
        "6c5c60d63c8038d1b7916805ee7d044e98b9c0bd6aa693ee2831138338627da1",
    ),
];

/// The contexts, row counts and commit the block sat.
pub const CONTEXTS: [u32; 3] = [128, 512, 1024];
pub const ROWS: [u8; 4] = [2, 4, 8, 16];
pub const SITTING_COMMIT: &str = "659464b5e82eff8ce093e77efceeb4c4ff53179adc09f86d8e7ffbc027c4e38e";

/// The device architecture both records name (the sitting's M1).
pub const SITTING_ARCH: &str = "applegpu_g13g";
/// What the table does not say, for whoever shows it.
pub const STATED_LIMITS: [&str; 3] = [
    "the executor at the sitting's commit, before linear_rows launched the row kernel 4 rows at \
     a time (2026-12-19, H-ROWS-SPILL): the 8 and 16 row cells are the old launches' cost",
    "only the sat contexts, rows and arms are answered; nothing is interpolated",
    "it measures the served MLX executor with that row kernel, not a cost model of the pass; a \
     changed kernel needs a new sitting",
];

/// Which draft the pass was given (PR-SPEC-S1, "Cells").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftArm {
    /// The draft is the single steps' own next M - 1 ids: all accepted.
    Full,
    /// The first draft id changed: nothing accepted.
    FirstRejected,
    /// The id at index floor((M - 1) / 2) changed; sat for M of 4 or more.
    MiddleRejected,
}

impl fmt::Display for DraftArm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DraftArm::Full => "full",
            DraftArm::FirstRejected => "first rejected",
            DraftArm::MiddleRejected => "middle rejected",
        })
    }
}

/// One measured cell, every value in hundredths of a single step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyCost {
    /// The pass, in single steps of the same context.
    pub pass_centi: u32,
    /// The step after the pass, in single steps.
    pub next_centi: u32,
    /// `c`: (pass + the step after it) / `t` - 1.
    pub cost_centi: u32,
    /// The pass pays where more drafts than this are accepted (`c` - 1).
    pub pays_above_centi: u32,
}

/// Why a cell is not answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CostRefusal {
    /// The weights digest is not one of the two checkpoints the block sat.
    CheckpointNotSat {
        weights_digest: String,
    },
    /// The device is not of the architecture the block sat on, or its
    /// architecture was not reported.
    ArchNotSat {
        arch_id: Option<String>,
    },
    ContextNotSat {
        context_tokens: u32,
    },
    RowsNotSat {
        rows: u8,
    },
    /// The middle arm was sat for 4 rows or more only.
    ArmNotSat {
        rows: u8,
        arm: DraftArm,
    },
    /// A compiled-in evidence file is not the file ledger row R-042 rests
    /// on, or the reader's output does not have the shape it had.
    Evidence(String),
}

impl fmt::Display for CostRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CostRefusal::CheckpointNotSat { weights_digest } => write!(
                f,
                "intel.verify_cost: weights {weights_digest} were not sat under PR-SPEC-S1 (only \
                 Qwen3.5-0.8B 8-bit and 4-bit by their R-034 digests); no cost is assumed"
            ),
            CostRefusal::ArchNotSat { arch_id } => write!(
                f,
                "intel.verify_cost: architecture {}: PR-SPEC-S1 sat \
                 {SITTING_ARCH} only; no cost is assumed",
                arch_id.as_deref().unwrap_or("not reported")
            ),
            CostRefusal::ContextNotSat { context_tokens } => write!(
                f,
                "intel.verify_cost: context {context_tokens} was not sat under PR-SPEC-S1 (sat: \
                 128, 512, 1024); no cost is interpolated"
            ),
            CostRefusal::RowsNotSat { rows } => write!(
                f,
                "intel.verify_cost: a pass of {rows} rows was not sat under PR-SPEC-S1 (sat: 2, \
                 4, 8, 16); no cost is interpolated"
            ),
            CostRefusal::ArmNotSat { rows, arm } => write!(
                f,
                "intel.verify_cost: the {arm} arm was not sat at {rows} rows under PR-SPEC-S1 \
                 (the middle arm is sat for 4 rows or more)"
            ),
            CostRefusal::Evidence(why) => write!(f, "intel.verify_cost: evidence: {why}"),
        }
    }
}

impl std::error::Error for CostRefusal {}

#[derive(Debug)]
struct Cell {
    digest: String,
    context: u32,
    rows: u8,
    arm: DraftArm,
    cost: VerifyCost,
}

/// Reads hundredths from the reader's two-decimal print ("14.52", "0.62").
fn centi(word: &str) -> Result<u32, String> {
    let (whole, frac) = word
        .split_once('.')
        .ok_or_else(|| format!("{word:?} is not a number with two decimals"))?;
    if frac.len() != 2 || whole.is_empty() {
        return Err(format!("{word:?} is not a number with two decimals"));
    }
    let w: u32 = whole
        .parse()
        .map_err(|_| format!("{word:?} is not a number"))?;
    let f: u32 = frac
        .parse()
        .map_err(|_| format!("{word:?} is not a number"))?;
    Ok(w * 100 + f)
}

fn record_digest(record: &str, label: &str) -> Result<String, String> {
    let mut lines = record.lines();
    if lines.next() != Some("PR-SPEC-S1 run") {
        return Err(format!(
            "the {label} record does not start with \"PR-SPEC-S1 run\""
        ));
    }
    let mut digest = None;
    let mut commit = None;
    let mut arch = None;
    let mut found_label = None;
    for line in lines.take(8) {
        if let Some(v) = line.strip_prefix("weights_digest ") {
            digest = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("commit ") {
            commit = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("arch ") {
            arch = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("checkpoint_label ") {
            found_label = Some(v.to_string());
        }
    }
    if found_label.as_deref() != Some(label) {
        return Err(format!(
            "the {label} record names checkpoint {found_label:?}"
        ));
    }
    if commit.as_deref() != Some(SITTING_COMMIT) {
        return Err(format!("the {label} record names commit {commit:?}"));
    }
    if arch.as_deref() != Some(SITTING_ARCH) {
        return Err(format!("the {label} record names arch {arch:?}"));
    }
    match digest {
        Some(d) if d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit()) => Ok(d),
        other => Err(format!("the {label} record has weights digest {other:?}")),
    }
}

/// One cell line of the reader, e.g.
/// `P=128   M=8  full: pass 253.674 253.786 253.886 = 14.16 steps next 1.36 cost 14.52 pays above 13.52 accepted`.
fn cell_line(line: &str) -> Result<Option<(u32, u8, String, VerifyCost)>, String> {
    let w: Vec<&str> = line.split_whitespace().collect();
    if w.len() < 3 || !w[0].starts_with("P=") || !w[1].starts_with("M=") || !w[2].ends_with(':') {
        return Ok(None);
    }
    let bad = || format!("cell line {line:?} does not have the reader's shape");
    let context: u32 = w[0][2..].parse().map_err(|_| bad())?;
    let rows: u8 = w[1][2..].parse().map_err(|_| bad())?;
    let arm = w[2].trim_end_matches(':').to_string();
    let want = [
        (3, "pass"),
        (7, "="),
        (9, "steps"),
        (10, "next"),
        (12, "cost"),
        (14, "pays"),
        (15, "above"),
        (17, "accepted"),
    ];
    if w.len() != 18 || want.iter().any(|(i, s)| w[*i] != *s) {
        return Err(bad());
    }
    let cost = VerifyCost {
        pass_centi: centi(w[8])?,
        next_centi: centi(w[11])?,
        cost_centi: centi(w[13])?,
        pays_above_centi: centi(w[16])?,
    };
    Ok(Some((context, rows, arm, cost)))
}

fn parse() -> Result<Vec<Cell>, String> {
    check_pins(&PINS)?;
    parse_from(SUMMARY, RECORD_8BIT, RECORD_4BIT)
}

/// Each `(path, text, pin)`: the text's SHA-256 is the pin, or the first
/// that is not is refused by name.
fn check_pins(pins: &[(&str, &str, &str)]) -> Result<(), String> {
    for &(path, text, pin) in pins {
        let got: String = Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if got != pin {
            return Err(format!(
                "{path} has SHA-256 {got}, not {pin}: it is not the file ledger row R-042 rests on"
            ));
        }
    }
    Ok(())
}

/// The cells of a reader output and its two records; every cell of the
/// block once, and nothing else.
fn parse_from(summary: &str, record_8bit: &str, record_4bit: &str) -> Result<Vec<Cell>, String> {
    let digests = [
        ("8bit", record_digest(record_8bit, "8bit")?),
        ("4bit", record_digest(record_4bit, "4bit")?),
    ];
    let mut cells = Vec::new();
    let mut current: Option<&str> = None;
    for line in summary.lines() {
        if let Some(rest) = line.strip_prefix("checkpoint ") {
            let label = rest.split(':').next().unwrap_or("");
            current = Some(
                digests
                    .iter()
                    .find(|(l, _)| *l == label)
                    .map(|(_, d)| d.as_str())
                    .ok_or_else(|| format!("the summary names checkpoint {label:?}"))?,
            );
            continue;
        }
        let Some((context, rows, arm, cost)) = cell_line(line)? else {
            continue;
        };
        let digest = current.ok_or("a cell line comes before any checkpoint line")?;
        if !CONTEXTS.contains(&context) || !ROWS.contains(&rows) {
            return Err(format!(
                "cell P={context} M={rows} is not a cell of the block"
            ));
        }
        let arm = match arm.as_str() {
            "full" => DraftArm::Full,
            "0" => DraftArm::FirstRejected,
            m if rows >= 4 && m.parse::<u8>().ok() == Some((rows - 1) / 2) => {
                DraftArm::MiddleRejected
            }
            other => {
                return Err(format!(
                    "arm {other:?} at M={rows} is not an arm of the block"
                ))
            }
        };
        if cells.iter().any(|c: &Cell| {
            c.digest == digest && c.context == context && c.rows == rows && c.arm == arm
        }) {
            return Err(format!("cell {context} {rows} {arm} is given twice"));
        }
        cells.push(Cell {
            digest: digest.to_string(),
            context,
            rows,
            arm,
            cost,
        });
    }
    // 33 cells a checkpoint (PR-SPEC-S1, "Cells").
    if cells.len() != 66 {
        return Err(format!("the summary has {} cells, not 66", cells.len()));
    }
    Ok(cells)
}

fn table() -> Result<&'static [Cell], CostRefusal> {
    static TABLE: OnceLock<Result<Vec<Cell>, String>> = OnceLock::new();
    match TABLE.get_or_init(parse) {
        Ok(cells) => Ok(cells),
        Err(why) => Err(CostRefusal::Evidence(why.clone())),
    }
}

/// Whether the table is about a device of this architecture.
pub fn check_arch(arch_id: Option<&str>) -> Result<(), CostRefusal> {
    if arch_id == Some(SITTING_ARCH) {
        return Ok(());
    }
    Err(CostRefusal::ArchNotSat {
        arch_id: arch_id.map(str::to_string),
    })
}

/// The measured cost of one verify pass on the M1, or the reason it was not
/// measured. `weights_digest` is the lowercase hex SHA-256 R-034 records.
pub fn m1_verify_cost(
    weights_digest: &str,
    context_tokens: u32,
    rows: u8,
    arm: DraftArm,
) -> Result<VerifyCost, CostRefusal> {
    let cells = table()?;
    if !cells.iter().any(|c| c.digest == weights_digest) {
        return Err(CostRefusal::CheckpointNotSat {
            weights_digest: weights_digest.to_string(),
        });
    }
    if !CONTEXTS.contains(&context_tokens) {
        return Err(CostRefusal::ContextNotSat { context_tokens });
    }
    if !ROWS.contains(&rows) {
        return Err(CostRefusal::RowsNotSat { rows });
    }
    cells
        .iter()
        .find(|c| {
            c.digest == weights_digest
                && c.context == context_tokens
                && c.rows == rows
                && c.arm == arm
        })
        .map(|c| c.cost)
        .ok_or(CostRefusal::ArmNotSat { rows, arm })
}

#[cfg(test)]
mod tests {
    use super::*;

    const D8: &str = "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93";
    const D4: &str = "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469";

    #[test]
    fn the_table_reads_the_pinned_evidence_and_has_every_cell_of_the_block() {
        let cells = table().unwrap();
        assert_eq!(cells.len(), 66);
        for d in [D8, D4] {
            for p in CONTEXTS {
                for m in ROWS {
                    assert!(m1_verify_cost(d, p, m, DraftArm::Full).is_ok());
                    assert!(m1_verify_cost(d, p, m, DraftArm::FirstRejected).is_ok());
                    assert_eq!(
                        m1_verify_cost(d, p, m, DraftArm::MiddleRejected).is_ok(),
                        m >= 4
                    );
                }
            }
        }
    }

    #[test]
    fn cells_carry_the_values_the_reader_printed() {
        // summary.txt: "P=128   M=8  full: pass ... = 14.16 steps next 1.36 cost 14.52 pays above 13.52"
        assert_eq!(
            m1_verify_cost(D8, 128, 8, DraftArm::Full).unwrap(),
            VerifyCost {
                pass_centi: 1416,
                next_centi: 136,
                cost_centi: 1452,
                pays_above_centi: 1352
            }
        );
        // "P=1024  M=2     0: pass ... = 1.57 steps next 1.40 cost 1.97 pays above 0.97"
        assert_eq!(
            m1_verify_cost(D4, 1024, 2, DraftArm::FirstRejected).unwrap(),
            VerifyCost {
                pass_centi: 157,
                next_centi: 140,
                cost_centi: 197,
                pays_above_centi: 97
            }
        );
        // "P=512   M=16    7: pass ... = 28.02 steps next 1.36 cost 28.38 pays above 27.38"
        assert_eq!(
            m1_verify_cost(D8, 512, 16, DraftArm::MiddleRejected)
                .unwrap()
                .pays_above_centi,
            2738
        );
    }

    #[test]
    fn what_was_not_sat_is_refused_by_name() {
        let e = m1_verify_cost(D8, 700, 4, DraftArm::Full).unwrap_err();
        assert_eq!(
            e,
            CostRefusal::ContextNotSat {
                context_tokens: 700
            }
        );
        assert!(e.to_string().contains("no cost is interpolated"));
        assert_eq!(
            m1_verify_cost(D8, 128, 3, DraftArm::Full).unwrap_err(),
            CostRefusal::RowsNotSat { rows: 3 }
        );
        assert_eq!(
            m1_verify_cost(D8, 128, 2, DraftArm::MiddleRejected).unwrap_err(),
            CostRefusal::ArmNotSat {
                rows: 2,
                arm: DraftArm::MiddleRejected
            }
        );
        let other = "00".repeat(32);
        assert_eq!(
            m1_verify_cost(&other, 128, 2, DraftArm::Full).unwrap_err(),
            CostRefusal::CheckpointNotSat {
                weights_digest: other.clone()
            }
        );
    }

    #[test]
    fn a_reader_line_of_another_shape_is_refused() {
        assert!(cell_line("P=128   M=8  full: pass 1 2 3 = 14.16 steps next 1.36 cost 14.52 pays above 13.52 accepted").unwrap().is_some());
        assert!(
            cell_line("P=128   M=8  full: pass 1 2 3 = 14.16 steps next 1.36 cost 14.52 pays")
                .is_err()
        );
        assert!(cell_line("P=128   M=8  full: pass 1 2 3 = 14.1 steps next 1.36 cost 14.52 pays above 13.52 accepted").is_err());
        assert!(cell_line("P=128   M=8  full: pass 1 2 3 = 14.16 steps nxt 1.36 cost 14.52 pays above 13.52 accepted").is_err());
        assert_eq!(cell_line("H1 MISSED (0 of 12 cells): ...").unwrap(), None);
        assert_eq!(centi("0.62"), Ok(62));
        assert!(centi("-0.62").is_err());
        assert!(centi(".62").is_err());
    }

    /// The pinned summary with one edit, read against the pinned records.
    fn planted(from: &str, to: &str) -> Result<Vec<Cell>, String> {
        assert!(SUMMARY.contains(from), "{from}");
        parse_from(&SUMMARY.replacen(from, to, 1), RECORD_8BIT, RECORD_4BIT)
    }

    #[test]
    fn a_summary_that_is_not_the_blocks_grid_is_refused() {
        assert_eq!(
            parse_from(SUMMARY, RECORD_8BIT, RECORD_4BIT).unwrap().len(),
            66
        );
        // The middle arm at another index than floor((M - 1) / 2).
        let e = planted("P=128   M=8     3:", "P=128   M=8     4:").unwrap_err();
        assert!(e.contains("not an arm of the block"), "{e}");
        // The middle arm at 2 rows.
        let e = planted("P=128   M=2     0:", "P=128   M=2     1:").unwrap_err();
        assert!(e.contains("not an arm of the block"), "{e}");
        // A cell given twice, in place of another.
        let e = planted("P=128   M=4     1:", "P=128   M=4     0:").unwrap_err();
        assert!(e.contains("given twice"), "{e}");
        // A cell the block did not sit.
        let e = planted("P=128   M=16 full:", "P=256   M=16 full:").unwrap_err();
        assert!(e.contains("not a cell of the block"), "{e}");
        // A cell missing.
        let first = SUMMARY.lines().find(|l| l.contains("M=2  full:")).unwrap();
        let fewer = SUMMARY.replacen(&format!("{first}\n"), "", 1);
        let e = parse_from(&fewer, RECORD_8BIT, RECORD_4BIT).unwrap_err();
        assert!(e.contains("65 cells"), "{e}");
        // A record of another commit or checkpoint.
        let other = RECORD_8BIT.replacen(SITTING_COMMIT, &"0".repeat(64), 1);
        assert!(parse_from(SUMMARY, &other, RECORD_4BIT)
            .unwrap_err()
            .contains("names commit"));
        assert!(parse_from(SUMMARY, RECORD_4BIT, RECORD_4BIT)
            .unwrap_err()
            .contains("names checkpoint"));
    }

    #[test]
    fn only_the_architecture_the_sitting_recorded_is_answered() {
        assert_eq!(check_arch(Some("applegpu_g13g")), Ok(()));
        for other in [Some("applegpu_g13s"), None] {
            let e = check_arch(other).unwrap_err();
            assert_eq!(
                e,
                CostRefusal::ArchNotSat {
                    arch_id: other.map(str::to_string)
                }
            );
            assert!(e.to_string().contains("applegpu_g13g"), "{e}");
        }
        // A record whose device reported another architecture is not the
        // table's.
        let other = RECORD_4BIT.replacen("arch applegpu_g13g", "arch applegpu_g14g", 1);
        assert!(parse_from(SUMMARY, RECORD_8BIT, &other)
            .unwrap_err()
            .contains("names arch"));
    }

    /// The pins hold for the committed files, and a file that is not the
    /// pinned one is refused by name (the table is then never read).
    #[test]
    fn a_file_that_is_not_the_pinned_one_is_refused() {
        assert_eq!(check_pins(&PINS), Ok(()));
        let (path, text, pin) = PINS[1];
        let changed = format!("{text} ");
        let err = check_pins(&[PINS[0], (path, &changed, pin)]).unwrap_err();
        assert!(
            err.starts_with("evidence/m1/spec-s1/8bit.txt has SHA-256 ")
                && err.ends_with(&format!(
                    ", not {pin}: it is not the file ledger row R-042 rests on"
                )),
            "{err}"
        );
    }

    #[test]
    fn the_two_checkpoints_are_the_r034_digests() {
        // The sitting script's own digest list (scripts/bench/spec_s1.sh) for 8bit and 4bit.
        let script = include_str!("../../../scripts/bench/spec_s1.sh");
        assert!(script.contains(D8) && script.contains(D4));
        assert!(m1_verify_cost(D8, 128, 2, DraftArm::Full).is_ok());
        assert!(m1_verify_cost(D4, 128, 2, DraftArm::Full).is_ok());
    }
}
