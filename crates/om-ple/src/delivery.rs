//! Structural inspection and task-local rollback for generated archives.
//! Provenance: written in this repository for om-ple, 2026-12-30.

use crate::deliverables::quoted;
use crate::plan::Desk;
use crate::session::Session;
use om_harness::sha256;
use std::collections::BTreeMap;
use std::sync::Mutex;

pub(crate) const CHECK: &str = include_str!("py/deliverable.py");
const LIMIT: usize = 32 << 20;
#[derive(Default)]
pub struct Copies(Mutex<BTreeMap<String, Vec<u8>>>);

/// Only explicit inventories, scoped to the named output. Avoid treating
/// examples, descriptive text or names of input files as required members.
pub(crate) fn required<'a>(task: &'a str, path: &str) -> Vec<&'a str> {
    let mut names = Vec::new();
    inventory(task, |name, member| {
        if (name == path || (!name.starts_with('/') && path.ends_with(&format!("/{name}"))))
            && !names.contains(&member)
        {
            names.push(member);
        }
    });
    names
}

/// Keep the heading but remove explicitly nested members from the list of
/// top-level outputs. A separate relative file can still be requested.
pub(crate) fn inventory<'a>(task: &'a str, mut take: impl FnMut(&'a str, &'a str)) -> String {
    let mut listing = None;
    let mut text = String::new();
    for raw in task.lines() {
        let line = raw.trim();
        if let Some((heading, rest)) = line.split_once('`') {
            if let Some((name, tail)) = rest.split_once('`') {
                if (name.ends_with('/') || name.to_ascii_lowercase().ends_with(".zip"))
                    && (heading.trim().eq_ignore_ascii_case("required members of")
                        || tail.trim().eq_ignore_ascii_case("holding:"))
                {
                    listing = Some(name);
                    text.push_str(raw);
                    text.push('\n');
                    continue;
                }
                if let Some(owner) = listing {
                    if matches!(heading.trim(), "-" | "*") && tail.trim().is_empty() {
                        take(owner, name);
                        continue;
                    }
                }
            }
        }
        if !line.is_empty() {
            listing = None;
        }
        text.push_str(raw);
        text.push('\n');
    }
    text
}

enum Verdict {
    Good(String),
    Bad(String, String),
    Unknown(String),
}

fn inspect(desk: &Desk, s: &Session, path: &str, logical: &str) -> Verdict {
    let mut command = format!(
        "python3 -I -S -c {} inspect {}",
        quoted(CHECK),
        quoted(path)
    );
    for member in required(&desk.task.instruction, logical) {
        command.push(' ');
        command.push_str(&quoted(member));
    }
    let run = match s.exec(&command, 30) {
        Ok(r) if r.exit_code == 0 && !r.timed_out && !r.truncated => r,
        _ => return Verdict::Unknown("inspection unavailable or exceeded its limits".into()),
    };
    match run.output.trim() {
        "missing" => Verdict::Bad("missing file".into(), "missing".into()),
        v if v.starts_with("broken ") => {
            let (digest, reason) = v[7..].split_once(' ').unwrap_or(("-", v));
            Verdict::Bad(reason.into(), digest.into())
        }
        v if v.starts_with("ok ") => Verdict::Good(v[3..].into()),
        v => Verdict::Unknown(v.chars().take(300).collect()),
    }
}

fn save(desk: &Desk, s: &Session, path: &str, digest: &str) {
    let mut copies = desk.copies.0.lock().unwrap_or_else(|e| e.into_inner());
    if copies
        .get(path)
        .is_some_and(|b| sha256(b).to_string() == digest)
    {
        return;
    }
    copies.remove(path);
    let Ok(f) = s.read_whole(path) else {
        s.log(&format!("om-ple: checkpoint unavailable for {path}"));
        return;
    };
    if f.truncated || sha256(&f.bytes).to_string() != digest {
        return;
    }
    let held: usize = copies
        .iter()
        .filter(|(p, _)| *p != path)
        .map(|(_, b)| b.len())
        .sum();
    if held + f.bytes.len() <= LIMIT {
        copies.insert(path.into(), f.bytes);
        s.log(&format!("om-ple: archive checkpoint {digest} {path}"));
    } else {
        s.log(&format!(
            "om-ple: checkpoint skipped for {path}, storage limit"
        ));
    }
}

/// Do not overwrite an intact replacement or a file we could not inspect.
/// Stage alongside the output and check the complete transfer before rename.
fn restore(s: &Session, path: &str, bytes: &[u8], observed: &str) -> Result<(), String> {
    let q = quoted(path);
    let tmp = s
        .exec(&format!("mktemp -- {q}.ple.XXXXXXXX"), 5)
        .map_err(|e| e.to_string())?;
    let name = tmp.output.trim_end();
    if tmp.exit_code != 0
        || !name
            .strip_prefix(&format!("{path}.ple."))
            .is_some_and(|suffix| {
                suffix.len() == 8 && suffix.bytes().all(|c| c.is_ascii_alphanumeric())
            })
    {
        return Err("could not stage archive".into());
    }
    let temp = quoted(name);
    let unchanged = if observed == "missing" {
        format!("test ! -e {q}")
    } else {
        format!(
            "test -f {q} && test \"$(sha256sum < {q} | cut -d' ' -f1)\" = {}",
            quoted(observed)
        )
    };
    let commit = format!("test ! -L {temp} && test \"$(sha256sum < {temp} | cut -d' ' -f1)\" = {} && chmod 0644 -- {temp} && test ! -L {q} && {unchanged} && mv -fT -- {temp} {q}", sha256(bytes));
    let result = s.write_file(name, bytes).and_then(|()| s.exec(&commit, 10));
    if result.is_ok_and(|r| r.exit_code == 0 && !r.timed_out) {
        return Ok(());
    }
    let _ = s.exec(&format!("rm -f -- {temp}"), 5);
    Err("staged transfer or digest check failed".into())
}

fn supported(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    path.ends_with('/')
        || [".py", ".zip", ".step", ".stp", ".stl"]
            .iter()
            .any(|ext| lower.ends_with(ext))
}

pub fn package(desk: &Desk, packet: &crate::packet::Packet) -> Vec<String> {
    packet
        .owns
        .iter()
        .filter(|p| supported(p))
        .filter_map(
            |path| match inspect(desk, &desk.session, &packet.place(path), path) {
                Verdict::Good(_) => None,
                Verdict::Bad(reason, _) | Verdict::Unknown(reason) => {
                    Some(format!("{path}: {reason}"))
                }
            },
        )
        .collect()
}

pub fn review(
    desk: &Desk,
    s: &Session,
    paths: &[String],
    recover: bool,
) -> (Vec<String>, Vec<String>) {
    let mut bad = Vec::new();
    let mut unknown = Vec::new();
    for path in paths {
        let lower = path.to_ascii_lowercase();
        let archive = lower.ends_with(".zip");
        if !supported(path) {
            continue;
        }
        match inspect(desk, s, path, path) {
            Verdict::Good(hash) => {
                if archive && desk.deliverables.contains(path) {
                    save(desk, s, path, &hash);
                }
            }
            Verdict::Unknown(reason) => unknown.push(format!("{path}: {reason}")),
            Verdict::Bad(mut reason, observed) => {
                if recover && archive {
                    let copies = desk.copies.0.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(bytes) = copies.get(path) {
                        match restore(s, path, bytes, &observed) {
                            Ok(()) => {
                                reason.push_str(
                                    "; restored prior archive, recheck contents and signatures",
                                );
                                s.log(&format!("om-ple: {path}: {reason}"));
                            }
                            Err(e) => reason.push_str(&format!("; recovery failed: {e}")),
                        }
                    }
                }
                bad.push(format!("{path}: {reason}"));
            }
        }
    }
    (bad, unknown)
}

impl Copies {
    pub fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{deliverables, plan, stand};
    use std::time::Duration;

    #[test]
    fn engineer_replay_corrupts_a_zip_after_preflight() {
        let mut lab = stand::desk("Use issued basis.csv over preliminary 14 m. Use density 1000, g 9.81, margin 15%, choices 2.2, 3, 4, 5.5 kW. Write `design.zip`.\n\nRequired members of `design.zip`:\n- `result.json`\n- `basis.csv`");
        lab.file(
            "basis.csv",
            b"revision,flow_L_s,head_m,efficiency\nC,18,16,0.80\n",
        );
        let named = deliverables::named(&lab.desk.task.instruction, &lab.app());
        assert_eq!(named, vec![format!("{}/design.zip", lab.app())]);
        lab.change().deliverables = named;
        let actions: Vec<(&'static str, serde_json::Value)> =
            serde_json::from_str(include_str!("../tests/pump_recovery.json")).unwrap();
        let requests = stand::model(&mut lab, move |n, _| {
            if n > 9 {
                return ("finish", stand::FINISH.into());
            }
            let (name, args) = &actions[n.min(actions.len() - 1)];
            (*name, args.to_string())
        });
        let end = plan::run_agent(&lab.desk, None, Duration::from_secs(120), None).unwrap();
        assert!(end.finished, "{}", end.how);
        let calls = requests.lock().unwrap();
        assert!(
            calls.iter().any(|b| b.contains("restored prior archive")),
            "{}",
            calls.last().unwrap()
        );
        let code = r#"import zipfile,json,pathlib
with zipfile.ZipFile("design.zip") as z:
    assert not z.testzip()
    assert z.read("basis.csv")==pathlib.Path("basis.csv").read_bytes()
    d=json.loads(z.read("result.json"))
    assert d["revision"]=="C" and d["motor_kW"]==5.5 and d["minimum_kW"]==4.06134"#;
        let got = lab
            .desk
            .session
            .exec(&format!("python3 -I -c {}", quoted(code)), 10)
            .unwrap();
        assert_eq!(got.exit_code, 0, "{}", got.output);
        assert_eq!(lab.desk.session.reported(), 110 * calls.len() as u64);
    }

    #[test]
    fn directory_checks_required_members_and_nested_contents() {
        let lab = stand::desk("Required members of `out/`:\n- `summary.json`");
        let folder = format!("{}/out/", lab.app());
        let check = || inspect(&lab.desk, &lab.desk.session, &folder, &folder);
        lab.file("out/readme.txt", b"note");
        assert!(matches!(check(),Verdict::Bad(s, _) if s.contains("summary.json")));
        lab.file("out/summary.json", b"{");
        assert!(matches!(check(), Verdict::Bad(..)));
        lab.file("out/summary.json", b"{}");
        assert!(matches!(check(), Verdict::Good(_)));
        lab.file("out/partial.zip", b"PK\x05\x06");
        assert!(matches!(check(), Verdict::Bad(..)));
    }

    #[test]
    fn a_newer_replacement_survives_a_stale_recovery() {
        let lab = stand::desk("Write `design.zip`.");
        let path = lab.file("design.zip", b"newer");
        let session = &lab.desk.session;
        for observed in ["missing", &sha256(b"broken").to_string()] {
            assert!(restore(session, &path, b"previous", observed).is_err());
            assert_eq!(session.read_whole(&path).unwrap().bytes, b"newer");
        }
    }

    /// Offline opt-in. Only the repository fixture runs, on a scripted localhost model.
    #[test]
    #[ignore = "requires local CadQuery and a new OM_PLE_REHEARSAL directory"]
    fn cad_delivery_rehearsal() {
        let out = std::path::PathBuf::from(std::env::var_os("OM_PLE_REHEARSAL").unwrap());
        std::fs::create_dir(&out).unwrap();
        let mut lab = stand::desk("Write `design.zip`. Use pump_plate.py to generate and verify the mounting plate.\nRequired members of `design.zip`:\n- `plate.step`\n- `plate.stl`\n- `plate.svg`\n- `result.json`\n- `pump_plate.py`");
        lab.file("pump_plate.py", include_bytes!("../tests/pump_plate.py"));
        let paths = deliverables::named(&lab.desk.task.instruction, &lab.app());
        let paths = deliverables::missing(&lab.desk.session, &paths).unwrap();
        assert_eq!(paths, vec![format!("{}/design.zip", lab.app())]);
        lab.change().deliverables = paths;
        lab.change().settings.adaptive = true;
        lab.change().settings.verified_reset = true;
        lab.change().settings.subagents = 3;
        lab.change().records = out.clone();
        lab.change().board = crate::board::Board::new(out.join("board.jsonl"));
        let calls = stand::model(&mut lab, |n, _| {
            match n {
            0 => ("bash", r#"{"command":"python3 -I -B pump_plate.py","timeout_sec":120}"#.into()),
            1 | 4 => ("preflight","{}".into()),
            2 => {
                let command = r#"python3 -I - <<'PY'
import zipfile
with zipfile.ZipFile('design.zip') as z:
    files = {n:z.read(n) for n in z.namelist()}
files['plate.stl'] = files['plate.stl'][:-50]
with zipfile.ZipFile('design.zip','w') as z:
    for n,b in files.items():
        z.writestr(n,b)
PY"#;
                ("bash",serde_json::json!({"command":command}).to_string())
            }
            5 => ("calc", serde_json::json!({"action":"run","book":"plate.jsonl","lines":[
                {"given":"width","value":"320","unit":"mm","source":"pump_plate.py stock width"},
                {"given":"pitch","value":"270","unit":"mm","source":"pump_plate.py outer pitch"},
                {"given":"bore","value":"18","unit":"mm","source":"pump_plate.py outer diameter"},
                {"line":"edge","formula":"(width-pitch-bore)/2","unit":"mm"},
                {"given":"side","value":"160","unit":"mm","source":"STEP reimport result.json side_x_mm"},
                {"given":"rim","value":"144","unit":"mm","source":"STEP reimport result.json rim_x_mm"},
                {"recheck":"edge","formula":"side-rim"}
            ]}).to_string()),
            _ => ("finish",r#"{"summary":"Synthetic mounting plate in design.zip. Verify nine holes and the recovered mesh before use."}"#.into())
        }
        });
        let end = plan::run_agent(&lab.desk, None, Duration::from_secs(240), None).unwrap();
        assert!(end.finished);
        let calls = calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .any(|r| r.contains("invalid STL facet count")
                    && r.contains("restored prior archive"))
        );
        crate::receipts::close(&lab.desk, &lab.desk.session, &Ok(end.summary)).unwrap();
        assert!(!lab.desk.brigade());
        let handed = out.join("handed");
        std::fs::create_dir(&handed).unwrap();
        std::fs::copy(lab.app() + "/design.zip", handed.join("design.zip")).unwrap();
        let replay = crate::receipts::replay(&out, Some(&handed)).unwrap();
        assert!(out.join("receipts/Computation_Workbook.xlsx").is_file());
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join("receipts/receipt.json")).unwrap())
                .unwrap();
        assert_eq!(receipt["rules_waived"], serde_json::json!([]));
        assert_eq!(receipt["workbook"]["without_a_second_route"], 0);
        assert!(replay
            .iter()
            .any(|line| line.contains("as it was handed in")));
        std::fs::write(out.join("replay.txt"), replay.join("\n")).unwrap();
        std::fs::write(out.join("simulation.json"),serde_json::json!({
            "scripted":true,"requests":calls.len(),"synthetic_tokens":lab.desk.session.reported(),
            "recovered_truncated_stl":true
        }).to_string()).unwrap();
    }
}
