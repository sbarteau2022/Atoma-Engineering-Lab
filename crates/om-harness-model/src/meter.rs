//! What a run records beside its chain so its report can say what it cost
//! (packet ENERGY-1, ONE_MIND.md §8.4.83): the machine's energy counters
//! (`energy.log`, crate `om-energy`) and the name of the model it asked
//! (`model.name`).
//!
//! # `model.name`
//!
//! A price list names a model by the name a provider bills it under. The
//! chain names the model only by the port's identity, a digest of the
//! endpoint, the name, the window and the lane, which no price list can
//! hold. So `om-loop` writes the name it was given beside the chain:
//!
//! ```text
//! om-model-name v1
//! identity <64 hex digits: the port's identity, which the chain's open entry holds>
//! name <the model name given with --model>
//! ```
//!
//! The report holds the identity to the run's own: a file from another run,
//! or one edited to another identity, is refused. That the name is the one
//! the identity was made from rests on `om-loop`'s word, as the times log's
//! readings do; the name is never sent anywhere.
//!
//! Provenance: written in this repository (2026-12-28). No source file is
//! carried.

use om_ir::digest::Digest32;
use std::path::Path;

/// The file's name in a run folder.
pub const FILE_MODEL_NAME: &str = "model.name";
const FIRST_LINE: &str = "om-model-name v1";
/// The longest model name kept.
pub const MAX_NAME: usize = 256;

/// Writes `model.name` in `dir`, which must not hold one.
pub fn write_model_name(dir: &Path, identity: Digest32, name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_NAME || name.chars().any(char::is_control) {
        return Err(format!(
            "model.name: the model's name is empty, longer than {MAX_NAME} bytes or holds a control character"
        ));
    }
    let text = format!("{FIRST_LINE}\nidentity {identity}\nname {name}\n");
    om_private::write_new_own(&dir.join(FILE_MODEL_NAME), text.as_bytes())
        .map_err(|e| format!("model.name cannot be written in {} ({e})", dir.display()))
}

/// Reads `model.name` of `dir`: the identity it states and the name, or
/// `None` when the run has none (a run made before ENERGY-1).
pub fn read_model_name(dir: &Path) -> Result<Option<(Digest32, String)>, String> {
    let path = dir.join(FILE_MODEL_NAME);
    let text = match crate::tree::read_record(&path) {
        Ok(b) => String::from_utf8(b).map_err(|_| format!("{} is not UTF-8", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{} cannot be read ({e})", path.display())),
    };
    let bad = |why: &str| format!("{} is not a model name file: {why}", path.display());
    let mut lines = text.split('\n');
    if lines.next() != Some(FIRST_LINE) {
        return Err(bad("the first line is not \"om-model-name v1\""));
    }
    let hex = lines
        .next()
        .and_then(|l| l.strip_prefix("identity "))
        .ok_or_else(|| bad("no identity line"))?;
    let identity = om_ir::digest::unhex::<32>(hex)
        .map(Digest32)
        .ok_or_else(|| bad("the identity is not 64 hex digits"))?;
    let name = lines
        .next()
        .and_then(|l| l.strip_prefix("name "))
        .ok_or_else(|| bad("no name line"))?;
    if name.is_empty() || name.len() > MAX_NAME || name.chars().any(char::is_control) {
        return Err(bad(
            "the name is empty, too long or holds a control character",
        ));
    }
    if lines.next() != Some("") || lines.next().is_some() {
        return Err(bad("bytes after the name line"));
    }
    Ok(Some((identity, name.to_string())))
}

/// Starts the energy log beside a run whose plan has digest `plan`.
pub fn start_energy(dir: &Path, plan: Digest32) -> Result<om_energy::Recorder, String> {
    om_energy::Recorder::start(dir, plan, om_energy::Probe::machine(), om_energy::PERIOD)
        .map_err(|e| e.to_string())
}

/// The line `run.txt` holds for the energy log: its head, or why it is not
/// whole.
pub fn energy_line(stopped: Option<Result<Digest32, om_ir::OmError>>) -> String {
    match stopped {
        None => String::new(),
        Some(Ok(head)) => format!("energy_head: {head}\n"),
        Some(Err(e)) => format!("energy: not whole: {e}\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_written_once_and_read_back_whole() {
        let d = std::env::temp_dir().join(format!("om-meter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(read_model_name(&d), Ok(None));
        write_model_name(&d, Digest32([9; 32]), "gemini-2.5-flash").unwrap();
        assert_eq!(
            read_model_name(&d),
            Ok(Some((Digest32([9; 32]), "gemini-2.5-flash".into())))
        );
        assert!(write_model_name(&d, Digest32([9; 32]), "again").is_err());
        assert!(write_model_name(&d.join("x"), Digest32([9; 32]), "a\nb").is_err());
        std::fs::write(
            d.join(FILE_MODEL_NAME),
            "om-model-name v1\nidentity 00\nname x\n",
        )
        .unwrap();
        assert!(read_model_name(&d).is_err());
    }
}
