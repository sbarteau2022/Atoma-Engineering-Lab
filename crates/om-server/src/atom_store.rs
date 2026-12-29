//! A recall store from the mind's text atoms (packets CIRC-2 and CIRC-3).
//!
//! Provenance: written in this repository (2026-12-24, packet CIRC). No
//! source file is carried.
//!
//! `om-loop mind export` writes a directory: `atoms.txt`, one line
//! `atom ID run HEX receipt HEX payload SHA LEN` per atom in id order, and
//! each atom's text in `ID.txt`. [`read_export`] reads it and checks every
//! file against its line; [`build`] reads each atom's text through the
//! served tokenizer into a stream of its own and builds a store that names
//! each stream by its atom ([`om_torus::recall_store::Store::build_named`]), so a
//! recalled draft's receipt names the atom it came from.

use crate::TextEdge;
use om_torus::recall_store::{Params, Pieces, Store};
use sha2::{Digest, Sha256};
use std::path::Path;

/// One exported atom: its id and its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedAtom {
    pub id: [u8; 32],
    pub text: Vec<u8>,
}

/// Reads an export directory. Returns the atoms in the manifest's order and
/// the manifest's SHA-256 (lowercase hex). Refuses, by name, a line that is
/// not the manifest's shape, a file that is missing, and a file whose bytes
/// are not the line's digest and length.
pub fn read_export(dir: &Path) -> Result<(Vec<ExportedAtom>, String), String> {
    let manifest_path = dir.join("atoms.txt");
    let manifest = read_regular(&manifest_path, MAX_RECORD_BYTES)
        .map_err(|e| format!("--atoms {}: {e}", manifest_path.display()))?;
    let text = std::str::from_utf8(&manifest)
        .map_err(|e| format!("--atoms {}: {e}", manifest_path.display()))?;
    let mut atoms = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let w: Vec<&str> = line.split(' ').collect();
        let ["atom", id, "run", _, "receipt", _, "payload", sha, len] = w.as_slice() else {
            return Err(format!(
                "--atoms {} line {}: not `atom ID run HEX receipt HEX payload SHA LEN`",
                manifest_path.display(),
                n + 1
            ));
        };
        let name = om_ir::digest::unhex::<32>(id)
            .filter(|_| id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
            .ok_or_else(|| {
                format!(
                    "--atoms line {}: the atom id {id:?} is not 64 lowercase hex digits",
                    n + 1
                )
            })?;
        let file = dir.join(format!("{id}.txt"));
        let bytes = read_regular(&file, MAX_RECORD_BYTES)
            .map_err(|e| format!("--atoms {}: {e}", file.display()))?;
        let got = om_ir::digest::hex(&Sha256::digest(&bytes));
        if got != *sha || bytes.len().to_string() != *len {
            return Err(format!(
                "--atoms {}: its bytes are not the atom's (sha256 {got}, {} bytes; the manifest says {sha}, {len})",
                file.display(),
                bytes.len()
            ));
        }
        atoms.push(ExportedAtom {
            id: name,
            text: bytes,
        });
    }
    Ok((atoms, om_ir::digest::hex(&Sha256::digest(&manifest))))
}

/// Builds the named store of an export's atoms through `edge`'s tokenizer:
/// one stream per atom in the export's order, named by the atom id, with
/// the tokenizer's byte table. Refuses an export with no atom and an atom
/// whose text has no tokens.
pub fn build(params: Params, atoms: &[ExportedAtom], edge: &TextEdge) -> Result<Store, String> {
    if atoms.is_empty() {
        return Err("--atoms: the export holds no atom; a store is not built empty".to_string());
    }
    let program = edge.program();
    let mut streams = Vec::with_capacity(atoms.len());
    let mut names = Vec::with_capacity(atoms.len());
    for a in atoms {
        let id = om_ir::digest::hex(&a.id);
        let ids = program
            .ingress(&a.text)
            .map_err(|e| format!("--atoms atom {id}: {e}"))?
            .ids;
        if ids.is_empty() {
            return Err(format!("--atoms atom {id}: its text has no tokens"));
        }
        streams.push(ids);
        names.push(a.id);
    }
    let pieces = Pieces::from_fn(program.id_count(), |id| program.bytes_of(id))
        .map_err(|e| e.to_string())?;
    Store::build_named(params, &streams, pieces, names).map_err(|e| e.to_string())
}

use crate::record_file::{read_regular, MAX_RECORD_BYTES};
use om_drive::recall_source::RecallSource;
use om_torus::recall_store::Rule;

/// Packet CIRC-5: which stream (atom) each recalled draft the regulator
/// admitted in a closed server run came from
/// ([`om_drive::recall_source::recall_sources`]). The run directory is read
/// against its own manifest. `replies` holds the tokens each request
/// generated, in the order the run's input log submitted the requests; the
/// run's receipts then check them, so a reply given to the wrong request is
/// refused, never attributed. The caller holds the store the run served: a
/// store whose reads are not the run's drafts is refused by name.
pub fn sources(
    run_dir: &Path,
    store: &Store,
    rule: Rule,
    replies: &[Vec<u32>],
) -> Result<Vec<RecallSource>, String> {
    use om_drive::run::{FILE_INPUTS, FILE_MANIFEST, FILE_REGULATOR};
    // A run's logs may honestly be large: only the kind of file is judged.
    let read = |f: &str| {
        read_regular(&run_dir.join(f), u64::MAX)
            .map_err(|e| format!("{e} (file={})", run_dir.join(f).display()))
    };
    let manifest =
        om_drive::RunManifest::decode(&read(FILE_MANIFEST)?).map_err(|e| e.to_string())?;
    let reg = om_regulator::RegulatorLog::decode_verified(
        &read(FILE_REGULATOR)?,
        manifest.heads.regulator,
    )
    .map_err(|e| format!("{FILE_REGULATOR}: {e}"))?;
    let inputs =
        om_sched::log::InputLog::decode_verified(&read(FILE_INPUTS)?, manifest.heads.input)
            .map_err(|e| format!("{FILE_INPUTS}: {e}"))?;
    let ids: Vec<u64> = inputs
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            om_sched::record::InputEvent::Submit(q)
            | om_sched::record::InputEvent::SubmitTyped { request: q, .. } => Some(q.id),
            _ => None,
        })
        .collect();
    if ids.len() != replies.len() {
        return Err(format!(
            "{FILE_INPUTS}: the run submitted {} requests and {} replies were given",
            ids.len(),
            replies.len()
        ));
    }
    let outputs = ids.into_iter().zip(replies.iter().cloned()).collect();
    om_drive::recall_source::recall_sources(&reg, &inputs, store, rule, &outputs)
        .map_err(|e| e.to_string())
}
