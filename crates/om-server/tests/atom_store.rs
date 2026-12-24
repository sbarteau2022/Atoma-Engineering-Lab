//! A recall store from the mind's text atoms (packets CIRC-2 and CIRC-3):
//! an export directory as `om-loop mind export` writes it, read through the
//! tests' small tokenizer (every byte a piece) into a store that names each
//! stream by its atom.
//!
//! Provenance: written in this repository (2026-12-24, packet CIRC).

mod common;
use om_server::atom_store::{build, read_export};
use om_torus::recall_store::{Chain, Rule, Verdict, CARD_PARAMS};
use sha2::{Digest, Sha256};

fn hex(b: &[u8]) -> String {
    om_ir::digest::hex(b)
}

/// Writes an export of `texts`, each atom named by the SHA-256 of its text
/// (as a stand-in id: the export does not care what names the atom).
fn export(tag: &str, texts: &[&str]) -> (common::Dir, Vec<[u8; 32]>) {
    let dir = common::Dir::new(tag);
    let mut manifest = String::new();
    let mut ids = Vec::new();
    for t in texts {
        let sha: [u8; 32] = Sha256::digest(t.as_bytes()).into();
        let id: [u8; 32] = Sha256::digest([b"atom ".as_slice(), t.as_bytes()].concat()).into();
        std::fs::write(dir.file(&format!("{}.txt", hex(&id))), t).unwrap();
        manifest.push_str(&format!(
            "atom {} run {} receipt {} payload {} {}\n",
            hex(&id),
            hex(&[1; 32]),
            hex(&[2; 32]),
            hex(&sha),
            t.len()
        ));
        ids.push(id);
    }
    std::fs::write(dir.file("atoms.txt"), manifest).unwrap();
    (dir, ids)
}

#[test]
fn the_atoms_of_an_export_become_a_store_that_names_each_draft_by_its_atom() {
    let (dir, ids) = export("atoms-ok", &["fn alpha(x) { x }", "use beta::gamma;"]);
    let (atoms, manifest) = read_export(&dir.0).unwrap();
    assert_eq!(atoms.len(), 2);
    assert_eq!(
        manifest,
        hex(&Sha256::digest(
            std::fs::read(dir.file("atoms.txt")).unwrap()
        ))
    );
    let edge = common::text_edge();
    let store = build(CARD_PARAMS, &atoms, &edge).unwrap();
    assert_eq!(store.streams(), 2);
    assert_eq!(store.names(), Some(ids.as_slice()));
    // Every byte is a piece in this tokenizer: the stream is the text.
    let second: Vec<u32> = store.stream_tokens(1).to_vec();
    assert_eq!(
        second,
        edge.program().ingress(b"use beta::gamma;").unwrap().ids
    );
    // A context from the second atom recalls from it and names it.
    let ctx: Vec<u32> = second[..6].to_vec();
    let v = store.read(&ctx, Rule::Recent, None);
    let Verdict::Recall { from, .. } = &v else {
        panic!("no recall: {v:?}");
    };
    assert_eq!(store.name_of(*from), Some(ids[1]));
    let mut c = Chain::default();
    c.record(&store, Rule::Recent, &ctx, &v);
}

#[test]
fn an_export_that_does_not_match_its_manifest_is_refused_by_name() {
    let (dir, ids) = export("atoms-bad", &["fn alpha(x) { x }"]);
    let file = dir.file(&format!("{}.txt", hex(&ids[0])));
    std::fs::write(&file, "fn alpha(x) { y }").unwrap();
    let e = read_export(&dir.0).unwrap_err();
    assert!(e.contains("its bytes are not the atom's"), "{e}");
    std::fs::remove_file(&file).unwrap();
    assert!(read_export(&dir.0).is_err());
    std::fs::write(dir.file("atoms.txt"), "atom zz\n").unwrap();
    assert!(read_export(&dir.0).unwrap_err().contains("not `atom ID"));
    // An empty export builds no store.
    std::fs::write(dir.file("atoms.txt"), "").unwrap();
    let (atoms, _) = read_export(&dir.0).unwrap();
    let e = build(CARD_PARAMS, &atoms, &common::text_edge()).unwrap_err();
    assert!(e.contains("holds no atom"), "{e}");
}
