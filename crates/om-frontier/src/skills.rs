//! Skills: text pinned by digest (C105 a).
//!
//! Provenance: written in this repository for packet PH-3 against rule C105
//! of `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (PLE-Harness
//! `frontier/skills.py` @ `8dc2ff0b39`, read, not carried). A skill is a
//! folder holding `SKILL.md`; its body is the text after a leading front
//! matter block (`---` line, anything, `---` line), cut at
//! [`SKILL_BODY_LIMIT`] bytes on a character boundary. Ruled differently from
//! the Python: the folders are the ones the caller names, in order (no home
//! folder is searched behind the caller's back), and a skill is pinned by the
//! SHA-256 of its body when a goal opens; a load after that refuses a body
//! that changed. Names are 1 to 64 bytes of `[A-Za-z0-9._-]`.

use crate::codec::{refuse, sha};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::{Path, PathBuf};

/// The most body bytes a skill gives (C105: 14,000 characters in the Python).
pub const SKILL_BODY_LIMIT: usize = 14_000;

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

/// The body of a `SKILL.md`: front matter removed, cut at the limit.
pub fn body_of(text: &str) -> String {
    let rest = if let Some(after) = text.strip_prefix("---\n") {
        match after.find("\n---\n") {
            Some(end) => &after[end + 5..],
            None => text,
        }
    } else {
        text
    };
    let mut cut = rest.len().min(SKILL_BODY_LIMIT);
    while !rest.is_char_boundary(cut) {
        cut -= 1;
    }
    rest[..cut].trim().to_string()
}

/// The skills a run may load, each pinned by its body's digest.
#[derive(Clone, Debug, Default)]
pub struct SkillSet {
    folders: Vec<PathBuf>,
    pinned: Vec<(Vec<u8>, Digest32)>,
}

impl SkillSet {
    /// Look for skills in `folders`, first match wins.
    pub fn new(folders: Vec<PathBuf>) -> SkillSet {
        SkillSet {
            folders,
            pinned: Vec::new(),
        }
    }

    fn find(&self, name: &str) -> Option<PathBuf> {
        self.folders
            .iter()
            .map(|f| f.join(name).join("SKILL.md"))
            .find(|p| p.is_file())
    }

    fn read(&self, name: &str) -> Result<String, OmError> {
        if !valid_name(name) {
            return Err(refuse(
                "a skill name is not 1..=64 bytes of [A-Za-z0-9._-]",
                name,
            ));
        }
        let p = self
            .find(name)
            .ok_or_else(|| refuse("skill not found in the named folders", name))?;
        let t = std::fs::read_to_string(&p)
            .map_err(|e| refuse("cannot read a skill", format!("{}: {e}", p.display())))?;
        Ok(body_of(&t))
    }

    /// Pin `name` at the digest of its body now. Pinning twice is a refusal.
    pub fn pin(&mut self, name: &str) -> Result<Digest32, OmError> {
        if self.pinned.iter().any(|(n, _)| n == name.as_bytes()) {
            return Err(refuse("a skill is pinned twice", name));
        }
        let d = sha(self.read(name)?.as_bytes());
        self.pinned.push((name.as_bytes().to_vec(), d));
        Ok(d)
    }

    /// Pin a skill at a digest recorded earlier (a resumed goal).
    pub fn pin_at(&mut self, name: &[u8], digest: Digest32) {
        self.pinned.push((name.to_vec(), digest));
    }

    pub fn pinned(&self) -> &[(Vec<u8>, Digest32)] {
        &self.pinned
    }

    /// The body of a pinned skill. Refuses a skill not pinned, and one whose
    /// body no longer has the pinned digest.
    pub fn load(&self, name: &str) -> Result<String, OmError> {
        let want = self
            .pinned
            .iter()
            .find(|(n, _)| n == name.as_bytes())
            .map(|(_, d)| *d)
            .ok_or_else(|| refuse("a skill was not pinned when the goal opened", name))?;
        let body = self.read(name)?;
        if sha(body.as_bytes()) != want {
            return Err(refuse("a pinned skill changed since the goal opened", name));
        }
        Ok(body)
    }

    /// Names of every skill in the folders, sorted, without duplicates.
    pub fn names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for f in &self.folders {
            if let Ok(rd) = std::fs::read_dir(f) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if valid_name(&n) && Path::new(&e.path()).join("SKILL.md").is_file() {
                        out.push(n);
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_plain_and_a_body_is_cut_on_a_character() {
        for good in ["a", "A-b_c.9", &"a".repeat(64)] {
            assert!(valid_name(good), "{good}");
        }
        for bad in ["", "a b", "a/b", "é", &"a".repeat(65)] {
            assert!(!valid_name(bad), "{bad}");
        }
        assert_eq!(body_of("---\na: b\n---\n body \n"), "body");
        assert_eq!(body_of("---\nopen"), "---\nopen");
        assert_eq!(body_of("x\n---\n"), "x\n---");
        // The limit falls inside the last character, which goes whole.
        let long = format!("{}é!", "a".repeat(SKILL_BODY_LIMIT - 1));
        assert_eq!(body_of(&long), "a".repeat(SKILL_BODY_LIMIT - 1));
    }

    #[test]
    fn the_names_are_of_folders_that_hold_a_skill_each_once() {
        let d = std::env::temp_dir().join(format!("om-frontier-names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for (folder, file) in [
            ("x/b", "SKILL.md"),
            ("x/a", "SKILL.md"),
            ("y/a", "SKILL.md"),
            ("x/a b", "SKILL.md"),
            ("x/none", "other"),
        ] {
            std::fs::create_dir_all(d.join(folder)).unwrap();
            std::fs::write(d.join(folder).join(file), "").unwrap();
        }
        let mut skills = SkillSet::new(vec![d.join("x"), d.join("y")]);
        assert_eq!(skills.names(), ["a", "b"]);
        let digest = skills.pin("a").unwrap();
        assert_eq!(skills.pinned(), [(b"a".to_vec(), digest)]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
