//! The page the edge serves to a person's browser (packet EDGE-7, ONE_MIND.md
//! §3.4.2.1): the files `scripts/checks/ares_app.py` made of `apps/ares`,
//! read once when the edge starts.
//!
//! A page is handed the token of whoever signs in to it, so whoever can
//! change its files has that token: they are this account's own files, closed
//! to every other account, each held to its digest in the page's `MANIFEST`,
//! and no run of a plan may reach them. What stands in the folder and not in
//! the manifest is not served.
//!
//! Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
//! source file is carried.

use std::path::Path;

use hyper::body::Bytes;
use om_ir::digest::unhex;

use crate::view::Digest;

/// The page itself, among its files.
pub const INDEX: &str = "index.html";
const MANIFEST: &str = "MANIFEST";
const FIRST_LINE: &str = "om-ares app v1";
/// The most files of a page, and the most bytes of one.
pub const MAX_FILES: usize = 32;
pub const MAX_FILE_BYTES: usize = 512 * 1024;
const MAX_MANIFEST_BYTES: usize = 8 * 1024;
/// The view types of this build, which a page is compiled against.
const VIEW: &[u8] = include_bytes!("../../../bindings/ares/view.ts");

/// What the browser holds the page to: files of this edge alone, no markup or
/// script made from a string, no form, no frame. `default-src` does not stand
/// in for the three before the last two.
pub const PAGE_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
     connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; \
     require-trusted-types-for 'script'; trusted-types 'none'";
/// The same for every answer that is no page.
pub const POLICY: &str = "default-src 'none'; frame-ancestors 'none'";

/// One file, as it was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    name: String,
    pub media: &'static str,
    pub bytes: Bytes,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct App {
    /// The manifest's own digest, which names every byte of the page.
    pub digest: Digest,
    files: Vec<File>,
}

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.app: {what} ({detail})")
}

/// What a browser is told a file is; none for a name no file of a page has.
fn media(name: &str) -> Option<&'static str> {
    let (stem, kind) = name.split_once('.')?;
    let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
    if stem.is_empty() || !stem.bytes().all(plain) {
        return None;
    }
    match kind {
        "html" => Some("text/html; charset=utf-8"),
        "js" => Some("text/javascript; charset=utf-8"),
        "css" => Some("text/css; charset=utf-8"),
        _ => None,
    }
}

fn digest(text: &str) -> Option<Digest> {
    unhex(text).map(Digest)
}

impl App {
    /// The page in `dir`.
    pub fn read(dir: &Path) -> Result<App, String> {
        om_private::own(dir)?;
        let manifest = om_private::read_own(&dir.join(MANIFEST), MAX_MANIFEST_BYTES)?;
        let bad = |line: &str| at("the manifest does not read", format!("line={line:?}"));
        let text = std::str::from_utf8(&manifest).map_err(|_| bad("not UTF-8"))?;
        let text = text.strip_suffix('\n').ok_or_else(|| bad("the last"))?;
        let mut lines = text.split('\n');
        let first = lines.next().unwrap_or_default();
        if first != FIRST_LINE {
            return Err(bad(first));
        }
        let line = lines.next().unwrap_or_default();
        let view = line.strip_prefix("view ").and_then(digest);
        let ours = Digest(crate::sha256(&[VIEW]));
        match view {
            None => return Err(bad(line)),
            Some(view) if view != ours => {
                return Err(at(
                    "the page was compiled against other view types than this edge's; make it \
                     again with scripts/checks/ares_app.py",
                    format!("page={view}, edge={ours}"),
                ))
            }
            Some(_) => {}
        }
        let mut files: Vec<File> = Vec::new();
        for line in lines {
            let of = line.strip_prefix("file ").and_then(|l| l.split_once(' '));
            let of = of.and_then(|(d, name)| Some((digest(d)?, name, media(name)?)));
            let (want, name, media) = of.ok_or_else(|| bad(line))?;
            if files.iter().any(|f| f.name == name) {
                return Err(bad(line));
            }
            if files.len() == MAX_FILES {
                return Err(at("too many files", format!("at most {MAX_FILES}")));
            }
            let bytes = om_private::read_own(&dir.join(name), MAX_FILE_BYTES)?;
            let got = Digest(crate::sha256(&[&bytes]));
            if got != want {
                return Err(at(
                    "a file of the page is not the one in its manifest",
                    format!("file={name}, manifest={want}, file's={got}"),
                ));
            }
            files.push(File {
                name: name.into(),
                media,
                bytes: bytes.into(),
            });
        }
        let app = App {
            digest: Digest(crate::sha256(&[&manifest])),
            files,
        };
        match app.file(INDEX) {
            Some(_) => Ok(app),
            None => Err(at("the page has no file of that name", INDEX)),
        }
    }

    pub fn file(&self, name: &str) -> Option<&File> {
        self.files.iter().find(|f| f.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    struct Dir(PathBuf);

    impl Dir {
        fn new(tag: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("om-ares-app-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }

        fn put(&self, name: &str, bytes: &[u8]) -> String {
            let file = self.0.join(name);
            std::fs::write(&file, bytes).unwrap();
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
            format!("file {} {name}\n", Digest(crate::sha256(&[bytes])))
        }

        /// What is said of the page with this manifest.
        fn says(&self, manifest: &str) -> String {
            self.put(MANIFEST, manifest.as_bytes());
            App::read(&self.0).unwrap_err()
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Word for word: one source more here is a hole in every page served.
    #[test]
    fn the_policy_of_the_page_lets_in_this_edge_and_nothing_made_of_a_string() {
        let said: Vec<_> = PAGE_POLICY.split(';').map(str::trim).collect();
        let want = [
            "default-src 'none'",
            "script-src 'self'",
            "style-src 'self'",
            "connect-src 'self'",
            "img-src data:",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
            "require-trusted-types-for 'script'",
            "trusted-types 'none'",
        ];
        assert_eq!(said, want);
    }

    #[test]
    fn a_page_is_read_as_its_manifest_names_it_and_not_otherwise() {
        let d = Dir::new("reads");
        let view = Digest(crate::sha256(&[VIEW]));
        let top = format!("{FIRST_LINE}\nview {view}\n");
        let index = d.put(INDEX, b"<!doctype html>");
        let main = d.put("main.js", b"export {};");
        d.put("notes.css", b"not in the manifest");
        let good = format!("{top}{index}{main}");
        d.put(MANIFEST, good.as_bytes());
        let app = App::read(&d.0).unwrap();
        assert_eq!(app.digest, Digest(crate::sha256(&[good.as_bytes()])));
        assert_eq!(app.file(INDEX).unwrap().media, "text/html; charset=utf-8");
        assert_eq!(&app.file("main.js").unwrap().bytes[..], b"export {};");
        for none in ["notes.css", MANIFEST, "", "../main.js", "main.js/"] {
            assert_eq!(app.file(none), None, "{none}");
        }

        let zero = Digest([0; 32]);
        for (manifest, words) in [
            (String::new(), "does not read"),
            (good.trim_end().into(), "does not read"),
            (good.replace("app v1", "app v2"), "does not read"),
            (format!("{FIRST_LINE}\n{index}"), "does not read"),
            (
                good.replace(&view.to_string(), &zero.to_string()),
                "other view types",
            ),
            (format!("{good}\n"), "does not read"),
            (format!("{good}{main}"), "does not read"),
            (format!("{top}{main}"), "no file of that name"),
            (format!("{good}file {zero} main.sh\n"), "does not read"),
            (format!("{good}file {zero} ../main.js\n"), "does not read"),
            (format!("{good}file {zero} real/main.js\n"), "does not read"),
            (format!("{good}file {zero} Main.js\n"), "does not read"),
            (
                format!("{good}file {zero} notes.css\n"),
                "not the one in its manifest",
            ),
            (format!("{good}file {zero} gone.css\n"), "gone.css"),
        ] {
            let said = d.says(&manifest);
            assert!(said.contains(words), "{manifest}: {said}");
        }
        let many: String = (0..=MAX_FILES)
            .map(|i| d.put(&format!("f{i}.js"), b"x"))
            .collect();
        assert!(d.says(&format!("{top}{many}")).contains("too many files"));

        // Changed, too long, open to others, or a link: none of it is served.
        d.put(MANIFEST, good.as_bytes());
        d.put("main.js", b"export {}; ");
        assert!(App::read(&d.0).unwrap_err().contains("not the one in its"));
        d.put("main.js", &vec![b' '; MAX_FILE_BYTES + 1]);
        assert!(App::read(&d.0).unwrap_err().contains("too long"));
        d.put("main.js", b"export {};");
        App::read(&d.0).unwrap();
        // The most bytes of one file: 524288.
        let most = d.put("most.js", &vec![b' '; 524_288]);
        d.put(MANIFEST, format!("{good}{most}").as_bytes());
        App::read(&d.0).unwrap();
        d.put(MANIFEST, good.as_bytes());
        // A link is its owner's to point somewhere else at the next start.
        let link = d.0.with_extension("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&d.0, &link).unwrap();
        let said = App::read(&link).unwrap_err();
        std::fs::remove_file(&link).unwrap();
        assert!(said.contains("is a link"), "{said}");
        let main = d.0.join("main.js");
        std::fs::set_permissions(&main, std::fs::Permissions::from_mode(0o644)).unwrap();
        App::read(&d.0).unwrap_err();
        std::fs::remove_file(&main).unwrap();
        d.put("real.js", b"export {};");
        std::os::unix::fs::symlink("real.js", &main).unwrap();
        App::read(&d.0).unwrap_err();
    }
}
