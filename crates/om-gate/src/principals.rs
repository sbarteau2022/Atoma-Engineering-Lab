//! The principals file: who has a token, read at the start, and the one
//! place a line of it is made.
//!
//! Provenance: written in this repository (2026-12-24, packet GATE). No
//! source file is carried.
//!
//! ```text
//! om-principals v1
//! operator ci-runner 551f0afb(and 56 more)
//! viewer wall-screen 0c1d9e77(and 56 more)
//! ```
//!
//! The first line is [`FILE_HEADER`]; every other is a role, a name and the
//! 64 hex digits of a [`CredentialDigest`], one space between, ended by a
//! newline. The file holds no token. A line is never repeated in a refusal:
//! it may be a token somebody pasted.

use crate::gate::plain_name;
use crate::policy::{
    is_name, printable, CredentialDigest, Principal, Role, MAX_NAME_BYTES, MAX_PRINCIPALS,
    MAX_TOKEN_BYTES, MIN_TOKEN_BYTES,
};
use crate::wire::refused;
use om_ir::digest::{hex, unhex, Digest32};
use om_ir::OmError;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const FILE_HEADER: &str = "om-principals v1";
const NAME_RULE: &str = "1 to 32 of a-z 0-9 . _ -, the first a letter or a digit";
/// The longest file that can be right: every line at its longest.
pub const MAX_FILE_BYTES: usize =
    FILE_HEADER.len() + 1 + MAX_PRINCIPALS * ("operator".len() + 1 + MAX_NAME_BYTES + 1 + 64 + 1);

/// The principals of one edge: at least one, no name twice, no credential
/// twice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Principals(Vec<Principal>);

impl Principals {
    /// Reads `file`, which must be this account's own and closed to every
    /// other ([`om_private::read_own`]).
    pub fn read(file: &Path) -> Result<Principals, OmError> {
        let bytes = om_private::read_own(file, MAX_FILE_BYTES).map_err(refused)?;
        Principals::parse(&bytes).map_err(|why| refused(format_args!("{}: {why}", file.display())))
    }

    /// The principals `bytes` lists, or the rule they break and the line.
    pub fn parse(bytes: &[u8]) -> Result<Principals, String> {
        let all = lines(bytes)?;
        if all.is_empty() {
            return Err("it names nobody".into());
        }
        Ok(Principals(all))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Principal> {
        self.0.iter()
    }
}

/// The lines after the first, held to every rule but that there is one.
fn lines(bytes: &[u8]) -> Result<Vec<Principal>, String> {
    let Some(rest) = bytes.strip_suffix(b"\n") else {
        return Err("its last line has no newline: the file is cut short or is not one".into());
    };
    let mut lines = rest.split(|b| *b == b'\n');
    if lines.next() != Some(FILE_HEADER.as_bytes()) {
        return Err(format!("its first line is not `{FILE_HEADER}`"));
    }
    let mut all: Vec<Principal> = Vec::new();
    for (i, line) in lines.enumerate() {
        let at = i + 2;
        let Some(p) = line_of(line) else {
            return Err(format!(
                "line {at} is not `role name digest` (viewer, operator or owner; {NAME_RULE}; 64 \
                 lower-case hex digits; one space between; the line is not printed)"
            ));
        };
        admit(&mut all, p).map_err(|why| format!("line {at}: {why}"))?;
    }
    Ok(all)
}

fn line_of(line: &[u8]) -> Option<Principal> {
    let text = std::str::from_utf8(line).ok()?;
    let mut words = text.split(' ');
    let (role, name, digest) = (words.next()?, words.next()?, words.next()?);
    if words.next().is_some() {
        return None;
    }
    let credential = CredentialDigest(Digest32(unhex(digest)?));
    Principal::new(Role::from_word(role)?, name, credential)
}

/// Whether one more principal called `name` may stand beside `all`.
fn room(all: &[Principal], name: &str) -> Result<(), &'static str> {
    if all.iter().any(|q| q.name() == name) {
        return Err("another line has this name");
    }
    if all.len() >= MAX_PRINCIPALS {
        return Err("more than 256 principals");
    }
    Ok(())
}

/// Adds `p` to `all` if it may stand beside them.
fn admit(all: &mut Vec<Principal>, p: Principal) -> Result<(), &'static str> {
    room(all, p.name())?;
    if all.iter().any(|q| q.credential() == p.credential()) {
        return Err("another line has this credential; a token is one principal's");
    }
    all.push(p);
    Ok(())
}

/// Where the token of a new line is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenAt {
    /// Nowhere yet: one is drawn and written to this new file.
    New(PathBuf),
    /// In this file, which is this account's own.
    Stands(PathBuf),
}

/// Adds one principal to `file`, which is made if nothing stands there.
///
/// `FILE.new` is made first and is the lock: a second call at the same time
/// stops there, and so does one after a call that was ended half way. Then
/// the file is read and the line held to it, the token written, the whole new
/// file written into `FILE.new`, and that put at the name in one step. A
/// refusal removes what the call made. A crash leaves the old file or the new
/// one; it can also leave `FILE.new`, and a token that no line names.
///
/// The answer is how many principals the file names now. A failure to sync the
/// folder after that step is refused too, although the line then stands.
pub fn issue(file: &Path, role: Role, name: &str, token: &TokenAt) -> Result<usize, OmError> {
    let file = &plain_name(file);
    let mut made = Vec::new();
    let added = add(file, role, name, token, &mut made);
    let mut why = match added {
        Ok(count) => {
            // The line stands from here on, whatever this says.
            let drawn = match token {
                TokenAt::New(_) => "; the token drawn for it is in the file given for that",
                TokenAt::Stands(_) => "",
            };
            return sync_folder(file).map(|()| count).map_err(|e| {
                refused(format_args!(
                    "{}: the line is added, but its folder was not synced: {e}{drawn}",
                    file.display()
                ))
            });
        }
        Err(e) => e.to_string(),
    };
    for (at, called) in made {
        if std::fs::remove_file(at).is_err() {
            why += &format!("; {called} could not be removed again: remove it");
        }
    }
    Err(OmError::Refused(why))
}

/// The steps of [`issue`] up to the one that counts. `made` holds the files
/// it made and has not put at their final name, each with what a refusal calls
/// it: the name given for the token's is never printed.
fn add(
    file: &Path,
    role: Role,
    name: &str,
    token: &TokenAt,
    made: &mut Vec<(PathBuf, String)>,
) -> Result<usize, OmError> {
    let say = |why: &str| refused(format_args!("{}: {why}", file.display()));
    let io = |e: std::io::Error| say(&e.to_string());
    if !is_name(name.as_bytes()) {
        return Err(refused(format_args!(
            "a name is {NAME_RULE}; the one given is not printed"
        )));
    }
    let mut beside = file.as_os_str().to_owned();
    beside.push(".new");
    let beside = PathBuf::from(beside);
    if let TokenAt::New(at) = token {
        // Paths are compared by their parts, so `FILE/` is FILE here.
        if [file, &beside].contains(&at.as_path()) {
            return Err(say(
                "the new token needs a file of its own, not this one and not the one named .new \
                 beside it",
            ));
        }
    }
    let mut new = om_private::new_own(&beside).map_err(|e| {
        refused(format_args!(
            "{}: cannot make the file ({e}); if something stands there, another call is at work \
             on {}, or one was ended half way and it is to be removed",
            beside.display(),
            file.display()
        ))
    })?;
    made.push((beside.clone(), beside.display().to_string()));
    let stood = standing(file)?;
    let (mut text, mut all) = match &stood {
        Some(text) => (text.clone(), lines(text).map_err(|why| say(&why))?),
        None => (format!("{FILE_HEADER}\n").into_bytes(), Vec::new()),
    };
    room(&all, name).map_err(say)?;
    let credential = match token {
        TokenAt::Stands(at) => token_in(at)?,
        TokenAt::New(at) => {
            let at = plain_name(at);
            let mut out = om_private::new_own(&at).map_err(|e| {
                refused(format_args!(
                    "the file for the new token cannot be made ({e}); its name is not printed, \
                     since a token given in its place would be"
                ))
            })?;
            made.push((at.clone(), "the file given for the new token".into()));
            new_token(&mut out)
                .and_then(|digest| sync_folder(&at).map(|()| digest))
                .map_err(|e| refused(format_args!("the file for the new token: {e}")))?
        }
    };
    let principal = Principal::new(role, name, credential).ok_or_else(|| say("no name"))?;
    admit(&mut all, principal.clone()).map_err(say)?;
    text.extend(line(&principal).as_bytes());
    new.write_all(&text)
        .and_then(|()| new.sync_all())
        .map_err(io)?;
    // The second: named through a link, or in letters of another size where
    // the file system does not tell them apart. It would be written over.
    if standing(file)? != stood {
        return Err(say(
            "it changed while the line was made, or the file given for the token is this one",
        ));
    }
    std::fs::rename(&beside, file).map_err(io)?;
    made.clear();
    Ok(all.len())
}

/// Draws a token, writes it to `out` and gives its digest.
fn new_token(out: &mut File) -> std::io::Result<CredentialDigest> {
    let mut drawn = om_private::random_32().map_err(std::io::Error::other)?;
    let mut token = hex(&drawn).into_bytes();
    let digest = CredentialDigest::of(&token);
    // The newline goes on its own: with it the text would outgrow its place in
    // memory, and a copy would stay behind that nothing overwrites.
    let kept = out
        .write_all(&token)
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.sync_all());
    drawn.fill(0);
    token.fill(0);
    std::hint::black_box((&drawn, &token));
    kept.map(|()| digest)
}

/// Syncs the folder `at` stands in: that is where a new name is kept.
fn sync_folder(at: &Path) -> std::io::Result<()> {
    let folder = match at.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(folder)?.sync_all()
}

fn line(p: &Principal) -> String {
    let digest = p.credential().digest();
    format!("{} {} {}\n", p.role().word(), p.name(), hex(&digest.0))
}

/// The file's text, or `None` when nothing stands at the name.
fn standing(file: &Path) -> Result<Option<Vec<u8>>, OmError> {
    match std::fs::symlink_metadata(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        _ => om_private::read_own(file, MAX_FILE_BYTES)
            .map(Some)
            .map_err(refused),
    }
}

/// The digest of the token in the file at `at`, one line. The bytes read are
/// overwritten, and a refusal repeats none and says no length.
fn token_in(at: &Path) -> Result<CredentialDigest, OmError> {
    if let Err(e) = std::fs::symlink_metadata(at) {
        return Err(refused(format_args!(
            "the file of the token cannot be found ({e}); its name is not printed, since a token \
             given in its place would be"
        )));
    }
    let mut bytes = om_private::read_own(at, MAX_TOKEN_BYTES + 1).map_err(refused)?;
    let token = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
    let fits = (MIN_TOKEN_BYTES..=MAX_TOKEN_BYTES).contains(&token.len());
    let ok = fits && token.iter().all(printable);
    let digest = CredentialDigest::of(token);
    bytes.fill(0);
    std::hint::black_box(&bytes);
    if ok {
        Ok(digest)
    } else {
        Err(refused(format_args!(
            "{}: need one line of {MIN_TOKEN_BYTES} to {MAX_TOKEN_BYTES} printable ASCII \
             characters with no space; what it holds is not printed",
            at.display()
        )))
    }
}
