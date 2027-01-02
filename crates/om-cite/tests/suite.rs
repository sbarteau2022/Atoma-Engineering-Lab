//! What a caller of the crate sees: the edges of a quote, the numbers of a statement, the library reader and the items file.
//!
//! Provenance: written in this repository (2027-01-02, the crate sweep, findings CT-1 to CT-5 of
//! `crates/om-cite/.10x/notes/SITREP.md`).

use om_cite::judge;
use om_cite::papers::{
    cite, cite_tool, open_for_run, paper_tool, papers_command, write_run_file, Library,
    PapersTransport,
};
use om_harness::tool::{ToolTransport, TransportReply};
use om_harness::{sha256, CallLimits};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Temp {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("om-cite-suite-{}-{n}", std::process::id()));
        std::fs::create_dir_all(dir.join("texts")).unwrap();
        Temp(dir)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const ID: &str = "p/abstract";

/// A library of one text, and the text's file.
fn library(body: &str) -> (Temp, Library, PathBuf) {
    let t = Temp::new();
    let digest = sha256(body.as_bytes());
    let file = t.0.join("texts").join(format!("{digest}.txt"));
    std::fs::write(&file, body).unwrap();
    let manifest = format!(
        "om-papers 1\ntext {ID} {digest} {} {} CC0-1.0 https://x\n",
        body.len(),
        body.matches('\n').count()
    );
    std::fs::write(t.0.join("manifest.txt"), manifest).unwrap();
    let lib = Library::open(&t.0).unwrap();
    (t, lib, file)
}

/// `line` padded on both sides to a quote's least length, so the part under test can be short.
const BEFORE: &str = "In the measured runs of this study we saw that";
const AFTER: &str = "and nothing else of note happened on any of the days";

/// The refusal of a quote of `text` that runs from `from` to `to`, both found in it.
fn cut(text: &str, from: &str, to: &str, statement: &str) -> Result<u64, String> {
    let (_t, lib, _) = library(&format!("{text}\n"));
    let start = text.find(from).unwrap();
    let end = start + text[start..].find(to).unwrap() + to.len();
    cite(&lib, ID, &text[start..end], statement).map(|c| c.start)
}

#[test]
fn a_quote_does_not_begin_or_end_inside_a_word() {
    let text = format!("{BEFORE} the change is statistically insignificant, {AFTER}.");
    let e = cut(&text, "significant,", "days", "The change is significant.").unwrap_err();
    assert!(
        e.starts_with("the quote begins inside the word \"insignificant\""),
        "{e}"
    );
    let e = cut(&text, "In the", "insignif", "The change is small.").unwrap_err();
    assert!(
        e.starts_with("the quote ends inside the word \"insignificant\""),
        "{e}"
    );
    // A mark that combines with the letter before it belongs to the word.
    let text = format!("{BEFORE} the cafe\u{301}s were closed, {AFTER}.");
    let e = cut(&text, "In the", "the cafe", "They were closed.").unwrap_err();
    assert!(e.contains("inside the word"), "{e}");
    cut(&text, "In the", "cafe\u{301}s", "They were closed.").unwrap();
    // A soft hyphen is inside the word it divides.
    let text = format!("{BEFORE} the change is in\u{ad}significant, {AFTER}.");
    let e = cut(&text, "significant", "days", "The change is significant.").unwrap_err();
    assert!(e.contains("inside the word"), "{e}");
}

#[test]
fn a_quote_does_not_begin_or_end_inside_a_number() {
    let text = format!("{BEFORE} 91.5 percent and 12,500 tokens and -3.5 degrees and p < .05 and 10^{{5}} steps of version 2.5.1, {AFTER}.");
    for (from, to, number) in [
        ("1.5 percent", "days", "91.5"),
        ("5 percent", "days", "91.5"),
        (",500 tokens", "days", "12,500"),
        ("500 tokens", "days", "12,500"),
        ("3.5 degrees", "days", "-3.5"),
        (".5 degrees", "days", "-3.5"),
        ("05 and", "days", ".05"),
        ("5} steps", "days", "10^{5}"),
    ] {
        let e = cut(&text, from, to, "Something was measured.").unwrap_err();
        assert!(
            e.starts_with(&format!("the quote begins inside the number \"{number}\"")),
            "{from}: {e}"
        );
    }
    for (to, number) in [
        ("and 12", "12,500"),
        ("and 12,", "12,500"),
        ("and -", "-3.5"),
        ("< .", ".05"),
        ("and 10", "10^{5}"),
        ("version 2.5", "2.5.1"),
    ] {
        let e = cut(&text, "In the", to, "Something was measured.").unwrap_err();
        assert!(
            e.starts_with(&format!("the quote ends inside the number \"{number}\"")),
            "{to}: {e}"
        );
    }
    // A hyphen between letters or digits is no sign.
    let text = format!("{BEFORE} GPT-4 ran 3-5 times, {AFTER}.");
    cut(&text, "4 ran", "days", "It ran 3 to 5 times.").unwrap();
    cut(&text, "-4 ran", "days", "The model is the 4 one.").unwrap();
    cut(&text, "5 times", "days", "It ran 5 times.").unwrap();
}

#[test]
fn one_clean_place_of_a_quote_is_enough() {
    let line = "the error fell when the depth was doubled in";
    let text = format!("First un{line} all.");
    let at = cut(&text, "the error", " in", "The error fell.").unwrap_err();
    assert!(at.contains("begins inside the word \"unthe\""), "{at}");
    // The same words again, standing free: the place recorded is that one.
    let text = format!("First un{line} all. Then {line} some.");
    let (_t, lib, _) = library(&format!("{text}\n"));
    let c = cite(&lib, ID, line, "The error fell.").unwrap();
    assert_eq!(c.start as usize, text.rfind(line).unwrap());
    // On a later line, and where the bad places overlap one another.
    let many = "ab".repeat(40);
    let (_t, lib, _) = library(&format!(
        "x{}\n{many} end of the line here.\n",
        "ab".repeat(4000)
    ));
    let c = cite(&lib, ID, &many, "It repeats.").unwrap();
    assert_eq!(c.start, 8002);
    // After lines that end in a letter of two bytes.
    let text =
        format!("\u{e9}t\u{e9}\nFirst un{line} all.\nIt was a long \u{e9}t\u{e9}\n{line} some.\n");
    let (_t, lib, _) = library(&text);
    let c = cite(&lib, ID, line, "The error fell.").unwrap();
    assert_eq!(c.start as usize, text.rfind(line).unwrap());
}

#[test]
fn a_number_of_a_statement_is_written_as_the_quote_writes_it() {
    let quote = "The loss changes by -3 percent over 1 and 5 runs of version 3.5.1 at 2e-3 and 10^4 with p < .05 and +7 more.";
    let (_t, lib, _) = library(&format!("{quote}\n"));
    let said = |s: &str| cite(&lib, ID, quote, s);
    for ok in [
        "It changes by -3 percent.",
        "It changes by \u{2212}3 percent.",
        "It is version 3.5.1.",
        "The rate is 2e-3, or 2E\u{2212}3.",
        "It took 10^{4} steps.",
        "Here p < .05 holds.",
        "There are 7 more, that is +7.",
        "It ran 5 times.",
    ] {
        said(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    let e = said("It fell by 3 percent.").unwrap_err();
    assert_eq!(
        e,
        "the statement says 3, which the quote writes as -3; write or word it as the quote does"
    );
    for (bad, number) in [
        ("It changes by +3 percent.", "+3"),
        ("It took 1e5 steps.", "1e5"),
        ("It holds for .5 of cases.", ".5"),
        ("Here p < 0.05 holds.", "0.05"),
        ("It is version 3.5 of it.", "3.5"),
        ("It is version 5.1 of it.", "5.1"),
        ("The rate is 2e3.", "2e3"),
        ("The rate is 2.", "2"),
        ("It took 10 steps.", "10"),
        ("There are -7 more.", "-7"),
    ] {
        let e = said(bad).unwrap_err();
        assert!(
            e.starts_with(&format!("the statement says {number}, which the quote")),
            "{bad}: {e}"
        );
    }
}

/// A draw in `0..n`, the same on every run.
fn draw(state: &mut u64, n: u64) -> u64 {
    *state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
    (*state >> 33) % n
}

/// A number written in one of the forms the reader knows.
fn written(s: &mut u64) -> String {
    let digits = |s: &mut u64| (1 + draw(s, 999)).to_string();
    let sign = ["", "-", "\u{2212}"][draw(s, 3) as usize];
    let body = match draw(s, 7) {
        0 => digits(s),
        1 => format!("{}.{}", digits(s), digits(s)),
        2 => format!(".{}", digits(s)),
        3 => format!("{},{:03}", 1 + draw(s, 99), draw(s, 1000)),
        4 => format!(
            "{}e{}{}",
            digits(s),
            ["", "-"][draw(s, 2) as usize],
            digits(s)
        ),
        5 => format!("{}^{{{}}}", digits(s), digits(s)),
        _ => format!("{}.{}.{}", digits(s), digits(s), digits(s)),
    };
    format!("{sign}{body}")
}

/// Every number written into a line is read back whole: a statement may give it,
/// and may not give it with its sign turned or its end left off.
#[test]
fn numbers_drawn_at_random_are_read_whole() {
    let mut s = 1;
    for _ in 0..1500 {
        let n = written(&mut s);
        let line = format!("{BEFORE} the value {n} held, {AFTER}.");
        let (_t, lib, _) = library(&format!("{line}\n"));
        cite(&lib, ID, &line, &format!("The value is {n} here."))
            .unwrap_or_else(|e| panic!("{n}: {e}"));
        let turned = n
            .strip_prefix(['-', '\u{2212}'])
            .map_or_else(|| format!("-{n}"), str::to_string);
        assert!(
            cite(&lib, ID, &line, &format!("The value is {turned} here.")).is_err(),
            "{n} taken as {turned}"
        );
        // Without its last character, or its last two.
        for short in [1, 2] {
            let chars = n.chars().count();
            if chars > short {
                let part: String = n.chars().take(chars - short).collect();
                if part.ends_with(|c: char| c.is_ascii_digit()) {
                    assert!(
                        cite(&lib, ID, &line, &format!("The value is {part} here.")).is_err(),
                        "{n} taken as {part}"
                    );
                }
            }
        }
    }
}

fn mkfifo(path: &Path) {
    let _ = std::fs::remove_file(path);
    assert!(std::process::Command::new("mkfifo")
        .arg(path)
        .status()
        .unwrap()
        .success());
}

/// `f` must answer, and with a refusal, well within a second.
fn refused_at_once(name: &str, f: impl FnOnce() -> bool + Send + 'static) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(5)),
        Ok(true),
        "{name}"
    );
}

#[test]
fn the_reader_takes_a_regular_file_of_the_size_said_and_nothing_else() {
    let body = "A line of forty bytes or more, for the reader, here it is.\n";
    let (t, lib, text) = library(body);
    let manifest = t.0.join("manifest.txt");
    let kept = t.0.join("kept");
    for file in [&manifest, &text] {
        std::fs::rename(file, &kept).unwrap();
        std::os::unix::fs::symlink(&kept, file).unwrap();
        assert!(
            Library::open(&t.0).and_then(|l| l.check_all()).is_err(),
            "a link at {}",
            file.display()
        );
        std::fs::rename(&kept, file).unwrap();
    }
    mkfifo(&manifest);
    let dir = t.0.clone();
    refused_at_once("a pipe as the manifest", move || {
        Library::open(&dir).is_err()
    });
    let run = Temp::new();
    mkfifo(&run.0.join("papers.txt"));
    let dir = run.0.clone();
    refused_at_once("a pipe as papers.txt", move || open_for_run(&dir).is_err());
    mkfifo(&text);
    let reader = lib.clone();
    refused_at_once("a pipe as a text", move || reader.check_all().is_err());
    // A file far longer than the manifest says is not read.
    std::fs::remove_file(&text).unwrap();
    std::fs::File::create(&text)
        .unwrap()
        .set_len(1 << 40)
        .unwrap();
    assert!(lib.check_all().is_err());
    // A manifest that claims a text past the bound is refused when opened.
    let big = format!(
        "om-papers 1\ntext {ID} {} {} 1 CC0-1.0 https://x\n",
        "0".repeat(64),
        1u64 << 40
    );
    std::fs::write(run.0.join("manifest.txt"), big).unwrap();
    let e = Library::open(&run.0).unwrap_err();
    assert!(e.contains("the length is not a count of at most"), "{e}");
}

/// Forty thousand papers: 40 s and more with a walk over every text for each
/// title (measured on the code before), under a second with a set.
#[test]
fn a_library_of_many_papers_opens_quickly() {
    let t = Temp::new();
    let zero = "0".repeat(64);
    let (mut texts, mut titles, mut held) = (String::new(), String::new(), String::new());
    for i in 0..40_000 {
        texts += &format!("text a:{i:07}/abstract {zero} 10 1 CC0-1.0 https://x\n");
        titles += &format!("title a:{i:07} A title\n");
        held += &format!("held-out a:{i:07}\n");
    }
    std::fs::write(
        t.0.join("manifest.txt"),
        format!("om-papers 1\n{texts}{titles}{held}"),
    )
    .unwrap();
    let from = std::time::Instant::now();
    Library::open(&t.0).unwrap();
    assert!(from.elapsed().as_secs() < 20, "{:?}", from.elapsed());
}

#[test]
fn an_items_file_has_line_feeds_alone() {
    let crlf = b"om-judge-items 1\nstatement a\r\nquote b\r\n";
    assert!(judge::decode(crlf).is_err());
    let items = judge::decode(b"om-judge-items 1\nstatement a\nquote b\n").unwrap();
    assert_eq!(
        judge::encode(&items).unwrap(),
        b"om-judge-items 1\nstatement a\nquote b\n"
    );
}

/// What the tool `paper` answers, within `max` bytes.
fn paper_says(lib: Library, paper: &str, first: u32, last: u32, max: u64) -> Option<String> {
    let args = format!(r#"{{"first":{first},"last":{last},"paper":"{paper}"}}"#);
    let limits = CallLimits {
        wall_millis: 1000,
        max_output_bytes: max,
    };
    match PapersTransport::new(lib).call(&paper_tool(), args.as_bytes(), &limits) {
        Ok(TransportReply::Returned(bytes)) => String::from_utf8(bytes).ok(),
        _ => None,
    }
}

/// The refusal for the manifest `text ID SHA 10 1 CC0-1.0 https://x` with one field changed, or the lines after it.
fn manifest(lines: &str) -> Result<Library, String> {
    let t = Temp::new();
    std::fs::write(t.0.join("manifest.txt"), format!("om-papers 1\n{lines}")).unwrap();
    Library::open(&t.0)
}

#[test]
fn a_manifest_line_out_of_form_is_refused_where_it_stands() {
    let zero = "0".repeat(64);
    let line = |id: &str, len: &str, count: &str, licence: &str, url: &str| {
        format!("text {id} {zero} {len} {count} {licence} {url}\n")
    };
    let good = line("p/abstract", "10", "1", "CC0-1.0", "https://x");
    manifest(&good).unwrap();
    let long_id = format!("{}/abstract", "a".repeat(400));
    let long_licence = "L".repeat(33);
    let long_url = format!("https://{}", "x".repeat(505));
    for (bad, why) in [
        (
            line("p!/abstract", "10", "1", "CC0-1.0", "https://x"),
            "the id is not",
        ),
        (
            line("p/other", "10", "1", "CC0-1.0", "https://x"),
            "the id is not",
        ),
        (
            line("/abstract", "10", "1", "CC0-1.0", "https://x"),
            "the id is not",
        ),
        (
            line(&long_id, "10", "1", "CC0-1.0", "https://x"),
            "the id is not",
        ),
        (
            line("p/abstract", "0", "1", "CC0-1.0", "https://x"),
            "the length",
        ),
        (
            line("p/abstract", "010", "1", "CC0-1.0", "https://x"),
            "the length",
        ),
        (
            line("p/abstract", "10", "0", "CC0-1.0", "https://x"),
            "the line count",
        ),
        (
            line("p/abstract", "10", "1", &long_licence, "https://x"),
            "not a plain token",
        ),
        (
            line("p/abstract", "10", "1", "", "https://x"),
            "not a plain token",
        ),
        (
            line("p/abstract", "10", "1", "C\u{e9}", "https://x"),
            "not a plain token",
        ),
        (
            line("p/abstract", "10", "1", "CC0-1.0", &long_url),
            "not a plain token",
        ),
        (
            line("p/abstract", "10", "1", "CC0-1.0", "http://x"),
            "not a plain token",
        ),
    ] {
        let e = manifest(&bad).unwrap_err();
        assert!(e.contains("line 2: ") && e.contains(why), "{bad}: {e}");
    }
    let title = |t: &str| manifest(&format!("{good}title p {t}\n"));
    let index = paper_says(title(&"t".repeat(300)).unwrap(), "index", 1, 9, 4096).unwrap();
    assert!(index.contains(&"t".repeat(300)), "{index}");
    for bad in ["t".repeat(301), String::new(), "a\tb".to_string()] {
        let e = title(&bad).unwrap_err();
        assert!(e.contains("line 3: the title"), "{e}");
    }
    let e = manifest(&format!(
        "{good}title p T\n{}",
        line("q/abstract", "10", "1", "CC0-1.0", "https://x")
    ))
    .unwrap_err();
    assert!(e.contains("line 4: a text line after"), "{e}");
}

#[test]
fn a_text_with_an_empty_line_or_a_control_is_refused_and_a_sound_one_is_counted() {
    for body in ["one\n\ntwo\n", "one\ttab\n"] {
        let (_t, lib, _) = library(body);
        let e = lib.check_all().unwrap_err();
        assert!(e.contains("is empty or holds a control"), "{e}");
    }
    let (_t, lib, _) = library("one\ntwo\n");
    assert_eq!(lib.check_all(), Ok((1, 8)));
}

#[test]
fn a_reply_is_cut_at_whole_lines_and_a_long_line_on_a_character() {
    // A line's room is its bytes, its line feed and 200 for the header.
    let (_t, lib, _) = library("abcdefghij\nklmnopqrst\n");
    let shown = |max| paper_says(lib.clone(), ID, 1, 2, max).unwrap();
    assert!(shown(222).starts_with("p/abstract lines 1-2 of 2 (CC0-1.0)\n"));
    assert!(shown(221).starts_with("p/abstract lines 1-1 of 2 (CC0-1.0), cut at the reply's size"));
    // A line too long for the reply: 300 bytes of the room are the header's.
    let long = "\u{e9}".repeat(400);
    let (_t, lib, _) = library(&format!("first\n{long}\n"));
    let said = paper_says(lib, ID, 2, 2, 501).unwrap();
    assert_eq!(
        said,
        format!(
            "p/abstract line 2 of 2 (CC0-1.0), cut: 200 bytes of 800\n{}\n",
            "\u{e9}".repeat(100)
        )
    );
}

#[test]
fn a_quote_and_a_statement_have_their_lengths() {
    let body = "a ".repeat(700);
    let (_t, lib, _) = library(&format!("{body}\n"));
    let try_cite = |quote: usize, said: &str| cite(&lib, ID, &body[..quote], said).map(|_| ());
    try_cite(40, "So.").unwrap();
    try_cite(1200, "So.").unwrap();
    for bad in [39, 1201] {
        assert!(try_cite(bad, "So.")
            .unwrap_err()
            .starts_with("the quote is"));
    }
    try_cite(40, &"s".repeat(600)).unwrap();
    for bad in [String::new(), "s".repeat(601)] {
        assert!(try_cite(40, &bad)
            .unwrap_err()
            .starts_with("the statement must be"));
    }
}

#[test]
fn a_number_outside_the_quote_is_not_the_quotes() {
    let line = "In 41 runs the measured loss went down by a wide margin for all of the models in 77 places.";
    let (_t, lib, _) = library(&format!("{line}\n"));
    let quote = &line[line.find("the").unwrap()..line.find(" in 77").unwrap()];
    for number in ["41", "77"] {
        let e = cite(&lib, ID, quote, &format!("It was {number}.")).unwrap_err();
        assert!(
            e.starts_with(&format!("the statement says {number}, which")),
            "{e}"
        );
    }
    // A point after a letter starts no number, a space does not group digits, and a
    // version takes no exponent.
    let line = "See part a.5 of the list, which ran 12 500 times with build 1.2.3e4 and done.";
    let (_t, lib, _) = library(&format!("{line}\n"));
    for number in ["5", "12", "500", "1.2.3", "4"] {
        cite(&lib, ID, line, &format!("It was {number}."))
            .unwrap_or_else(|e| panic!("{number}: {e}"));
    }
}

/// Where a quote may stand, found by trying every place: lines without digits, so
/// only words can be cut.
fn by_trying_every_place(body: &str, quote: &str) -> Result<usize, String> {
    let b = body.as_bytes();
    let inside = |at: usize| {
        at > 0 && at < b.len() && b[at - 1].is_ascii_alphabetic() && b[at].is_ascii_alphabetic()
    };
    let mut first = None;
    for start in 0..body.len() {
        if !body[start..].starts_with(quote) {
            continue;
        }
        let end = start + quote.len();
        match (inside(start), inside(end)) {
            (false, false) => return Ok(start),
            (true, _) => first = first.or(Some("begins")),
            (false, true) => first = first.or(Some("ends")),
        }
    }
    Err(first.map_or("the quote is not in".into(), |edge| {
        format!("the quote {edge} inside the word")
    }))
}

/// Texts of a few repeated letters, so that a quote overlaps itself and its places
/// lie over one another, on one line and on several.
#[test]
fn the_place_found_is_the_one_that_trying_every_place_finds() {
    let mut s = 7;
    let mut found = 0;
    for _ in 0..600 {
        let motif: String = (0..1 + draw(&mut s, 5))
            .map(|_| ["a", "b", " ", "a"][draw(&mut s, 4) as usize])
            .collect();
        let some = motif.repeat(200);
        let mut body = String::new();
        for _ in 0..1 + draw(&mut s, 4) {
            body += "z";
            for _ in 0..1 + draw(&mut s, 5) {
                let from = draw(&mut s, 12) as usize;
                body += &some[from..from + draw(&mut s, 90) as usize % (some.len() - from)];
                if draw(&mut s, 2) == 0 {
                    body += ["a", "b", " ", "ab "][draw(&mut s, 4) as usize];
                }
            }
            body += "z\n";
        }
        let from = draw(&mut s, 8) as usize;
        let to = from + 40 + draw(&mut s, 30) as usize;
        let mut quote = some[from.min(some.len())..to.min(some.len())].to_string();
        if quote.len() < 40 {
            continue;
        }
        if draw(&mut s, 4) == 0 {
            quote.replace_range(30..31, "b");
        }
        let (_t, lib, _) = library(&body);
        match (
            cite(&lib, ID, &quote, "So."),
            by_trying_every_place(&body, &quote),
        ) {
            (Ok(c), Ok(at)) => {
                assert_eq!(c.start as usize, at, "{quote:?} in {body:?}");
                found += 1;
            }
            (Err(e), Err(why)) => assert!(e.starts_with(&why), "{quote:?} in {body:?}: {e}"),
            (got, want) => panic!("{quote:?} in {body:?}: {got:?}, not {want:?}"),
        }
    }
    assert!(found > 100, "{found}");
}

#[test]
fn the_transport_serves_its_two_tools_within_the_limit() {
    let line = "The second line of this text is the one the reader asks for here.";
    let (_t, lib, _) = library(&format!("first\n{line}\n"));
    let mut transport = PapersTransport::new(lib);
    assert_eq!(transport.tools(), [paper_tool(), cite_tool()]);
    let limits = |max| CallLimits {
        wall_millis: 1000,
        max_output_bytes: max,
    };
    let shown = transport
        .call(
            &paper_tool(),
            br#"{"first":2,"last":2,"paper":"p/abstract"}"#,
            &limits(4096),
        )
        .unwrap();
    let TransportReply::Returned(shown) = shown else {
        panic!("{shown:?}")
    };
    assert!(shown.starts_with(b"p/abstract lines 2-2 of 2"), "{shown:?}");
    let args = format!(r#"{{"paper":"p/abstract","quote":"{line}","statement":"So."}}"#);
    let mut call = |max| {
        transport
            .call(&cite_tool(), args.as_bytes(), &limits(max))
            .unwrap()
    };
    let TransportReply::Returned(all) = call(4096) else {
        panic!()
    };
    assert!(matches!(
        call(all.len() as u64),
        TransportReply::Returned(_)
    ));
    assert!(matches!(
        call(all.len() as u64 - 1),
        TransportReply::OutputLimit
    ));
}

#[test]
fn a_run_file_with_bytes_after_it_is_refused() {
    let (t, _lib, _) = library("A line.\n");
    let lib = Library::open(&t.0).unwrap();
    let run = Temp::new();
    write_run_file(&run.0, &t.0, lib.manifest()).unwrap();
    assert!(open_for_run(&run.0).unwrap().is_some());
    let path = run.0.join("papers.txt");
    let sound = std::fs::read_to_string(&path).unwrap();
    for more in ["x", "\n", "x\n"] {
        std::fs::write(&path, format!("{sound}{more}")).unwrap();
        let e = open_for_run(&run.0).unwrap_err();
        assert!(e.contains("bytes after the manifest line"), "{more:?}: {e}");
    }
}

#[test]
fn the_check_command_says_by_its_exit_code() {
    let (t, _lib, _) = library("A line.\n");
    let dir = t.0.to_str().unwrap();
    let code = |args: [&str; 3]| format!("{:?}", papers_command(&args.map(String::from)));
    let ok = format!("{:?}", std::process::ExitCode::SUCCESS);
    let failed = format!("{:?}", std::process::ExitCode::from(1));
    assert_eq!(code(["check", "--dir", dir]), ok);
    assert_eq!(code(["checks", "--dir", dir]), failed);
    assert_eq!(code(["check", "--d", dir]), failed);
}

#[test]
fn the_judge_takes_two_calls_an_item_of_one_tool() {
    let item = |s: &str, q: &str| judge::Item {
        statement: s.to_string(),
        quote: q.to_string(),
    };
    let bytes = judge::encode(&[item("a", "b"), item("c", "d"), item("e", "f")]).unwrap();
    let offered = judge::offer(&bytes).unwrap();
    assert_eq!(offered.grants[0].max_calls, 6);
    let transport = judge::JudgeTransport::new(&bytes).unwrap();
    assert_eq!(transport.tools(), [judge::verdict_tool()]);
    for bad in [
        &b"om-judge-items 1\nstatement \nquote b\n"[..],
        b"om-judge-items 1\nstatement a\nquote \n",
    ] {
        assert!(judge::decode(bad).is_err(), "{bad:?}");
    }
}

/// `quote` cited in full with `statement`, over a library that holds it as its one line.
fn whole(quote: &str, statement: &str) -> Result<(), String> {
    let (_t, lib, _) = library(&format!("{quote}\n"));
    cite(&lib, ID, quote, statement).map(|_| ())
}

#[test]
fn an_exponent_keeps_its_points() {
    for (written, base, tail) in [
        ("10^11.5", "10^11", "5"),
        ("3e2.5", "3e2", "5"),
        ("10^-3.5", "10^-3", "5"),
        ("2^0.5", "2^0", "5"),
        ("10^{-3.5}", "10^-3", "5"),
    ] {
        let line = format!("{BEFORE} the value {written} held, {AFTER}.");
        whole(&line, &format!("The value is {written} here.")).unwrap();
        // The same where the statement ends with the number.
        whole(&line, &format!("It is {written}")).unwrap();
        for part in [base, tail] {
            assert!(
                whole(&line, &format!("The value is {part} here.")).is_err(),
                "{written} taken as {part}"
            );
        }
    }
}

/// A quote ends nowhere inside one of `written`, and a statement may give it in any of
/// `same` and in none of `other`.
fn one_number(written: &str, same: &[&str], other: &[&str]) {
    let line = format!("{BEFORE} the value {written} held, {AFTER}.");
    for s in same.iter().chain([&written]) {
        whole(&line, &format!("The value is {s} here."))
            .unwrap_or_else(|e| panic!("{written} as {s}: {e}"));
    }
    for s in other {
        assert!(
            whole(&line, &format!("The value is {s} here.")).is_err(),
            "{written} taken as {s}"
        );
    }
    let from = line.find(written).unwrap();
    let (_t, lib, _) = library(&format!("{line}\n"));
    for at in written.char_indices().skip(1).map(|(i, _)| from + i) {
        let e = cite(&lib, ID, &line[..at], "So.").unwrap_err();
        assert!(e.contains("inside the number"), "{:?}: {e}", &line[..at]);
    }
}

#[test]
fn the_writings_of_a_power_are_one_number() {
    let same = [
        "10^-3",
        "10^{-3}",
        "10^(-3)",
        "10**-3",
        "10\u{207b}\u{b3}",
        "10^{ -3 }",
    ];
    for written in same {
        one_number(written, &same, &["10", "-3", "3", "10^3", "1e-3"]);
    }
    one_number("10\u{b9}\u{2070}", &["10^10", "10^{10}"], &["10^1", "10"]);
    let same = [
        "1.5e-3",
        "1.5\u{d7}10^{-3}",
        "1.5 \u{d7} 10^-3",
        "1.5 \\times 10^{-3}",
        "1.5x10**-3",
        "1.5 \u{b7} 10\u{207b}\u{b3}",
        "1.5*10^(-3)",
        "1.5\\cdot10^{-3}",
    ];
    for written in same {
        one_number(written, &same, &["1.5", "10^-3", "1.5e3"]);
    }
    one_number("3\u{b7}5", &[], &["3", "5", "3.5"]);
    one_number("1{,}024", &["1024", "1,024"], &["1", "024"]);
    // A point or a middle dot that follows no letter or digit leads a number.
    one_number("\u{b7}05", &[], &["05", "0.05"]);
}

#[test]
fn a_quote_does_not_part_a_mark_or_a_joiner_from_what_stands_before_it() {
    for (word, cut_after) in [
        // A virama, which is no letter and holds two to one another.
        ("\u{915}\u{94d}\u{937}", "\u{915}"),
        // A Japanese voicing mark, and a Thai tone mark.
        ("\u{304b}\u{3099}", "\u{304b}"),
        ("\u{e01}\u{e48}", "\u{e01}"),
        ("in\u{feff}significant", "in"),
        ("in\u{200c}significant", "in"),
        ("in\u{200d}significant", "in"),
        ("in\u{2060}significant", "in"),
        ("x\u{20d7}", "x"),
        // After a sign that is no letter, too.
        ("=\u{338}", "="),
    ] {
        let line = format!("{BEFORE} the word {word} stood, {AFTER}.");
        let (_t, lib, _) = library(&format!("{line}\n"));
        let end = line.find(word).unwrap() + cut_after.len();
        let e = cite(&lib, ID, &line[..end], "So.").unwrap_err();
        assert!(e.contains("inside the word"), "{word:?}: {e}");
        cite(&lib, ID, &line, "So.").unwrap();
    }
}

#[test]
fn a_minus_is_a_sign_where_nothing_joins_it_to_what_stands_before() {
    // Japanese and Chinese write no space before a number.
    for before in [
        "\u{5ea6}",
        "\u{306f}",
        "\u{30c8}",
        "\u{ff84}",
        "\u{304b}\u{3099}",
    ] {
        let line = format!("{BEFORE} {before}-3 held, {AFTER}.");
        whole(&line, "It is -3.").unwrap_or_else(|e| panic!("{before:?}: {e}"));
        assert!(whole(&line, "It is 3.").is_err(), "{before:?}");
    }
    // Nothing is taken for a sign after a letter, a digit, a closing bracket, a
    // percent sign or a dash.
    for before in [
        "a", "5", "%", ")", "]", "}", "\u{2010}", "\u{2011}", "\u{2012}", "\u{2013}", "\u{2014}",
        "\u{2212}", "\u{d55c}",
    ] {
        let line = format!("{BEFORE} {before}-3 held, {AFTER}.");
        whole(&line, "It is 3.").unwrap_or_else(|e| panic!("{before:?}: {e}"));
        assert!(whole(&line, "It is -3.").is_err(), "{before:?}");
    }
    for margin in ["+/-0.3", "+/\u{2212}0.3"] {
        let line = format!("{BEFORE} the margin 5 {margin} held, {AFTER}.");
        whole(&line, "The margin is 0.3.").unwrap();
        assert!(whole(&line, "The margin is -0.3.").is_err());
    }
}

#[test]
fn two_points_lead_no_number_and_commas_after_a_leading_point_group_nothing() {
    let line = format!("{BEFORE} the range 0..5 held, {AFTER}.");
    whole(&line, "It ends at 5.").unwrap();
    assert!(whole(&line, "It is .5 here.").is_err());
    let line = format!("{BEFORE} the entry .1,024 held, {AFTER}.");
    whole(&line, "The entry is 024.").unwrap();
    assert!(whole(&line, "The entry is .1024.").is_err());
}

/// A word of any length is not given back whole: a refusal stays under the grant, over
/// which the run would be told nothing of why.
#[test]
fn a_refusal_shows_the_start_of_a_long_word_or_number() {
    let word = "\u{e9}".repeat(20_000);
    let number = "7".repeat(20_000);
    let line = format!(
        "{BEFORE} {word} and, after a while in which nothing at all happened, {number} were seen."
    );
    let (_t, lib, _) = library(&format!("{line}\n"));
    let mut transport = PapersTransport::new(lib);
    let limits = CallLimits {
        wall_millis: 1000,
        max_output_bytes: 12 << 10,
    };
    for (end, shows) in [
        (line.find(&word).unwrap() + 2, "\u{e9}".repeat(80)),
        (line.find(&number).unwrap() + 2, "7".repeat(80)),
    ] {
        // From the last space that leaves a quote long enough.
        let from = line[..end - 45].rfind(' ').unwrap() + 1;
        let quote = &line[from..end];
        let args = format!(r#"{{"paper":"{ID}","quote":"{quote}","statement":"So."}}"#);
        let reply = transport.call(&cite_tool(), args.as_bytes(), &limits);
        let Ok(TransportReply::Failed(why)) = reply else {
            panic!("{reply:?}")
        };
        let why = String::from_utf8(why).unwrap();
        assert!(why.len() < 600, "{} bytes", why.len());
        assert!(
            why.contains(&format!("\"{shows}\" and 19920 characters more")),
            "{why}"
        );
    }
}

#[test]
fn the_run_file_is_not_written_through_a_link_or_into_a_pipe() {
    let (t, lib, _) = library("A line.\n");
    let run = Temp::new();
    let path = run.0.join("papers.txt");
    let other = run.0.join("other");
    std::fs::write(&other, "kept").unwrap();
    std::os::unix::fs::symlink(&other, &path).unwrap();
    let e = write_run_file(&run.0, &t.0, lib.manifest()).unwrap_err();
    assert!(e.contains("is a link"), "{e}");
    assert_eq!(std::fs::read_to_string(&other).unwrap(), "kept");
    mkfifo(&path);
    let (dir, at, manifest) = (t.0.clone(), run.0.clone(), lib.manifest());
    refused_at_once("a pipe at papers.txt", move || {
        write_run_file(&at, &dir, manifest).is_err()
    });
    // A file that an earlier start of the run left is written again, byte for byte.
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, "left over").unwrap();
    write_run_file(&run.0, &t.0, lib.manifest()).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!(
            "om-run-papers 1\ndir {}\nmanifest {}\n",
            std::fs::canonicalize(&t.0).unwrap().display(),
            lib.manifest()
        )
    );
}

#[test]
fn a_power_takes_groups_of_three_digits_too() {
    one_number(
        "10^1,024",
        &["10^1024", "10^{1,024}"],
        &["024", "10^1", "1024"],
    );
}

/// A chain of powers is read in one pass: writing it anew at each link took over a
/// minute for this line.
#[test]
fn a_long_chain_of_powers_is_read_quickly() {
    let chain = format!("2{}", "^2".repeat(1_000_000));
    let line = format!("{BEFORE} the value {chain} held, {AFTER}.");
    let (_t, lib, _) = library(&format!("{line}\n"));
    let from = std::time::Instant::now();
    cite(&lib, ID, &line[..BEFORE.len()], "So.").unwrap();
    assert!(from.elapsed().as_secs() < 20, "{:?}", from.elapsed());
}
