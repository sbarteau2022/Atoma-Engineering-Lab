//! The tools a run is offered, each made in the task container through the
//! evaluator, as one [`ToolTransport`] of the harness.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried.
//!
//! | tool | what it asks the evaluator for |
//! |---|---|
//! | `bash` | `exec` |
//! | `read_file` | `read_file`, shown as lines |
//! | `write_file` | `write_file` |
//! | `edit_file` | `read_file`, one exact replacement, `write_file` |
//! | `view_image` | `read_file`; the picture goes to the model (only when it takes images) |
//! | `mcp_find`, `mcp_call` | the task's applications (only when it has any) |
//! | `calc` | `read_file` and `write_file` of its workbook (`exec` to ask whether a workbook that cannot be read is there); the numbers are worked here, in `om-calc` |
//! | `delegate` | nothing itself: it runs subagents ([`crate::delegate`]; only when the settings allow any, and only for the lead) |
//!
//! A command that ran and failed is a result, with its exit code. A call that
//! could not be made is a result too, flagged as an error and saying why, so
//! the model can do something else: no fault of one call ends a run.
//!
//! # Images
//!
//! The loop's messages are text. A picture is put on the [`ImageShelf`] under
//! its SHA-256 and the result carries the line `image_line` writes; the
//! model port turns that line into the picture when it writes the request.
//! A line that names nothing on the shelf is only text, so nothing a command
//! prints can put a picture in a request that the shelf does not hold.

use crate::delegate::{absolute, delegate, Packet};
use crate::deliverables::Watch;
use crate::mcp::{McpClient, Part};
use crate::plan::Desk;
use crate::session::{Fault, Limits, Session};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::ir::harness_loop::{ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget};
use om_harness::{sha256, tool_id, CallLimits, ToolTransport, TransportReply};
use om_ir::OmError;
use om_json::Node;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Hashed first in the transport's identity.
pub const TOOLS_SCHEME: &str = "om-ple-tools-v1";
/// The largest picture sent to a model, before base64.
pub const MAX_IMAGE_BYTES: usize = 3_700_000;
const IMAGE_LINE: &str = "[image sha256=";
const DEFAULT_EXEC_SEC: u64 = 120;
/// Lines `read_file` shows when no range is asked for.
const READ_LINES: usize = 2000;
/// The most tools `mcp_find` describes in full.
const FOUND_TOOLS: usize = 12;

/// A picture as a request carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub media: String,
    pub base64: String,
}

/// The pictures of one run, by the hex of their digest.
#[derive(Clone, Default)]
pub struct ImageShelf(Arc<Mutex<HashMap<String, Image>>>);

impl ImageShelf {
    /// The keys of every picture.
    pub fn keys(&self) -> Vec<String> {
        self.0
            .lock()
            .map(|shelf| shelf.keys().cloned().collect())
            .unwrap_or_default()
    }

    fn put(&self, media: &str, bytes: &[u8]) -> String {
        let key = sha256(bytes).to_string();
        let image = Image {
            media: media.to_string(),
            base64: B64.encode(bytes),
        };
        if let Ok(mut shelf) = self.0.lock() {
            shelf.insert(key.clone(), image);
        }
        key
    }

    pub fn get(&self, key: &str) -> Option<Image> {
        self.0.lock().ok()?.get(key).cloned()
    }
}

/// The line of a tool result that stands for a picture on the shelf.
fn image_line(key: &str, media: &str, len: usize) -> String {
    format!("{IMAGE_LINE}{key} type={media} bytes={len}]")
}

/// The digests that image lines of `text` name, in order.
pub fn image_keys(text: &str) -> Vec<&str> {
    text.lines()
        .filter_map(|l| l.strip_prefix(IMAGE_LINE)?.split(' ').next())
        .collect()
}

/// The media type of a picture the models take, by its first bytes.
fn image_media(bytes: &[u8]) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xff, 0xd8, 0xff, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => Some("image/webp"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Bash,
    Read,
    Write,
    Edit,
    View,
    McpFind,
    McpCall,
    Delegate,
    Calc,
}

fn param(name: &str, ty: ParamType, required: bool, description: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: description.as_bytes().to_vec(),
        required,
        default: None,
        format: None,
    }
}

fn text(max_bytes: u32) -> ParamType {
    ParamType::Str { max_bytes }
}

const LONG: u32 = 1 << 20;
const PATH: &str = "The file's path, absolute or relative to the task's working directory.";

fn offer(kind: Kind, limits: &Limits, subagents: u32) -> ToolOffer {
    let line = ParamType::Int {
        lo: 1,
        hi: 100_000_000,
    };
    let exec_max = i64::try_from(limits.exec_timeout_sec).unwrap_or(600);
    let (name, description, params) = match kind {
        Kind::Bash => (
            "bash",
            "Run a command with bash -c in the task's working directory. Files it changes stay; cd and variables do not carry over to the next call. The result starts with exit_code=N, then stdout and stderr together.",
            vec![
                param("command", text(LONG), true, "The command or script."),
                param(
                    "timeout_sec",
                    ParamType::Int { lo: 1, hi: exec_max },
                    false,
                    "Seconds before the command is stopped; 120 when left out.",
                ),
            ],
        ),
        Kind::Read => (
            "read_file",
            "Read a text file, with its lines numbered. Long files are shown in part; ask for the lines you need.",
            vec![
                param("first", line.clone(), false, "The first line to show, from 1."),
                param("last", line, false, "The last line to show."),
                param("path", text(4096), true, PATH),
            ],
        ),
        Kind::Write => (
            "write_file",
            "Write a text file, replacing what was there. Missing directories are made.",
            vec![
                param("content", text(LONG), true, "The whole new content."),
                param("path", text(4096), true, PATH),
            ],
        ),
        Kind::Edit => (
            "edit_file",
            "Replace one exact piece of a text file. The old text must occur exactly once.",
            vec![
                param("new", text(LONG), true, "The text to put in its place."),
                param("old", text(LONG), true, "The exact text to replace, without line numbers."),
                param("path", text(4096), true, PATH),
            ],
        ),
        Kind::Calc => (
            "calc",
            "The calculator: every number you hand in is worked here, never in your head. It keeps a workbook file whose lines never change. \
Each of `lines` is a given (a value read from a document, with its source), a line (a formula over earlier names; its only bare numbers are 0, 1, 2 and whole powers, so any other number is a given with a source) or a recheck (the same quantity reached another way: the first formula reordered or padded is refused; it must agree, or give `within`, a fraction to 0.1, with `because`). \
Arithmetic is exact and units are carried and must agree; `unit` converts the result. sqrt, exp, ln, log10, sin, cos, tan, asin, acos, atan (angles in rad), abs, min, max, floor, ceil and pi are known; interp(x, x0, y0, x1, y1) reads between two rows of a table; ** is a power. \
A line is computed until a recheck agrees, then recomputed. Run open before you hand in: it lists what has no second route yet, or one that rests on an unchecked line. A correction is a new line under a new name.",
            vec![
                param("action", ParamType::StrEnum { values: vec![b"run".to_vec(), b"show".to_vec(), b"open".to_vec()] }, true, "run adds lines; show prints lines with value, unit, state and formula or source; open lists what may not be used yet."),
                param("book", text(4096), true, "The workbook file, for example notes/workbook.jsonl; made on the first run. Keep one per task and hand it in if a workbook is asked for."),
                param(
                    "lines",
                    ParamType::Array {
                        items: Box::new(ParamType::UncheckedObject),
                        items_description: b"One given, line or recheck. Units: m um mm cm km ft in yd mi sf sy acre ha cf cy gal L s ms min hr day Hz gpm cfm cfs fps mph g kg t lbm K N kN MN lb lbf kip plf klf Pa kPa MPa GPa bar atm psf ksf psi ksi pcf W kW MW VA kVA MVA var kvar Mvar hp J kJ MJ Wh kWh MWh Btu A mA kA V kV ohm rad deg pct, joined with * / ^ (lb/ft, m^4); another name is a unit of its own kind, and the report says so.".to_vec(),
                        min_items: 0,
                        max_items: 200,
                    },
                    false,
                    "For run, in order; the first refused stops the run, those before it stay. Forms: {\"given\":\"q\",\"value\":\"250\",\"unit\":\"psf\",\"source\":\"loads.csv line 2\"}, {\"line\":\"P\",\"formula\":\"(q + f) * s**2\",\"unit\":\"lb\",\"why\":\"load on one post\"}, {\"recheck\":\"P\",\"formula\":\"q*s*s + f*s*s\"}.",
                ),
                param(
                    "names",
                    ParamType::Array {
                        items: Box::new(text(128)),
                        items_description: b"A line's name.".to_vec(),
                        min_items: 0,
                        max_items: 200,
                    },
                    false,
                    "For show: the lines to show; all when left out.",
                ),
            ],
        ),
        Kind::View => (
            "view_image",
            "Look at a picture file (png, jpeg, gif or webp, at most 3.7 MB). To look at a PDF page or a drawing in another format, first turn it into a png with bash.",
            vec![param("path", text(4096), true, PATH)],
        ),
        Kind::McpFind => (
            "mcp_find",
            "Find tools of the task's own applications by words of their name or description. Shows each match's server, name, description and the schema of its arguments.",
            vec![param("query", text(1024), true, "One or more words; an exact tool name shows that tool first.")],
        ),
        Kind::McpCall => (
            "mcp_call",
            "Call a tool of one of the task's own applications. Use mcp_find first to see what arguments it takes.",
            vec![
                param("arguments", ParamType::UncheckedObject, true, "The tool's arguments, as its schema asks."),
                param("server", text(256), true, "The application's server name."),
                param("tool", text(256), true, "The tool's name."),
            ],
        ),
        Kind::Delegate => (
            "delegate",
            "Give scoped packets of work to subagents that work at the same time in this container, and wait for all of them. Each sees the task and its own brief, none of your messages. Returns each one's report and the files that changed.",
            vec![
                param(
                    "minutes",
                    ParamType::Int { lo: 1, hi: 240 },
                    true,
                    "The time each packet may take. At most two thirds of your own time left is given.",
                ),
                param(
                    "packets",
                    ParamType::Array {
                        items: Box::new(ParamType::Object {
                            props: vec![
                                param("brief", text(32_768), true, "What to do, the inputs and decisions it rests on (paths, values, units, which document governs), what to deliver and how it will be checked."),
                                param("name", text(40), true, "A short name: letters, digits, - and _."),
                                param(
                                    "owns",
                                    ParamType::Array {
                                        items: Box::new(text(4096)),
                                        items_description: b"A file, or a directory with all it holds.".to_vec(),
                                        min_items: 0,
                                        max_items: 64,
                                    },
                                    true,
                                    "The only paths it may write. No two packets may share one. Empty for work that only reports.",
                                ),
                            ],
                        }),
                        items_description: b"One packet.".to_vec(),
                        min_items: 1,
                        max_items: subagents.max(1),
                    },
                    true,
                    "The packets, independent of each other.",
                ),
            ],
        ),
    };
    ToolOffer {
        name: name.as_bytes().to_vec(),
        description: description.as_bytes().to_vec(),
        params,
    }
}

/// Who the tools are for.
pub struct Seat {
    /// Whether the model reads pictures.
    pub images: bool,
    /// When the run's time ends.
    pub ends: Instant,
    /// What a subagent may write; `None` is the lead.
    pub packet: Option<Packet>,
    /// Held by a lead that may give work out.
    pub desk: Option<Arc<Desk>>,
    /// The lead's watch over the deliverables (packet DELIV-1).
    pub watch: Option<Watch>,
}

pub struct PleTools {
    session: Session,
    limits: Limits,
    workdir: String,
    mcp: Vec<McpClient>,
    shelf: ImageShelf,
    offers: Vec<(ToolId, Kind, ToolOffer)>,
    /// When the run's time ends, for the time shown beside a command.
    ends: Instant,
    /// What a subagent may write; `None` is the lead, who may write anything.
    packet: Option<Packet>,
    /// Held by a lead that may give work out.
    desk: Option<Arc<Desk>>,
    watch: Option<Watch>,
}

impl PleTools {
    pub fn new(
        session: Session,
        limits: Limits,
        workdir: &str,
        mcp: Vec<McpClient>,
        seat: Seat,
    ) -> Result<PleTools, String> {
        let Seat {
            images,
            ends,
            packet,
            desk,
            watch,
        } = seat;
        let subagents = desk.as_ref().map_or(0, |d| d.settings.subagents);
        let mut kinds = vec![Kind::Bash, Kind::Read, Kind::Write, Kind::Edit, Kind::Calc];
        if images {
            kinds.push(Kind::View);
        }
        if !mcp.is_empty() {
            kinds.extend([Kind::McpFind, Kind::McpCall]);
        }
        if subagents > 0 {
            kinds.push(Kind::Delegate);
        }
        let mut offers = Vec::new();
        for kind in kinds {
            let offer = offer(kind, &limits, subagents);
            let mut schema = Vec::new();
            om_harness_model::wire::render_tools(&mut schema, std::slice::from_ref(&offer))
                .map_err(|e| e.to_string())?;
            offers.push((tool_id(&offer.name, &schema), kind, offer));
        }
        Ok(PleTools {
            session,
            limits,
            workdir: workdir.to_string(),
            mcp,
            shelf: ImageShelf::default(),
            offers,
            ends,
            packet,
            desk,
            watch,
        })
    }

    pub fn shelf(&self) -> ImageShelf {
        self.shelf.clone()
    }

    pub fn declarations(&self) -> Vec<ToolDecl> {
        self.offers
            .iter()
            .map(|(id, _, offer)| ToolDecl {
                offer: offer.clone(),
                target: ToolTarget::Tool(*id),
            })
            .collect()
    }

    /// The longest each tool may take, in the order of `declarations`. The
    /// loop cuts it to the time the run has left.
    pub fn walls(&self) -> Vec<u64> {
        let one = (self.limits.exec_timeout_sec + 60) * 1000;
        self.offers
            .iter()
            .map(|(_, kind, _)| match kind {
                Kind::Delegate => 86_400_000,
                _ => one,
            })
            .collect()
    }

    /// How much time is left, coarsely: the text changes seldom enough that
    /// a command repeated with the same result still reads as repeated.
    fn time_left(&self) -> String {
        let minutes = self
            .ends
            .saturating_duration_since(Instant::now())
            .as_secs()
            / 60;
        let step = if minutes >= 60 { 30 } else { 5 };
        match minutes / step * step {
            0 => " time_left=under 5 minutes".to_string(),
            m => format!(" time_left=over {m} minutes"),
        }
    }

    fn bash(&self, command: &str, timeout: Option<i64>) -> Result<String, String> {
        let timeout = timeout
            .and_then(|t| u64::try_from(t).ok())
            .unwrap_or(DEFAULT_EXEC_SEC)
            .clamp(1, self.limits.exec_timeout_sec);
        let ran = self.session.exec(command, timeout).map_err(words)?;
        let mut out = format!("exit_code={}{}", ran.exit_code, self.time_left());
        if ran.timed_out {
            let _ = write!(out, " (stopped: it ran past {timeout} s)");
        }
        if ran.truncated {
            out.push_str(" (the middle of a long output was cut)");
        }
        out.push('\n');
        out.push_str(&ran.output);
        Ok(out)
    }

    /// The whole of a text file, or why it is not one.
    fn text_file(&self, path: &str) -> Result<String, String> {
        let file = self.session.read_file(path).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole; use bash (sed -n, head, grep) on it",
                file.size
            ));
        }
        match String::from_utf8(file.bytes) {
            Ok(t) if !t.contains('\0') => Ok(t),
            _ => Err(format!(
                "{path} is not a text file ({} bytes); use bash to look into it",
                file.size
            )),
        }
    }

    fn read(&self, path: &str, first: Option<i64>, last: Option<i64>) -> Result<String, String> {
        let text = self.text_file(path)?;
        let count = text.lines().count();
        let at = |n: i64| usize::try_from(n).unwrap_or(1).max(1);
        let from = first.map_or(1, at);
        let to = last.map_or(from + READ_LINES - 1, at).min(count);
        if count == 0 {
            return Ok(format!("{path}: empty"));
        }
        if from > to {
            return Err(format!("{path} has {count} lines; none in {from}..={to}"));
        }
        let mut out = format!("{path}: lines {from} to {to} of {count}\n");
        for (i, line) in text.lines().enumerate().take(to).skip(from - 1) {
            let _ = writeln!(out, "{}\t{line}", i + 1);
        }
        Ok(out)
    }

    fn write(&self, path: &str, content: &str) -> Result<String, String> {
        if let Some(packet) = &self.packet {
            if !packet.may_write(&absolute(&self.workdir, path)) {
                return Err(format!(
                    "{path} is not yours to write; you own {:?} and the scratch folder {}. Say in your report what should change there",
                    packet.owns,
                    packet.scratch()
                ));
            }
        }
        if content.len() as u64 > self.limits.max_write_bytes {
            return Err(format!(
                "the content is {} bytes, over the bound of {}",
                content.len(),
                self.limits.max_write_bytes
            ));
        }
        self.session
            .write_file(path, content.as_bytes())
            .map_err(words)?;
        Ok(format!("wrote {} bytes to {path}", content.len()))
    }

    /// One call of the calculator (packet CALC-1) over a workbook file in
    /// the task's container. The numbers are worked here, in om-calc.
    fn calc(&self, action: &str, book: &str, args: &Node, bytes: &[u8]) -> Result<String, String> {
        let action = match action {
            "run" => om_calc::Action::Run,
            "show" => om_calc::Action::Show,
            _ => om_calc::Action::Open,
        };
        let list = |key: &str| {
            args.get(key)
                .and_then(|m| m.value.as_array())
                .unwrap_or(&[])
        };
        let entries = list("lines")
            .iter()
            .map(|n| om_calc::Entry::from_json(n, bytes))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("refused: {e}"))?;
        let names: Vec<String> = list("names")
            .iter()
            .filter_map(|n| n.as_str().map(str::to_string))
            .collect();
        if action == om_calc::Action::Run && entries.is_empty() {
            return Err("run needs lines".to_string());
        }
        let text = match self.session.read_file(book) {
            Ok(file) if file.truncated => {
                return Err(format!(
                    "the workbook {book} is over the read bound; start a new one"
                ))
            }
            Ok(file) => String::from_utf8(file.bytes)
                .map_err(|_| format!("the workbook {book} is not UTF-8 text"))?,
            Err(Fault::Refused(why)) => {
                let probe = format!(
                    "[ -e '{}' ] && echo yes || echo no",
                    book.replace('\'', "'\\''")
                );
                match self.session.exec(&probe, 30).map_err(words)?.output.trim() {
                    "no" if action == om_calc::Action::Run => String::new(),
                    "no" => return Err(format!("there is no workbook {book} yet")),
                    _ => return Err(format!("the workbook {book} cannot be read: {why}")),
                }
            }
            Err(e) => return Err(words(e)),
        };
        let (after, report) =
            om_calc::call(&text, action, &entries, &names).map_err(|e| format!("refused: {e}"))?;
        if after != text {
            self.write(book, &after)?;
        }
        if report.contains("refused: ") {
            Err(report)
        } else {
            Ok(report)
        }
    }

    fn edit(&self, path: &str, old: &str, new: &str) -> Result<String, String> {
        if old.is_empty() {
            return Err("the old text is empty".to_string());
        }
        let text = self.text_file(path)?;
        match text.matches(old).count() {
            1 => {
                self.write(path, &text.replacen(old, new, 1))?;
                let line = text.split(old).next().unwrap_or("").lines().count().max(1);
                Ok(format!("edited {path} near line {line}"))
            }
            0 => Err(format!("the old text does not occur in {path}")),
            n => Err(format!(
                "the old text occurs {n} times in {path}; give more of it"
            )),
        }
    }

    fn shelve(&self, what: &str, bytes: &[u8]) -> Result<String, String> {
        let Some(media) = image_media(bytes) else {
            return Err(format!("{what} is not a png, jpeg, gif or webp picture"));
        };
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(format!(
                "{what} is {} bytes, over {MAX_IMAGE_BYTES}; make it smaller first",
                bytes.len()
            ));
        }
        let key = self.shelf.put(media, bytes);
        Ok(image_line(&key, media, bytes.len()))
    }

    fn view(&self, path: &str) -> Result<String, String> {
        let file = self.session.read_file(path).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole; make it smaller first",
                file.size
            ));
        }
        self.shelve(path, &file.bytes)
    }

    fn mcp_find(&self, query: &str) -> Result<String, String> {
        let words: Vec<String> = query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect();
        let mut found = Vec::new();
        for client in &self.mcp {
            for tool in &client.tools {
                let name = tool.name.to_lowercase();
                let about = tool.description.to_lowercase();
                let score: usize = words
                    .iter()
                    .map(
                        |w| match (name == *w, name.contains(w), about.contains(w)) {
                            (true, _, _) => 100,
                            (_, true, _) => 10,
                            (_, _, true) => 1,
                            _ => 0,
                        },
                    )
                    .sum();
                if score > 0 {
                    found.push((score, client, tool));
                }
            }
        }
        // Stable: equal scores keep the servers' own order.
        found.sort_by_key(|(score, _, _)| std::cmp::Reverse(*score));
        if found.is_empty() {
            return Err(format!("no tool matches {query:?}"));
        }
        let mut out = format!("{} tools match\n", found.len());
        for (at, (_, client, tool)) in found.iter().enumerate() {
            if at < FOUND_TOOLS {
                let _ = writeln!(
                    out,
                    "\nserver={} tool={}\n{}\narguments: {}",
                    client.server.name, tool.name, tool.description, tool.schema
                );
            } else {
                let _ = writeln!(out, "server={} tool={}", client.server.name, tool.name);
            }
        }
        Ok(out)
    }

    fn mcp_call(&mut self, server: &str, tool: &str, arguments: &str) -> Result<String, String> {
        let names: Vec<String> = self.mcp.iter().map(|c| c.server.name.clone()).collect();
        let timeout = self.limits.exec_timeout_sec.min(600);
        let Some(client) = self.mcp.iter_mut().find(|c| c.server.name == server) else {
            return Err(format!("no server {server:?}; the servers are {names:?}"));
        };
        if !client.tools.iter().any(|t| t.name == tool) {
            return Err(format!(
                "the server {server:?} has no tool {tool:?}; use mcp_find"
            ));
        }
        let called = client.call(tool, arguments, timeout).map_err(words)?;
        let mut out = Vec::new();
        for part in called.parts {
            out.push(match part {
                Part::Text(text) => text,
                Part::Image { media, data } => match B64.decode(&data) {
                    Ok(bytes) => self
                        .shelve("a picture of the result", &bytes)
                        .unwrap_or_else(|why| format!("[{why}]")),
                    Err(_) => format!("[a {media} picture whose base64 does not read]"),
                },
            });
        }
        let out = out.join("\n");
        if called.is_error {
            Err(out)
        } else {
            Ok(out)
        }
    }

    fn dispatch(&mut self, kind: Kind, args: &Node, bytes: &[u8]) -> Result<String, String> {
        let text = |key: &str| {
            args.get(key)
                .and_then(|m| m.value.as_str())
                .ok_or_else(|| format!("the argument {key} is missing"))
        };
        let int = |key: &str| args.get(key).and_then(|m| m.value.as_i64());
        match kind {
            Kind::Bash => self.bash(text("command")?, int("timeout_sec")),
            Kind::Read => self.read(text("path")?, int("first"), int("last")),
            Kind::Write => self.write(text("path")?, text("content")?),
            Kind::Edit => self.edit(text("path")?, text("old")?, text("new")?),
            Kind::View => self.view(text("path")?),
            Kind::McpFind => self.mcp_find(text("query")?),
            Kind::Calc => self.calc(text("action")?, text("book")?, args, bytes),
            Kind::Delegate => match &self.desk {
                Some(desk) => delegate(desk, args, self.ends),
                None => Err("this run may not give work out".to_string()),
            },
            Kind::McpCall => {
                let arguments = args
                    .get("arguments")
                    .map(|m| m.value.bytes(bytes))
                    .ok_or("the argument arguments is missing")?;
                let arguments = String::from_utf8_lossy(arguments).into_owned();
                self.mcp_call(text("server")?, text("tool")?, &arguments)
            }
        }
    }

    /// The task's applications as the prompt lists them: every tool's name
    /// under its server.
    pub fn catalogue(&self) -> String {
        let mut out = String::new();
        for client in &self.mcp {
            let names: Vec<&str> = client.tools.iter().map(|t| t.name.as_str()).collect();
            let _ = writeln!(out, "- {}: {}", client.server.name, names.join(", "));
        }
        out
    }
}

fn words(fault: Fault) -> String {
    fault.to_string()
}

impl ToolTransport for PleTools {
    fn identity(&self) -> Digest32 {
        let mut bytes = TOOLS_SCHEME.as_bytes().to_vec();
        let mut put = |b: &[u8]| {
            bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
            bytes.extend_from_slice(b);
        };
        put(self.workdir.as_bytes());
        put(&self.limits.exec_timeout_sec.to_le_bytes());
        put(&self.limits.max_output_bytes.to_le_bytes());
        put(&self.limits.max_write_bytes.to_le_bytes());
        put(format!("{:?}", self.packet).as_bytes());
        put(format!("{:?}", self.desk.as_ref().map(|d| d.settings.subagents)).as_bytes());
        for client in &self.mcp {
            put(client.server.name.as_bytes());
            put(client.server.url.as_bytes());
            for tool in &client.tools {
                put(tool.name.as_bytes());
                put(tool.schema.as_bytes());
            }
        }
        sha256(&bytes)
    }

    fn tools(&self) -> Vec<ToolId> {
        self.offers.iter().map(|(id, _, _)| *id).collect()
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        let refuse = |why: String| OmError::Refused(format!("om-ple tools: {why}"));
        let kind = self
            .offers
            .iter()
            .find(|(id, _, _)| id == tool)
            .map(|(_, kind, _)| *kind)
            .ok_or_else(|| refuse("the tool is not one of these".to_string()))?;
        let args = om_json::parse(arguments)
            .map_err(|e| refuse(format!("the arguments are not strict JSON: {e}")))?;
        let (failed, mut text) = match self.dispatch(kind, &args, arguments) {
            Ok(text) => (false, text),
            Err(text) => (true, text),
        };
        if let Some(notice) = self.watch.as_mut().and_then(|w| w.notice(&self.session)) {
            text.push_str(&notice);
        }
        if text.len() as u64 > limits.max_output_bytes {
            return Ok(TransportReply::OutputLimit);
        }
        let bytes = text.into_bytes();
        Ok(if failed {
            TransportReply::Failed(bytes)
        } else {
            TransportReply::Returned(bytes)
        })
    }
}
