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
//! | `find_files` | `exec` of one fixed command: the files under a path, or the lines that hold a text |
//! | `read_document` | `read_file`; the document readers read it beside the harness ([`crate::documents`]) |
//! | `engineering_verify` | `read_file`; the manifest is checked here, by `om-harness-mcp` |
//! | `sitrep`, `delegate`, `integrate`, `audit` | the lead's of a brigade ([`crate::board`], [`crate::delegate`], [`crate::workspace`]) |
//! | `run_check`, `certify` | QA's: the package's fixed check, and the verdict on it |
//! | `file_findings` | the auditor's |
//!
//! Who is offered what is [`kinds`]. Only the lead has `bash`.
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

use crate::board::{findings, texts, Sitrep, State};
use crate::delegate::{
    absolute, audit, audited_files, clip, delegate, within, Packet, Role, EDGES,
};
use crate::deliverables::{quoted, Watch};
use crate::mcp::{McpClient, Part};
use crate::plan::Desk;
use crate::session::{Fault, Limits, Session};
use crate::workspace;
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
pub const TOOLS_SCHEME: &str = "om-ple-tools-v2";
/// The largest picture sent to a model, before base64.
pub const MAX_IMAGE_BYTES: usize = 3_700_000;
const IMAGE_LINE: &str = "[image sha256=";
const DEFAULT_EXEC_SEC: u64 = 120;
/// Lines `read_file` shows when no range is asked for.
const READ_LINES: usize = 2000;
/// The most tools `mcp_find` describes in full.
const FOUND_TOOLS: usize = 12;

/// The most of a document's text one call shows; the rest is in a file.
const DOCUMENT_BYTES: usize = 20_000;
/// The most pages a document shows as pictures.
const DOCUMENT_PICTURES: usize = 4;
/// The most lines `find_files` shows.
const FOUND_LINES: usize = 300;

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
    Find,
    Document,
    Engineering,
    Sitrep,
    Integrate,
    Audit,
    RunCheck,
    Certify,
    FileFindings,
}

/// The tools of an agent: the lead's (`role` is `None`), or a subagent's. No
/// subagent has a shell, and each has only what its work asks for.
fn kinds(role: Option<Role>, team: bool, images: bool, readers: bool, apps: bool) -> Vec<Kind> {
    let mut out = match role {
        None => vec![Kind::Bash, Kind::Read, Kind::Write, Kind::Edit, Kind::Calc],
        Some(Role::Engineer) => vec![Kind::Read, Kind::Write, Kind::Edit, Kind::Calc],
        Some(Role::Qa) => vec![Kind::Read, Kind::Calc, Kind::RunCheck, Kind::Certify],
        Some(Role::Auditor) => vec![Kind::Read, Kind::Calc, Kind::FileFindings],
    };
    out.extend([Kind::Find, Kind::Engineering]);
    if readers {
        out.push(Kind::Document);
    }
    if images {
        out.push(Kind::View);
    }
    if apps {
        out.extend([Kind::McpFind, Kind::McpCall]);
    }
    if role.is_none() && team {
        out.extend([Kind::Sitrep, Kind::Delegate, Kind::Integrate, Kind::Audit]);
    }
    out
}

/// A list of objects with `props`, or of texts.
fn list(items: ParamType, about: &str, max_items: u32) -> ParamType {
    ParamType::Array {
        items: Box::new(items),
        items_description: about.as_bytes().to_vec(),
        min_items: 0,
        max_items,
    }
}

fn one_of(values: &[&str]) -> ParamType {
    ParamType::StrEnum {
        values: values.iter().map(|v| v.as_bytes().to_vec()).collect(),
    }
}

fn minutes(description: &str) -> ParamDecl {
    param(
        "minutes",
        ParamType::Int { lo: 1, hi: 240 },
        true,
        description,
    )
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
        Kind::Find => (
            "find_files",
            "List the files under a folder, or the lines of its text files that hold a text.",
            vec![
                param("contains", text(1024), false, "Show the lines that hold exactly this text, with file and line number, instead of the list of files."),
                param("path", text(4096), true, "The folder or file, absolute or relative to the task's working directory."),
            ],
        ),
        Kind::Document => (
            "read_document",
            "Read a document (pdf, xlsx, xlsm, docx, dxf, csv, eml, md, txt) with every line or cell and its place (page, sheet and cell, layer). Shows its revision marks and what could not be read first; the whole text is also written to a file. A page with no text is shown as a picture when you can look at pictures.",
            vec![param("path", text(4096), true, PATH)],
        ),
        Kind::Engineering => (
            "engineering_verify",
            "Check an engineering manifest (a JSON file) for overlapping boxes, clearances, broken routes and flows that do not balance. It is one object: units (mm, m, in or ft); components [{id, source, box {x, y, z, dx, dy, dz}}]; connections [{id, from, to}]; and, where they apply, clearances [{a, b, axis, min}], required_routes [{from, to}], junctions [component ids], states [{time, flows {connection id: number}}] with time_unit and flow_unit. It checks what the manifest declares, not the drawing itself.",
            vec![param("path", text(4096), true, PATH)],
        ),
        Kind::Sitrep => (
            "sitrep",
            "File the master situation report, the record the whole brigade works from; each call replaces the last, so give it whole. With no objective it shows the report as it stands, with every package and audit finding. A given is a value read from a source or worked in calc, never assumed.",
            vec![
                param("conflicts", list(ParamType::Object { props: vec![
                    param("about", text(1024), true, "What they disagree on."),
                    param("because", text(1024), true, "Why this one governs."),
                    param("governs", text(1024), true, "The source and value that govern."),
                    param("superseded", text(1024), true, "The source and value set aside."),
                ]}, "Two sources that disagree.", 64), false, "Sources that disagree and which one governs: revisions, addenda, notes against tables."),
                param("decisions", list(text(2048), "One decision with its reason.", 64), false, "What you decided."),
                param("environment", text(4096), false, "Languages, programs and versions in the container, units and conventions."),
                param("failed", list(text(2048), "One approach and why it failed.", 64), false, "Approaches that did not work."),
                param("givens", list(ParamType::Object { props: vec![
                    param("name", text(128), true, "Its name."),
                    param("source", text(1024), true, "The document and place it was read from, or the calc line."),
                    param("value", text(1024), true, "Its value with unit."),
                ]}, "One given.", 200), false, "Values the work rests on."),
                param("objective", text(8192), false, "The full scope: what is to be delivered and for what."),
                param("open", list(text(2048), "One question.", 64), false, "What is not settled."),
                param("requirements", list(ParamType::Object { props: vec![
                    param("check", text(1024), true, "How it is checked."),
                    param("id", text(64), true, "A short id, for example R1."),
                    param("text", text(2048), true, "What the result must meet."),
                ]}, "One requirement.", 200), false, "Every requirement of the task: deliverables, formats, limits, criteria."),
            ],
        ),
        Kind::Integrate => (
            "integrate",
            "Put one package that QA certified in the real folder. Its files are copied, its check runs again there, and if it fails what stood before is put back.",
            vec![param("package", text(40), true, "The package's name.")],
        ),
        Kind::Audit => (
            "audit",
            "Have an independent auditor read the deliverables as they are now against the task and the master report. Needed before finish, and again after any change to the files. Returns the findings.",
            vec![minutes("The time the audit may take. At most two thirds of your own time left is given.")],
        ),
        Kind::RunCheck => (
            "run_check",
            "Run the package's check in its workspace. The command is fixed.",
            Vec::new(),
        ),
        Kind::Certify => (
            "certify",
            "File your verdict on the package, once, after run_check. It is certified only if both answers are true, there is no finding and the check passes; otherwise it goes back with your findings.",
            vec![
                param("findings", list(text(2048), "One fault: the file and place, what is wrong, and the evidence.", 64), true, "What must be put right. Empty only if there is nothing."),
                param("genuine", ParamType::Bool, true, "Whether everything is worked or read from the task's inputs: no invented data, placeholder, unfinished part or hard-coded result."),
                param("integration", ParamType::Bool, true, "Whether the files fit the real folder as they are: paths, formats, names, units and what they rest on."),
            ],
        ),
        Kind::FileFindings => (
            "file_findings",
            "File your findings, all of them in one call; an empty list says you found nothing. Repeat every earlier finding with its status now.",
            vec![param("findings", list(ParamType::Object { props: vec![
                param("evidence", text(4096), true, "What shows it: the source's place and value against the file's."),
                param("id", text(64), true, "A short id, for example F1; keep it when the finding is repeated."),
                param("place", text(1024), true, "The file and place."),
                param("severity", one_of(&["blocking", "major", "minor"]), true, "blocking: the result is wrong or missing; major: it would mislead or fail a criterion; minor: the rest."),
                param("status", one_of(&["open", "closed"]), true, "closed only when the files show it is put right."),
                param("what", text(4096), true, "What is wrong."),
            ]}, "One finding.", 100), true, "The findings.")],
        ),
        Kind::Delegate => {
            let mut props = vec![
                param("brief", text(32_768), true, "What to do, the inputs to read, the output files with their exact format, and what is out of scope. The engineer sees this, the objective, and the givens and requirements you name; nothing else of the task."),
                param("check", text(8192), false, "The command that decides whether the package can be handed in; needed when it owns files. It runs with bash in the package's copy of the working directory, so name files relative to it, and must fail when the files are wrong. The engineer has no shell: if the package is a program that makes a file, have the check run it first."),
            ];
            props.extend(EDGES.map(|(key, about)| param(key, text(4096), true, about)));
            props.extend([
                param("givens", list(text(128), "A given's name.", 200), false, "The givens of the master report it rests on. One that is not there is refused."),
                param("name", text(40), true, "A short name: letters, digits, - and _. A returned package is given out again under its name."),
                param("needs", list(text(40), "A package's name.", 32), false, "Packages that must be integrated before this one starts."),
                param("owns", list(text(4096), "A file, or a directory with all it holds.", 64), true, "The only paths it may write. No two packets may share one. Empty for work that only reports."),
                param("requirements", list(text(64), "A requirement's id.", 200), true, "The requirements of the master report it must meet."),
                param("role", one_of(&["security_compliance", "senior_engineer", "software_engineer", "staff_engineer"]), true, "Who does it. QA and the auditor are added by the harness."),
                param("uses_applications", ParamType::Bool, false, "Whether it needs the task's own applications."),
            ]);
            (
                "delegate",
                "Give scoped packages to engineers who work at the same time, each in a workspace of its own, and wait for all of them. Each package's check is run when it is handed in, and QA certifies or returns it. Nothing reaches the real folder until you integrate it.",
                vec![
                    minutes("The time each package may take, QA included. At most two thirds of your own time left is given."),
                    param(
                        "packets",
                        ParamType::Array {
                            items: Box::new(ParamType::Object { props }),
                            items_description: b"One package.".to_vec(),
                            min_items: 1,
                            max_items: subagents.max(1),
                        },
                        true,
                        "The packages, independent of each other.",
                    ),
                ],
            )
        }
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
    /// What the agents of the task share.
    pub desk: Arc<Desk>,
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
    desk: Arc<Desk>,
    watch: Option<Watch>,
    /// Whether this run has run its package's check.
    checked: bool,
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
        let subagents = desk.settings.subagents;
        let kinds = kinds(
            packet.as_ref().map(|p| p.role),
            subagents > 0,
            images,
            desk.settings.readers.is_some(),
            !mcp.is_empty(),
        );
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
            checked: false,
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
                Kind::Delegate | Kind::Audit => 86_400_000,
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

    /// Where a path is on the disk. A subagent's package is in its workspace.
    fn place(&self, path: &str) -> String {
        match &self.packet {
            Some(packet) => packet.place(&absolute(&self.workdir, path)),
            None => path.to_string(),
        }
    }

    /// The whole of a text file, or why it is not one.
    fn text_file(&self, path: &str) -> Result<String, String> {
        let file = self.session.read_file(&self.place(path)).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole; look for what you need in it another way",
                file.size
            ));
        }
        match String::from_utf8(file.bytes) {
            Ok(t) if !t.contains('\0') => Ok(t),
            _ => Err(format!("{path} is not a text file ({} bytes)", file.size)),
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
                    "{path} is not yours to write; you may write {:?} and the scratch folder {}. Say in your report what should change there",
                    if packet.role == Role::Engineer { packet.owns.as_slice() } else { &[] },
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
            .write_file(&self.place(path), content.as_bytes())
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
        let text = match self.session.read_file(&self.place(book)) {
            Ok(file) if file.truncated => {
                return Err(format!(
                    "the workbook {book} is over the read bound; start a new one"
                ))
            }
            Ok(file) => String::from_utf8(file.bytes)
                .map_err(|_| format!("the workbook {book} is not UTF-8 text"))?,
            Err(Fault::Refused(why)) => {
                let probe = format!(
                    "[ -e {} ] && echo yes || echo no",
                    quoted(&self.place(book))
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
            // QA's and the auditor's own reckoning does not stand for the work's.
            if self
                .packet
                .as_ref()
                .is_none_or(|p| p.role == Role::Engineer)
            {
                let count = |t: &str| t.lines().count();
                let more = count(&after).saturating_sub(count(&text));
                self.desk.board.add_worked(more);
            }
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
        let file = self.session.read_file(&self.place(path)).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole; make it smaller first",
                file.size
            ));
        }
        self.shelve(path, &file.bytes)
    }

    /// One fixed command over a folder. A package's own files are looked for
    /// in its workspace and shown at the paths they are meant for.
    fn find(&self, path: &str, contains: Option<&str>) -> Result<String, String> {
        let whole = absolute(&self.workdir, path);
        let run = |at: &str| -> Result<Vec<String>, String> {
            let command = match contains {
                None => format!("find {} -type f | LC_ALL=C sort", quoted(at)),
                Some(text) => format!(
                    "grep -rIHn -F -e {} {} | cut -c1-400",
                    quoted(text),
                    quoted(at)
                ),
            };
            let ran = self
                .session
                .exec(&format!("{command} | head -n {}", FOUND_LINES + 1), 120)
                .map_err(words)?;
            Ok(ran.output.lines().map(str::to_string).collect())
        };
        let mut lines = Vec::new();
        let owns = self.packet.as_ref().map_or(&[][..], |p| &p.owns);
        if !owns.iter().any(|own| within(&whole, own)) {
            lines.extend(run(&whole)?.into_iter().filter(|line| {
                let file = match contains {
                    None => line.as_str(),
                    Some(_) => line.split(':').next().unwrap_or(line),
                };
                !owns.iter().any(|own| within(file, own))
            }));
        }
        if let Some(packet) = &self.packet {
            for own in owns {
                let at = if within(&whole, own) {
                    &whole
                } else if within(own, &whole) {
                    own
                } else {
                    continue;
                };
                // One that is not written yet has nothing to show.
                let place = packet.place(at);
                let probe = format!("[ -e {} ]", quoted(&place));
                if self.session.exec(&probe, 30).map_err(words)?.exit_code == 0 {
                    lines.extend(
                        run(&place)?
                            .iter()
                            .map(|l| l.strip_prefix(&packet.root).unwrap_or(l).to_string()),
                    );
                }
            }
        }
        if lines.is_empty() {
            return Err(format!("nothing found in {whole}"));
        }
        let more = lines.len() > FOUND_LINES;
        lines.truncate(FOUND_LINES);
        let mut out = lines.join("\n");
        if more {
            let _ = write!(out, "\n[more than {FOUND_LINES}; ask for a narrower path]");
        }
        Ok(out)
    }

    /// Reads a document with the readers beside the harness; its whole text
    /// is left in the agent's scratch folder.
    fn document(&self, path: &str) -> Result<String, String> {
        let readers = self
            .desk
            .settings
            .readers
            .as_ref()
            .ok_or("the document readers are not installed")?;
        let file = self.session.read_file(&self.place(path)).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole",
                file.size
            ));
        }
        let name = path.rsplit('/').next().unwrap_or(path);
        let key = sha256(&file.bytes).to_string();
        let number = self
            .desk
            .documents
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = self.desk.records.join(format!("document-{number}"));
        let read = readers.read(&dir, name, &file.bytes);
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            self.session.log(&format!("om-ple: {}: {e}", dir.display()));
        }
        let read = read?;
        let scratch = self
            .packet
            .as_ref()
            .map_or("/tmp/documents".to_string(), Packet::scratch);
        let kept = format!("{scratch}/{}-{name}.txt", &key[..8]);
        self.session
            .write_file(&kept, read.text.as_bytes())
            .map_err(words)?;
        let mut out = format!("{path}: its whole text is in {kept}\n");
        out.push_str(&clip(&read.text, DOCUMENT_BYTES));
        if self.offers.iter().any(|(_, kind, _)| *kind == Kind::View) {
            for (page, bytes) in read.pictures.iter().take(DOCUMENT_PICTURES) {
                let shown = self.shelve(page, bytes).unwrap_or_else(|why| why);
                let _ = write!(out, "\n{page}:\n{shown}");
            }
        }
        if read.pictures.len() > DOCUMENT_PICTURES {
            let _ = write!(
                out,
                "\n[{} pages have no text; the first {DOCUMENT_PICTURES} are shown]",
                read.pictures.len()
            );
        }
        Ok(out)
    }

    fn engineering(&self, path: &str) -> Result<String, String> {
        let text = self.text_file(path)?;
        om_harness_mcp::engineering::verify_manifest_json(text.as_bytes())
            .map(|report| String::from_utf8_lossy(&report).into_owned())
    }

    fn sitrep(&self, args: &Node) -> Result<String, String> {
        if args.get("objective").is_some() {
            self.desk.board.report(Sitrep::read(args)?)?;
        }
        Ok(self.desk.board.render())
    }

    fn qa(&self) -> Result<&Packet, String> {
        self.packet
            .as_ref()
            .filter(|p| p.role == Role::Qa)
            .ok_or_else(|| "only QA may do this".to_string())
    }

    fn run_check(&mut self) -> Result<workspace::Checked, String> {
        let packet = self.qa()?;
        let checked = workspace::check(
            &self.session,
            &packet.root,
            &self.workdir,
            &packet.check,
            self.limits.exec_timeout_sec,
        )?;
        self.checked = true;
        Ok(checked)
    }

    fn certify(&mut self, args: &Node) -> Result<String, String> {
        if !self.checked {
            return Err("call run_check first".to_string());
        }
        let name = self.qa()?.name.clone();
        let board = &self.desk.board;
        if board.package(&name).map(|p| p.state) != Some(State::Submitted) {
            return Err("your verdict on this package is filed already".to_string());
        }
        let yes = |key: &str| args.get(key).and_then(|m| m.value.as_bool()) == Some(true);
        let mut faults = texts(args, "findings");
        if !yes("genuine") {
            faults.push("QA does not certify that nothing in it is invented".to_string());
        }
        if !yes("integration") {
            faults.push("QA does not certify that it fits the real folder".to_string());
        }
        // The check is run once more: what is signed is what passed it.
        let checked = self.run_check()?;
        if !checked.passed {
            faults.push(checked.said);
        }
        let packet = self.qa()?;
        let board = &self.desk.board;
        if faults.is_empty() {
            let sums = workspace::sums(&self.session, &packet.root, &packet.owns)?;
            board.move_to(&name, State::Certified(sums))?;
            Ok("The package is certified. Call finish.".to_string())
        } else {
            board.move_to(&name, State::Returned(faults.clone()))?;
            Ok(format!(
                "The package goes back with these findings; call finish.\n- {}",
                faults.join("\n- ")
            ))
        }
    }

    fn file_findings(&self, args: &Node) -> Result<String, String> {
        let found = findings(args)?;
        let sums = workspace::sums(&self.session, "", &audited_files(&self.desk))?;
        let count = found.len();
        self.desk.board.audit(&sums, found)?;
        Ok(format!("{count} findings are filed. Call finish."))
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
            Kind::Delegate => delegate(&self.desk, args, self.ends),
            Kind::Audit => audit(&self.desk, args, self.ends),
            Kind::Integrate => workspace::integrate(
                &self.session,
                &self.desk.board,
                text("package")?,
                &self.workdir,
                self.limits.exec_timeout_sec,
            ),
            Kind::Sitrep => self.sitrep(args),
            Kind::Find => self.find(text("path")?, text("contains").ok()),
            Kind::Document => self.document(text("path")?),
            Kind::Engineering => self.engineering(text("path")?),
            Kind::RunCheck => self.run_check().map(|c| c.said),
            Kind::Certify => self.certify(args),
            Kind::FileFindings => self.file_findings(args),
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
        put(format!("{:?}", self.desk.settings.subagents).as_bytes());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_lead_has_a_shell_and_each_role_only_its_own_tools() {
        let of = |role| kinds(role, true, true, true, true);
        assert!(of(None).contains(&Kind::Bash));
        let lead = [
            Kind::Bash,
            Kind::Sitrep,
            Kind::Delegate,
            Kind::Integrate,
            Kind::Audit,
        ];
        for role in [Role::Engineer, Role::Qa, Role::Auditor] {
            let has = of(Some(role));
            assert!(!lead.iter().any(|k| has.contains(k)), "{role:?}");
            let writes = [Kind::Write, Kind::Edit].iter().any(|k| has.contains(k));
            assert_eq!(writes, role == Role::Engineer);
            assert_eq!(has.contains(&Kind::Certify), role == Role::Qa);
            assert_eq!(has.contains(&Kind::FileFindings), role == Role::Auditor);
        }
        // A lead alone has none of the brigade's.
        let solo = kinds(None, false, false, false, false);
        assert!(!solo.contains(&Kind::Sitrep) && solo.contains(&Kind::Bash));
    }
}
