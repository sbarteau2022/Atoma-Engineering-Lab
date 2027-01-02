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
//! | `graph` | `exec`: how the work hangs together ([`crate::context`]) and the code it touches ([`crate::code`]) |
//! | `sitrep`, `delegate`, `integrate`, `sign_off` | the lead's of a brigade ([`crate::board`], [`crate::delegate`], [`crate::workspace`]) |
//! | `survey`, `certify_givens` | the lead's: what the task's instructions state beside what its files state, and the auditor's own reading of each given ([`crate::certify`]) |
//! | `file_givens` | that auditor's |
//! | `run_program` | a subagent's: `exec` of one Python program it wrote, in its workspace ([`workspace::run`]) |
//! | `team` | the lead's: the agents at work, their use, and its orders ([`crate::team`]) |
//! | `run_check`, `certify` | QA's: the fixed check, and the verdict on the files |
//! | `file_findings` | the other signers' |
//!
//! Who is offered what is [`kinds`]. Only the lead has `bash`. Every path a
//! subagent names is a path of its own workspace ([`PleTools::place`]).
//!
//! A lead with a brigade that has filed no master report after [`GRACE`] calls
//! may read and not write until it has, and a deliverable that no package made
//! it is told to give out before it may write it itself. One that filed its
//! report and works on alone, for as many calls again or into the second
//! quarter of its time, is told to give the work out.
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

mod fields;
mod ingress;
use crate::board::{Finding, Seat, LEAD};
use crate::certify;
use crate::code;
use crate::context::Graph;
use crate::delegate::{books_of, delegate, sign_off, spreadsheet, unpackaged, LEAST_LEFT};
use crate::deliverables::{missing, quoted, Watch};
use crate::documents::SURVEY_WALL;
use crate::gate::REFUSALS;
use crate::givens::Reading;
use crate::mcp::{McpClient, Part};
use crate::meter::PARTS;
use crate::packet::{absolute, clip, within, Packet, Role, EDGES};
use crate::plan::Desk;
use crate::session::{Fault, Limits, Session};
use crate::team;
use crate::workspace;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use ingress::Call;
use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::ir::harness_loop::{ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget};
use om_harness::{sha256, tool_id, CallLimits, ToolTransport, TransportReply};
use om_ir::OmError;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Hashed first in the transport's identity.
pub const TOOLS_SCHEME: &str = "om-ple-tools-v10";
/// The calls a lead with a brigade may make before it has filed its report.
const GRACE: u32 = 12;
/// Calls a lone lead has for reading before it must file what its result is
/// held to, and how often it is turned back for that.
const READING: u32 = 20;
const TURNS: u32 = 3;
/// After so many calls, and again each half as many, a lone lead that has
/// handed in none of the files asked for is told so.
const FIRST_DRAFT: u32 = 60;
/// The place of a finding that says only that a signer did not verify something.
const UNVERIFIED: &str = "not verified";
/// The largest picture sent to a model, before base64.
pub const MAX_IMAGE_BYTES: usize = 3_700_000;
const IMAGE_LINE: &str = "[image sha256=";
const DEFAULT_EXEC_SEC: u64 = 120;
/// One command gets at most this share of the time left (one part in so
/// many), and never less than [`LEAST_EXEC_SEC`]. On a practice run a search
/// that tried every combination took 14 of 25 minutes in three calls, and no
/// file was handed in.
const EXEC_SHARE: u64 = 4;
const LEAST_EXEC_SEC: u64 = 20;
/// What a command of the lead gets once half the time is used and a file the
/// task asks for is still missing.
const MISSING_EXEC_SEC: u64 = 15;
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
/// The most of a graph one call shows.
const GRAPH_BYTES: usize = 16_000;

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

    pub(crate) fn put(&self, media: &str, bytes: &[u8]) -> String {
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
pub(crate) fn image_line(key: &str, media: &str, len: usize) -> String {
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
    Preflight,
    Candidate,
    Sitrep,
    Integrate,
    SignOff,
    Team,
    Graph,
    Library,
    Constraints,
    RunProgram,
    RunCheck,
    Certify,
    FileFindings,
    Survey,
    CertifyGivens,
    FileGivens,
    SecondRoute,
}

/// The tools of an agent: the lead's (`role` is `None`), or a subagent's. No
/// subagent has a shell, and each has only what its work asks for.
fn kinds(role: Option<Role>, team: bool, images: bool, readers: bool, apps: bool) -> Vec<Kind> {
    let mut out = match role {
        None => vec![
            Kind::Preflight,
            Kind::Bash,
            Kind::Read,
            Kind::Write,
            Kind::Edit,
            Kind::Calc,
        ],
        // The givens are read, not reckoned with a program; and one who is not
        // to know what was found is not shown the graph of the work.
        Some(Role::Reader) => {
            let mut out = vec![
                Kind::Read,
                Kind::Write,
                Kind::Edit,
                Kind::Calc,
                Kind::FileGivens,
            ];
            out.extend(readers.then_some(Kind::Document));
            out.extend(images.then_some(Kind::View));
            if apps {
                out.extend([Kind::McpFind, Kind::McpCall]);
            }
            return out;
        }
        // Nor is one who works the task again shown the work, or the
        // applications in which it was done.
        Some(Role::Second) => {
            let mut out = vec![
                Kind::Read,
                Kind::Write,
                Kind::Edit,
                Kind::Calc,
                Kind::RunProgram,
            ];
            out.extend(readers.then_some(Kind::Document));
            out.extend(images.then_some(Kind::View));
            return out;
        }
        // Whoever signs writes in its own scratch folder only.
        Some(_) => vec![
            Kind::Read,
            Kind::Write,
            Kind::Edit,
            Kind::Calc,
            Kind::RunProgram,
        ],
    };
    match role {
        Some(Role::Signer(Seat::Qa)) => out.extend([Kind::RunCheck, Kind::Certify]),
        Some(Role::Signer(_)) => out.push(Kind::FileFindings),
        _ => {}
    }
    // A subagent is told what it may read and need not look for it.
    if role.is_none() {
        out.push(Kind::Find);
    }
    out.push(Kind::Engineering);
    if readers {
        out.push(Kind::Document);
    }
    if images {
        out.push(Kind::View);
    }
    if apps {
        out.extend([Kind::McpFind, Kind::McpCall]);
    }
    out.push(Kind::Graph);
    if role.is_none() && team {
        out.extend(readers.then_some(Kind::Survey));
        out.extend([
            Kind::Sitrep,
            Kind::CertifyGivens,
            Kind::Delegate,
            Kind::Team,
            Kind::Integrate,
            Kind::SignOff,
        ]);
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

/// What an agent may use, part by part.
fn allocation(description: &str) -> ParamDecl {
    let props =
        PARTS.map(|(name, lo, hi, about)| param(name, ParamType::Int { lo, hi }, false, about));
    let ty = ParamType::Object {
        props: props.to_vec(),
    };
    param("allocation", ty, false, description)
}

const LONG: u32 = 1 << 20;
/// The seconds one command may take where the endpoint forgets a prefix after
/// five minutes: the whole of it is then written and paid for anew.
const LONGEST_WAIT: u64 = 240;
const PATH: &str = "The file's path, absolute or relative to the task's working directory.";

fn offer(kind: Kind, limits: &Limits, subagents: u32, packet: Option<&Packet>) -> ToolOffer {
    let child = packet.is_some();
    let seconds = packet.map_or(0, |p| p.allocation.program_seconds);
    let limit = format!("Seconds before it is stopped, with all it started; {seconds}, the most there are, when left out.");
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
Each of `lines` is a given (a value read from a document: document, clause, quote; for a lead alone a script looks it up), a line (a formula over earlier names; its only bare numbers are 0, 1, 2 and whole powers, so any other number is a given with a source) or a recheck (the same quantity reached another way: the first formula reordered or padded is refused; it must agree, or give `within`, a fraction to 0.1, with `because`). \
Units are carried and must agree; `unit` converts the result. sqrt, exp, ln, log10, sin, cos, tan, asin, acos, atan (angles in rad), abs, min, max, floor, ceil and pi are known; interp(x, x0, y0, x1, y1) reads between two rows of a table; ** is a power. \
A line is computed until a recheck agrees, then recomputed. Run open before you hand in: it lists what has no second route yet, or one that rests on an unchecked line. A correction gets a new name.",
            vec![
                param("action", ParamType::StrEnum { values: vec![b"run".to_vec(), b"show".to_vec(), b"open".to_vec(), b"export".to_vec()] }, true, "run adds lines; show prints lines with value, unit, state and formula or source; open lists what may not be used yet; export writes the workbooks as an Excel file (.xlsx) at `to`, every number a live formula beside its source."),
                param("book", text(4096), true, if child {
                    "The workbook file: /scratch/workbook.jsonl, made on the first run. Keep to one. Those under /workbook, where there are any, can only be shown."
                } else {
                    "The workbook file: /tmp/workbook.jsonl, made on the first run. Keep to one."
                }),
                param(
                    "lines",
                    ParamType::Array {
                        items: Box::new(ParamType::UncheckedObject),
                        items_description: b"One given, line or recheck. Units: m um mm cm km ft in yd mi sf sy acre ha cf cy gal L s ms min hr day Hz gpm cfm cfs fps mph g kg t lbm K N kN MN lb lbf kip plf klf Pa kPa MPa GPa bar atm psf ksf psi ksi pcf W kW MW VA kVA MVA var kvar Mvar hp J kJ MJ Wh kWh MWh Btu A mA kA V kV ohm rad deg pct, joined with * / ^ (lb/ft, m^4); another name is a unit of its own kind, and the report says so.".to_vec(),
                        min_items: 0,
                        max_items: 200,
                    },
                    false,
                    "For run, in order; the first refused stops the run, those before it stay. Forms: {\"given\":\"q\",\"value\":\"250\",\"unit\":\"psf\",\"document\":\"loads.csv\",\"clause\":\"line 2\",\"quote\":\"roof,250\"}, {\"line\":\"P\",\"formula\":\"(q + f) * s**2\",\"unit\":\"lb\",\"why\":\"load on one post\"}, {\"recheck\":\"P\",\"formula\":\"q*s*s + f*s*s\"}.",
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
                param("to", text(4096), false, "For export: the .xlsx file to write. Do this where the task asks for a computation workbook or spreadsheet of the calculations."),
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
            "Read a document (pdf, xlsx, xlsm, docx, pptx, dxf, ifc, FCStd, csv, eml, md, txt; of a zip, the files it holds and whether each opens) with every line, cell or building element and its place (page, sheet and cell, layer, element id). Shows its revision marks and what could not be read first; the whole text is also written to a file. A page with no text is shown as a picture when you can look at pictures.",
            vec![param("path", text(4096), true, PATH)],
        ),
        Kind::Engineering => (
            "engineering_verify",
            "Check an engineering manifest (a JSON file) for overlapping boxes, clearances, broken routes and flows that do not balance. It is one object: units (mm, m, in or ft); components [{id, source, box {x, y, z, dx, dy, dz}}]; connections [{id, from, to}]; and, where they apply, clearances [{a, b, axis, min}], required_routes [{from, to}], junctions [component ids], states [{time, flows {connection id: number}}] with time_unit and flow_unit. Checks declared data only. Alternatively pass path example:feeder (also cooling, tank, vessel, pipe, wall, basin, frame, lateral, footing) for a ple-scenario/1 template with made-up values, then pass a JSON case path with your sourced givens, systems, scenarios, required_events, limits and independent estimates. Only pass clears declared checks. Resolve fail or review before optimizing.",
            vec![param("path", text(4096), true, PATH)],
        ),
        Kind::Candidate => (
            "candidate",
            "Keep a checked ZIP before optimizing. Minimize/maximize retains strict improvements on the same calc rule after verifying declared evidence. Restore explicitly replaces the current ZIP with the retained bytes. Revalidate after restoring.",
            vec![
                param("action",one_of(&["minimize","maximize","restore"]),true,"How to compare, or restore the kept design."),
                param("line",text(128),false,"Required for comparison. Rechecked objective calc line with a met evidence rule quoting a ZIP member."),
                param("path",text(4096),true,"Exact requested ZIP path."),
            ],
        ),
        Kind::Preflight => (
            "preflight",
            "Read-only review of current deliverables, workbook checks, requirement coverage and unresolved findings. Resolve blockers before optimizing. This cannot certify engineering correctness.",
            vec![],
        ),
        Kind::Sitrep => (
            "sitrep",
            "File the master situation report, the record the whole brigade works from; each call replaces the last, so give it whole. With no objective it shows the report as it stands, with every package and audit finding. A given is a value read from a source or worked in calc, never assumed. It is a claim until certify_givens has certified it; filed again unchanged it stays certified.",
            vec![
                param("conflicts", list(ParamType::Object { props: vec![
                    param("about", text(1024), true, "What they disagree on."),
                    param("because", text(1024), true, "Why this one governs."),
                    param("governs", text(1024), true, "The source and value that govern."),
                    param("superseded", text(1024), true, "The source and value set aside."),
                ]}, "Two sources that disagree.", 64), false, "Sources that disagree and which one governs: revisions, addenda, notes against tables."),
                param("decisions", list(text(2048), "One decision with its reason.", 64), false, "What you decided."),
                param("environment", text(4096), false, "Languages, programs and versions in the container, units and conventions."),
                param("evidence", list(ParamType::Object { props: vec![
                    param("given", text(128), false, "Name of the governing SITREP given. Re-read and independently certify it."),
                    param("quote", text(1024), true, "Exact distinctive excerpt from the current output or application readback. Include the decision. For a rule include the exact signed result followed by its unit."),
                    param("requirement", text(64), true, "Existing requirement id."),
                    param("rule", text(512), false, "Optional rechecked calc result and bound, e.g. load <= $capacity A or gap between 3 5 mm. Its truth must agree with met or unmet."),
                    param("status", one_of(&["met","unmet","open"]), true, "Disposition of this requirement in the delivery."),
                    param("target", text(4096), true, "Tracked path, archive.zip!member, final for finish summary, or mcp:SERVER/TOOL for latest successful application readback on that server."),
                ]}, "One requirement linked to delivered evidence.", 200), false, "Link each requirement to evidence after drafting. Claims are checked against current outputs. Include all links on each refile."),
                param("failed", list(text(2048), "One approach and why it failed.", 64), false, "Approaches that did not work."),
                param("givens", list(ParamType::Object { props: vec![
                    param("because", text(1024), false, "Why this value and source, where another document or the task's instructions say something else. Needed there, and to settle one the auditor reads another way."),
                    param("claim", text(16), false, "The number of the claim of the task's instructions it answers, as survey gave it: C3."),
                    param("document", text(1024), true, "The file it was read from; brief for the task's instructions, calc for a line of your workbook, application for the task's own applications, standard for a code that is not among the files."),
                    param("name", text(128), true, "Its name."),
                    param("place", text(1024), true, "Where in it: page, sheet and cell, line, clause; for calc the line's name."),
                    param("quote", text(1024), false, "The words of the document that hold the value, copied exactly from one line or cell. Needed for a file and for the brief."),
                    param("unit", text(64), false, "Its unit; left out where it has none."),
                    param("value", text(1024), true, "The number alone as its source writes it, or the text (a date, a revision, an edition, a grade such as C30/37). A range is two givens."),
                    param("what", text(1024), true, "What it is, so that one who has not seen the value finds the same: the item, the case, the row and column meant. Never the value itself."),
                ]}, "One given.", 200), false, "Values the work rests on, each with its unit and the exact words of its source."),
                param("limit_reviews", list(ParamType::Object { props: vec![
                    param("because",text(512),true,"Why the source governs, is excluded or needs review."),
                    param("key", text(26),true,"The L- key from the current survey or graph."),
                    param("requirement",text(64),false,"Existing requirement id for linked only."),
                    param("status",one_of(&["linked","excluded","open"]),true,"Linked to a requirement, excluded with reason, or unresolved."),
                ]},"One disposition.",96),false,"Account for candidate limits. A link does not certify a given or pass a check."),
                param("objective", text(8192), false, "The full scope: what is to be delivered and for what."),
                param("open", list(text(2048), "One question.", 64), false, "What is not settled."),
                param("requirements", list(ParamType::Object { props: vec![
                    param("check", text(1024), true, "For JSON with FIELD, unit, source and Boolean accepted use [FILE.json::]FIELD <- LINE >= LIMIT UNIT (also <=, <, >, ==, between LOW HIGH, == CENTER +/- WIDTH). Name a rechecked calc formula and use $given for certified bounds in matching units. All checks must hold for accepted=true. Match input names and paths in calc and SITREP. Multiple source paths require an array allowed by the task."),
                    param("id", text(64), true, "A short id, for example R1."),
                    param("text", text(2048), true, "What the result must meet."),
                ]}, "One requirement.", 200), false, "Every requirement of the task: each result asked for with its unit and tolerance, deliverables, formats, limits, criteria."),
            ],
        ),
        Kind::Survey => (
            "survey",
            "Set every value, date, revision and code edition that the task's instructions state beside what the project's files say of it, by a script. Call it once, before the first sitrep. Answer each contradicted claim with a given. Review candidate limits against governing documents before declaring checks. Candidates alone are never certified. It ties things together by their words, so go to the places it names before you decide; it does not see what stands in a picture.",
            vec![param("also", list(text(4096), "A file.", 60), false, "Documents outside the working directory that the task names.")],
        ),
        Kind::CertifyGivens => (
            "certify_givens",
            "Certify the givens of the master report before anything is built on them. A script finds each quote in its source; then the auditor finds each value again from the sources, told what to find and not what you found, and the script compares. Needed before delegate, and again for each given that is new or changed.",
            vec![minutes("The time it may take. At most two thirds of your own time left is given.")],
        ),
        Kind::SecondRoute => (
            "second_route",
            "Have the whole task worked again by an engineer who gets the task and its files and sees nothing of your work, and wait for it. A script then compares its values with those in your JSON files, including explicitly listed JSON members of ZIPs, and lists what differs, with its report of the inputs it used. It can be used once: call it when a first complete version stands, with time left to settle what differs.",
            vec![minutes("The time it may take. At most three fifths of your own time left is given.")],
        ),
        Kind::FileGivens => (
            "file_givens",
            "File what you read: one reading for each given of your report, all in one call. The quote of each is looked up in its document; one that is not there is refused.",
            vec![param("readings", list(ParamType::Object { props: vec![
                param("conflict", text(1024), false, "Needed where you read the value in no project file: what a project document states for the same thing, its value and the document (24 h in requirements.docx), whichever you think governs; none where no document states another."),
                param("document", text(1024), false, "The file it stands in; brief for the task's instructions, calc for a line of your workbook, application for the task's own applications, standard for a code that is not among the files."),
                param("doubts", text(2048), false, "What speaks for another value: another document, revision or reading. Where you found none, where you looked."),
                param("name", text(128), true, "The given's name, as your report has it."),
                param("place", text(1024), false, "Where in it: page, sheet and cell, line, clause."),
                param("quote", text(1024), false, "The words of the document that hold the value, copied exactly from one line or cell."),
                param("unit", text(64), false, "Its unit; left out where it has none."),
                param("value", text(1024), false, "The number alone as its source writes it, or the text (a grade such as C30/37 whole, with no unit). Left out where you found none."),
            ]}, "One reading.", 200), true, "The readings.")],
        ),
        Kind::Integrate => (
            "integrate",
            "Put one certified package in the real folder. Its check runs first on a copy of that folder with the package in it; if it fails there, the package is handed back and the real folder is not touched.",
            vec![param("package", text(40), true, "The package's name.")],
        ),
        Kind::SignOff => (
            "sign_off",
            "Have the adversarial auditor and QA read the whole result as it is now against the task and the master report, each on a copy of its own, and sign it or file what is wrong. Call it when every package is integrated and wired together. Needed before finish, and again after any change to the files.",
            vec![
                param("also", list(one_of(&["security_compliance", "staff_engineer"]), "A seat.", 2), false, "Who else must sign: security_compliance where there is a service, account or safety code; staff_engineer where several disciplines meet."),
                minutes("The time it may take. At most two thirds of your own time left is given."),
            ],
        ),
        Kind::Graph => (
            "graph",
            "Show how the work hangs together. context: the objective, givens, requirements, packages, files, calculated lines and findings, each with an id and what it rests on. code: the functions and classes of the program files, what each calls and is called by (static links or unresolved names, never proof of execution), and the files they read and write.",
            vec![
                param("about", text(256), false, "Code name or impact:NAME, impact:PATH:NAME or impact:file:INPUT for callers and literal file dependencies to recheck (64 symbols). For context use %id, @structural tile, name or words. Text matches are leads only. Context follows dependencies up to four hops."),
                param("of", one_of(&["code", "context"]), true, "Which graph."),
            ],
        ),
        Kind::Library => (
            "library",
            "Search a small library of public engineering manuals and short practice notes (civil, structural, electrical, mechanical) by words. Ask it how a kind of check or document is done, before you start that part and when a method is in doubt. Each passage has an @ address; give it as the query to read what stands before and after. It holds nothing of this project: the task's documents govern.",
            vec![
                param("domain", one_of(&crate::library::DOMAINS), false, "Only this field, when given."),
                param("query", text(400), true, "Three to ten words of the subject, as a manual would put them."),
            ],
        ),
        Kind::Constraints => (
            "constraints",
            "Keep the hard constraints of the task: every limit, capacity, criterion, fixed value and prohibition the result is held to, from every governing source. File them as you read, before you design, several in one call. A script looks for each quote in its document and refuses one that is not there. The list is shown to you again whenever older messages leave your context, and it is what a register of requirements is written from. An entry of an id already filed takes its place; to change only how one stands give id, state and shown_by. With no entries it shows the list.",
            vec![param("entries", list(ParamType::Object { props: vec![
                param("clause", text(256), false, "The clause, note, table, cell or property, as the document numbers or names it."),
                param("document", text(1024), false, "The file it stands in; brief for the task's instructions."),
                param("id", text(32), true, "A short id, for example H1."),
                param("quote", text(1024), false, "The words that hold the value, copied exactly from one line or cell."),
                param("rule", text(512), false, "What must hold, of what, in which case: at most, at least, equal to, not allowed."),
                param("shown_by", text(512), false, "For met or unmet: the calc line, or the file and place, and the result with its margin. For void: why it does not apply."),
                param("state", one_of(&crate::constraints::STATES), false, "How it stands now; open when left out."),
                param("unit", text(64), false, "Its unit, if any."),
                param("value", text(256), false, "The number alone as the source writes it, or the word or name it sets."),
            ]}, "One constraint.", 60), false, "New or changed entries.")],
        ),
        Kind::RunProgram => (
            "run_program",
            "Run a Python program you wrote, in your copy of the working directory: name files relative to it. The folder /scratch is $HOME there; a file you wrote at /scratch/x.py is run by that path. Nothing it writes leaves your workspace. The result starts with its exit code and ends with the end of its output.",
            vec![
                param("args", list(text(4096), "One argument.", 32), false, "Its arguments, given as they are."),
                param("path", text(4096), true, "The .py file."),
                param(
                    "timeout_sec",
                    ParamType::Int { lo: 1, hi: exec_max },
                    false,
                    &limit,
                ),
            ],
        ),
        Kind::RunCheck => (
            "run_check",
            "Run the fixed check on the files you sign, in your workspace.",
            Vec::new(),
        ),
        Kind::Certify => (
            "certify",
            "File your verdict on the files, after run_check. They are signed only if both answers are true, there is no finding, you left nothing unverified and the check passed; otherwise they go back with your findings.",
            vec![
                param("findings", list(text(2048), "One fault: the file and place, what is wrong, and the evidence.", 64), true, "What must be put right. Empty only if there is nothing."),
                param("genuine", ParamType::Bool, true, "Whether everything is worked or read from the task's inputs: no invented data, placeholder, unfinished part or hard-coded result."),
                param("integration", ParamType::Bool, true, "Whether the files fit the real folder as they are: paths, formats, names, units and what they rest on."),
                param("unverified", list(text(1024), "One result: its name, and why you could not work it.", 200), true, "Every result in the files that you did not work again yourself from the sources and find the same: one a line. It goes back as not verified. Empty only if you did work them all."),
            ],
        ),
        Kind::FileFindings => (
            "file_findings",
            "Sign the files or say what is wrong with them: file all your findings in one call. An empty list, or one with nothing open but minor ones, is your signature, if you left nothing unverified. Repeat every earlier finding of yours with its status now.",
            vec![param("findings", list(ParamType::Object { props: vec![
                param("evidence", text(4096), true, "What shows it: the source's place and value against the file's."),
                param("id", text(64), true, "A short id, for example F1; keep it when the finding is repeated."),
                param("place", text(1024), true, "The file and place."),
                param("severity", one_of(&["blocking", "major", "minor"]), true, "blocking: the result is wrong or missing; major: it would mislead or fail a criterion; minor: the rest."),
                param("status", one_of(&["open", "closed"]), true, "closed only when the files show it is put right."),
                param("what", text(4096), true, "What is wrong."),
            ]}, "One finding.", 100), true, "The findings."),
            param("unverified", list(text(1024), "One result: its name, and why you could not work it.", 200), true, "Every result in the files that you did not work again yourself from the sources and find the same: one a line. It goes back as not verified. Empty only if you did work them all."),],
        ),
        Kind::Team => (
            "team",
            "The agents at work for you, after delegate, sign_off or certify_givens returned before they were done. Every answer shows what each has used of its allocation, how its programs went and when it last wrote a file of its package. Until all are done you can read, and change nothing.",
            vec![
                param("action", one_of(&["restart", "stop", "wait"]), true, "wait: all go on. stop: end one package. restart: end its agent and start it again in the same workspace, at most twice."),
                allocation("For restart: what the new agent may use, where it differs from before."),
                param("instruction", text(8192), false, "For restart: what to do another way, from what you saw in its workspace. It stands first in the new agent's report."),
                param("package", text(40), false, "For stop and restart: the package's name, whole-result for those who read the whole, or givens for the auditor who reads those."),
            ],
        ),
        Kind::Delegate => {
            let mut props = vec![
                allocation("What each agent on it may use in one round. One that is over it is stopped and you are told. No agent is told of it, so do not write it in the brief."),
                param("brief", text(32_768), true, "What to do, the output files with their exact format, and what is out of scope. The engineer sees this, the objective, and the givens, inputs and requirements you name; nothing else of the task."),
                param("check", text(8192), false, "The command that decides whether the package can be handed in; needed when it owns files. It runs with bash in the package's copy of the working directory; a path of the working directory in it, relative or whole, means that copy. Write paths plainly, and a program of more than a line as a here-document (python3 - <<'EOF', its lines, EOF alone on a line), where no quote is escaped. It must fail when the files are wrong. If the package is a program that makes a file, have the check run it first."),
            ];
            props.extend(EDGES.map(|(key, about)| param(key, text(4096), true, about)));
            props.extend([
                param("givens", list(text(128), "A given's name.", 200), false, "The givens of the master report it rests on. One that is not there, or not certified, is refused; so is a brief that repeats a value of the task's instructions that none of these covers."),
                param("name", text(40), true, "A short name: letters, digits, - and _. A returned package is given out again under its name."),
                param("needs", list(text(40), "A package's name.", 32), false, "Packages that must be integrated before this one starts. Include every producer of a copied input. Never schedule a reader alongside its writer."),
                param("owns", list(text(4096), "A file, or a directory with all it holds.", 64), true, "The only paths it may write. No two packets may share one. Empty for work that only reports."),
                param("quality_gates", list(text(1024), "One gate.", 32), false, "What those who sign must find true besides the check, for example a tolerance, a drawing standard, a second method that agrees."),
                param("reads", list(text(4096), "A file or folder.", 64), true, "The inputs it rests on, which must exist. Its workspace holds a copy of the working directory; an input elsewhere is there only if named here."),
                param("requirements", list(text(64), "A requirement's id.", 200), true, "The requirements of the master report it must meet."),
                param("role", one_of(&["security_compliance", "senior_engineer", "software_engineer", "staff_engineer"]), true, "Who does it: software_engineer for programs, data and file formats; senior_engineer for engineering design and numbers; staff_engineer where disciplines meet; security_compliance for services, accounts and safety codes."),
                param("signoffs", list(one_of(&["adversarial_auditor", "qa_engineer", "security_compliance", "staff_engineer"]), "A seat.", 4), false, "Who must sign it before you get it. The adversarial auditor and QA when left out, as most packages need."),
                param("signoffs_why", text(1024), false, "Why the auditor or QA is not needed. Without it neither can be left out."),
                param("uses_applications", ParamType::Bool, false, "Whether it needs the task's own applications."),
            ]);
            (
                "delegate",
                "Give scoped packages to engineers who work at the same time, each locked in a workspace of its own, and wait for them. It also returns when an agent has used up its allocation or seems to go in circles; then use team. When a package is handed in its check is run, and those who must sign it read it; what they find goes back to its engineer, for up to three rounds. Only what all of them signed comes to you certified, and nothing reaches the real folder until you integrate it.",
                vec![
                    minutes("The time each package may take, its rounds and signatures included. At most two thirds of your own time left is given."),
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
pub struct For {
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
    /// What the check gave, once this run has run it.
    checked: Option<workspace::Checked>,
    /// Calls made, and how often a deliverable was sent to the brigade instead.
    calls: u32,
    /// Times turned back for filing no hard constraint.
    turned_back: u32,
    sent_out: u32,
    /// Commands the lead ran with nothing given out, and how often it was
    /// told so.
    invited: bool,
    alone: u32,
    told: u32,
    started: Instant,
}

impl PleTools {
    pub fn new(
        session: Session,
        limits: Limits,
        workdir: &str,
        mcp: Vec<McpClient>,
        seat: For,
    ) -> Result<PleTools, String> {
        let For {
            images,
            ends,
            packet,
            desk,
            watch,
        } = seat;
        let subagents = desk.settings.subagents;
        let mut kinds = kinds(
            packet.as_ref().map(|p| p.role),
            subagents > 0,
            images,
            desk.settings.readers.is_some(),
            !mcp.is_empty(),
        );
        if packet.is_none()
            && subagents > 0
            && desk.settings.readers.is_some()
            && desk
                .deliverables
                .iter()
                .any(|p| p.to_ascii_lowercase().ends_with(".zip"))
        {
            kinds.push(Kind::Candidate);
        }
        // The list of a lead that designs itself. A lead that gives the work out
        // keeps its master report, which its engineers and signers are shown.
        if packet.is_none() && (subagents == 0 || desk.settings.adaptive) {
            kinds.push(Kind::Constraints);
        }
        // Those who make the work. Who reads or signs it goes by the project.
        if desk.settings.library.is_some()
            && packet.as_ref().is_none_or(|p| p.role == Role::Engineer)
        {
            kinds.push(Kind::Library);
        }
        if packet.is_none() && (crate::second::wanted(&desk) || crate::second::adaptive(&desk)) {
            kinds.push(Kind::SecondRoute);
        }
        let mut offers = Vec::new();
        for kind in kinds {
            let offer = offer(kind, &limits, subagents, packet.as_ref());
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
            checked: None,
            calls: 0,
            turned_back: 0,
            sent_out: 0,
            invited: false,
            alone: 0,
            told: 0,
            started: Instant::now(),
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
                Kind::Delegate
                | Kind::SignOff
                | Kind::Team
                | Kind::CertifyGivens
                | Kind::SecondRoute => 86_400_000,
                Kind::Survey => one.max(SURVEY_WALL.as_millis() as u64 + 300_000),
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

    /// The seconds a command gets that asked for `asked`, and what is said if
    /// it is stopped there.
    fn share(&self, asked: Option<i64>) -> (u64, String) {
        let now = Instant::now();
        let left = self.ends.saturating_duration_since(now);
        let quarter = (left.as_secs() / EXEC_SHARE).max(LEAST_EXEC_SEC);
        let mut most = quarter.min(self.limits.exec_timeout_sec);
        let mut why = "one command may take a quarter of the time left";
        if self.desk.settings.cache_marks && most > LONGEST_WAIT {
            most = LONGEST_WAIT;
            why = "one command may take four minutes here";
        }
        let late = left < (self.ends - self.started) / 2;
        if late && self.packet.is_none() {
            let missing = missing(&self.desk.session, &self.desk.standing());
            if missing.is_ok_and(|m| !m.is_empty()) {
                most = most.min(MISSING_EXEC_SEC);
                why = "half the time is used and a file the task asks for is still missing. Write its first complete version now; after that commands get more time";
            }
        }
        let asked = asked
            .and_then(|t| u64::try_from(t).ok())
            .unwrap_or(DEFAULT_EXEC_SEC)
            .max(1);
        if asked <= most {
            return (asked, String::new());
        }
        let instead = if self.packet.is_none() {
            ", or run it in the background with its output in a file"
        } else {
            ""
        };
        (
            most,
            format!(": {why}. Make it faster, try fewer cases{instead}"),
        )
    }

    fn bash(&self, command: &str, timeout: Option<i64>) -> Result<String, String> {
        let (timeout, why) = self.share(timeout);
        let ran = self.session.exec(command, timeout).map_err(words)?;
        let mut out = format!("exit_code={}{}", ran.exit_code, self.time_left());
        if ran.timed_out {
            let _ = write!(out, " (stopped after {timeout} s{why})");
        }
        if ran.truncated {
            out.push_str(" (the middle of a long output was cut)");
        }
        out.push('\n');
        out.push_str(&ran.output);
        Ok(out)
    }

    /// The path as the agent means it: of its workspace, for a subagent.
    fn named(&self, path: &str) -> String {
        match &self.packet {
            Some(packet) => packet.named(&self.workdir, path),
            None => absolute(&self.workdir, path),
        }
    }

    /// Where a path is on the disk. A subagent has none outside its workspace,
    /// also not by a link.
    fn place(&self, path: &str) -> Result<String, String> {
        match &self.packet {
            Some(packet) => {
                let placed = packet.place(&self.named(path));
                workspace::inside(&self.session, &packet.root, &placed)
                    .map_err(|e| format!("{path}: {e}"))?;
                Ok(placed)
            }
            None => Ok(path.to_string()),
        }
    }

    /// The whole of a text file, or why it is not one.
    fn text_file(&self, path: &str) -> Result<String, String> {
        let file = self.session.read_file(&self.place(path)?).map_err(words)?;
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

    /// Notes that a file of the package was written.
    fn wrote(&self, path: &str) {
        if let (Some(packet), Some(meter)) = (&self.packet, self.session.meter()) {
            if packet.owned(&self.named(path)) {
                meter.wrote();
            }
        }
    }

    fn write(&self, path: &str, content: &str) -> Result<String, String> {
        if let Some(packet) = &self.packet {
            if !packet.may_write(&self.named(path)) {
                return Err(format!(
                    "{path} is not yours to write; you may write {}. Say in your report what should change there",
                    packet.writes()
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
            .write_file(&self.place(path)?, content.as_bytes())
            .map_err(words)?;
        self.wrote(path);
        Ok(format!("wrote {} bytes to {path}", content.len()))
    }

    /// One call of the calculator (packet CALC-1) over a workbook file in
    /// the task's container. The numbers are worked here, in om-calc.
    /// [`Self::calc`], where the lead works alone with each given looked up in
    /// its document first ([`crate::grounds`]). With a brigade it is the
    /// master report whose givens are certified.
    fn grounded(
        &self,
        action: om_calc::Action,
        book: &str,
        entries: &[om_calc::Entry],
        names: &[String],
        bases: &[Option<crate::grounds::Basis>],
    ) -> Result<String, String> {
        if action != om_calc::Action::Run || self.packet.is_some() || self.desk.brigade() {
            let mut entries = entries.to_vec();
            for (entry, basis) in entries.iter_mut().zip(bases) {
                if let (None, Some(basis)) = (&entry.source, basis) {
                    entry.source = Some(basis.words());
                }
            }
            return self.calc(action, book, &entries, names);
        }
        let crate::grounds::Admitted {
            entries,
            grounds,
            notes,
            refused,
            waiting,
        } = crate::grounds::admit(&self.desk, entries, bases);
        let mut worked = Ok(String::new());
        let mut moved = Vec::new();
        if !entries.is_empty() || refused.is_empty() {
            worked = self.calc(action, book, &entries, names);
            // Only what the workbook took: a value it refused is not in use.
            moved = crate::grounds::keep(&self.desk, &self.named(book), grounds)?;
        }
        let fine = worked.is_ok() && refused.is_empty();
        let mut said = worked.unwrap_or_else(|why| why);
        for note in notes {
            said.push_str(&format!("\nnote: {note}"));
        }
        if !moved.is_empty() {
            said.push_str(&format!(
                "\nnote: what these rest on is changed as you gave it, and nothing more is to be done for it: {}",
                moved.join(", ")
            ));
        }
        for why in &refused {
            said.push_str(&format!("\nrefused: {why}"));
        }
        if !waiting.is_empty() {
            said.push_str(&format!(
                "\nnot entered, for they read a refused given: {}. Send these again with it; the rest need not be sent again.",
                waiting.join(", ")
            ));
        }
        if fine {
            Ok(said)
        } else {
            Err(said.trim().to_string())
        }
    }

    fn calc(
        &self,
        action: om_calc::Action,
        book: &str,
        entries: &[om_calc::Entry],
        names: &[String],
    ) -> Result<String, String> {
        if action == om_calc::Action::Run && entries.is_empty() {
            return Err("run needs lines".to_string());
        }
        let placed = self.place(book)?;
        let text = match self.session.read_file(&placed) {
            Ok(file) if file.truncated => {
                return Err(format!(
                    "the workbook {book} is over the read bound; start a new one"
                ))
            }
            Ok(file) => String::from_utf8(file.bytes)
                .map_err(|_| format!("the workbook {book} is not UTF-8 text"))?,
            Err(Fault::Refused(why)) => {
                let probe = format!("[ -e {} ] && echo yes || echo no", quoted(&placed));
                match self.session.exec(&probe, 30).map_err(words)?.output.trim() {
                    "no" if action == om_calc::Action::Run => String::new(),
                    "no" => return Err(format!("there is no workbook {book} yet")),
                    _ => return Err(format!("the workbook {book} cannot be read: {why}")),
                }
            }
            Err(e) => return Err(words(e)),
        };
        let (after, report) =
            om_calc::call(&text, action, entries, names).map_err(|e| format!("refused: {e}"))?;
        if after != text {
            self.write(book, &after)?;
            let agent = self.packet.as_ref().map_or(LEAD.into(), Packet::agent);
            self.desk.board.book(&agent, &self.named(book), &after);
            // A signer's own reckoning does not stand for the work's.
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

    /// Writes the calculator's workbooks as one spreadsheet of live formulas.
    fn export(&self, to: &str) -> Result<String, String> {
        if !to.ends_with(".xlsx") {
            return Err(format!("{to} is not an .xlsx file"));
        }
        let agent = match &self.packet {
            None => LEAD.to_string(),
            Some(p) if p.role != Role::Engineer => {
                return Err("nothing you work is handed in; sign or file with your tool".to_string())
            }
            Some(p) if !p.may_write(&self.named(to)) => {
                return Err(format!(
                    "{to} is not yours to write; you may write {}",
                    p.writes()
                ))
            }
            Some(p) => p.agent(),
        };
        let (bytes, sum) = spreadsheet(&self.desk, &agent)?;
        if bytes.len() as u64 > self.limits.max_write_bytes {
            return Err(format!(
                "the spreadsheet is {} bytes, over the bound of {}",
                bytes.len(),
                self.limits.max_write_bytes
            ));
        }
        self.session
            .write_file(&self.place(to)?, &bytes)
            .map_err(words)?;
        self.wrote(to);
        self.desk.board.export(&self.named(to), &agent, &sum)?;
        let books = books_of(&self.desk, &agent)?;
        let open: usize = books.iter().map(|(_, b)| b.open().len()).sum();
        Ok(format!(
            "wrote {} bytes to {to}: {} workbooks, {} lines, {open} of them marked as not to be used yet, and the rechecks, all as live formulas. Export again after any later line; do not change the file by hand",
            bytes.len(),
            books.len(),
            books.iter().map(|(_, b)| b.names().len()).sum::<usize>(),
        ))
    }

    fn edit(&self, path: &str, old: &str, new: &str) -> Result<String, String> {
        if old.is_empty() {
            return Err("the old text is empty".to_string());
        }
        let text = self.text_file(path)?;
        // Every place it begins at, those that overlap too.
        let (mut places, mut from) = (0, 0);
        while let Some(at) = text[from..].find(old) {
            places += 1;
            from += at;
            from += text[from..].chars().next().map_or(1, char::len_utf8);
        }
        match places {
            1 => {
                self.write(path, &text.replacen(old, new, 1))?;
                let before = text.split(old).next().unwrap_or("");
                let line = before.matches('\n').count() + 1;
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
        let file = self.session.read_file(&self.place(path)?).map_err(words)?;
        if file.truncated {
            return Err(format!(
                "{path} is {} bytes, too long to read whole; make it smaller first",
                file.size
            ));
        }
        self.shelve(path, &file.bytes)
    }

    /// One fixed command over a folder.
    fn find(&self, path: &str, contains: Option<&str>) -> Result<String, String> {
        let whole = self.named(path);
        let (root, at) = match &self.packet {
            Some(packet) => (packet.root.as_str(), self.place(path)?),
            None => ("", whole.clone()),
        };
        let command = match contains {
            None => format!("find {} -type f | LC_ALL=C sort", quoted(&at)),
            Some(text) => format!(
                "grep -rIHn -F -e {} {} | cut -c1-400",
                quoted(text),
                quoted(&at)
            ),
        };
        let ran = self
            .session
            .exec(&format!("{command} | head -n {}", FOUND_LINES + 1), 120)
            .map_err(words)?;
        let mut lines: Vec<&str> = ran
            .output
            .lines()
            .map(|l| l.strip_prefix(root).unwrap_or(l))
            .collect();
        // As the command tool says it.
        let mut how = String::new();
        if ran.exit_code != 0 {
            let _ = write!(how, " exit_code={}", ran.exit_code);
        }
        if ran.timed_out {
            how.push_str(" (stopped after 120 s: the search is not complete)");
        }
        if ran.truncated {
            how.push_str(" (the middle of a long output was cut)");
        }
        if lines.is_empty() {
            return Err(format!("nothing found in {whole}{how}"));
        }
        let more = lines.len() > FOUND_LINES;
        lines.truncate(FOUND_LINES);
        let mut out = lines.join("\n");
        if !how.is_empty() {
            let _ = write!(out, "\n[{}]", how.trim_start());
        }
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
        let whole = self.session.read_whole(&self.place(path)?);
        let file = whole.map_err(|e| format!("{path}: {}", words(e)))?;
        if file.truncated {
            return Err(format!("{path} is {} bytes, too long to read", file.size));
        }
        let name = path.rsplit('/').next().unwrap_or(path);
        let key = sha256(&file.bytes).to_string();
        let number = self
            .desk
            .documents
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = self.desk.records.join(format!("document-{number}"));
        let read = readers.read(
            &dir,
            name,
            &file.bytes,
            self.session.deadline.unwrap_or(self.ends),
        );
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            self.session.log(&format!("om-ple: {}: {e}", dir.display()));
        }
        let read = read?;
        let scratch = match &self.packet {
            Some(_) => "/scratch",
            None => "/tmp/documents",
        };
        let kept = format!("{scratch}/{}-{name}.txt", &key[..8]);
        self.session
            .write_file(&self.place(&kept)?, read.text.as_bytes())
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
        let text = if let Some(kind) = path.strip_prefix("example:") {
            if !kind.chars().all(|c| c.is_ascii_lowercase()) {
                return Err("Use example:KIND".into());
            }
            format!(r#"{{"example":"{kind}"}}"#)
        } else {
            self.text_file(path)?
        };
        let scenario = path.starts_with("example:")
            || om_json::parse(text.as_bytes()).is_ok_and(|n| {
                n.get("schema").and_then(|v| v.value.as_str()) == Some("ple-scenario/1")
            });
        if scenario {
            let readers = self
                .desk
                .settings
                .readers
                .as_ref()
                .ok_or("Scenario reader unavailable")?;
            let n = self
                .desk
                .documents
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = self.desk.records.join(format!("scenario-{n}"));
            let result = readers.inspect(
                &dir,
                "case.json",
                text.as_bytes(),
                "--scenario",
                self.ends.min(Instant::now() + Duration::from_secs(45)),
            );
            let _ = std::fs::remove_dir_all(dir);
            return result;
        }
        om_harness_mcp::engineering::verify_manifest_json(text.as_bytes())
            .map(|report| String::from_utf8_lossy(&report).into_owned())
    }

    /// The graph of the work, or of the code it touches.
    fn graph(&self, of: &str, about: &str) -> Result<String, String> {
        let board = &self.desk.board;
        let scope = self.packet.as_ref().map(|p| p.scope.as_str());
        let out = if of == "context" {
            let graph = if scope.is_none() {
                Graph::lead(&self.desk)
            } else {
                Graph::of(board)
            };
            let slice = graph.slice(scope.unwrap_or_default());
            match about {
                "" => graph.render(&slice, true),
                about => graph.about(&slice, about),
            }
        } else {
            let root = self.packet.as_ref().map_or("", |p| p.root.as_str());
            let paths = match (&self.packet, scope.and_then(|s| board.package(s))) {
                (_, Some(package)) => [package.reads, package.owns].concat(),
                (Some(packet), None) => packet.owns.clone(),
                (None, None) => vec![self.workdir.clone()],
            };
            code::graph(&self.session, root, about, &paths)
        };
        if out.is_empty() {
            return Err(format!("the {of} graph holds nothing of that"));
        }
        Ok(clip(&out, GRAPH_BYTES))
    }

    /// The files this agent signs, and the seat it signs in.
    fn seat(&self) -> Result<(&Packet, Seat), String> {
        match &self.packet {
            Some(packet) => match packet.role {
                Role::Signer(seat) => Ok((packet, seat)),
                Role::Engineer => Err("an engineer signs nothing".to_string()),
                Role::Reader => Err("a reading is filed, not signed".to_string()),
                Role::Second => Err("the second route signs nothing".to_string()),
            },
            None => Err("the principal engineer signs nothing".to_string()),
        }
    }

    /// Runs a program the agent wrote, walled in as its package's check is.
    fn run_program(
        &self,
        path: &str,
        args: &[String],
        timeout: Option<i64>,
    ) -> Result<String, String> {
        let packet = self.packet.as_ref().ok_or("run it with bash")?;
        if !path.ends_with(".py") {
            return Err(format!("{path} is not a Python program, a .py file"));
        }
        let (seconds, why) = self.share(timeout);
        let mut command = format!("python3 {}", quoted(&self.place(path)?));
        for arg in args {
            let _ = write!(command, " {}", quoted(arg));
        }
        let ran = workspace::run(&self.desk, packet, path, &command, Some((seconds, &why)))?;
        let same = packet.sums.is_empty()
            || workspace::sums(&self.session, &packet.root, &packet.owns)? == packet.sums;
        match (ran.passed, same) {
            (true, true) => Ok(ran.said),
            (_, false) => Err(format!(
                "{}\nIt changed your copy of the files you sign, which are no longer those: write to the folder in $HOME only.",
                ran.said
            )),
            (false, _) => Err(ran.said),
        }
    }

    fn run_check(&mut self) -> Result<String, String> {
        let (packet, _) = self.seat()?;
        if packet.check.is_empty() {
            return Err("these files have no check of their own".to_string());
        }
        let mut checked = workspace::check(&self.desk, packet)?;
        // What is signed is what the engineer handed in; a check that makes
        // the files again should make the same ones.
        let after = workspace::sums(&self.session, &packet.root, &packet.owns)?;
        if after != packet.sums {
            let old: Vec<&str> = packet.sums.lines().collect();
            let differ: Vec<&str> = after.lines().filter(|l| !old.contains(l)).collect();
            let _ = write!(
                checked.said,
                "\nNote: it left files that are not, byte for byte, those you sign. Judge whether the difference matters:\n{}",
                differ.join("\n")
            );
        }
        let said = checked.said.clone();
        self.checked = Some(checked);
        Ok(said)
    }

    /// What a signer says it did not verify, as faults under ids of this
    /// round, with those of its earlier rounds closed: the list is whole each
    /// time.
    fn unverified(&self, left: Vec<String>, packet: &Packet, seat: Seat) -> Vec<Finding> {
        let mark = format!("V{}-", packet.round);
        let filed = self.desk.board.filed(&packet.scope, seat);
        let earlier = filed.into_iter().flat_map(|f| f.findings);
        let mut out: Vec<Finding> = earlier
            .filter(|f| f.place == UNVERIFIED && !f.id.starts_with(&mark))
            .map(|f| Finding { open: false, ..f })
            .collect();
        for (n, what) in left.into_iter().enumerate() {
            out.push(Finding {
                id: format!("{mark}{}", n + 1),
                severity: "major".to_string(),
                place: UNVERIFIED.to_string(),
                what: format!("not verified: {what}"),
                evidence: "the signer says so; give it a way: the program or the workbook lines that work it, with their sources".to_string(),
                open: true,
            });
        }
        out
    }

    /// QA's verdict, as findings under ids of its own. A fault it named in an
    /// earlier round and does not name again is closed.
    fn certify(
        &mut self,
        genuine: bool,
        integration: bool,
        mut faults: Vec<String>,
        unverified: Vec<String>,
    ) -> Result<String, String> {
        let (packet, seat) = self.seat()?;
        if !genuine {
            faults.push("QA does not certify that nothing in it is invented".to_string());
        }
        if !integration {
            faults.push("QA does not certify that it fits the real folder".to_string());
        }
        match &self.checked {
            None if !packet.check.is_empty() => return Err("call run_check first".to_string()),
            Some(checked) if !checked.passed => faults.push(checked.said.clone()),
            _ => {}
        }
        let mut found: Vec<Finding> = faults
            .iter()
            .enumerate()
            .map(|(n, fault)| Finding {
                id: format!("Q{}-{}", packet.round, n + 1),
                severity: "major".to_string(),
                place: "as described".to_string(),
                what: fault.clone(),
                evidence: "QA's reading and check".to_string(),
                open: true,
            })
            .collect();
        let earlier = self.desk.board.filed(&packet.scope, seat);
        let round = format!("Q{}-", packet.round);
        for old in earlier.into_iter().flat_map(|f| f.findings) {
            if !old.id.starts_with(&round) && old.place != UNVERIFIED {
                found.push(Finding { open: false, ..old });
            }
        }
        let unverified = self.unverified(unverified, packet, seat);
        faults.extend(unverified.iter().filter(|f| f.open).map(|f| f.what.clone()));
        found.extend(unverified);
        self.desk
            .board
            .sign(&packet.scope, seat, &packet.sums, found)?;
        Ok(if faults.is_empty() {
            "The files are signed. Call finish.".to_string()
        } else {
            format!(
                "The files go back with these findings; call finish.\n- {}",
                faults.join("\n- ")
            )
        })
    }

    fn file_givens(&self, readings: Vec<Reading>) -> Result<String, String> {
        let packet = self.packet.as_ref().filter(|p| p.role == Role::Reader);
        let packet = packet.ok_or("nobody asked you for readings")?;
        certify::file(&self.desk, packet, readings)
    }

    fn file_findings(
        &self,
        mut found: Vec<Finding>,
        unverified: Vec<String>,
    ) -> Result<String, String> {
        let (packet, seat) = self.seat()?;
        let unverified = self.unverified(unverified, packet, seat);
        found.retain(|f| !unverified.iter().any(|u| u.id == f.id));
        found.extend(unverified);
        let blocks = found.iter().filter(|f| f.blocks()).count();
        self.desk
            .board
            .sign(&packet.scope, seat, &packet.sums, found)?;
        Ok(if blocks == 0 {
            "The files are signed. Call finish.".to_string()
        } else {
            format!("The files go back: {blocks} findings are open. Call finish.")
        })
    }

    /// A run that is cut off hands in what is there: what to say to a lone
    /// lead whose files are all still missing late in its work.
    fn undelivered(&self) -> Option<String> {
        let due = self.calls >= FIRST_DRAFT && self.calls.is_multiple_of(FIRST_DRAFT / 2);
        let asked = &self.desk.deliverables;
        if !due || self.packet.is_some() || self.desk.brigade() || asked.is_empty() {
            return None;
        }
        let missing = crate::deliverables::missing(&self.session, asked).ok()?;
        if missing.len() < asked.len() {
            return None;
        }
        self.session.log(&format!(
            "om-ple: after {} calls none of the files asked for is there",
            self.calls
        ));
        Some(format!("\n\n[After {} calls none of the files asked for is there: {}. The run can be cut off at any time, and then only what is there counts. Write a first complete version now from the best you have, check it, and improve it in place.]", self.calls, missing.join(", ")))
    }

    /// Why a lone lead may not work on yet: it has read for [`READING`] calls
    /// and filed nothing its result is held to. Said so often and no more:
    /// a task whose documents set nothing must be able to go on.
    fn unfounded(&mut self, call: &Call<'_>) -> Option<String> {
        if self.packet.is_some()
            || self.desk.brigade()
            || self.calls <= READING
            || self.turned_back == TURNS
            || !matches!(call, Call::Bash(..) | Call::Write(..) | Call::Edit(..))
            || self.desk.deliverables.is_empty()
            || !self.desk.board.constraints().is_empty()
            || self.desk.board.sitrep().is_some()
        {
            return None;
        }
        self.turned_back += 1;
        self.desk.session.log(&format!(
            "om-ple: call {} turned back: no hard constraint is filed",
            self.calls
        ));
        Some(format!("not run: after {} calls no hard constraint is filed. Before the design goes on, call constraints with every limit, capacity, criterion, fixed value and prohibition the governing documents set, and every value your programs take from them: each with its document, clause and exact words, which a script looks up. Where it refuses one, go back to the document and correct your programs too. Then make this call again.", self.calls - 1))
    }

    /// Why the lead of a brigade may not make this call yet, if it may not.
    fn hold(&mut self, call: &Call<'_>) -> Option<String> {
        self.calls += 1;
        if let Some(why) = self.unfounded(call) {
            return Some(why);
        }
        if self.packet.is_some() || self.desk.settings.subagents == 0 {
            return None;
        }
        if let Some(names) = team::at_work(&self.desk) {
            let reads = matches!(
                call,
                Call::Team(_)
                    | Call::Read(..)
                    | Call::View(_)
                    | Call::Find(..)
                    | Call::Document(_)
                    | Call::Engineering(_)
                    | Call::Graph(..)
                    | Call::Library(..)
                    | Call::Constraints(..)
                    | Call::Sitrep(None)
                    | Call::Preflight
            );
            if !reads {
                return Some(format!(
                    "refused: the team is still at work ({}). Until it is done you can read and change nothing: call team",
                    names.join(", ")
                ));
            }
        }
        if !self.desk.brigade() {
            let left = self.ends.saturating_duration_since(Instant::now());
            return match call {
                Call::CertifyGivens(..) if self.desk.needs_limit_reader()=>None,
                Call::Delegate(..) | Call::CertifyGivens(..) if !self.desk.can_expand(left) =>
                    Some("Work solo. File conflicting sources, delivery givens or a named limit before requesting certification. Delegation needs context pressure and sufficient budget.".into()),
                Call::Team(..) if team::at_work(&self.desk).is_some()=>None,
                Call::SignOff(..) | Call::Integrate(..) | Call::Team(..) =>
                    Some("Work solo until an engineer has started.".into()),
                _ => None,
            };
        }
        let path = match call {
            Call::Write(path, _) | Call::Edit(path, _, _) => Some(*path),
            _ => None,
        };
        let writes = path.is_some();
        if self.calls > GRACE
            && (writes || matches!(call, Call::Bash(..)))
            && self.desk.board.sitrep().is_none()
        {
            return Some("refused: there is no master report yet. File it with sitrep now: the objective, every requirement with how it is checked, every given with its source (survey shows which claims of the task the files speak against). Until then you can read and work in calc.".to_string());
        }
        let left = self.ends.saturating_duration_since(Instant::now());
        if matches!(call, Call::Bash(..)) && self.desk.board.packages().is_empty() {
            self.alone += 1;
            let late = self.started.elapsed() > (self.ends - self.started) / 4;
            if (late || self.alone > GRACE) && self.told < REFUSALS && left >= LEAST_LEFT {
                self.told += 1;
                return Some(format!("refused: nothing has been given out yet, and what you work alone is not handed in. Give the work out with delegate now, each part with what you have learned in its brief; a program you wrote can be named in its reads. (Said {} of {REFUSALS} times.)", self.told));
            }
        }
        let waits = !self.desk.board.waiting().is_empty();
        if matches!(call, Call::SignOff(..))
            && !waits
            && self.sent_out < REFUSALS
            && left >= LEAST_LEFT
        {
            let files = unpackaged(&self.desk);
            if !files.is_empty() {
                self.sent_out += 1;
                return Some(format!("refused: no package of the brigade made {}. Give the work out with delegate and integrate it; its own signers read it there, and then the whole is signed. (Said {} of {REFUSALS} times.)", files.join(", "), self.sent_out));
            }
        }
        let path = absolute(&self.workdir, path?);
        let own = || unpackaged(&self.desk).iter().any(|f| within(&path, f));
        if writes && self.sent_out < REFUSALS && left >= LEAST_LEFT && own() {
            self.sent_out += 1;
            return Some(format!("refused: {path} is a deliverable, and deliverables are made by the brigade and signed before they reach you. Give it out with delegate and integrate it. (Said {} of {REFUSALS} times; after that it is taken as your decision, and the finish will ask for it.)", self.sent_out));
        }
        None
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

    fn mcp_call(
        &mut self,
        server: &str,
        tool: &str,
        arguments: &om_harness::ir::harness_loop::ArgValue,
    ) -> Result<String, String> {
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
        if self.packet.is_none() {
            self.desk.readbacks.clear(server);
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
            if self.packet.is_none() {
                self.desk.readbacks.record(server, tool, &out);
            }
            Ok(out)
        }
    }

    fn dispatch(&mut self, call: Call<'_>) -> Result<String, String> {
        if let Some(why) = self.hold(&call) {
            return Err(why);
        }
        match call {
            Call::Bash(command, timeout) => self.bash(command, timeout),
            Call::Read(path, first, last) => self.read(path, first, last),
            Call::Write(path, content) => self.write(path, content),
            Call::Edit(path, old, new) => self.edit(path, old, new),
            Call::View(path) => self.view(path),
            Call::McpFind(query) => self.mcp_find(query),
            Call::InvokeMcp(server, tool, arguments) => self.mcp_call(server, tool, &arguments),
            Call::Calc(action, book, entries, names, bases) => {
                self.grounded(action, book, &entries, &names, &bases)
            }
            Call::Export(to) => self.export(to),
            Call::Delegate(packages, minutes) => delegate(&self.desk, packages, minutes, self.ends),
            Call::SignOff(seats, minutes) => sign_off(&self.desk, seats, minutes, self.ends),
            Call::Graph(of, about) => self.graph(of, about),
            Call::Constraints(changes) => crate::constraints::file(&self.desk, changes),
            Call::Library(query, domain) => match &self.desk.settings.library {
                Some(folder) => crate::library::search(folder, query, domain),
                None => Err("there is no library here".to_string()),
            },
            Call::Integrate(package) => workspace::integrate(&self.desk, package),
            Call::Team(ask) => team::order(&self.desk, ask),
            Call::Candidate(action, path, line) => {
                crate::delivery::candidate(&self.desk, action, path, line, self.ends)
            }
            Call::Preflight => Ok(crate::gate::preflight(&self.desk, &self.session)),
            Call::Sitrep(report) => {
                let mut said = match report {
                    Some(report) => {
                        crate::quantity::validate(&report)?;
                        let mut said = self.desk.board.report(*report)?;
                        said.extend(certify::owed(&self.desk));
                        said.join("\n")
                    }
                    None => String::new(),
                };
                if !said.is_empty() {
                    said.push_str("\n\n");
                }
                Ok(said + &crate::context::live(&self.desk))
            }
            Call::Survey(also) => certify::survey(
                &self.desk,
                &also,
                self.session.deadline.unwrap_or(self.ends),
            ),
            Call::CertifyGivens(minutes) => certify::certify(&self.desk, minutes, self.ends),
            Call::SecondRoute(minutes) => {
                if !crate::second::wanted(&self.desk)
                    && !crate::second::risk_offer(
                        &self.desk,
                        self.ends.saturating_duration_since(Instant::now()),
                    )
                {
                    return Err("No risk review available at this time.".into());
                }
                crate::second::work(&self.desk, minutes, self.ends)
            }
            Call::FileGivens(readings) => self.file_givens(readings),
            Call::Find(path, contains) => self.find(path, contains),
            Call::Document(path) => self.document(path),
            Call::Engineering(path) => self.engineering(path),
            Call::RunProgram(path, args, timeout) => self.run_program(path, &args, timeout),
            Call::RunCheck => self.run_check(),
            Call::Certify {
                genuine,
                integration,
                faults,
                unverified,
            } => self.certify(genuine, integration, faults, unverified),
            Call::FileFindings(found, unverified) => self.file_findings(found, unverified),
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
        if self.desk.settings.adaptive {
            put(b"context-routing-v1");
            put(&self.desk.trigger().to_le_bytes());
        }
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
        let args = ingress::Envelope::read(arguments).map_err(refuse)?;
        let deadline = self
            .desk
            .session
            .deadline
            .unwrap_or(self.ends)
            .min(self.ends)
            .min(Instant::now() + std::time::Duration::from_millis(limits.wall_millis));
        if deadline <= Instant::now() {
            return Ok(TransportReply::TimedOut);
        }
        self.session.deadline = Some(deadline);
        for client in &mut self.mcp {
            client.session.deadline = Some(deadline);
        }
        let (failed, mut text) = match args
            .lower(kind, &self.desk)
            .and_then(|op| self.dispatch(op))
        {
            Ok(text) => (false, text),
            Err(text) => (true, text),
        };
        if let Some(meter) = self.session.meter() {
            meter.called(!failed);
        }
        if let Some(notice) = self.watch.as_mut().and_then(|w| w.notice(&self.session)) {
            text.push_str(&notice);
        }
        if let Some(notice) = self.undelivered() {
            text.push_str(&notice);
        }
        if self.packet.is_none() && self.desk.settings.adaptive && !self.desk.brigade() {
            let ready = self
                .desk
                .can_expand(self.ends.saturating_duration_since(Instant::now()));
            if ready && !self.invited {
                let notice = crate::plan::expansion_notice();
                if (text.len() + notice.len()) as u64 <= limits.max_output_bytes {
                    text.push_str(notice);
                    self.invited = true;
                    self.session.log(&format!(
                        "om-ple: delegation available, lead prompt={}",
                        self.session.lead_prompt()
                    ));
                }
            } else if !ready {
                self.invited = false;
            }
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
    use crate::board::State;
    use crate::stand::{self, Stand};
    use std::time::Duration;

    #[test]
    fn solo_and_team_can_query_the_graph_but_the_blind_reader_cannot() {
        for (role, team, offered) in [
            (None, false, true),
            (Some(Role::Reader), true, false),
            (None, true, true),
            (Some(Role::Engineer), false, true),
            (Some(Role::Engineer), true, true),
        ] {
            let kinds = super::kinds(role, team, false, false, false);
            assert_eq!(kinds.contains(&Kind::Graph), offered, "{role:?} {team}");
        }
    }

    #[test]
    fn only_the_lead_has_a_shell_and_each_role_only_its_own_tools() {
        let of = |role| kinds(role, true, true, true, true);
        assert!(of(None).contains(&Kind::Bash));
        let lead = [
            Kind::Bash,
            Kind::Sitrep,
            Kind::Delegate,
            Kind::Integrate,
            Kind::SignOff,
            Kind::Team,
            Kind::Find,
            Kind::Survey,
            Kind::CertifyGivens,
        ];
        assert!(lead.iter().all(|k| of(None).contains(k)));
        let signers = Seat::ALL.map(Role::Signer);
        for role in [Role::Engineer].into_iter().chain(signers) {
            let has = of(Some(role));
            assert!(!lead.iter().any(|k| has.contains(k)), "{role:?}");
            assert!(has.contains(&Kind::RunProgram) && has.contains(&Kind::Write));
            assert_eq!(has.contains(&Kind::Certify), role == Role::Signer(Seat::Qa));
            let files = matches!(role, Role::Signer(seat) if seat != Seat::Qa);
            assert_eq!(has.contains(&Kind::FileFindings), files);
            assert!(has.contains(&Kind::Graph) && has.contains(&Kind::Calc));
        }
        // The one who reads the givens blind has nothing that shows them.
        let reader = of(Some(Role::Reader));
        assert!(!lead.iter().any(|k| reader.contains(k)));
        assert!(!reader.contains(&Kind::Graph) && !reader.contains(&Kind::RunProgram));
        assert!(reader.contains(&Kind::FileGivens) && reader.contains(&Kind::Document));
        assert!(!of(Some(Role::Engineer)).contains(&Kind::FileGivens));
        // A lead alone has none of the brigade's.
        let solo = kinds(None, false, false, false, false);
        assert!(
            !solo.contains(&Kind::Sitrep)
                && solo.contains(&Kind::Graph)
                && solo.contains(&Kind::Bash)
        );
    }

    /// The tools of one agent over a stand: the lead's where `packet` is none.
    #[test]
    fn installed_solver_checks_feeder_and_cooling_cases() {
        let mut lab = crate::stand::desk("Assess a design");
        crate::stand::with_readers(&mut lab);
        let port = tools(&lab, None, Duration::from_secs(90));
        for kind in ["feeder", "cooling"] {
            let sample = port.engineering(&format!("example:{kind}")).unwrap();
            let (_, json) = sample.split_once('\n').unwrap();
            let mut case: serde_json::Value = serde_json::from_str(json).unwrap();
            let run = |value: &serde_json::Value| {
                let path = lab.file("case.json", value.to_string().as_bytes());
                let report = port.engineering(&path).unwrap();
                serde_json::from_str::<serde_json::Value>(&report).unwrap()
            };
            assert_eq!(run(&case)["status"], "pass");
            case["givens"]["bound"]["value"] = serde_json::json!(0.01);
            assert_eq!(run(&case)["status"], "fail");
            case["givens"]["bound"]["source"] = serde_json::Value::Null;
            assert_ne!(run(&case)["status"], "pass");
        }
    }

    /// A lead that works on with nothing handed in is told so, until it is.
    #[test]
    fn a_lone_lead_with_nothing_handed_in_is_told_so() {
        let mut stand = crate::stand::desk("Write out.txt");
        let out = stand.file("out.txt", b"");
        let change = stand.change();
        change.settings.subagents = 0;
        change.deliverables = vec![out];
        let mut solo = tools(&stand, None, HOUR);
        for (calls, said) in [(59, false), (60, true), (61, false), (90, true)] {
            solo.calls = calls;
            assert_eq!(solo.undelivered().is_some(), said, "{calls}");
        }
        stand.file("out.txt", b"done");
        assert_eq!(solo.undelivered(), None);
    }

    /// A lone lead that only works is sent to its sources, a few times and no
    /// more; one that has filed a constraint is left to work.
    #[test]
    fn a_lone_lead_files_its_constraints_before_it_works_on() {
        let mut stand = crate::stand::desk("Write out.txt: the load is 5 kN at most.");
        let change = stand.change();
        change.settings.subagents = 0;
        change.deliverables = vec!["/w/out.txt".to_string()];
        let bash = Call::Bash("true", None);
        let read = Call::Read("a", None, None);
        let mut solo = tools(&stand, None, HOUR);
        for _ in 0..READING {
            assert_eq!(solo.hold(&bash), None);
        }
        assert_eq!(solo.hold(&read), None);
        for _ in 0..TURNS {
            assert!(solo.hold(&bash).unwrap().contains("call constraints"));
        }
        assert_eq!(solo.hold(&bash), None);

        let mut files = tools(&stand, None, HOUR);
        files.calls = READING;
        assert!(files.hold(&bash).is_some());
        let first = crate::constraints::Constraint {
            id: "H1".into(),
            ..Default::default()
        };
        files.desk.board.constrain(first).unwrap();
        assert_eq!(files.hold(&bash), None);
    }

    fn tools(stand: &Stand, packet: Option<Packet>, ends: Duration) -> PleTools {
        let desk = stand.desk.clone();
        let session = desk.session.clone();
        let limits = desk.task.limits;
        let seat = For {
            images: true,
            ends: Instant::now() + ends,
            packet,
            desk: desk.clone(),
            watch: None,
        };
        PleTools::new(session, limits, &stand.app(), Vec::new(), seat).unwrap()
    }

    const HOUR: Duration = Duration::from_secs(3600);

    #[test]
    fn adaptive_locks_child_calls_but_never_blocks_solo_writes() {
        let mut lab = stand::desk("Write `out.zip` and `report.md`.");
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let mut lead = tools(&lab, None, HOUR);
        let delegate = Call::Delegate(Vec::new(), 10);
        for _ in 0..20 {
            assert_eq!(lead.hold(&Call::Write("out.zip", "data")), None);
        }
        assert!(lead.hold(&delegate).is_some());
        assert!(lead.hold(&Call::CertifyGivens(10)).is_some());
        assert!(lead.hold(&Call::SignOff(vec![], 10)).is_some());
        lab.desk.session.usage("test", lab.desk.trigger(), 0, 0);
        assert_eq!(lead.hold(&delegate), None);
        lab.desk.session.start_engineering();
        assert!(lead.hold(&Call::Write("out.zip", "data")).is_some());
    }

    #[test]
    fn adaptive_named_limit_permits_only_the_blind_reader() {
        let mut lab = stand::desk("Limit 3 kg");
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let mut lead = tools(&lab, None, HOUR);
        let delegate = Call::Delegate(Vec::new(), 10);
        lab.report(r#"{"objective":"Check mass","environment":"lab","requirements":[{"id":"R1","text":"mass","check":"mass <- load <= $cap kg"}],"givens":[{"name":"cap","what":"load cap","value":"3","unit":"kg","document":"brief","place":"limit","quote":"3 kg"}]}"#);
        assert_eq!(lead.hold(&Call::CertifyGivens(10)), None);
        assert!(lead.hold(&delegate).is_some());
        assert!(!lab.desk.brigade());
        lab.desk
            .board
            .stand("cap", crate::givens::Standing::Confirmed)
            .unwrap();
        assert!(lead.hold(&Call::CertifyGivens(10)).is_some());
    }

    /// What the lead of a brigade is refused, and how often.
    #[test]
    fn the_lead_is_held_to_the_brigades_way_of_working() {
        let mut stand = stand::desk("t");
        let out = format!("{}/out.csv", stand.app());
        stand.change().deliverables = vec![out.clone()];
        let write = Call::Write("out.csv", "x");
        let edit = Call::Edit("out.csv", "a", "b");
        let other = Call::Write("notes.md", "x");
        let bash = Call::Bash("ls", None);
        let read = Call::Read("a", None, None);
        let sign = Call::SignOff(Vec::new(), 5);

        // Alone, without a brigade, nothing is held.
        let mut solo = tools(&stand, None, HOUR);
        solo.calls = GRACE;
        assert_eq!(solo.hold(&write), None);
        drop(solo);
        stand.change().settings.subagents = 2;

        // No report: after the first calls, nothing is changed or run.
        let mut lead = tools(&stand, None, HOUR);
        lead.calls = GRACE - 1;
        assert_eq!(lead.hold(&other), None);
        for call in [&other, &edit, &bash] {
            assert!(lead.hold(call).unwrap().contains("master report"));
        }
        assert_eq!(lead.hold(&read), None);

        stand.report(
            r#"{"objective": "o", "environment": "e", "open": ["none"],
                "requirements": [{"id": "R1", "text": "a", "check": "c"}]}"#,
        );
        // A deliverable is the brigade's to make, said so often and no more.
        let mut lead = tools(&stand, None, HOUR);
        assert_eq!(lead.hold(&other), None);
        for call in [&write, &edit, &sign] {
            assert!(
                lead.hold(call).unwrap().contains("brigade"),
                "{}",
                lead.sent_out
            );
        }
        assert_eq!(lead.hold(&write), None);
        assert_eq!(lead.hold(&sign), None);
        // With its time nearly gone nothing is refused.
        let mut late = tools(&stand, None, Duration::from_secs(60));
        assert_eq!(late.hold(&write), None);
        assert_eq!(late.hold(&sign), None);
        assert_eq!(late.hold(&bash), None);

        // Commands with nothing given out: a few, then a refusal three times.
        let mut lead = tools(&stand, None, HOUR);
        for n in 0..GRACE {
            assert_eq!(lead.hold(&bash), None, "{n}");
        }
        for _ in 0..REFUSALS {
            assert!(lead.hold(&bash).unwrap().contains("delegate"));
        }
        assert_eq!(lead.hold(&bash), None);
        // Or at once, after a quarter of the time.
        let mut lead = tools(&stand, None, HOUR);
        lead.started = Instant::now() - HOUR;
        assert!(lead.hold(&bash).unwrap().contains("delegate"));

        // Signed and waiting to go in is not a sign-off turned away.
        stand.package("p", &[], &["R1"], State::Certified("s".into()));
        assert_eq!(tools(&stand, None, HOUR).hold(&sign), None);

        crate::team::busy(&stand.desk, "pumps");
        let mut lead = tools(&stand, None, HOUR);
        for call in [&other, &bash, &sign] {
            assert!(lead.hold(call).unwrap().contains("still at work (pumps)"));
        }
        assert_eq!(lead.hold(&read), None);
        assert_eq!(lead.hold(&Call::Preflight), None);
        // A package's own agent is held by none of this.
        let packet = stand.packet("p", Role::Engineer, std::slice::from_ref(&out), "");
        assert_eq!(tools(&stand, Some(packet), HOUR).hold(&write), None);
    }

    /// The time shown and given: coarse, a share of what is left, and short
    /// while a file that is asked for is still missing.
    #[test]
    fn a_command_is_given_a_share_of_the_time_that_is_left() {
        let mut stand = stand::desk("t");
        let minutes = |m: u64| Duration::from_secs(m * 60 + 20);
        for (left, said) in [
            (4, "under 5"),
            (5, "over 5"),
            (59, "over 55"),
            (60, "over 60"),
            (119, "over 90"),
        ] {
            let t = tools(&stand, None, minutes(left));
            assert!(t.time_left().contains(said), "{left}: {}", t.time_left());
        }
        let limit = stand.desk.task.limits.exec_timeout_sec;
        let t = tools(&stand, None, HOUR * 2);
        assert_eq!(t.share(None).0, DEFAULT_EXEC_SEC);
        assert_eq!(t.share(Some(100_000)).0, limit);
        assert_eq!(t.share(Some(7)).0, 7);
        let quarter = tools(&stand, None, Duration::from_secs(400))
            .share(Some(600))
            .0;
        assert!((99..=100).contains(&quarter), "{quarter}");
        let least = tools(&stand, None, Duration::from_secs(8))
            .share(Some(600))
            .0;
        assert_eq!(least, LEAST_EXEC_SEC);
        drop(t);

        let out = format!("{}/out.csv", stand.app());
        stand.change().deliverables = vec![out];
        let mut late = tools(&stand, None, HOUR);
        late.started = Instant::now() - HOUR * 2;
        let (seconds, why) = late.share(None);
        assert_eq!(seconds, MISSING_EXEC_SEC, "{why}");
        stand.file("out.csv", b"x");
        assert!(late.share(None).0 > MISSING_EXEC_SEC);
    }

    #[test]
    fn each_tool_has_the_longest_it_may_take() {
        let mut stand = stand::desk("t");
        stand.change().settings.subagents = 2;
        stand.change().settings.readers = Some(crate::documents::Readers {
            python: "/bin/false".into(),
            folder: "/".into(),
        });
        let t = tools(&stand, None, HOUR);
        let one = (stand.desk.task.limits.exec_timeout_sec + 60) * 1000;
        for (offered, wall) in t.offers.iter().zip(t.walls()) {
            let longest = match offered.1 {
                Kind::Delegate | Kind::SignOff | Kind::Team | Kind::CertifyGivens => 86_400_000,
                Kind::Survey => one.max(900_000),
                _ => one,
            };
            assert_eq!(wall, longest, "{:?}", offered.1);
        }
    }

    /// The tools read, write and change only what they can in full, and a
    /// package's agent only what is its own.
    #[test]
    fn a_file_is_read_and_changed_only_where_that_can_be_done() {
        let stand = stand::desk("t");
        stand.file("a.txt", b"one\ntwo\nthree\n");
        stand.file("empty.txt", b"");
        stand.file("bin.dat", b"a\0b");
        stand.file("cut-x.txt", b"x");
        let t = tools(&stand, None, HOUR);
        assert!(t
            .read("a.txt", Some(2), Some(2))
            .unwrap()
            .contains("2\ttwo\n"));
        assert!(t
            .read("a.txt", Some(3), Some(9))
            .unwrap()
            .contains("lines 3 to 3 of 3"));
        assert!(t.read("a.txt", Some(4), None).is_err());
        assert!(t.read("empty.txt", None, None).unwrap().contains("empty"));
        assert!(t.read("bin.dat", None, None).is_err());
        assert!(t.read("cut-x.txt", None, None).is_err());
        assert!(t.view("cut-x.txt").is_err());
        assert!(t
            .calc(om_calc::Action::Show, "cut-x.txt", &[], &[])
            .unwrap_err()
            .contains("bound"));
        assert!(t.calc(om_calc::Action::Run, "book", &[], &[]).is_err());
        assert!(t
            .calc(om_calc::Action::Show, "none", &[], &[])
            .unwrap_err()
            .contains("no workbook"));

        let most = stand.desk.task.limits.max_write_bytes as usize;
        assert!(t.write("big.txt", &"x".repeat(most)).is_ok());
        assert!(t.write("big.txt", &"x".repeat(most + 1)).is_err());

        for (old, said) in [("", "empty"), ("four", "does not occur"), ("e", "3 times")] {
            assert!(
                t.edit("a.txt", old, "x").unwrap_err().contains(said),
                "{old:?}"
            );
        }
        assert!(t.edit("a.txt", "three", "3").unwrap().contains("line 3"));

        let out = format!("{}/out.csv", stand.app());
        let packet = stand.packet("p", Role::Engineer, std::slice::from_ref(&out), "");
        let t = tools(&stand, Some(packet.clone()), HOUR);
        assert!(t.write("out.csv", "x").is_ok());
        assert!(t.write("a.txt", "x").unwrap_err().contains("not yours"));
        assert!(t
            .write("../../etc/x", "x")
            .unwrap_err()
            .contains("not yours"));
    }

    #[test]
    fn a_picture_is_known_by_its_first_bytes() {
        for (bytes, media) in [
            (b"\x89PNG....".as_slice(), Some("image/png")),
            (b"\xff\xd8\xff..", Some("image/jpeg")),
            (b"GIF89a", Some("image/gif")),
            (b"RIFF....WEBPx", Some("image/webp")),
            (b"RIFF....WAVE", None),
            (b"%PDF-", None),
        ] {
            assert_eq!(image_media(bytes), media);
        }
        let stand = stand::desk("t");
        let t = tools(&stand, None, HOUR);
        let mut picture = b"GIF8".to_vec();
        picture.resize(MAX_IMAGE_BYTES, 0);
        assert!(t.shelve("p", &picture).is_ok());
        picture.push(0);
        assert!(t.shelve("p", &picture).is_err());
    }

    #[test]
    fn a_search_names_what_it_found_and_says_where_it_was_cut() {
        let stand = stand::desk("t");
        let t = tools(&stand, None, HOUR);
        assert!(t
            .find(".", Some("needle"))
            .unwrap_err()
            .contains("nothing found"));
        for n in 0..FOUND_LINES {
            stand.file(&format!("f{n:03}"), b"x");
        }
        let said = t.find(".", None).unwrap();
        assert!(!said.contains("more than"), "{said}");
        stand.file("one-more", b"x");
        assert!(t.find(".", None).unwrap().contains("more than"));
    }

    /// Those who only read never sign, and what QA filed earlier and no longer
    /// names is closed.
    #[test]
    fn only_a_signer_signs_and_a_check_is_run_first() {
        let stand = stand::desk("t");
        for (role, signs) in [
            (Some(Role::Engineer), false),
            (Some(Role::Reader), false),
            (Some(Role::Second), false),
            (Some(Role::Signer(Seat::Qa)), true),
            (None, false),
        ] {
            let packet = role.map(|r| stand.packet("p", r, &[], ""));
            let t = tools(&stand, packet, HOUR);
            assert_eq!(t.seat().is_ok(), signs, "{role:?}");
        }
        let mut checked = stand.packet("p", Role::Signer(Seat::Qa), &[], "true");
        let mut t = tools(&stand, Some(checked.clone()), HOUR);
        assert!(t.certify(true, true, Vec::new(), Vec::new()).is_err());
        t.run_check().unwrap();
        t.certify(false, false, vec!["wrong".into()], vec!["a sum".into()])
            .unwrap();
        let filed = stand.desk.board.filed("p", Seat::Qa).unwrap();
        assert_eq!(filed.findings.iter().filter(|f| f.blocks()).count(), 4);
        checked.round = 2;
        let mut t = tools(&stand, Some(checked), HOUR);
        t.run_check().unwrap();
        t.certify(true, true, Vec::new(), Vec::new()).unwrap();
        let filed = stand.desk.board.filed("p", Seat::Qa).unwrap();
        assert!(!filed.findings.is_empty());
        let mut ids: Vec<&str> = filed.findings.iter().map(|f| f.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), filed.findings.len(), "{:?}", filed.findings);
        assert!(
            filed.findings.iter().all(|f| !f.blocks()),
            "{:?}",
            filed.findings
        );
    }

    /// Something a signer could not verify is filed beside what it found, and
    /// replaces none of it.
    #[test]
    fn what_could_not_be_verified_replaces_no_finding() {
        let stand = stand::desk("t");
        let packet = stand.packet("p", Role::Signer(Seat::Staff), &[], "");
        let t = tools(&stand, Some(packet), HOUR);
        let finding = |id: &str| Finding {
            id: id.to_string(),
            severity: "major".to_string(),
            place: "a.csv".to_string(),
            what: "w".to_string(),
            evidence: "e".to_string(),
            open: true,
        };
        let found = vec![finding("F1"), finding("F2")];
        t.file_findings(found, vec!["a sum".into()]).unwrap();
        let filed = stand.desk.board.filed("p", Seat::Staff).unwrap();
        let ids: Vec<&str> = filed.findings.iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, ["F1", "F2", "V1-1"]);
    }

    /// A call's arguments reach the tool as they were typed, and an answer
    /// longer than the call may read is not given.
    #[test]
    fn a_call_is_lowered_and_its_answer_is_held_to_the_bound() {
        let stand = stand::desk("t");
        stand.file("a.txt", b"one\ntwo\nthree\n");
        let mut t = tools(&stand, None, HOUR);
        let read = t.offers.iter().find(|(_, kind, _)| *kind == Kind::Read);
        let read = read.unwrap().0;
        let mut call = |most: u64| {
            let limits = CallLimits {
                wall_millis: 60_000,
                max_output_bytes: most,
            };
            let arguments = br#"{"path": "a.txt", "first": 2, "last": 2}"#;
            t.call(&read, arguments, &limits).unwrap()
        };
        let TransportReply::Returned(said) = call(10_000) else {
            panic!("the read did not return");
        };
        let said = String::from_utf8(said).unwrap();
        assert!(said.contains("two") && !said.contains("three"), "{said}");
        let exact = said.len() as u64;
        assert!(matches!(call(exact), TransportReply::Returned(_)));
        assert!(matches!(call(exact - 1), TransportReply::OutputLimit));
    }
}
