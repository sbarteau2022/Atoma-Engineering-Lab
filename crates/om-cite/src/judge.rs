//! The second reader of a run's sourced statements (packet CITE-1,
//! ONE_MIND.md §8.4.85).
//!
//! [`crate::papers`] settles where a statement's words came from. Whether
//! those words support the statement is asked of a second run on another
//! model, which is shown the statement and the quote and nothing else: not
//! the paper, not the run, not the name of the model that wrote it. It
//! answers through one typed call, `verdict`, so a verdict is a record of
//! the chain and never a sentence somebody has to read for a yes.
//!
//! ```text
//! RUN/judge/items.txt   the statements and quotes, in the run's order
//! RUN/judge/task.txt    the judge's task: fixed words, then the items
//! RUN/judge/run/        the judge's own run folder
//! ```
//!
//! # The items
//!
//! ```text
//! om-judge-items 1
//! statement THE STATEMENT TO THE END OF THE LINE
//! quote THE QUOTE TO THE END OF THE LINE
//! ```
//!
//! One `statement` line and one `quote` line an item, numbered from 1. Both
//! are one line by the rule of `cite`. The SHA-256 of the file is in the
//! identity of the executor the judge's plan grants `verdict` to, so a
//! judge run names the exact items it was asked about, and
//! `om-harness-model::enrol` takes verdicts only from a run whose plan grants that
//! executor and whose task is [`task`] of the same items.
//!
//! # The call
//!
//! `verdict(item, supported, why)`. The first verdict of an item stands; a
//! second is refused and the model is told so. An item with no verdict has
//! none: it is not counted as supported.
//!
//! # Stated limits
//!
//! - At most [`MAX_ITEMS`] items are judged in one run; a run with more
//!   leaves the rest without a verdict, and the receipt counts them.
//! - That the judge's model is of another family than the first is the
//!   roster's to say (`evidence/mint/api/`); the code refuses only a judge
//!   whose model has the first run's name.
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried.

use om_harness::ir::harness::{Capability, Digest32, ToolId};
use om_harness::ir::harness_loop::{ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget};
use om_harness::tool::{tool_id, ToolTransport, TransportReply};
use om_harness::{sha256, CallLimits, Executor, ToolExecutor};
use om_ir::OmError;
use std::collections::BTreeSet;

/// The folder of a run folder that holds its judging.
pub const DIR_JUDGE: &str = "judge";
/// The items file in [`DIR_JUDGE`].
pub const FILE_ITEMS: &str = "items.txt";
/// The judge's task file in [`DIR_JUDGE`].
pub const FILE_TASK: &str = "task.txt";
/// The judge's run folder in [`DIR_JUDGE`].
pub const DIR_RUN: &str = "run";
/// The first line of an items file.
pub const FIRST_LINE: &str = "om-judge-items 1";
/// The scheme of the executor's identity.
pub const JUDGE_SCHEME: &str = "om-harness-model-judge-v1";
/// The tool's name.
pub const VERDICT: &str = "verdict";
/// The most items one judge run is asked about.
pub const MAX_ITEMS: usize = 64;
/// The longest reason, in bytes.
pub const MAX_WHY: usize = 300;
/// The wall of one call, in milliseconds.
pub const WALL_MILLIS: u64 = 30_000;
/// The most bytes a call answers.
pub const MAX_OUTPUT: u64 = 256;

const VERDICT_SCHEMA: &str = "verdict(item:int[1..64],supported:bool,why:str[300])";
const VERDICT_ABOUT: &str = "Give the verdict of one item. `item` is its number. `supported` is true only when the quoted words alone support the whole statement. `why` is one sentence of reason, at most 300 bytes. The first verdict of an item stands; a second is refused.";

/// The words every judge's task begins with.
pub const TASK_HEAD: &str = "You are the second reader of statements. Each item below is a statement and the exact words of a text that are said to support it. You are shown nothing else of the text and nothing of who wrote the statement, and you need neither.\n\nFor each item decide one thing: do the quoted words alone support the statement? It is supported when a careful reader who has only the quote would accept every claim the statement makes. It is not supported when the statement says more than the quote, changes what the quote means, or needs knowledge the quote does not give. Do not use what you know of the subject, and do not look anything up.\n\nCall `verdict` once for each item, with its number, your answer and one sentence of reason. When every item has its verdict, call `finish`.\n";

/// One statement and the quote it is judged against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub statement: String,
    pub quote: String,
}

fn one_line(text: &str) -> bool {
    !text.is_empty() && !text.chars().any(char::is_control)
}

/// The bytes of an items file. Refuses an item that is not two lines.
pub fn encode(items: &[Item]) -> Result<Vec<u8>, String> {
    let mut out = format!("{FIRST_LINE}\n");
    for (i, item) in items.iter().enumerate() {
        if !one_line(&item.statement) || !one_line(&item.quote) {
            return Err(format!(
                "item {}: a statement or a quote is empty or holds a line break or a control character",
                i + 1
            ));
        }
        out.push_str(&format!(
            "statement {}\nquote {}\n",
            item.statement, item.quote
        ));
    }
    Ok(out.into_bytes())
}

/// Reads an items file.
pub fn decode(bytes: &[u8]) -> Result<Vec<Item>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "the items file is not UTF-8".to_string())?;
    let Some(body) = text.strip_prefix(&format!("{FIRST_LINE}\n")) else {
        return Err(format!(
            "the items file does not begin with the line {FIRST_LINE:?}"
        ));
    };
    if !body.is_empty() && !body.ends_with('\n') {
        return Err("the items file's last line does not end in a line feed".to_string());
    }
    let lines: Vec<&str> = body.lines().collect();
    let mut items = Vec::with_capacity(lines.len() / 2);
    for pair in lines.chunks(2) {
        let at = items.len() + 1;
        let (Some(statement), Some(quote)) = (
            pair[0].strip_prefix("statement "),
            pair.get(1).and_then(|l| l.strip_prefix("quote ")),
        ) else {
            return Err(format!(
                "item {at} is not a `statement` line and a `quote` line"
            ));
        };
        if !one_line(statement) || !one_line(quote) {
            return Err(format!(
                "item {at}: a statement or a quote is empty or holds a control character"
            ));
        }
        items.push(Item {
            statement: statement.to_string(),
            quote: quote.to_string(),
        });
    }
    Ok(items)
}

/// How many of `count` items a judge run is asked about.
pub fn asked(count: usize) -> usize {
    count.min(MAX_ITEMS)
}

/// The judge's task for `items`: [`TASK_HEAD`], then the first
/// [`MAX_ITEMS`] items.
pub fn task(items: &[Item]) -> Vec<u8> {
    let mut out = String::from(TASK_HEAD);
    for (i, item) in items.iter().take(MAX_ITEMS).enumerate() {
        out.push_str(&format!(
            "\nItem {}\nStatement: {}\nQuote: {}\n",
            i + 1,
            item.statement,
            item.quote
        ));
    }
    out.into_bytes()
}

/// What `verdict` answers for a verdict it takes.
pub fn answer(item: u32, supported: bool) -> String {
    let word = if supported {
        "supported"
    } else {
        "unsupported"
    };
    format!("verdict {item} {word}\n")
}

/// The identity of the tool `verdict`.
pub fn verdict_tool() -> ToolId {
    tool_id(VERDICT.as_bytes(), VERDICT_SCHEMA.as_bytes())
}

/// The transport of `verdict` over one items file.
pub struct JudgeTransport {
    /// SHA-256 of the items file.
    items: Digest32,
    /// How many items the run is asked about.
    count: u32,
    given: BTreeSet<u32>,
}

impl JudgeTransport {
    /// Over the items file `bytes`, which is read here.
    pub fn new(bytes: &[u8]) -> Result<JudgeTransport, String> {
        let items = decode(bytes)?;
        if items.is_empty() {
            return Err("the items file holds no item".to_string());
        }
        Ok(JudgeTransport {
            items: sha256(bytes),
            count: asked(items.len()) as u32,
            given: BTreeSet::new(),
        })
    }
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.judge: {what} ({detail})"))
}

impl ToolTransport for JudgeTransport {
    fn identity(&self) -> Digest32 {
        let mut bytes = JUDGE_SCHEME.as_bytes().to_vec();
        bytes.push(0);
        bytes.extend_from_slice(&self.items.0);
        sha256(&bytes)
    }

    fn tools(&self) -> Vec<ToolId> {
        vec![verdict_tool()]
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        _limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        if *tool != verdict_tool() {
            return Err(refuse("the judge has no such tool", tool.name));
        }
        // The loop sends the one canonical JSON object of a call it has
        // already checked against the tool's parameters.
        let node =
            om_json::parse(arguments).map_err(|e| refuse("the arguments are not JSON", e))?;
        let item = node
            .get("item")
            .and_then(|m| m.value.as_i64())
            .ok_or_else(|| refuse("an argument is missing or is not an integer", "item"))?;
        let supported = node
            .get("supported")
            .and_then(|m| m.value.as_bool())
            .ok_or_else(|| refuse("an argument is missing or is not a boolean", "supported"))?;
        let failed = |why: String| TransportReply::Failed(format!("refused: {why}\n").into_bytes());
        let Some(item) = u32::try_from(item)
            .ok()
            .filter(|i| (1..=self.count).contains(i))
        else {
            return Ok(failed(format!(
                "there is no item {item}; the items are 1 to {}",
                self.count
            )));
        };
        if !self.given.insert(item) {
            return Ok(failed(format!(
                "item {item} has its verdict; the first one stands"
            )));
        }
        Ok(TransportReply::Returned(
            answer(item, supported).into_bytes(),
        ))
    }
}

/// What a judge run's items add to its plan and its engine.
pub struct Offered {
    pub decls: Vec<ToolDecl>,
    pub grants: Vec<Capability>,
    pub executor: ToolExecutor<JudgeTransport>,
    /// SHA-256 of the items file, for the run's record.
    pub items: Digest32,
    /// How many items the run is asked about.
    pub count: usize,
}

/// The identity of the executor a plan grants for the items file `bytes`.
pub fn executor_identity(bytes: &[u8]) -> Result<Digest32, String> {
    ToolExecutor::new(JudgeTransport::new(bytes)?)
        .map(|e| e.identity())
        .map_err(|e| e.to_string())
}

/// Offers `verdict` over the items file `bytes`: two calls an item, so a
/// refused second verdict does not use up another item's.
pub fn offer(bytes: &[u8]) -> Result<Offered, String> {
    let transport = JudgeTransport::new(bytes)?;
    let count = transport.count as usize;
    let executor = ToolExecutor::new(transport).map_err(|e| e.to_string())?;
    let param = |name: &str, ty: ParamType, about: &str| ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: about.as_bytes().to_vec(),
        required: true,
        default: None,
        format: None,
    };
    let decl = ToolDecl {
        offer: ToolOffer {
            name: VERDICT.as_bytes().to_vec(),
            description: VERDICT_ABOUT.as_bytes().to_vec(),
            params: vec![
                param(
                    "item",
                    ParamType::Int {
                        lo: 1,
                        hi: MAX_ITEMS as i64,
                    },
                    "The item's number.",
                ),
                param(
                    "supported",
                    ParamType::Bool,
                    "True only when the quote alone supports the whole statement.",
                ),
                param(
                    "why",
                    ParamType::Str {
                        max_bytes: MAX_WHY as u32,
                    },
                    "One sentence of reason.",
                ),
            ],
        },
        target: ToolTarget::Tool(verdict_tool()),
    };
    let grant = Capability {
        executor: executor.identity(),
        tool: verdict_tool(),
        max_calls: 2 * count as u32,
        max_wall_millis: WALL_MILLIS,
        max_output_bytes: MAX_OUTPUT,
    };
    Ok(Offered {
        decls: vec![decl],
        grants: vec![grant],
        executor,
        items: sha256(bytes),
        count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items() -> Vec<Item> {
        vec![
            Item {
                statement: "Error drops to 9.1 percent.".into(),
                quote: "the error falls from 12.5 to 9.1 percent with 1,024 positions".into(),
            },
            Item {
                statement: "The state has 64 values a head.".into(),
                quote: "a fixed-size state of 64 values per head, which no softmax needs".into(),
            },
        ]
    }

    #[test]
    fn items_are_written_and_read_back_and_a_second_line_is_refused() {
        let bytes = encode(&items()).unwrap();
        assert_eq!(decode(&bytes).unwrap(), items());
        let mut broken = items();
        broken[1].statement.push('\n');
        assert!(encode(&broken).unwrap_err().starts_with("item 2:"));
        let cut = &bytes[..bytes.len() - 1];
        assert!(decode(cut).unwrap_err().contains("line feed"));
        let odd = format!("{FIRST_LINE}\nstatement one\n");
        assert!(decode(odd.as_bytes())
            .unwrap_err()
            .contains("item 1 is not"));
        assert!(decode(b"om-judge-items 2\n")
            .unwrap_err()
            .contains("begin with"));
    }

    #[test]
    fn the_task_shows_statement_and_quote_and_no_more() {
        let text = String::from_utf8(task(&items())).unwrap();
        assert!(text.starts_with(TASK_HEAD));
        assert!(text.ends_with(
            "\nItem 2\nStatement: The state has 64 values a head.\nQuote: a fixed-size state of 64 values per head, which no softmax needs\n"
        ));
        assert_eq!(text.matches("\nItem ").count(), 2);
    }

    #[test]
    fn the_first_verdict_of_an_item_stands() {
        let bytes = encode(&items()).unwrap();
        let offered = offer(&bytes).unwrap();
        assert_eq!(
            offered.executor.identity(),
            executor_identity(&bytes).unwrap()
        );
        assert_eq!((offered.count, offered.grants[0].max_calls), (2, 4));
        let other = encode(&items()[..1]).unwrap();
        assert_ne!(
            executor_identity(&other).unwrap(),
            offered.executor.identity()
        );

        let mut t = JudgeTransport::new(&bytes).unwrap();
        let limits = CallLimits {
            wall_millis: WALL_MILLIS,
            max_output_bytes: MAX_OUTPUT,
        };
        let mut call = |json: &str| t.call(&verdict_tool(), json.as_bytes(), &limits).unwrap();
        let returned = |r: TransportReply| match r {
            TransportReply::Returned(b) => String::from_utf8(b).unwrap(),
            other => panic!("not answered: {other:?}"),
        };
        let failed = |r: TransportReply| match r {
            TransportReply::Failed(b) => String::from_utf8(b).unwrap(),
            other => panic!("not refused: {other:?}"),
        };
        assert_eq!(
            returned(call(
                "{\"item\":2,\"supported\":false,\"why\":\"The quote does not say per head.\"}"
            )),
            "verdict 2 unsupported\n"
        );
        assert_eq!(
            failed(call("{\"item\":2,\"supported\":true,\"why\":\"Again.\"}")),
            "refused: item 2 has its verdict; the first one stands\n"
        );
        assert_eq!(
            failed(call("{\"item\":3,\"supported\":true,\"why\":\"None.\"}")),
            "refused: there is no item 3; the items are 1 to 2\n"
        );
        assert_eq!(
            returned(call(
                "{\"item\":1,\"supported\":true,\"why\":\"It says so.\"}"
            )),
            answer(1, true)
        );
    }

    #[test]
    fn an_empty_items_file_offers_nothing() {
        let bytes = encode(&[]).unwrap();
        assert_eq!(decode(&bytes).unwrap(), Vec::new());
        assert!(offer(&bytes).is_err());
    }
}
