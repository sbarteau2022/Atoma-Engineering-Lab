//! The page: pictures and tables of a finished task in one file.
//!
//! It is drawn here and not in the browser, with whole numbers, so that the
//! page is a function of the record too. It asks nothing of any network: its
//! policy allows its own style and its own script by their digests and
//! nothing else, and every name that comes from the record is escaped.
//!
//! The colours of a kind of work are the validated reference palette of three
//! hues (blue, orange, aqua) and a light step of the first; the rest of a
//! loop's time is grey and a refusal or a failure is red.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use crate::agent::{first_piece, gaps, rank, Agent, Doing, Ending, Recorded, Span, ENDINGS};
use crate::json::Json;
use crate::prices::Prices;
use crate::{By, Task};
use om_telemetry::{DecisionKind, DecisionRow};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const STYLE: &str = include_str!("page.css");
const SCRIPT: &str = include_str!("page.js");

/// Width of a picture, and where its plot begins and ends.
const WIDTH: u64 = 1000;
const LEFT: u64 = 150;
const RIGHT: u64 = 975;

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\n' => out += "&#10;",
            c => out.push(c),
        }
    }
    out
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (0..3).fold(0u32, |n, i| n << 8 | u32::from(*c.get(i).unwrap_or(&0)));
        for i in 0..4 {
            let digit = ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char;
            out.push(if i <= c.len() { digit } else { '=' });
        }
    }
    out
}

/// `text` as a page's content policy names it: by its digest.
pub fn allowed(text: &str) -> String {
    use sha2::Digest as _;
    format!(
        "'sha256-{}'",
        base64(&sha2::Sha256::digest(text.as_bytes()))
    )
}

/// 12345678 as `12,345,678`.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A length of time a person can read, from nanoseconds, cut and not rounded.
fn long(ns: u64) -> String {
    let (us, ms, s) = (ns / 1_000, ns / 1_000_000, ns / 1_000_000_000);
    match s {
        _ if ns == 0 => "0".into(),
        0 if ms == 0 => format!("{us} µs"),
        0 if ms < 10 => format!("{ms}.{} ms", us % 1000 / 100),
        0 => format!("{ms} ms"),
        1..=59 => format!("{s}.{:02} s", ms % 1000 / 10),
        60..=3599 => format!("{} min {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} min", s / 3600, s / 60 % 60),
    }
}

fn long_ms(ms: u64) -> String {
    long(ms.saturating_mul(1_000_000))
}

/// The smallest round step that gives no more than `most` parts, from 1, 2, 5
/// and, for times, the parts of a minute and an hour.
fn step(span: u64, most: u64, time: bool) -> u64 {
    let hours = [
        15_000, 30_000, 60_000, 120_000, 300_000, 600_000, 1_800_000, 3_600_000,
    ];
    let decimal = (0..18).flat_map(|p| [1, 2, 5].map(|m| m * 10u64.pow(p)));
    let mut all: Vec<u64> = match time {
        true => decimal
            .filter(|s| *s <= 10_000)
            .chain(hours)
            .chain((1..60).map(|h| h * 7_200_000))
            .collect(),
        false => decimal.collect(),
    };
    all.sort_unstable();
    let fits = |s: &&u64| span.div_ceil(**s) <= most;
    all.iter().find(fits).copied().unwrap_or(span.max(1))
}

/// Where `v` of `0..=span` stands between `from` and `to`, to a tenth.
fn place(v: u64, span: u64, from: u64, to: u64) -> String {
    let at = tenths(v, span, from, to);
    format!("{}.{}", at / 10, at % 10)
}

fn tenths(v: u64, span: u64, from: u64, to: u64) -> u64 {
    let wide = u128::from(v) * u128::from((to - from) * 10) / u128::from(span.max(1));
    from * 10 + wide as u64
}

/// A bar between two values, at least a pixel wide so that it can be seen.
fn bar(out: &mut String, class: &str, (a, b): (u64, u64), span: u64, y: u64, tip: &str) {
    let (x, end) = (tenths(a, span, LEFT, RIGHT), tenths(b, span, LEFT, RIGHT));
    let w = (end - x).max(10);
    let _ = write!(
        out,
        "<rect class=\"{class}\" x=\"{}.{}\" y=\"{y}\" width=\"{}.{}\" height=\"14\" data-t=\"{}\"/>",
        x / 10,
        x % 10,
        w / 10,
        w % 10,
        esc(tip)
    );
}

fn axis(out: &mut String, span: u64, height: u64, label: impl Fn(u64) -> String) {
    let by = step(span, 8, true);
    for t in (0..=span / by).map(|i| i * by) {
        let x = place(t, span, LEFT, RIGHT);
        let _ = write!(
            out,
            "<line class=\"axis\" x1=\"{x}\" x2=\"{x}\" y1=\"8\" y2=\"{height}\"/><text class=\"mid\" x=\"{x}\" y=\"{}\">{}</text>",
            height + 16,
            label(t)
        );
    }
}

/// The word of a decision as a person reads it.
fn said(word: &str) -> String {
    word.replace('_', " ")
}

fn short(name: &str) -> String {
    match name.char_indices().nth(19) {
        Some((at, _)) => format!("{}…", &name[..at]),
        None => name.to_string(),
    }
}

fn legend(items: &[(&str, &str)]) -> String {
    let one = |(class, name): &(&str, &str)| {
        format!("<li><svg viewBox=\"0 0 12 12\" aria-hidden=\"true\"><rect class=\"{class}\" width=\"12\" height=\"12\" rx=\"2\"/></svg>{name}</li>")
    };
    format!(
        "<ul class=\"key\">{}</ul>",
        items.iter().map(one).collect::<String>()
    )
}

fn picture(height: u64, label: &str, body: &str) -> String {
    format!("<div class=\"wide\"><svg viewBox=\"0 0 {WIDTH} {height}\" role=\"img\" aria-label=\"{}\">{body}</svg></div>\n", esc(label))
}

fn table(head: &[(&str, bool)], rows: &[String]) -> String {
    let th = |(name, number): &(&str, bool)| match number {
        true => format!("<th class=\"n\">{name}</th>"),
        false => format!("<th>{name}</th>"),
    };
    format!(
        "<div class=\"wide\"><table><thead><tr>{}</tr></thead><tbody>{}</tbody></table></div>\n",
        head.iter().map(th).collect::<String>(),
        rows.concat()
    )
}

fn cells(cells: &[(String, bool)]) -> String {
    let td = |(text, number): &(String, bool)| match number {
        true => format!("<td class=\"n\">{}</td>", esc(text)),
        false => format!("<td>{}</td>", esc(text)),
    };
    format!("<tr>{}</tr>\n", cells.iter().map(td).collect::<String>())
}

/// The agents that left a record.
fn recorded(task: &Task) -> Vec<(&Agent, &Recorded)> {
    let of = |a| Some((a, Agent::have(a)?));
    task.agents.iter().filter_map(of).collect()
}

impl Agent {
    fn have(&self) -> Option<&Recorded> {
        self.record.as_ref().ok()
    }
}

/// What stands on the timeline as a mark: what turned the run, and trouble.
fn mark(d: &DecisionRow) -> Option<bool> {
    match d.kind {
        DecisionKind::FinishRefused
        | DecisionKind::ModelRetry
        | DecisionKind::ModelGaveUp
        | DecisionKind::CallGated
        | DecisionKind::CallExecutorFailed => Some(true),
        DecisionKind::Attempt => Some(d.choice != "passed"),
        DecisionKind::FinishAccepted | DecisionKind::Reset => Some(false),
        _ => None,
    }
}

fn timeline(task: &Task) -> String {
    let all = recorded(task);
    let timed: Vec<_> = all
        .iter()
        .filter_map(|(a, r)| Some((*a, *r, r.bounds()?)))
        .collect();
    if timed.is_empty() {
        return "<p class=\"none\">No agent's record holds a reading of the clock.</p>".into();
    }
    // One clock for all when each agent's zero is known, else each its own.
    let zeros: Option<Vec<u64>> = timed.iter().map(|(_, r, _)| r.zero()).collect();
    let start = |i: usize, from: u64| zeros.as_ref().map_or(0, |z| z[i] + from);
    let first = (0..timed.len())
        .map(|i| start(i, timed[i].2 .0))
        .min()
        .unwrap_or(0);
    // An agent's reading `t` stands at `t + shift` on the picture.
    let shift = |i: usize, t: u64| start(i, timed[i].2 .0) - first + (t - timed[i].2 .0);
    let span = (0..timed.len())
        .map(|i| shift(i, timed[i].2 .1))
        .max()
        .unwrap_or(0)
        .max(1);
    let height = 12 + 44 * timed.len() as u64;
    let mut out = String::new();
    axis(&mut out, span, height, long_ms);
    for (i, (a, r, _)) in timed.iter().enumerate() {
        let y = 14 + 44 * i as u64;
        let _ = write!(
            out,
            "<text class=\"name end\" x=\"{}\" y=\"{}\">{}</text>",
            LEFT - 12,
            y + 24,
            esc(&short(&a.name))
        );
        spans(&mut out, r, span, y + 13, &|t| shift(i, t));
        for d in r.decisions() {
            let (Some(bad), Some(at)) = (mark(d), r.when(d)) else {
                continue;
            };
            let x = place(shift(i, at), span, LEFT, RIGHT);
            let tip = format!(
                "{}: {}\nturn {}",
                said(d.kind.name()),
                said(&d.choice),
                d.turn.unwrap_or(0)
            );
            let _ = write!(
                out,
                "<path class=\"flag{}\" transform=\"translate({x} {y})\" d=\"M-5 1h10l-5 9z\" data-t=\"{}\"/>",
                if bad { " bad" } else { "" },
                esc(&tip)
            );
        }
    }
    let clocks = match (&zeros, timed.len()) {
        (_, 1) => "",
        (Some(_), _) => "The agents stand on one clock, the machine's at the start of each.",
        (None, _) => "Not every agent was timed (<code>--tap</code>), so each lane starts at its own zero and the lanes cannot be compared.",
    };
    format!(
        "<p class=\"soft\">A triangle marks a gate's answer, a finish, a fresh context or, in red, a refusal or a failure. {clocks}</p>{}{}",
        legend(&[
            ("before", "Model, before its first token"),
            ("model", "Model, writing"),
            ("tool", "Tool"),
            ("wait", "Waiting"),
        ]),
        picture(height + 24, "What each agent was doing over time", &out)
    )
}

/// An agent's stretches. A model call is split where its first token came.
fn spans(out: &mut String, r: &Recorded, span: u64, y: u64, at: &dyn Fn(u64) -> u64) {
    let firsts: BTreeMap<(u32, u32), u64> = r
        .timed()
        .filter_map(|(c, t)| Some(((c.turn, c.attempt), first_piece(t).ok()?)))
        .collect();
    let tools: BTreeMap<(u32, u32), String> = r
        .tools()
        .iter()
        .map(|t| ((t.turn, t.call_index), crate::agent::tool_name(t)))
        .collect();
    for s @ Span {
        from,
        to,
        turn,
        nth,
        ..
    } in &r.spans
    {
        let (a, b, took) = (at(*from), at(*to), long_ms(to - from));
        match s.doing {
            Doing::Model => {
                let first = firsts.get(&(*turn, *nth));
                let tip = format!(
                    "Model call, turn {turn}{}\n{took}{}",
                    if *nth > 1 {
                        format!(", try {nth}")
                    } else {
                        String::new()
                    },
                    first.map_or(String::new(), |f| format!(
                        ", first token after {}",
                        long(*f)
                    ))
                );
                let split = first.map_or(a, |f| (a + f / 1_000_000).min(b));
                if split > a {
                    bar(out, "before", (a, split), span, y, &tip);
                }
                bar(out, "model", (split, b), span, y, &tip);
            }
            Doing::Tool => {
                let name = tools.get(&(*turn, *nth)).map_or("a tool", String::as_str);
                bar(
                    out,
                    "tool",
                    (a, b),
                    span,
                    y,
                    &format!("{name}, turn {turn}\n{took}"),
                );
            }
            Doing::Waiting => bar(
                out,
                "wait",
                (a, b),
                span,
                y,
                &format!("Waiting, turn {turn}\n{took}"),
            ),
        }
    }
}

fn division(task: &Task) -> String {
    const PARTS: [(&str, &str); 4] = [
        ("model", "Model"),
        ("tool", "Tools"),
        ("wait", "Waiting"),
        ("rest", "The loop itself"),
    ];
    let mut lacking = String::new();
    let mut had: Vec<(&str, [u64; 4])> = Vec::new();
    for (a, r) in recorded(task) {
        match r.split() {
            Ok(s) => had.push((&a.name, s)),
            Err(why) => {
                let _ = write!(
                    lacking,
                    "<p class=\"none\">{}: {}.</p>",
                    esc(&a.name),
                    esc(&why)
                );
            }
        }
    }
    let span = had
        .iter()
        .map(|(_, s)| s.iter().sum::<u64>())
        .max()
        .unwrap_or(0);
    if span == 0 {
        return lacking;
    }
    let height = 8 + 30 * had.len() as u64;
    let (mut out, mut rows) = (String::new(), Vec::new());
    axis(&mut out, span, height, long_ms);
    for (i, (name, s)) in had.iter().enumerate() {
        let y = 14 + 30 * i as u64;
        let _ = write!(
            out,
            "<text class=\"name end\" x=\"{}\" y=\"{}\">{}</text>",
            LEFT - 12,
            y + 12,
            esc(&short(name))
        );
        let total: u64 = s.iter().sum();
        let mut from = 0;
        for ((class, part), ms) in PARTS.iter().zip(s).filter(|(_, ms)| **ms > 0) {
            let tip = format!("{name}\n{part}: {} ({}%)", long_ms(*ms), ms * 100 / total);
            bar(&mut out, class, (from, from + ms), span, y, &tip);
            from += ms;
        }
        let mut row = vec![(name.to_string(), false), (long_ms(total), true)];
        row.extend(s.iter().map(|ms| (long_ms(*ms), true)));
        rows.push(cells(&row));
    }
    let head = [
        ("Agent", false),
        ("Total", true),
        ("Model", true),
        ("Tools", true),
        ("Waiting", true),
        ("The loop itself", true),
    ];
    format!(
        "{}{}{}{lacking}",
        legend(&PARTS),
        picture(height + 24, "How each agent's time divides", &out),
        table(&head, &rows)
    )
}

fn speed(task: &Task) -> String {
    let mut lanes: Vec<(&str, Vec<(u64, String)>)> = Vec::new();
    let mut rows = Vec::new();
    for (a, r) in recorded(task) {
        let dots: Vec<(u64, String)> = r
            .timed()
            .filter_map(|(c, t)| {
                let ns = first_piece(t).ok()?;
                Some((
                    ns,
                    format!(
                        "{}, turn {}\nfirst token after {}",
                        a.name,
                        c.turn,
                        long(ns)
                    ),
                ))
            })
            .collect();
        let of = |mut all: Vec<u64>| {
            all.sort_unstable();
            let at = |p| rank(&all, p).map_or("not measured".into(), long);
            [at(50), at(95), at(100)]
        };
        let between = r.timed().filter_map(|(_, t)| t).flat_map(gaps).collect();
        let mut row = vec![(a.name.clone(), false), (dots.len().to_string(), true)];
        for text in of(dots.iter().map(|d| d.0).collect())
            .into_iter()
            .chain(of(between))
        {
            row.push((text, true));
        }
        rows.push(cells(&row));
        if !dots.is_empty() {
            lanes.push((&a.name, dots));
        }
    }
    let head = [
        ("Agent", false),
        ("Streamed calls", true),
        ("First token, median", true),
        ("95th percentile", true),
        ("Longest", true),
        ("Gap between pieces, median", true),
        ("95th percentile", true),
        ("Longest", true),
    ];
    let span = lanes
        .iter()
        .flat_map(|l| &l.1)
        .map(|d| d.0)
        .max()
        .unwrap_or(0);
    if span == 0 {
        return format!(
            "<p class=\"none\">No reply was timed piece by piece: that needs <code>om-loop --tap</code> and an endpoint that streams.</p>{}",
            table(&head, &rows)
        );
    }
    let height = 8 + 30 * lanes.len() as u64;
    let mut out = String::new();
    // The axis is in microseconds, so that its steps are round ones.
    let us = (span / 1_000).max(1);
    let by = step(us, 8, false);
    for t in (0..=us / by).map(|i| i * by) {
        let x = place(t, us, LEFT, RIGHT);
        let _ = write!(
            out,
            "<line class=\"axis\" x1=\"{x}\" x2=\"{x}\" y1=\"8\" y2=\"{height}\"/><text class=\"mid\" x=\"{x}\" y=\"{}\">{}</text>",
            height + 16,
            long(t * 1_000)
        );
    }
    for (i, (name, dots)) in lanes.iter().enumerate() {
        let y = 22 + 30 * i as u64;
        let _ = write!(
            out,
            "<text class=\"name end\" x=\"{}\" y=\"{}\">{}</text>",
            LEFT - 12,
            y + 4,
            esc(&short(name))
        );
        for (ns, tip) in dots {
            let x = place(*ns, span, LEFT, RIGHT);
            let _ = write!(
                out,
                "<circle class=\"dot\" cx=\"{x}\" cy=\"{y}\" r=\"5\" data-t=\"{}\"/>",
                esc(tip)
            );
        }
        let mut all: Vec<u64> = dots.iter().map(|d| d.0).collect();
        all.sort_unstable();
        let x = place(rank(&all, 50).unwrap_or(0), span, LEFT, RIGHT);
        let _ = write!(
            out,
            "<line class=\"median\" x1=\"{x}\" x2=\"{x}\" y1=\"{}\" y2=\"{}\"/>",
            y - 10,
            y + 10
        );
    }
    format!(
        "<p class=\"soft\">Each dot is a model call: request sent to the first piece with content. The upright line is the median. An endpoint may put several tokens in one piece.</p>{}{}",
        picture(height + 24, "Time to the first token of each model call", &out),
        table(&head, &rows)
    )
}

/// An agent's name, its window, and the turn and prompt tokens of each call.
type Sizes<'a> = (&'a str, u32, Vec<(u32, u64)>);

fn context(task: &Task) -> String {
    let all: Vec<Sizes<'_>> = recorded(task)
        .into_iter()
        .map(|(a, r)| {
            let sizes = r
                .calls
                .iter()
                .filter_map(|c| Some((c.turn, u64::from(c.prompt_tokens?))));
            (a.name.as_str(), r.run().window, sizes.collect())
        })
        .filter(|(_, _, s): &(_, _, Vec<_>)| !s.is_empty())
        .collect();
    let top = all
        .iter()
        .flat_map(|a| &a.2)
        .map(|s| s.1)
        .max()
        .unwrap_or(0)
        .max(1);
    let by = step(top, 3, false);
    let top = top.div_ceil(by) * by;
    let mut out = String::from("<div class=\"many\">");
    for (name, window, sizes) in &all {
        let x = |i: usize| place(i as u64, (sizes.len() as u64).max(2) - 1, 48, 300);
        let up = |v: u64| 130 * 10 - (tenths(v, top, 0, 118));
        let y = |v: u64| format!("{}.{}", up(v) / 10, up(v) % 10);
        let _ = write!(out, "<div><h3>{}</h3><svg viewBox=\"0 0 330 156\" role=\"img\" aria-label=\"Prompt tokens of each model call of {}\">", esc(name), esc(name));
        for v in (0..=top / by).map(|i| i * by) {
            let _ = write!(out, "<line class=\"axis\" x1=\"48\" x2=\"300\" y1=\"{0}\" y2=\"{0}\"/><text class=\"end\" x=\"42\" y=\"{0}\" dy=\"4\">{1}</text>", y(v), grouped(v));
        }
        let points: Vec<String> = sizes
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{} {}", x(i), y(s.1)))
            .collect();
        if sizes.len() > 1 {
            let _ = write!(
                out,
                "<path class=\"under\" d=\"M48 130L{}L{} 130z\"/><path class=\"run\" d=\"M{}\"/>",
                points.join("L"),
                x(sizes.len() - 1),
                points.join("L")
            );
        }
        for (i, (turn, n)) in sizes.iter().enumerate() {
            let last = i + 1 == sizes.len();
            let class = if last { "dot" } else { "hit" };
            let _ = write!(out, "<circle class=\"{class}\" cx=\"{}\" cy=\"{}\" r=\"5\" data-t=\"turn {turn}&#10;{} prompt tokens\"/>", x(i), y(*n), grouped(*n));
        }
        let _ = write!(
            out,
            "<text x=\"48\" y=\"150\">first call</text><text class=\"end\" x=\"300\" y=\"150\">call {}</text></svg><p class=\"soft\">Last call {} tokens, window {}.</p></div>",
            sizes.len(),
            grouped(sizes[sizes.len() - 1].1),
            grouped(u64::from(*window))
        );
    }
    out + "</div>\n"
}

fn tokens(task: &Task) -> String {
    let rows: Vec<String> = recorded(task)
        .into_iter()
        .map(|(a, r)| {
            let mut row = vec![(a.name.clone(), false), (r.calls.len().to_string(), true)];
            for (_, n) in r.tokens() {
                row.push((n.map_or_else(|_| "not reported".into(), grouped), true));
            }
            cells(&row)
        })
        .collect();
    let head = [
        ("Agent", false),
        ("Model calls", true),
        ("Input", true),
        ("Output", true),
        ("Of it thinking", true),
        ("Input from a cache", true),
    ];
    table(&head, &rows)
}

fn tools(task: &Task) -> Result<String, String> {
    let mut rows = Vec::new();
    for (a, r) in recorded(task) {
        for (tool, ends) in r.by_tool()? {
            let mut row = format!("<tr><td>{}</td><td>{}</td>", esc(&a.name), esc(&tool));
            let _ = write!(row, "<td class=\"n\">{}</td>", ends.values().sum::<u32>());
            for (e, _, _) in ENDINGS {
                let n = ends.get(&e).copied().unwrap_or(0);
                let class = if n > 0 && e != Ending::Passed {
                    "n bad"
                } else {
                    "n"
                };
                let _ = write!(row, "<td class=\"{class}\">{n}</td>");
            }
            rows.push(row + "</tr>\n");
        }
    }
    if rows.is_empty() {
        return Ok("<p class=\"none\">No tool was called.</p>".into());
    }
    let mut head = vec![("Agent", false), ("Tool", false), ("Calls", true)];
    head.extend(ENDINGS.iter().map(|e| (e.2, true)));
    Ok(format!(
        "<p class=\"soft\">A command that ends with any code but 0 counts as run and failed, also where that is its normal answer.</p>{}",
        table(&head, &rows)
    ))
}

/// Which part of the log a decision is read under.
fn group(d: &DecisionRow) -> &'static str {
    use DecisionKind as K;
    let ended_well = matches!(
        (d.choice.as_str(), d.arg),
        ("exited", Some(0)) | ("tool_returned", _)
    );
    match d.kind {
        K::CallRefused
        | K::CallGated
        | K::CallExecutorFailed
        | K::ModelRetry
        | K::ModelGaveUp
        | K::MemoryFailed
        | K::LibraryFailed
        | K::ReadbackRefused => "trouble",
        K::CallRan if !ended_well => "trouble",
        K::Attempt | K::FinishAccepted | K::FinishRefused | K::Close | K::Open => "gate",
        K::Redesign | K::Proposed | K::BusSent | K::BusTaken | K::UserTurn => "steer",
        _ => "work",
    }
}

fn decisions(task: &Task) -> String {
    let mut by: BTreeMap<&str, (&Recorded, BTreeMap<_, Vec<&DecisionRow>>)> = BTreeMap::new();
    for (a, r) in recorded(task) {
        let mut of: BTreeMap<_, Vec<&DecisionRow>> = BTreeMap::new();
        for d in r.decisions() {
            of.entry(d.receipt).or_default().push(d);
        }
        by.insert(&a.name, (r, of));
    }
    let mut rows = String::new();
    let mut row = |who: &str,
                   name: &str,
                   what: &str,
                   turn: String,
                   at: String,
                   text: String,
                   receipt: String| {
        let _ = writeln!(
            rows,
            "<tr data-who=\"{}\" data-what=\"{what}\"><td>{}</td><td class=\"n\">{turn}</td><td class=\"n\">{at}</td><td>{}</td><td><code title=\"{receipt}\">{}</code></td></tr>",
            esc(who),
            esc(name),
            esc(&text),
            &receipt[..12]
        );
    };
    for e in &task.order {
        let receipt = e.receipt.to_string();
        let to = e
            .about
            .as_deref()
            .map_or(String::new(), |a| format!(", {a}"));
        match &e.by {
            By::Agent(a) => {
                let Some((r, of)) = by.get(a.as_str()) else {
                    // An agent whose own record never closed left its tap.
                    row(
                        a,
                        a,
                        "work",
                        String::new(),
                        String::new(),
                        said(&e.word),
                        receipt,
                    );
                    continue;
                };
                for d in of.get(&e.receipt).into_iter().flatten() {
                    let number = d.arg.map_or(String::new(), |n| format!(" ({n})"));
                    row(
                        a,
                        a,
                        group(d),
                        d.turn.map_or(String::new(), |t| t.to_string()),
                        r.when(d).map_or(String::new(), long_ms),
                        format!("{}: {}{number}", said(d.kind.name()), said(&d.choice)),
                        receipt.clone(),
                    );
                }
            }
            // That it read an agent's entry is in task.json, with the order.
            By::Coordinator if e.word == "read" => {}
            By::Coordinator => row(
                "\u{0}coordinator",
                "coordinator",
                "steer",
                String::new(),
                String::new(),
                said(&e.word) + &to,
                receipt,
            ),
            By::Person => row(
                "\u{0}person",
                "a person",
                "steer",
                String::new(),
                String::new(),
                said(&e.word) + &to,
                receipt,
            ),
        }
    }
    let rows = rows.replace('\u{0}', "*");
    let mut who = String::from("<option value=\"\">everyone</option>");
    for a in &task.agents {
        let _ = write!(who, "<option>{}</option>", esc(&a.name));
    }
    if task.coordinator.is_ok() {
        who += "<option value=\"*coordinator\">the coordinator</option><option value=\"*person\">a person</option>";
    }
    format!(
        "<p class=\"soft\">In {}. Times are the agent's own, from its start. A receipt is the first digits of the digest of the entry that proves the line.</p>\
<div class=\"pick\" hidden><label>Who <select id=\"who\">{who}</select></label>\
<label>What <select id=\"what\"><option value=\"\">everything</option><option value=\"trouble\">refusals and failures</option><option value=\"gate\">gates and finishes</option><option value=\"steer\">steering</option><option value=\"work\">ordinary work</option></select></label>\
<span id=\"shown\" class=\"soft\" aria-live=\"polite\"></span></div>\
<div class=\"wide\"><table id=\"log\"><thead><tr><th>Who</th><th class=\"n\">Turn</th><th class=\"n\">At</th><th>Decision</th><th>Receipt</th></tr></thead><tbody>\n{rows}</tbody></table></div>\n",
        esc(task.order_is())
    )
}

fn absent(task: &Task) -> String {
    let mut out = String::from("<ul>\n");
    let mut line = |text: String| {
        let _ = writeln!(out, "<li>{text}</li>");
    };
    for a in &task.agents {
        let name = esc(&a.name);
        let r = match &a.record {
            Ok(r) => r,
            Err(why) => {
                line(format!("{name}: no record, {}.", esc(why)));
                continue;
            }
        };
        if !r.finished() {
            line(format!("{name}: its run ended in an error before its close, so what came after its last entry is not known."));
        }
        if let Some(o) = &r.origin {
            line(format!("{name}: started from turn {} of the run {}, whose record has the times of the {} model calls before it.", o.turn, o.run, o.start.calls));
        }
        for (what, n) in r.tokens() {
            if let Err(why) = n {
                line(format!("{name}: {what} tokens, {}.", esc(&why)));
            }
        }
        if let Err(why) = &r.seal {
            line(format!("{name}: the server's own steps, {}.", esc(why)));
        }
    }
    if let Err(why) = &task.governed {
        line(format!(
            "Engineering decisions and audit findings: {}.",
            esc(why)
        ));
    }
    line("Work packages: what records them is not built yet.".into());
    out + "</ul>\n"
}

/// A member of the summary in words, or why there is none.
fn had(value: Option<&Json>, write: impl Fn(u64) -> String) -> String {
    match value {
        Some(Json::Num(n)) => u64::try_from(*n).map_or_else(|_| n.to_string(), write),
        Some(Json::Text(text)) => esc(text),
        Some(Json::Absent(why)) => format!("not known: {}", esc(why)),
        _ => "not said".into(),
    }
}

/// Microjoules as joules, by digits.
fn joules(uj: u64) -> String {
    format!("{}.{:06} J", uj / 1_000_000, uj % 1_000_000)
}

/// The day and address of each price the cost was taken from.
fn sources(task: &Task, prices: Option<&Prices>) -> String {
    let mut all = BTreeMap::new();
    for (_, r) in recorded(task) {
        let cost = r.cost(prices).1;
        if let Some(Json::Text(model)) = cost.get("model") {
            let [read, source] = ["price_read", "price_source"].map(|k| had(cost.get(k), grouped));
            all.insert(esc(model), format!("read {read} at {source}"));
        }
    }
    let line = |(model, said): (&String, &String)| format!("<br>{model}: price {said}");
    all.iter().map(line).collect()
}

/// What each counter of each agent's machine read.
fn energy(task: &Task) -> String {
    let mut out = String::new();
    for (a, r) in recorded(task) {
        let name = esc(&a.name);
        match &r.energy {
            Ok(e) if !e.sources.is_empty() => {
                for (i, s) in e.sources.iter().enumerate() {
                    let used = e
                        .used(i)
                        .map_or_else(|why| format!("not known: {}", esc(&why)), joules);
                    let _ = write!(
                        out,
                        "<br>{name}, {} {}: {used}",
                        s.kind.word(),
                        esc(&s.name)
                    );
                }
            }
            _ => {
                let why = r.energy_uj().err().unwrap_or_default();
                let _ = write!(out, "<br>{name}: not known: {}", esc(&why));
            }
        }
    }
    out
}

/// The `summary` of task.json in words.
fn summary(task: &Task, prices: Option<&Prices>) -> Result<String, String> {
    let all = task.summary(prices)?;
    let at = |a: &str, b: &str| all.get(a).and_then(|v| v.get(b));
    let mut out = String::from("<dl>");
    let mut fact = |name: &str, text: String| {
        let _ = write!(out, "<dt>{name}</dt><dd>{text}</dd>");
    };
    let (verdict, why) = task.verdict();
    fact("Verdict", format!("{}: {}", said(verdict), esc(&why)));
    let usd = match at("cost", "usd") {
        Some(Json::Text(usd)) => format!("{} USD{}", esc(usd), sources(task, prices)),
        other => had(other, grouped),
    };
    fact("Cost", usd);
    let total = had(all.get("energy_microjoules"), joules);
    fact("Energy", total + &energy(task));
    let tokens = ["input", "output", "thinking", "cached"]
        .map(|k| format!("{k} {}", had(at("tokens", k), grouped)));
    fact("Tokens", tokens.join("<br>"));
    fact("Model calls", had(all.get("model_calls"), grouped));
    let mut calls = had(all.get("tool_calls"), grouped);
    for (e, key, label) in ENDINGS {
        let n = at("tool_calls_by_ending", key);
        if e == Ending::Passed || n != Some(&Json::Num(0)) {
            let _ = write!(calls, "<br>{label}: {}", had(n, grouped));
        }
    }
    fact("Tool calls", calls);
    fact("Wall time", had(at("time_in_task_ms", "wall"), long_ms));
    let together = had(at("time_in_task_ms", "agents_together"), long_ms);
    fact("Agents' time, added", together);
    Ok(out + "</dl>\n")
}

fn facts(task: &Task) -> String {
    let all = recorded(task);
    let finished = all.iter().filter(|(_, r)| r.finished()).count();
    let mut out = String::from("<dl>");
    let mut fact = |name: &str, text: String| {
        let _ = write!(out, "<dt>{name}</dt><dd>{text}</dd>");
    };
    let of = task.agents.len();
    if of > 1 || task.merge.is_some() {
        fact(
            "Agents",
            format!("{of}, of which {finished} closed their record"),
        );
    }
    if let Some(m) = &task.merge {
        fact("Merge", esc(&said(m)));
    }
    // Packet DEC-1: the governed record's decisions in one line; task.json
    // has each.
    if let Ok(v) = &task.governed {
        let findings: Vec<_> = v.reviewed.iter().flat_map(|r| &r.findings).collect();
        let open = findings.iter().filter(|f| f.1 && f.2 == "open").count();
        let last = v.reviewed.last().map_or("none yet".to_string(), |r| {
            format!(
                "{} by {}",
                if r.accept { "accept" } else { "reject" },
                r.reviewer
            )
        });
        fact(
            "Decisions",
            esc(&format!(
                "preregistration {}, {} frozen predictions; {} reviews, the last {last}; {} findings, {open} blocking and open; integrated: {}{}",
                v.prereg,
                v.claimed.len(),
                v.reviewed.len(),
                findings.len(),
                if v.integrated { "yes" } else { "no" },
                v.rollback.as_ref().map_or(String::new(), |r| format!(
                    "; rolled back by {} ({}){}",
                    r.file.by,
                    r.file.cause,
                    if r.finished { "" } else { ", not finished" }
                ))
            )),
        );
    }
    for (a, r) in &all {
        let word = r
            .run()
            .outcome
            .as_deref()
            .map_or("ended in an error".into(), said);
        let label = if of > 1 || task.merge.is_some() {
            esc(&a.name)
        } else {
            "Outcome".into()
        };
        let (turns, calls) = (r.run().turns, r.rows.tool_calls.len());
        fact(
            &label,
            format!("{}, {turns} turns, {calls} tool calls", esc(&word)),
        );
    }
    let start = all.iter().filter_map(|(_, r)| r.started()).min();
    let end = all
        .iter()
        .filter_map(|(_, r)| Some(r.zero()? + r.bounds()?.1))
        .max();
    if let (Some(s), Some(e)) = (start, end) {
        fact("From start to end", long_ms(e - s));
    }
    fact("Record", format!("<code>{}</code>", task.head));
    out + "</dl>\n"
}

pub(crate) fn page(task: &Task, prices: Option<&Prices>) -> Result<String, String> {
    let sections = [
        ("The task in one place", summary(task, prices)?),
        ("Who did what, when", timeline(task)),
        ("Where the time went", division(task)),
        ("How fast the model answered", speed(task)),
        ("Tokens", tokens(task)),
        ("Context at each model call", context(task)),
        ("Tools", tools(task)?),
        ("Decisions", decisions(task)),
        ("What this report does not have", absent(task)),
    ];
    let mut body = String::new();
    for (name, text) in sections {
        let _ = write!(body, "<h2>{name}</h2>\n{text}");
    }
    Ok(format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src {}; script-src {}; base-uri 'none'; form-action 'none'\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>Task report</title>\n<style>{STYLE}</style>\n</head>\n<body>\n\
<h1>Task report</h1>\n<p class=\"soft\">Compiled from the closed record below; the same record gives this page again, byte for byte.</p>\n{}{body}\
<div id=\"tip\" hidden></div>\n<script>{SCRIPT}</script>\n</body>\n</html>\n",
        allowed(STYLE),
        allowed(SCRIPT),
        facts(task)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_times_are_written_for_a_person() {
        assert_eq!(grouped(1_234_567), "1,234,567");
        assert_eq!(grouped(123), "123");
        for (ns, want) in [
            (0, "0"),
            (900, "0 µs"),
            (1_500_000, "1.5 ms"),
            (250_000_000, "250 ms"),
            (1_239_000_000, "1.23 s"),
            (65_000_000_000, "1 min 05 s"),
            (3_720_000_000_000, "1 h 02 min"),
        ] {
            assert_eq!(long(ns), want);
        }
        assert_eq!(
            (step(7_900, 8, true), step(90_000, 8, true)),
            (1_000, 15_000)
        );
    }

    /// RFC 4648's own cases, and a name that would be markup.
    #[test]
    fn a_name_is_text_and_the_policy_names_the_script() {
        for (plain, want) in [
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(plain.as_bytes()), want);
        }
        assert_eq!(
            esc("<img src=x onerror=\"a&b\">"),
            "&lt;img src=x onerror=&quot;a&amp;b&quot;&gt;"
        );
        assert!(allowed(SCRIPT).starts_with("'sha256-") && !SCRIPT.contains("</"));
    }
}
