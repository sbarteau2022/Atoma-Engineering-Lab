//! Rule ids and evidence labels. One row per rule in ONE_MIND.md §3.4.4;
//! gate G-AI-2 keeps ids and statements equal both ways (the tests below: a
//! table cell is the statement here with backticks added, and nothing else).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried. Values labelled `inherited`
//! ([`Evidence::Inherited`]) are numbers taken from `sbarteau2022/Rust-TS-Tokio-Inference-Engine` at
//! `e2ef7dc524`, not code.

use std::fmt;

/// Where a value's inputs came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Evidence {
    /// Read from this machine by the hardware probe.
    Probed,
    /// Stated by the operator or by the model description.
    Declared,
    /// Exact arithmetic over probed and declared values.
    Derived,
    /// Carried from the source engine at `e2ef7dc524`; not re-measured here.
    Inherited,
    /// Set by a design decision in ONE_MIND.md; no measurement behind it.
    Designed,
}

impl Evidence {
    pub const fn name(self) -> &'static str {
        match self {
            Evidence::Probed => "probed",
            Evidence::Declared => "declared",
            Evidence::Derived => "derived",
            Evidence::Inherited => "inherited",
            Evidence::Designed => "designed",
        }
    }
}

om_engine_ir::listed! {
    /// A rule. Its name is the id as written in ONE_MIND.md §3.4.4.
    RuleId {
        S1 = 1, "AI-S1";
        S2 = 2, "AI-S2";
        A1 = 3, "AI-A1";
        K1 = 4, "AI-K1";
        K2 = 5, "AI-K2";
        K3 = 6, "AI-K3";
        T1 = 7, "AI-T1";
        M0 = 8, "AI-M0";
        M1 = 9, "AI-M1";
        M2 = 10, "AI-M2";
        M3 = 11, "AI-M3";
        M4 = 12, "AI-M4";
        P1 = 13, "AI-P1";
        P2 = 14, "AI-P2";
        P3 = 15, "AI-P3";
        P4 = 16, "AI-P4";
        P5 = 17, "AI-P5";
        Q1 = 18, "AI-Q1";
        Q2 = 19, "AI-Q2";
        Q3 = 20, "AI-Q3";
        V1 = 21, "AI-V1";
        X1 = 22, "AI-X1";
        X2 = 23, "AI-X2";
    }
}

impl RuleId {
    /// The id as written in ONE_MIND.md §3.4.4.
    pub const fn code(self) -> &'static str {
        self.name()
    }

    /// The rule in one line.
    pub const fn statement(self) -> &'static str {
        match self {
            RuleId::S1 => "The substrate class is the operating system and CPU architecture the probe read. The oracle's parity receipts are keyed by it, and a kernel-network entry fits only on a class it is certified for; serving also asks for the key of AI-S2.",
            RuleId::S2 => "The certification key is (backend, arch id): the accelerator's own architecture string for a device backend, cpu:<os>-<isa> for the reference oracle (its float output differs by platform, so the operating system stays in its key). A key with no parity receipt is refused naming it, and a device that reports no arch id, or a Metal device whose string names no Apple GPU, gives no key. Serving takes a kernel-network entry only where a row the entry names was read on this key, and says which of those rows were read on the native sources of this build: no other row proves this engine.",
            RuleId::A1 => "The attention style is the set of mixers the layers use (global attention, sliding attention, gated-delta, Mamba2) and whether any feed-forward is a sparse MoE.",
            RuleId::K1 => "A kernel set of the registry is eligible when its backend is compiled in, it accepts every layer and feed-forward kind in the model, every attention layer states its query heads, attention scale and position scheme, and it holds a parity receipt for this substrate class.",
            RuleId::K2 => "Verifying takes the oracle. Serving binds the kernel network for every operation the model needs in every served band; an operation with no fit is refused with the network's hole (H-KERNEL-01 where no kernel fits), never given to the oracle.",
            RuleId::K3 => "K/V pages and recurrent state are sized each by the element type the chosen kernels keep it in. The activation notes a difference from the model's own type, and a model that states no type. Serving refuses a model whose stated type a bound kernel's store cannot hold in full.",
            RuleId::T1 => "Edge worker threads = logical cores - 2 (one core for the engine's single worker thread, one for the planner thread), at least 1.",
            RuleId::M0 => "Where kernels run on a device, the device budget is the working set it reports, or the operator's lower number; a higher number is refused and, with neither figure, H-ACCEL-01 answers. No margin is taken (Q10). The page pool and the snapshot store are one array each, and neither may exceed the largest buffer the device reports: the width is held to that, or the plan is refused with both numbers.",
            RuleId::M1 => "Page bytes = page_tokens x sum over page-owning attention layers of 2 x kv_heads x head_dim x the bytes of the K/V type. Under fixed-point math: the bytes its slots take, by the one formula in om-server's fixed_units.",
            RuleId::M2 => "Snapshot bytes = sum of recurrent-state elements x the bytes of the state type. Under fixed-point math: the bytes its words take, by the same formula.",
            RuleId::M3 => "Usable bytes = device budget - weights (serving only; the tensors the executor reads, not the towers it leaves unread) - working reserve; a model whose fixed costs reach the budget is refused.",
            RuleId::M4 => "One running sequence costs ceil(context / page_tokens) pages. With recurrent layers it also costs the in-flight snapshot pair, each state the executor keeps outside the pool, at a snapshot's bytes, and with prefix reuse on one reuse checkpoint for each whole stride in the context and one more when the context is not a whole number of strides. max_running is how many fit, or the operator's lower number; a higher number is refused with the number that fits.",
            RuleId::P1 => "page_tokens = 16, the source's addressing contract (open question Q9).",
            RuleId::P2 => "page_count = every usable byte not held by snapshots or by states outside the pool, in whole pages; pages beyond the running sequences' need are the prefix cache.",
            RuleId::P3 => "snapshot_count = 0 with no recurrent layer. Otherwise each running sequence has the in-flight pair, because the plan validator forbids a step's output snapshot from aliasing its input, and the reuse checkpoints of AI-M4; a state outside the pool takes no snapshot. With prefix reuse on, a recurrent model with no checkpoint stride is refused; with it off, a stated stride is.",
            RuleId::P4 => "max_in_flight = 1: depth 2 (ASYNC-1) is checked on the CPU reference engine only, which serves 2 by default; packet ASYNC-M1 checks it on the MLX executor. There --pipeline-depth 2 with --overlap off overrides it where a step ahead is possible: a run with recurrent layers, the typed index or the draft lane is served 1 whatever is asked (F3-CAPTURE). GET /v1/engine reports the depth served. Depth 2's host copies are not in this plan.",
            RuleId::P5 => "host_page_count = 0: no plan spills K/V pages to host memory (Phase 3).",
            RuleId::Q1 => "max_seqs_per_step = min(max_running, 256), the plan limit.",
            RuleId::Q2 => "token_budget = prefill_chunk = 512, the values of the source's real-model drivers.",
            RuleId::Q3 => "prefix_cache = on, as in the source's real-model drivers, unless the operator serves without prefix reuse.",
            RuleId::V1 => "Logits buffer = max_seqs_per_step x vocab_size x 4 bytes (float32 logits per sequence in the ABI); the working reserve may not be smaller.",
            RuleId::X1 => "The tokenizer class is the model type and every normalizer and pre-tokenizer step the checkpoint's own files state; a step the transducer's compiler lacks is refused with H-TOKENIZER-01 naming it.",
            RuleId::X2 => "The transducer program is compiled once per vocabulary; its identity is SHA-256 over the scheme name, the compiler version and the vocabulary digest.",
        }
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const HEADER: &str = "| Rule | Statement | Label of the value |";

    /// Every way the rule table of `doc` and the rules differ, each naming
    /// its rule or row (gate G-AI-2). A statement cell is the statement of
    /// the code, byte for byte, once its backticks are taken out; no other
    /// markdown is read. The label column is not compared: a label belongs to
    /// a value, and one rule can give values of two labels.
    ///
    /// The table read must be the one a reader sees and the only one: a second
    /// header, a rule's row anywhere else, and a table inside a code fence or
    /// an HTML comment are differences too.
    fn differences(doc: &str) -> Vec<String> {
        let lines: Vec<&str> = doc.lines().collect();
        let headers: Vec<usize> = (0..lines.len())
            .filter(|i| cells(lines[*i]) == cells(HEADER))
            .collect();
        let start = match headers[..] {
            [at] if lines[at] == HEADER && lines.get(at + 1) == Some(&"|---|---|---|") => at + 2,
            [] | [_] => return vec![format!("the document has no table under {HEADER:?}")],
            _ => {
                let at: Vec<usize> = headers.iter().map(|i| i + 1).collect();
                return vec![format!(
                    "the document has more than one rule table (lines {at:?})"
                )];
            }
        };
        let mut found = Vec::new();
        if let Some(inside) = hidden(&lines[..start]) {
            found.push(format!("the rule table is inside {inside}"));
        }
        let length = lines[start..]
            .iter()
            .take_while(|l| l.starts_with('|'))
            .count();
        let table = start..start + length;
        for (i, line) in lines.iter().enumerate() {
            if !table.contains(&i) && line.contains('|') && cells(line)[0].starts_with("AI-") {
                found.push(format!(
                    "line {}: a rule's row outside the rule table: {line}",
                    i + 1
                ));
            }
        }
        let mut rows = BTreeMap::new();
        for line in &lines[table] {
            let cells: Option<Vec<&str>> = line
                .strip_prefix("| ")
                .and_then(|l| l.strip_suffix(" |"))
                .map(|l| l.split(" | ").collect());
            let Some([id, statement, _label]) = cells.as_deref() else {
                found.push(format!("a row does not have three cells: {line}"));
                continue;
            };
            if rows.insert(*id, statement.replace('`', "")).is_some() {
                found.push(format!("{id}: the table has two rows"));
            }
        }
        for rule in RuleId::ALL {
            match rows.remove(rule.name()) {
                None => found.push(format!("{rule}: the table has no row")),
                Some(says) if says != rule.statement() => found.push(format!(
                    "{rule}: the statements differ\n  table: {says}\n  code:  {}",
                    rule.statement()
                )),
                Some(_) => {}
            }
        }
        found.extend(
            rows.keys()
                .map(|id| format!("{id}: the table has a row and the code no rule")),
        );
        found
    }

    /// The cells of a line, without the quote marks and the pipe it may begin
    /// with, the pipe it may end with, and emphasis.
    fn cells(line: &str) -> Vec<&str> {
        let bare = line.trim_start_matches([' ', '\t', '>']).trim_end();
        let bare = bare.strip_prefix('|').unwrap_or(bare);
        bare.strip_suffix('|')
            .unwrap_or(bare)
            .split('|')
            .map(|c| c.trim_matches([' ', '\t', '*', '_', '`']))
            .collect()
    }

    /// What the line after `before` is inside of, where a reader of the
    /// document sees no table: a code fence, or an HTML comment.
    fn hidden(before: &[&str]) -> Option<&'static str> {
        let mut fence: Option<&str> = None;
        let mut comment = false;
        for line in before {
            let text = line.trim_start_matches([' ', '>']);
            let mark = &text[..text.len() - text.trim_start_matches(['`', '~']).len()];
            match fence {
                Some(open) => {
                    if mark.starts_with(open) && text.trim_end() == mark {
                        fence = None;
                    }
                }
                // Text after the marks that holds one again is code in a line.
                None if !comment && mark.len() >= 3 && !text[mark.len()..].contains('`') => {
                    fence = Some(mark);
                }
                None => {
                    let mut rest = *line;
                    while let Some(at) = rest.find(if comment { "-->" } else { "<!--" }) {
                        rest = &rest[at + 3..];
                        comment = !comment;
                    }
                }
            }
        }
        match (fence, comment) {
            (Some(_), _) => Some("a code fence"),
            (None, true) => Some("an HTML comment"),
            (None, false) => None,
        }
    }

    /// A document whose table is right, with the backticks a writer would add.
    fn right() -> String {
        let mut doc = format!("text\n\n{HEADER}\n|---|---|---|\n");
        for r in RuleId::ALL {
            let cell = r.statement().replace("page_tokens", "`page_tokens`");
            doc += &format!("| {r} | {cell} | derived |\n");
        }
        doc + "\nmore text\n"
    }

    #[test]
    fn the_rule_table_of_the_document_is_the_rules_of_the_code() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ONE_MIND.md");
        let doc = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let found = differences(&doc);
        assert!(
            found.is_empty(),
            "G-AI-2: {} differences between RuleId and the table of ONE_MIND.md §3.4.4\n{}",
            found.len(),
            found.join("\n")
        );
    }

    #[test]
    fn a_row_removed_added_changed_or_doubled_is_named() {
        let doc = right();
        assert_eq!(differences(&doc), Vec::<String>::new());
        for rule in RuleId::ALL {
            let start = format!("| {rule} | ");
            let row = doc.lines().find(|l| l.starts_with(&start)).unwrap();
            let row = format!("{row}\n");

            let removed = differences(&doc.replace(&row, ""));
            assert_eq!(removed, [format!("{rule}: the table has no row")]);

            let doubled = differences(&doc.replace(&row, &row.repeat(2)));
            assert_eq!(doubled, [format!("{rule}: the table has two rows")]);

            // One character, the statement's last.
            let short = row.replace(". | derived", " | derived");
            let changed = differences(&doc.replace(&row, &short));
            assert_eq!(changed.len(), 1, "{changed:?}");
            let name = format!("{rule}: the statements differ\n");
            assert!(changed[0].starts_with(&name), "{changed:?}");
        }
        let added = doc.replace("|---|\n", "|---|\n| AI-Z9 | A rule. | derived |\n");
        assert_eq!(
            differences(&added),
            ["AI-Z9: the table has a row and the code no rule"]
        );
    }

    #[test]
    fn a_table_that_cannot_be_read_is_a_difference() {
        let doc = right();
        let gone = differences(&doc.replace(HEADER, "| Rule | Text |"));
        assert_eq!(gone.len(), 1, "{gone:?}");
        assert!(gone[0].starts_with("the document has no table"), "{gone:?}");

        let cut = differences(&doc.replace("|---|\n", "|---|\n| AI-Z9 | A rule. |\n"));
        assert_eq!(
            cut,
            ["a row does not have three cells: | AI-Z9 | A rule. |"]
        );
    }

    /// A right table does not cover for another one, or for rows a reader
    /// takes for rules, and is itself one a reader sees.
    #[test]
    fn a_second_table_a_loose_row_and_a_hidden_table_are_each_named() {
        let doc = right();
        let named = |doc: &str, what: &str| {
            let found = differences(doc);
            assert!(found.iter().any(|f| f.contains(what)), "{found:?}\n{doc}");
        };
        let table = &doc[doc.find(HEADER).unwrap()..doc.find("\nmore").unwrap()];

        // The right copy in a comment above a table with other columns.
        let reshaped = "| Id | Label | Text |\n|---|---|---|\n| AI-S1 | derived | Other. |\n";
        let stale = format!("<!--\n{table}-->\n\n{reshaped}");
        named(&stale, "inside an HTML comment");
        named(
            &stale,
            "outside the rule table: | AI-S1 | derived | Other. |",
        );
        for (open, close) in [("```", "```"), ("~~~~ text", "~~~~"), ("> ```", "> ```")] {
            named(&format!("{open}\n{table}{close}\n"), "inside a code fence");
        }
        // What was closed before the table hides nothing.
        for closed in [
            "```\nx\n```\n",
            "<!-- x -->\n",
            "<!--\n```\n-->\n",
            "```x```\n",
        ] {
            assert_eq!(differences(&format!("{closed}{doc}")), Vec::<String>::new());
        }

        // Another table, before or after, in the same header or one respaced.
        for header in [
            HEADER,
            "|Rule|Statement|Label of the value|",
            "> | **Rule** | Statement | Label of the value |",
        ] {
            let other = format!("{header}\n|---|---|---|\n| AI-S1 | Other. | derived |\n");
            named(&format!("{doc}\n{other}"), "more than one rule table");
            named(&format!("{other}\n{doc}"), "more than one rule table");
        }

        // A row after the blank line that ends the table, however written.
        for row in [
            "| AI-S1 | Other. | derived |",
            "  |AI-S1| Other. |",
            "> | `AI-S1` | Other. |",
            "**AI-S1** | Other.",
        ] {
            named(
                &format!("{doc}\n{row}\n"),
                "a rule's row outside the rule table",
            );
            named(
                &format!("{row}\n\n{doc}"),
                "a rule's row outside the rule table",
            );
        }
    }

    #[test]
    fn a_statement_is_plain_text_a_table_cell_can_hold() {
        for r in RuleId::ALL {
            assert!(r.name().starts_with("AI-"));
            assert!(r.statement().ends_with('.'), "{r}");
            assert!(!r.statement().contains(['`', '|', '\n']), "{r}");
        }
    }
}
