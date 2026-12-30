//! The drafting rule of packet SPEC-D8 against the arm that LEFTOVERS-1
//! tested, and by hand on small texts.
//!
//! Provenance: written in this repository, 2026-12-28.

use om_regulator::counted::{Counted, Draft, Lengths, HISTORY, ROW};
use om_regulator::ir::chance::Price;

fn price(length: u8, hundredths: u32) -> Price {
    Price { length, hundredths }
}

/// R-042's prices on the M1 at 8 bit: a pass of 4 rows, of 2, and a step
/// that was not queued ahead.
const M1: [(u8, u32); 2] = [(3, 180), (1, 127)];
const AFTER: u32 = 36;

fn m1(after: u32) -> Counted {
    let prices = M1.map(|(l, h)| price(l, h));
    Counted::new(&prices, after, Lengths::Priced, HISTORY).unwrap()
}

/// A row that ranks `token` first and nothing the text holds after it.
fn row(token: u32) -> [u32; ROW] {
    std::array::from_fn(|i| if i == 0 { token } else { 900_000 + i as u32 })
}

/// Writes `text` after `rule`'s request 1, one token a step.
fn write(rule: &mut Counted, text: &[u32]) -> Vec<Draft> {
    let mut out = Vec::new();
    for &token in text {
        let before = *rule.text(1).unwrap().last().unwrap();
        let draft = rule.draft(1, 16, &[]);
        rule.pay(0, 1);
        rule.take(1, before, &[token], &[row(token)], &[]);
        out.push(draft);
    }
    out
}

#[test]
fn a_repeat_is_drafted_once_its_kind_has_been_right_and_never_past_a_cap_or_a_stop() {
    let text: Vec<u32> = (0..240).map(|i| i % 12).collect();
    let mut rule = m1(0);
    rule.open(1, &text[..24], false);
    let drafts = write(&mut rule, &text[24..]);
    assert!(drafts[0].tokens.is_empty(), "nothing was counted yet");
    assert_eq!(drafts.last().unwrap().tokens, [11, 0, 1].map(|t| t));
    // The next tokens are 0, 1, 2.
    let mut ask = |cap, stops: &[u32]| rule.draft(1, cap, stops).tokens;
    assert_eq!(ask(16, &[]), [0, 1, 2]);
    assert_eq!(ask(3, &[7]), [0, 1, 2]);
    // Two tokens have no price: one is drafted.
    assert_eq!(ask(2, &[]), [0]);
    assert_eq!(ask(16, &[2]), [0]);
    assert_eq!(ask(16, &[0]), []);
    assert_eq!(ask(0, &[]), []);
}

#[test]
fn a_draft_waits_for_the_step_that_is_queued_already() {
    let text: Vec<u32> = (0..240).map(|i| i % 12).collect();
    let mut rule = m1(AFTER);
    rule.open(1, &text[..24], false);
    let drafts = write(&mut rule, &text[24..]);
    // The steps above ignored every draft, so a held step is followed by one
    // that is asked again from idle, and that one by a queued one.
    let end = &drafts[drafts.len() - 4..];
    let held: Vec<bool> = end.iter().map(|d| d.hold).collect();
    assert!(held == [true, false, true, false] || held == [false, true, false, true]);
    for d in end {
        assert_eq!(d.tokens.is_empty(), d.hold, "{d:?}");
    }
}

#[test]
fn a_later_request_drafts_from_an_earlier_one_and_not_from_one_that_ran_alone() {
    let text: Vec<u32> = (100..200).collect();
    for alone in [false, true] {
        let mut rule = m1(0);
        rule.open(1, &text, alone);
        rule.close(1);
        rule.open(1, &text[..50], false);
        rule.draft(1, 16, &[]);
        let line: &[u32] = if alone { &[] } else { &[150, 151, 152] };
        assert_eq!(rule.line(1), Some(line), "alone={alone}");
    }
}

#[test]
fn rows_that_came_before_the_text_was_known_are_kept_and_the_runner_up_is_offered() {
    let mut rule = Counted::new(&[price(1, 101)], 0, Lengths::Priced, HISTORY).unwrap();
    // The model writes 5 after 9, and its runner-up 6 is right every time.
    let last = [(5, 700), (6, 800), (7, 5000), (8, 6000)];
    rule.take(1, 9, &[5], &[row(5)], &last);
    assert_eq!(rule.text(1), None);
    rule.open(1, &[3, 9, 5], false);
    let mut seen = Vec::new();
    for n in 0..60 {
        let d = rule.draft(1, 1, &[]).tokens;
        rule.pay(0, 1);
        // Two new tokens in turn, so that nothing repeats.
        let (token, next) = (10 + n, 11 + n);
        let row = [token, 0, 0, 0, 0, 0, 0, 0];
        rule.take(
            1,
            9 + n,
            &[token],
            &[row],
            &[(token, 700), (next, 800), (7, 5000)],
        );
        seen.push(d == [token]);
    }
    assert!(!seen[0] && seen[59], "{seen:?}");
}

#[test]
fn the_history_is_bounded_and_the_rule_stays_a_function_of_its_calls() {
    let run = || {
        let mut rule = Counted::new(&[price(3, 180)], 0, Lengths::Priced, 1000).unwrap();
        let mut out = Vec::new();
        for n in 0..12u32 {
            let text: Vec<u32> = (0..300).map(|i| (i * i + n % 3) % 97).collect();
            rule.open(1, &text[..20], false);
            out.extend(write(&mut rule, &text[20..]));
            rule.close(1);
        }
        out
    };
    assert_eq!(run(), run());
    assert!(run().iter().any(|d| !d.tokens.is_empty()));
}

#[test]
fn a_table_of_prices_that_cannot_hold_is_refused() {
    for (prices, after) in [
        (&[][..], 0),
        (&[price(1, 127), price(3, 180)][..], 0),
        (&[price(3, 400)][..], 0),
        (&[price(3, 180)][..], 100),
    ] {
        assert!(Counted::new(prices, after, Lengths::Any, HISTORY).is_err());
    }
}

/// Every chance of recorded replies against `schedule.py`: the line offered,
/// how much of it is drafted and whether the step holds. `OM_COUNTED` names
/// its output, `OM_COUNTED_PRICES` the drafts and hundredths it was run with
/// (`3=180,1=127,after=36`), `OM_COUNTED_LENGTHS` `any` or `priced`.
#[test]
#[ignore = "needs the output of scripts/bench/leftovers/schedule.py"]
fn the_rule_is_the_arm_that_was_tested_at_every_chance() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let bytes = std::fs::read(var("OM_COUNTED")).unwrap();
    let data: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let (mut prices, mut after) = (Vec::new(), 0);
    for part in var("OM_COUNTED_PRICES").split(',') {
        let (name, cost) = part.split_once('=').unwrap();
        match name {
            "after" => after = cost.parse().unwrap(),
            length => prices.push(price(length.parse().unwrap(), cost.parse().unwrap())),
        }
    }
    let lengths = match var("OM_COUNTED_LENGTHS").as_str() {
        "any" => Lengths::Any,
        "priced" => Lengths::Priced,
        other => panic!("no lengths {other}"),
    };
    let mut rule = Counted::new(&prices, after, lengths, usize::MAX).unwrap();
    let mut data = data.into_iter();
    let mut next = |n: usize| data.by_ref().take(n).collect::<Vec<u32>>();
    let requests: Vec<_> = (0..next(1)[0])
        .map(|_| {
            let size = next(2);
            let prompt = next(size[0] as usize);
            let rows: Vec<Vec<u32>> = (0..size[1]).map(|_| next(128)).collect();
            (prompt, rows)
        })
        .collect();
    let (mut chances, mut passes, mut spent) = (0u64, 0u64, std::time::Duration::ZERO);
    let mut other = 0u64;
    for (id, (prompt, rows)) in requests.iter().enumerate() {
        let id = id as u64;
        let top = |i: usize| -> [u32; ROW] { rows[i][..ROW].try_into().unwrap() };
        let last = |i: usize| -> Vec<(u32, u32)> {
            let (ids, odds) = rows[i].split_at(64);
            ids.iter().copied().zip(odds.iter().copied()).collect()
        };
        // The prompt's step: nobody asked it for a draft.
        rule.pay(0, 1);
        rule.take(
            id,
            *prompt.last().unwrap(),
            &[rows[0][0]],
            &[top(0)],
            &last(0),
        );
        let start: Vec<u32> = prompt.iter().copied().chain([rows[0][0]]).collect();
        rule.open(id, &start, false);
        let mut i = 1;
        while i < rows.len() {
            let clock = std::time::Instant::now();
            let got = rule.draft(id, 16, &[]);
            spent += clock.elapsed();
            let size = next(1)[0] as usize;
            let line = next(size);
            let (drafted, hold) = (next(1)[0] as usize, next(1)[0] == 1);
            let whole = rule.line(id).unwrap();
            if whole != line || got.tokens != line[..drafted] || got.hold != hold {
                other += 1;
                if other <= 10 {
                    println!(
                        "request {id} at {i}: {whole:?} {got:?}, tested {line:?} {drafted} {hold}"
                    );
                }
            }
            let right = (0..drafted.min(rows.len() - 1 - i))
                .take_while(|&n| rows[i + n][0] == line[n])
                .count();
            let at = i..i + right + 1;
            let before = rows[i - 1][0];
            let tokens: Vec<u32> = at.clone().map(|i| rows[i][0]).collect();
            let kept: Vec<_> = at.clone().map(top).collect();
            rule.pay(drafted, tokens.len());
            let clock = std::time::Instant::now();
            rule.take(id, before, &tokens, &kept, &last(at.end - 1));
            spent += clock.elapsed();
            (i, chances, passes) = (at.end, chances + 1, passes + 1);
        }
        rule.close(id);
    }
    assert_eq!(next(1), []);
    println!(
        "chances {chances}, other than tested {other}, {:.1} us a chance",
        spent.as_secs_f64() * 1e6 / passes as f64
    );
    assert_eq!(other, 0);
}

#[test]
fn a_line_is_as_long_as_what_is_counted_and_a_price_may_be_rounded_up() {
    let text: Vec<u32> = (0..240).map(|i| i % 12).collect();
    let run = |prices: &[Price], lengths| {
        let mut rule = Counted::new(prices, 0, lengths, HISTORY).unwrap();
        rule.open(1, &text[..24], false);
        write(&mut rule, &text[24..]);
        rule
    };
    // Sixteen drafts have a price, and twelve tokens are counted.
    let mut long = run(&[price(16, 160), price(1, 105)], Lengths::Priced);
    long.draft(1, 16, &[]);
    assert_eq!(long.line(1).unwrap().len(), 12);
    // Two drafts have no price of their own.
    let m1 = M1.map(|(l, h)| price(l, h));
    assert_eq!(run(&m1, Lengths::Priced).draft(1, 2, &[]).tokens, [0]);
    assert_eq!(run(&m1, Lengths::Any).draft(1, 2, &[]).tokens, [0, 1]);
    // A step of more drafts than any length costs nothing, and the pace
    // stays one token a step until something was paid for.
    let mut free = Counted::new(&m1, 0, Lengths::Priced, HISTORY).unwrap();
    free.open(1, &text[..24], false);
    for &token in &text[24..] {
        let before = *free.text(1).unwrap().last().unwrap();
        free.draft(1, 16, &[]);
        free.take(1, before, &[token], &[row(token)], &[]);
    }
    free.draft(1, 16, &[]);
    free.pay(9, 50);
    assert_eq!(free.draft(1, 16, &[]).tokens, [0, 1, 2]);
}
