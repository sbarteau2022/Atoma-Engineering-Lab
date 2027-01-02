//! What a price list may say.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

use om_task::json::Had;
use om_task::prices::{cost_json, dollars, Counts, Prices};

fn list(read: &str, source: &str) -> Result<Prices, String> {
    let line = format!("model m read {read} source {source} input 1 output 2 thinking in_output");
    Prices::parse(format!("om-prices v1\n{line}\n").as_bytes())
}

/// TSK-7: the day is a day and the source is an address.
#[test]
fn a_day_of_no_month_and_an_address_of_no_host_are_refused_by_line() {
    assert!(list("2026-12-31", "https://example.org/p").is_ok());
    for read in ["2026-13-01", "2026-00-10", "2026-12-32", "2026-02-31"] {
        let why = list(read, "https://example.org/p").unwrap_err();
        assert!(
            why.contains("line 2") && why.contains("read"),
            "{read}: {why}"
        );
    }
    assert!(list("2026-12-31", "https://1.example/p").is_ok());
    for source in [
        "https://",
        "https:///p",
        "https://?q",
        "https://.example.org",
        "https://-x",
        "https://:443/p",
        "https://@example.org",
    ] {
        let why = list("2026-12-31", source).unwrap_err();
        assert!(
            why.contains("line 2") && why.contains("source"),
            "{source}: {why}"
        );
    }
}

const LIST: &str = "om-prices v1\n# test list\nmodel m read 2026-12-28 source https://example.org/p input 300000 output 2500000 cached 75000 thinking in_output\nmodel free read 2026-12-28 source https://example.org/f input 0 output 0 thinking in_output\nmodel apart read 2026-12-28 source https://example.org/a input 1 output 2 thinking 3\n";

fn counts(i: Had<u64>, o: Had<u64>, t: Had<u64>, c: Had<u64>) -> Counts {
    Counts {
        input: i,
        output: o,
        thinking: t,
        cached_reported: c.clone().unwrap_or(0),
        cached: c,
    }
}

#[test]
fn a_cost_is_tokens_times_price_exactly() {
    let p = Prices::parse(LIST.as_bytes()).unwrap();
    // 1000 input of which 400 cached, 200 output:
    // 600 * 300000 + 400 * 75000 + 200 * 2500000 = 710,000,000 pico-dollars.
    let m = &p.models["m"];
    let c = m
        .cost(&counts(Ok(1000), Ok(200), Err("n/a".into()), Ok(400)))
        .unwrap();
    assert_eq!(c, 600 * 300_000 + 400 * 75_000 + 200 * 2_500_000);
    assert_eq!(dollars(c), "0.000710000000");
    assert_eq!(
        p.models["free"].cost(&counts(Ok(9), Ok(9), Err("x".into()), Err("x".into()))),
        Ok(0)
    );
    assert_eq!(
        p.models["apart"].cost(&counts(Ok(1), Ok(1), Ok(1), Err("x".into()))),
        Ok(6)
    );
}

#[test]
fn what_is_not_known_leaves_the_cost_absent() {
    let p = Prices::parse(LIST.as_bytes()).unwrap();
    let why = p.models["m"]
        .cost(&counts(Ok(1), Ok(1), Ok(0), Err("not reported".into())))
        .unwrap_err();
    assert!(why.contains("cached count is not known"), "{why}");
    let why = p.models["apart"]
        .cost(&counts(Ok(1), Ok(1), Err("none".into()), Ok(0)))
        .unwrap_err();
    assert!(why.contains("thinking count is not known"), "{why}");
    let why = p.models["apart"]
        .cost(&counts(Ok(10), Ok(1), Ok(0), Ok(4)))
        .unwrap_err();
    assert!(why.contains("no cached price"), "{why}");
    assert_eq!(
        p.models["free"].cost(&counts(Ok(10), Ok(1), Ok(0), Ok(4))),
        Ok(0)
    );
    let (had, _) = cost_json(
        &Ok("other".into()),
        Some(&p),
        &counts(Ok(1), Ok(1), Ok(0), Ok(0)),
    );
    assert!(had.unwrap_err().contains("does not name"));
    let (had, _) = cost_json(&Ok("m".into()), None, &counts(Ok(1), Ok(1), Ok(0), Ok(0)));
    assert!(had.unwrap_err().contains("no price list"));
}

#[test]
fn a_list_it_does_not_understand_is_refused_by_line() {
    for bad in [
        "om-prices v2\n",
        "om-prices v1\nmodel m read 2026-12-28 source https://x input 1 output 1\n",
        "om-prices v1\nmodel m read 28-12-2026 source https://x input 1 output 1 thinking in_output\n",
        "om-prices v1\nmodel m read 2026-12-28 source http://x input 1 output 1 thinking in_output\n",
        "om-prices v1\nmodel m read 2026-12-28 source https://x input 0.3 output 1 thinking in_output\n",
        "om-prices v1\nmodel m read 2026-12-28 source https://x input 1 output 1 thinking in_output colour red\n",
    ] {
        assert!(Prices::parse(bad.as_bytes()).is_err(), "{bad}");
    }
}

/// The list kept in the repository (`evidence/prices/om-prices.txt`) reads,
/// and each of its models is priced as its source page said on the day read.
#[test]
fn the_repository_s_list_reads() {
    let p = Prices::parse(include_bytes!("../../../evidence/prices/om-prices.txt")).unwrap();
    let sonnet = &p.models["claude-sonnet-5-5"];
    // 1,000 input of which 200 cached, 100 output: 800 * 2 + 200 * 0.10 + 100 * 10 dollars per million.
    assert_eq!(
        sonnet.cost(&counts(Ok(1000), Ok(100), Ok(0), Ok(200))),
        Ok(800 * 2_000_000 + 200 * 100_000 + 100 * 10_000_000)
    );
    for free in ["Beam-1.0-501B-A23B", "gemini-4-hydrogen"] {
        assert_eq!(
            p.models[free].cost(&counts(Ok(1000), Ok(100), Ok(0), Ok(200))),
            Ok(0),
            "{free}"
        );
    }
}
