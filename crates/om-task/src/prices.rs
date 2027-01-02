//! What a run's model calls cost, from a dated price list (packet ENERGY-1,
//! ONE_MIND.md §8.4.83).
//!
//! A price is a whole number of micro-dollars per million tokens, which is
//! the same number as pico-dollars per token, so a cost is `tokens × price`
//! pico-dollars, exactly: no float, no rounding, no sum done by hand.
//!
//! ```text
//! om-prices v1
//! # a comment
//! model <name> read <YYYY-MM-DD> source <url> input <p> output <p> [cached <p>] thinking <in_output|p>
//! ```
//!
//! - `name` is the name given to `om-loop --model`, the one the provider
//!   bills (`model.name` beside the run holds it).
//! - `read` is the day the price was read at `source`; a list gives the
//!   price of that day, never of the day of the run.
//! - `cached <p>`: the price of an input token the provider served from its
//!   cache. Without it, every input token is priced as `input`, and a run
//!   whose endpoint reports a cached token has its cost absent. With it, the
//!   endpoint must report how many of the input tokens were cached, or the
//!   cost is absent: pricing them all as `input` would be too high.
//! - `thinking in_output`: the endpoint's output count holds the thinking
//!   tokens. `thinking <p>`: it does not, and they are billed at `p`; the
//!   endpoint must then report them, or the cost is absent.
//! - A model served for nothing (an own server, a free tier) is written with
//!   prices of 0, so a free run says 0 because a list said so, never because
//!   nothing was known.
//!
//! A model the list does not name, a run with no `model.name`, a count the
//! endpoint did not give: each leaves the cost absent with that reason.
//!
//! Provenance: written in this repository (2026-12-28). No source file is
//! carried.

use crate::json::{Had, Json};
use om_ir::digest::Digest32;
use std::collections::BTreeMap;

/// The list's name in a report's folder.
pub const FILE_PRICES: &str = "prices.txt";
const FIRST_LINE: &str = "om-prices v1";

/// How thinking tokens are billed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Thinking {
    InOutput,
    Apart(u64),
}

/// One model's prices, in pico-dollars per token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Price {
    pub read: String,
    pub source: String,
    pub input: u64,
    pub output: u64,
    pub cached: Option<u64>,
    pub(crate) thinking: Thinking,
}

/// A price list, and the digest of its bytes (which the report names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prices {
    pub digest: Digest32,
    /// The list as given: a report keeps it as `prices.txt`, so it can be
    /// checked again with nothing else.
    pub bytes: Vec<u8>,
    pub models: BTreeMap<String, Price>,
}

/// The counts a run's endpoint reported, each summed or absent with why.
pub struct Counts {
    pub input: Had<u64>,
    pub output: Had<u64>,
    pub thinking: Had<u64>,
    pub cached: Had<u64>,
    /// The cached tokens that replies did report, summed: above zero, some
    /// input was served from the cache, whatever `cached` can say.
    pub cached_reported: u64,
}

impl Prices {
    /// Reads a list; anything it does not understand is refused by line.
    pub fn parse(bytes: &[u8]) -> Result<Prices, String> {
        let text =
            std::str::from_utf8(bytes).map_err(|_| "prices: the list is not UTF-8".to_string())?;
        let mut lines = text.lines().enumerate();
        if lines.next().map(|(_, l)| l) != Some(FIRST_LINE) {
            return Err("prices: the first line is not \"om-prices v1\"".into());
        }
        let mut models = BTreeMap::new();
        for (n, line) in lines {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |why: &str| format!("prices: line {}: {why}", n + 1);
            let words: Vec<&str> = line.split_whitespace().collect();
            if !words.len().is_multiple_of(2) {
                return Err(bad("words must come in pairs: a key and its value"));
            }
            let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
            for pair in words.chunks(2) {
                if fields.insert(pair[0], pair[1]).is_some() {
                    return Err(bad(&format!("{} is given twice", pair[0])));
                }
            }
            let take = |k: &str| {
                fields
                    .get(k)
                    .copied()
                    .ok_or_else(|| bad(&format!("no {k}")))
            };
            let price = |k: &str, v: &str| {
                v.parse::<u64>().map_err(|_| {
                    bad(&format!(
                        "{k} is not a whole number of micro-dollars per million tokens: {v:?}"
                    ))
                })
            };
            for k in fields.keys() {
                if ![
                    "model", "read", "source", "input", "output", "cached", "thinking",
                ]
                .contains(k)
                {
                    return Err(bad(&format!("an unknown key {k:?}")));
                }
            }
            let read = take("read")?;
            om_prereg::check_date(read).map_err(|e| bad(&format!("read is not a day: {e}")))?;
            let source = take("source")?;
            let host = source.strip_prefix("https://");
            if !host.is_some_and(|h| h.starts_with(|c: char| c.is_ascii_alphanumeric())) {
                return Err(bad("source is not an https address"));
            }
            let thinking = match take("thinking")? {
                "in_output" => Thinking::InOutput,
                p => Thinking::Apart(price("thinking", p)?),
            };
            let entry = Price {
                read: read.into(),
                source: source.into(),
                input: price("input", take("input")?)?,
                output: price("output", take("output")?)?,
                cached: fields
                    .get("cached")
                    .map(|p| price("cached", p))
                    .transpose()?,
                thinking,
            };
            if models.insert(take("model")?.to_string(), entry).is_some() {
                return Err(bad("the model is priced twice"));
            }
        }
        Ok(Prices {
            digest: om_harness::sha256(bytes),
            bytes: bytes.to_vec(),
            models,
        })
    }
}

impl Price {
    /// The cost in pico-dollars of a run's counts.
    pub fn cost(&self, c: &Counts) -> Had<u64> {
        let need = |what: &str, h: &Had<u64>| {
            h.clone()
                .map_err(|why| format!("the {what} tokens are not known: {why}"))
        };
        let input = need("input", &c.input)?;
        let output = need("output", &c.output)?;
        let mul = |n: u64, p: u64| {
            n.checked_mul(p)
                .ok_or_else(|| "the cost is too large to hold".to_string())
        };
        let mut sum = match self.cached {
            // With no cached price every input token is priced as `input`, which is
            // the bill only if none was served from the cache: a reported hit would
            // make that sum too high, so it is refused, not written. A free model
            // costs nothing either way.
            None => {
                let n = c.cached_reported;
                if n > 0 && self.input > 0 {
                    return Err(format!(
                        "the endpoint reported {n} cached input tokens and the list gives no cached price"
                    ));
                }
                mul(input, self.input)?
            }
            Some(cp) => {
                let cached = c.cached.clone().map_err(|why| {
                    format!("the list prices cached input apart, and the cached count is not known: {why}")
                })?;
                let fresh = input.checked_sub(cached).ok_or_else(|| {
                    format!("the endpoint reported more cached tokens ({cached}) than input tokens ({input})")
                })?;
                mul(fresh, self.input)?
                    .checked_add(mul(cached, cp)?)
                    .ok_or("the cost is too large to hold")?
            }
        };
        sum = sum
            .checked_add(mul(output, self.output)?)
            .ok_or("the cost is too large to hold")?;
        if let Thinking::Apart(tp) = self.thinking {
            let t = c.thinking.clone().map_err(|why| {
                format!("the list bills thinking apart from output, and the thinking count is not known: {why}")
            })?;
            sum = sum
                .checked_add(mul(t, tp)?)
                .ok_or("the cost is too large to hold")?;
        }
        Ok(sum)
    }
}

/// A cost in pico-dollars as dollars, by digits: `1234567` is `0.000001234567`.
pub fn dollars(pico: u64) -> String {
    let whole = pico / 1_000_000_000_000;
    let part = pico % 1_000_000_000_000;
    format!("{whole}.{part:012}")
}

/// The `cost` member of an agent's log.
pub fn cost_json(
    model: &Had<String>,
    prices: Option<&Prices>,
    counts: &Counts,
) -> (Had<u64>, Json) {
    let list = match prices {
        None => {
            let why = "no price list was given (om-report --prices FILE, or om-prices.txt beside om-loop and om-report)".to_string();
            return (Err(why.clone()), Json::Absent(why));
        }
        Some(p) => p,
    };
    let priced = model.clone().and_then(|name| {
        list.models
            .get(&name)
            .map(|p| (name.clone(), p))
            .ok_or_else(|| format!("the price list does not name the model {name:?}"))
    });
    let (name, price) = match priced {
        Err(why) => {
            return (
                Err(why.clone()),
                Json::Obj(vec![
                    ("prices", list.digest.into()),
                    ("pico_usd", Json::Absent(why)),
                ]),
            )
        }
        Ok(p) => p,
    };
    let cost = price.cost(counts);
    let json = Json::Obj(vec![
        ("prices", list.digest.into()),
        ("model", name.into()),
        ("price_read", price.read.as_str().into()),
        ("price_source", price.source.as_str().into()),
        ("pico_usd", cost.clone().into()),
        ("usd", cost.clone().map(dollars).into()),
    ]);
    (cost, json)
}
