//! What a dispatch's coordinator reads from outside its policy file: the
//! past runs its spend envelope is taken over, and the endpoint of its model
//! answerer (findings 4 and 1 of the outside review, ONE_MIND.md §8.4.74).
//!
//! ```text
//! "envelope past " sha256-hex " " margin_permille
//!     the 75th percentile of the spends of the runs in an `om-loop
//!     past-runs` file (each run's prompt and completion tokens, every turn),
//!     times the margin; the file is given with `--past-runs FILE`, must
//!     have this digest, and is kept at `plan/past-runs.txt` beside the
//!     policy file, so `verify` and `recover-coord` compute the same number.
//! "answerer model " endpoint " " model " " window " " (key-env | "-")
//!     the coordinator's own model answers each proposal (om-coord's
//!     `ModelAnswerer`); its question and reply are `Asked` entries of the
//!     coordinator's chain, and a replay answers from them and calls no
//!     model. The window is stated (nothing is asked of the endpoint before
//!     the run), and `key-env` names the variable holding the key, never the
//!     key. Its identity is in the policy, so the record binds it.
//! ```
//!
//! Refused by name, when the dispatch starts: a past-runs file whose digest
//! is not the line's, or that is not a past-runs file; an answerer whose
//! model is the children's (`--model` of the template): a model does not
//! approve its own proposals (the harness scope's governance rule, no
//! self-approval). What is not checked: that the past runs are of the same
//! model and kind of task, which is the operator's claim, as for
//! `om-loop past-runs` itself.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried.

use crate::dispatch::template_value;
use crate::dispatch::{decimal, digest_from_hex};
use crate::past_runs::PastRuns;
use crate::port::{stated_identity, HttpConfig, HttpModelPort};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::SpendEnvelope;
use om_harness::ir::harness_loop::Sampling;
use om_harness::sha256;
use std::path::Path;

/// Where the past runs of a dispatch's envelope are kept, under OUT.
pub const PAST_RUNS_FILE: &str = "plan/past-runs.txt";

/// The fewest tokens an answerer's stated window may be: its question (the
/// proposal and the evidence of earlier failures) and its reply must fit.
pub const MIN_ANSWERER_WINDOW: u32 = 4096;

/// The most tokens an answerer's reply may have. An amend is at most
/// `MAX_BUS_TEXT_BYTES` bytes, and a longer reply is refused, so more would
/// be spent for nothing.
pub const ANSWERER_MAX_OUTPUT_TOKENS: u32 = 1024;

/// The `envelope past` line: the file's digest and the margin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvelopeFrom {
    pub file: Digest32,
    pub margin_permille: u32,
}

/// The `answerer model` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnswererEndpoint {
    pub base: String,
    pub model: String,
    pub window: u32,
    pub key_env: Option<String>,
}

/// A [`decimal`] of at least 1 that fits.
fn count(v: &str) -> Option<u32> {
    u32::try_from(decimal(v.as_bytes())?)
        .ok()
        .filter(|n| *n > 0)
}

impl EnvelopeFrom {
    /// The value of an `envelope` line after `past `.
    pub fn parse(v: &str) -> Result<EnvelopeFrom, String> {
        let mut f = v.split(' ');
        let (Some(file), Some(margin), None) = (f.next(), f.next(), f.next()) else {
            return Err(
                "`envelope past` takes the past-runs file's sha256 and a margin in thousandths"
                    .to_string(),
            );
        };
        let file = digest_from_hex(file)
            .ok_or("the past-runs file's sha256 is 64 lowercase hex digits")?;
        let margin_permille =
            count(margin).ok_or("the envelope's margin is a decimal of thousandths, at least 1")?;
        Ok(EnvelopeFrom {
            file,
            margin_permille,
        })
    }

    /// The envelope over `bytes`, which must be the named file: the spend of
    /// each of its runs is the prompt and completion tokens of every turn
    /// (what the monitor counts as spent), and every run counts, accepted or
    /// failed, since each ran to its end.
    pub fn envelope(&self, bytes: &[u8]) -> Result<SpendEnvelope, String> {
        let got = sha256(bytes);
        if got != self.file {
            return Err(format!(
                "the past-runs file is not the one the policy names (policy={}, file={got})",
                self.file
            ));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| "the past-runs file is not UTF-8")?;
        let past = PastRuns::decode(text)?;
        let spends: Vec<u64> = past
            .runs
            .iter()
            .map(|r| {
                r.turns
                    .iter()
                    .map(|t| u64::from(t.prompt) + u64::from(t.completion))
                    .sum()
            })
            .collect();
        SpendEnvelope::from_spends(&spends, self.margin_permille).map_err(|e| e.to_string())
    }
}

impl AnswererEndpoint {
    /// The value of an `answerer` line after `model `.
    pub fn parse(v: &str) -> Result<AnswererEndpoint, String> {
        let mut f = v.split(' ');
        let (Some(base), Some(model), Some(window), Some(key), None) =
            (f.next(), f.next(), f.next(), f.next(), f.next())
        else {
            return Err(
                "`answerer model` takes an endpoint, a model, a context window and a key variable (or -)"
                    .to_string(),
            );
        };
        let window = count(window)
            .filter(|w| *w >= MIN_ANSWERER_WINDOW)
            .ok_or(format!(
                "the answerer's context window is a decimal of at least {MIN_ANSWERER_WINDOW}"
            ))?;
        let key_env = match key {
            "-" => None,
            k if !k.is_empty()
                && k.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_') =>
            {
                Some(k.to_string())
            }
            _ => return Err("the answerer's key variable is a NAME_LIKE_THIS, or -".to_string()),
        };
        let e = AnswererEndpoint {
            base: base.trim_end_matches('/').to_string(),
            model: model.to_string(),
            window,
            key_env,
        };
        e.identity()?;
        Ok(e)
    }

    /// The identity the port will have, without the key in hand.
    pub fn identity(&self) -> Result<Digest32, String> {
        stated_identity(&self.base, &self.model, self.key_env.is_some(), self.window)
            .map_err(|e| format!("the answerer's endpoint: {e}"))
    }

    /// Opens the port. The key is read from its variable here, and only here.
    pub fn connect(&self) -> Result<HttpModelPort, String> {
        let mut config = HttpConfig::new(&self.base, &self.model);
        config.context_window = Some(self.window);
        if let Some(var) = &self.key_env {
            config.bearer = Some(
                om_hosted::endpoint::Secret::from_env(var)
                    .map_err(|e| format!("the answerer's key: {e}"))?,
            );
        }
        let (port, _) =
            HttpModelPort::connect(config).map_err(|e| format!("the answerer's endpoint: {e}"))?;
        Ok(port)
    }

    /// Refuses an answerer whose model is the children's: no self-approval.
    pub fn check_not_the_children_s(&self, template_args: &[String]) -> Result<(), String> {
        let children = template_value(template_args, "--model");
        if children == Some(self.model.as_str()) {
            return Err(format!(
                "the coordinator's answerer is the children's own model ({}): a model does not approve its own proposals; name another model",
                self.model
            ));
        }
        Ok(())
    }

    /// The answerer's sampling: greedy (`om-server` refuses any other
    /// temperature), and a reply no longer than an amend can be.
    pub fn sampling(&self) -> Sampling {
        Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: ANSWERER_MAX_OUTPUT_TOKENS,
            seed: None,
        }
    }
}

/// Reads the kept past-runs file under OUT.
pub fn read_kept(out: &Path) -> Result<Vec<u8>, String> {
    crate::tree::read_record(&out.join(PAST_RUNS_FILE))
        .map_err(|e| format!("cannot read {PAST_RUNS_FILE}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAST: &str = "om-past-runs 1\ncached_price_permille 100\nrun 0101010101010101010101010101010101010101010101010101010101010101 2\n100 50 0\n200 50 0\nrun 0202020202020202020202020202020202020202020202020202020202020202 1\n1000 0 0\nrun 0303030303030303030303030303030303030303030303030303030303030303 1\n300 100 0\nrun 0404040404040404040404040404040404040404040404040404040404040404 1\n50 50 0\n";

    #[test]
    fn the_envelope_is_the_75th_percentile_of_the_runs_spends_times_the_margin() {
        let file = sha256(PAST.as_bytes());
        let e = EnvelopeFrom::parse(&format!("{file} 1500")).unwrap();
        // Spends 400, 1000, 400, 100: sorted 100 400 400 1000, rank 3 -> 400.
        let env = e.envelope(PAST.as_bytes()).unwrap();
        assert_eq!((env.tokens, env.runs, env.margin_permille), (600, 4, 1500));
        let other = PAST.replace("1000 0 0", "1000 1 0");
        assert!(e
            .envelope(other.as_bytes())
            .unwrap_err()
            .contains("not the one"));
        for bad in [
            format!("{file}"),
            format!("{file} 0"),
            format!("{file} 01"),
            format!("{file} +5"),
            format!("{file} 4294967296"),
            format!("{} 10", "AB".repeat(32)),
            "AB 10".to_string(),
        ] {
            assert!(EnvelopeFrom::parse(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_answerer_line_reads_and_is_refused_for_the_children_s_model() {
        let a = AnswererEndpoint::parse("http://127.0.0.1:8080 judge 8192 BEAM_KEY").unwrap();
        assert_eq!(a.key_env.as_deref(), Some("BEAM_KEY"));
        assert_eq!(a.identity().unwrap(), a.identity().unwrap());
        let other = AnswererEndpoint::parse("http://127.0.0.1:8080 judge 8192 -").unwrap();
        assert_ne!(a.identity().unwrap(), other.identity().unwrap());
        let args: Vec<String> = ["--model", "judge"].iter().map(|s| s.to_string()).collect();
        assert!(a
            .check_not_the_children_s(&args)
            .unwrap_err()
            .contains("own proposals"));
        let args: Vec<String> = ["--model", "worker"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        a.check_not_the_children_s(&args).unwrap();
        // A run takes the last value of an option given twice.
        let twice = ["--model", "worker", "--model", "judge"].map(str::to_string);
        a.check_not_the_children_s(&twice).unwrap_err();
        for bad in [
            "http://127.0.0.1:8080 judge 100 -",
            "http://127.0.0.1:8080 judge 8192",
            "http://127.0.0.1:8080 judge 8192 key",
            "http://example.com:80 judge 8192 KEY",
            "http://127.0.0.1:8080/v1 judge 8192 -",
        ] {
            assert!(AnswererEndpoint::parse(bad).is_err(), "{bad}");
        }
    }
}
