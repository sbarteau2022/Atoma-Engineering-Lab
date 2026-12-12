//! AtomaIntelligence at the process edge (ONE_MIND.md §3.4.4).
//!
//! `om-server intel` prints what was identified on this machine and what was
//! resolved from it, and names the hole behind everything that could not be
//! resolved. `GET /v1/engine` carries the same machine record and kernel
//! sets as JSON (this crate is outside the model boundary).

use om_intel::{thread_plan, Evidence, KernelClass, RuleId, SubstrateClass, REGISTRY};
use om_ir::substrate::{Backend, Substrate};
use om_ir::{HoleId, OmError};
use std::fmt::Write;

/// The text `om-server intel` prints for `substrate`.
pub fn report(substrate: &Substrate) -> String {
    let mut out = String::new();
    let class = SubstrateClass::of(substrate);
    // Writing to a String cannot fail.
    let _ = writeln!(out, "AtomaIntelligence (ONE_MIND.md section 3.4.4)\n");
    let _ = writeln!(out, "machine, as the probe read it");
    let _ = writeln!(out, "  {substrate}");
    let _ = writeln!(
        out,
        "  substrate_class=\"{class}\" [{} {}]\n",
        RuleId::S1,
        Evidence::Probed.name()
    );

    let _ = writeln!(out, "kernel sets in this build");
    for set in REGISTRY {
        let parity = set
            .certified
            .iter()
            .map(|(c, row)| format!("{c} {row}"))
            .collect::<Vec<_>>()
            .join(", ");
        let here = match set.usable_on(substrate) {
            Ok(row) => format!("yes (ledger row {row})"),
            Err(why) => format!("no, {why}"),
        };
        let _ = writeln!(
            out,
            "  {}  class={} backend={} storage={} parity=[{parity}] usable_here={here}",
            set.id.name(),
            set.class.name(),
            set.backend.name(),
            set.storage.name(),
        );
    }
    if !REGISTRY.iter().any(|s| s.class == KernelClass::Throughput) {
        let _ = writeln!(
            out,
            "  no throughput kernel set is registered, so a serving activation answers: {}",
            OmError::hole(HoleId::Kernel01)
        );
    }

    let t = thread_plan(substrate);
    let _ = writeln!(out, "\nthreads");
    let _ = writeln!(
        out,
        "  edge_threads={} [{} {}] (what `--edge-threads auto` applies)",
        t.edge_threads,
        RuleId::T1,
        Evidence::Designed.name()
    );
    let _ = writeln!(
        out,
        "  engine_threads={} planner_threads={} (cores left free for them; no engine is linked: {})",
        t.engine_threads,
        t.planner_threads,
        HoleId::Engine01
    );

    let _ = writeln!(out, "\nnot resolved yet, and the hole behind each");
    for (what, hole) in [
        (
            "accelerator record (device, memory budget)",
            HoleId::Accel01,
        ),
        ("model facts from a checkpoint", HoleId::Discover01),
        ("measured working reserve", HoleId::Calib01),
    ] {
        let _ = writeln!(out, "  {what}: {}", OmError::hole(hole));
    }
    let _ = writeln!(
        out,
        "  The memory rules (AI-M1 to AI-M4, AI-P1 to AI-P5, AI-Q1 to AI-Q3, AI-V1) need those\n  \
         three inputs. They are exercised on real architectures in crates/om-intel/tests."
    );

    let _ = writeln!(out, "\nrules");
    for r in RuleId::ALL {
        let _ = writeln!(out, "  {}  {}", r.code(), r.statement());
    }
    out
}

/// The machine record for `GET /v1/engine`.
pub fn machine_json(s: &Substrate) -> serde_json::Value {
    serde_json::json!({
        "os": s.os.name(),
        "arch": s.arch.name(),
        "logical_cores": s.logical_cores,
        "perf_cores": s.perf_cores,
        "memory_bytes": s.memory_bytes,
        "page_bytes": s.page_bytes,
        "backends": Backend::ALL
            .iter()
            .filter(|b| s.backends.has(**b))
            .map(|b| b.name())
            .collect::<Vec<_>>(),
        "cpu": s.cpu_name,
    })
}

/// The registered kernel sets and whether each is usable on `s`.
pub fn kernel_sets_json(s: &Substrate) -> serde_json::Value {
    REGISTRY
        .iter()
        .map(|set| {
            let (usable, detail) = match set.usable_on(s) {
                Ok(row) => (true, format!("ledger row {row}")),
                Err(why) => (false, why.to_string()),
            };
            serde_json::json!({
                "name": set.id.name(),
                "class": set.class.name(),
                "backend": set.backend.name(),
                "storage": set.storage.name(),
                "usable": usable,
                "detail": detail,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_names_this_machine_its_kernel_sets_and_every_open_hole() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let text = report(&machine);
        println!("{text}");
        assert!(text.contains(&machine.to_string()));
        assert!(text.contains("reference-oracle  class=oracle backend=reference storage=f32"));
        for hole in [
            HoleId::Kernel01,
            HoleId::Accel01,
            HoleId::Discover01,
            HoleId::Calib01,
            HoleId::Engine01,
        ] {
            assert!(text.contains(hole.code()), "{hole} is missing");
        }
        for r in RuleId::ALL {
            assert!(text.contains(r.code()), "{r} is missing");
        }
        assert_eq!(
            report(&machine),
            text,
            "the report is a function of the record"
        );
    }
}
