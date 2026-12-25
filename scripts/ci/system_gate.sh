#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-24, packet SYS, ONE_MIND.md §8.4.50, gate G-SYS-0).
# The system gate: one command that runs the system and reports leg by leg what it proved.
# Usage: scripts/ci/system_gate.sh [--archived]
#
# Legs (each prints pass, FAIL with what failed, or "not run" with the reason):
#   1 recorded load   every session pinned in evidence/system/sessions.sha256, checked against its digest, served
#                     by the reference engine with its recorded replies forced token by token; every run replays.
#                     The committed relay records always; the three archived PR-HAR-1-API passes (162 sessions,
#                     prompts up to ~20k tokens on the CPU reference executor: hours) only with --archived.
#   30 s on a body    the built server answers a request body that stops coming 408 at its stated 30 s, not
#                     before and not 5 s later. It waits, so it is here and not in the gate job, which everyone
#                     waits for (ONE_MIND.md §3.3.1, Result 14).
#   2-4 harness, crash, verify
#                     om-loop --seal (jailed shell, MCP test server) against the reference engine (regulator in
#                     shadow) in its own process; the server is SIGKILLed mid-request, a second server takes the
#                     address, the run finishes; the loop log replays, the killed run verifies to its last whole
#                     checkpoint, the closed run against its manifest, the seal joins both; one planted fault per
#                     log (loop, edge, input, core) is refused by name.
#   seal              the run seal's own end-to-end test (packet SEAL).
#
# Honest limit: on the reference oracle the engine's tokens are noise and the vocabulary is bytes, so the gate
# proves the path (served, recorded, crash-safe, replayed), not a model. Not run here, owed (§8.4.50):
# om-loop dispatch --coord with two slices; a tool the model actually calls.
set -uo pipefail
cd "$(dirname "$0")/../.."
archived=0
case "${1:-}" in
    "") ;;
    --archived) archived=1 ;;
    *) echo "usage: system_gate.sh [--archived]" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { echo "usage: system_gate.sh [--archived]" >&2; exit 2; }

failed=0
report=()
leg() { # <name> <command...>: passes when the command does and says that at least one test ran
    local name=$1; shift
    echo "== system gate: $name"
    local log; log=$(mktemp)
    if "$@" 2>&1 | tee "$log" && grep -qE '^test result: ok\. [1-9][0-9]* passed' "$log"; then
        report+=("pass     $name")
    else
        report+=("FAIL     $name ($({ grep -m1 -E 'panicked|error|FAILED' "$log" || echo 'no test ran'; } | cut -c1-160))")
        failed=1
    fi
    rm -f "$log"
}

leg "1 recorded load (committed relay records)" \
    cargo test --locked --release -p om-server --test relay_load -- --exact \
    the_committed_sessions_are_served_with_their_replies_forced_and_replay --nocapture
if [ "$archived" = 0 ]; then
    report+=("not run  1 recorded load (archived PR-HAR-1-API passes): hours on the CPU oracle; run with --archived")
else
    leg "1 recorded load (archived PR-HAR-1-API passes)" \
        cargo test --locked --release -p om-server --test relay_load -- --ignored --exact \
        the_archived_sessions_are_served_with_their_replies_forced_and_replay --nocapture
fi
leg "30 s on a body that stalls, at the built server" \
    cargo test --locked --release -p om-server --test limits_attack -- --ignored --exact \
    a_body_that_stalls_is_answered_408_at_the_deadline
leg "2-4 harness on the engine, server kill, every log verifies, planted faults refused" \
    cargo test --locked -p om-harness-model --test suite -- --exact \
    system_gate::the_system_gate_survives_a_server_kill_and_every_log_verifies --nocapture
leg "seal end to end" \
    cargo test --locked -p om-harness-model --test suite -- --exact \
    seal_e2e::a_sealed_run_joins_every_served_call_and_any_edit_is_refused_by_name
report+=("not run  om-loop dispatch --coord with two slices: owed (§8.4.50)")
report+=("not run  a tool call made by the model: the reference oracle's tokens are noise")

echo
echo "== system gate report"
printf '%s\n' "${report[@]}"
exit "$failed"
