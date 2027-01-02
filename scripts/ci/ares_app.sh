#!/usr/bin/env bash
# The app edge's page, built and worked in a real browser (packet EDGE-7, ONE_MIND.md §3.4.2.1).
#
# Checks and compiles apps/ares with the pinned compiler, then runs the harness suite's browser test against the
# built page. It needs Node 22 or later and a Chrome (BROWSER names one that is not where page.mjs looks). SHOTS may
# name a folder for pictures.
#
# Provenance: written in this repository (2026-12-25, packet EDGE-7).
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
python3 -I -B scripts/checks/ares_app.py "$out/page"
said=$(OM_ARES_APP="$out/page" cargo test --package om-harness-model --test suite -- \
  --ignored --exact app_page::a_person_works_a_run_in_the_page --nocapture 2>&1 | tee /dev/stderr)
# A run of no test is not a pass.
grep -q '^test result: ok. 1 passed' <<<"$said"
# The board of a report (packet BOARD-1): what it shows of two recorded runs, against the records.
cargo build --package om-report
python3 -I -B scripts/checks/board_page.py target/debug/om-report
