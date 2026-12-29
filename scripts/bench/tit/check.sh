#!/usr/bin/env bash
# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
# From a bundle use its tools.json. In a checkout extract the two archives.
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${PYTHON:-python3}
"$python_bin" -m unittest discover -s . -p 'test_tit.py' -v
if [[ ! -f tools.json ]]; then
  "$python_bin" extract.py
fi
if [[ -f test-17/report.json ]]; then
  "$python_bin" replay.py tools.json test-17 --passes 1
  "$python_bin" summarize.py test-*/report.json
else
  "$python_bin" run.py tools.json "development-$(date +%s)"
fi
