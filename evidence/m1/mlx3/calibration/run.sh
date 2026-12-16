#!/usr/bin/env bash
# Calibration of PR-MLX-3 (ONE_MIND.md section 6): mlx-lm's arms only, no run of ours. From the repo root.
# Provenance: written for this repository, 2026-12-16. Consumer: rows.tsv and summary.txt beside it.
set -euo pipefail
PY=$HOME/baselines/mlx-lm/bin/python
D=evidence/m1/mlx3
export HF_HUB_OFFLINE=1
[ -e $D/calibration/rows.tsv ] && { echo "refused: rows.tsv exists; the calibration is taken once"; exit 2; }
[ -n "$(git status --porcelain)" ] && { echo "refused: the tree is not clean"; exit 2; }
{
  echo "commit $(git rev-parse HEAD)"
  date -u +"started %Y-%m-%dT%H:%M:%SZ"
  sw_vers | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string
  "$PY" -I -c 'import mlx.core as m, mlx_lm, numpy; print("mlx", m.__version__, "mlx_lm", mlx_lm.__version__, "numpy", numpy.__version__)'
  echo "cases_sha256 $(shasum -a 256 $D/cases-mlx3.txt | cut -d' ' -f1)"
} > $D/calibration/env.txt
for q in 8bit 4bit; do
  "$PY" -I -B sandbox/mlx-executor/parity/calibrate_mlx3.py "$HOME/models/Qwen3.5-0.8B-$q" $D/cases-mlx3.txt $D/calibration/rows.tsv $q
done
"$PY" -I -B scripts/verify/pr_mlx3.py bounds $D/calibration/rows.tsv $D/calibration/summary.txt
date -u +"finished %Y-%m-%dT%H:%M:%SZ" >> $D/calibration/env.txt
