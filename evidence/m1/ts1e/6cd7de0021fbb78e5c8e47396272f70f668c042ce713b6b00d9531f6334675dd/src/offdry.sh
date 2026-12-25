#!/bin/bash
cd "~/Atoma Engineering Lab Unified Repo/wt-117" || exit 1
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
{ date -u; sysctl vm.swapusage; } 
scripts/bench/off_restore.sh --dry-run evidence/m1/ts1e/6cd7de00/off-dry
echo "exit $?"; date -u; sysctl vm.swapusage
