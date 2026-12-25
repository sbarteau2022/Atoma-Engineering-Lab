#!/bin/bash
# steps 2, 3, (4 unless SKIP4=1), 5: native only. One at a time.
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1eenv.sh; S=/private/tmp/claude-501/s/979507835553/scratchpad
cd "$R"; [ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
mkdir -p $E/s2 $E/s5
$S/step.sh $E/s2/native.log native/rt/tests/run_tests.sh test_mlx_fx_gdn test_mlx_model_executor test_engine; echo "s2 rc=$?"
grep -n "a_replay_of_the_accepted_rows_gives_the_state_the_chain_had_there" -A4 $E/s2/native.log | head -8
D=$E/gdn-replay-dry/$H; mkdir -p $(dirname $D)
$S/step.sh $E/gdn-replay-dry.log scripts/bench/gdn_replay.sh --dry-run $D; echo "s3 rc=$?"
git status --porcelain | head -3
if [ "${SKIP4:-0}" != 1 ]; then
  P=$E/rows-probe/$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $(dirname $P)
  env -u APPLEGPU_DIR $S/step.sh $E/rows-probe.log native/rt/tools/run_rows_probe.sh $P; echo "s4 rc=$?"
fi
for g in "test_exact_qmv test_mlx_exact_qmv test_mlx_step_program" "test_fx test_fx_qmv test_fx_kernels test_mlx_fx_qmv" "test_fx_ops test_mlx_fx_ops" "test_mlx_fx_attn" "test_fx_gdn test_mlx_fx_gdn"; do
  n=$(echo $g | tr ' ' '+'); $S/step.sh $E/s5/$n.log native/rt/tests/run_tests.sh $g; echo "s5 $g rc=$?"
done
git status --porcelain | head -3
