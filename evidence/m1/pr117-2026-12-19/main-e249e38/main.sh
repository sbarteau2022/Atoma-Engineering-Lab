#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; W=$HOME/dev/main-notls; E=$HOME/wdo-mtest/main-e249e38; mkdir -p $E/replay; cd $W || exit 1
{ echo "source: git archive of main e249e38f1406ba514e363b5ac6f4ee425f2f2c26d1205a4e615d3ba0cb190018, optional TLS dependencies removed (notls.diff)"; date -u; rustc --version; } > $E/env.txt
for f in crates/om-server/Cargo.toml Cargo.lock; do git -C "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" show e249e38f1406ba514e363b5ac6f4ee425f2f2c26d1205a4e615d3ba0cb190018:$f | diff -u - $f; done > $E/notls.diff
$S/step.sh $E/build.log cargo build --release --offline --locked -p om-server --features mlx; echo "build rc=$?"
OM_S2_REPORT=$E/replay $S/step.sh $E/cargo-om-server.log cargo test --release --offline --locked -p om-server --features mlx --no-fail-fast -- --nocapture --test-threads=1; echo "om-server rc=$?"
for q in 8bit 4bit; do python3 -I $HOME/wdo-mtest/compare_r033.py . $q $E/replay/$q-raw.txt | tail -1; done | tee $E/compare-r033.txt
grep "Running\|^test result\|FAILED\|^error" $E/cargo-om-server.log; sysctl vm.swapusage
