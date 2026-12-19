S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; cd $HOME/dev/pr117-notls; E=$HOME/wdo-mtest/pr117-cb3cd43
$S/step.sh $E/om-server-conventions.log cargo test --release --offline --locked -p om-server --features mlx --test conventions -- --nocapture --test-threads=1; echo "conventions rc=$?"; grep "^test \|not run\|^error" $E/om-server-conventions.log
