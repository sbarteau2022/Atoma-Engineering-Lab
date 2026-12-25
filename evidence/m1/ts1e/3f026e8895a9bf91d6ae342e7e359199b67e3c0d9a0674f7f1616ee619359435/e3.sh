#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1e3env.sh; S=/private/tmp/claude-501/s/979507835553/scratchpad
rm -rf $W $CARGO_TARGET_DIR; mkdir -p $W $CARGO_TARGET_DIR $E/a $E/b $E/c
cd "$R"; git cat-file -e $H || exit 1; git archive $H | tar xm -C $W
cd $W; python3 -I - crates/om-server/Cargo.toml <<'PY'
import sys,re;p=sys.argv[1];s=open(p).read();a='upstream-tls = ["dep:tokio-rustls", "dep:rustls-native-certs"]\n'
assert s.count(a)==1; s=s.replace(a,"upstream-tls = []\n"); s,n=re.subn(r'^(tokio-rustls|rustls-native-certs) = .*\n',"",s,flags=re.M); assert n==2; open(p,"w").write(s)
PY
python3 -I $S/prune.py; cargo metadata --offline --format-version 1 >/dev/null || exit 1  # prunes the lock to the kept crates (only removals, checked)
{ echo "commit $H"; echo "Rust built from a git archive of that commit, optional TLS dependencies and crates om-server does not use removed (source.diff)"; date -u; sw_vers; rustc --version; sysctl vm.swapusage; } > $E/env.txt
cd "$R"; for f in crates/om-server/Cargo.toml Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $E/source.diff; cd $W
# (a)
$S/step.sh $E/a/rows.log cargo test --release --offline --locked -p om-server --features mlx --test rows -- --nocapture --test-threads 1; echo "a rows rc=$?"
# server
$S/step.sh $E/build.log cargo build --release --offline --locked -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || exit 1
cp $CARGO_TARGET_DIR/release/om-server $B; shasum -a 256 $B | tee -a $E/env.txt
# (b)
RU=$CARGO_TARGET_DIR/runs
for bits in 8bit 4bit; do
  $S/serve2.sh $E/b X $bits $RU "--step-program compiled --math exact" -- --overlap off --step-program compiled --math exact
  $S/serve2.sh $E/b P $bits $RU "--step-program compiled --math pinned" -- --overlap off --step-program compiled --math pinned
  echo "b $bits exact vs pinned: $(python3 -I $S/diverge.py $E/b/P-$bits-raw.txt $E/b/X-$bits-raw.txt 2>&1 | head -2 | tr '\n' ' ')"
done
echo "b done"
