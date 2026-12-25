# Provenance: written in this repository, 2026-12-24, for check S3 of the om-engine-sys crate audit
# (evidence/crate-audit/om-engine-sys/PREREG.txt). Idea: arXiv 2612.05815. No code from there.
"""What a restart costs after an edit of the engine: build, start to ready, ready to the first token.

    python3 -I -B restart.py WORKTREE MODEL OUTDIR      (OM_MLX_ROOT, OM_MLX_DEVICE, OM_MLX_VERSION set)

WORKTREE is a scratch checkout: a line of rt_mlx_model_executor.cpp is edited in it before each round. One round is
not measured, five are. A last start reads the weights with the file cache dropped.
"""
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

wt, model, out = (pathlib.Path(p).resolve() for p in sys.argv[1:4])
target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", wt / "target"))
source = wt / "native/rt/rt_mlx_model_executor.cpp"
LINE = "    out.gpu_ns = 0;  // this executor reads no GPU timestamps\n"
text = source.read_text()
assert text.count(LINE) == 1


def start(name):
    """Start to ready, and ready to the first token of a 16-token prompt, in seconds. om-server refuses this device
    (no certified row for its kernels), so the process is om-drive's step stream: the same discovery, weight hashing,
    engine and driver, without the HTTP edge."""
    ids = out / "ids"
    ids.write_text(" ".join(str(t) for t in range(1000, 1016)) + "\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.environ["OM_MLX_ROOT"] + "/lib", OM_STEP_NEW="1", OM_STEP_PROMPTS=str(ids),
               OM_STEP_MODEL=str(model))
    binary = max((b for b in (target / "release/deps").glob("mlx_residency-*") if not b.suffix), key=lambda b: b.stat().st_mtime)
    t0 = time.monotonic()
    p = subprocess.Popen([binary, "step_stream", "--ignored", "--nocapture", "--test-threads=1"], stdout=subprocess.PIPE,
                         stderr=open(out / (name + ".log"), "w"), env=env, cwd=wt / "crates/om-drive")
    for line in p.stdout:
        if line.startswith(b"{"):
            break
    else:
        raise SystemExit("no answer: " + (out / (name + ".log")).read_text()[-2000:])
    whole = time.monotonic() - t0
    first = json.loads(line)["chunk_ns"][0] / 1e9
    p.stdout.read()
    p.wait()
    return whole - first, first


rows = []
for i in range(6):
    source.write_text(text.replace(LINE, LINE + "    (void)%d;\n" % (100 + i)))
    t = time.monotonic()
    subprocess.run(["cargo", "build", "--quiet", "--release", "-p", "om-server", "--features", "mlx"], cwd=wt, check=True)
    built = time.monotonic() - t
    subprocess.run(["cargo", "test", "--quiet", "--release", "-p", "om-drive", "--features", "om-drive/mlx", "--test",
                    "mlx_residency", "--no-run"], cwd=wt, check=True)
    rows.append((built, *start("r%d" % i)))
    print("round %d%s: build %.1f s, start to ready %.2f s, first token %.2f s"
          % (i, " (not counted)" if i == 0 else "", *rows[-1]), flush=True)
source.write_text(text)
print("RESTART medians of 5: build %.1f s, start to ready %.2f s, first token %.2f s"
      % tuple(statistics.median(r[k] for r in rows[1:]) for k in range(3)), flush=True)
subprocess.run(["sync"], check=True)
pathlib.Path("/proc/sys/vm/drop_caches").write_text("3\n")
print("RESTART cold file cache: start to ready %.2f s, first token %.2f s" % start("cold"))
