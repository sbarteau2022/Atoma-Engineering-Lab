# Provenance: written in this repository, 2026-12-28 (the owner, commit 074d083b). Consumer: a person reading its summary.
"""Compare --max-running 4 (the default until 2026-12-28) and --gpu-throughput (the default since) on one MLX
checkpoint, in ABBA order.

python3 -I -B scripts/bench/gpu_throughput.py target/release/om-server MODEL NEW_OUTPUT_DIR

Use a release build with the mlx feature. Each process warms up before eight
simultaneous greedy requests. Logs and run records stay under NEW_OUTPUT_DIR.
Throughput includes prefill and queue time. First text can span several tokens.
"""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def cell(port, model, streams):
    client = Path(__file__).with_name("ai1_client.py")
    source = client.resolve().parents[2] / "README.md"
    cmd = [sys.executable, "-I", "-B", str(client), "mlx", port, model.name,
           str(source), "256", str(streams), "gpu", "128"]
    start = time.perf_counter()
    raw = subprocess.check_output(cmd, timeout=960)
    elapsed = time.perf_counter() - start
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != (1 if streams == "warmup" else streams) or any(
        r.get("status") != 200 or "error" in r or not r.get("done")
        or not r.get("chunk_ns") or not r.get("usage", {}).get("completion_tokens")
        or not r.get("finish") for r in rows
    ):
        raise RuntimeError("incomplete or refused completion")
    # Wall time also includes the same Python client startup in both arms.
    rate = sum(r["usage"]["completion_tokens"] for r in rows) / elapsed
    first = [(r["chunk_ns"][0] - r["sent_ns"]) / 1e6 for r in rows]
    outputs = [(r["text"], r["usage"]["completion_tokens"], r["finish"]) for r in rows]
    return outputs, rate, max(first)


def run(binary, model, folder, gpu):
    folder.mkdir()
    log = folder / "server.log"
    cmd = [str(binary), "--listen", "127.0.0.1:0", "--engine", "mlx",
           "--model", str(model), "--tokenizer-dir", str(model),
           "--run-dir", str(folder / "run")]
    cmd += ["--gpu-throughput"] if gpu else ["--max-running", "4"]
    with log.open("wb") as out:
        server = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while server.poll() is None and time.monotonic() < deadline:
                match = re.search(rb"listening on 127\.0\.0\.1:(\d+).*?max_running=(\d+)",
                                  log.read_bytes())
                if match:
                    break
                time.sleep(.25)
            else:
                raise RuntimeError(f"server did not start, see {log}")
            port = match[1].decode()
            cell(port, model, "warmup")
            outputs, rate, first = cell(port, model, 8)
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
    if server.returncode:
        raise RuntimeError(f"server exit {server.returncode}, see {log}")
    return outputs, dict(gpu_throughput=gpu, max_running=int(match[2]),
                         tokens_per_second=rate, slowest_first_text_ms=first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    baseline = None
    rates = {False: [], True: []}
    for i, gpu in enumerate((False, True, True, False)):
        folder = args.output / str(i)
        outputs, metrics = run(args.binary.resolve(), args.model.resolve(), folder, gpu)
        if baseline is None:
            baseline = outputs
        if outputs != baseline:
            raise RuntimeError(f"completion text, count or finish reason changed in {folder}")
        rates[gpu].append(metrics["tokens_per_second"])
        (folder / "metrics.json").write_text(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
    ratio = statistics.mean(rates[True]) / statistics.mean(rates[False])
    print(f"mean throughput ratio (8 rows / 4 rows): {ratio:.3f}")


if __name__ == "__main__":
    main()
