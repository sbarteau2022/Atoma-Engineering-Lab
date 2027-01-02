"""Provenance: written here to isolate the HyperCore server checkpoint cost.

Run with the om-server reference test binary and a directory on the intended
cache filesystem. Each arm times seven seconds of loopback traffic with
four clients. The test checks every token, the live checkpoint and replay.
"""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(binary, root, persist):
    with tempfile.TemporaryDirectory(dir=root) as directory:
        env = dict(os.environ, OM_TEST_HC_SUSTAINED="1")
        env.pop("OM_HYPERCORE_DIR", None)
        if persist:
            env["OM_HYPERCORE_DIR"] = directory
        output = subprocess.run([binary, "--ignored", "--exact", "hypercore_http_baseline", "--nocapture"],
                                env=env, capture_output=True, text=True)
        if output.returncode or "test result: ok. 1 passed" not in output.stdout:
            raise RuntimeError(output.stdout + output.stderr)

        def fields(tag):
            line, = [s for s in output.stdout.splitlines() if s.startswith(tag + " ")]
            return dict(item.split("=", 1) for item in line.split()[1:])

        count = int(fields("HTTP_REQUESTS")["count"])
        values = fields("HTTP_BASELINE")
        if (count < 4 or count % 4 or values["live"] != "4" or float(values["seconds"]) < 7
                or len(list(Path(directory).glob("*.hc"))) != int(persist)):
            raise ValueError("unexpected workload or missing history")
        return [count, *(values[name] for name in ("seconds", "tokens_s", "p50_us", "p99_us", "max_us"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("position mode requests seconds tokens_s p50_us p99_us max_us".split())
    for index, arm in enumerate("ABBA" + "BAAB"):
        writer.writerow([index, "ram" if arm == "A" else "disk", *run(args.binary.resolve(), args.directory, arm == "B")])
        sys.stdout.flush()
