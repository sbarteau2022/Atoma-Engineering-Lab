"""Where the harness is, and how it is started.

The harness is a Rust program, `om-ple`, built from the sources beside this
file by install.sh. It reads PORT, the MODEL_* and proxy variables the
evaluator sets, and the OM_PLE_* settings of submission.yaml.

Provenance: written in this repository (packet PLE-1, 2026-12-22). No
source file is carried.
"""

import os
import sys

BINARY = "/opt/harness/bin/om-ple"


def serve():
    # The submission never inherits the local replay retention option.
    os.environ.pop("OM_PLE_RECORDS", None)
    try:
        os.execv(BINARY, [BINARY])
    except OSError as e:
        sys.exit(f"cannot start {BINARY}: {e}")
