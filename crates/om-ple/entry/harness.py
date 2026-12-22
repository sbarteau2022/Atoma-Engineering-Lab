"""Where the harness is, and how it is started.

The harness is a Rust program, `om-ple`, built from the sources beside this
file by install.sh. It reads PORT, the MODEL_* and proxy variables the
evaluator sets, and the OM_PLE_* settings of submission.yaml.
"""

import os
import sys

BINARY = "/opt/harness/bin/om-ple"


def serve():
    try:
        os.execv(BINARY, [BINARY])
    except OSError as e:
        sys.exit(f"cannot start {BINARY}: {e}")
