// Instrument for PR-M1-1 (b), ONE_MIND.md section 6.
// Prints the four fields of Metal4TensorOpsCaps from one call to
// rt_metal4_probe. It does not call a benchmark, a parity check, or a
// second probe. The probe itself is the source engine's file, compiled
// from the commit named in the protocol and not modified.
// Provenance: ours.

#include "rt_metal4_tensorops.h"

#include <cstdio>

int main() {
    const rt::Metal4TensorOpsCaps caps = rt::rt_metal4_probe();
    std::printf("supported=%d\n", caps.supported ? 1 : 0);
    std::printf("has_mtl_tensor=%d\n", caps.has_mtl_tensor ? 1 : 0);
    std::printf("compiled_4_1=%d\n", caps.compiled_4_1 ? 1 : 0);
    std::printf("error=%s\n", caps.error);
    return 0;
}
