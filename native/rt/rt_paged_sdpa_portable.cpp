// Provenance: written in this repository (2026-12-22, packet PORT-0, thread "Make the engine testable without the
// Mac"). No source counterpart.
//
// rt_paged_sdpa.h for MLX builds without Metal (crates/om-engine-sys/build.rs compiles this file in place of
// rt_paged_sdpa.cpp off macOS). The paged decode kernels are Metal shaders over MLX's vector attention kernels;
// no other backend has them yet. Selection therefore refuses every shape with the reason, so the executor's
// existing refusals (attn_read PAGED_DECODE at construction, and at each step) name it, and every kernel entry
// fails loudly if reached anyway. Nothing runs in a kernel's place: the executor's default attention read
// (mx::fast::scaled_dot_product_attention on the gathered pages) is a separate mode the caller chooses.
#include "rt_paged_sdpa.h"

#include "rt_internal.h"
#include "rt_mlx_device.h"

#include <cstdio>

namespace rt {
namespace mx = mlx::core;

namespace {

PagedSdpaSelect refused(const std::string& arch) {
    PagedSdpaSelect s;
    s.kind = PagedSdpaSelect::kUnsupported;
    s.refusal = Diag("paged_sdpa_select: the paged decode kernel is Metal only")
                    .kv("backend", kMlxBackendName)
                    .kv("gpu_architecture", arch.empty() ? std::string("unknown") : arch)
                    .str();
    return s;
}

[[noreturn]] void no_kernel(const char* entry) {
    fail(RT_UNSUPPORTED, Diag(std::string(entry) + ": the paged decode kernel is Metal only; this build has none")
                             .kv("backend", kMlxBackendName));
}

}  // namespace

PagedSdpaSelect paged_sdpa_select(const std::string& arch, int, int, int, int, int) { return refused(arch); }

PagedSdpaSelect paged_sdpa_select_with_blocks(const std::string& arch, int, int, int, int, int, int) {
    return refused(arch);
}

mx::array paged_sdpa(const mx::array&, const mx::array&, const mx::array&, const PagedKvView&, float,
                     const PagedSdpaSelect&, mx::StreamOrDevice, const mx::array*) {
    no_kernel("paged_sdpa");
}

std::vector<PagedRun> paged_runs_from_block_table(const std::vector<uint32_t>&, uint32_t, uint32_t) {
    no_kernel("paged_runs_from_block_table");
}

mx::array paged_sdpa_runs(const mx::array&, const mx::array&, const mx::array&, const PagedRunsView&, float,
                          const PagedSdpaSelect&, mx::StreamOrDevice) {
    no_kernel("paged_sdpa_runs");
}

mx::array paged_sdpa_write_first(const mx::array&, const mx::array&, const mx::array&, const PagedKvView&, uint32_t,
                                 float, const PagedSdpaSelect&, mx::StreamOrDevice) {
    no_kernel("paged_sdpa_write_first");
}

mx::array paged_sdpa_rows(const mx::array&, const mx::array&, const mx::array&, const PagedKvView&, float,
                          const std::string&, const PagedSdpaRowsConfig&, mx::StreamOrDevice) {
    no_kernel("paged_sdpa_rows");
}

mx::array paged_sdpa_streams(const mx::array&, const mx::array&, const mx::array&, const PagedKvStreams&, float,
                             const std::string&, mx::StreamOrDevice) {
    no_kernel("paged_sdpa_streams");
}

void paged_sdpa_print_pipeline_maxima() { std::printf("paged_sdpa: no pipelines (backend=%s)\n", kMlxBackendName); }

}  // namespace rt
