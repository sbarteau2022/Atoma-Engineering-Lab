// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// rt_substrate_describe must report what the operating system states, on the
// machine the test runs on. It prints the record so a run on a new machine
// (the M1 first) leaves the values in the log.
#include "rt_abi.h"
#include "tests/rt_test.h"

#include <cinttypes>
#include <cstring>

RT_TEST(substrate_reports_this_machine) {
    rt_substrate s{};
    rt_error err{};
    CHECK(rt_substrate_describe(&s, &err) == RT_OK);
    CHECK(err.status == RT_OK);
    std::printf("  substrate os=%u arch=%u logical_cores=%u perf_cores=%u memory_bytes=%" PRIu64
                " page_bytes=%u backends=%u known=%u cpu=\"%s\"\n",
                s.os, s.arch, s.logical_cores, s.perf_cores, s.memory_bytes, s.page_bytes, s.backends,
                s.known, s.cpu_name);
#if defined(__APPLE__)
    CHECK(s.os == RT_OS_MACOS);
#elif defined(__linux__)
    CHECK(s.os == RT_OS_LINUX);
#endif
    CHECK(s.arch == RT_ARCH_X86_64 || s.arch == RT_ARCH_ARM64);
    CHECK((s.known & RT_SUBSTRATE_KNOWN_CORES) && s.logical_cores >= 1);
    CHECK((s.known & RT_SUBSTRATE_KNOWN_MEMORY) && s.memory_bytes >= (uint64_t(1) << 28));
    CHECK(s.page_bytes >= 4096 && (s.page_bytes & (s.page_bytes - 1)) == 0);
    CHECK(s.backends & RT_BACKEND_REFERENCE);
    CHECK(std::memchr(s.cpu_name, '\0', sizeof(s.cpu_name)) != nullptr);
    // A field the platform did not report is zero and its bit is clear.
    if (!(s.known & RT_SUBSTRATE_KNOWN_PERF_CORES)) CHECK(s.perf_cores == 0);
    if (!(s.known & RT_SUBSTRATE_KNOWN_CPU_NAME)) CHECK(s.cpu_name[0] == '\0');
#if defined(__APPLE__) && defined(__arm64__)
    CHECK((s.known & RT_SUBSTRATE_KNOWN_PERF_CORES) && s.perf_cores >= 1 && s.perf_cores <= s.logical_cores);
    CHECK(s.page_bytes == 16384);
#endif
}

RT_TEST(substrate_null_out_is_refused) {
    rt_error err{};
    CHECK(rt_substrate_describe(nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::strcmp(err.message, "rt_substrate_describe: out is NULL") == 0);
}

// The accelerator half. On macOS the record is whatever Metal states, checked
// for consistency and printed so the run leaves the values in the log. On any
// other platform there is no probe, and the call must say so instead of
// reporting "no device".
RT_TEST(accelerator_is_reported_or_named_as_unprobed) {
    rt_accel a{};
    rt_error err{};
    const int32_t status = rt_accel_describe(&a, &err);
#if defined(__APPLE__)
    CHECK(status == RT_OK);
    CHECK(err.status == RT_OK);
    std::printf("  accel kind=%u unified_memory=%u working_set_bytes=%" PRIu64 " max_buffer_bytes=%" PRIu64
                " known=%u name=\"%s\"\n",
                a.kind, a.unified_memory, a.working_set_bytes, a.max_buffer_bytes, a.known, a.name);
    CHECK(a.kind == RT_ACCEL_NONE || a.kind == RT_ACCEL_METAL);
    CHECK(a.unified_memory == 0 || a.unified_memory == 1);
    CHECK(std::memchr(a.name, '\0', sizeof(a.name)) != nullptr);
    // A value the platform did not report is zero and its bit is clear.
    if (!(a.known & RT_ACCEL_KNOWN_WORKING_SET)) CHECK(a.working_set_bytes == 0);
    if (!(a.known & RT_ACCEL_KNOWN_MAX_BUFFER)) CHECK(a.max_buffer_bytes == 0);
    if (!(a.known & RT_ACCEL_KNOWN_NAME)) CHECK(a.name[0] == '\0');
    if (a.kind == RT_ACCEL_NONE) CHECK(a.known == 0 && a.unified_memory == 0);
    if (a.known & RT_ACCEL_KNOWN_WORKING_SET) CHECK(a.working_set_bytes >= (uint64_t(1) << 28));
#else
    CHECK(status == RT_UNSUPPORTED);
    CHECK(std::strcmp(err.message,
                      "rt_accel_describe: no accelerator probe for this platform (built: macOS Metal)") == 0);
    CHECK(a.kind == RT_ACCEL_NONE && a.known == 0);
#endif
}

RT_TEST(accelerator_null_out_is_refused) {
    rt_error err{};
    CHECK(rt_accel_describe(nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::strcmp(err.message, "rt_accel_describe: out is NULL") == 0);
}

// SV-1: the architecture record. On macOS the masks must be consistent (what
// was answered or passed is a subset of what was asked or probed), a feature
// probe runs only when its family answered yes, and the values are printed so
// the M1 run leaves them in the log. Elsewhere the call names the hole.
RT_TEST(accelerator_arch_is_reported_or_named_as_unprobed) {
    rt_accel_arch a{};
    rt_error err{};
    const int32_t status = rt_accel_arch_describe(&a, &err);
#if defined(__APPLE__)
    CHECK(status == RT_OK);
    CHECK(err.status == RT_OK);
    std::printf("  accel_arch kind=%u known=%u arch_id=\"%s\" families_asked=%u families=%u features_probed=%u "
                "features=%u note=\"%s\"\n",
                a.kind, a.known, a.arch_id, a.families_asked, a.families, a.features_probed, a.features, a.note);
    CHECK(a.kind == RT_ACCEL_NONE || a.kind == RT_ACCEL_METAL);
    CHECK(std::memchr(a.arch_id, '\0', sizeof(a.arch_id)) != nullptr);
    CHECK(std::memchr(a.note, '\0', sizeof(a.note)) != nullptr);
    CHECK((a.families & ~a.families_asked) == 0);
    CHECK((a.features & ~a.features_probed) == 0);
    if (!(a.known & RT_ACCEL_ARCH_KNOWN_ID)) CHECK(a.arch_id[0] == '\0');
    if (a.known & RT_ACCEL_ARCH_KNOWN_ID) CHECK(a.arch_id[0] != '\0');
    if (a.features_probed & RT_ACCEL_FEATURE_SIMDGROUP_MATRIX) CHECK(a.families & RT_GPU_FAMILY_APPLE7);
    if (a.features_probed & RT_ACCEL_FEATURE_TENSOR_OPS) CHECK(a.families & RT_GPU_FAMILY_METAL4);
    // A note exists exactly when some probe that ran failed.
    CHECK((a.note[0] != '\0') == (a.features != a.features_probed));
    if (a.kind == RT_ACCEL_NONE) CHECK(a.known == 0 && a.families_asked == 0 && a.features_probed == 0);
#if defined(__aarch64__)
    // Every Apple Silicon Mac is Apple7 or later.
    if (a.kind == RT_ACCEL_METAL) CHECK(a.families & RT_GPU_FAMILY_APPLE7);
    // An M1 whose OS offers the Metal 4 family builds tensor-op pipelines (R-015),
    // so a no here is a probe kernel that does not compile, not a missing feature.
    if (std::strncmp(a.arch_id, "applegpu_g13", 12) == 0 && (a.families & RT_GPU_FAMILY_METAL4))
        CHECK(a.features & RT_ACCEL_FEATURE_TENSOR_OPS);
#endif
#else
    CHECK(status == RT_UNSUPPORTED);
    CHECK(std::strcmp(err.message,
                      "rt_accel_arch_describe: no accelerator architecture probe for this platform "
                      "(built: macOS Metal)") == 0);
    CHECK(a.kind == RT_ACCEL_NONE && a.known == 0 && a.families_asked == 0 && a.features_probed == 0);
    CHECK(a.arch_id[0] == '\0');
#endif
}

RT_TEST(accelerator_arch_null_out_is_refused) {
    rt_error err{};
    CHECK(rt_accel_arch_describe(nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::strcmp(err.message, "rt_accel_arch_describe: out is NULL") == 0);
}

int main() { return rt_test::run_all(); }
