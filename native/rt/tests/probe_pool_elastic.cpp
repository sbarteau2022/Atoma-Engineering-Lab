// Provenance: written in this repository, 2026-12-28, for PR-POOL-ELASTIC (evidence/mem/pool-elastic/PREREG.txt).
// A probe, not a test of the engine: can the K/V page pool be one MLX array opened at a ceiling of pages that takes
// memory only for the pages written and gives a freed page's memory back, with the kernels reading it unchanged?
// It measures the process's memory after each step of that life on the device MLX runs on here.
//   1. the pool as PagePool opens it today (mx::zeros, evaluated)
//   2. the same shape over memory of our own (anonymous mmap) handed to MLX without a copy, nothing written
//   3. some pages written through the host pointer
//   4. those pages read by the device (a gather of their rows, summed)
//   5. some of them given back to the system (madvise)
//   6. the pages given back written again and read by the device
// Usage: probe_pool_elastic <pages at the ceiling> <pages written> <pages given back>
// One page is 786,432 bytes of bfloat16 (64 tokens of the 0.8B model's six attention layers), as the server's.
// Without MLX's headers (the portable syntax check of gate.yml) this file is a program that says so and fails.
#if !__has_include(<mlx/mlx.h>)
#include <cstdio>
int main() {
    std::fprintf(stderr, "probe_pool_elastic: built without MLX's headers; build it with run_pool_elastic.sh\n");
    return 2;
}
#else
#include <mlx/mlx.h>

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace mx = mlx::core;

namespace {

constexpr int64_t kPageBytes = 786432;
constexpr int kPageElems = int(kPageBytes / 2);

// The bytes the system charges this process: phys_footprint on macOS (what Activity Monitor and the memory limit
// read), the resident set on Linux.
double charged_mib() {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        std::fprintf(stderr, "probe_pool_elastic: task_info(TASK_VM_INFO) failed\n");
        std::exit(2);
    }
    return double(info.phys_footprint) / 1048576.0;
#else
    std::FILE* f = std::fopen("/proc/self/statm", "r");
    long total = 0, resident = 0;
    if (!f || std::fscanf(f, "%ld %ld", &total, &resident) != 2) {
        std::fprintf(stderr, "probe_pool_elastic: /proc/self/statm cannot be read\n");
        std::exit(2);
    }
    std::fclose(f);
    return double(resident) * double(sysconf(_SC_PAGESIZE)) / 1048576.0;
#endif
}

// What else the system says of the process: resident pages, and those it counts as given back but not yet taken.
// On Linux the resident set is the charge already and nothing is reusable.
void other_mib(double& resident, double& reusable) {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        std::fprintf(stderr, "probe_pool_elastic: task_info(TASK_VM_INFO) failed\n");
        std::exit(2);
    }
    resident = double(info.resident_size) / 1048576.0;
    reusable = double(info.reusable) / 1048576.0;
#else
    resident = charged_mib();
    reusable = 0;
#endif
}

void say(const char* step, double base, const char* more = "") {
    double resident = 0, reusable = 0;
    other_mib(resident, reusable);
    std::printf("POOL step=%s charged_mib=%.1f over_base_mib=%.1f resident_mib=%.1f reusable_mib=%.1f mlx_cache_mib=%.1f%s\n",
                step, charged_mib(), charged_mib() - base, resident, reusable,
                double(mx::get_cache_memory()) / 1048576.0, more);
    std::fflush(stdout);
}

// Each element of page p is the bfloat16 of the small whole number 1 + p % 7, so a sum over pages is exact in float32.
uint16_t bf16_of(int v) {
    const float f = float(v);
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    return uint16_t(bits >> 16);
}
void write_page(uint16_t* base, int page) {
    uint16_t* at = base + int64_t(page) * kPageElems;
    const uint16_t v = bf16_of(1 + page % 7);
    for (int i = 0; i < kPageElems; ++i) at[i] = v;
}
// The device's sum of the first 1,024 elements of each named page, against the host's arithmetic.
bool device_reads(const mx::array& pool, const std::vector<int>& pages) {
    const mx::array idx(pages.data(), mx::Shape{int(pages.size())}, mx::int32);
    // The slice comes first, so the gather's own output is 2 KiB a page: with whole rows gathered it was as large as
    // the pages read and was charged beside them (the first M1 run).
    const mx::array rows = mx::take(mx::slice(pool, {0, 0}, {pool.shape(0), 1024}), idx, 0);
    mx::array sum = mx::sum(mx::astype(rows, mx::float32));
    mx::eval(sum);
    mx::synchronize();
    double want = 0;
    for (int p : pages) want += 1024.0 * (1 + p % 7);
    return double(sum.item<float>()) == want;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: probe_pool_elastic <pages at the ceiling> <pages written> <pages given back>\n");
        return 2;
    }
    const int ceiling = std::atoi(argv[1]), written = std::atoi(argv[2]), back = std::atoi(argv[3]);
    if (ceiling < 1 || written < 1 || written > ceiling || back < 1 || back > written) {
        std::fprintf(stderr, "probe_pool_elastic: need 1 <= given back <= written <= ceiling\n");
        return 2;
    }
    const int64_t bytes = int64_t(ceiling) * kPageBytes;
    const long os_page = sysconf(_SC_PAGESIZE);
    std::printf("POOL device=%s mlx=%s ceiling_pages=%d ceiling_mib=%.1f written=%d given_back=%d os_page=%ld "
                "page_bytes_whole_os_pages=%d\n",
                mx::default_device() == mx::Device::gpu ? "gpu" : "cpu", mx::version(), ceiling,
                double(bytes) / 1048576.0, written, back, os_page, int(kPageBytes % os_page == 0));
    // MLX's own start (its device, its first buffers) is not the pool's.
    {
        mx::array warm = mx::sum(mx::ones({1024}, mx::float32));
        mx::eval(warm);
        mx::synchronize();
    }
    const double base = charged_mib();
    say("base", base);

    {
        mx::array today = mx::zeros({ceiling, kPageElems}, mx::bfloat16);
        mx::eval(today);
        mx::synchronize();
        say("1_zeros_as_today", base);
    }
    mx::clear_cache();
    say("1_dropped", base);

    void* mem = mmap(nullptr, size_t(bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) {
        std::perror("probe_pool_elastic: mmap");
        return 2;
    }
    bool unmapped = false;
    {
        const mx::array pool(mem, mx::Shape{ceiling, kPageElems}, mx::bfloat16, [&](void*) { unmapped = true; });
        mx::eval(pool);
        const bool no_copy = static_cast<const void*>(pool.data<uint16_t>()) == mem;
        say("2_over_own_memory", base, no_copy ? " no_copy=1" : " no_copy=0");
        // Where MLX copied, the array's own memory is the pool; the rest of the life is measured on it all the same.
        uint16_t* host = const_cast<uint16_t*>(pool.data<uint16_t>());
        std::vector<int> pages;
        for (int p = 0; p < written; ++p) {
            pages.push_back(p * (ceiling / written));  // spread over the pool, not its first pages
            write_page(host, pages.back());
        }
        say("3_pages_written", base);
        const bool read1 = device_reads(pool, pages);
        say("4_device_read", base, read1 ? " value_ok=1" : " value_ok=0");

        int refused = 0;
        for (int i = 0; i < back; ++i) {
            void* at = host + int64_t(pages[size_t(i)]) * kPageElems;
#ifdef __APPLE__
            if (madvise(at, size_t(kPageBytes), MADV_FREE_REUSABLE) != 0) ++refused;
#else
            if (madvise(at, size_t(kPageBytes), MADV_DONTNEED) != 0) ++refused;
#endif
        }
        char more[64];
        std::snprintf(more, sizeof more, " madvise_refused=%d", refused);
        say("5_given_back", base, more);

        int reuse_refused = 0;
        for (int i = 0; i < back; ++i) {
#ifdef __APPLE__
            void* at = host + int64_t(pages[size_t(i)]) * kPageElems;
            if (madvise(at, size_t(kPageBytes), MADV_FREE_REUSE) != 0) ++reuse_refused;
#endif
            write_page(host, pages[size_t(i)]);
        }
        const bool read2 = device_reads(pool, pages);
        std::snprintf(more, sizeof more, " value_ok=%d reuse_refused=%d", int(read2), reuse_refused);
        say("6_written_again_and_read", base, more);
        if (!read1 || !read2) return 1;
    }
    mx::clear_cache();
    if (!unmapped) std::printf("POOL note=the array's deleter has not run after the array was dropped\n");
    munmap(mem, size_t(bytes));
    say("7_unmapped", base);
    return 0;
}
#endif  // __has_include(<mlx/mlx.h>)
