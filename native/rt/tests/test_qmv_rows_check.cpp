// Provenance: written in this repository, 2026-12-18, with native/rt/rt_qmv_rows_check.h for the K-E4 rows sweep
// (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8). Portable: no MLX, no Metal.
// The planted faults the sweep must refuse before launch (rows = 0, rows above the cap, cols not a multiple of 512),
// and the other rules of a row kernel of the qmv_fast family, each refused by its name; calls that keep every rule
// are taken at both widths, at both caps the sweep uses (8 for the shipped kernel, 32 for RU).
#include "../rt_qmv_rows_check.h"
#include "../rt_row_route.h"
#include "rt_test.h"

#include <string>

namespace {

// A call that keeps every rule: rows of x by a matrix [out, cols], packed as the width says, group 64.
rt::QmvRowsCall call(int rows, int cols, int out, int bits) {
    return {rows, cols, out, bits, cols * bits / 32, out, cols / 64};
}

bool refused_as(const rt::QmvRowsCall& c, int cap, const std::string& name) {
    const std::string why = rt::qmv_rows_refusal(c, cap);
    if (why.rfind(name, 0) != 0) {
        std::fprintf(stderr, "  want a refusal starting '%s', got '%s'\n", name.c_str(), why.c_str());
        return false;
    }
    return true;
}

}  // namespace

RT_TEST(calls_that_keep_every_rule_are_taken) {
    for (int bits : {4, 8}) {
        for (int cap : {8, 32}) {
            for (int rows = 1; rows <= cap; ++rows) {
                for (int cols : {512, 1024, 3584}) {
                    for (int out : {8, 16, 512, 4096}) CHECK(rt::qmv_rows_refusal(call(rows, cols, out, bits), cap).empty());
                }
            }
        }
    }
}

RT_TEST(rows_zero_is_refused_by_name) {
    for (int bits : {4, 8}) {
        CHECK(refused_as(call(0, 1024, 512, bits), 8, "rows below 1"));
        CHECK(refused_as(call(0, 1024, 512, bits), 32, "rows below 1"));
        CHECK(refused_as(call(-1, 1024, 512, bits), 32, "rows below 1"));
    }
}

RT_TEST(rows_above_the_cap_are_refused_by_name) {
    for (int bits : {4, 8}) {
        CHECK(refused_as(call(9, 1024, 512, bits), 8, "rows above the cap"));
        CHECK(refused_as(call(33, 1024, 512, bits), 32, "rows above the cap"));
        CHECK(rt::qmv_rows_refusal(call(9, 1024, 512, bits), 8).find("rows=9, cap=8") != std::string::npos);
    }
}

RT_TEST(cols_not_a_multiple_of_512_are_refused_by_name) {
    for (int bits : {4, 8}) {
        for (int cols : {64, 256, 448, 576, 768, 1088, 1280, 3328}) CHECK(refused_as(call(4, cols, 512, bits), 32, "cols not a multiple of 512"));
    }
}

RT_TEST(the_other_rules_are_refused_by_name) {
    CHECK(refused_as(call(2, 1024, 512, 6), 8, "bits not 4 or 8"));
    CHECK(refused_as(call(2, 1024, 512, 2), 8, "bits not 4 or 8"));
    CHECK(refused_as(call(2, 1024, 12, 4), 8, "out not a multiple of 8"));
    CHECK(refused_as(call(2, 1024, 0, 4), 8, "out not a multiple of 8"));
    rt::QmvRowsCall c = call(2, 1024, 512, 4);
    c.w_words = 1024 * 8 / 32;  // packed as 8-bit, called as 4-bit
    CHECK(refused_as(c, 8, "packed width does not match cols"));
    c = call(2, 1024, 512, 8);
    c.scale_cols = 1024 / 32;  // group 32
    CHECK(refused_as(c, 8, "group not 64"));
    c = call(2, 1024, 512, 8);
    c.scale_rows = 256;
    CHECK(refused_as(c, 8, "group not 64"));
}

RT_TEST(the_first_broken_rule_is_named) {
    // rows are checked before the matrix, so a call with both faults names the row fault.
    CHECK(refused_as(call(0, 256, 512, 4), 32, "rows below 1"));
    CHECK(refused_as(call(33, 256, 512, 4), 32, "rows above the cap"));
    CHECK(refused_as(call(4, 256, 12, 4), 32, "cols not a multiple of 512"));
}

// Outside audit 2026-12-19 (ONE_MIND.md 8.4.21): the kernel indexes the matrix with 32-bit signed offsets, so a
// matrix whose packed bytes pass 2^31 - 1 is refused on the host. The auditor's own example (65535 x 32768 at 8 bits,
// 2,147,450,880 bytes) is below the bound and is not the fault; the next matrix up is.
RT_TEST(a_matrix_the_32_bit_offsets_cannot_index_is_refused_by_name) {
    CHECK(rt::qmv_rows_offsets_refusal(8, 32768, 65528, 8).empty());   // 2,147,221,504 bytes
    CHECK(rt::qmv_rows_offsets_refusal(8, 32768, 65536, 8).rfind("matrix bytes above", 0) == 0);  // 2^31
    CHECK(rt::qmv_rows_offsets_refusal(8, 32768, 131064, 4).empty());  // 4 bits: half the bytes
    CHECK(rt::qmv_rows_offsets_refusal(8, 32768, 131072, 4).rfind("matrix bytes above", 0) == 0);
    CHECK(refused_as(call(2, 32768, 65536, 8), 8, "matrix bytes above the kernel's 32-bit offsets"));
    CHECK(rt::qmv_rows_refusal(call(2, 32768, 65528, 8), 8).empty());
    // x and y: rows * cols and rows * out.
    CHECK(rt::qmv_rows_offsets_refusal(32, 1 << 27, 8, 4).rfind("x values above", 0) == 0);
    CHECK(rt::qmv_rows_offsets_refusal(32, 512, 1 << 27, 4).rfind("matrix bytes above", 0) == 0);
    // The head of the baseline checkpoint is far inside the bound.
    CHECK(rt::qmv_rows_refusal(call(8, 1024, 248320, 8), 8).empty());
}

// Which passes the kernel of few rows takes (ONE_MIND.md 3.7.24): those the second run of ROWS-FEW took, and no other. A
// thread's rows divide the pass, or the last pair of simdgroups would hold rows that are not there.
RT_TEST(the_kernel_of_few_rows_takes_the_counts_it_was_measured_faster_at) {
    for (int bits : {4, 8}) {
        for (int rows = 0; rows <= 33; ++rows) {
            const bool taken = rows == 8 || (bits == 4 && rows >= 2 && rows <= 4);
            const int held = rt::qmv_rows_few_held(bits, rows);
            CHECK((held != 0) == taken);
            CHECK(held == 0 || rows % held == 0);
        }
    }
    CHECK(rt::qmv_rows_few_held(4, 4) == 2);  // four held is the spill of run1.txt
    CHECK(rt::qmv_rows_few_held(2, 4) == 0);
}

int main() { return rt_test::run_all(); }

RT_TEST(the_held_route_preserves_mixed_precision_shapes_across_reuse) {
    rt::RowRoute r;
    CHECK(r.signature() == "-");
    r.metal(8, 4096, 1536, false);
    r.metal(4, 1536, 4096, true);
    r.metal(4, 1536, 4096, true);
    r.metal(4, 1024, 1024, true);
    auto held = std::move(r);
    r = {};
    CHECK(held.few4 == 3 && held.generic8 == 1 && held.generic4 == 0 && held.few8 == 0);
    CHECK(held.signature() == "4:1024:1024:few:1,4:1536:4096:few:2,8:4096:1536:generic:1");
    CHECK(r.signature() == "-");
}
