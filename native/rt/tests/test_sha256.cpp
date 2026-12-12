// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_sha256.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// SHA-256 tests: NIST FIPS 180-4 vectors, incremental updates, LE helpers. PROPOSED.
#include "rt_sha256.h"
#include "tests/rt_test.h"

#include <array>
#include <cstring>
#include <string>

namespace {

std::string hex(const std::array<uint8_t, 32>& d) {
    static const char* k = "0123456789abcdef";
    std::string s;
    for (uint8_t b : d) {
        s.push_back(k[b >> 4]);
        s.push_back(k[b & 15]);
    }
    return s;
}

std::string digest_of(const std::string& m) { return hex(rt::sha256(m.data(), m.size())); }

}  // namespace

RT_TEST(nist_empty) {
    CHECK(digest_of("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

RT_TEST(nist_abc) {
    CHECK(digest_of("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

RT_TEST(nist_two_block) {
    CHECK(digest_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

RT_TEST(nist_million_a) {
    const std::string m(1000000, 'a');
    CHECK(digest_of(m) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    // Same input fed in odd-sized chunks.
    rt::Sha256 h;
    size_t off = 0;
    const size_t step = 997;
    while (off < m.size()) {
        const size_t n = (m.size() - off < step) ? m.size() - off : step;
        h.update(m.data() + off, n);
        off += n;
    }
    CHECK(hex(h.finish()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

RT_TEST(incremental_split_every_offset) {
    uint8_t msg[200];
    for (int i = 0; i < 200; ++i) msg[i] = uint8_t(i * 37 + 11);
    const auto want = rt::sha256(msg, sizeof(msg));
    for (size_t split = 0; split <= sizeof(msg); ++split) {
        rt::Sha256 h;
        h.update(msg, split);
        h.update(msg + split, sizeof(msg) - split);
        if (h.finish() != want) {
            std::fprintf(stderr, "  split at %zu differs\n", split);
            ++rt_test::failures();
        }
    }
    // Three-way split, byte-at-a-time middle section.
    rt::Sha256 h;
    h.update(msg, 50);
    for (size_t i = 50; i < 150; ++i) h.update(msg + i, 1);
    h.update(msg + 150, 50);
    CHECK(h.finish() == want);
}

RT_TEST(update_u32_u64_little_endian) {
    {
        rt::Sha256 a;
        a.update_u32(0x04030201u);
        const uint8_t b[4] = {1, 2, 3, 4};
        CHECK(a.finish() == rt::sha256(b, 4));
    }
    {
        rt::Sha256 a;
        a.update_u64(0x0807060504030201ull);
        const uint8_t b[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(a.finish() == rt::sha256(b, 8));
    }
    {
        // Mixed with raw bytes: "abc" + u32 + u64 is one contiguous stream.
        rt::Sha256 a;
        a.update("abc", 3);
        a.update_u32(0xdeadbeefu);
        a.update_u64(1);
        const uint8_t b[15] = {'a', 'b', 'c', 0xef, 0xbe, 0xad, 0xde, 1, 0, 0, 0, 0, 0, 0, 0};
        CHECK(a.finish() == rt::sha256(b, sizeof(b)));
    }
}

RT_TEST(empty_update_is_noop) {
    rt::Sha256 a;
    a.update(nullptr, 0);
    a.update("abc", 3);
    a.update(nullptr, 0);
    CHECK(hex(a.finish()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

RT_TEST_MAIN()
