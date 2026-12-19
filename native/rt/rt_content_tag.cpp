// Provenance: written in this repository for packet SV-7b (ONE_MIND.md §8.4.9), 2026-12-16. The portable
// path follows FIPS 197 (AES) and NIST SP 800-38D (GCM) and copies no code.
#include "rt_content_tag.h"

#include "rt_internal.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

// RT_CONTENT_TAG_PORTABLE builds on macOS what every other system gets.
#if defined(__APPLE__) && !defined(RT_CONTENT_TAG_PORTABLE)
#define RT_COMMON_CRYPTO 1
#endif

#ifdef __APPLE__
#include <sys/random.h>
#else
#include <unistd.h>
#endif
#ifdef RT_COMMON_CRYPTO
#include <dispatch/dispatch.h>
// Exported by libcommonCrypto since macOS 10.13 and absent from the SDK's public headers, so it is declared
// here. test_content_tag holds it to published vectors and to the portable path.
extern "C" int32_t CCCryptorGCMOneshotEncrypt(uint32_t alg, const void* key, size_t key_len, const void* iv,
                                              size_t iv_len, const void* aad, size_t aad_len, const void* in,
                                              size_t in_len, void* out, void* tag, size_t tag_len);
#else
#include <future>
#endif

namespace rt {
namespace {

// Below this many bytes the four blocks are tagged one after another: waking other threads costs more.
constexpr size_t kParallelBytes = size_t(2) << 20;

uint8_t xtime(uint8_t x) { return uint8_t((x << 1) ^ ((x >> 7) * 0x1b)); }

// The S-box from its definition: the inverse in GF(2^8), then the affine map.
const std::array<uint8_t, 256>& sbox() {
    static const std::array<uint8_t, 256> table = [] {
        std::array<uint8_t, 256> s{};
        uint8_t p = 1, q = 1;  // q is the inverse of p
        do {
            p = uint8_t(p ^ xtime(p));  // times 3
            q ^= uint8_t(q << 1);       // divided by 3
            q ^= uint8_t(q << 2);
            q ^= uint8_t(q << 4);
            if (q & 0x80) q ^= 0x09;
            const auto rot = [&](int n) { return uint8_t((q << n) | (q >> (8 - n))); };
            s[p] = uint8_t(q ^ rot(1) ^ rot(2) ^ rot(3) ^ rot(4) ^ 0x63);
        } while (p != 1);
        s[0] = 0x63;
        return s;
    }();
    return table;
}

uint64_t load_be64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return v;
}

void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (56 - 8 * i));
}

// What the eight bits shifted out of the low end add back at the high end.
const std::array<uint64_t, 256>& reduction() {
    static const std::array<uint64_t, 256> table = [] {
        std::array<uint64_t, 256> r{};
        for (uint32_t b = 0; b < 256; ++b) {
            uint64_t hi = 0, lo = b;
            for (int i = 0; i < 8; ++i) {
                const bool carry = lo & 1;
                lo = (lo >> 1) | (hi << 63);
                hi = (hi >> 1) ^ (carry ? uint64_t(0xe1) << 56 : 0);
            }
            r[b] = hi;
        }
        return r;
    }();
    return table;
}

template <typename T>
void wipe(T& a) {
    volatile uint8_t* p = reinterpret_cast<volatile uint8_t*>(a.data());
    for (size_t i = 0; i < sizeof(a); ++i) p[i] = 0;
}

}  // namespace

const char* content_kind_name(ContentKind kind) { return kind == ContentKind::kPage ? "page" : "snapshot"; }

std::shared_ptr<const ContentKey> ContentKey::from_os() {
    std::array<uint8_t, 32> k{};
    if (getentropy(k.data(), k.size()) != 0)
        fail(RT_INTERNAL, Diag("content key: the system's random source refused").kv("errno", errno));
    auto key = std::make_shared<const ContentKey>(k);
    wipe(k);
    return key;
}

ContentKey::ContentKey(const std::array<uint8_t, 32>& key) : key_(key) {
    std::memcpy(round_.data(), key.data(), 32);
    uint8_t rcon = 1;
    for (size_t i = 32; i < round_.size(); i += 4) {
        uint8_t t[4];
        std::memcpy(t, &round_[i - 4], 4);
        if (i % 32 == 0) {
            const uint8_t first = t[0];
            t[0] = uint8_t(sbox()[t[1]] ^ rcon);
            t[1] = sbox()[t[2]];
            t[2] = sbox()[t[3]];
            t[3] = sbox()[first];
            rcon = xtime(rcon);
        } else if (i % 32 == 16) {
            for (uint8_t& b : t) b = sbox()[b];
        }
        for (size_t j = 0; j < 4; ++j) round_[i + j] = uint8_t(round_[i - 32 + j] ^ t[j]);
    }
    const uint8_t zero[16] = {};
    uint8_t h[16];
    encrypt_block(zero, h);
    U128 v{load_be64(h), load_be64(h + 8)};
    for (uint32_t bit = 0x80; bit != 0; bit >>= 1) {
        mul_[bit] = v;
        const bool carry = v.lo & 1;
        v.lo = (v.lo >> 1) | (v.hi << 63);
        v.hi = (v.hi >> 1) ^ (carry ? uint64_t(0xe1) << 56 : 0);
    }
    for (uint32_t top = 2; top < 256; top <<= 1)
        for (uint32_t low = 1; low < top; ++low)
            mul_[top + low] = {mul_[top].hi ^ mul_[low].hi, mul_[top].lo ^ mul_[low].lo};
}

ContentKey::~ContentKey() {
    wipe(key_);
    wipe(round_);
    wipe(mul_);
}

void ContentKey::encrypt_block(const uint8_t in[16], uint8_t out[16]) const {
    uint8_t s[16];
    for (int i = 0; i < 16; ++i) s[i] = uint8_t(in[i] ^ round_[size_t(i)]);
    for (size_t r = 1; r <= 14; ++r) {
        uint8_t t[16];
        for (size_t c = 0; c < 4; ++c)
            for (size_t row = 0; row < 4; ++row) t[4 * c + row] = sbox()[s[4 * ((c + row) % 4) + row]];
        if (r < 14)
            for (size_t c = 0; c < 4; ++c) {
                uint8_t* a = t + 4 * c;
                const uint8_t all = uint8_t(a[0] ^ a[1] ^ a[2] ^ a[3]), first = a[0];
                for (size_t row = 0; row < 4; ++row)
                    a[row] = uint8_t(a[row] ^ all ^ xtime(uint8_t(a[row] ^ (row == 3 ? first : a[row + 1]))));
            }
        for (size_t i = 0; i < 16; ++i) s[i] = uint8_t(t[i] ^ round_[16 * r + i]);
    }
    std::memcpy(out, s, 16);
}

GmacTag gmac_portable(const ContentKey& key, const GmacNonce& nonce, const void* data, size_t len) {
    uint64_t hi = 0, lo = 0;
    const auto absorb = [&](const uint8_t* b) {
        uint8_t x[16];
        store_be64(x, hi ^ load_be64(b));
        store_be64(x + 8, lo ^ load_be64(b + 8));
        hi = lo = 0;
        for (int i = 15; i >= 0; --i) {
            const uint64_t out = reduction()[lo & 0xff];
            lo = ((lo >> 8) | (hi << 56)) ^ key.mul_[x[i]].lo;
            hi = (hi >> 8) ^ out ^ key.mul_[x[i]].hi;
        }
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t left = len;
    for (; left >= 16; left -= 16, p += 16) absorb(p);
    uint8_t last[16] = {};
    if (left > 0) {
        std::memcpy(last, p, left);
        absorb(last);
    }
    store_be64(last, uint64_t(len) * 8);
    store_be64(last + 8, 0);
    absorb(last);

    uint8_t counter[16] = {};
    std::memcpy(counter, nonce.data(), nonce.size());
    counter[15] = 1;
    GmacTag tag;
    key.encrypt_block(counter, tag.data());
    uint8_t sum[16];
    store_be64(sum, hi);
    store_be64(sum + 8, lo);
    for (size_t i = 0; i < 16; ++i) tag[i] ^= sum[i];
    return tag;
}

GmacTag gmac(const ContentKey& key, const GmacNonce& nonce, const void* data, size_t len) {
#ifdef RT_COMMON_CRYPTO
    GmacTag tag{};
    uint8_t none = 0;
    const int32_t status = CCCryptorGCMOneshotEncrypt(0 /* AES */, key.key_.data(), key.key_.size(), nonce.data(),
                                                      nonce.size(), len == 0 ? &none : data, len, &none, 0, &none,
                                                      tag.data(), tag.size());
    if (status != 0) fail(RT_INTERNAL, Diag("content tag: CommonCrypto refused").kv("status", status));
    return tag;
#else
    return gmac_portable(key, nonce, data, len);
#endif
}

GmacNonce content_nonce(ContentKind kind, uint32_t block, uint32_t index, uint64_t write) {
    GmacNonce n;
    n[0] = uint8_t(kind);
    n[1] = uint8_t(block);
    for (int i = 0; i < 4; ++i) n[size_t(2 + i)] = uint8_t(index >> (24 - 8 * i));
    for (int i = 0; i < 6; ++i) n[size_t(6 + i)] = uint8_t(write >> (40 - 8 * i));
    return n;
}

uint64_t next_tag_write(uint64_t last, ContentKind kind, uint32_t index) {
    if (last >= kMaxTagWrites)
        fail(RT_INTERNAL, Diag(std::string(content_kind_name(kind)) +
                               " content tag: the slot's write numbers are used up and a nonce is never reused")
                              .kv("index", index)
                              .kv("writes", last));
    return last + 1;
}

ContentTag content_tag(const ContentKey& key, ContentKind kind, uint32_t index, uint64_t write, const void* data,
                       size_t len) {
    struct Job {
        const ContentKey& key;
        ContentKind kind;
        uint32_t index;
        uint64_t write;
        const uint8_t* data;
        size_t len;
        ContentTag tag{};
        // A block's failure, raised on the caller's thread. Fixed storage: run() is noexcept, and copying the
        // message into a std::string could itself throw there and end the process with no message (outside audit
        // 2026-12-19, ONE_MIND.md 8.4.21). A message longer than the buffer is cut, never dropped.
        std::array<std::array<char, 256>, kContentBlocks> failed{};
        void fail(size_t b, const char* what) noexcept {
            std::snprintf(failed[b].data(), failed[b].size(), "%s", what == nullptr || what[0] == 0 ? "unnamed failure" : what);
        }
        void run(size_t b) noexcept {
            const size_t from = len / kContentBlocks * b;
            const size_t to = b + 1 == kContentBlocks ? len : len / kContentBlocks * (b + 1);
            try {
                tag[b] = gmac(key, content_nonce(kind, uint32_t(b), index, write), data + from, to - from);
            } catch (const std::exception& e) {
                fail(b, e.what());
            } catch (...) {
                fail(b, "a failure that is not a std::exception");
            }
        }
    } job{key, kind, index, write, static_cast<const uint8_t*>(data), len};
    if (len < kParallelBytes) {
        for (size_t b = 0; b < kContentBlocks; ++b) job.run(b);
    } else {
#ifdef RT_COMMON_CRYPTO
        dispatch_apply_f(kContentBlocks, DISPATCH_APPLY_AUTO, &job,
                         [](void* j, size_t b) { static_cast<Job*>(j)->run(b); });
#else
        std::array<std::future<void>, kContentBlocks> others;  // each waits for its block when destroyed
        for (size_t b = 1; b < kContentBlocks; ++b)
            others[b] = std::async(std::launch::async, [&job, b] { job.run(b); });
        job.run(0);
#endif
    }
    for (const auto& f : job.failed)
        if (f[0] != 0) fail(RT_INTERNAL, std::string(f.data()));
    return job.tag;
}

// One flag and one counter per thread, so a deterministic step's checks do not race a read on another thread,
// and a thread that never opts in does not check (packet SV-7).
bool& digest_check_enabled() {
    thread_local bool on = false;
    return on;
}

uint64_t& digest_check_ns() {
    thread_local uint64_t ns = 0;
    return ns;
}

void check_content_tag(const ContentKey& key, bool write_open, bool recorded, const ContentTag& stored,
                       ContentKind kind, uint32_t index, uint32_t generation, uint64_t write, const void* data,
                       size_t len) {
    if (!digest_check_enabled() || write_open) return;
    const std::string name = content_kind_name(kind);
    if (!recorded)
        fail(RT_INTERNAL, Diag(name + " has no content tag: it was written before content checking was on "
                                      "(rt_engine_set_content_check)")
                              .kv("index", index)
                              .kv("generation", generation));
    const auto t0 = std::chrono::steady_clock::now();
    const ContentTag got = content_tag(key, kind, index, write, data, len);
    digest_check_ns() += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    std::string differ;
    for (uint32_t b = 0; b < kContentBlocks; ++b)
        if (got[b] != stored[b]) differ += (differ.empty() ? "" : "+") + std::to_string(b);
    if (differ.empty()) return;
    fail(RT_INTERNAL, Diag(name + " content tag mismatch: the stored and the recomputed tag differ")
                          .kv("index", index)
                          .kv("generation", generation)
                          .kv("block", differ)
                          .kv("blocks", kContentBlocks));
}

}  // namespace rt
