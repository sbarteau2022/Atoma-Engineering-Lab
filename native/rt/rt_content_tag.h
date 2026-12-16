// Provenance: written in this repository for packet SV-7b (ONE_MIND.md §8.4.9), 2026-12-16, after the
// owner's proposal to use the AES-GCM tag of their Atlas paper (section "The COROS Envelope").
// The per-step content check of K/V pages and recurrent snapshots: an AES-256-GCM authentication tag over
// the slot bytes as associated data, with no plaintext (GMAC), in four blocks tagged in parallel.
// It catches wrong bytes in this process's memory. It is not a digest another party can verify: that needs
// the key, which never leaves the process. Receipts and replay identity stay SHA-256 (rt_sha256.h).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace rt {

enum class ContentKind : uint8_t { kPage = 1, kSnapshot = 2 };
const char* content_kind_name(ContentKind kind);

constexpr uint32_t kContentBlocks = 4;
using GmacTag = std::array<uint8_t, 16>;
using GmacNonce = std::array<uint8_t, 12>;
using ContentTag = std::array<GmacTag, kContentBlocks>;

// The largest write number a slot may use under one key: 48 bits of the nonce.
constexpr uint64_t kMaxTagWrites = (uint64_t(1) << 48) - 1;

// An AES-256 key. Held in memory only and wiped on destruction; nothing prints, stores or returns it.
class ContentKey {
public:
    static std::shared_ptr<const ContentKey> from_os();  // the system's random source; fails loud
    explicit ContentKey(const std::array<uint8_t, 32>& key);
    ~ContentKey();
    ContentKey(const ContentKey&) = delete;
    ContentKey& operator=(const ContentKey&) = delete;

private:
    friend GmacTag gmac(const ContentKey&, const GmacNonce&, const void*, size_t);
    friend GmacTag gmac_portable(const ContentKey&, const GmacNonce&, const void*, size_t);
    struct U128 {
        uint64_t hi, lo;
    };
    void encrypt_block(const uint8_t in[16], uint8_t out[16]) const;
    std::array<uint8_t, 32> key_{};
    std::array<uint8_t, 240> round_{};  // the portable path's expanded key
    std::array<U128, 256> mul_{};       // and its table of multiples of the hash key
};

// The GMAC of `data`: CommonCrypto on macOS, gmac_portable elsewhere. Both are tested on the same vectors.
GmacTag gmac(const ContentKey& key, const GmacNonce& nonce, const void* data, size_t len);
GmacTag gmac_portable(const ContentKey& key, const GmacNonce& nonce, const void* data, size_t len);

// kind (1 byte), block (1), slot index (4), write number (6). Different for every write of every block of
// every slot under one key, because a slot's write number only rises.
GmacNonce content_nonce(ContentKind kind, uint32_t block, uint32_t index, uint64_t write);

// The number of the slot's next write. Refuses by name at kMaxTagWrites: a nonce is never used twice.
uint64_t next_tag_write(uint64_t last, ContentKind kind, uint32_t index);

ContentTag content_tag(const ContentKey& key, ContentKind kind, uint32_t index, uint64_t write, const void* data,
                       size_t len);

// Checking is off on every thread until that thread turns it on. The engine turns it on only while a
// RT_MODE_DETERMINISTIC step runs, on the worker thread (packet SV-7).
bool& digest_check_enabled();
uint64_t& digest_check_ns();

// Recomputes the tag of `data` and refuses when it is not the one recorded at the write. No-op when checking
// is off on this thread or the slot is open for writing. The refusal names the slot, its generation and the
// blocks that differ. It never prints a tag: two tags under one nonce would give away the hash key.
void check_content_tag(const ContentKey& key, bool write_open, bool recorded, const ContentTag& stored,
                       ContentKind kind, uint32_t index, uint32_t generation, uint64_t write, const void* data,
                       size_t len);

}  // namespace rt
