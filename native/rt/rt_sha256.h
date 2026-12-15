// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_sha256.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Self-contained SHA-256 (FIPS 180-4) for step receipts. PROPOSED.
// Owner: implemented in rt_sha256.cpp. No external crypto dependency.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rt {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    void update_u32(uint32_t v);  // little-endian
    void update_u64(uint64_t v);  // little-endian
    std::array<uint8_t, 32> finish();  // object must not be reused after finish

private:
    void block(const uint8_t* chunk);
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_;
    uint64_t total_len_;
};

std::array<uint8_t, 32> sha256(const void* data, size_t len);

// Packet SV-7, ONE_MIND.md §8.4.9.
// Checking is off on every thread until that thread turns it on. The engine
// turns it on only while a RT_MODE_DETERMINISTIC step runs, on the worker
// thread, so fast mode and every other caller do not check. The default is
// off: a caller that never sets the flag keeps the bytes it had.
bool& digest_check_enabled();
uint64_t& digest_check_ns();

// Hex of a digest, 64 lowercase characters. Packet SV-7, ONE_MIND.md §8.4.9.
std::string sha256_hex(const std::array<uint8_t, 32>& digest);

// Recompute SHA-256 of `data` and refuse when it is not the digest recorded
// at the write. No-op when checking is off or this step already holds a
// mutable handle (`write_open`: the bytes are being written and the stored
// digest is refreshed after the write). The refusal names the slot and
// carries both digests in hex. Packet SV-7, ONE_MIND.md §8.4.9.
void check_content_digest(bool write_open, bool recorded, const std::array<uint8_t, 32>& stored,
                          const void* data, size_t len, const char* kind, uint32_t index,
                          uint32_t generation);

}  // namespace rt
