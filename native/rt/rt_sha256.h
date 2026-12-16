// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_sha256.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Self-contained SHA-256 (FIPS 180-4) for step receipts. PROPOSED.
// Owner: implemented in rt_sha256.cpp. No external crypto dependency.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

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

}  // namespace rt
