// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_page_pool.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged KV page pool with host spill slots. PROPOSED.
// Owner: implemented in rt_page_pool.cpp. Not thread-safe: the engine guards
// every call with its mutex, but for the step the worker runs. That step reads
// and writes the pages it pinned without the mutex: their data, and of their
// records write_open, digest_recorded, tag_write and content_tag. Pinned pages
// cannot be freed, copied, spilled or restored over, and every call of another
// thread looks at the pin count before it looks at those four fields. The pin
// and the unpin, both under the mutex, order the step with the other threads.
// A pass the MLX executor enqueued ahead may still read a page after its unpin;
// it is given up before the page changes (rt_engine.cpp, "Threading model").
//
// First draft: device pages are host memory (std::vector<float>). The MLX
// executor replaces storage, not this bookkeeping.
//
// Generation rule: each slot has a uint32 generation. alloc() and restore()
// increment it and hand out the new value; free() and spill() increment it
// again so every outstanding ref becomes stale. A slot whose generation would
// wrap to 0 is retired permanently (never reused).
#pragma once
#include "rt_content_tag.h"
#include "rt_internal.h"

#ifdef RT_HAVE_MLX_EXECUTOR
#include <mlx/mlx.h>
#endif
#include <atomic>
#include <memory>
#include <vector>

namespace rt {

class PagePool {
public:
    PagePool(uint32_t page_count, uint32_t host_slots, uint64_t page_floats, bool use_bf16 = false);

    // All-or-nothing. RT_OUT_OF_PAGES if fewer than `count` free slots.
    std::vector<rt_page_ref> alloc(uint32_t count);
    // Validates every ref first (RT_STALE_REF, RT_BUSY if pinned,
    // RT_INVALID_ARGUMENT on duplicates), then frees all.
    void free(const rt_page_ref* pages, uint32_t count);
    // What free(), copy() and write_raw() check, with nothing changed. The engine calls these before it tells the
    // executor that the pools are about to change (Executor::pools_changed), so a call that is refused costs the
    // executor nothing (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
    void check_free(const rt_page_ref* pages, uint32_t count) const;
    void check_copy(rt_page_ref src, rt_page_ref dst) const;
    void check_write_raw(const void* in, uint64_t bytes) const;
    // Both pages valid and unpinned (RT_BUSY otherwise); src != dst.
    void copy(rt_page_ref src, rt_page_ref dst);
    // Valid, unpinned page -> host slot. RT_OUT_OF_PAGES if no host slot.
    rt_host_ref spill(rt_page_ref page);
    // Valid host ref -> fresh device page. RT_OUT_OF_PAGES if no device slot.
    rt_page_ref restore(rt_host_ref host);

    // RT_STALE_REF unless allocated with matching generation.
    void check(rt_page_ref page) const;
    // check() plus RT_BUSY if the page is pinned.
    void check_unpinned(rt_page_ref page) const;
    // Pin counts: a page may be pinned by several in-flight plans.
    // pin() checks every ref first and pins none on failure.
    void pin(const std::vector<rt_page_ref>& pages);
    void unpin(const std::vector<rt_page_ref>& pages);

    float* data(rt_page_ref page);
    const float* data(rt_page_ref page) const;
    void read_floats(rt_page_ref page, float* out, uint64_t floats) const;
    void write_floats(rt_page_ref page, const float* in, uint64_t floats);
    bool is_bf16() const { return use_bf16_; }
    uint32_t dtype() const { return use_bf16_ ? RT_DTYPE_BF16 : RT_DTYPE_F32; }
    // Native-dtype copies (no conversion); `bytes` == page_floats() * element size.
    void read_raw(rt_page_ref page, void* out, uint64_t bytes) const;
    void write_raw(rt_page_ref page, const void* in, uint64_t bytes);
    // The page's own bytes, for a read under the engine mutex; checked as read_raw checks.
    const uint8_t* bytes_of(rt_page_ref page) const;

    // Packet SV-7, ONE_MIND.md §8.4.9. Refresh the digest of every slot this
    // step wrote through a raw pointer. Checking stays off unless the caller
    // turned it on (see digest_check_enabled). `pinned`: the pages the step
    // still holds pinned. No other slot is looked at, so this hashes without
    // the engine mutex.
    void commit_open_digests(const std::vector<rt_page_ref>& pinned);
    // Content checking (packet SV-7, ONE_MIND.md §8.4.9) is off until the
    // engine turns it on with rt_engine_set_content_check. Off: no digest is
    // computed or checked, and every slot's digest is marked absent. On: the
    // bytes of every allocated slot are digested now and every later write is
    // digested. Certifier, R15 (PR #48): hashing the recurrent state on every
    // step made M1 decode 11 times slower, so it is an audit switch, not the
    // price of a deterministic step.
    void set_content_check(bool on);
    // The key the tags are made with (packet SV-7b). Set before checking is turned on.
    void set_content_key(std::shared_ptr<const ContentKey> key);
    bool content_check() const { return content_check_; }
#ifdef RT_TESTING
    // Digests computed since the pool was made. Test-only.
    uint64_t debug_digests_computed() const { return digests_computed_.load(); }
#endif

    uint64_t page_floats() const;
    uint32_t page_count() const;
    uint32_t free_count() const;
    uint32_t used_count() const;
    uint32_t pinned_count() const;  // pages with pin count > 0
    uint32_t host_free_count() const;

#ifdef RT_HAVE_MLX_EXECUTOR
    // Mutable host pointer to the start of row `index` of the persistent device array (unified memory), for the
    // executor's in-place writeback. Elements are uint16_t (bf16) or float per is_bf16(). Bounds-checked only: like
    // the graph writeback it replaces, it does not touch generations or pins (callers hold the plan's pins).
    void* host_row(uint32_t index);
    const mlx::core::array& device_array() const { return device_pool_; }
    mlx::core::array take_device_array() {
        mlx::core::array out = std::move(device_pool_);
        device_pool_ = mlx::core::zeros({0}, use_bf16_ ? mlx::core::bfloat16 : mlx::core::float32);
        return out;
    }
    void set_device_array(mlx::core::array arr) { device_pool_ = std::move(arr); }
#endif

#ifdef RT_TESTING
    // Test-only: set the generation of a free (unallocated, unretired) device
    // page slot or host slot, so the wrap-to-retire rule can be exercised
    // without ~2^32 alloc/free cycles. RT_INVALID_ARGUMENT otherwise.
    void debug_set_generation(uint32_t index, uint32_t generation);
    void debug_set_host_generation(uint32_t slot, uint32_t generation);
    // Test-only: forget every pin on one allocated device page, as if the pin
    // accounting had been corrupted. The engine's unpin after the step then
    // fails, which is the broken invariant the sticky engine fault exists
    // for (rt_testing.h). RT_INVALID_ARGUMENT unless the page is pinned.
    void debug_lose_pins(uint32_t index);
    // Packet SV-7, ONE_MIND.md §8.4.9. Flip one byte of an allocated page and
    // leave the digest recorded at the write unchanged.
    void debug_corrupt_byte(uint32_t index, uint64_t offset = 0);
    uint64_t debug_tag_write(uint32_t index) const { return slots_.at(index).tag_write; }
    void debug_set_tag_write(uint32_t index, uint64_t write) { slots_.at(index).tag_write = write; }
#endif

private:
    static uint64_t pool_bytes(uint32_t page_count, uint64_t page_floats, bool use_bf16);
    struct Slot {
        uint32_t generation = 0;
        uint32_t pins = 0;
        // Scratch for pin()/unpin(): how often the call in progress names this
        // page. Zero outside those two calls, on every path out of them.
        uint32_t tally = 0;
        bool allocated = false;
        bool retired = false;
        // Packet SV-7, ONE_MIND.md §8.4.9. Digest of the slot bytes at the
        // last write. write_open: a raw pointer was handed out this step, so
        // the digest is refreshed by commit_open_digests, not on the read.
        bool write_open = false;
        bool digest_recorded = false;
        uint64_t tag_write = 0;  // number of the last tagged write; never falls, so no nonce repeats (SV-7b)
        ContentTag content_tag{};
#ifndef RT_HAVE_MLX_EXECUTOR
        std::vector<float> data;
#endif
    };
    struct HostSlot {
        uint32_t generation = 0;
        bool used = false;
        bool retired = false;
        std::vector<float> data;
    };
    Slot& checked(rt_page_ref page);
    const Slot& checked(rt_page_ref page) const;
    void clear_tally(const std::vector<rt_page_ref>& pages, uint32_t counted) noexcept;
    // Packet SV-7, ONE_MIND.md §8.4.9.
    uint64_t slot_bytes_len() const;
    const uint8_t* slot_bytes(uint32_t index) const;
    uint8_t* slot_bytes_mut(uint32_t index);
    void record_digest(Slot& slot, uint32_t index);
    void check_digest(const Slot& slot, uint32_t index, uint32_t generation) const;

    uint64_t page_floats_;
    bool use_bf16_ = false;
    bool content_check_ = false;
    std::shared_ptr<const ContentKey> content_key_;
    std::atomic<uint64_t> digests_computed_{0};  // the worker and the caller both record digests
    std::vector<Slot> slots_;
    std::vector<HostSlot> host_;
#ifdef RT_HAVE_MLX_EXECUTOR
    mlx::core::array device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
#endif
};

}  // namespace rt
