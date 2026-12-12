// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_snapshot_store.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged recurrent-state snapshot slots. PROPOSED.
// Owner: implemented in rt_snapshot_store.cpp. Same threading and generation
// rules as PagePool. A snapshot holds the full recurrent state of one sequence
// (all recurrent layers) at a block boundary, so it can resume together with
// the attention KV pages of a cached prefix (vllm-metal "align" mode).
#pragma once
#include "rt_internal.h"

#ifdef RT_HAVE_MLX_EXECUTOR
#include <mlx/mlx.h>
#endif
#include <vector>

namespace rt {

class SnapshotStore {
public:
    SnapshotStore(uint32_t count, uint64_t floats_per_snapshot, bool use_bf16 = false);

    std::vector<rt_snapshot_ref> alloc(uint32_t count);   // all-or-nothing, RT_OUT_OF_PAGES
    void free(const rt_snapshot_ref* snaps, uint32_t count);  // validate all first; RT_BUSY if pinned
    void check(rt_snapshot_ref snap) const;               // RT_STALE_REF
    void check_unpinned(rt_snapshot_ref snap) const;      // + RT_BUSY if pinned
    void pin(const std::vector<rt_snapshot_ref>& snaps);  // checks all first
    void unpin(const std::vector<rt_snapshot_ref>& snaps);

    // Newly allocated snapshots are zero-filled.
    float* data(rt_snapshot_ref snap);
    const float* data(rt_snapshot_ref snap) const;
    void read_floats(rt_snapshot_ref snap, float* out, uint64_t floats) const;
    void write_floats(rt_snapshot_ref snap, const float* in, uint64_t floats);
    bool is_bf16() const { return use_bf16_; }
    uint32_t dtype() const { return use_bf16_ ? RT_DTYPE_BF16 : RT_DTYPE_F32; }
    void read_raw(rt_snapshot_ref snap, void* out, uint64_t bytes) const;
    void write_raw(rt_snapshot_ref snap, const void* in, uint64_t bytes);

    uint64_t floats_per_snapshot() const;
    uint32_t count() const;
    uint32_t free_count() const;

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
    // Test-only: see PagePool::debug_set_generation.
    void debug_set_generation(uint32_t index, uint32_t generation);
#endif

private:
    struct Slot {
        uint32_t generation = 0;
        uint32_t pins = 0;
        bool allocated = false;
        bool retired = false;
#ifndef RT_HAVE_MLX_EXECUTOR
        std::vector<float> data;
#endif
    };
    Slot& checked(rt_snapshot_ref snap);
    const Slot& checked(rt_snapshot_ref snap) const;

    uint64_t floats_;
    bool use_bf16_ = false;
    std::vector<Slot> slots_;
#ifdef RT_HAVE_MLX_EXECUTOR
    mlx::core::array device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
#endif
};

}  // namespace rt
