// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_embed_pool.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged GPU-resident embedding pool. PROPOSED.
// Owner: implemented in rt_embed_pool.cpp. Same threading, pinning, and
// generation rules as PagePool and SnapshotStore.
//
// Each slot holds up to [max_rows, hidden_size] float32 embeddings on device
// (MLX GPU array under RT_HAVE_MLX_EXECUTOR, host std::vector<float> otherwise).
// The vision tower or host rt_embed_write() writes [rows, hidden_size] once;
// StepPlans pin rt_embed_ref handles while in flight so premature free returns
// RT_BUSY.
#pragma once
#include "rt_internal.h"

#ifdef RT_HAVE_MLX_EXECUTOR
#include <mlx/mlx.h>
#endif
#include <vector>

namespace rt {

class EmbedPool {
public:
    EmbedPool(uint32_t slot_count, uint32_t max_rows, uint32_t hidden_size);

    void reset(uint32_t slot_count, uint32_t max_rows, uint32_t hidden_size);

    std::vector<rt_embed_ref> alloc(uint32_t count);
    void free(const rt_embed_ref* embeds, uint32_t count);
    void check(rt_embed_ref embed) const;
    void check_unpinned(rt_embed_ref embed) const;
    void pin(const std::vector<rt_embed_ref>& embeds);
    void unpin(const std::vector<rt_embed_ref>& embeds);

    void write(rt_embed_ref embed, uint32_t rows, const float* in, uint64_t floats);
    void read(rt_embed_ref embed, uint32_t rows, float* out, uint64_t floats) const;

    float* data(rt_embed_ref embed);
    const float* data(rt_embed_ref embed) const;

    uint32_t active_rows(rt_embed_ref embed) const;
    uint32_t slot_count() const;
    uint32_t max_rows() const;
    uint32_t hidden_size() const;
    uint64_t slot_floats() const;
    uint32_t free_count() const;
    uint32_t pinned_count() const;

#ifdef RT_HAVE_MLX_EXECUTOR
    const mlx::core::array& device_array() const { return device_pool_; }
    mlx::core::array take_device_array() {
        mlx::core::array out = std::move(device_pool_);
        device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
        return out;
    }
    void set_device_array(mlx::core::array arr) { device_pool_ = std::move(arr); }
#endif

#ifdef RT_TESTING
    void debug_set_generation(uint32_t index, uint32_t generation);
#endif

private:
    struct Slot {
        uint32_t generation = 0;
        uint32_t pins = 0;
        uint32_t rows = 0;
        bool allocated = false;
        bool retired = false;
#ifndef RT_HAVE_MLX_EXECUTOR
        std::vector<float> data;
#endif
    };
    Slot& checked(rt_embed_ref embed);
    const Slot& checked(rt_embed_ref embed) const;

    uint32_t max_rows_ = 0;
    uint32_t hidden_size_ = 0;
    uint64_t slot_floats_ = 0;
    std::vector<Slot> slots_;
#ifdef RT_HAVE_MLX_EXECUTOR
    mlx::core::array device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
#endif
};

}  // namespace rt
