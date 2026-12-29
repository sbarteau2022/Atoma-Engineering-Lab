// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_snapshot_store.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged recurrent-state snapshot slots. PROPOSED.
// Owner: implemented in rt_snapshot_store.cpp. Same threading and generation
// rules as PagePool. A snapshot holds the full recurrent state of one sequence
// (all recurrent layers) at a block boundary, so it can resume together with
// the attention KV pages of a cached prefix (vllm-metal "align" mode).
#pragma once
#include "rt_content_tag.h"
#include "rt_internal.h"

#ifdef RT_HAVE_MLX_EXECUTOR
#include <mlx/mlx.h>
#endif
#include <atomic>
#include <memory>
#include <optional>
#include <vector>

namespace rt {

#ifdef RT_HAVE_MLX_EXECUTOR
// Packet RES, ONE_MIND.md 8.4.25. A snapshot's contents as the evaluated arrays of the step that made them, in the
// order of the row and covering all of it: float32, or bfloat16 that widens to the row's float32 exactly. Arrays are
// immutable, and MLX reuses a buffer only when nothing else holds it, so what is held here does not change.
// Packet GDB, ONE_MIND.md 8.4.26. A state that is row `row` of `pass`, the states of all the sequences of one pass.
struct StateRow {
    mlx::core::array pass;
    int row;
};
struct HeldState {
    struct Part {
        uint64_t at;  // first float of the row this part holds
        mlx::core::array array;
        std::optional<StateRow> in;  // `array` is this row of it
    };
    std::vector<Part> parts;
    const mlx::core::array& at(uint64_t first_float) const { return part(first_float).array; }
    // Null when the part that starts there is no pass's row.
    const StateRow* row_at(uint64_t first_float) const {
        const Part& p = part(first_float);
        return p.in ? &*p.in : nullptr;
    }
    const Part& part(uint64_t first_float) const;
    void copy_to(float* row) const;
};
#endif

// Packet STATE-ADD, ONE_MIND.md 8.4.25. What the one token of a step added to the recurrent state: the bytes the state
// after the step was computed from, besides the state before it. In the order and types of the executor that made them.
using StateUpdate = std::vector<uint8_t>;

class SnapshotStore {
public:
    SnapshotStore(uint32_t count, uint64_t floats_per_snapshot, bool use_bf16 = false);

    std::vector<rt_snapshot_ref> alloc(uint32_t count);   // all-or-nothing, RT_OUT_OF_PAGES
    void free(const rt_snapshot_ref* snaps, uint32_t count);  // validate all first; RT_BUSY if pinned
    // What free() and a write check, with nothing changed; see PagePool::check_free. check_write is the ref, the pin
    // (RT_BUSY) and the immutable-checkpoint refusal of write_floats and write_raw.
    void check_free(const rt_snapshot_ref* snaps, uint32_t count) const;
    void check_write(rt_snapshot_ref snap) const;
    void check_write_raw(const void* in, uint64_t bytes) const;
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

    // Packet SV-2, ONE_MIND.md §8.4.9. Copy `src` into `dst` before a step
    // enters the page `page_id`. `src` is then the checkpoint slab for that
    // page and a write to it refuses. `dst` stays mutable.
    void copy_forward(rt_snapshot_ref src, rt_snapshot_ref dst, uint32_t page_id);
    // Packet RES. Writes the row of every slot that holds arrays and that no plan pins, so that what is held stays
    // what the plans in flight name.
    void settle_unpinned();
    // Writes `snap`'s row if the slot holds arrays (nothing if it does not), for a reader that takes the row from
    // the pool array itself: the step program, whose traced input is the pool and a row number (packet T-S1a).
    void settle_row(rt_snapshot_ref snap);
    void set_residency(bool on);
    bool residency() const { return residency_; }
    struct StateCounts {
        uint64_t held = 0;     // slots holding arrays now
        uint64_t kept = 0;     // states put in a slot as arrays
        uint64_t settled = 0;  // of those, the ones whose row was written after all
        uint64_t leased = 0;
    };
    // Any thread: the executor may be holding states meanwhile.
    StateCounts state_counts() const { return {held_, kept_, settled_, leased_}; }
    // Packet STATE-ADD. Says what the step that just wrote slot `index` added to it. Called after the contents are
    // written; any later write of the slot, and freeing it, forgets the update.
    void set_update(uint32_t index, StateUpdate update);
    // Null when the last write of the slot was not a step of one token, or its executor does not say.
    std::shared_ptr<const StateUpdate> update(rt_snapshot_ref snap) const { return checked(snap).update; }
    // Packet SV-7, ONE_MIND.md §8.4.9. See PagePool::commit_open_digests.
    void commit_open_digests(const std::vector<rt_snapshot_ref>& pinned);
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

    uint64_t floats_per_snapshot() const;
    uint32_t count() const;
    uint32_t free_count() const;

#ifdef RT_HAVE_MLX_EXECUTOR
    // Mutable host pointer to the start of row `index` of the persistent device array (unified memory), for the
    // executor's in-place writeback. Elements are uint16_t (bf16) or float per is_bf16(). Bounds-checked only: like
    // the graph writeback it replaces, it does not touch generations or pins (callers hold the plan's pins).
    // The caller writes the whole row, so the bytes it replaces are not checked: what a step must check is the row
    // it reads, with check_read (packet SV-7b).
    void* host_row(uint32_t index);
    // Checks a slot the GPU is about to read through device_array() (packet SV-7b). A no-op when checking is off.
    void check_read(rt_snapshot_ref snap) const;
    // Packet RES. The slot now holds `state` in place of its row's bytes, which are stale until the slot is settled.
    // The same rules as host_row: the whole slot is replaced, pins are the caller's. With residency off or content
    // checking on the row is written at once and nothing is held.
    void hold(uint32_t index, HeldState state);
    // The arrays a slot holds, null when its contents are its row. A reader of device_array() asks this first.
    const HeldState* held(rt_snapshot_ref snap) const { return checked(snap).held.get(); }
    // The same, kept alive by the caller past any change to the slot. Counted when not null.
    std::shared_ptr<const HeldState> lease(rt_snapshot_ref snap);
    // Rows only: a slot of which held() is not null has its contents elsewhere.
    const mlx::core::array& device_array() const { return device_pool_; }
    mlx::core::array take_device_array() {
        for (uint32_t i = 0; i < slots_.size(); ++i) settle(i);
        mlx::core::array out = std::move(device_pool_);
        device_pool_ = mlx::core::zeros({0}, use_bf16_ ? mlx::core::bfloat16 : mlx::core::float32);
        return out;
    }
    void set_device_array(mlx::core::array arr) { device_pool_ = std::move(arr); }
#endif

#ifdef RT_TESTING
    // Test-only: see PagePool::debug_set_generation.
    void debug_set_generation(uint32_t index, uint32_t generation);
    // Packet SV-7, ONE_MIND.md §8.4.9. Flip one byte and leave the recorded digest.
    void debug_corrupt_byte(uint32_t index, uint64_t offset = 0);
    uint64_t debug_tag_write(uint32_t index) const { return slots_.at(index).tag_write; }
    void debug_set_tag_write(uint32_t index, uint64_t write) { slots_.at(index).tag_write = write; }
#endif

private:
    static uint64_t store_bytes(uint32_t count, uint64_t floats, bool use_bf16);
    struct Slot {
        uint32_t generation = 0;
        uint32_t pins = 0;
        bool allocated = false;
        bool retired = false;
        // Packet SV-2, ONE_MIND.md §8.4.9. Set by copy_forward on the source slab.
        bool immutable = false;
        bool has_page_id = false;
        uint32_t page_id = 0;
        // Packet SV-7, ONE_MIND.md §8.4.9. Same meaning as PagePool::Slot.
        bool write_open = false;
        bool digest_recorded = false;
        uint64_t tag_write = 0;  // number of the last tagged write; never falls, so no nonce repeats (SV-7b)
        ContentTag content_tag{};
        std::shared_ptr<const StateUpdate> update;  // packet STATE-ADD; null: the contents came another way
#ifdef RT_HAVE_MLX_EXECUTOR
        std::shared_ptr<const HeldState> held;  // packet RES; not null: the row's bytes are stale
#else
        std::vector<float> data;
#endif
    };
    Slot& checked(rt_snapshot_ref snap);
    const Slot& checked(rt_snapshot_ref snap) const;
    // Packet RES. Writes a held slot's row and lets its arrays go. Before anything that uses the row's bytes.
    void settle(uint32_t index);
    // Drops the arrays a slot holds; its contents are the row from here on.
    void let_go(Slot& slot);
    // The slot's contents are about to be replaced or given up.
    void replaced(Slot& slot);
    // Packet SV-7, ONE_MIND.md §8.4.9.
    uint64_t slot_bytes_len() const;
    const uint8_t* slot_bytes(uint32_t index) const;
    uint8_t* slot_bytes_mut(uint32_t index);
    void record_digest(Slot& slot, uint32_t index);
    void check_digest(const Slot& slot, uint32_t index, uint32_t generation) const;
    // Packet SV-2, ONE_MIND.md §8.4.9.
    void refuse_immutable(const Slot& slot, rt_snapshot_ref snap) const;

    uint64_t floats_;
    bool use_bf16_ = false;
    bool content_check_ = false;
    bool residency_ = true;
    std::atomic<uint64_t> held_{0}, kept_{0}, settled_{0}, leased_{0};
    std::shared_ptr<const ContentKey> content_key_;
    std::atomic<uint64_t> digests_computed_{0};  // see PagePool
    std::vector<Slot> slots_;
#ifdef RT_HAVE_MLX_EXECUTOR
    mlx::core::array device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
#endif
};

}  // namespace rt
