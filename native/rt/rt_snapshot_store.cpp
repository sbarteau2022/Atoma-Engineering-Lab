// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_snapshot_store.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged recurrent-state snapshot slots. PROPOSED.
// Implements rt_snapshot_store.h with the PagePool generation rule:
// alloc() bumps and hands out the generation; free() bumps again; a slot whose
// next hand-out would wrap to 0 is retired permanently.
#include "rt_snapshot_store.h"
#ifdef RT_HAVE_MLX_EXECUTOR
#include "rt_mlx_copy.h"
#include "rt_mlx_device.h"
#endif

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace rt {
namespace {

constexpr uint32_t kGenMax = std::numeric_limits<uint32_t>::max();

std::string snap_name(const char* what, rt_snapshot_ref s) {
    return std::string(what) + " snapshot {index " + std::to_string(s.index) + ", generation " +
           std::to_string(s.generation) + "}";
}

std::string at(uint32_t i) { return "snaps[" + std::to_string(i) + "]: "; }

#ifdef RT_HAVE_MLX_EXECUTOR
inline float bf16_to_f32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}
#endif

}  // namespace

// Bytes of the whole store; see PagePool::pool_bytes.
uint64_t SnapshotStore::store_bytes(uint32_t count, uint64_t floats, bool use_bf16) {
    const uint64_t one = checked_mul(floats, use_bf16 ? 2u : 4u, "SnapshotStore: floats_per_snapshot * element size");
    const uint64_t all = checked_mul(one, count, "SnapshotStore: count * snapshot bytes");
    if (all > uint64_t(PTRDIFF_MAX))
        fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore: the store is larger than this host can address")
                                      .kv("bytes", all)
                                      .kv("limit", uint64_t(PTRDIFF_MAX)));
    return all;
}

SnapshotStore::SnapshotStore(uint32_t count, uint64_t floats_per_snapshot, bool use_bf16)
    : floats_((void(store_bytes(count, floats_per_snapshot, use_bf16)), floats_per_snapshot)),
      use_bf16_(use_bf16),
      slots_(count) {
#ifdef RT_HAVE_MLX_EXECUTOR
    if (count > 0 && floats_per_snapshot > 0) {
        const auto dt = use_bf16_ ? mlx::core::bfloat16 : mlx::core::float32;
        device_pool_ = mlx::core::zeros({checked_int(count, "SnapshotStore: count"),
                                         checked_int(floats_per_snapshot, "SnapshotStore: floats_per_snapshot")},
                                        dt, rt::mlx_device());
        mlx::core::eval(device_pool_);
        mlx::core::synchronize(mlx::core::default_stream(rt::mlx_device()));
    } else if (use_bf16_) {
        device_pool_ = mlx::core::zeros({0}, mlx::core::bfloat16);
    }
#else
    // See PagePool: no silent downgrade to float32.
    if (use_bf16_)
        fail(RT_UNSUPPORTED, "SnapshotStore: bfloat16 storage requested but this build has no bf16 backend "
                             "(RT_HAVE_MLX_EXECUTOR is off)");
#endif
}

SnapshotStore::Slot& SnapshotStore::checked(rt_snapshot_ref snap) {
    return const_cast<Slot&>(static_cast<const SnapshotStore*>(this)->checked(snap));
}

const SnapshotStore::Slot& SnapshotStore::checked(rt_snapshot_ref snap) const {
    if (snap.generation == 0 || snap.index >= slots_.size()) {
        fail(RT_STALE_REF, snap_name("unknown", snap));
    }
    const Slot& s = slots_[snap.index];
    if (!s.allocated || s.generation != snap.generation) {
        fail(RT_STALE_REF, snap_name("stale", snap) + " (slot generation " +
                               std::to_string(s.generation) + ")");
    }
    return s;
}

std::vector<rt_snapshot_ref> SnapshotStore::alloc(uint32_t count) {
    // Check before reserving: `count` is caller-controlled (up to 2^32 - 1).
    if (count > free_count()) {
        fail(RT_OUT_OF_PAGES, "snapshot alloc: count " + std::to_string(count) +
                                  " > free snapshots " + std::to_string(free_count()));
    }
    std::vector<rt_snapshot_ref> out;
    out.reserve(count);
    for (uint32_t i = 0; i < slots_.size() && out.size() < count; ++i) {
        Slot& s = slots_[i];
        if (s.allocated || s.retired) continue;
        ++s.generation;  // never wraps: free() retires at kGenMax
        s.allocated = true;
        replaced(s);
#ifdef RT_HAVE_MLX_EXECUTOR
        if (floats_ > 0) {
            if (use_bf16_) {
                std::fill_n(device_pool_.data<uint16_t>() + uint64_t(i) * floats_, floats_, uint16_t(0));
            } else {
                std::fill_n(device_pool_.data<float>() + uint64_t(i) * floats_, floats_, 0.0f);
            }
        }
#else
        s.data.assign(floats_, 0.0f);
#endif
        record_digest(s, i);
        out.push_back({i, s.generation});
    }
    return out;
}

void SnapshotStore::check_free(const rt_snapshot_ref* snaps, uint32_t count) const {
    if (count == 0) return;
    if (snaps == nullptr) {
        fail(RT_INVALID_ARGUMENT, "snapshot free: snaps is NULL with count " + std::to_string(count));
    }
    std::unordered_set<uint32_t> seen;
    for (uint32_t i = 0; i < count; ++i) {
        const Slot* s = nullptr;
        try {
            s = &checked(snaps[i]);
        } catch (const Failure& f) {
            fail(f.status, at(i) + f.what());
        }
        if (s->pins > 0) fail(RT_BUSY, at(i) + snap_name("pinned", snaps[i]));
        if (!seen.insert(snaps[i].index).second) {
            fail(RT_INVALID_ARGUMENT, at(i) + snap_name("duplicate", snaps[i]));
        }
    }
}

void SnapshotStore::check_write(rt_snapshot_ref snap) const {
    const Slot& s = checked(snap);
    if (s.pins > 0) fail(RT_BUSY, snap_name("pinned", snap));
    refuse_immutable(s, snap);
}

void SnapshotStore::check_write_raw(const void* in, uint64_t bytes) const {
    const uint64_t esz = use_bf16_ ? 2 : 4;
    if (in == nullptr && bytes != 0) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::write_raw: in is NULL").kv("bytes", bytes));
    if (bytes != floats_ * esz) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::write_raw: byte count does not match the snapshot size").kv("got", bytes).kv("expected", floats_ * esz));
}

void SnapshotStore::free(const rt_snapshot_ref* snaps, uint32_t count) {
    check_free(snaps, count);
    for (uint32_t i = 0; i < count; ++i) {
        Slot& s = slots_[snaps[i].index];
        s.allocated = false;
        s.write_open = false;
        s.immutable = false;
        s.has_page_id = false;
        replaced(s);
        if (s.generation == kGenMax) {
            s.retired = true;
        } else if (++s.generation == kGenMax) {
            s.retired = true;
        }
#ifndef RT_HAVE_MLX_EXECUTOR
        if (s.retired) std::vector<float>().swap(s.data);
#endif
    }
}

void SnapshotStore::check(rt_snapshot_ref snap) const { (void)checked(snap); }

void SnapshotStore::pin(const std::vector<rt_snapshot_ref>& snaps) {
    std::unordered_map<uint32_t, uint32_t> adds;
    for (uint32_t i = 0; i < snaps.size(); ++i) {
        try {
            (void)checked(snaps[i]);
        } catch (const Failure& f) {
            fail(f.status, "pin " + at(i) + f.what());
        }
        ++adds[snaps[i].index];
    }
    for (const auto& [index, n] : adds) {
        if (slots_[index].pins > kGenMax - n) {
            fail(RT_INTERNAL, "pin: pin count overflow on snapshot " + std::to_string(index));
        }
    }
    for (const auto& [index, n] : adds) slots_[index].pins += n;
}

void SnapshotStore::unpin(const std::vector<rt_snapshot_ref>& snaps) {
    std::unordered_map<uint32_t, uint32_t> subs;
    for (uint32_t i = 0; i < snaps.size(); ++i) {
        try {
            (void)checked(snaps[i]);
        } catch (const Failure& f) {
            fail(f.status, "unpin " + at(i) + f.what());
        }
        ++subs[snaps[i].index];
    }
    for (const auto& [index, n] : subs) {
        if (slots_[index].pins < n) {
            fail(RT_INVALID_ARGUMENT, "unpin: snapshot " + std::to_string(index) + " has " +
                                          std::to_string(slots_[index].pins) + " pins, unpinning " +
                                          std::to_string(n));
        }
    }
    for (const auto& [index, n] : subs) slots_[index].pins -= n;
}

void SnapshotStore::check_unpinned(rt_snapshot_ref snap) const {
    if (checked(snap).pins > 0) fail(RT_BUSY, snap_name("pinned", snap));
}

float* SnapshotStore::data(rt_snapshot_ref snap) {
    Slot& s = checked(snap);
    refuse_immutable(s, snap);
    check_digest(s, snap.index, snap.generation);
    s.write_open = true;
    settle(snap.index);
    s.update.reset();
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) fail(RT_UNSUPPORTED, "SnapshotStore::data() float* unavailable on bfloat16 store");
    return floats_ ? (device_pool_.data<float>() + uint64_t(snap.index) * floats_) : nullptr;
#else
    return s.data.data();
#endif
}
const float* SnapshotStore::data(rt_snapshot_ref snap) const {
    const Slot& s = checked(snap);
    check_digest(s, snap.index, snap.generation);
    const_cast<SnapshotStore*>(this)->settle(snap.index);  // the contents do not change, only where they are
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) fail(RT_UNSUPPORTED, "SnapshotStore::data() float* unavailable on bfloat16 store");
    return floats_ ? (device_pool_.data<float>() + uint64_t(snap.index) * floats_) : nullptr;
#else
    return s.data.data();
#endif
}

void SnapshotStore::read_floats(rt_snapshot_ref snap, float* out, uint64_t floats) const {
    if (out == nullptr && floats != 0) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::read_floats: out is NULL").kv("floats", floats));
    if (floats != floats_) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::read_floats: element count does not match the snapshot size").kv("got", floats).kv("snapshot_floats", floats_));
    const Slot& s = checked(snap);
    check_digest(s, snap.index, snap.generation);
    if (floats == 0) return;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (s.held) {
        s.held->copy_to(out);
        return;
    }
    if (use_bf16_) {
        const uint16_t* src = device_pool_.data<uint16_t>() + uint64_t(snap.index) * floats_;
        for (uint64_t k = 0; k < floats; ++k) out[k] = bf16_to_f32(src[k]);
        return;
    }
    std::copy_n(device_pool_.data<float>() + uint64_t(snap.index) * floats_, floats, out);
#else
    std::copy_n(s.data.data(), floats, out);
#endif
}

void SnapshotStore::write_floats(rt_snapshot_ref snap, const float* in, uint64_t floats) {
    if (in == nullptr && floats != 0) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::write_floats: in is NULL").kv("floats", floats));
    if (floats != floats_) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::write_floats: element count does not match the snapshot size").kv("got", floats).kv("snapshot_floats", floats_));
    Slot& s = checked(snap);
    refuse_immutable(s, snap);
    replaced(s);
    if (floats == 0) {
        record_digest(s, snap.index);
        return;
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) {
        uint16_t* dst = device_pool_.data<uint16_t>() + uint64_t(snap.index) * floats_;
        for (uint64_t k = 0; k < floats; ++k) dst[k] = f32_to_bf16(in[k]);
    } else {
        std::copy_n(in, floats, device_pool_.data<float>() + uint64_t(snap.index) * floats_);
    }
#else
    std::copy_n(in, floats, s.data.data());
#endif
    record_digest(s, snap.index);
}

void SnapshotStore::read_raw(rt_snapshot_ref snap, void* out, uint64_t bytes) const {
    const uint64_t esz = use_bf16_ ? 2 : 4;
    if (out == nullptr && bytes != 0) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::read_raw: out is NULL").kv("bytes", bytes));
    if (bytes != floats_ * esz) fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::read_raw: byte count does not match the snapshot size").kv("got", bytes).kv("expected", floats_ * esz));
    const Slot& s = checked(snap);
    check_digest(s, snap.index, snap.generation);
    if (bytes == 0) return;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (s.held) {
        s.held->copy_to(static_cast<float*>(out));  // held slots are of a float32 store only
        return;
    }
    const char* base = use_bf16_ ? reinterpret_cast<const char*>(device_pool_.data<uint16_t>())
                                 : reinterpret_cast<const char*>(device_pool_.data<float>());
    std::memcpy(out, base + uint64_t(snap.index) * bytes, bytes);
#else
    std::memcpy(out, s.data.data(), bytes);
#endif
}

void SnapshotStore::write_raw(rt_snapshot_ref snap, const void* in, uint64_t bytes) {
    check_write_raw(in, bytes);
    Slot& s = checked(snap);
    refuse_immutable(s, snap);
    replaced(s);
    if (bytes == 0) {
        record_digest(s, snap.index);
        return;
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    char* base = use_bf16_ ? reinterpret_cast<char*>(device_pool_.data<uint16_t>())
                           : reinterpret_cast<char*>(device_pool_.data<float>());
    std::memcpy(base + uint64_t(snap.index) * bytes, in, bytes);
#else
    std::memcpy(s.data.data(), in, bytes);
#endif
    record_digest(s, snap.index);
}

uint64_t SnapshotStore::floats_per_snapshot() const { return floats_; }
uint32_t SnapshotStore::count() const { return uint32_t(slots_.size()); }
uint32_t SnapshotStore::free_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(),
                                  [](const Slot& s) { return !s.allocated && !s.retired; }));
}

uint64_t SnapshotStore::slot_bytes_len() const { return floats_ * (use_bf16_ ? 2u : 4u); }

const uint8_t* SnapshotStore::slot_bytes(uint32_t index) const {
    return const_cast<SnapshotStore*>(this)->slot_bytes_mut(index);
}

uint8_t* SnapshotStore::slot_bytes_mut(uint32_t index) {
    const uint64_t n = slot_bytes_len();
    if (n == 0) return nullptr;
#ifdef RT_HAVE_MLX_EXECUTOR
    char* base = use_bf16_ ? reinterpret_cast<char*>(device_pool_.data<uint16_t>())
                           : reinterpret_cast<char*>(device_pool_.data<float>());
    return reinterpret_cast<uint8_t*>(base + uint64_t(index) * n);
#else
    return reinterpret_cast<uint8_t*>(slots_[index].data.data());
#endif
}

void SnapshotStore::record_digest(Slot& slot, uint32_t index) {
    slot.digest_recorded = false;
    slot.write_open = false;
    if (!content_check_) return;
    ++digests_computed_;
    slot.tag_write = next_tag_write(slot.tag_write, ContentKind::kSnapshot, index);
    const uint64_t n = slot_bytes_len();
    slot.content_tag = content_tag(*content_key_, ContentKind::kSnapshot, index, slot.tag_write,
                                   n == 0 ? nullptr : slot_bytes(index), static_cast<size_t>(n));
    slot.digest_recorded = true;
}

void SnapshotStore::check_digest(const Slot& slot, uint32_t index, uint32_t generation) const {
    if (!content_check_) return;
    const uint64_t n = slot_bytes_len();
    check_content_tag(*content_key_, slot.write_open, slot.digest_recorded, slot.content_tag, ContentKind::kSnapshot,
                      index, generation, slot.tag_write, n == 0 ? nullptr : slot_bytes(index),
                      static_cast<size_t>(n));
}

void SnapshotStore::set_content_key(std::shared_ptr<const ContentKey> key) {
    if (content_check_) fail(RT_BUSY, "SnapshotStore::set_content_key: content checking is on under the old key");
    content_key_ = std::move(key);
}

void SnapshotStore::refuse_immutable(const Slot& slot, rt_snapshot_ref snap) const {
    if (!slot.immutable) return;
    Diag d("immutable checkpoint");
    d.kv("index", snap.index).kv("generation", snap.generation);
    if (slot.has_page_id) d.kv("page_id", slot.page_id);
    fail(RT_INVALID_ARGUMENT, d);
}

void SnapshotStore::copy_forward(rt_snapshot_ref src, rt_snapshot_ref dst, uint32_t page_id) {
    if (src.index == dst.index) fail(RT_INVALID_ARGUMENT, "copy_forward: src == dst");
    Slot* sp = nullptr;
    Slot* dp = nullptr;
    try {
        sp = &checked(src);
    } catch (const Failure& f) {
        fail(f.status, std::string("copy_forward src: ") + f.what());
    }
    try {
        dp = &checked(dst);
    } catch (const Failure& f) {
        fail(f.status, std::string("copy_forward dst: ") + f.what());
    }
    refuse_immutable(*dp, dst);
    check_digest(*sp, src.index, src.generation);
    settle(src.index);
    replaced(*dp);
    const uint64_t n = slot_bytes_len();
    if (n > 0) std::memcpy(slot_bytes_mut(dst.index), slot_bytes(src.index), static_cast<size_t>(n));
    record_digest(*dp, dst.index);
    dp->immutable = false;
    dp->has_page_id = false;
    // The source bytes did not change; refresh its digest so the checkpoint
    // a later checked read sees is the bytes just copied.
    record_digest(*sp, src.index);
    sp->immutable = true;
    sp->has_page_id = true;
    sp->page_id = page_id;
}

void SnapshotStore::set_content_check(bool on) {
    if (on && !content_key_) fail(RT_INVALID_ARGUMENT, "SnapshotStore::set_content_check: no content key was set");
    content_check_ = on;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        Slot& s = slots_[i];
        settle(i);  // a tag is over the row's bytes
        if (on && s.allocated) {
            record_digest(s, i);
        } else {
            s.digest_recorded = false;
            s.write_open = false;
        }
    }
}

void SnapshotStore::settle(uint32_t index) {
#ifdef RT_HAVE_MLX_EXECUTOR
    Slot& s = slots_[index];
    if (!s.held) return;
    s.held->copy_to(device_pool_.data<float>() + uint64_t(index) * floats_);
    let_go(s);
    ++settled_;
#else
    (void)index;
#endif
}

void SnapshotStore::let_go(Slot& slot) {
#ifdef RT_HAVE_MLX_EXECUTOR
    if (slot.held) --held_;
    slot.held.reset();
#else
    (void)slot;
#endif
}

void SnapshotStore::replaced(Slot& slot) {
    let_go(slot);
    slot.update.reset();
}

void SnapshotStore::set_update(uint32_t index, StateUpdate update) {
    if (index >= slots_.size() || !slots_[index].allocated)
        fail(RT_INVALID_ARGUMENT, Diag("SnapshotStore::set_update: snapshot slot must exist and be allocated").kv("index", index));
    if (update.empty()) fail(RT_INTERNAL, Diag("SnapshotStore::set_update: an update of no bytes").kv("index", index));
    slots_[index].update = std::make_shared<const StateUpdate>(std::move(update));
}

void SnapshotStore::settle_row(rt_snapshot_ref snap) {
    checked(snap);
    settle(snap.index);
}

void SnapshotStore::settle_unpinned() {
    for (uint32_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].pins == 0) settle(i);
}

void SnapshotStore::set_residency(bool on) {
    residency_ = on;
    if (!on)
        for (uint32_t i = 0; i < slots_.size(); ++i) settle(i);
}

void SnapshotStore::commit_open_digests(const std::vector<rt_snapshot_ref>& pinned) {
    for (const rt_snapshot_ref& p : pinned) {
        Slot& s = slots_[p.index];
        if (s.allocated && s.write_open) record_digest(s, p.index);
    }
}

#ifdef RT_TESTING
void SnapshotStore::debug_set_generation(uint32_t index, uint32_t generation) {
    if (index >= slots_.size() || slots_[index].allocated || slots_[index].retired)
        fail(RT_INVALID_ARGUMENT, "debug_set_generation: slot must exist and be free");
    slots_[index].generation = generation;
}

void SnapshotStore::debug_corrupt_byte(uint32_t index, uint64_t offset) {
    if (index >= slots_.size() || !slots_[index].allocated)
        fail(RT_INVALID_ARGUMENT, "debug_corrupt_byte: snapshot slot must exist and be allocated");
    const uint64_t n = slot_bytes_len();
    if (offset >= n) fail(RT_INVALID_ARGUMENT, "debug_corrupt_byte: no such byte in the slot");
    settle(index);
    slots_[index].update.reset();
    slot_bytes_mut(index)[offset] ^= 0x01u;
}
#endif

#ifdef RT_HAVE_MLX_EXECUTOR
const HeldState::Part& HeldState::part(uint64_t first_float) const {
    for (const Part& p : parts)
        if (p.at == first_float) return p;
    fail(RT_INTERNAL, Diag("HeldState: no part starts there").kv("at", first_float).kv("parts", uint64_t(parts.size())));
}

void HeldState::copy_to(float* row) const {
    rt_parallel_for(parts.size(), [&](size_t i) { rt_copy_flat_f32(parts[i].array, row + parts[i].at); });
}

void SnapshotStore::hold(uint32_t index, HeldState state) {
    uint64_t next = 0;
    for (HeldState::Part& p : state.parts) {
        const bool f32 = p.array.dtype() == mlx::core::float32;
        if (p.at != next || (!f32 && p.array.dtype() != mlx::core::bfloat16) || !p.array.is_available())
            fail(RT_INTERNAL, Diag("SnapshotStore::hold: a part is out of order, unevaluated, or neither float32 nor "
                                   "bfloat16")
                                  .kv("index", index).kv("at", p.at).kv("expected_at", next));
        next += p.array.size();
    }
    if (next != floats_ || use_bf16_)
        fail(RT_INTERNAL, Diag("SnapshotStore::hold: the parts are not one float32 snapshot")
                              .kv("index", index).kv("floats", next).kv("snapshot_floats", floats_));
    // On CUDA the first host read of a buffer moves it: MLX copies it to managed memory, frees the device copy and
    // changes the pointer, under no lock (cuda/allocator.cpp, Buffer::raw_ptr). The rows of one pass share a buffer, and
    // their leases are read on several threads while this one builds the next step from it. So the move is made here, on
    // the engine's thread, before anyone else can hold the state; every later read finds the pointer as it stays. On
    // Metal and the CPU this reads a pointer.
    for (const HeldState::Part& p : state.parts) (void)p.array.data<uint8_t>();
    // The checks of a host write, and the slot marked open for commit_open_digests.
    float* row = static_cast<float*>(host_row(index));
    if (!residency_ || content_check_) {
        state.copy_to(row);
        return;
    }
    slots_[index].held = std::make_shared<const HeldState>(std::move(state));
    ++held_;
    ++kept_;
}

std::shared_ptr<const HeldState> SnapshotStore::lease(rt_snapshot_ref snap) {
    const Slot& s = checked(snap);
    if (s.held) ++leased_;
    return s.held;
}

void SnapshotStore::check_read(rt_snapshot_ref snap) const {
    check_digest(checked(snap), snap.index, snap.generation);
}

void* SnapshotStore::host_row(uint32_t index) {
    if (index >= slots_.size()) fail(RT_INVALID_ARGUMENT, "SnapshotStore::host_row: snapshot index out of range");
    if (floats_ == 0) fail(RT_INVALID_ARGUMENT, "SnapshotStore::host_row: zero-sized snapshots");
    // Resident-buffer check: the pool array must be the evaluated array this owner allocated (not the placeholder
    // left by take_device_array(), not a re-formed or foreign array) before anything writes through data<>().
    if (!device_pool_.is_available() || device_pool_.size() != uint64_t(slots_.size()) * floats_)
        fail(RT_INVALID_ARGUMENT, "host_row: device pool array is not the resident evaluated array");
    if (slots_[index].allocated) {
        refuse_immutable(slots_[index], rt_snapshot_ref{index, slots_[index].generation});
        slots_[index].write_open = true;
        replaced(slots_[index]);
    }
    if (use_bf16_) return device_pool_.data<uint16_t>() + uint64_t(index) * floats_;
    return device_pool_.data<float>() + uint64_t(index) * floats_;
}
#endif

}  // namespace rt
