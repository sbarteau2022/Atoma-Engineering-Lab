// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_embed_pool.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged GPU-resident embedding pool. PROPOSED.
// Implements rt_embed_pool.h with the PagePool/SnapshotStore generation rule.
#include "rt_embed_pool.h"
#ifdef RT_HAVE_MLX_EXECUTOR
#include "rt_mlx_device.h"
#endif

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace rt {
namespace {

constexpr uint32_t kGenMax = std::numeric_limits<uint32_t>::max();

std::string embed_name(const char* what, rt_embed_ref e) {
    return std::string(what) + " embed {index " + std::to_string(e.index) + ", generation " +
           std::to_string(e.generation) + "}";
}

std::string at(uint32_t i) { return "embeds[" + std::to_string(i) + "]: "; }

}  // namespace

EmbedPool::EmbedPool(uint32_t slot_count, uint32_t max_rows, uint32_t hidden_size) {
    reset(slot_count, max_rows, hidden_size);
}

void EmbedPool::reset(uint32_t slot_count, uint32_t max_rows, uint32_t hidden_size) {
    for (size_t i = 0; i < slots_.size(); ++i) {
        const Slot& s = slots_[i];
        if (s.pins > 0)
            fail(RT_BUSY, Diag("embed pool reset: a slot is pinned by an in-flight plan").kv("slot", i).kv("pins", s.pins));
        if (s.allocated)
            fail(RT_BUSY, Diag("embed pool reset: a slot is still allocated; free it first").kv("slot", i));
    }
    if (slot_count > 0 && (max_rows == 0 || hidden_size == 0)) {
        fail(RT_INVALID_ARGUMENT, Diag("embed pool: max_rows and hidden_size must be > 0").kv("max_rows", max_rows).kv("hidden_size", hidden_size));
    }
    const uint64_t sf = uint64_t(max_rows) * uint64_t(hidden_size);
    if (slot_count > 0 && (sf > uint64_t(std::numeric_limits<int>::max()) ||
                           slot_count > uint32_t(std::numeric_limits<int>::max()))) {
        fail(RT_INVALID_ARGUMENT, Diag("embed pool: dimensions exceed the 32-bit shape limit").kv("slot_count", slot_count).kv("max_rows", max_rows).kv("hidden_size", hidden_size));
    }
    max_rows_ = max_rows;
    hidden_size_ = hidden_size;
    slot_floats_ = sf;
    slots_.assign(slot_count, Slot{});
#ifdef RT_HAVE_MLX_EXECUTOR
    if (slot_count > 0 && slot_floats_ > 0) {
        device_pool_ =
            mlx::core::zeros({int(slot_count), int(slot_floats_)}, mlx::core::float32, rt::rt_mlx_device());
        mlx::core::eval(device_pool_);
        mlx::core::synchronize(mlx::core::default_stream(rt::rt_mlx_device()));
    } else {
        device_pool_ = mlx::core::zeros({0}, mlx::core::float32);
    }
#endif
}

EmbedPool::Slot& EmbedPool::checked(rt_embed_ref embed) {
    return const_cast<Slot&>(static_cast<const EmbedPool*>(this)->checked(embed));
}

const EmbedPool::Slot& EmbedPool::checked(rt_embed_ref embed) const {
    if (embed.generation == 0 || embed.index >= slots_.size()) {
        fail(RT_STALE_REF, embed_name("unknown", embed));
    }
    const Slot& s = slots_[embed.index];
    if (!s.allocated || s.generation != embed.generation) {
        fail(RT_STALE_REF, embed_name("stale", embed) + " (slot generation " +
                               std::to_string(s.generation) + ")");
    }
    return s;
}

std::vector<rt_embed_ref> EmbedPool::alloc(uint32_t count) {
    if (count > free_count()) {
        fail(RT_OUT_OF_PAGES, "embed alloc: count " + std::to_string(count) + " > free slots " +
                                  std::to_string(free_count()));
    }
    std::vector<rt_embed_ref> out;
    out.reserve(count);
    for (uint32_t i = 0; i < slots_.size() && out.size() < count; ++i) {
        Slot& s = slots_[i];
        if (s.allocated || s.retired) continue;
        ++s.generation;  // never wraps: free() retires at kGenMax
        s.allocated = true;
        s.rows = 0;
#ifdef RT_HAVE_MLX_EXECUTOR
        if (slot_floats_ > 0) {
            std::fill_n(device_pool_.data<float>() + uint64_t(i) * slot_floats_, slot_floats_, 0.0f);
        }
#else
        s.data.assign(slot_floats_, 0.0f);
#endif
        out.push_back({i, s.generation});
    }
    return out;
}

void EmbedPool::free(const rt_embed_ref* embeds, uint32_t count) {
    if (count == 0) return;
    if (embeds == nullptr) {
        fail(RT_INVALID_ARGUMENT, "embed free: embeds is NULL with count " + std::to_string(count));
    }
    std::unordered_set<uint32_t> seen;
    for (uint32_t i = 0; i < count; ++i) {
        const Slot* s = nullptr;
        try {
            s = &checked(embeds[i]);
        } catch (const Failure& f) {
            fail(f.status, at(i) + f.what());
        }
        if (s->pins > 0) fail(RT_BUSY, at(i) + embed_name("pinned", embeds[i]));
        if (!seen.insert(embeds[i].index).second) {
            fail(RT_INVALID_ARGUMENT, at(i) + embed_name("duplicate", embeds[i]));
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        Slot& s = slots_[embeds[i].index];
        s.allocated = false;
        s.rows = 0;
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

void EmbedPool::check(rt_embed_ref embed) const { (void)checked(embed); }

void EmbedPool::check_unpinned(rt_embed_ref embed) const {
    if (checked(embed).pins > 0) fail(RT_BUSY, embed_name("pinned", embed));
}

void EmbedPool::pin(const std::vector<rt_embed_ref>& embeds) {
    std::unordered_map<uint32_t, uint32_t> adds;
    for (uint32_t i = 0; i < embeds.size(); ++i) {
        try {
            (void)checked(embeds[i]);
        } catch (const Failure& f) {
            fail(f.status, "pin " + at(i) + f.what());
        }
        ++adds[embeds[i].index];
    }
    for (const auto& [index, n] : adds) {
        if (slots_[index].pins > kGenMax - n) {
            fail(RT_INTERNAL, "pin: pin count overflow on embed " + std::to_string(index));
        }
    }
    for (const auto& [index, n] : adds) slots_[index].pins += n;
}

void EmbedPool::unpin(const std::vector<rt_embed_ref>& embeds) {
    std::unordered_map<uint32_t, uint32_t> subs;
    for (uint32_t i = 0; i < embeds.size(); ++i) {
        try {
            (void)checked(embeds[i]);
        } catch (const Failure& f) {
            fail(f.status, "unpin " + at(i) + f.what());
        }
        ++subs[embeds[i].index];
    }
    for (const auto& [index, n] : subs) {
        if (slots_[index].pins < n) {
            fail(RT_INVALID_ARGUMENT, "unpin: embed " + std::to_string(index) + " has " +
                                          std::to_string(slots_[index].pins) + " pins, unpinning " +
                                          std::to_string(n));
        }
    }
    for (const auto& [index, n] : subs) slots_[index].pins -= n;
}

void EmbedPool::write(rt_embed_ref embed, uint32_t rows, const float* in, uint64_t floats) {
    if (!in) fail(RT_INVALID_ARGUMENT, "embed write: in is NULL");
    Slot& s = checked(embed);
    if (s.pins > 0) fail(RT_BUSY, embed_name("pinned", embed));
    if (rows == 0 || rows > max_rows_) {
        fail(RT_INVALID_ARGUMENT, "embed write: rows " + std::to_string(rows) +
                                      " out of range 1.." + std::to_string(max_rows_));
    }
    const uint64_t want = uint64_t(rows) * uint64_t(hidden_size_);
    if (floats != want) {
        fail(RT_INVALID_ARGUMENT, "embed write: floats " + std::to_string(floats) +
                                      " != expected " + std::to_string(want));
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    std::copy_n(in, want, device_pool_.data<float>() + uint64_t(embed.index) * slot_floats_);
#else
    std::copy_n(in, want, s.data.data());
#endif
    s.rows = rows;
}

void EmbedPool::read(rt_embed_ref embed, uint32_t rows, float* out, uint64_t floats) const {
    if (!out) fail(RT_INVALID_ARGUMENT, "embed read: out is NULL");
    const Slot& s = checked(embed);
    if (s.pins > 0) fail(RT_BUSY, embed_name("pinned", embed));
    if (rows == 0 || rows > max_rows_) {
        fail(RT_INVALID_ARGUMENT, "embed read: rows " + std::to_string(rows) +
                                      " out of range 1.." + std::to_string(max_rows_));
    }
    const uint64_t want = uint64_t(rows) * uint64_t(hidden_size_);
    if (floats != want) {
        fail(RT_INVALID_ARGUMENT, "embed read: floats " + std::to_string(floats) +
                                      " != expected " + std::to_string(want));
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    const float* src = device_pool_.data<float>() + uint64_t(embed.index) * slot_floats_;
    std::copy_n(src, want, out);
#else
    std::copy_n(s.data.data(), want, out);
#endif
}

float* EmbedPool::data(rt_embed_ref embed) {
#ifdef RT_HAVE_MLX_EXECUTOR
    (void)checked(embed);
    return slot_floats_ ? (device_pool_.data<float>() + uint64_t(embed.index) * slot_floats_) : nullptr;
#else
    return checked(embed).data.data();
#endif
}

const float* EmbedPool::data(rt_embed_ref embed) const {
#ifdef RT_HAVE_MLX_EXECUTOR
    (void)checked(embed);
    return slot_floats_ ? (device_pool_.data<float>() + uint64_t(embed.index) * slot_floats_) : nullptr;
#else
    return checked(embed).data.data();
#endif
}

uint32_t EmbedPool::active_rows(rt_embed_ref embed) const { return checked(embed).rows; }
uint32_t EmbedPool::slot_count() const { return uint32_t(slots_.size()); }
uint32_t EmbedPool::max_rows() const { return max_rows_; }
uint32_t EmbedPool::hidden_size() const { return hidden_size_; }
uint64_t EmbedPool::slot_floats() const { return slot_floats_; }

uint32_t EmbedPool::free_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(),
                                  [](const Slot& s) { return !s.allocated && !s.retired; }));
}

uint32_t EmbedPool::pinned_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.pins > 0; }));
}

#ifdef RT_TESTING
void EmbedPool::debug_set_generation(uint32_t index, uint32_t generation) {
    if (index >= slots_.size() || slots_[index].allocated || slots_[index].retired)
        fail(RT_INVALID_ARGUMENT, "debug_set_generation: slot must exist and be free");
    slots_[index].generation = generation;
}
#endif

}  // namespace rt
