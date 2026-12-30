// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_page_pool.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Generation-tagged KV page pool with host spill slots. PROPOSED.
// Implements rt_page_pool.h, which states what the engine mutex guards.
#include "rt_page_pool.h"
#ifdef RT_HAVE_MLX_EXECUTOR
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

std::string page_name(const char* what, rt_page_ref p) {
    return std::string(what) + " page {index " + std::to_string(p.index) + ", generation " +
           std::to_string(p.generation) + "}";
}

std::string at(uint32_t i) { return "pages[" + std::to_string(i) + "]: "; }

// Second bump of the generation rule (free / spill / host restore). Leaves the
// slot retired when the next hand-out would wrap the generation to 0.
template <typename SlotT>
void bump_on_release(SlotT& s) {
    if (s.generation == kGenMax) {
        s.retired = true;
        return;
    }
    ++s.generation;
    if (s.generation == kGenMax) s.retired = true;
}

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

// Bytes of the whole pool. Every offset the pool forms (index * page_floats * element size) is below it, so one
// check here covers them all; a size that does not fit is refused before any slot exists.
uint64_t PagePool::pool_bytes(uint32_t page_count, uint64_t page_floats, bool use_bf16) {
    const uint64_t page = checked_mul(page_floats, use_bf16 ? 2u : 4u, "PagePool: page_floats * element size");
    const uint64_t all = checked_mul(page, page_count, "PagePool: page_count * page bytes");
    if (all > uint64_t(PTRDIFF_MAX))
        fail(RT_INVALID_ARGUMENT, Diag("PagePool: the pool is larger than this host can address")
                                      .kv("bytes", all)
                                      .kv("limit", uint64_t(PTRDIFF_MAX)));
    return all;
}

PagePool::PagePool(uint32_t page_count, uint32_t host_slots, uint64_t page_floats, bool use_bf16)
    : page_floats_((void(pool_bytes(page_count, page_floats, use_bf16)), page_floats)),
      use_bf16_(use_bf16),
      slots_(page_count),
      host_(host_slots) {
#ifdef RT_HAVE_MLX_EXECUTOR
    if (page_count > 0 && page_floats > 0) {
        const auto dt = use_bf16_ ? mlx::core::bfloat16 : mlx::core::float32;
        device_pool_ = mlx::core::zeros({checked_int(page_count, "PagePool: page_count"),
                                         checked_int(page_floats, "PagePool: page_floats")},
                                        dt, rt::mlx_device());
        mlx::core::eval(device_pool_);
        mlx::core::synchronize(mlx::core::default_stream(rt::mlx_device()));
    } else if (use_bf16_) {
        device_pool_ = mlx::core::zeros({0}, mlx::core::bfloat16);
    }
#else
    // The source silently stored float32 here. A caller that asked for bf16 and
    // got f32 would persist pages in the wrong format without knowing.
    if (use_bf16_)
        fail(RT_UNSUPPORTED, "PagePool: bfloat16 storage requested but this build has no bf16 backend "
                             "(RT_HAVE_MLX_EXECUTOR is off)");
#endif
}

PagePool::Slot& PagePool::checked(rt_page_ref page) {
    return const_cast<Slot&>(static_cast<const PagePool*>(this)->checked(page));
}

const PagePool::Slot& PagePool::checked(rt_page_ref page) const {
    if (page.generation == 0 || page.index >= slots_.size()) {
        fail(RT_STALE_REF, page_name("unknown", page));
    }
    const Slot& s = slots_[page.index];
    if (!s.allocated || s.generation != page.generation) {
        fail(RT_STALE_REF, page_name("stale", page) + " (slot generation " +
                               std::to_string(s.generation) + ")");
    }
    return s;
}

std::vector<rt_page_ref> PagePool::alloc(uint32_t count) {
    // Check before reserving: `count` is caller-controlled (up to 2^32 - 1).
    if (count > free_count()) {
        fail(RT_OUT_OF_PAGES, "alloc: count " + std::to_string(count) + " > free pages " +
                                  std::to_string(free_count()));
    }
    std::vector<rt_page_ref> out;
    out.reserve(count);
    for (uint32_t i = 0; i < slots_.size() && out.size() < count; ++i) {
        Slot& s = slots_[i];
        if (s.allocated || s.retired) continue;
        ++s.generation;  // never wraps: bump_on_release retires at kGenMax
        s.allocated = true;
#ifdef RT_HAVE_MLX_EXECUTOR
        if (page_floats_ > 0) {
            if (use_bf16_) {
                std::fill_n(device_pool_.data<uint16_t>() + uint64_t(i) * page_floats_, page_floats_, uint16_t(0));
            } else {
                std::fill_n(device_pool_.data<float>() + uint64_t(i) * page_floats_, page_floats_, 0.0f);
            }
        }
#else
        s.data.assign(page_floats_, 0.0f);
#endif
        record_digest(s, i);
        out.push_back({i, s.generation});
    }
    return out;
}

void PagePool::free(const rt_page_ref* pages, uint32_t count) {
    check_free(pages, count);
    for (uint32_t i = 0; i < count; ++i) {
        Slot& s = slots_[pages[i].index];
        s.allocated = false;
        s.write_open = false;
        bump_on_release(s);
#ifndef RT_HAVE_MLX_EXECUTOR
        if (s.retired) std::vector<float>().swap(s.data);
#endif
    }
}

void PagePool::check_free(const rt_page_ref* pages, uint32_t count) const {
    if (count == 0) return;
    if (pages == nullptr) fail(RT_INVALID_ARGUMENT, "free: pages is NULL with count " + std::to_string(count));
    std::unordered_set<uint32_t> seen;
    for (uint32_t i = 0; i < count; ++i) {
        const Slot* s = nullptr;
        try {
            s = &checked(pages[i]);
        } catch (const Failure& f) {
            fail(f.status, at(i) + f.what());
        }
        if (s->pins > 0) fail(RT_BUSY, at(i) + page_name("pinned", pages[i]));
        if (!seen.insert(pages[i].index).second) {
            fail(RT_INVALID_ARGUMENT, at(i) + page_name("duplicate", pages[i]));
        }
    }
}

void PagePool::check_copy(rt_page_ref src, rt_page_ref dst) const {
    const Slot* sp = nullptr;
    const Slot* dp = nullptr;
    try {
        sp = &checked(src);
    } catch (const Failure& f) {
        fail(f.status, std::string("copy src: ") + f.what());
    }
    try {
        dp = &checked(dst);
    } catch (const Failure& f) {
        fail(f.status, std::string("copy dst: ") + f.what());
    }
    if (src.index == dst.index) fail(RT_INVALID_ARGUMENT, "copy: src == dst (" + page_name("", src) + ")");
    if (sp->pins > 0) fail(RT_BUSY, "copy src: " + page_name("pinned", src));
    if (dp->pins > 0) fail(RT_BUSY, "copy dst: " + page_name("pinned", dst));
    check_digest(*sp, src.index, src.generation);
}

void PagePool::copy(rt_page_ref src, rt_page_ref dst) {
    check_copy(src, dst);
    Slot* dp = &slots_[dst.index];
#ifdef RT_HAVE_MLX_EXECUTOR
    if (page_floats_ > 0) {
        if (use_bf16_) {
            uint16_t* base = device_pool_.data<uint16_t>();
            std::copy_n(base + uint64_t(src.index) * page_floats_, page_floats_,
                        base + uint64_t(dst.index) * page_floats_);
        } else {
            float* base = device_pool_.data<float>();
            std::copy_n(base + uint64_t(src.index) * page_floats_, page_floats_,
                        base + uint64_t(dst.index) * page_floats_);
        }
    }
#else
    std::copy(slots_[src.index].data.begin(), slots_[src.index].data.end(), dp->data.begin());
#endif
    record_digest(*dp, dst.index);
}

rt_host_ref PagePool::spill(rt_page_ref page) {
    Slot* sp = nullptr;
    try {
        sp = &checked(page);
    } catch (const Failure& f) {
        fail(f.status, std::string("spill: ") + f.what());
    }
    if (sp->pins > 0) fail(RT_BUSY, "spill: " + page_name("pinned", page));
    check_digest(*sp, page.index, page.generation);
    uint32_t h = 0;
    for (; h < host_.size(); ++h) {
        if (!host_[h].used && !host_[h].retired) break;
    }
    if (h == host_.size()) fail(RT_OUT_OF_PAGES, Diag("spill: every host slot is in use or retired").kv("host_slots", host_.size()));

    HostSlot& hs = host_[h];
    ++hs.generation;  // never wraps: bump_on_release retires at kGenMax
    hs.used = true;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (page_floats_ > 0) {
        if (use_bf16_) {
            const uint16_t* p = device_pool_.data<uint16_t>() + uint64_t(page.index) * page_floats_;
            hs.data.resize(page_floats_);
            for (uint64_t k = 0; k < page_floats_; ++k) hs.data[k] = bf16_to_f32(p[k]);
        } else {
            const float* p = device_pool_.data<float>() + uint64_t(page.index) * page_floats_;
            hs.data.assign(p, p + page_floats_);
        }
    } else {
        hs.data.clear();
    }
#else
    hs.data = std::move(sp->data);
    sp->data.clear();
#endif
    sp->allocated = false;
    sp->write_open = false;
    bump_on_release(*sp);
    return {h, hs.generation};
}

rt_page_ref PagePool::restore(rt_host_ref host) {
    if (host.generation == 0 || host.slot >= host_.size() || !host_[host.slot].used ||
        host_[host.slot].generation != host.generation) {
        fail(RT_STALE_REF, "restore: stale host ref {slot " + std::to_string(host.slot) +
                               ", generation " + std::to_string(host.generation) + "}");
    }
    uint32_t i = 0;
    for (; i < slots_.size(); ++i) {
        if (!slots_[i].allocated && !slots_[i].retired) break;
    }
    if (i == slots_.size()) fail(RT_OUT_OF_PAGES, Diag("restore: every device page is in use or retired").kv("page_count", slots_.size()));

    HostSlot& hs = host_[host.slot];
    Slot& s = slots_[i];
    ++s.generation;
    s.allocated = true;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (page_floats_ > 0) {
        if (use_bf16_) {
            uint16_t* dst = device_pool_.data<uint16_t>() + uint64_t(i) * page_floats_;
            for (uint64_t k = 0; k < page_floats_; ++k) dst[k] = f32_to_bf16(hs.data[k]);
        } else {
            std::copy_n(hs.data.data(), page_floats_, device_pool_.data<float>() + uint64_t(i) * page_floats_);
        }
    }
    hs.data.clear();
#else
    s.data = std::move(hs.data);
    hs.data.clear();
#endif
    hs.used = false;
    bump_on_release(hs);
    record_digest(s, i);
    return {i, s.generation};
}

void PagePool::check(rt_page_ref page) const { (void)checked(page); }

// pin() and unpin() run once per step over the whole block table, so they
// allocate nothing: the per-page count of a call lives in Slot::tally (audit
// F12; a hash map here was more than half of the engine shell's cost per step
// at 32k context). Both are all-or-nothing: every ref and every count is
// checked before one pin changes.
void PagePool::clear_tally(const std::vector<rt_page_ref>& pages, uint32_t counted) noexcept {
    for (uint32_t i = 0; i < counted; ++i) slots_[pages[i].index].tally = 0;
}

void PagePool::pin(const std::vector<rt_page_ref>& pages) {
    const uint32_t n = uint32_t(pages.size());
    for (uint32_t i = 0; i < n; ++i) {
        try {
            (void)checked(pages[i]);
        } catch (const Failure& f) {
            clear_tally(pages, i);
            fail(f.status, "pin " + at(i) + f.what());
        } catch (...) {
            // Not a refusal: building the refusal's text failed (out of host
            // memory). The counts of the refs before this one must still go.
            clear_tally(pages, i);
            throw;
        }
        ++slots_[pages[i].index].tally;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const Slot& s = slots_[pages[i].index];
        if (s.pins > kGenMax - s.tally) {
            clear_tally(pages, n);
            fail(RT_INTERNAL, "pin: pin count overflow on page " + std::to_string(pages[i].index));
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        Slot& s = slots_[pages[i].index];
        s.pins += s.tally;  // the first mention of a page adds its whole count
        s.tally = 0;        // later mentions add nothing
    }
}

void PagePool::unpin(const std::vector<rt_page_ref>& pages) {
    const uint32_t n = uint32_t(pages.size());
    for (uint32_t i = 0; i < n; ++i) {
        try {
            (void)checked(pages[i]);
        } catch (const Failure& f) {
            clear_tally(pages, i);
            fail(f.status, "unpin " + at(i) + f.what());
        } catch (...) {
            clear_tally(pages, i);
            throw;
        }
        ++slots_[pages[i].index].tally;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const Slot& s = slots_[pages[i].index];
        if (s.pins < s.tally) {
            const uint32_t pins = s.pins, asked = s.tally;
            clear_tally(pages, n);
            fail(RT_INVALID_ARGUMENT, "unpin: page " + std::to_string(pages[i].index) + " has " +
                                          std::to_string(pins) + " pins, unpinning " + std::to_string(asked));
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        Slot& s = slots_[pages[i].index];
        s.pins -= s.tally;
        s.tally = 0;
    }
}

void PagePool::check_unpinned(rt_page_ref page) const {
    if (checked(page).pins > 0) fail(RT_BUSY, page_name("pinned", page));
}

float* PagePool::data(rt_page_ref page) {
    Slot& s = checked(page);
    check_digest(s, page.index, page.generation);
    s.write_open = true;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) fail(RT_UNSUPPORTED, "PagePool::data() float* unavailable on bfloat16 pool");
    return page_floats_ ? (device_pool_.data<float>() + uint64_t(page.index) * page_floats_) : nullptr;
#else
    return s.data.data();
#endif
}
const float* PagePool::data(rt_page_ref page) const {
    const Slot& s = checked(page);
    check_digest(s, page.index, page.generation);
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) fail(RT_UNSUPPORTED, "PagePool::data() float* unavailable on bfloat16 pool");
    return page_floats_ ? (device_pool_.data<float>() + uint64_t(page.index) * page_floats_) : nullptr;
#else
    return s.data.data();
#endif
}

void PagePool::read_floats(rt_page_ref page, float* out, uint64_t floats) const {
    if (out == nullptr && floats != 0) fail(RT_INVALID_ARGUMENT, Diag("PagePool::read_floats: out is NULL").kv("floats", floats));
    if (floats != page_floats_) fail(RT_INVALID_ARGUMENT, Diag("PagePool::read_floats: element count does not match the page size").kv("got", floats).kv("page_floats", page_floats_));
    const Slot& s = checked(page);
    check_digest(s, page.index, page.generation);
    if (floats == 0) return;
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) {
        const uint16_t* src = device_pool_.data<uint16_t>() + uint64_t(page.index) * page_floats_;
        for (uint64_t k = 0; k < floats; ++k) out[k] = bf16_to_f32(src[k]);
        return;
    }
    std::copy_n(device_pool_.data<float>() + uint64_t(page.index) * page_floats_, floats, out);
#else
    std::copy_n(s.data.data(), floats, out);
#endif
}

void PagePool::write_floats(rt_page_ref page, const float* in, uint64_t floats) {
    if (in == nullptr && floats != 0) fail(RT_INVALID_ARGUMENT, Diag("PagePool::write_floats: in is NULL").kv("floats", floats));
    if (floats != page_floats_) fail(RT_INVALID_ARGUMENT, Diag("PagePool::write_floats: element count does not match the page size").kv("got", floats).kv("page_floats", page_floats_));
    Slot& s = checked(page);
    if (floats == 0) {
        record_digest(s, page.index);
        return;
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    if (use_bf16_) {
        uint16_t* dst = device_pool_.data<uint16_t>() + uint64_t(page.index) * page_floats_;
        for (uint64_t k = 0; k < floats; ++k) dst[k] = f32_to_bf16(in[k]);
    } else {
        std::copy_n(in, floats, device_pool_.data<float>() + uint64_t(page.index) * page_floats_);
    }
#else
    std::copy_n(in, floats, s.data.data());
#endif
    record_digest(s, page.index);
}

void PagePool::read_raw(rt_page_ref page, void* out, uint64_t bytes) const {
    const uint64_t esz = use_bf16_ ? 2 : 4;
    if (out == nullptr && bytes != 0) fail(RT_INVALID_ARGUMENT, Diag("PagePool::read_raw: out is NULL").kv("bytes", bytes));
    if (bytes != page_floats_ * esz) fail(RT_INVALID_ARGUMENT, Diag("PagePool::read_raw: byte count does not match the page size").kv("got", bytes).kv("expected", page_floats_ * esz));
    const uint8_t* from = bytes_of(page);
    if (bytes) std::memcpy(out, from, bytes);
}

const uint8_t* PagePool::bytes_of(rt_page_ref page) const {
    const Slot& s = checked(page);
    check_digest(s, page.index, page.generation);
    if (page_floats_ == 0) return nullptr;
#ifdef RT_HAVE_MLX_EXECUTOR
    const uint8_t* base = use_bf16_ ? reinterpret_cast<const uint8_t*>(device_pool_.data<uint16_t>())
                                    : reinterpret_cast<const uint8_t*>(device_pool_.data<float>());
    return base + uint64_t(page.index) * page_floats_ * (use_bf16_ ? 2 : 4);
#else
    return reinterpret_cast<const uint8_t*>(s.data.data());
#endif
}

void PagePool::check_write_raw(const void* in, uint64_t bytes) const {
    const uint64_t esz = use_bf16_ ? 2 : 4;
    if (in == nullptr && bytes != 0) fail(RT_INVALID_ARGUMENT, Diag("PagePool::write_raw: in is NULL").kv("bytes", bytes));
    if (bytes != page_floats_ * esz) fail(RT_INVALID_ARGUMENT, Diag("PagePool::write_raw: byte count does not match the page size").kv("got", bytes).kv("expected", page_floats_ * esz));
}

void PagePool::write_raw(rt_page_ref page, const void* in, uint64_t bytes) {
    check_write_raw(in, bytes);
    Slot& s = checked(page);
    if (bytes == 0) {
        record_digest(s, page.index);
        return;
    }
#ifdef RT_HAVE_MLX_EXECUTOR
    char* base = use_bf16_ ? reinterpret_cast<char*>(device_pool_.data<uint16_t>())
                           : reinterpret_cast<char*>(device_pool_.data<float>());
    std::memcpy(base + uint64_t(page.index) * bytes, in, bytes);
#else
    std::memcpy(s.data.data(), in, bytes);
#endif
    record_digest(s, page.index);
}

uint64_t PagePool::page_floats() const { return page_floats_; }
uint32_t PagePool::page_count() const { return uint32_t(slots_.size()); }

uint32_t PagePool::free_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(),
                                  [](const Slot& s) { return !s.allocated && !s.retired; }));
}
uint32_t PagePool::used_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.allocated; }));
}
uint32_t PagePool::pinned_count() const {
    return uint32_t(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.pins > 0; }));
}
uint32_t PagePool::host_free_count() const {
    return uint32_t(std::count_if(host_.begin(), host_.end(),
                                  [](const HostSlot& h) { return !h.used && !h.retired; }));
}

#ifdef RT_TESTING
void PagePool::debug_set_generation(uint32_t index, uint32_t generation) {
    if (index >= slots_.size() || slots_[index].allocated || slots_[index].retired)
        fail(RT_INVALID_ARGUMENT, "debug_set_generation: slot must exist and be free");
    slots_[index].generation = generation;
}

void PagePool::debug_lose_pins(uint32_t index) {
    if (index >= slots_.size() || !slots_[index].allocated || slots_[index].pins == 0)
        fail(RT_INVALID_ARGUMENT, "debug_lose_pins: slot must exist, be allocated and be pinned");
    slots_[index].pins = 0;
}

void PagePool::debug_set_host_generation(uint32_t slot, uint32_t generation) {
    if (slot >= host_.size() || host_[slot].used || host_[slot].retired)
        fail(RT_INVALID_ARGUMENT, "debug_set_host_generation: slot must exist and be free");
    host_[slot].generation = generation;
}

void PagePool::debug_corrupt_byte(uint32_t index, uint64_t offset) {
    if (index >= slots_.size() || !slots_[index].allocated)
        fail(RT_INVALID_ARGUMENT, "debug_corrupt_byte: page slot must exist and be allocated");
    const uint64_t n = slot_bytes_len();
    if (offset >= n) fail(RT_INVALID_ARGUMENT, "debug_corrupt_byte: no such byte in the slot");
    slot_bytes_mut(index)[offset] ^= 0x01u;
}
#endif

uint64_t PagePool::slot_bytes_len() const { return page_floats_ * (use_bf16_ ? 2u : 4u); }

const uint8_t* PagePool::slot_bytes(uint32_t index) const {
    return const_cast<PagePool*>(this)->slot_bytes_mut(index);
}

uint8_t* PagePool::slot_bytes_mut(uint32_t index) {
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

void PagePool::record_digest(Slot& slot, uint32_t index) {
    slot.digest_recorded = false;
    slot.write_open = false;
    if (!content_check_) return;
    ++digests_computed_;
    slot.tag_write = next_tag_write(slot.tag_write, ContentKind::kPage, index);
    const uint64_t n = slot_bytes_len();
    slot.content_tag = content_tag(*content_key_, ContentKind::kPage, index, slot.tag_write,
                                   n == 0 ? nullptr : slot_bytes(index), static_cast<size_t>(n));
    slot.digest_recorded = true;
}

void PagePool::check_digest(const Slot& slot, uint32_t index, uint32_t generation) const {
    if (!content_check_) return;
    const uint64_t n = slot_bytes_len();
    check_content_tag(*content_key_, slot.write_open, slot.digest_recorded, slot.content_tag, ContentKind::kPage,
                      index, generation, slot.tag_write, n == 0 ? nullptr : slot_bytes(index),
                      static_cast<size_t>(n));
}

void PagePool::set_content_key(std::shared_ptr<const ContentKey> key) {
    if (content_check_) fail(RT_BUSY, "PagePool::set_content_key: content checking is on under the old key");
    content_key_ = std::move(key);
}

void PagePool::set_content_check(bool on) {
    if (on && !content_key_) fail(RT_INVALID_ARGUMENT, "PagePool::set_content_check: no content key was set");
    content_check_ = on;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        Slot& s = slots_[i];
        if (on && s.allocated) {
            record_digest(s, i);
        } else {
            s.digest_recorded = false;
            s.write_open = false;
        }
    }
}

void PagePool::commit_open_digests(const std::vector<rt_page_ref>& pinned) {
    for (const rt_page_ref& p : pinned) {
        Slot& s = slots_[p.index];
        if (s.allocated && s.write_open) record_digest(s, p.index);
    }
}

#ifdef RT_HAVE_MLX_EXECUTOR
void* PagePool::host_row(uint32_t index) {
    if (index >= slots_.size()) fail(RT_INVALID_ARGUMENT, "PagePool::host_row: page index out of range");
    if (page_floats_ == 0) fail(RT_INVALID_ARGUMENT, "PagePool::host_row: zero-sized pages");
    // Resident-buffer check: the pool array must be the evaluated array this owner allocated (not the placeholder
    // left by take_device_array(), not a re-formed or foreign array) before anything writes through data<>().
    if (!device_pool_.is_available() || device_pool_.size() != uint64_t(slots_.size()) * page_floats_)
        fail(RT_INVALID_ARGUMENT, "host_row: device pool array is not the resident evaluated array");
    if (slots_[index].allocated) {
        check_digest(slots_[index], index, slots_[index].generation);
        slots_[index].write_open = true;
    }
    if (use_bf16_) return device_pool_.data<uint16_t>() + uint64_t(index) * page_floats_;
    return device_pool_.data<float>() + uint64_t(index) * page_floats_;
}
#endif

}  // namespace rt
