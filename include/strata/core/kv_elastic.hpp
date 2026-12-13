// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/vmm.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

inline int64_t kv_elastic_target(int64_t cells, int64_t step) {
    return std::max<int64_t>(step, (cells + step - 1) / step * step);
}

inline int64_t kv_elastic_chunks(uint64_t bytes) {
    const uint64_t g = vmm_granularity();
    return (int64_t) ((bytes + g - 1) / g);
}

inline int64_t kv_elastic_need(const VmmRange& range, int64_t lo, int64_t hi) {
    int64_t n = 0;
    for (int64_t c = lo; c < std::min(hi, range.chunks()); ++c) n += !range.mapped(c);
    return n;
}

// The chunks of [lo, hi) not mapped yet, mapped; their indices are added to `fresh`.  A pool of several arrays maps
// every array's chunks first and zeroes them after (kv_elastic_clear): on an R9700 (gfx1201, ROCm 7.10) zeroing one
// array's new chunks before the next array's were mapped made the first write to the next chunk an amdgpu page fault,
// about one start in two, although the map had succeeded; mapping the whole pool first did not fail (upstream 5173db096).
template<class Take>
bool kv_elastic_map_only(VmmRange& range, int64_t lo, int64_t hi, const Take& take, std::vector<int64_t>& fresh) {
    hi = std::min(hi, range.chunks());
    const size_t had = fresh.size();
    for (int64_t c = lo; c < hi; ++c) if (!range.mapped(c)) fresh.push_back(c);
    return fresh.size() == had || range.map_range(lo, hi, take);
}

// What the new chunks held before (another pool's cells, an expert) is not K/V: zeroed, as a new session is; also
// the ones a failed map left mapped, which a later grow no longer counts as new.
inline bool kv_elastic_clear(VmmRange& range, const std::vector<int64_t>& fresh) {
    const uint64_t g = vmm_granularity();
    for (int64_t c : fresh)
        if (range.mapped(c) && !strata::gpu::memset(range.base() + (uint64_t) c * g, 0, (size_t) g)) return false;
    return true;
}

template<class Give>
int64_t kv_elastic_unmap(VmmRange& range, int64_t lo, int64_t hi, const Give& give) {
    int64_t n = 0;
    for (int64_t c = lo; c < std::min(hi, range.chunks()); ++c)
        if (const VmmChunk h = range.unmap(c)) { give(h); ++n; }
    return n;
}

}  // namespace strata::core
