// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::core {

/// Where a prompt that starts like the live conversation leaves it, for a request that goes on from the `resume` tokens of
/// that conversation's checkpoint: -1 with less than 256 tokens to read again, or for a prompt that only ends earlier.
/// `prompt` and `live` are compared as the engine compares them (a picture's cells as its keys).
template<typename Prompt, typename Live>
int64_t live_divergence(const std::vector<Prompt>& prompt, const std::vector<Live>& live, int64_t resume) {
    if (resume <= 0 || (int64_t) live.size() - resume < 256) return -1;
    const int64_t end = (int64_t) std::min(live.size(), prompt.size());
    int64_t same = resume;
    while (same < end && (int64_t) prompt[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
    return same < end ? same : -1;
}

/// Both engines' log line for it, once the state the request starts from is settled: it tells a history the client
/// rewrote (or a reply it sends back with other tokens) from a checkpoint too few.
inline void log_live_divergence(const char* who, size_t prompt, size_t live, int64_t at, int64_t resume) {
    std::fprintf(stderr, "%s: the prompt (%zu tokens) leaves the live conversation (%zu) at token %lld; the state at %lld "
                         "is reused\n", who, prompt, live, (long long) at, (long long) resume);
}

}  // namespace strata::core
