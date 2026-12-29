// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

template <typename T>
inline int64_t last_turn_boundary(const std::vector<T>& ids, int64_t resume, int64_t turn, int64_t tail_role) {
    if (turn < 0) return -1;
    int64_t found = -1;
    for (int64_t i = int64_t(ids.size()) - 1; i > resume; --i)
        if (ids[std::size_t(i)] == turn) { found = i; break; }
    if (found > 0 && tail_role >= 0)
        for (int64_t i = found - 1; i > resume; --i)
            if (ids[std::size_t(i)] == turn) {
                if (ids[std::size_t(i + 1)] == tail_role) found = i;
                break;
            }
    return found;
}

/// "system" in Qwen's vocabularies (Qwen3.8 and Qwen4), beside the default turn token <|im_start|> 248045.
inline constexpr int64_t kSystemRoleToken = 8678;

/// The end of the prompt's system part, when it holds `minimum` tokens or more, else -1: the first turn boundary, or
/// with `system_role` the end of the LAST of the system turns the prompt opens with.  Qwen4's template writes a system
/// turn of its own (the reasoning effort and the tools) and the client's system prompt as a second one; stopping at the
/// first left the client's out of the checkpoint every new chat resumes from (upstream 0bcab671d, #9729).
template <typename T>
inline int64_t root_turn_boundary(const std::vector<T>& ids, int64_t last, int64_t turn, int64_t minimum,
                                  int64_t system_role = -1) {
    if (turn < 0 || minimum <= 0) return -1;
    const bool walk = system_role >= 0 && last > 1 && ids[0] == turn && ids[1] == system_role;
    for (int64_t i = 1; i < last; ++i) {
        if (ids[std::size_t(i)] != turn) continue;
        if (walk && i + 1 < last && ids[std::size_t(i + 1)] == system_role) continue;
        return i >= minimum ? i : -1;
    }
    return -1;
}

/// The root of a prompt read on from `read_from`.  One read from token 0 (`from0`) stops at root_turn_boundary.  One
/// resumed inside its leading system turns (from the protected head at the tools' end) stops there too when a further
/// system turn follows, or no new chat would ever save the deeper root.
template <typename T>
inline int64_t root_checkpoint_at(const std::vector<T>& ids, int64_t last, int64_t turn, int64_t minimum,
                                  int64_t system_role, int64_t read_from, bool from0) {
    const int64_t root = root_turn_boundary(ids, last, turn, minimum, system_role);
    if (from0 || root < 0) return root;
    return root > read_from && root != root_turn_boundary(ids, last, turn, 1) ? root : -1;
}

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

/// Exact token index right after the final image's pad run, or -1 if absent/invalid.
/// Enables cross-request reuse of all prompt images when a follow-up question changes text after the images.
template <class ImageKey, class Token>
inline int64_t media_end_boundary(const std::vector<ImageKey>& imgs, const std::vector<Token>& ids,
                                  int64_t image_pad, int64_t video_pad = -1) {
    if (imgs.empty()) return -1;
    int64_t end = imgs.back().start;
    if (end < 0 || end >= int64_t(ids.size())) return -1;
    const int64_t start = end;
    while (end < int64_t(ids.size()) &&
           (int64_t(ids[std::size_t(end)]) == image_pad ||
            (video_pad >= 0 && int64_t(ids[std::size_t(end)]) == video_pad))) {
        ++end;
    }
    return end > start ? end : -1;
}

/// Token index immediately before the final image block (`imgs.back().start`) when at least two images are present.
/// Cutting right before the final image excludes it from the checkpoint's image keys without splitting any image's
/// rows, so replacing the final image in a later request safely reuses the entire visual prefix before it.
template <class ImageKey>
inline int64_t media_prefix_boundary(const std::vector<ImageKey>& imgs, int64_t floor, int64_t below) {
    if (imgs.size() < 2) return -1;
    const int64_t at = imgs.back().start;
    return at > floor && at < below ? at : -1;
}

} // namespace strata::program
