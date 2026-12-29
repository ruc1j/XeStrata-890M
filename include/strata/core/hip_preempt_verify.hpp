// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// The expert cache's fill checked when the driver paused the GPU while it ran (upstream cf97fd02a, rocm-systems#16406).
//
// On Linux with ROCm, a copy to the GPU that runs while KFD evicts the process's queues can lose a part without an
// error, says upstream; the expert's slot then stays wrong until the restart.  The process's evicted_ms counter
// (kfd_settle.hpp) is read before and after the fill, and only when it moved are the filled slots read back, compared
// and copied again.  On the Radeon 890M the counter moves during most starts; no wrong slot was seen on one yet.
//
// XESTRATA_HIP_PREEMPT_VERIFY: unset or "auto": as above; "0": off; "force": the slots are read back at every start.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "strata/core/kfd_settle.hpp"
#include "strata/platform/env.hpp"

namespace strata::core::hip_preempt {

enum class Mode : uint8_t {
    Off = 0,
    OnPreempt = 1,
    Force = 2,
};

inline Mode parse_mode(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return Mode::OnPreempt;
    if (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "no") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(env, "force") == 0 || std::strcmp(env, "FORCE") == 0) {
        return Mode::Force;
    }
    return Mode::OnPreempt;
}

/// The mode for this process: Off without the HIP backend (`hip`: core::hip_backend(), the caller's) or off Linux.
inline Mode configured_mode(bool hip) {
#if defined(__linux__)
    return hip ? parse_mode(strata::env_get("HIP_PREEMPT_VERIFY")) : Mode::Off;
#else
    (void) hip;
    return Mode::Off;
#endif
}

inline bool should_verify(const kfd_settle::Reading& before, const kfd_settle::Reading& after, Mode mode) noexcept {
    if (mode == Mode::Off) return false;
    if (mode == Mode::Force) return true;
    return before.kind == kfd_settle::Reading::Ok &&
           after.kind == kfd_settle::Reading::Ok &&
           after.ms > before.ms;
}

inline int64_t evicted_delta_ms(const kfd_settle::Reading& before, const kfd_settle::Reading& after) noexcept {
    if (before.kind == kfd_settle::Reading::Ok && after.kind == kfd_settle::Reading::Ok && after.ms > before.ms) {
        return after.ms - before.ms;
    }
    return 0;
}

struct RepairStats {
    int64_t checked = 0;
    int64_t corrupted = 0;
    int64_t repaired = 0;
    int64_t failed = 0;
};

/// Verify each item in `[begin, end)`. For each item where `verify_fn(item, err)` returns false, invoke
/// `recopy_fn(item, err)` and re-check with `verify_fn(item, err)` up to `max_retries` times.
template <class Iter, class VerifyFn, class RecopyFn>
RepairStats verify_and_repair(Iter begin, Iter end, VerifyFn&& verify_fn, RecopyFn&& recopy_fn,
                              int max_retries = 2) {
    RepairStats st;
    std::string err;
    for (auto it = begin; it != end; ++it) {
        ++st.checked;
        err.clear();
        if (verify_fn(*it, err)) continue;
        ++st.corrupted;
        bool fixed = false;
        for (int attempt = 0; attempt < max_retries; ++attempt) {
            err.clear();
            if (!recopy_fn(*it, err)) continue;
            err.clear();
            if (verify_fn(*it, err)) {
                fixed = true;
                break;
            }
        }
        if (fixed) ++st.repaired;
        else ++st.failed;
    }
    return st;
}

inline kfd_settle::Reading sample_counter(Mode mode) {
#if defined(__linux__)
    if (mode == Mode::Off) return {};
    return kfd_settle::read_own_evicted_ms(kfd_settle::own_proc_dir());
#else
    (void) mode;
    return {};
#endif
}

}  // namespace strata::core::hip_preempt
