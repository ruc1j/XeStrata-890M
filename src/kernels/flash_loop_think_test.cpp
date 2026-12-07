// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// The Looped adapter's <think> gate (upstream 0703867d1's loop_adapter_test cases for it): which tokens of a prompt
// or a window LoopCD-Hidden applies to, and the state carried from one window to the next.  Header-only, CPU, no model.
#include "strata/kernels/flash_loop_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fl = strata::kernels::flash_loop;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr int32_t kStart = 248068, kEnd = 248069;   // <think>, </think> (Qwen3.8-Flash-Next)
}  // namespace

int main() {
    // <think> turns the state on, itself included; </think> turns it off, itself excluded
    check(fl::think_step(false, kStart, kStart, kEnd), "think_step: <think> on");
    check(!fl::think_step(true, kEnd, kStart, kEnd), "think_step: </think> off");
    check(fl::think_step(true, 7, kStart, kEnd) && !fl::think_step(false, 7, kStart, kEnd), "think_step: others keep");

    const std::vector<int64_t> ids = {1, 2, kStart, 3, 4, kEnd, 5, kStart, 6};
    check(!fl::think_state_after(ids.data(), 2, kStart, kEnd), "state: before <think>");
    check(fl::think_state_after(ids.data(), 3, kStart, kEnd), "state: at <think>");
    check(fl::think_state_after(ids.data(), 5, kStart, kEnd), "state: inside");
    check(!fl::think_state_after(ids.data(), 6, kStart, kEnd), "state: at </think>");
    check(fl::think_state_after(ids.data(), (int64_t) ids.size(), kStart, kEnd), "state: a second span left open");
    check(fl::think_state_after(ids.data(), 0, kStart, kEnd, true), "state: no tokens keeps the start");
    check(fl::think_state_after(ids.data(), 2, -1, kEnd, true), "state: no ids keeps the start");
    check(fl::think_state_after(ids.data(), 2, kStart, kStart, true), "state: equal ids keep the start");

    // without the gate every token takes the weight
    std::vector<float> om(ids.size(), -1.0f);
    bool s = fl::cd_fill_omega(ids.data(), (int64_t) ids.size(), 0.5f, false, kStart, kEnd, false, om.data());
    check(!s, "fill: ungated keeps the state");
    for (float v : om) check(v == 0.5f, "fill: ungated weight");
    // with it, only the tokens inside a span (the opening tag in, the closing one out)
    s = fl::cd_fill_omega(ids.data(), (int64_t) ids.size(), 0.5f, true, kStart, kEnd, false, om.data());
    const float want[] = {0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.5f, 0.5f};
    for (size_t i = 0; i < ids.size(); ++i) check(om[i] == want[i], "fill: gated weight");
    check(s, "fill: ends inside the open span");

    // windows: the state after one is the next one's start, whatever the cut (int32 tokens, as the verifier's)
    const std::vector<int32_t> w = {1, 2, kStart, 3, 4, kEnd, 5, kStart, 6};
    for (size_t cut = 0; cut <= w.size(); ++cut) {
        std::vector<float> a(w.size(), -1.0f);
        const bool mid = fl::cd_fill_omega(w.data(), (int64_t) cut, 0.5f, true, kStart, kEnd, false, a.data());
        check(mid == fl::think_state_after(w.data(), (int64_t) cut, kStart, kEnd), "windows: the state at the cut");
        const bool end = fl::cd_fill_omega(w.data() + cut, (int64_t) (w.size() - cut), 0.5f, true, kStart, kEnd, mid,
                                           a.data() + cut);
        for (size_t i = 0; i < w.size(); ++i) check(a[i] == want[i], "windows: the same weights as in one piece");
        check(end, "windows: the same end state");
    }
    // a request that starts inside a span (the prompt ended in <think>)
    std::vector<float> b(3, -1.0f);
    const int32_t tail[] = {9, kEnd, 9};
    check(!fl::cd_fill_omega(tail, 3, 0.25f, true, kStart, kEnd, true, b.data()), "tail: closed");
    check(b[0] == 0.25f && b[1] == 0.0f && b[2] == 0.0f, "tail: weights");

    // no adapter loaded: the stock schedule either way, and every step feeds a tap
    const auto plain = fl::schedule(48, 6, 0, 48), bypass = fl::schedule(48, 6, 0, 48, true);
    check(plain.size() == 48 && bypass.size() == 48, "schedule: 48 steps");
    for (size_t i = 0; i < 48; ++i)
        check(plain[i].layer == (int64_t) i && bypass[i].layer == (int64_t) i && bypass[i].pass == 0 &&
                  plain[i].gdn_slot == bypass[i].gdn_slot && plain[i].qsa_slot == bypass[i].qsa_slot,
              "schedule: the stock order");
    check(fl::tap_pass(bypass[20], fl::adapter(), true), "tap: every step in the stock order");

    std::printf("flash_loop_think_test: %d checks passed\n", checks);
    return 0;
}
