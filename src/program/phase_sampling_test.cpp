// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// phase_sampling_test - the penalty window a request stages against the one its sampler asks for: whenever
// resolve_phase_sampling leaves penalty_last_n > 0, max_phase_penalty_last_n must have staged a history.
#include "strata/program/phase_sampling.hpp"

#include <cstdio>

int main() {
    using namespace strata::program;
    using strata::kernels::SamplerParams;
    int checks = 0, bad = 0;
    auto check = [&](bool ok, const char* what) {
        ++checks;
        if (!ok) {
            ++bad;
            std::printf("FAIL %s\n", what);
        }
    };
    const PhaseSampling none;
    PhaseSampling think;
    think.think_penalty_present = 0.5f;
    think.phase_think_ids = {5};

    SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    greedy.penalty_last_n = 128;
    check(max_phase_penalty_last_n(greedy, none) == 0, "greedy, no penalty: nothing to stage");
    check(resolve_phase_sampling(greedy, none, SamplingPhase::Answer, false, 0).penalty_last_n == 0,
          "greedy, no penalty: the window is dropped");
    greedy.penalty_repeat = 1.15f;   // what the loop guard sends after a loop
    check(max_phase_penalty_last_n(greedy, none) == 128, "greedy with a penalty: its history is staged");
    check(resolve_phase_sampling(greedy, none, SamplingPhase::Answer, false, 128).penalty_last_n == 128,
          "greedy with a penalty: the window stays");

    // every combination: a window left on always has a history behind it
    for (int g = 0; g < 2; ++g)
        for (int pen = 0; pen < 4; ++pen)
            for (int last_n : {0, 64, 128})
                for (const PhaseSampling* ps : {&none, static_cast<const PhaseSampling*>(&think)})
                    for (SamplingPhase ph : {SamplingPhase::Answer, SamplingPhase::Think, SamplingPhase::Tool})
                        for (bool gram : {false, true}) {
                            SamplerParams sp;
                            sp.greedy = g == 1;
                            sp.temperature = g == 1 ? 0.0f : 0.7f;
                            sp.penalty_last_n = last_n;
                            if (pen == 1) sp.penalty_repeat = 1.1f;
                            if (pen == 2) sp.penalty_freq = 0.2f;
                            if (pen == 3) sp.penalty_present = 0.3f;
                            const int staged = max_phase_penalty_last_n(sp, *ps);
                            const SamplerParams r = resolve_phase_sampling(sp, *ps, ph, gram, staged);
                            check(r.penalty_last_n <= 0 || staged > 0, "a penalty window with no history staged");
                            if (pen != 0 && last_n > 0 && !ps->active())
                                check(r.penalty_last_n == last_n, "the request's own penalty is kept");
                        }
    std::printf("phase_sampling_test %s (%d checks)\n", bad ? "FAILED" : "OK", checks);
    return bad ? 1 : 0;
}
