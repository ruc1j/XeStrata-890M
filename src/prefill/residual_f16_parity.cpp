// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/residual_f16_parity.cpp - the prompt path's residual R held as FP16 between the layers
// (XESTRATA_PREFILL_R_F16; GPU, synthetic, no model): the fused hyper-connection writes that read and leave R in
// either form, and gr_upmix reading it, against the FP32 forms of the same kernels, bit for bit.
//
//   - A write from an FP16 R is the FP32 write from the same values widened: the row scales, the BF16 image and the
//     inject product must be the same bits, the residual it leaves the FP32 write's (rounded to FP16 where it leaves
//     FP16, saturated at 65,504).
//   - The form changes in place, a row's halves in the first half of the FP32 row's bytes: checked by the values.
//   - gr_upmix from an FP16 R is gr_upmix from the widened one; without the FP32 output its other images are the same.
//   - Negative control: one half moved by one unit in the last place must change the image.
// Usage: residual_f16_parity [--bench [T]]   (exit 0: all pass; 77: the device or the compiled shape has no FP16 form)
//   --bench: the times of a chunk's write and read (gr_upmix, and the fused up projection over the BF16 image that the
//   other GPUs take) with R in either form, T tokens (4,096), the best of 12 interleaved rounds.
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/kernels.hpp"

#include "../kernels/parity_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace par = strata::parity;
namespace pf = strata::prefill;
using strata::kernels::bf16_from_f32;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::kernels::kResidualBoth16;
using strata::kernels::kResidualIn16;
using strata::kernels::kResidualOut16;

namespace {

constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC,
                  LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int K = strata::core::kCompiledGeometry.n_expert_used;
constexpr float EPS = 1e-6f;

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) ++g_fail;
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::mt19937& rng() {
    static std::mt19937 r(890);   // NOLINT(bugprone-random-generator-seed): the same data each run.
    return r;
}
std::vector<float> normal(size_t n, float scale) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng());
    return v;
}
std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    std::transform(v.begin(), v.end(), h.begin(), [](float x) { return bf16_from_f32(x); });
    return h;
}
uint16_t half_of(float x) { return f16_from_f32(std::clamp(x, -65504.0f, 65504.0f)); }

// R's FP32 rows with FP16 rows in their place
std::vector<float> packed(const std::vector<float>& r) {
    std::vector<float> out(r.size(), 0.0f);
    std::vector<uint16_t> row((size_t) N);
    for (size_t i = 0; i < r.size(); i += (size_t) N) {
        for (size_t d = 0; d < (size_t) N; ++d) row[d] = half_of(r[i + d]);
        std::memcpy(&out[i], row.data(), row.size() * 2);
    }
    return out;
}
std::vector<float> widened(const std::vector<float>& p) {
    std::vector<float> out(p.size());
    std::vector<uint16_t> row((size_t) N);
    for (size_t i = 0; i < p.size(); i += (size_t) N) {
        std::memcpy(row.data(), &p[i], row.size() * 2);
        for (size_t d = 0; d < (size_t) N; ++d) out[i + d] = f32_from_f16(row[d]);
    }
    return out;
}

struct Out {
    std::vector<float> R, rs, inj;
    std::vector<uint16_t> xn;
};
bool same_read(const Out& a, const Out& b) { return same(a.rs, b.rs) && same(a.xn, b.xn) && same(a.inj, b.inj); }

int bench(par::Device& dev, int64_t T) {
    auto zeros = [&](size_t n) { return dev.upload(std::vector<float>(n, 0.25f)); };
    auto halves = [&](size_t n) { return dev.upload(std::vector<uint16_t>(n, bf16_from_f32(0.01f))); };
    float *R = zeros((size_t) (T * D)), *rs = zeros((size_t) (T * HC)), *inj = zeros((size_t) (T * HC));
    float *mixed = zeros((size_t) (T * N)), *wn = zeros((size_t) D);
    float *w = zeros((size_t) (T * K)), *sg = zeros((size_t) T);
    uint16_t *xn = halves((size_t) (T * D)), *wi = halves((size_t) (HC * D)), *wu = halves((size_t) (D * LR));
    uint16_t *lo = halves((size_t) (T * LR)), *b16 = halves((size_t) (T * N)), *h16 = halves((size_t) (T * N));
    uint16_t *bo = halves((size_t) (T * N)), *dm = halves((size_t) (T * K * N)), *sh = halves((size_t) (T * N));
    void* st = par::stream();
    auto write = [&](int residual) {
        pf::gr_write_norm_rs_inj(R, reinterpret_cast<const float*>(bo), inj, HC, wn, wi, EPS, rs, xn, inj, T, st, (int) N,
                                 true, residual);
    };
    auto combine = [&](int residual) {
        pf::moe_combine_bf16_gr_write_norm_rs_inj(dm, nullptr, w, reinterpret_cast<const float*>(sh), sg, K, R, inj, HC,
                                                  wn, wi, EPS, rs, xn, inj, T, st, (int) N, true, residual);
    };
    struct Row {
        const char* name = nullptr;
        std::function<void()> run;
        double best = 0;
    };
    std::vector<Row> rows = {
        {"attention's write, FP32", [&] { write(0); }, 1e9},
        {"attention's write, FP16", [&] { write(kResidualBoth16); }, 1e9},
        {"the experts' write, FP32", [&] { combine(0); }, 1e9},
        {"the experts' write, FP16", [&] { combine(kResidualBoth16); }, 1e9},
        {"gr_upmix, FP32 in, FP32 mixed too",
         [&] { pf::gr_upmix(lo, nullptr, wu, R, rs, wn, mixed, b16, T, st, h16); }, 1e9},
        {"gr_upmix, FP32 in", [&] { pf::gr_upmix(lo, nullptr, wu, R, rs, wn, nullptr, b16, T, st, h16); }, 1e9},
        {"gr_upmix, FP16 in",
         [&] { pf::gr_upmix(lo, nullptr, wu, R, rs, wn, nullptr, b16, T, st, h16, nullptr, true); }, 1e9},
        {"fused_gr_up_mix_bf16, BF16 image in",
         [&] {
             (void) strata::kernels::fused_gr_up_mix_bf16(lo, wu, xn, nullptr, b16, T, st, h16, nullptr, (int) N, (int) LR);
         },
         1e9},
    };
    for (int round = 0; round < 12; ++round)
        for (Row& r : rows) {
            par::sync();
            const auto t0 = std::chrono::steady_clock::now();
            r.run();
            par::sync();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0) r.best = std::min(r.best, ms);
        }
    for (const Row& r : rows) std::printf("  %-40s %7.3f ms, T = %lld\n", r.name, r.best, (long long) T);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    par::Device dev;
    if (!strata::kernels::hc_residual_f16_ok(par::stream())) {
        std::printf("SKIP: no FP16 residual on this device or for this shape\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int64_t T = argc > 2 ? std::strtoll(argv[2], nullptr, 10) : 4096;
        return bench(dev, std::max<int64_t>(T, 16));
    }
    const float* d_wn = dev.upload(normal((size_t) D, 1.0f));
    const uint16_t* d_wi = dev.upload(to_bf16(normal((size_t) (HC * D), 0.05f)));
    const uint16_t* d_wu = dev.upload(to_bf16(normal((size_t) (D * LR), 0.06f)));

    for (const int64_t T : {300, 37, 16}) {
        std::printf("case: T = %lld\n", (long long) T);
        std::vector<float> R0 = normal((size_t) (T * D), 30.0f);
        R0[5] = 80000.0f;                          // past FP16's largest value
        R0[(size_t) (T * D - 1)] = -90000.0f;
        const std::vector<float> R16 = packed(R0), R32 = widened(R16);
        const std::vector<float> bo = normal((size_t) (T * N), 1.0f), inj0 = normal((size_t) (T * HC), 1.0f);
        const float* d_bo = dev.upload(bo);
        const uint16_t* d_bo16 = dev.upload(to_bf16(bo));
        const std::vector<float> dm = normal((size_t) (T * K * N), 1.0f), sh = normal((size_t) (T * N), 1.0f);
        const float *d_dm = dev.upload(dm), *d_sh = dev.upload(sh);
        const uint16_t *d_dm16 = dev.upload(to_bf16(dm)), *d_sh16 = dev.upload(to_bf16(sh));
        const float *d_w = dev.upload(normal((size_t) (T * K), 0.2f)), *d_sg = dev.upload(normal((size_t) T, 1.0f));

        // mode: 1 bo FP32, 5 bo BF16, 2 .. 4 the MoE combine's (Dm / shared FP32 / FP32, BF16 / FP32, BF16 / BF16)
        auto run = [&](int mode, const std::vector<float>& r, int residual) {
            Out o;
            float *d_R = dev.upload(r), *d_rs = dev.alloc<float>((size_t) (T * HC)), *d_inj = dev.upload(inj0);
            uint16_t* d_xn = dev.alloc<uint16_t>((size_t) (T * D));
            if (mode == 1 || mode == 5)
                pf::gr_write_norm_rs_inj(d_R, mode == 5 ? reinterpret_cast<const float*>(d_bo16) : d_bo, d_inj, HC, d_wn,
                                         d_wi, EPS, d_rs, d_xn, d_inj, T, par::stream(), (int) N, mode == 5, residual);
            else if (mode == 2)
                pf::moe_combine_gr_write_norm_rs_inj(d_dm, nullptr, d_w, d_sh, d_sg, K, d_R, d_inj, HC, d_wn, d_wi, EPS,
                                                     d_rs, d_xn, d_inj, T, par::stream(), (int) N, residual);
            else
                pf::moe_combine_bf16_gr_write_norm_rs_inj(
                    d_dm16, nullptr, d_w, mode == 4 ? reinterpret_cast<const float*>(d_sh16) : d_sh, d_sg, K, d_R, d_inj,
                    HC, d_wn, d_wi, EPS, d_rs, d_xn, d_inj, T, par::stream(), (int) N, mode == 4, residual);
            par::sync();
            o.R.resize((size_t) (T * D));
            o.rs.resize((size_t) (T * HC));
            o.inj.resize((size_t) (T * HC));
            o.xn.resize((size_t) (T * D));
            par::copy_out(o.R.data(), d_R, o.R.size());
            par::copy_out(o.rs.data(), d_rs, o.rs.size());
            par::copy_out(o.inj.data(), d_inj, o.inj.size());
            par::copy_out(o.xn.data(), d_xn, o.xn.size());
            return o;
        };
        for (const int mode : {1, 5, 2, 3, 4}) {
            char what[128];
            const Out from32 = run(mode, R0, 0), from16 = run(mode, R32, 0);   // the references
            const Out both = run(mode, R16, kResidualBoth16);
            std::snprintf(what, sizeof what, "write, form %d: FP16 in, FP16 out", mode);
            check(same_read(both, from16) && same(widened(both.R), widened(packed(from16.R))), what);
            if (mode != 1 && mode != 5) continue;
            const Out out16 = run(mode, R0, kResidualOut16);
            std::snprintf(what, sizeof what, "write, form %d: FP32 in, FP16 out", mode);
            check(same_read(out16, from32) && same(widened(out16.R), widened(packed(from32.R))), what);
            const Out in16 = run(mode, R16, kResidualIn16);
            std::snprintf(what, sizeof what, "write, form %d: FP16 in, FP32 out", mode);
            check(same_read(in16, from16) && same(in16.R, from16.R), what);
        }

        if (!pf::gr_upmix_on(par::stream())) {
            std::printf("  gr_upmix does not run on this device: not compared\n");
            continue;
        }
        const uint16_t* d_lo = dev.upload(to_bf16(normal((size_t) (T * LR), 0.7f)));
        const float* d_rs = dev.upload(normal((size_t) (T * HC), 0.1f));
        struct Mixed {
            std::vector<float> f;
            std::vector<uint16_t> b, h;
        };
        auto upmix = [&](const std::vector<float>& r, bool r_f16, bool fp32) {
            Mixed o;
            const float* d_R = dev.upload(r);
            float* d_m = fp32 ? dev.alloc<float>((size_t) (T * N)) : nullptr;
            uint16_t *d_b = dev.alloc<uint16_t>((size_t) (T * N)), *d_h = dev.alloc<uint16_t>((size_t) (T * N));
            pf::gr_upmix(d_lo, nullptr, d_wu, d_R, d_rs, d_wn, d_m, d_b, T, par::stream(), d_h, nullptr, r_f16);
            par::sync();
            o.f.resize(fp32 ? (size_t) (T * N) : 0);
            o.b.resize((size_t) (T * N));
            o.h.resize((size_t) (T * N));
            if (fp32) par::copy_out(o.f.data(), d_m, o.f.size());
            par::copy_out(o.b.data(), d_b, o.b.size());
            par::copy_out(o.h.data(), d_h, o.h.size());
            return o;
        };
        const Mixed ref = upmix(R32, false, true), h = upmix(R16, true, true), bare = upmix(R16, true, false);
        check(same(ref.f, h.f) && same(ref.b, h.b) && same(ref.h, h.h), "gr_upmix: FP16 in, all three images");
        check(same(ref.b, bare.b) && same(ref.h, bare.h), "gr_upmix: FP16 in, without the FP32 output");
        std::vector<float> moved = R32;
        moved[7] = f32_from_f16((uint16_t) (half_of(moved[7]) + 1));
        check(!same(ref.f, upmix(packed(moved), true, true).f), "negative control: one half moved by one unit is seen");
    }
    std::printf(g_fail == 0 ? "residual_f16_parity: all cases PASS\n" : "residual_f16_parity: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
