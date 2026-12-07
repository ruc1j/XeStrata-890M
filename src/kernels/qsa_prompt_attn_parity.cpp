// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the prompt attention on the matrix engines (XMX on Xe,
// tensor cores in Strata's CUDA build; flash_attn.hpp, and qsa_prompt_attn.hpp on an integrated GPU on the HIP backend,
// as prefill.cpp picks them) against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference
// (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it).
// HIP builds (S6): the same checks for the RDNA4 matrix-core kernel (STRATA_HIP_WMMA), skipped (77) off gfx12.
// Unless STRATA_PA_FAST=0 (gfx1150: q and p as one FP16 image each, after Strata-rdna3's S23): check 1 is a bound
// derived for that rounding, per sampled (query, head) against FP64: a logit moves by at most d = 2^-11 * sum_d |q k|
// / 16 (q's FP16 rounding; the K codes are exact), so p by a factor within exp(+-2d), and p's own FP16 rounding adds
// 2^-11; the output then lies within (exp(2d) - 1 + 2^-10) * max |v| of FP64, plus the FP32 kernel's error.  A
// negative control moves one output by 2.5 times its bound and must fail the same check.  Check 2 (against the FP32
// kernel) takes the same bound.
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"   // XeStrata-890M: the HIP integrated GPU's prompt attention
#include "strata/kernels/kv_q4.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "parity_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
namespace par = strata::parity;
template <typename T> T* up(par::Device& dev, const std::vector<T>& h) {
    T* d = dev.alloc<T>(h.size() + 64 / sizeof(T));
    par::copy_in(d, h.data(), h.size());
    return d;
}
float h2f(uint16_t b) { return k::f32_from_f16(b); }
uint16_t f2h(float f) { return k::f16_from_f32(f); }

int run(int fmt, int64_t ctx, int64_t nq, int reps) {   // fmt 1 int8, 0 fp16, 2 q4_0
    par::Device dev;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(dev, k4); pl.v_q4 = up(dev, v4); }
    else if (fmt == 1) { pl.k_q = up(dev, kq); pl.v_q = up(dev, vq); pl.k_scale = up(dev, ks); pl.v_scale = up(dev, vs); }
    else { pl.k_pool = up(dev, kh); pl.v_pool = up(dev, vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(dev, table);
    const int32_t* d_ids = up(dev, ids);
    const int32_t* d_steps = up(dev, steps);
    const float* d_q = up(dev, q);
    const int64_t batch = 32;
    float* d_old = dev.alloc<float>((size_t) (nq * NH * HD));
    float* d_new = dev.alloc<float>((size_t) (nq * NH * HD));
    float* scratch = dev.alloc<float>((size_t) (batch * k::qsa_decode_attn_scratch_floats(cap, s)));
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), par::stream());
    };
    // XeStrata-890M: prefill.cpp's choice (hip_igpu): an integrated GPU on the HIP backend takes qsa_prompt_attn's
    // kernels (gfx1150's single-FP16 form, STRATA_PA_FAST, and the split form), every other device flash_attn_select
    const sycl::device dv = strata::core::Runtime::get().compute().get_device();
    const bool hip_igpu = dv.get_backend() == sycl::backend::ext_oneapi_hip && strata::core::integrated_gpu(dv);
    auto prompt_attn = [&]() {
        return hip_igpu ? k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, par::stream())
                        : k::flash_attn_select(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, par::stream());
    };
    auto new_run = [&]() {
        if (!prompt_attn()) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (or the device has no matrix engines)\n");
            std::exit(2);
        }
    };
    // Q4_0 KV skips only if the device has no matrix engines or XESTRATA_PROMPT_ATTN_Q4=0 (flash_attn_select); on an
    // integrated GPU on the HIP backend qsa_prompt_attn's kernels leave it to the FP32 kernel, so it skips there too
    if (fmt == 2 && !prompt_attn()) {
        std::printf("SKIP q4_0 ctx %lld: the prompt attention leaves Q4_0 KV to the FP32 kernel on this device\n",
                    (long long) ctx);
        return 0;
    }
    old_run();
    new_run();
    par::sync();
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    par::copy_out(o.data(), d_old, o.size());
    par::copy_out(nw.data(), d_new, nw.size());
    {   // a non-finite output fails every comparison below silently (NaN > x is false): count them first (upstream
        // ffec4241, whose gfx12 kernel stored NaN at q4_lite's 8 query heads per KV head and passed)
        long long bad = 0;
        for (float x : nw) bad += !std::isfinite(x);
        for (float x : o) bad += !std::isfinite(x);
        if (bad) {
            std::printf("FAIL ctx %lld, %lld queries: %lld non-finite outputs\n", (long long) ctx, (long long) nq,
                        bad);
            return 1;
        }
    }
    // 1. FP64 reference on a sample of queries
    const char* fast_env = std::getenv("STRATA_PA_FAST");
    const bool fast = !(fast_env != nullptr && fast_env[0] == '0');   // gfx1150's default; the bound holds elsewhere
    double err_old = 0, err_new = 0, ref_scale = 0;
    double worst_use = 0;            // STRATA_PA_FAST: the largest error / bound
    int64_t over = 0, neg_over = 0;  // outputs past their bound; the negative control's
    std::vector<double> bound_at(o.size(), 0.0);
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300, smax = 0, vmax = 0;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0, aa = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                    aa += std::fabs((double) q[(i * NH + h) * HD + d] * kv);
                    const double vv = fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    vmax = std::max(vmax, std::fabs(vv));
                }
                sco[c] = a / 16.0;
                smax = std::max(smax, aa / 16.0);
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            const double dl = std::ldexp(smax, -11);   // a logit's largest move from q's FP16 rounding
            const double fast_bound = (std::expm1(2.0 * dl) + std::ldexp(1.0, -10)) * vmax;
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
                if (fast) {
                    const double b = fast_bound + 4.0 * std::fabs(o[at] - r) + 1e-6 * vmax;
                    bound_at[at] = b;
                    const double e = std::fabs(nw[at] - r);
                    if (e > b) ++over;
                    worst_use = std::max(worst_use, e / b);
                    if (std::fabs(nw[at] + 2.5 * b - r) <= b) ++neg_over;   // the control must land outside
                }
            }
        }
    }
    // 2. new vs old everywhere (STRATA_PA_FAST: at the sampled outputs, within their bound)
    double diff = 0, scale = 0;
    int64_t over2 = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
        if (fast && bound_at[i] > 0 && std::fabs(o[i] - nw[i]) > bound_at[i]) ++over2;
    }
    // 3. speed
    auto timed = [&](auto f) {
        par::sync();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) f();
        par::sync();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const double ms_old = timed(old_run), ms_new = timed(new_run);
    const bool ok1 = fast ? over == 0 && neg_over == 0 : err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale);
    const bool ok2 = fast ? over2 == 0 : diff <= 1e-4 * scale;
    if (fast)
        std::printf("  STRATA_PA_FAST: outputs past the bound %lld (FP32 kernel %lld), worst use of the bound %.1f%%, "
                    "negative control inside the bound %lld\n",
                    (long long) over, (long long) over2, 100.0 * worst_use, (long long) neg_over);
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); %.3f -> %.3f ms per chunk (%.2fx)\n",
                ok1 && ok2 ? "PASS" : "FAIL", fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, ms_old / reps, ms_new / reps, ms_old / ms_new);
    return ok1 && ok2 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::strtoll(argv[1], nullptr, 10) : 32768;
    const int64_t nq = argc > 2 ? std::strtoll(argv[2], nullptr, 10) : 2048;
    const int reps = argc > 3 ? (int) std::strtol(argv[3], nullptr, 10) : 5;
    int fails = 0;
    fails += run(1, ctx, nq, reps);
    fails += run(0, ctx, nq, reps);
    fails += run(2, ctx, nq, reps);   // Q4_0 KV
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
