// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/gemm_bench.cpp - the prompt path's dense products' time on this GPU (XeStrata-890M): xmx_gemm (the
// matrix-engine kernel the GPU takes: XMX, mma_gemm's joint_matrix or WMMA, or DP4a) over Qwen3.8's projection
// shapes for a chunk of T rows, FP16 and BF16.  Random values from a fixed seed; `--check` compares every product
// against a host reference on a few rows, those at the 64- and 128-row tiles' edges among them (a layout change must
// keep the sums), and checks that nothing past the last row or column was written.  `--acc` adds the products to Y,
// `--ldy-pad P` gives Y a row stride of N + P (P a multiple of 16), `--f16` leaves BF16 out, `--reps R` times R runs,
// `--chain` those runs one after another with one wait at the end (a wait after each adds some 250 us on the 890M).
//     gemm_bench [--rows T] [--check] [--acc] [--ldy-pad P] [--f16] [--reps R] [--chain] [--shape N,K]...
//     (default T 2048 and the model's shapes)
#include "strata/core/gpu.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
uint16_t f16_bits(float f) {   // normal range only: a value below FP16's smallest normal is made zero
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000, m = (u >> 13) & 0x3ff;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return (uint16_t) s;
    return (uint16_t) (s | ((uint32_t) e << 10) | m);
}
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}
float f16_val(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u = e == 0 ? s : s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float bf16_val(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template<class T> T* up(const std::vector<T>& v) {
    T* d = nullptr;
    strata::gpu::alloc_device(&d, v.size() * sizeof(T));
    strata::gpu::copy(d, v.data(), v.size() * sizeof(T));
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    int64_t T = 2048, pad = 0;
    bool check = false, acc = false, f16_only = false, chain = false;
    int reps = 5;
    std::vector<std::pair<int64_t, int64_t>> shapes;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) T = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--check")) check = true;
        else if (!std::strcmp(argv[i], "--acc")) acc = true;
        else if (!std::strcmp(argv[i], "--f16")) f16_only = true;
        else if (!std::strcmp(argv[i], "--chain")) chain = true;
        else if (!std::strcmp(argv[i], "--ldy-pad") && i + 1 < argc) pad = std::strtoll(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc)
            reps = (int) std::max(1L, std::strtol(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--shape") && i + 1 < argc) {
            const std::string s = argv[++i];
            const auto c = s.find(',');
            if (c != std::string::npos) shapes.emplace_back(std::atoll(s.c_str()), std::atoll(s.c_str() + c + 1));
        }
    }
    if (shapes.empty())
        shapes = {{10240, 2560}, {6144, 2560}, {2560, 6144}, {12288, 2560}, {512, 2560}, {2560, 2560}, {640, 2560},
                  {2560, 640}, {320, 10240}, {10240, 320}, {128, 2560}, {48, 2560}};
    std::printf("gemm_bench: T %lld, xmx_gemm path FP16 %s, BF16 %s\n", (long long) T,
                strata::kernels::gemm_path(strata::kernels::XmxType::f16), strata::kernels::gemm_path(strata::kernels::XmxType::bf16));
    strata::gpu::Stream stream = nullptr;   // --chain: a queue of its own, on which a product is launched and not waited for
    if (chain) stream = strata::gpu::stream_create();
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (int bf = 0; bf < (f16_only ? 1 : 2); ++bf) {
        const auto t = bf ? strata::kernels::XmxType::bf16 : strata::kernels::XmxType::f16;
        for (const auto& [N, K] : shapes) {
            std::vector<uint16_t> X((size_t) T * K), W((size_t) N * K);
            for (auto& v : X) v = bf ? bf16_bits(uni(rng)) : f16_bits(uni(rng));
            for (auto& v : W) v = bf ? bf16_bits(uni(rng) * 0.1f) : f16_bits(uni(rng) * 0.1f);
            uint16_t* dX = up(X);
            uint16_t* dW = up(W);
            // Y: T rows of ldy and `extra` rows past them, the values past the last row and column a sentinel
            const int64_t ldy = N + pad, extra = check ? 128 : 0;
            const size_t ny = (size_t) (T + extra) * ldy;
            float* dY = nullptr;
            strata::gpu::alloc_device(&dY, ny * 4);
            const bool ok = strata::kernels::xmx_gemm_ok(dX, dW, dY, N, K, ldy);
            auto launch = [&] {
                if (ok) strata::kernels::xmx_gemm(t, dX, dW, dY, T, N, K, ldy, stream, acc);
                else strata::kernels::gemm_rows(t, dX, dW, dY, T, N, K, ldy, stream, acc);
            };
            auto run = [&] {
                launch();
                strata::gpu::stream_sync(stream);
            };
            run();
            run();
            const auto t0 = std::chrono::steady_clock::now();
            if (chain) {
                for (int r = 0; r < reps; ++r) launch();
                strata::gpu::stream_sync(stream);
            } else {
                for (int r = 0; r < reps; ++r) run();
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            const double tflops = 2.0 * (double) T * (double) N * (double) K / us / 1e6;
            std::string verdict;
            if (check) {
                // one run from a known Y: the sums (plus Y's values with --acc) on the checked rows and columns, the
                // sentinel everywhere past the last row and column
                constexpr float kSentinel = -12345.0f;
                const auto base = [](int64_t r, int64_t n) { return (float) ((r * 7 + n) % 13) * 0.25f - 1.5f; };
                std::vector<float> Y(ny, kSentinel);
                for (int64_t r = 0; r < T; ++r)
                    for (int64_t n = 0; n < N; ++n) Y[(size_t) r * ldy + n] = base(r, n);
                strata::gpu::copy(dY, Y.data(), ny * 4);
                run();
                strata::gpu::copy(Y.data(), dY, ny * 4);
                std::vector<int64_t> rows = {0, 1, 63, 64, 127, 128, T / 2, (T - 1) / 128 * 128,
                                             (T - 1) / 64 * 64, T - 2, T - 1};
                std::vector<int64_t> cols = {15, 16, 255, 256, N - 16, N - 1};
                for (int64_t n = 0; n < N; n += std::max<int64_t>(1, N / 64)) cols.push_back(n);
                double worst = 0;
                for (int64_t r : rows) {
                    if (r < 0 || r >= T) continue;
                    for (int64_t n : cols) {
                        if (n < 0 || n >= N) continue;
                        double ref = acc ? (double) base(r, n) : 0.0;
                        for (int64_t k = 0; k < K; ++k)
                            ref += (double) (bf ? bf16_val(X[(size_t) r * K + k]) : f16_val(X[(size_t) r * K + k])) *
                                   (double) (bf ? bf16_val(W[(size_t) n * K + k]) : f16_val(W[(size_t) n * K + k]));
                        const double got = Y[(size_t) r * ldy + n];
                        worst = std::max(worst, std::fabs(ref - got) / (1.0 + std::fabs(ref)));
                    }
                }
                int64_t stray = 0;   // values written past the last row or column
                for (int64_t r = 0; r < T + extra; ++r)
                    for (int64_t n = r < T ? N : 0; n < ldy; ++n) stray += Y[(size_t) r * ldy + n] != kSentinel;
                verdict = worst < 2e-3 && stray == 0 ? " ok" : " WRONG";
                char b[64];
                std::snprintf(b, sizeof b, " (rel err %.1e, %lld stray)", worst, (long long) stray);
                verdict += b;
            }
            std::printf("  %s N %5lld K %5lld: %9.1f us  %6.2f TFLOP/s%s%s\n", bf ? "BF16" : "FP16", (long long) N,
                        (long long) K, us, tflops, ok ? "" : " [gemm_rows]", verdict.c_str());
            strata::gpu::free(dX);
            strata::gpu::free(dW);
            strata::gpu::free(dY);
        }
    }
    return 0;
}
