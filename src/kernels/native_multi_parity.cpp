// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/native_multi_parity.cpp - the multi-token router and the combine, bitwise against their single-token
// contracts (#783 PR-c).
//
//   * native_router_top10_multi against native_router_top10 token by token, for n = 1..19, on plain logits, on
//     logits with exact ties and on logits with NaN (the router maps NaN to -FLT_MAX): ids and weights are compared
//     with memcmp;
//   * native_moe_combine / native_moe_combine_multi (k = 10 and 9, with and without a shared row, an aligned and a
//     misaligned output; upstream's float4 k = 10 kernel measured slower on the B70 and is not here) against a host
//     replay of the documented contract (src/kernels/xe/native_moe.cpp, not CUDA's FMA): every product rounds to
//     F32 and is added in expert order, the shared row once: memcmp;
//   * native_moe_combine_multi_hits against the host's replay of moe_hit_add then that combine, with the parts rows
//     and without them (nullptr): memcmp;
//   * XeStrata-890M: its tail_comp (picks the plan left out, their weights negated) against the same replay plus the
//     left-out share times the bias, and against native_moe_tail_comp in a launch of its own: memcmp; and
//     native_moe_tail_calib's sums against the host's in FP64.
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace P = strata::parity;

template <typename T> T* up(const std::vector<T>& h) {
    T* p = static_cast<T*>(P::alloc_bytes(h.size() * sizeof(T) + 64));
    P::copy_bytes_in(p, h.data(), h.size() * sizeof(T));
    return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    P::copy_bytes_out(h.data(), d, n * sizeof(T));
    return h;
}
template <typename T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           std::memcmp(static_cast<const void*>(a.data()), static_cast<const void*>(b.data()), a.size() * sizeof(T)) == 0;
}

}  // namespace

int main() {
    using namespace strata::kernels;
    std::mt19937 rng(783);  // NOLINT(bugprone-random-generator-seed): reproducible fixtures.
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;
    void* st = P::stream();

    // ---- the multi-token router
    for (int mode = 0; mode < 3; ++mode) {
        const char* names[] = {"random logits", "exact ties", "NaN logits"};
        int mode_bad = 0, cases = 0;
        for (int n = 1; n <= 19; ++n) {
            std::vector<float> lg((size_t) n * 512);
            for (auto& v : lg) v = gauss(rng) * 2.0f;
            if (mode == 1)
                for (float& v : lg) v = (float) (int) (v * 2.0f) * 0.5f;   // coarse: many exact ties
            if (mode == 2)
                for (int t = 0; t < n; ++t) lg[(size_t) t * 512 + (size_t) (rng() % 512)] = std::nanf("");
            float* d_l = up(lg);
            auto* d_i = static_cast<int32_t*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_ir = static_cast<int32_t*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_w = static_cast<float*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_wr = static_cast<float*>(P::alloc_bytes((size_t) n * 10 * 4));
            native_router_top10_multi(d_l, d_i, d_w, n, st);
            for (int t = 0; t < n; ++t) native_router_top10(d_l + (size_t) t * 512, d_ir + (ptrdiff_t) t * 10, d_wr + (ptrdiff_t) t * 10, st);
            P::sync();
            ++cases;
            if (!same(down(d_i, (size_t) n * 10), down(d_ir, (size_t) n * 10)) ||
                !same(down(d_w, (size_t) n * 10), down(d_wr, (size_t) n * 10))) {
                std::printf("    *** native_router_top10_multi n=%d (%s) differs from native_router_top10 ***\n", n, names[mode]);
                ++mode_bad;
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("router multi == single, ") + names[mode]).c_str(),
                    mode_bad ? "*** NO ***" : "bitwise", cases);
        bad += mode_bad;
    }

    // ---- upstream #1357: a model that does not have 512 experts takes the generic router (the native one reads 512
    // floats a row, so mtp.cpp's per-token call is guarded by n_expert == 512 like its siblings): router_top10 on
    // 256-wide rows picks the host reference's ids in order, with its renormalised softmax weights
    {
        const int n = 3, NE = 256, K = 10;
        std::vector<float> lg((size_t) n * NE);
        for (auto& v : lg) v = gauss(rng) * 2.0f;
        float* d_l = up(lg);
        auto* d_i = static_cast<int32_t*>(P::alloc_bytes((size_t) n * K * 4));
        auto* d_w = static_cast<float*>(P::alloc_bytes((size_t) n * K * 4));
        router_top10(d_l, n, NE, K, d_i, d_w, st);
        P::sync();
        const auto gi = down(d_i, (size_t) n * K);
        const auto gw = down(d_w, (size_t) n * K);
        int rbad = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<int> ord(NE);
            for (int i = 0; i < NE; ++i) ord[i] = i;
            const float* row = lg.data() + (size_t) t * NE;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
            double sum = 0;
            for (int j = 0; j < K; ++j) sum += std::exp((double) row[ord[j]] - row[ord[0]]);
            for (int j = 0; j < K; ++j) {
                const double want = std::exp((double) row[ord[j]] - row[ord[0]]) / sum;
                if (gi[(size_t) t * K + j] != ord[j] || std::fabs(gw[(size_t) t * K + j] - want) > 1e-5) ++rbad;
            }
        }
        std::printf("  %-52s %s\n", "router_top10 on 256 experts (non-512 fallback)",
                    rbad ? "*** NO ***" : "matches the host reference");
        bad += rbad;
    }

    // ---- the combine
    struct Cfg { const char* name; int k; bool shared; int out_off; };
    const Cfg cfgs[] = {{"k=10 + shared", 10, true, 0}, {"k=10 + shared, output misaligned", 10, true, 1},
                        {"k=10 without shared", 10, false, 0}, {"k=9 + shared", 9, true, 0}};
    const int N = 2048;
    for (const Cfg& c : cfgs) {
        int cfg_bad = 0, cases = 0;
        for (int n = 1; n <= kVerifyMaxT; ++n) {   // (a window's rows, a wide window's included)
            std::vector<float> parts((size_t) n * c.k * N), w((size_t) n * c.k), sh((size_t) n * N);
            for (auto& v : parts) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            float* d_p = up(parts);
            float* d_w = up(w);
            float* d_s = up(sh);
            auto* d_o = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            float* out = d_o + c.out_off;
            native_moe_combine_multi(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, n, st);
            P::sync();
            const auto got = down(out, (size_t) n * N);
            std::vector<float> want((size_t) n * N);
            for (int t = 0; t < n; ++t)
                for (int col = 0; col < N; ++col) {
                    float s = parts[((size_t) t * c.k) * N + col] * w[(size_t) t * c.k];
                    for (int e = 1; e < c.k; ++e) {
                        const float product = parts[((size_t) t * c.k + e) * N + col] * w[(size_t) t * c.k + e];
                        s = s + product;
                    }
                    if (c.shared) s += sh[(size_t) t * N + col];
                    want[(size_t) t * N + col] = s;
                }
            ++cases;
            if (!same(got, want)) {
                std::printf("    *** native_moe_combine_multi n=%d (%s) differs from the contract's host replay ***\n", n, c.name);
                ++cfg_bad;
            }
            if (n == 1) {   // the single-token call is the same arithmetic
                const std::vector<float> zero((size_t) N + 16, 0.0f);
                P::copy_bytes_in(d_o, zero.data(), zero.size() * 4);
                native_moe_combine(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, st);
                P::sync();
                ++cases;
                if (!same(down(out, (size_t) N), want)) {
                    std::printf("    *** native_moe_combine (%s) differs from the contract's host replay ***\n", c.name);
                    ++cfg_bad;
                }
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("combine ") + c.name).c_str(), cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }

    // ---- the combine with the hit rows folded in (native_moe_combine_multi_hits): against the host's replay of
    // moe_hit_add then the combine, with the parts rows and without them (nullptr: every part zero, none read)
    for (const Cfg& c : cfgs) {
        int cfg_bad = 0, cases = 0;
        for (int n = 1; n <= 8; ++n) {
            const int cap = n * c.k;
            std::vector<float> parts((size_t) cap * N), hits((size_t) cap * N), w((size_t) cap), sh((size_t) n * N);
            for (auto& v : parts) v = gauss(rng);
            for (auto& v : hits) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            // about two entries in three have a hit row; the list also holds entries out of range, which are skipped
            std::vector<int32_t> dst;
            std::vector<uint8_t> is_hit((size_t) cap, 0);
            for (int e = 0; e < cap; ++e)
                if (rng() % 3 != 0) { dst.push_back(e); is_hit[(size_t) e] = 1; }
            std::shuffle(dst.begin(), dst.end(), rng);
            dst.push_back(-1);
            dst.push_back(cap);
            const std::vector<int32_t> count{(int32_t) dst.size()};
            float* d_p = up(parts);
            float* d_h = up(hits);
            float* d_w = up(w);
            float* d_s = up(sh);
            int32_t* d_dst = up(dst);
            int32_t* d_n = up(count);
            auto* d_o = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            float* out = d_o + c.out_off;
            for (int with_parts = 1; with_parts >= 0; --with_parts) {
                native_moe_combine_multi_hits(with_parts ? d_p : nullptr, d_h, d_dst, d_n, d_w, c.shared ? d_s : nullptr,
                                              out, N, c.k, n, st);
                P::sync();
                const auto got = down(out, (size_t) n * N);
                std::vector<float> want((size_t) n * N);
                for (int t = 0; t < n; ++t)
                    for (int col = 0; col < N; ++col) {
                        auto entry = [&](int e) {
                            const size_t o = ((size_t) t * c.k + e) * N + col;
                            const float part = with_parts ? parts[o] : 0.0f;
                            return is_hit[(size_t) t * c.k + e] ? part + hits[o] : part;
                        };
                        float s = entry(0) * w[(size_t) t * c.k];
                        for (int e = 1; e < c.k; ++e) {
                            const float product = entry(e) * w[(size_t) t * c.k + e];
                            s = s + product;
                        }
                        if (c.shared) s += sh[(size_t) t * N + col];
                        want[(size_t) t * N + col] = s;
                    }
                ++cases;
                if (!same(got, want)) {
                    std::printf("    *** native_moe_combine_multi_hits n=%d (%s, %s) differs from the host replay ***\n", n,
                                c.name, with_parts ? "with parts" : "no parts");
                    ++cfg_bad;
                }
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("combine + hits ") + c.name).c_str(),
                    cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }

    // ---- the left-out picks' bias: entries without a hit row have their weight negated (never a token's first)
    for (int by_slot = 0; by_slot < 2; ++by_slot) {
        int cfg_bad = 0, cases = 0;
        const int k = 10;
        for (int n = 1; n <= 8; ++n) {
            const int cap = n * k;
            std::vector<float> hits((size_t) cap * N), w((size_t) cap), sh((size_t) n * N), comp((size_t) N);
            for (auto& v : hits) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000 + 1) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            for (auto& v : comp) v = gauss(rng);
            std::vector<int32_t> dst;
            std::vector<uint8_t> is_hit((size_t) cap, 0);
            for (int e = 0; e < cap; ++e) {
                if (e % k == 0 || rng() % 3 != 0) { dst.push_back(e); is_hit[(size_t) e] = 1; }
                else w[(size_t) e] = -w[(size_t) e];
            }
            const std::vector<int32_t> count{(int32_t) dst.size()};
            float* d_h = up(hits);
            float* d_w = up(w);
            float* d_s = up(sh);
            float* d_c = up(comp);
            int32_t* d_dst = up(dst);
            int32_t* d_n = up(count);
            auto* out = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            auto* out2 = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            native_moe_combine_multi_hits(nullptr, d_h, d_dst, d_n, d_w, d_s, out, N, k, n, st, nullptr, d_c, by_slot != 0);
            native_moe_combine_multi_hits(nullptr, d_h, d_dst, d_n, d_w, d_s, out2, N, k, n, st);
            native_moe_tail_comp(out2, d_w, d_c, by_slot != 0, N, k, n, st);
            P::sync();
            std::vector<float> want((size_t) n * N);
            for (int t = 0; t < n; ++t) {
                float share = 0.0f;
                for (int e = 0; e < k; ++e) {
                    const float we = w[(size_t) t * k + e];
                    if (we < 0.0f) share += by_slot ? 1.0f : -we;
                }
                for (int col = 0; col < N; ++col) {
                    float s = 0.0f;
                    for (int e = 0; e < k; ++e) {
                        const float part = is_hit[(size_t) t * k + e] ? hits[((size_t) t * k + e) * N + col] : 0.0f;
                        const float product = part * w[(size_t) t * k + e];
                        s = e == 0 ? product : s + product;
                    }
                    s += sh[(size_t) t * N + col];
                    const float bias = share * comp[(size_t) col];
                    s = s + bias;
                    want[(size_t) t * N + col] = s;
                }
            }
            ++cases;
            const auto got = down(out, (size_t) n * N), got2 = down(out2, (size_t) n * N);
            if (!same(got, want) || !same(got2, want)) {
                std::printf("    *** the tail's bias, n=%d: %s the host replay ***\n", n,
                            same(got, want) ? "its own launch differs from" : "the combine differs from");
                ++cfg_bad;
            }
        }
        std::printf("  %-52s %s (%d cases)\n", by_slot ? "tail comp, a left-out pick" : "tail comp, a unit of left-out weight",
                    cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }
    {
        const int k = 10, n = 8, kmin = 4, W = N + 2;
        const float tau = 0.5f;
        std::vector<float> hits((size_t) n * k * N), w((size_t) n * k);
        const std::vector<float> none((size_t) 2 * W, 0.0f);
        for (auto& v : hits) v = gauss(rng);
        for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
        float* d_h = up(hits);
        float* d_w = up(w);
        float* d_a = up(none);
        std::vector<double> want((size_t) W, 0.0), mag((size_t) W, 0.0);
        for (int round = 0; round < 3; ++round) {   // the sums go on over the calls
            native_moe_tail_calib(d_h, d_w, N, k, n, kmin, tau, d_a, st);
            for (int t = 0; t < n; ++t)
                for (int j = kmin; j < k; ++j) {
                    const float we = w[(size_t) t * k + j];
                    if (!(we > 0.0f && we <= tau)) continue;
                    for (int c = 0; c < W; ++c) {
                        const float x = c < N ? we * hits[((size_t) t * k + j) * N + c] : c == N ? we : 1.0f;
                        want[(size_t) c] += (double) x;
                        mag[(size_t) c] += std::fabs((double) x);
                    }
                }
        }
        P::sync();
        const auto acc = down(d_a, (size_t) 2 * W);
        int cal_bad = 0;
        for (int c = 0; c < W; ++c)
            if (std::fabs((double) acc[(size_t) c] + (double) acc[(size_t) W + (size_t) c] - want[(size_t) c]) > 1e-9 * mag[(size_t) c])
                ++cal_bad;
        std::printf("  %-52s %s\n", "tail calibration's sums", cal_bad ? "*** NO ***" : "match FP64");
        bad += cal_bad;
    }

    std::printf("\nnative_multi: %d failures\n", bad);
    if (bad) return 1;
    std::printf("native_multi_parity OK\n");
    return 0;
}
