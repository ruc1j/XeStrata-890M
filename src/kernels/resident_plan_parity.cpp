// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/resident_plan_parity.cpp - the verify window's device-built expert plan (#783 PR-e: the groups numbered
// by a scan) against a host replay of its contract: distinct experts in routing order, each with its entries
// ascending, `ptr[g]` = the expert's slot, counts / start / dst / tok / start2 in the host pool's layout.
//
// n = 1..160 entries (a window of up to kVerifyMaxT tokens x 10 experts: up to 128 the narrow window's work-group, past
// it a wide window's), ids drawn from pools of 3..512 experts so
// duplicates run from "every entry the same expert" to "all distinct", with and without a slot table (`slot_off`),
// and the skip word (ring when the plan was built; 0 and the plan untouched when an expert was not resident).
// Every word of the plan the host pool would read is compared with memcmp. GPU, synthetic, no model.
//
// XeStrata-890M: resident_plan_top10 (the router's top k and the plan in one launch) against the two launches it
// replaces, router_top10 and resident_plan: the ids, the weights, the whole plan and the skip word, for windows of 1..8
// tokens of 512 and of 256 experts, top 10 and top 8, the tokens' logits near each other (shared experts) or apart.
// The same launch with the experts' q8_1 image as more work-groups: quantize_q8_1 (Q81Rule::Canon)'s bytes, for rows
// of 2560 values with a zero row and with a row that has infinities and a NaN among them.
//
// XeStrata-890M: the tail skip (ResidentTail) in both forms against a host replay of its rule over the router's ids and
// weights, for windows of 1..kVerifyMaxT tokens: the plan's words, the weights (bitwise; the rescaled ones within 1e-6,
// the device's division need not round as the host's), the left-out picks' negated weights and the counters.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "parity_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace k = strata::kernels;
namespace P = strata::parity;

namespace {
template <typename T> T* dalloc(size_t n) { return static_cast<T*>(P::alloc_bytes(n * sizeof(T) + 64)); }
}  // namespace

int main() {
    const int K = 10, NE = 512;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    std::mt19937 rng(783);  // NOLINT(bugprone-random-generator-seed): reproducible fixtures.
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced
    void* st = P::stream();

    auto* d_ids = dalloc<int32_t>((size_t) capx);
    auto* d_res = dalloc<int32_t>(NE);
    auto* d_off = dalloc<unsigned long long>(1024);
    auto* d_plan = dalloc<int32_t>(plan_words);
    auto* d_skip = dalloc<uint32_t>(1);

    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;      // distinct slots, not the identity
    std::vector<unsigned long long> off(1024);
    for (int s = 0; s < 1024; ++s) off[s] = (unsigned long long) s * 4096 + (unsigned long long) (s % 7) * 64;
    P::copy_bytes_in(d_res, res.data(), (size_t) NE * 4);
    P::copy_bytes_in(d_off, off.data(), off.size() * 8);
    const std::vector<int32_t> fill(plan_words, (int32_t) 0xABABABABu);
    const uint32_t zero = 0;

    int cases = 0, bad = 0;
    for (int n = 1; n <= (int) capx; ++n) {
        for (int variant = 0; variant < 4; ++variant) {
            const int pool = variant == 0 ? 3 : (variant == 1 ? 12 : (variant == 2 ? 40 : 512));
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
            const bool use_off = (n + variant) % 2 == 1;
            P::copy_bytes_in(d_ids, ids.data(), (size_t) n * 4);

            // host replay
            std::vector<int32_t> counts = {0, n, 0}, start, dst(n), tok(n);
            std::vector<unsigned long long> ptr;
            std::vector<int> first_seen;     // group -> expert
            for (int i = 0; i < n; ++i) {
                bool seen = false;
                for (int e : first_seen) seen = seen || e == ids[i];
                if (!seen) first_seen.push_back(ids[i]);
            }
            const int groups = (int) first_seen.size();
            counts[0] = groups;
            start.assign(groups + 1, 0);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                              (use_off ? off[res[first_seen[g]]] : (unsigned long long) res[first_seen[g]] * (unsigned long long) blob));
                for (int i = 0; i < n; ++i)
                    if (ids[i] == first_seen[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = n;

            P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
            P::copy_bytes_in(d_skip, &zero, 4);
            k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, d_skip,
                             7u, st);
            P::sync();
            std::vector<int32_t> plan(plan_words);
            P::copy_bytes_out(plan.data(), d_plan, plan_words * 4);
            uint32_t skip = 0;
            P::copy_bytes_out(&skip, d_skip, 4);
            bool ok = skip == 7u;
            ok = ok && std::memcmp(plan.data(), counts.data(), counts.size() * 4) == 0;
            ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
            const int32_t* pdst = plan.data() + 4 + capx + 1;
            ok = ok && std::memcmp(pdst, dst.data(), (size_t) n * 4) == 0;
            ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) n * 4) == 0;
            ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
            ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n;
            ++cases;
            if (!ok) {
                std::printf("    *** n=%d pool=%d %s: the plan differs from the host replay ***\n", n, pool,
                            use_off ? "slot_off" : "blob");
                ++bad;
            }
        }
    }

    // a routed expert that is not resident: the kernel leaves the plan alone and zeroes *skip
    {
        std::vector<int32_t> res2 = res;
        res2[5] = -1;
        P::copy_bytes_in(d_res, res2.data(), (size_t) NE * 4);
        const int32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        P::copy_bytes_in(d_ids, ids, sizeof ids);
        P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
        const uint32_t seven = 7;
        P::copy_bytes_in(d_skip, &seven, 4);
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 7u, st);
        P::sync();
        std::vector<int32_t> plan(plan_words);
        P::copy_bytes_out(plan.data(), d_plan, plan_words * 4);
        uint32_t skip = 99;
        P::copy_bytes_out(&skip, d_skip, 4);
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched) {
            std::printf("    *** a non-resident expert: skip=%u untouched=%d (want 0 / 1) ***\n", skip, (int) untouched);
            ++bad;
        }
    }

    // the top-10 and the plan in one launch: the two launches' bits
    P::copy_bytes_in(d_res, res.data(), (size_t) NE * 4);
    {
        auto* d_logits = dalloc<float>((size_t) 8 * NE);
        auto* d_w = dalloc<float>(128);
        const int QN = 2560;                                  // the q8_1 image's row (n_embd)
        const size_t q_bytes = (size_t) 8 * (QN / 32) * 36;   // 8 rows of q8_1 blocks
        auto* d_qx = dalloc<float>((size_t) 8 * QN);
        auto* d_qa = dalloc<uint8_t>(q_bytes);
        auto* d_qb = dalloc<uint8_t>(q_bytes);
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (const auto [ne, kk] : {std::pair{512, 10}, std::pair{256, 10}, std::pair{256, 8}, std::pair{512, 8}}) {
            for (int n_tok = 1; n_tok <= 8; ++n_tok) {
                for (int variant = 0; variant < 6; ++variant) {
                    // variant 0..2: the tokens share most of their experts (noise on one row); 3..5: independent rows
                    std::vector<float> logits((size_t) n_tok * ne), row((size_t) ne);
                    for (auto& v : row) v = 3.0f * g(rng);
                    for (int t = 0; t < n_tok; ++t)
                        for (int e = 0; e < ne; ++e)
                            logits[(size_t) t * ne + e] = variant < 3 ? row[(size_t) e] + 0.3f * (float) variant * g(rng)
                                                                      : 3.0f * g(rng);
                    const int n = n_tok * kk;
                    const bool use_off = (n_tok + variant) % 2 == 1;
                    P::copy_bytes_in(d_logits, logits.data(), logits.size() * 4);
                    std::vector<int32_t> ids_a(n), ids_b(n), plan_a(plan_words), plan_b(plan_words);
                    std::vector<float> w_a(n), w_b(n);
                    uint32_t skip_a = 0, skip_b = 0;
                    // the rows for the q8_1 image: variant 1 has a zero row, variant 2 a row with non-finite values
                    std::vector<float> qx((size_t) n_tok * QN);
                    for (auto& v : qx) v = 2.0f * g(rng);
                    if (variant == 1) for (int i = 0; i < QN; ++i) qx[(size_t) (n_tok - 1) * QN + i] = 0.0f;
                    if (variant == 2) {
                        qx[5] = std::numeric_limits<float>::infinity();
                        qx[300] = -std::numeric_limits<float>::infinity();
                        qx[700] = std::numeric_limits<float>::quiet_NaN();
                    }
                    const size_t qn = (size_t) n_tok * (QN / 32) * 36;
                    const std::vector<uint8_t> qjunk(q_bytes, 0x5A);
                    std::vector<uint8_t> q_a(qn), q_b(qn);
                    P::copy_bytes_in(d_qx, qx.data(), qx.size() * 4);
                    P::copy_bytes_in(d_qa, qjunk.data(), q_bytes);
                    P::copy_bytes_in(d_qb, qjunk.data(), q_bytes);
                    k::quantize_q8_1(d_qx, d_qa, QN, n_tok, k::Q81Rule::Canon, st);
                    // the two launches
                    P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
                    P::copy_bytes_in(d_skip, &zero, 4);
                    k::router_top10(d_logits, n_tok, ne, kk, d_ids, d_w, st);
                    k::resident_plan(d_ids, n, kk, d_res, ne, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx,
                                     d_skip, 9u, st, 0, d_w);
                    P::sync();
                    P::copy_bytes_out(ids_a.data(), d_ids, (size_t) n * 4);
                    P::copy_bytes_out(w_a.data(), d_w, (size_t) n * 4);
                    P::copy_bytes_out(plan_a.data(), d_plan, plan_words * 4);
                    P::copy_bytes_out(&skip_a, d_skip, 4);
                    // the one launch, over buffers that hold other values
                    const std::vector<int32_t> junk(128, -7);
                    P::copy_bytes_in(d_ids, junk.data(), (size_t) 128 * 4);
                    P::copy_bytes_in(d_w, junk.data(), (size_t) 128 * 4);
                    P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
                    P::copy_bytes_in(d_skip, &zero, 4);
                    // (every other case also writes the q8_1 image)
                    const bool with_q = (n_tok + variant) % 2 == 0 || variant == 1 || variant == 2;
                    k::resident_plan_top10(d_logits, d_ids, d_w, n_tok, kk, d_res, ne, cache_base,
                                           use_off ? d_off : nullptr, blob, d_plan, capx, d_skip, 9u, st, 0, 0, 0.0f, with_q ? d_qx : nullptr,
                                           n_tok, QN, d_qb);
                    P::sync();
                    P::copy_bytes_out(q_a.data(), d_qa, qn);
                    P::copy_bytes_out(q_b.data(), d_qb, qn);
                    if (with_q && q_a != q_b) {
                        std::printf("    *** %d experts, top %d, %d tokens, variant %d: the q8_1 image differs from "
                                    "quantize_q8_1 (Canon)'s ***\n", ne, kk, n_tok, variant);
                        ++bad;
                    }
                    if (!with_q && std::memcmp(q_b.data(), qjunk.data(), qn) != 0) {
                        std::printf("    *** %d experts, top %d, %d tokens, variant %d: the launch without the image "
                                    "wrote it ***\n", ne, kk, n_tok, variant);
                        ++bad;
                    }
                    P::copy_bytes_out(ids_b.data(), d_ids, (size_t) n * 4);
                    P::copy_bytes_out(w_b.data(), d_w, (size_t) n * 4);
                    P::copy_bytes_out(plan_b.data(), d_plan, plan_words * 4);
                    P::copy_bytes_out(&skip_b, d_skip, 4);
                    const bool ok = skip_a == 9u && skip_b == 9u && ids_a == ids_b &&
                                    std::memcmp(w_a.data(), w_b.data(), (size_t) n * 4) == 0 && plan_a == plan_b;
                    ++cases;
                    if (!ok) {
                        std::printf("    *** %d experts, top %d, %d tokens, variant %d: the one launch differs from the "
                                    "two (skip %u / %u) ***\n", ne, kk, n_tok, variant, skip_a, skip_b);
                        ++bad;
                    }
                }
            }
        }
        // an expert of the top-10 not resident: *skip = 0, the plan untouched, the ids and weights still the router's
        std::vector<int32_t> none((size_t) NE, -1);
        P::copy_bytes_in(d_res, none.data(), (size_t) NE * 4);
        std::vector<float> logits((size_t) 3 * NE);
        for (auto& v : logits) v = 3.0f * g(rng);
        P::copy_bytes_in(d_logits, logits.data(), logits.size() * 4);
        std::vector<int32_t> ids_a(30), ids_b(30), plan(plan_words);
        k::native_router_top10_multi(d_logits, d_ids, d_w, 3, st, NE);
        P::sync();
        P::copy_bytes_out(ids_a.data(), d_ids, (size_t) 30 * 4);
        P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
        const uint32_t nine = 9;
        P::copy_bytes_in(d_skip, &nine, 4);
        k::resident_plan_top10(d_logits, d_ids, d_w, 3, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip,
                               9u, st);
        P::sync();
        P::copy_bytes_out(ids_b.data(), d_ids, (size_t) 30 * 4);
        P::copy_bytes_out(plan.data(), d_plan, plan_words * 4);
        uint32_t skip = 99;
        P::copy_bytes_out(&skip, d_skip, 4);
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched || ids_a != ids_b) {
            std::printf("    *** the one launch, a non-resident expert: skip=%u untouched=%d ids %s ***\n", skip,
                        (int) untouched, ids_a == ids_b ? "same" : "differ");
            ++bad;
        }
    }

    // the tail skip
    P::copy_bytes_in(d_res, res.data(), (size_t) NE * 4);
    {
        auto* d_logits = dalloc<float>((size_t) k::kVerifyMaxT * NE);
        auto* d_w = dalloc<float>((size_t) capx + 128);
        auto* d_stats = dalloc<unsigned long long>(4);
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (int n_tok = 1; n_tok <= k::kVerifyMaxT; ++n_tok) {
            for (int variant = 0; variant < 8; ++variant) {
                k::ResidentTail tail;
                tail.kmin = variant < 4 ? 4 : 6;
                tail.tau = variant < 4 ? 0.09f : 0.06f;
                tail.rescale = variant % 2 != 0;
                tail.mark = variant / 2 % 2 != 0;
                tail.stats = d_stats;
                const int n = n_tok * K;
                std::vector<float> logits((size_t) n_tok * NE), row((size_t) NE);
                for (auto& v : row) v = 3.0f * g(rng);
                for (int t = 0; t < n_tok; ++t)
                    for (int e = 0; e < NE; ++e) logits[(size_t) t * NE + e] = row[(size_t) e] + 0.3f * g(rng);
                P::copy_bytes_in(d_logits, logits.data(), logits.size() * 4);
                std::vector<int32_t> ids((size_t) n), ids_b((size_t) n);
                std::vector<float> w0((size_t) n), w_got((size_t) n);
                k::native_router_top10_multi(d_logits, d_ids, d_w, n_tok, st, NE);
                P::sync();
                P::copy_bytes_out(ids.data(), d_ids, (size_t) n * 4);
                P::copy_bytes_out(w0.data(), d_w, (size_t) n * 4);

                // host replay
                std::vector<uint8_t> use((size_t) n);
                std::vector<float> want((size_t) n);
                int left_out = 0;
                for (int i = 0; i < n; ++i) {
                    use[i] = !(i % K >= tail.kmin && w0[i] <= tail.tau);
                    left_out += use[i] ? 0 : 1;
                }
                for (int t = 0; t < n_tok; ++t) {
                    float all = 0.0f, kept = 0.0f;
                    for (int j = 0; j < K; ++j) { all += w0[t * K + j]; if (use[t * K + j]) kept += w0[t * K + j]; }
                    const float scale = tail.rescale ? all / kept : 1.0f;
                    for (int j = 0; j < K; ++j)
                        want[t * K + j] = use[t * K + j] ? w0[t * K + j] * scale : tail.mark ? -w0[t * K + j] : 0.0f;
                }
                std::vector<int> routed, planned;   // distinct experts, in routing order
                const auto note = [](std::vector<int>& v, int e) {
                    for (int s : v) if (s == e) return;
                    v.push_back(e);
                };
                for (int i = 0; i < n; ++i) { note(routed, ids[i]); if (use[i]) note(planned, ids[i]); }
                const int groups = (int) planned.size();
                std::vector<int32_t> start((size_t) groups + 1), dst, tok;
                std::vector<unsigned long long> ptr;
                for (int gi = 0; gi < groups; ++gi) {
                    start[gi] = (int32_t) dst.size();
                    ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                                  (unsigned long long) res[planned[gi]] * (unsigned long long) blob);
                    for (int i = 0; i < n; ++i)
                        if (use[i] && ids[i] == planned[gi]) { dst.push_back(i); tok.push_back(i / K); }
                }
                start[groups] = n - left_out;
                const int32_t counts[3] = {groups, n - left_out, 0};

                for (int form = 0; form < (k::resident_plan_top10_takes(n_tok, NE, K) ? 2 : 1); ++form) {
                    const unsigned long long none[4] = {};
                    P::copy_bytes_in(d_stats, none, sizeof none);
                    P::copy_bytes_in(d_plan, fill.data(), plan_words * 4);
                    P::copy_bytes_in(d_skip, &zero, 4);
                    if (form == 0) {
                        P::copy_bytes_in(d_w, w0.data(), (size_t) n * 4);
                        k::resident_plan(d_ids, n, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 5u, st,
                                         0, d_w, 0, 0.0f, &tail);
                    } else {
                        k::resident_plan_top10(d_logits, d_ids, d_w, n_tok, K, d_res, NE, cache_base, nullptr, blob,
                                               d_plan, capx, d_skip, 5u, st, 0, 0, 0.0f, nullptr, 0, 0, nullptr, &tail);
                    }
                    P::sync();
                    std::vector<int32_t> plan(plan_words);
                    unsigned long long stats[4] = {};
                    uint32_t skip = 0;
                    P::copy_bytes_out(plan.data(), d_plan, plan_words * 4);
                    P::copy_bytes_out(&skip, d_skip, 4);
                    P::copy_bytes_out(stats, d_stats, sizeof stats);
                    P::copy_bytes_out(ids_b.data(), d_ids, (size_t) n * 4);
                    P::copy_bytes_out(w_got.data(), d_w, (size_t) n * 4);
                    bool w_ok = true;
                    for (int i = 0; i < n; ++i)
                        w_ok = w_ok && (tail.rescale ? std::fabs(w_got[i] - want[i]) <= 1e-6f * std::fabs(want[i])
                                                     : w_got[i] == want[i]);
                    bool ok = skip == 5u && ids == ids_b && w_ok;
                    ok = ok && std::memcmp(plan.data(), counts, sizeof counts) == 0;
                    ok = ok && std::memcmp(plan.data() + 4, start.data(), start.size() * 4) == 0;
                    const int32_t* pdst = plan.data() + 4 + capx + 1;
                    ok = ok && std::memcmp(pdst, dst.data(), dst.size() * 4) == 0;
                    ok = ok && std::memcmp(pdst + capx, tok.data(), tok.size() * 4) == 0;
                    ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), ptr.size() * 8) == 0;
                    ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n - left_out;
                    ok = ok && stats[0] == (unsigned long long) n && stats[1] == (unsigned long long) left_out &&
                         stats[2] == routed.size() && stats[3] == planned.size();
                    ++cases;
                    if (!ok) {
                        std::printf("    *** the tail skip, %d tokens, variant %d, %s: differs from the host replay "
                                    "(%d left out; weights %s) ***\n", n_tok, variant, form == 0 ? "the plan" : "the one launch",
                                    left_out, w_ok ? "same" : "differ");
                        ++bad;
                    }
                }
            }
        }
    }

    std::printf("resident_plan: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("resident_plan_parity OK\n");
    return 0;
}
