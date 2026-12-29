// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_select.cpp - the Xe port of Strata's src/kernels/cuda/qsa_select.cu (see qsa_select.hpp): the QSA block
// scores for many queries and the per-query top-k over cells (a radix threshold, ties to the lowest index, the cells
// written ascending).
//
// qsa_block_scores_tc is CUDA's 3xTF32 mma.sync scorer.  It refuses devices without TF32 mma, which sends the caller
// to qsa_block_scores; this port refuses the same way until an XMX version is written in the performance stage.
// The top-k's integer prefix sums use SYCL group scans: integer sums are exact in any order, so the ids are the
// CUDA kernels' ids.
#include "strata/kernels/qsa_select.hpp"
#include "xe_shuffle.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "amd_wmma.hpp"
#include "strata/core/per_device.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qsa_select
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>
#include <unordered_map>
#include <string>

namespace strata::kernels {

template <int BlockSize, bool Cached = false>
class TopkWideKernel;   // the wide top-k's kernel, asked for its work-group size (topk_wide_fits)
template <int BlockSize, int MaxBlocks>
class TopkSlmKernel;    // 1-read SLM-cached exact top-k (zero register-array spill)
template <int BlockSize>
class TopkSampleKernel;   // 1-read sampled exact top-k for long contexts

namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;
constexpr int TK_T = 1024, TK_CACHED_T = 512, TK_CACHED_ROUNDS = 17;
constexpr int TK_SLM_T = 256, TK_SLM_CAP_SM = 4096, TK_SLM_CAP_LG = 8192;
constexpr int TS_T = 512, TS_CAP = 4096, TS_STRIDE = 8, TS_STRIDE_MAX = 128, TS_RUN = 16;
constexpr int WARP = 32;

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}
void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

using local_atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// The radix digit of a pass: the highest d in 255..1 whose bins from 255 down to d hold `width` cells with the `above`
// already counted, else 0, and the count above it.  The work-items 0..255 scan the bins in descending order (bin
// 255 - t) and the one where the count reaches `width` writes the digit (upstream 6ef23b89: one work-item walked the 255
// bins while the others waited); the same digit and count, so the same ids.  `h` is bin 255 - (t & 255), read by every
// work-item (the scan is over the whole work-group; items 256 and up count 0).
template <class G, class A>
inline void pick_digit(const G& grp, int t, int h, int above, int64_t width, A& s_digit_above) {
    const int v = t < 256 ? h : 0;
    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
    const int excl = incl - v;
    if (t < 255) {
        if (above + excl < width && above + incl >= width) {
            s_digit_above[0] = 255 - t;
            s_digit_above[1] = above + excl;
        }
    } else if (t == 255 && above + excl < width) {   // none of 255..1 reaches width: digit 0
        s_digit_above[0] = 0;
        s_digit_above[1] = above + excl;
    }
    sycl::group_barrier(grp);
}

// the reference top-k: 256 work-items, each over a contiguous run of blocks, one shared histogram per digit
template <int BlockSize>
sycl::event launch_topk_ref(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                            int64_t cap, int32_t* ids) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>(size_t(nq) * TOPK_T, TOPK_T),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TOPK_T)]] {
            const auto grp = it.get_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0));
            if (n_kv <= width) {   // everything is selected: the identity, ascending (uniform)
                for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = int32_t(j);
                return;
            }
            const float* sc = scores + qi * max_blocks;
            const int64_t nb = n_bid + 1;
            const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
            const int64_t b0 = int64_t(t) * per, b1 = (b0 + per < nb) ? b0 + per : nb;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int64_t b = b0; b < b1; ++b) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[(k >> shift) & 255]).fetch_add(w);
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, hist[255 - (t & 255)], above, width, s_digit_above);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int64_t eq_budget = width - above;
            int gt = 0, eq = 0;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            const int64_t eq_before = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int>());
            int64_t my_eq = eq_budget - eq_before;
            if (my_eq < 0) my_eq = 0;
            if (my_eq > eq) my_eq = eq;
            const int sel = gt + int(my_eq);
            int64_t wpos = sycl::exclusive_scan_over_group(grp, sel, sycl::plus<int>());
            int64_t eq_left = my_eq;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) {
                    for (int c = 0; c < w; ++c) out[wpos++] = int32_t(b * BlockSize + c);
                } else if (k == thr) {
                    for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = int32_t(b * BlockSize + c);
                }
            }
        });
    });
}

// The top-k on TK_T work-items (upstream cce52db), per-sub-group histograms and sub-group scans, with each key read
// from memory again on every pass.  A histogram has no order, so on the four radix passes work-item t reads blocks t,
// t + TK_T, ...: a sub-group reads WARP neighbours at a time.  It replaced the kernel that kept each work-item's run of
// contiguous blocks in registers, which upstream 1bb5c72 left for Turing above 90K cells: these coalesced reads were
// faster at every context and batch measured, 4K-135K cells and 1-2,048 queries (B70 1.1-2.3x, RTX 4070 1.05-1.25x).  The cells are emitted ascending in the order (sub-group, row, lane):
// sub-group w holds the `per` rows of WARP consecutive blocks from block w * WARP * per.  launch_topk_ref's selection
// rule (radix threshold, ties to the lowest index): identical ids.
template <int BlockSize, bool Cached = false>
sycl::event launch_topk_wide(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                             int64_t cap, int32_t* ids, const int32_t* fail_mask = nullptr) {
    constexpr int Threads = Cached ? TK_CACHED_T : TK_T;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 2> hist(sycl::range<2>(Threads / WARP, 256), h);
        sycl::local_accessor<int, 1> s_gt(sycl::range<1>(Threads / WARP), h);
        sycl::local_accessor<int, 1> s_eq(sycl::range<1>(Threads / WARP), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for<TopkWideKernel<BlockSize, Cached>>(
            sycl::nd_range<1>(size_t(nq) * Threads, Threads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(Threads), sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            if (fail_mask != nullptr && fail_mask[qi] == 0) return;
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0)), lane = int(sg.get_local_linear_id()), warp = int(sg.get_group_linear_id());
            if (n_kv <= width) {
                for (int64_t j = t; j < n_kv; j += Threads) out[j] = int32_t(j);
                return;
            }
            const float* sc = scores + qi * max_blocks;
            const int64_t nb = n_bid + 1;
            const int64_t per = (nb + Threads - 1) / Threads;   // rows of WARP blocks per sub-group
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
            // Use the same coalesced (sub-group, row, lane) order for scoring and emission, so each
            // bounded fast-path thread loads its order keys once instead of rereading every radix pass.
            const int64_t w0 = int64_t(warp) * WARP * per;
            uint32_t keys[Cached ? TK_CACHED_ROUNDS : 1];
            auto block_at = [&](int64_t row) { return w0 + row * WARP + lane; };
            auto valid_weight = [&](int64_t b) { return b < nb ? weight(b) : 0; };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                    const int64_t b = block_at(i);
                    keys[i] = i < per && valid_weight(b) ? order_key(sc[b]) : 0u;
                }
            }
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = lane; i < 256; i += WARP) hist[warp][i] = 0;
                sycl::group_barrier(sg);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                if constexpr (Cached) {
#pragma unroll
                    for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                        const int w = i < per ? valid_weight(block_at(i)) : 0;
                        const uint32_t k = keys[i];
                        if (w && (k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                } else {
                    for (int64_t b = t; b < nb; b += Threads) {
                        const int w = weight(b);
                        if (w == 0) continue;
                        const uint32_t k = order_key(sc[b]);
                        if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                }
                sycl::group_barrier(grp);
                if (t < 256) {   // fold the sub-groups' histograms into sub-group 0's
                    int sum = 0;
                    for (int w2 = 0; w2 < Threads / WARP; ++w2) sum += hist[w2][t];
                    hist[0][t] = sum;
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, hist[0][255 - (t & 255)], above, width, s_digit_above);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int eq_budget = int(width - above);   // cells equal to thr that fit, lowest index first
            int gt = 0, eq = 0;
            auto count_key = [&](int w, uint32_t k) {
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i)
                    count_key(i < per ? valid_weight(block_at(i)) : 0, keys[i]);
            } else {
                for (int64_t i = 0; i < per && block_at(i) < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = weight(b);
                    if (w) count_key(w, order_key(sc[b]));
                }
            }
            gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
            eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
            if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
            sycl::group_barrier(grp);
            if (t == 0) {   // per sub-group: the selected cells and the tied cells before it
                int eb = 0, sb = 0;
                for (int w2 = 0; w2 < Threads / WARP; ++w2) {
                    const int g2 = s_gt[w2], e2 = s_eq[w2];
                    const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                    s_gt[w2] = sb;
                    s_eq[w2] = eb;
                    sb += g2 + take;
                    eb += e2;
                }
            }
            sycl::group_barrier(grp);
            int run_sel = s_gt[warp], run_eq = s_eq[warp];
            auto emit_row = [&](int64_t b, int w, uint32_t k) {
                const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) return;   // a row without a selected block
                const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());   // tied cells up to this lane
                const int left = eq_budget - (run_eq + pe - my_eq);
                const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                const int my_sel = my_gt + take;
                const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                int32_t* dst = out + run_sel + ps - my_sel;
                for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                run_eq += sycl::group_broadcast(sg, pe, WARP - 1);
                run_sel += sycl::group_broadcast(sg, ps, WARP - 1);
            };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                    if (i < per && w0 + static_cast<int64_t>(i) * WARP < nb)
                        emit_row(block_at(i), valid_weight(block_at(i)), keys[i]);
                }
            } else {
                for (int64_t i = 0; i < per && w0 + static_cast<int64_t>(i) * WARP < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = valid_weight(b);
                    emit_row(b, w, w ? order_key(sc[b]) : 0u);
                }
            }
        });
    });
}

// XeStrata-890M: the work-groups of a block-score launch whose reach is not known when it is recorded (a window
// graph): a fixed grid, each sub-group striding over the blocks from its own (upstream's CUDA form of these kernels: a
// grid of 256 blocks and a stride loop).  The grid sized by max_blocks launched ceil(max_blocks / 8) work-groups a QSA
// layer whatever the context held - 1,025 at --max-context 32768, 8,193 at 262144 - and all but those up to the last
// row's n_bid returned at once, after their dispatch.  Four work-groups a compute unit, 32 to 256 (512 sub-groups on
// the 890M's 16 units: a block a sub-group up to 2,044 cells, as before; a device that reports no count takes 32).
size_t score_grid(sycl::queue& q, int64_t max_blocks) {
    const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
    const int64_t grid = std::clamp<int64_t>(cu * 4, 32, 256);
    return (size_t) std::min<int64_t>(grid, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
}

// One-read SLM-cached exact top-k for contexts up to MaxBlocks blocks (16K/32K cells at R=4):
// caches all order keys in SLM instead of a per-thread register array, eliminating register/private spills while
// keeping identical radix threshold selection and ascending (warp, row, lane) emission.
template <int BlockSize, int MaxBlocks>
sycl::event launch_topk_slm(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                            int64_t cap, int32_t* ids) {
    constexpr int kWarps = TK_SLM_T / WARP;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_keys(sycl::range<1>(MaxBlocks), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(kWarps, 256), h);
        sycl::local_accessor<int, 1> s_gt(sycl::range<1>(kWarps), h);
        sycl::local_accessor<int, 1> s_eq(sycl::range<1>(kWarps), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for<TopkSlmKernel<BlockSize, MaxBlocks>>(
            sycl::nd_range<1>(size_t(nq) * TK_SLM_T, TK_SLM_T),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TK_SLM_T), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t qi = int64_t(it.get_group(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
                int32_t* out = ids + qi * cap;
                const int t = int(it.get_local_id(0)), lane = int(sg.get_local_linear_id()),
                          warp = int(sg.get_group_linear_id());
                if (n_kv <= width) {
                    for (int64_t j = t; j < n_kv; j += TK_SLM_T) out[j] = int32_t(j);
                    return;
                }
                const float* sc = scores + qi * max_blocks;
                const int64_t nb = (n_bid + 1 <= MaxBlocks) ? (n_bid + 1) : MaxBlocks;
                auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
                for (int64_t b = t; b < nb; b += TK_SLM_T) s_keys[b] = order_key(sc[b]);
                sycl::group_barrier(grp);

                uint32_t prefix = 0;
                int above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (int i = lane; i < 256; i += WARP) hist[warp][i] = 0;
                    sycl::group_barrier(sg);
                    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                    for (int64_t b = t; b < nb; b += TK_SLM_T) {
                        const int w = weight(b);
                        if (w == 0) continue;
                        const uint32_t k = s_keys[b];
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                    sycl::group_barrier(grp);
                    int sum = 0;
#pragma unroll
                    for (int w2 = 0; w2 < kWarps; ++w2) sum += hist[w2][t];
                    hist[0][t] = sum;
                    sycl::group_barrier(grp);
                    pick_digit(grp, t, hist[0][255 - t], above, width, s_digit_above);
                    prefix |= uint32_t(s_digit_above[0]) << shift;
                    above = s_digit_above[1];
                    sycl::group_barrier(grp);
                }

                const uint32_t thr = prefix;
                const int eq_budget = int(width - above);
                const int64_t per = (nb + TK_SLM_T - 1) / TK_SLM_T;
                const int64_t w0 = int64_t(warp) * WARP * per;
                int gt = 0, eq = 0;
                for (int64_t i = 0; i < per; ++i) {
                    const int64_t b = w0 + i * WARP + lane;
                    if (b >= nb) break;
                    const int w = weight(b);
                    if (!w) continue;
                    const uint32_t k = s_keys[b];
                    if (k > thr) gt += w;
                    else if (k == thr) eq += w;
                }
                gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
                eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
                if (lane == 0) {
                    s_gt[warp] = gt;
                    s_eq[warp] = eq;
                }
                sycl::group_barrier(grp);
                if (t == 0) {
                    int eb = 0, sb = 0;
                    for (int w2 = 0; w2 < kWarps; ++w2) {
                        const int g2 = s_gt[w2], e2 = s_eq[w2];
                        const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                        s_gt[w2] = sb;
                        s_eq[w2] = eb;
                        sb += g2 + take;
                        eb += e2;
                    }
                }
                sycl::group_barrier(grp);
                int run_sel = s_gt[warp], run_eq = s_eq[warp];
                for (int64_t i = 0; i < per && w0 + i * WARP < nb; ++i) {
                    const int64_t b = w0 + i * WARP + lane;
                    const int w = b < nb ? weight(b) : 0;
                    const uint32_t k = w ? s_keys[b] : 0u;
                    const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                    if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
                    const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
                    const int left = eq_budget - (run_eq + pe - my_eq);
                    const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                    const int my_sel = my_gt + take;
                    const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                    int32_t* dst = out + run_sel + ps - my_sel;
                    for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                    run_eq += sycl::group_broadcast(sg, pe, WARP - 1);
                    run_sel += sycl::group_broadcast(sg, ps, WARP - 1);
                }
            });
    });
}

// One-read sampled exact top-k for long contexts beyond the register-cached limit (upstream #2093): samples 1/ts of
// blocks to compute a conservative lower bound, filters all blocks in a single global pass into local memory, and
// runs exact radix selection + ascending emit. Sets fail[qi]=1 on overflow/underflow so a masked wide pass guarantees
// bit-identical IDs with zero host sync.
// XeStrata-890M: the candidates arrive in block order, so nothing is sorted (the idea of the original XeStrata's
// b5d847461, whose filter scans in rounds of one block vector an item): each work-item filters TS_RUN blocks in a row,
// and one scan of the counts gives it its place.  Before, the filter took the places from an atomic counter and a
// bitonic sort of up to 4,096 pairs put them back in order.
template <int BlockSize>
sycl::event launch_topk_sample(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, int64_t cap, int32_t* ids, int32_t* fail) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_key(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> s_meta(sycl::range<1>(4), h);   // [0]=cnt, [1]=cells, [2]=digit, [3]=above
        h.parallel_for<TopkSampleKernel<BlockSize>>(
            sycl::nd_range<1>(size_t(nq) * TS_T, TS_T),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TS_T), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const int64_t qi = int64_t(it.get_group(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
                int32_t* out = ids + qi * cap;
                const int t = int(it.get_local_id(0));
                if (n_kv <= width) {
                    if (t == 0) fail[qi] = 0;
                    for (int64_t j = t; j < n_kv; j += TS_T) out[j] = int32_t(j);
                    return;
                }
                const float* sc = scores + qi * max_blocks;
                const int64_t nb = n_bid + 1;
                auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
                int ts = TS_STRIDE;
                while (ts < TS_STRIDE_MAX && nb > (int64_t) TS_CAP * ts) ts <<= 1;
                // (in runs of 8 blocks, so the sample reads a part of the row's cache lines, not every one of them)
                const int64_t run_b = (int64_t) 8 * ts;
                const int ns = (int) ((nb + run_b - 1) / run_b) * 8;
                if (ns > TS_CAP) {
                    if (t == 0) fail[qi] = 1;
                    return;
                }
                for (int i = t; i < ns; i += TS_T) {
                    const int64_t b = (int64_t) ((uint32_t) i >> 3u) * run_b + ((uint32_t) i & 7u);
                    s_key[i] = b < nb && weight(b) ? order_key(sc[b]) : 0u;
                }
                const int64_t step_b = (int64_t) BlockSize * (int64_t) ts;
                const int ks_want = (int) (2 * ((width + step_b - 1) / step_b) + 16);
                const int need = ks_want < ns ? ks_want : ns;
                uint32_t prefix = 0;
                int above = 0;
                auto s_da = [&](int idx) -> int& { return s_meta[2 + idx]; };
                sycl::group_barrier(grp);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    if (t < 256) hist[t] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = t; i < ns; i += TS_T) {
                        const uint32_t k = s_key[i];
                        if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[(k >> shift) & 255]).fetch_add(1);
                    }
                    sycl::group_barrier(grp);
                    const int v = t < 256 ? hist[255 - (t & 255)] : 0;
                    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                    const int excl = incl - v;
                    if (t < 255) {
                        if (above + excl < need && above + incl >= need) { s_da(0) = 255 - t; s_da(1) = above + excl; }
                    } else if (t == 255 && above + excl < need) {
                        s_da(0) = 0; s_da(1) = above + excl;
                    }
                    sycl::group_barrier(grp);
                    prefix |= uint32_t(s_da(0)) << shift;
                    above = s_da(1);
                    sycl::group_barrier(grp);
                }
                const uint32_t lb = prefix;
                int n = 0, my_cells = 0;
                for (int64_t from = 0; from < nb; from += (int64_t) TS_T * TS_RUN) {
                    const int64_t b0 = from + (int64_t) t * TS_RUN;
                    uint32_t mask = 0;
#pragma unroll
                    for (int j = 0; j < TS_RUN; ++j) {
                        const int64_t b = b0 + j;
                        const int w = b < nb ? weight(b) : 0;
                        if (w != 0 && order_key(sc[b]) >= lb) { mask |= 1u << (uint32_t) j; my_cells += w; }
                    }
                    const int mine = (int) sycl::popcount(mask);
                    int pos = n + sycl::exclusive_scan_over_group(grp, mine, sycl::plus<int>());
                    n = sycl::group_broadcast(grp, pos + mine, TS_T - 1);
                    for (; mask != 0; mask &= mask - 1, ++pos) {
                        const int64_t b = b0 + sycl::ctz(mask);
                        if (pos < TS_CAP) { s_key[pos] = order_key(sc[b]); s_idx[pos] = int32_t(b); }
                    }
                }
                const int cells = sycl::reduce_over_group(grp, my_cells, sycl::plus<int>());
                if (n > TS_CAP || cells < width) {
                    if (t == 0) fail[qi] = 1;
                    return;
                }
                if (t == 0) fail[qi] = 0;
                prefix = 0;
                above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    if (t < 256) hist[t] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = t; i < n; i += TS_T) {
                        const uint32_t k = s_key[i];
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[(k >> shift) & 255]).fetch_add(weight(s_idx[i]));
                    }
                    sycl::group_barrier(grp);
                    const int v = t < 256 ? hist[255 - (t & 255)] : 0;
                    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                    const int excl = incl - v;
                    if (t < 255) {
                        if (above + excl < width && above + incl >= width) { s_da(0) = 255 - t; s_da(1) = above + excl; }
                    } else if (t == 255 && above + excl < width) {
                        s_da(0) = 0; s_da(1) = above + excl;
                    }
                    sycl::group_barrier(grp);
                    prefix |= uint32_t(s_da(0)) << shift;
                    above = s_da(1);
                    sycl::group_barrier(grp);
                }
                const uint32_t thr = prefix;
                const int eq_budget = int(width - above);
                constexpr int PER = TS_CAP / TS_T;
                int eqc[PER], gtc[PER];
                int my_eq = 0;
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int i = t * PER + r;
                    const int w = i < n ? weight(s_idx[i]) : 0;
                    const uint32_t k = s_key[i < n ? i : 0];
                    gtc[r] = (i < n && k > thr) ? w : 0;
                    eqc[r] = (i < n && k == thr) ? w : 0;
                    my_eq += eqc[r];
                }
                int eq_before = sycl::exclusive_scan_over_group(grp, my_eq, sycl::plus<int>());
                int sel[PER], my_sel = 0;
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int left = eq_budget - eq_before;
                    const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
                    sel[r] = gtc[r] + take;
                    my_sel += sel[r];
                    eq_before += eqc[r];
                }
                int pos = sycl::exclusive_scan_over_group(grp, my_sel, sycl::plus<int>());
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int i = t * PER + r;
                    if (sel[r] > 0) {
                        const int64_t b = s_idx[i];
                        for (int c = 0; c < sel[r]; ++c) out[pos + c] = int32_t(b * BlockSize + c);
                    }
                    pos += sel[r];
                }
            });
    });
}

int32_t* topk_fail_buf(sycl::queue& q, size_t nq) {
    struct Slot { int32_t* ptr = nullptr; size_t cap = 0; };
    static std::mutex mu;
    static std::unordered_map<sycl::device, Slot> bufs;
    std::lock_guard<std::mutex> lock(mu);
    Slot& s = bufs[q.get_device()];
    if (s.cap < nq) {
        if (s.ptr != nullptr) sycl::free(s.ptr, q);
        const size_t want = std::max<size_t>(nq, 4096);
        s.ptr = sycl::malloc_device<int32_t>(want, q);
        s.cap = s.ptr != nullptr ? want : 0;
    }
    return s.ptr;
}

}  // namespace

bool qsa_eager_enabled() {
    static const bool eager = [] {
        const char* v = strata::env_get("QSA_EAGER");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return eager;
}

void qsa_fill_exact_sel(const int32_t* steps, int64_t nq, int64_t cap, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (cap <= 0 || !steps || !ids || nq > 65535)
        throw core::DeviceError("qsa_fill_exact_sel: unsupported geometry or missing buffers");
    auto& q = queue_for(stream);
    const auto e = q.parallel_for(sycl::nd_range<1>((size_t) nq * TOPK_T, TOPK_T), [=](sycl::nd_item<1> it) {
        const int64_t qi = int64_t(it.get_group(0));
        const int32_t* st = steps + qi * kStepCount;
        const int64_t n_kv = st[kStepNKv];
        const int64_t lim = n_kv < cap ? n_kv : cap;
        int32_t* out = ids + qi * cap;
        for (int64_t j = int64_t(it.get_local_id(0)); j < lim; j += TOPK_T) out[j] = int32_t(j);
    });
    finish(stream, e, "qsa_fill_exact_sel");
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535)
        throw core::DeviceError("qsa_block_scores: unsupported indexer geometry");
    // a block past a query's n_bid returns at once: the launch need only reach the batch's largest n_bid.  Without
    // that reach (a window graph), score_grid's fixed grid and its stride over the blocks
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    auto& queue = queue_for(stream);
    const size_t gx = active_blocks > 0 ? size_t((reach + SCORE_WARPS - 1) / SCORE_WARPS) : score_grid(queue, max_blocks);
    const int64_t stride = (int64_t) gx * SCORE_WARPS;
    const auto e = queue.parallel_for(
        sycl::nd_range<2>({size_t(nq), gx * SCORE_WARPS * WARP}, {1, (size_t) SCORE_WARPS * WARP}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
            const int64_t first = int64_t(it.get_group(1)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            const int lane = int(sg.get_local_linear_id());
            for (int64_t b = first; b <= n_bid && b < max_blocks; b += stride) {   // uniform over the sub-group
                const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
                const int lane4 = lane * 4;   // a lane's 4 of the 128 dims: 32-bit, as the device counts
                const float* kp = key + lane4;
                const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane4;
                float score = 0.0f;
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const int ho = h * IDX_DIM;
                    const float* q4 = q + ho;
                    float d = kp[0] * q4[0] + kp[1] * q4[1] + kp[2] * q4[2] + kp[3] * q4[3];
                    for (int o = 16; o > 0; o >>= 1) d += strata_shfl_xor(sg, d, o);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    finish(stream, e, "qsa_block_scores");
}

namespace {
// qsa_block_scores_rows' reduction for one (block, row): the four heads' lane sums with qsa_block_scores' pairings.
inline void score_row_heads(const sycl::sub_group& sg, const int lane, float kp0, float kp1, float kp2, float kp3,
                            const float* q, bool& hi16, bool& hi8, float& c, float& e1, float& e2, float& e3) {
    hi16 = (lane & 16) != 0;
    hi8 = (lane & 8) != 0;
    float d[IDX_HEADS];
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* q4 = q + (ptrdiff_t) h * IDX_DIM;
        d[h] = kp0 * q4[0] + kp1 * q4[1] + kp2 * q4[2] + kp3 * q4[3];
    }
    const float s0 = strata_shfl_xor(sg, hi16 ? d[0] : d[2], 16);
    const float s1 = strata_shfl_xor(sg, hi16 ? d[1] : d[3], 16);
    const float a0 = (hi16 ? d[2] : d[0]) + s0, a1 = (hi16 ? d[3] : d[1]) + s1;
    const float s2 = strata_shfl_xor(sg, hi8 ? a0 : a1, 8);
    c = (hi8 ? a1 : a0) + s2;
    for (int o = 4; o > 0; o >>= 1) c += strata_shfl_xor(sg, c, o);
    e1 = sycl::select_from_group(sg, c, 8);
    e2 = sycl::select_from_group(sg, c, 16);
    e3 = sycl::select_from_group(sg, c, 24);
}
}  // namespace

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (rows.n != nq)
        throw core::DeviceError("qsa_block_scores_rows: a row's keys are missing");
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R)
        throw core::DeviceError("qsa_block_scores_rows: unsupported indexer geometry");
    const size_t gx = size_t((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
    const auto e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(gx * (size_t) (SCORE_WARPS * WARP), (size_t) (SCORE_WARPS * WARP)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            if (b >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                if (b > n_bid) continue;   // uniform
                float kp0 = 0.0f, kp1 = 0.0f, kp2 = 0.0f, kp3 = 0.0f;
                if (b < n_bid) {   // this row's own completed block
                    const float* kp = rows.pooled[qi] + b * IDX_DIM + (ptrdiff_t) lane * 4;
                    kp0 = kp[0]; kp1 = kp[1]; kp2 = kp[2]; kp3 = kp[3];
                } else {   // its tail block: its own dead key
                    const float* kd = rows.dead[qi] + (ptrdiff_t) lane * 4;
                    kp0 = kd[0]; kp1 = kd[1]; kp2 = kd[2]; kp3 = kd[3];
                }
                bool hi16 = false, hi8 = false;
                float c = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                score_row_heads(sg, lane, kp0, kp1, kp2, kp3, q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4,
                                hi16, hi8, c, e1, e2, e3);
                if (lane == 0) {
                    float score = 0.0f;
                    score += c > 0.0f ? c : 0.0f;
                    score += e1 > 0.0f ? e1 : 0.0f;
                    score += e2 > 0.0f ? e2 : 0.0f;
                    score += e3 > 0.0f ? e3 : 0.0f;
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    finish(stream, e, "qsa_block_scores_rows");
}

bool qsa_rows_pays(int n_rows, int64_t blocks, const QsaShapes& s, void* stream) {
    if (n_rows <= 1 || n_rows > kQsaRowsMax || blocks <= 0 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS ||
        s.idx_block != R)
        return false;
    auto& q = queue_for(stream);
    using Key = std::pair<int, int64_t>;
    static core::TimedCache<sycl::device, Key, bool> choices;
    const Key key{n_rows, blocks};
    if (const auto c = choices.get(q.get_device(), key)) return *c;
    if (core::timing_depth != 0 || q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording)
        return false;
    const size_t nb = (size_t) blocks, nq = (size_t) n_rows;
    const size_t buf_n = nq * (nb * IDX_DIM + IDX_DIM + (size_t) IDX_HEADS * IDX_DIM) + nq * nb + 64;
    float* buf = sycl::malloc_device<float>(buf_n, q);
    int32_t* steps = sycl::malloc_device<int32_t>(nq * kStepCount, q);
    if (buf == nullptr || steps == nullptr) {
        sycl::free(buf, q);
        sycl::free(steps, q);
        return false;
    }
    float* pooled = buf;
    float* dead = pooled + nq * nb * IDX_DIM;
    float* qidx = dead + nq * IDX_DIM;
    float* scores = qidx + nq * (size_t) IDX_HEADS * IDX_DIM;
    q.fill(buf, 0.01f, buf_n);
    std::vector<int32_t> st(nq * kStepCount, 0);
    for (int r = 0; r < n_rows; ++r) {
        int32_t* p = st.data() + (size_t) r * kStepCount;
        p[kStepNKv] = (int32_t) (blocks * R);
        p[kStepNBid] = (int32_t) (blocks - 1);
        p[kStepWidth] = (int32_t) (blocks * R);
    }
    q.memcpy(steps, st.data(), st.size() * sizeof(int32_t)).wait_and_throw();
    QsaScoreRows rows;
    rows.n = n_rows;
    for (int r = 0; r < n_rows; ++r) {
        rows.pooled[r] = pooled + (size_t) r * nb * IDX_DIM;
        rows.dead[r] = dead + (size_t) r * IDX_DIM;
    }
    auto one_row = [&] {
        for (int r = 0; r < n_rows; ++r)
            qsa_block_scores(rows.pooled[r], rows.dead[r], qidx + (size_t) r * IDX_HEADS * IDX_DIM,
                             steps + (size_t) r * kStepCount, 1, blocks, s, scores + (size_t) r * nb, stream);
    };
    auto all_rows = [&] { qsa_block_scores_rows(rows, qidx, steps, n_rows, blocks, s, scores, stream); };
    const auto measured = core::timed_choice({{[&] { one_row(); return true; }}, {[&] { all_rows(); return true; }}},
                                             [&] { q.wait_and_throw(); }, 5, 1.05, 0.0);
    const bool on = measured.pick == 1;
    std::fprintf(stderr, "xestrata: QSA block scores %s (%d rows, %lld blocks; %.1f / %.1f us)\n",
                 on ? "one launch" : "a row a launch", n_rows, (long long) blocks, measured.seconds[0] * 1e6,
                 measured.seconds[1] * 1e6);
    sycl::free(buf, q);
    sycl::free(steps, q);
    return choices.put(q.get_device(), key, on);
}

namespace {
constexpr int SCORE_BATCH = WARP / IDX_HEADS;   // blocks a sub-group scores at once: a lane a (block, head) sum

// XeStrata-890M: SCORE_BATCH blocks of one row, all below its tail.  `kp` holds a lane's four values of each block's
// key.  qsa_block_scores sums each head over the lanes by xor 16, 8, 4, 2, 1, five exchanges a (block, head); here the
// 32 sums are reduce-scattered over the same pairs: at 16 the high half of the lanes keeps the last 16 sums and the low
// half the first 16, and so on down to one sum a lane, lane = block * 4 + head.  Every partial sum is the same two
// operands (a + b == b + a), so the same bits, in 31 exchanges instead of 160.
inline void score_batch(const sycl::sub_group& sg, const int lane, const float (&kp)[SCORE_BATCH][4],
                        const float* q, float* out) {
    float qv[IDX_HEADS][4];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* q4 = q + (ptrdiff_t) h * IDX_DIM;
        qv[h][0] = q4[0]; qv[h][1] = q4[1]; qv[h][2] = q4[2]; qv[h][3] = q4[3];
    }
    const auto bit = [ul = (uint32_t) lane](uint32_t b) { return (ul & b) != 0; };
    const bool hi16 = bit(16), hi8 = bit(8), hi4 = bit(4), hi2 = bit(2), hi1 = bit(1);
    const auto dot = [&](int i) {   // sum i of the 32: qsa_block_scores' expression
        const float* k = kp[i / IDX_HEADS];
        const float* v = qv[i % IDX_HEADS];
        return k[0] * v[0] + k[1] * v[1] + k[2] * v[2] + k[3] * v[3];
    };
    float r8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // the levels 16 and 8, a quarter of the sums at a time (fewer live registers)
        const float a0 = dot(j), a1 = dot(j + 8), a2 = dot(j + 16), a3 = dot(j + 24);
        const float b0 = (hi16 ? a2 : a0) + strata_shfl_xor(sg, hi16 ? a0 : a2, 16);
        const float b1 = (hi16 ? a3 : a1) + strata_shfl_xor(sg, hi16 ? a1 : a3, 16);
        r8[j] = (hi8 ? b1 : b0) + strata_shfl_xor(sg, hi8 ? b0 : b1, 8);
    }
    float r4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r4[j] = (hi4 ? r8[j + 4] : r8[j]) + strata_shfl_xor(sg, hi4 ? r8[j] : r8[j + 4], 4);
    float r2[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) r2[j] = (hi2 ? r4[j + 2] : r4[j]) + strata_shfl_xor(sg, hi2 ? r4[j] : r4[j + 2], 2);
    const float c = (hi1 ? r2[1] : r2[0]) + strata_shfl_xor(sg, hi1 ? r2[0] : r2[1], 1);
    // the four heads of a block sit in four neighbouring lanes: added in the heads' order in the first of them
    const float e1 = strata_shfl_xor(sg, c, 1), e2 = strata_shfl_xor(sg, c, 2), e3 = strata_shfl_xor(sg, e1, 2);
    if (!bit(3)) {
        float score = 0.0f;
        score += c > 0.0f ? c : 0.0f;
        score += e1 > 0.0f ? e1 : 0.0f;
        score += e2 > 0.0f ? e2 : 0.0f;
        score += e3 > 0.0f ? e3 : 0.0f;
        out[lane / IDX_HEADS] = score;
    }
}

// Whether the device is an integrated GPU on the HIP backend: the 890M's paths, measured there alone, are chosen by it.
bool hip_igpu(const sycl::device& dev) {
    static core::PerDevice<bool> known;
    return known.get(dev, [&dev] {
        return dev.get_backend() == sycl::backend::ext_oneapi_hip && core::integrated_gpu(dev);
    });
}

// qsa_block_scores_rows' launch, BATCH blocks a sub-group at once: SCORE_BATCH (score_batch above) or 1.
template <int BATCH>
sycl::event block_scores_rows(sycl::queue& queue, const float* pooled, const float* dead, const float* q_idx,
                              const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores) {
    static_assert(IDX_DIM == WARP * 4 && IDX_HEADS == 4, "the scatter is for 4 heads of 4 values a lane");
    static_assert(BATCH == 1 || BATCH == SCORE_BATCH);
    // a fixed grid: each sub-group strides over the blocks, BATCH at a time
    const size_t gx = score_grid(queue, (max_blocks + BATCH - 1) / BATCH);
    const int64_t stride = (int64_t) gx * SCORE_WARPS * BATCH;
    return queue.parallel_for(
        sycl::nd_range<1>(gx * (size_t) (SCORE_WARPS * WARP), (size_t) (SCORE_WARPS * WARP)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t first = (int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id())) * BATCH;
            const int64_t top = steps[(nq - 1) * kStepCount + kStepNBid];   // the last row's: the largest
            // the last row selects every cell, so every row does (the width is the cells up to a fixed count, and the
            // rows' cells rise): qsa_block_topk writes the identity without reading a score
            if (steps[(nq - 1) * kStepCount + kStepNKv] <= steps[(nq - 1) * kStepCount + kStepWidth]) return;
            int64_t low = top;   // the smallest row's
            if constexpr (BATCH > 1)
                for (int64_t qi = 0; qi < nq - 1; ++qi) low = sycl::min(low, int64_t(steps[qi * kStepCount + kStepNBid]));
            const int lane = int(sg.get_local_linear_id());
            const int lane4 = lane * 4;   // a lane's 4 of the 128 dims
            for (int64_t b0 = first; b0 <= top && b0 < max_blocks; b0 += stride) {   // uniform over the sub-group
                if constexpr (BATCH > 1) {
                    if (b0 + BATCH <= low) {   // every block completed in every row
                        float kp[BATCH][4];
                        const float* key = pooled + b0 * IDX_DIM + lane4;
#pragma unroll
                        for (int i = 0; i < BATCH; ++i) {
                            const float* k4 = key + (ptrdiff_t) i * IDX_DIM;
                            kp[i][0] = k4[0]; kp[i][1] = k4[1]; kp[i][2] = k4[2]; kp[i][3] = k4[3];
                        }
                        for (int64_t qi = 0; qi < nq; ++qi)
                            score_batch(sg, lane, kp, q_idx + qi * IDX_HEADS * IDX_DIM + lane4,
                                        scores + qi * max_blocks + b0);
                        continue;
                    }
                }
                for (int64_t b = b0; b < b0 + BATCH && b <= top && b < max_blocks; ++b) {
                    const float* kpool = pooled + b * IDX_DIM + lane4;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (b < top) { k0 = kpool[0]; k1 = kpool[1]; k2 = kpool[2]; k3 = kpool[3]; }   // a completed block's key
                    for (int64_t qi = 0; qi < nq; ++qi) {
                        const int32_t* st = steps + qi * kStepCount;
                        const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                        if (b > n_bid) continue;   // uniform
                        float kp0 = k0, kp1 = k1, kp2 = k2, kp3 = k3;
                        if (b == n_bid) {   // this row's tail block: the dead key
                            const float* kd = dead + lane4;
                            kp0 = kd[0]; kp1 = kd[1]; kp2 = kd[2]; kp3 = kd[3];
                        }
                        bool hi16 = false, hi8 = false;
                        float c = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                        score_row_heads(sg, lane, kp0, kp1, kp2, kp3, q_idx + qi * IDX_HEADS * IDX_DIM + lane4, hi16, hi8,
                                        c, e1, e2, e3);
                        if (lane == 0) {
                            float score = 0.0f;
                            score += c > 0.0f ? c : 0.0f;
                            score += e1 > 0.0f ? e1 : 0.0f;
                            score += e2 > 0.0f ? e2 : 0.0f;
                            score += e3 > 0.0f ? e3 : 0.0f;
                            if (b == n_bid && n_kv % R != 0) score += 1e9f;
                            scores[qi * max_blocks + b] = score;
                        }
                    }
                }
            }
        });
}
}  // namespace

void qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                           int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R)
        throw core::DeviceError("qsa_block_scores_rows: unsupported indexer geometry");
    auto& queue = queue_for(stream);
    const auto e = hip_igpu(queue.get_device())
        ? block_scores_rows<SCORE_BATCH>(queue, pooled, dead, q_idx, steps, nq, max_blocks, scores)
        : block_scores_rows<1>(queue, pooled, dead, q_idx, steps, nq, max_blocks, scores);
    finish(stream, e, "qsa_block_scores_rows");
}

namespace {
// upstream 65ce3299 (STRATA_SELECT_SIMT=1): the block scores below each query's n_bid as an FP32 tiled GEMM - rows
// (query, indexer head) x columns (blocks), K = 128 through local memory in steps of 32, 2 queries x 4 heads x 4 blocks
// a work-item, relu per head summed in registers.  The warp kernel spends 5 sub-group shuffles on 4 products.  FP32 in
// another summation order, so not the warp kernel's bits (upstream keeps it opt-in; here the default, faster on both
// cards measured).
constexpr int SM_QT = 32, SM_NB = 64, SM_KC = 32, SM_QS = SM_QT * IDX_HEADS + 4, SM_KS = SM_NB + 4;
template<bool Fast>
sycl::event block_scores_simt(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, int64_t reach, float* out) {
    const size_t gb = (size_t) ((reach + SM_NB - 1) / SM_NB), gq = (size_t) ((nq + SM_QT - 1) / SM_QT);
    // XeStrata-890M: the work-groups' order.  All the blocks of a query tile before the next tile's read every key from
    // the DRAM once a tile (200K cells: 25.6 MB of keys, 64 tiles a 2,048-token chunk); `band` tiles at a time, block
    // column by block column, share a column's keys in the L2.  890M (2 MiB of L2), 2,048 tokens: 64K cells 18.58 ->
    // 18.21 ms, 131K 37.41 -> 36.55, 262K 74.80 -> 72.43; 16 tiles measured the same (2026-12-22).
    const size_t band = hip_igpu(q.get_device()) ? 8 : 1;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) SM_KC * SM_QS), h);
        sycl::local_accessor<float, 1> ks(sycl::range<1>((size_t) SM_KC * SM_KS), h);
        h.parallel_for(sycl::nd_range<1>(gq * gb * 256, 256),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(256)]] {
            const size_t at = it.get_group(0), first = at / (band * gb) * band;   // the band's first query tile
            const size_t in_band = at - first * gb, tiles = sycl::min(band, gq - first);
            const int64_t q0 = (int64_t) (first + in_band % tiles) * SM_QT, b0 = (int64_t) (in_band / tiles) * SM_NB;
            const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
            const int64_t last_block = steps[qlast * kStepCount + kStepNBid];
            if (b0 >= last_block) return;   // n_bid rises with the position: the whole group
            const int tid = (int) it.get_local_id(0), tx = tid & 15, ty = tid >> 4;
            // Spread simultaneous reads from each lane's 8 query rows and 4 key columns over the banks.
            // Only local-memory addresses change: each accumulator still takes the same ordered FP32 FMAs.
            auto q_col = [](int r) { return Fast ? ((r & 7) * 16 + (r >> 3)) : r; };
            auto k_col = [](int c) { return Fast ? ((c & 3) * 16 + (c >> 2)) : c; };
            float acc[8][4] = {};
            for (int kc = 0; kc < IDX_DIM; kc += SM_KC) {
                for (int i = 0; i < 4; ++i) {   // the query rows: 128 x 8 float4
                    const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
                    sycl::float4 v(0.0f);
                    if (q0 + (r >> 2) < nq)
                        v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + (int64_t) (kc + k4 * 4));
                    qs[(k4 * 4 + 0) * SM_QS + q_col(r)] = v.x(); qs[(k4 * 4 + 1) * SM_QS + q_col(r)] = v.y();
                    qs[(k4 * 4 + 2) * SM_QS + q_col(r)] = v.z(); qs[(k4 * 4 + 3) * SM_QS + q_col(r)] = v.w();
                }
                for (int i = 0; i < 2; ++i) {   // the pooled keys: 64 x 8 float4
                    const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
                    sycl::float4 v(0.0f);
                    if (b0 + c < (Fast ? sycl::min(reach, last_block) : reach)) v = *reinterpret_cast<const sycl::float4*>(pooled + (b0 + c) * IDX_DIM + (int64_t) (kc + k4 * 4));
                    ks[(k4 * 4 + 0) * SM_KS + k_col(c)] = v.x(); ks[(k4 * 4 + 1) * SM_KS + k_col(c)] = v.y();
                    ks[(k4 * 4 + 2) * SM_KS + k_col(c)] = v.z(); ks[(k4 * 4 + 3) * SM_KS + k_col(c)] = v.w();
                }
                sycl::group_barrier(it.get_group());
#pragma unroll 8
                for (int k = 0; k < SM_KC; ++k) {
                    float qr[8], kr[4];
                    for (int i = 0; i < 8; ++i) qr[i] = qs[k * SM_QS + q_col(ty * 8 + i)];
                    for (int j = 0; j < 4; ++j) kr[j] = ks[k * SM_KS + k_col(tx * 4 + j)];
                    for (int i = 0; i < 8; ++i)
                        for (int j = 0; j < 4; ++j) acc[i][j] = sycl::fma(qr[i], kr[j], acc[i][j]);
                }
                if (!Fast || kc + SM_KC < IDX_DIM) sycl::group_barrier(it.get_group());
            }
            for (int i = 0; i < 2; ++i) {
                const int64_t qq = q0 + (int64_t) (ty * 2 + i);
                if (qq >= nq) continue;
                const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
                for (int j = 0; j < 4; ++j) {
                    const int64_t b = b0 + (int64_t) (tx * 4 + j);
                    if (b >= n_bid || b >= max_blocks) continue;
                    float sc = 0.0f;
                    for (int hh = 0; hh < IDX_HEADS; ++hh) {
                        const float d = acc[i * 4 + hh][j];
                        sc += d > 0.0f ? d : 0.0f;
                    }
                    out[qq * max_blocks + b] = sc;
                }
            }
        });
    });
}
// Three-way BF16 split WMMA scorer for RDNA3/RDNA4 (upstream STRATA_SELECT_WMMA): exact hi+mid+lo BF16 split of both
// operands and six WMMA products per head (corrections kept separate from hi*hi) for FP32-level accuracy at matrix-core
// throughput.
// XeStrata-890M (after Strata-rdna3's gfx11 / gfx12 scorer, nicejunjie/Strata-rdna3 src/kernels/cuda/qsa_select.cu,
// block_scores_wmma_kernel; xyzzing/Strata's RDNA ports): the same GEMM as block_scores_simt - for 16 queries, every
// block's score is the sum over the 4 indexer heads of relu(q_h . k), K = 128.  x = hi + mid + lo: the top 8, next 8
// and last 8 bits of the FP32 mantissa (bf16's exponent is FP32's, so nothing is scaled); the products of order 2 or
// less, smallest first, the small ones in an accumulator of their own (added into the hi * hi one at every step, they
// were rounded to its ulp 48 times).  Another summation order than the other scorers: not their bits.  A work-group
// of 4 sub-groups splits its 16 queries into bf16 pieces once, in local memory, and takes 4 x WITER x 16 blocks; the
// keys are read from global memory (the query tiles of a launch re-read them through L2).
// P = 3: the three pieces and six products (upstream's form and its automatic choice, scores_tc).  P = 2
// (STRATA_SELECT_WMMA=1 on gfx1150, qsa_block_scores_wmma): hi and mid only (16 bits of each operand's mantissa) and
// the three products hi*hi, hi*mid, mid*hi, about 2^-15 of the absolute product sum - far inside the bound
// qsa_select_wmma_parity holds the scorer to; on the 890M the six products ran slower than the FP32 tiled scorer (32K
// context, 2,048 queries: 12.8 against 10.1 ms)
constexpr int WQT = 16, WITER = 4, WMMA_QS = IDX_DIM + 8, WWG = 128;   // WWG: the work-group (1, 128)
#if STRATA_AMD_WMMA
inline void split3_bf16(float x, uint16_t& hi, uint16_t& mid, uint16_t& lo) {
    const uint32_t h = sycl::bit_cast<uint32_t>(x) & 0xffff0000u;
    const float r1 = x - sycl::bit_cast<float>(h);
    const uint32_t m = sycl::bit_cast<uint32_t>(r1) & 0xffff0000u;
    const uint32_t l = sycl::bit_cast<uint32_t>(r1 - sycl::bit_cast<float>(m)) & 0xffff0000u;
    hi = static_cast<uint16_t>(h >> 16);
    mid = static_cast<uint16_t>(m >> 16);
    lo = static_cast<uint16_t>(l >> 16);
}
#endif

template<int P>
struct BlockScoresWmmaKernel {
    static_assert(P == 2 || P == 3, "the bf16 pieces of each operand: hi and mid, or hi, mid and lo");
    const float* pooled;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    float* out;
    sycl::local_accessor<uint16_t, 1> sq;   // [P][IDX_HEADS][WQT][WMMA_QS]: hi / mid (/ lo), head, query, dim
    sycl::local_accessor<int, 1> s_nbid;

    [[sycl::reqd_work_group_size(1, 128), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const sycl::sub_group sg = it.get_sub_group();
        const int t = int(it.get_local_id(1)), lane = int(sg.get_local_linear_id()), warp = t >> 5;
        const int l16 = lane & 15, g = lane >> 4;
        const int64_t q0 = int64_t(it.get_group(0)) * WQT;
        auto sq_at = [&](int p, int hd, int qr, int d) -> uint16_t& {
            return sq[(((size_t) p * IDX_HEADS + (size_t) hd) * WQT + (size_t) qr) * WMMA_QS + (size_t) d];
        };
        for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
            const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            const int qr = row / IDX_HEADS, hd = row % IDX_HEADS;
            sycl::float4 v(0.0f);
            if (q0 + qr < nq)
                v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM +
                                                           (int64_t) hd * IDX_DIM + (int64_t) c * 4);
            const float x[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t hb, mb, lb;
                split3_bf16(x[j], hb, mb, lb);
                sq_at(0, hd, qr, c * 4 + j) = hb;
                sq_at(1, hd, qr, c * 4 + j) = mb;
                if constexpr (P == 3) sq_at(2, hd, qr, c * 4 + j) = lb;
            }
        }
        if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
        sycl::group_barrier(it.get_group());
        int hi_nbid = 0;
#pragma unroll
        for (int i = 0; i < WQT; ++i) hi_nbid = hi_nbid > s_nbid[i] ? hi_nbid : s_nbid[i];
        const int64_t qi = q0 + l16;
        const int nb_q = s_nbid[l16];
        for (int iter = 0; iter < WITER; ++iter) {
            const int64_t b0 = (((int64_t) it.get_group(1) * WITER + iter) * 4 + warp) * 16;
            if (b0 >= reach || b0 >= hi_nbid) break;
            const int64_t row = b0 + l16;
            const bool rv = row < hi_nbid && row < max_blocks;
            const float* kp = pooled + (rv ? row : 0) * IDX_DIM + g * xe::wmma::KOFF;
            xe::wmma::C acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
            for (int hd = 0; hd < IDX_HEADS; ++hd) {
                xe::wmma::fill(sg, acc[hd], 0.0f);
                xe::wmma::fill(sg, cor[hd], 0.0f);
            }
#pragma unroll 2
            for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
                xe::wmma::A<uint16_t> Ah, Am, Al;
#pragma unroll
                for (int j = 0; j < xe::wmma::KN / 4; ++j) {
                    sycl::float4 kv(0.0f);
                    if (rv) kv = *reinterpret_cast<const sycl::float4*>(kp + kk * 16 + 4 * j);
                    const float xv[4] = {kv.x(), kv.y(), kv.z(), kv.w()};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        uint16_t hb, mb, lb;
                        split3_bf16(xv[e], hb, mb, lb);
                        Ah.v[4 * j + e] = sycl::bit_cast<short>(hb);
                        Am.v[4 * j + e] = sycl::bit_cast<short>(mb);
                        if constexpr (P == 3) Al.v[4 * j + e] = sycl::bit_cast<short>(lb);
                    }
                }
#pragma unroll
                for (int hd = 0; hd < IDX_HEADS; ++hd) {
                    xe::wmma::Bc<uint16_t> Bh, Bm, Bl;
                    const size_t base0 = (((size_t) 0 * IDX_HEADS + (size_t) hd) * WQT + (size_t) l16) * WMMA_QS +
                                         (size_t) (kk * 16 + g * xe::wmma::KOFF);
                    const size_t base1 = base0 + (size_t) IDX_HEADS * WQT * WMMA_QS;
                    std::memcpy(&Bh.v, &sq[base0], sizeof(Bh.v));
                    std::memcpy(&Bm.v, &sq[base1], sizeof(Bm.v));
                    if constexpr (P == 3) {
                        const size_t base2 = base1 + (size_t) IDX_HEADS * WQT * WMMA_QS;
                        std::memcpy(&Bl.v, &sq[base2], sizeof(Bl.v));
                        xe::wmma::mad<uint16_t>(sg, cor[hd], Al, Bh, cor[hd]);
                        xe::wmma::mad<uint16_t>(sg, cor[hd], Ah, Bl, cor[hd]);
                        xe::wmma::mad<uint16_t>(sg, cor[hd], Am, Bm, cor[hd]);
                    }
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Ah, Bm, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Am, Bh, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, acc[hd], Ah, Bh, acc[hd]);
                }
            }
            if (qi < nq) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t b = b0 + xe::wmma::row_of(g, i);
                    if (b >= nb_q || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int hd = 0; hd < IDX_HEADS; ++hd) {
                        const float d = acc[hd].v[i] + cor[hd].v[i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
#else
        (void) it;
#endif
    }
};

template<int P>
sycl::event block_scores_wmma(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, int64_t reach, float* out) {
    constexpr int64_t kBlocksPerGroup = (int64_t) WITER * 4 * 16;
    const size_t gb = (size_t) ((reach + kBlocksPerGroup - 1) / kBlocksPerGroup);
    const size_t gq = (size_t) ((nq + WQT - 1) / WQT);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> sq(sycl::range<1>((size_t) P * IDX_HEADS * WQT * WMMA_QS), h);
        sycl::local_accessor<int, 1> s_nbid(sycl::range<1>(WQT), h);
        h.parallel_for(sycl::nd_range<2>({gq, gb * WWG}, {1, (size_t) WWG}),
                       BlockScoresWmmaKernel<P>{pooled, q_idx, steps, nq, max_blocks, reach, out, sq, s_nbid});
    });
}

// XeStrata-890M: the same scores in one FP16 product a head on the matrix cores (after the original XeStrata's
// BlockScoresBf16WmKernel, 28e40c414, which rounds to BF16; FP16 has the same rate here and three more bits).  Each
// operand is rounded once, to 11 bits, inside the bound qsa_select_wmma_parity holds the scorers to; the six- and
// three-product forms above keep FP32's accuracy and are no faster than the FP32 tiled scorer on an integrated GPU.  The
// keys come converted (qsa_select_keys_f16: once a chunk, half the bytes for every query tile that reads them), the
// queries are converted a batch.  A work-group: 32 queries x 4 heads by 64 blocks, K = 128 in two halves of 64, one
// loaded while the other is multiplied.  The query rows are laid out so that a lane's eight elements of a tile are two
// queries' four heads: the relu and the sum need no shuffle.  Block tiles are the outer range, so that the query tiles
// running together share a key tile in the L2.
struct BlockScoresF16Kernel {
    static constexpr int WGM = 4, WGN = 2, SGM = 2, SGN = 2, WG = WGM * WGN * WARP;   // sub-groups, tiles of each
    static constexpr int BM = WGM * SGM * 16, BN = WGN * SGN * 16, BK = 64, QT = BM / IDX_HEADS;
    static constexpr size_t A_HALVES = (size_t) BM * BK, STAGE = A_HALVES + (size_t) BN * BK;
    static constexpr size_t LOCAL_V4 = (2 * STAGE * sizeof(uint16_t) + (size_t) QT * sizeof(int32_t)) / 16;
    using V8 = sycl::vec<uint16_t, 8>;
    const uint16_t* keys = nullptr;
    const uint16_t* queries = nullptr;
    const int32_t* steps = nullptr;
    int64_t nq = 0, max_blocks = 0, reach = 0;
    float* out = nullptr;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const int64_t b0 = (int64_t) it.get_group(0) * BN, q0 = (int64_t) it.get_group(1) * QT;
        const int64_t last_block = steps[(sycl::min(q0 + QT, nq) - 1) * kStepCount + kStepNBid];
        if (b0 >= last_block) return;                  // n_bid rises with the position: nothing for the whole group
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const uint32_t item = (uint32_t) it.get_local_id(1), lane = item % (uint32_t) WARP;
        const int tid = (int) item, sg_id = tid / WARP;
        const int sg_m = sg_id / WGN, sg_n = sg_id % WGN;
        auto* sm = reinterpret_cast<uint16_t*>(smem.get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_nbid = reinterpret_cast<int32_t*>(sm + 2 * STAGE);
        if (tid < QT) s_nbid[tid] = q0 + tid < nq ? steps[(q0 + tid) * kStepCount + kStepNBid] : 0;

        const int64_t b_lim = sycl::min(reach, last_block);
        const int r0 = (int) (item >> 3u), c8 = (int) (item & 7u), sc = xe::wmma::swiz_chunk<BK>(r0, c8);
        // the query row a tile's row `rr` holds: rows that differ in a lane's element index only are one query's heads
        auto query_row = [](uint32_t rr) {
#if defined(__GFX12__)
            return (int) rr;                                                       // a lane's rows: 8 (l / 16) + e
#else
            return (int) (((rr & 1u) * 2u + (rr >> 3u)) * (uint32_t) IDX_HEADS + ((rr >> 1u) & 3u));   // 2 e + l / 16
#endif
        };
        auto load = [&](int k0, V8 (&av)[4], V8 (&bv)[2]) {
            const int64_t ko = k0 + (int64_t) c8 * 8;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t r = (uint32_t) (r0 + m * 32);
                const int row = (int) (r & ~15u) + query_row(r & 15u);
                av[m] = q0 + row / IDX_HEADS < nq
                            ? *reinterpret_cast<const V8*>(queries + (q0 * IDX_HEADS + row) * IDX_DIM + ko) : V8(0);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int64_t b = b0 + r0 + (int64_t) m * 32;
                bv[m] = b < b_lim ? *reinterpret_cast<const V8*>(keys + b * IDX_DIM + ko) : V8(0);
            }
        };
        auto put = [&](int stage, const V8 (&av)[4], const V8 (&bv)[2]) {
            uint16_t* a = sm + (size_t) stage * STAGE;
            uint16_t* b = a + A_HALVES;
#pragma unroll
            for (int m = 0; m < 4; ++m) *reinterpret_cast<V8*>(a + (size_t) ((r0 + m * 32) * BK + sc * 8)) = av[m];
#pragma unroll
            for (int m = 0; m < 2; ++m) *reinterpret_cast<V8*>(b + (size_t) ((r0 + m * 32) * BK + sc * 8)) = bv[m];
        };
        xe::wmma::C acc[SGM][SGN];
#pragma unroll
        for (int i = 0; i < SGM * SGN; ++i) xe::wmma::fill(sg, acc[i / SGN][i % SGN], 0.0f);
        auto multiply = [&](int stage) {
            const auto* a = reinterpret_cast<const sycl::half*>(sm + (size_t) stage * STAGE);
            const auto* b = a + A_HALVES;
#pragma unroll
            for (int k = 0; k < BK; k += 16) {
                xe::wmma::A<sycl::half> af[SGM];
#pragma unroll
                for (int m = 0; m < SGM; ++m)
                    xe::wmma::load_swiz<sycl::half, BK>(sg, af[m], a, (sg_m * SGM + m) * 16, k);
#pragma unroll
                for (int n = 0; n < SGN; ++n) {
                    xe::wmma::Bc<sycl::half> bf;
                    xe::wmma::load_swiz<sycl::half, BK>(sg, bf, b, (sg_n * SGN + n) * 16, k);
#pragma unroll
                    for (int m = 0; m < SGM; ++m) xe::wmma::mad(sg, acc[m][n], af[m], bf, acc[m][n]);
                }
            }
        };
        V8 av[4], bv[2];
        load(0, av, bv);
        put(0, av, bv);
        sycl::group_barrier(grp);
        load(BK, av, bv);
        multiply(0);
        put(1, av, bv);
        sycl::group_barrier(grp);
        multiply(1);
#pragma unroll
        for (int i = 0; i < SGM * SGN; ++i) {
            const int m = i / SGN, n = i % SGN;
            const int64_t b = b0 + (int64_t) (sg_n * SGN + n) * 16 + (lane & 15u);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int qi = (sg_m * SGM + m) * 4 + (int) (lane >> 4u) * 2 + p;
                if (b >= s_nbid[qi] || b >= max_blocks) continue;      // (0 past the batch's last query)
                float sum = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) sum += sycl::fmax(acc[m][n].v[p * IDX_HEADS + h], 0.0f);
                out[(q0 + qi) * max_blocks + b] = sum;
            }
        }
#else
        (void) it;
#endif
    }
};

// `n` values of FP32 rounded to FP16
void to_f16(sycl::queue& q, const float* from, uint16_t* to, size_t n) {
    constexpr size_t STEP = 8, GROUP = 256;
    const size_t items = (n + STEP - 1) / STEP;
    q.parallel_for(sycl::nd_range<1>((items + GROUP - 1) / GROUP * GROUP, GROUP), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id();
        if (i >= items) return;
        const sycl::float8 v = *reinterpret_cast<const sycl::float8*>(from + i * STEP);
        *reinterpret_cast<sycl::half8*>(to + i * STEP) = v.convert<sycl::half, sycl::rounding_mode::rte>();
    });
}

// The device's buffers of the FP16 scorer: the pooled keys and a batch of queries.
struct F16SelBuffers {
    uint16_t *keys = nullptr, *queries = nullptr;
    size_t keys_cap = 0, queries_cap = 0;
};
uint16_t* f16_sel_buffer(sycl::queue& q, bool keys, size_t halves) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, F16SelBuffers> bufs;
    std::lock_guard<std::mutex> lock(mu);
    F16SelBuffers& s = bufs[q.get_device()];
    uint16_t*& p = keys ? s.keys : s.queries;
    size_t& cap = keys ? s.keys_cap : s.queries_cap;
    if (cap < halves) {
        if (p != nullptr) {
            q.wait();
            sycl::free(p, q);
        }
        p = sycl::malloc_device<uint16_t>(halves, q);
        cap = p != nullptr ? halves : 0;
    }
    return p;
}

// the tail block (b == n_bid, the dead key) of every query, as the warp kernel computes it
sycl::event block_scores_tail(sycl::queue& q, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, float* scores) {
    return q.parallel_for(sycl::nd_range<1>((size_t) nq * WARP, WARP),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WARP), sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t qi = int64_t(it.get_group(0));
        const int32_t* st = steps + qi * kStepCount;
        const int64_t n_kv = st[kStepNKv], b = st[kStepNBid];
        if (b >= max_blocks) return;
        const int lane = int(sg.get_local_linear_id());
        const float* kp = dead + (ptrdiff_t) lane * 4;
        const float* qv = q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4;
        float score = 0.0f;
        for (int hh = 0; hh < IDX_HEADS; ++hh) {
            const float* q4 = qv + (ptrdiff_t) hh * IDX_DIM;
            float d = kp[0] * q4[0] + kp[1] * q4[1] + kp[2] * q4[2] + kp[3] * q4[3];
            for (int o = 16; o > 0; o >>= 1) d += strata_shfl_xor(sg, d, o);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            if (n_kv % R != 0) score += 1e9f;
            scores[qi * max_blocks + b] = score;
        }
    });
}
}  // namespace

static bool scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks, bool fast) {
    if (nq <= 0) return true;
    static const bool wmma_on = [] {   // STRATA_SELECT_WMMA=1 (opt-in): the WMMA scorer where it runs (gfx1150)
        const char* v = strata::env_get("SELECT_WMMA");
        return v != nullptr && (v[0] == '1' || v[0] == '3');
    }();
    if (wmma_on && qsa_block_scores_wmma(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks))
        return true;
    // no TF32 matrix scorer here (CUDA's mma.sync): the FP32 tiled one (a 38,738-token prompt on the B70 1,451 -> 1,536
    // tok/s, the RTX 4070 1,013 -> 1,057), or 3-split BF16 WMMA on RDNA3/4; STRATA_SELECT_SIMT=0: refused, and the
    // caller runs qsa_block_scores
    static const bool simt = [] {
        const char* v = strata::env_get("SELECT_SIMT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    static const int wmma_env = strata::env_auto("SELECT_WMMA");
    if (!simt || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    auto& q = queue_for(stream);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // XeStrata-890M: the automatic choice (STRATA_SELECT_WMMA unset) leaves an integrated GPU on the HIP backend on the
    // FP32 tiled scorer: on the 890M the six products ran slower than it (32K context, 2,048 queries: 12.8 against
    // 10.1 ms).  STRATA_SELECT_WMMA=1 still forces WMMA there (gfx1150: qsa_block_scores_wmma's three products, above)
    const sycl::device dev = q.get_device();
    const bool wmma_auto = !hip_igpu(dev);
    const bool use_wmma = wmma_env != 0 && xe::amd_wmma(dev) &&
                          dev.get_info<sycl::info::device::local_mem_size>() >=
                              sizeof(uint16_t) * 3 * IDX_HEADS * WQT * WMMA_QS + sizeof(int) * WQT &&
                          (wmma_env == 1 || (wmma_auto && reach * R >= 16384));
    if (use_wmma) block_scores_wmma<3>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else if (fast) block_scores_simt<true>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else block_scores_simt<false>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    finish(stream, block_scores_tail(q, dead, q_idx, steps, nq, max_blocks, scores), "qsa_block_scores (simt)");
    return true;
}

const uint16_t* qsa_select_keys_f16(const float* pooled, int64_t blocks, int64_t rows, const QsaShapes& s, void* stream) {
    if (blocks <= 0 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return nullptr;
    auto& q = queue_for(stream);
    static core::PerDevice<bool> per_device;
    const bool runs = per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        return xe::amd_wmma(d) &&
               d.get_info<sycl::info::device::local_mem_size>() >= BlockScoresF16Kernel::LOCAL_V4 * 16 &&
               xe::kernel_work_group<BlockScoresF16Kernel>(q) >= (size_t) BlockScoresF16Kernel::WG;
    });
    if (!runs) return nullptr;
    uint16_t* keys = f16_sel_buffer(q, true, (size_t) std::max(blocks, rows) * IDX_DIM);
    if (keys != nullptr) to_f16(q, pooled, keys, (size_t) blocks * IDX_DIM);
    return keys;
}

bool qsa_block_scores_f16(const uint16_t* keys, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                          int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    using K = BlockScoresF16Kernel;
    if (nq <= 0) return true;
    if (keys == nullptr || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    auto& q = queue_for(stream);
    const size_t values = (size_t) nq * IDX_HEADS * IDX_DIM;
    uint16_t* queries = f16_sel_buffer(q, false, values);
    if (queries == nullptr) return false;
    to_f16(q, q_idx, queries, values);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // A launch for each 512 queries: their rows (1 KiB each) stay in the L2 over all the block tiles.  890M (2 MiB of L2),
    // 2,048 queries over 131K cells: 9.6 ms, the same from 128 to 1,024 a launch, against 18.7 in one launch and 35.6 for
    // the FP32 tiled scorer (2026-12-25).
    constexpr int64_t band = 512;
    const size_t gb = (size_t) ((reach + K::BN - 1) / K::BN);
    for (int64_t at = 0; at < nq; at += band) {
        const int64_t n = std::min(band, nq - at);
        const size_t gq = (size_t) ((n + K::QT - 1) / K::QT);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::LOCAL_V4), h);
            h.parallel_for(sycl::nd_range<2>({gb, gq * K::WG}, {1, (size_t) K::WG}),
                           K{keys, queries + at * IDX_HEADS * IDX_DIM, steps + at * kStepCount, n, max_blocks, reach,
                             scores + at * max_blocks, smem});
        });
    }
    finish(stream, block_scores_tail(q, dead, q_idx, steps, nq, max_blocks, scores), "qsa_block_scores (f16)");
    return true;
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    return scores_tc(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, false);
}

bool qsa_block_scores_wmma(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                           int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                           int64_t active_blocks) {
    if (nq <= 0 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    auto& q = queue_for(stream);
    static core::PerDevice<bool> per_device;
    const bool dev_ok = per_device.get(q.get_device(), [&q] {
        const bool ok = xe::amd_gfx1150(q.get_device()) && xe::max_work_group(q) >= (size_t) WWG &&
                        q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                            (size_t) 3 * IDX_HEADS * WQT * WMMA_QS * 2 + 64;
        if (ok) std::fprintf(stderr, "qsa select: block scores on WMMA (bf16 pieces)\n");
        return ok;
    });
    if (!dev_ok) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const bool three = [] {   // STRATA_SELECT_WMMA=3: Strata-rdna3's three pieces (six products)
        const char* v = strata::env_get("SELECT_WMMA");
        return v != nullptr && v[0] == '3';
    }();
    if (three) block_scores_wmma<3>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else block_scores_wmma<2>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    finish(stream, block_scores_tail(q, dead, q_idx, steps, nq, max_blocks, scores), "qsa_block_scores (wmma)");
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if ((s.idx_block != R && s.idx_block != 1) || cap < qsa_selection_width(kTopkMaxCells, s))
        throw core::DeviceError("qsa_block_topk: unsupported geometry or cap");
    auto& q = queue_for(stream);
    const auto e = s.idx_block == 1 ? launch_topk_ref<1>(q, scores, steps, nq, max_blocks, cap, ids)
                                    : launch_topk_ref<R>(q, scores, steps, nq, max_blocks, cap, ids);
    finish(stream, e, "qsa_block_topk_ref");
}

// Whether the wide top-k's own kernel takes TK_T work-items on q's device.  The device's largest work-group is not
// enough (#35): on CUDA the kernel's registers bound it too - sm_90's code takes 67 a work-item, 68,608 for 1,024, past
// the 65,536 of a block, and a GPU newer than the package's newest code (an RTX 5090 running sm_90's PTX) gets what its
// driver compiles - so its launch failed with "Exceeded the number of registers available on the hardware".  Asked
// of the kernel itself (kernel_device_specific::work_group_size), once a device.
template <int BlockSize, bool Cached = false>
static bool topk_wide_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t threads = Cached ? TK_CACHED_T : TK_T;
    bool ok = xe::max_work_group(q) >= threads;
    if constexpr (Cached) {
        ok = ok && xe::has_sub_group(dev, WARP) &&
             dev.get_info<sycl::info::device::local_mem_size>() >=
                 ((threads / WARP) * (256 + 2) + 2) * sizeof(int);
    }
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkWideKernel<BlockSize, Cached>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 threads;
        } catch (const sycl::exception&) {
            ok = false;                                // not built for this device: the other kernel
        }
    }
    return fits.emplace(dev, ok).first->second;
}

template <int BlockSize, int MaxBlocks>
static bool topk_slm_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t slm_bytes =
        (static_cast<size_t>(MaxBlocks) + static_cast<size_t>(TK_SLM_T / WARP) * (256u + 2u) + 2u) * sizeof(int);
    bool ok = xe::max_work_group(q) >= TK_SLM_T && xe::has_sub_group(dev, WARP) &&
              dev.get_info<sycl::info::device::local_mem_size>() >= slm_bytes;
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkSlmKernel<BlockSize, MaxBlocks>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 TK_SLM_T;
        } catch (const sycl::exception&) {
            ok = false;
        }
    }
    return fits.emplace(dev, ok).first->second;
}

template <int BlockSize>
static bool topk_sample_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    bool ok = xe::max_work_group(q) >= TS_T && xe::has_sub_group(dev, WARP) &&
              dev.get_info<sycl::info::device::local_mem_size>() >=
                  ((size_t) TS_CAP * 2 + 256 + 4) * sizeof(int);
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkSampleKernel<BlockSize>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 TS_T;
        } catch (const sycl::exception&) {
            ok = false;
        }
    }
    return fits.emplace(dev, ok).first->second;
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream) {
    // STRATA_TOPK_OLD=1: the kernel with one shared histogram, which a device whose wide kernel takes no TK_T-item
    // work-group (topk_wide_fits) runs as well; the same ids
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    if (nq <= 0) return;
    if ((s.idx_block != R && s.idx_block != 1) || cap < qsa_selection_width(kTopkMaxCells, s))
        throw core::DeviceError("qsa_block_topk: unsupported geometry or cap");
    auto& q = queue_for(stream);
    const bool wide = !old && (s.idx_block == 1 ? topk_wide_fits<1>(q) : topk_wide_fits<R>(q));
    if (!wide) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (sample_on && s.idx_block == R && nq >= 16 &&
        max_blocks > static_cast<int64_t>(TK_CACHED_T) * TK_CACHED_ROUNDS && topk_sample_fits<R>(q)) {
        if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
            launch_topk_sample<R>(q, scores, steps, nq, max_blocks, cap, ids, fail);
            finish(stream, launch_topk_wide<R, false>(q, scores, steps, nq, max_blocks, cap, ids, fail),
                   "qsa_block_topk sample");
            return;
        }
    }
    const auto e = s.idx_block == 1 ? launch_topk_wide<1>(q, scores, steps, nq, max_blocks, cap, ids)
                                    : launch_topk_wide<R>(q, scores, steps, nq, max_blocks, cap, ids);
    finish(stream, e, "qsa_block_topk");
}

static void select_topk_prefill(sycl::queue& q, bool fast, bool old, bool sample_on, const float* scores,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                int64_t cap, const QsaShapes& s, int32_t* ids, void* stream) {
    if (fast && !old && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
        active_blocks <= TK_SLM_CAP_SM && topk_slm_fits<R, TK_SLM_CAP_SM>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_SM>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk slm4k");
    } else if (fast && !old && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
               active_blocks <= TK_SLM_CAP_LG && topk_slm_fits<R, TK_SLM_CAP_LG>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_LG>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk slm8k");
    } else if (fast && !old && sample_on && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
               active_blocks > TK_SLM_CAP_LG && topk_sample_fits<R>(q) && topk_wide_fits<R, false>(q)) {
        if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
            launch_topk_sample<R>(q, scores, steps, nq, max_blocks, cap, ids, fail);
            finish(stream, launch_topk_wide<R, false>(q, scores, steps, nq, max_blocks, cap, ids, fail),
                   "qsa_block_topk sample");
            return;
        }
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    } else {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    }
}

void qsa_select_prefill(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                        int64_t max_blocks, int64_t active_blocks, int64_t cap, const QsaShapes& s,
                        float* scores, int32_t* ids, void* stream, const uint16_t* keys_f16) {
    if (nq <= 0) return;
    // the score rows lie as far apart as the blocks this batch can reach need, not as the whole context's (256 KiB a row
    // at 262,144 cells, however short the prompt; upstream 513c633fe): `scores` is this function's own scratch
    static const bool compact = strata::env_auto("SELECT_STRIDE") != 0;
    if (compact && active_blocks > 0) max_blocks = std::min(max_blocks, (active_blocks + 63) / 64 * 64 + 64);
    static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    auto& q = queue_for(stream);
    const bool fast = enabled && nq >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                      q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                          sizeof(float) * (SM_QS + SM_KS) * SM_KC;
    if (!qsa_block_scores_f16(keys_f16, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks) &&
        !scores_tc(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, fast))
        qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
    select_topk_prefill(q, fast, old, sample_on, scores, steps, nq, max_blocks, active_blocks, cap, s, ids, stream);
}

void qsa_select_prefill_with_current(const float* pooled, const float* dead, const float* q_idx, int32_t* steps,
                                     int64_t nq, int64_t max_blocks, int64_t active_blocks, int64_t cap,
                                     const QsaShapes& s, float* scores, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (!stream || s.idx_block != R || s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX - R ||
        s.idx_top_k % R || cap < s.idx_top_k + R || !steps || !ids)
        throw core::DeviceError("qsa_select_prefill_with_current: unsupported geometry or cap");
    static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    auto& q = queue_for(stream);
    const bool fast = enabled && nq >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                      q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                          sizeof(float) * (SM_QS + SM_KS) * SM_KC;
    if (!scores_tc(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, fast))
        qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
    const int budget = (int) s.idx_top_k;
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepNKv];
        const int complete = n - n % R;
        st[kStepNKv] = complete;
        st[kStepWidth] = complete < budget ? complete : budget;
    });
    select_topk_prefill(q, fast, old, sample_on, scores, steps, nq, max_blocks, active_blocks, cap, s, ids, stream);
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepPos] + 1, complete = n - n % R;
        int width = st[kStepWidth];
        int32_t* out = ids + id[0] * cap;
        if (n != complete) {
            for (int cell = complete; cell < n; ++cell) out[width++] = cell;
        } else if (n > width && out[width - 1] != n - 1) {
            for (int cell = n - R; cell < n; ++cell) out[width++] = cell;
        }
        st[kStepNKv] = n;
        st[kStepWidth] = width;
    });
}

void qsa_block_topk_with_current(const float* scores, int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (!stream || s.idx_block != R || s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX - R ||
        s.idx_top_k % R || cap < s.idx_top_k + R || !steps || !ids)
        throw core::DeviceError("qsa_block_topk_with_current: unsupported geometry or cap");
    auto& q = queue_for(stream);
    const int budget = (int) s.idx_top_k;
    // Rank whole blocks only. The tail is unioned afterwards, so even an arbitrarily large block score cannot
    // displace a tail cell. kStepPos keeps n_kv - 1 while the top-k reads the temporary complete-cell count.
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepNKv];
        const int complete = n - n % R;
        st[kStepNKv] = complete;
        st[kStepWidth] = complete < budget ? complete : budget;
    });
    if (active_blocks > 0 && nq >= 16) {
        static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
        static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
        static const bool old = strata::env_get("TOPK_OLD") != nullptr;
        const bool fast = enabled && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T;
        select_topk_prefill(q, fast, old, sample_on, scores, steps, nq, max_blocks, active_blocks, cap, s, ids, stream);
    } else {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    }
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepPos] + 1, complete = n - n % R;
        int width = st[kStepWidth];
        int32_t* out = ids + id[0] * cap;
        if (n != complete) {
            for (int cell = complete; cell < n; ++cell) out[width++] = cell;
        } else if (n > width && out[width - 1] != n - 1) {
            for (int cell = n - R; cell < n; ++cell) out[width++] = cell;
        }
        st[kStepNKv] = n;
        st[kStepWidth] = width;
    });
}

void qsa_pool_preproj_f16(const float* in_k, const float* tail, const int32_t* new_src, uint16_t* kmean16,
                          int n_new, int n_embd, int n_full, int full_idx, int idx_block, void* stream) {
    if (n_new <= 0 || n_embd <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t d_blocks = (size_t) ((n_embd + kWg - 1) / kWg);
    const float inv_b = 1.0f / (float) idx_block;
    auto* km = reinterpret_cast<sycl::half*>(kmean16);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_new, d_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int j = (int) it.get_group(0);
            const int d = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (d >= n_embd) return;
            float acc = 0.0f;
            for (int t = 0; t < idx_block; ++t) {
                const int r = new_src[(size_t) j * (size_t) idx_block + (size_t) t];
                if (r >= 0) {
                    acc += in_k[(size_t) r * (size_t) n_embd + d];
                } else {
                    const int idx = -1 - r;
                    const int sl = idx / idx_block, qq = idx % idx_block;
                    acc += tail[(((size_t) sl * (size_t) n_full + (size_t) full_idx) * (size_t) idx_block +
                                 (size_t) qq) *
                                    (size_t) n_embd +
                                d];
                }
            }
            km[(size_t) j * (size_t) n_embd + d] = (sycl::half) (acc * inv_b);
        });
    finish(stream, ev, "qsa_pool_preproj_f16");
}

void qsa_tail_scatter(const float* in_k, const int32_t* tail_row, const int32_t* tail_dst, float* tail,
                      int n_tail, int n_embd, int n_full, int full_idx, int idx_block, void* stream) {
    if (n_tail <= 0 || n_embd <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t d_blocks = (size_t) ((n_embd + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tail, d_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int j = (int) it.get_group(0);
            const int d = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (d >= n_embd) return;
            const int td = tail_dst[j];
            const int sl = td / idx_block, qq = td % idx_block;
            tail[(((size_t) sl * (size_t) n_full + (size_t) full_idx) * (size_t) idx_block + (size_t) qq) *
                     (size_t) n_embd +
                 d] = in_k[(size_t) tail_row[j] * (size_t) n_embd + d];
        });
    finish(stream, ev, "qsa_tail_scatter");
}

void qsa_rmsnorm_scatter_blocks(const float* kraw, const float* k_norm, const int32_t* new_dst, float* k_comp,
                                int n_new, int d_idx, int n_full, int full_idx, int max_blocks, float eps,
                                void* stream) {
    if (n_new <= 0 || d_idx <= 0) return;
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_new * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const int j = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* src = kraw + (size_t) j * (size_t) d_idx;
            float ss = 0.0f;
            for (int d = tid; d < d_idx; d += kWg) ss = sycl::fma(src[d], src[d], ss);
            const float inv =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) d_idx + eps);
            const int sb = new_dst[j], s = sb / max_blocks, b = sb % max_blocks;
            float* dst = k_comp + (((size_t) s * (size_t) n_full + (size_t) full_idx) * (size_t) max_blocks +
                                   (size_t) b) *
                                      (size_t) d_idx;
            for (int d = tid; d < d_idx; d += kWg) dst[d] = src[d] * inv * k_norm[d];
        });
    finish(stream, ev, "qsa_rmsnorm_scatter_blocks");
}

void qsa_rmsnorm_heads_inplace(float* qraw, const float* q_norm, int n_rows, int d_idx, float eps, void* stream,
                               const float* w_head, int h_idx, float extra_scale) {
    if (n_rows <= 0 || d_idx <= 0) return;
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_rows * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            float* p = qraw + (size_t) row * (size_t) d_idx;
            float ss = 0.0f;
            for (int d = tid; d < d_idx; d += kWg) ss = sycl::fma(p[d], p[d], ss);
            const float inv =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) d_idx + eps);
            sycl::group_barrier(it.get_group());
            const float head_sc = (w_head != nullptr && h_idx > 0) ? (w_head[row % h_idx] * extra_scale) : extra_scale;
            if (head_sc != 1.0f) {
                for (int d = tid; d < d_idx; d += kWg) p[d] = p[d] * inv * q_norm[d] * head_sc;
            } else {
                for (int d = tid; d < d_idx; d += kWg) p[d] = p[d] * inv * q_norm[d];
            }
        });
    finish(stream, ev, "qsa_rmsnorm_heads_inplace");
}

void qsa_weighted_block_scores(const float* k_comp, const float* q_idx, const float* w_head, const int32_t* steps,
                               const int32_t* q_slot, const uint8_t* use, int M, int n_full, int full_idx,
                               int max_blocks, int h_idx, int d_idx, int idx_block, int sink_blocks, int local_blocks,
                               float* scores, void* stream) {
    if (M <= 0 || max_blocks <= 0 || h_idx <= 0 || d_idx <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t b_groups = (size_t) ((max_blocks + kWg - 1) / kWg);
    const float scale = 1.0f / std::sqrt((float) d_idx);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) M, b_groups * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int m = (int) it.get_group(0);
            const int b = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (b >= max_blocks) return;
            const int n_bid = steps[(size_t) m * kStepCount + kStepNKv] / idx_block;
            float v = -1.0f;
            if (b < n_bid && (use == nullptr || use[m] != 0)) {
                if (b < sink_blocks || b >= n_bid - local_blocks) {
                    v = 1e6f;
                } else {
                    const float* kp =
                        k_comp + (((size_t) q_slot[m] * (size_t) n_full + (size_t) full_idx) * (size_t) max_blocks +
                                  (size_t) b) *
                                     (size_t) d_idx;
                    v = 0.0f;
                    for (int h = 0; h < h_idx; ++h) {
                        const float* qp = q_idx + ((size_t) m * (size_t) h_idx + (size_t) h) * (size_t) d_idx;
                        float d = 0.0f;
                        for (int t = 0; t < d_idx; ++t) d = sycl::fma(qp[t], kp[t], d);
                        const float wh = w_head != nullptr ? w_head[h] : 1.0f;
                        v = sycl::fma(wh, sycl::fmax(d * scale, 0.0f), v);
                    }
                }
            }
            scores[(size_t) m * (size_t) max_blocks + (size_t) b] = v;
        });
    finish(stream, ev, "qsa_weighted_block_scores");
}

}  // namespace strata::kernels
