// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include <cstdint>

namespace strata::kernels {
// Pinned CUDA weighted-reduction contract for one token, k in [1, 15].
// The backend fuses k=2..15; k=1 is its ordinary multiply/contiguous/add path.
// parts: k contiguous F32 rows of n_embd; weights: k F32 values. The first
// product rounds to F32, following products accumulate with FMA in expert order,
// and optional shared is added once afterward. Shared is not router weighted.
// Requires a nonnull ordered stream and disjoint output. No allocation or sync.
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream);
/// n_tok rows (parts [n,k,N], weights [n,k], shared/output [n,N]) in one launch, each as the single call.
/// `shared_gate` (n_tok raw gates): the shared rows are scaled by their gate's sigmoid here, as shared_expert_multi's
/// last step would have (upstream b08cf3e1: the same bits, one launch fewer).
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const float* shared_gate = nullptr,
                              const int32_t* slot = nullptr, bool add_out = false);
/// native_moe_combine_multi with moe_hit_add folded in (upstream a9917a55's STRATA_FUSE_HITS): the entries listed in
/// dst[0, *count) (entry = token * k + expert, at most n_tok * k of them) read parts + hits, as the add moe_hit_add makes
/// in place would leave them; the same bits, one launch fewer.  STRATA_FUSE_HITS=0: the two launches.
/// `parts` nullptr: every part is zero and none is read (the window whose experts are all resident has no CPU share);
/// an entry is then 0.0f + its hit row, or zero, the bits the zero-filled parts gave.
/// `tail_comp` (n_embd, or null; XeStrata-890M): native_moe_tail_comp(output, weights, tail_comp, tail_slot, ...) in the
/// same launch, the same bits.
bool native_moe_fuse_hits();
void native_moe_combine_multi_hits(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                   const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                   int n_tok, void* stream, const float* shared_gate = nullptr,
                                   const float* tail_comp = nullptr, bool tail_slot = false);
/// XeStrata-890M, XESTRATA_TAIL_COMP (opt-in, changes the output; upstream 6f3b0b375's tail_comp): a pick the plan left
/// out has its weight negated (ResidentTail::mark).  output[t] += s(t) * comp, s(t) the sum of token t's left-out
/// weights (comp: the layer's mean left-out output a unit of weight), or with `by_slot` their number (comp: the mean
/// weighted output a left-out pick, upstream's form).
void native_moe_tail_comp(float* output, const float* weights, const float* comp, bool by_slot, int64_t n_embd,
                          int64_t k, int n_tok, void* stream);
/// XeStrata-890M, XESTRATA_TAIL_CALIB: what a layer's tail_comp is made from.  Over the n_tok tokens' picks of rank
/// `kmin` or later with a weight above 0 and at most `tau` (none left out of the plan): `acc` (device, 2 x (n_embd + 2):
/// the sums, then their rounding errors by TwoSum) gains the sum of weight * hits row (n_embd), the weights' sum and the
/// picks' number.
void native_moe_tail_calib(const float* hits, const float* weights, int64_t n_embd, int64_t k, int n_tok, int kmin,
                           float tau, float* acc, void* stream);
}
