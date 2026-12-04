// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/spec_prob_parity.cpp - STRATA_SPEC_PROB's verifier (sample_tokens_spec, core/spec_prob.hpp) keeps the
// target's distribution: whatever the drafter's q, every judged row's token follows p, the chain's distribution.
//
// A window of T rows over the same logits: row 0's draft is drawn from a q list that differs from p (it moves mass
// to the tail and puts some on a token p never emits), row 1's is a point mass (no list), row T - 1 has no draft
// (the plain sample).  Each trial draws its drafts on the host and runs the window at its own Philox counter; the
// rows' token counts are compared with p by chi-square.  Controls: the drafts themselves (distributed as q) must
// fail the same test, and p from the plain sampler (sample_tokens) must pass it.
//
// The drafter's q over the sketch's candidates (spec_draft_sample's cand, XESTRATA_DRAFT_PENALTY): with the penalties
// its list must be the chain over the candidates' penalised logits, computed here; without them, over the logits.
//
// With XESTRATA_SPEC_PROB_LENIENCE=l (the ctest spec_prob_parity_lenience) the judged rows must follow the approximate
// law spec_lenience's comment gives instead of p, and the kept share sum min(q, p / l); at l = 1 the law is p.
#include "strata/kernels/sampler.hpp"
#include "strata/core/spec_prob.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

using strata::kernels::SamplerParams;

// the chain's kept list and its probabilities (top_k by value then id, top_p, temperature), as the sampler builds it
std::vector<std::pair<int, double>> chain(const std::vector<float>& l, const SamplerParams& p) {
    std::vector<int> ids(l.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int) i;
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return l[(size_t) a] > l[(size_t) b]; });
    ids.resize((size_t) p.top_k);
    const double mx = l[(size_t) ids[0]];
    double sum = 0;
    for (int id : ids) sum += std::exp(l[(size_t) id] - mx);
    size_t cut = ids.size();
    double cum = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        cum += std::exp(l[(size_t) ids[i]] - mx) / sum;
        if (cum >= p.top_p) { cut = i + 1; break; }
    }
    ids.resize(cut);
    const double inv_t = 1.0 / p.temperature;
    double s2 = 0;
    for (int id : ids) s2 += std::exp((l[(size_t) id] - mx) * inv_t);
    std::vector<std::pair<int, double>> out;
    for (int id : ids) out.push_back({id, std::exp((l[(size_t) id] - mx) * inv_t) / s2});
    return out;
}

// chi-square of `counts` (n draws) against `p`; tokens outside p's support count as an immediate failure
bool chi2_ok(const std::map<int, long>& counts, const std::vector<std::pair<int, double>>& p, long n, const char* what) {
    double x2 = 0;
    int dof = -1;
    long outside = 0;
    std::map<int, double> pm;
    for (auto& [id, pr] : p) pm[id] = pr;
    for (auto& [id, c] : counts)
        if (!pm.count(id)) outside += c;
    double rest_e = 0, rest_o = 0;
    for (auto& [id, pr] : p) {
        const double e = pr * (double) n;
        const double o = counts.count(id) ? (double) counts.at(id) : 0.0;
        if (e < 5) { rest_e += e; rest_o += o; continue; }
        x2 += (o - e) * (o - e) / e;
        ++dof;
    }
    if (rest_e >= 5) { x2 += (rest_o - rest_e) * (rest_o - rest_e) / rest_e; ++dof; }
    // the 99.9% point of chi-square with dof degrees of freedom (Wilson-Hilferty)
    const double z = 3.0902, k = dof > 0 ? dof : 1;
    const double crit = k * std::pow(1.0 - 2.0 / (9.0 * k) + z * std::sqrt(2.0 / (9.0 * k)), 3.0);
    const bool ok = outside == 0 && x2 <= crit;
    std::printf("  %-34s chi2 %8.1f (dof %d, 99.9%% %6.1f), outside p %ld: %s\n", what, x2, dof, crit, outside,
                ok ? "follows p" : "differs from p");
    return ok;
}

// spec_draft_sample over candidates of a draft vocabulary: the list, its ids and the draft against the host's chain
bool draft_penalties_ok(strata::parity::Device& dev) {
    using namespace strata;
    constexpr int NSUB = 8192, NCAND = 256, CAP = 128, J = 2, SLOTS = CAP + 8;
    std::mt19937 rng(23);  // NOLINT(bugprone-random-generator-seed): reproducible inputs.
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> l((size_t) NCAND);
    for (auto& v : l) v = nd(rng);
    std::vector<int32_t> cand((size_t) NCAND), sub((size_t) NSUB);
    for (int i = 0; i < NSUB; ++i) sub[(size_t) i] = 3 * i + 5;
    for (int i = 0; i < NCAND; ++i) cand[(size_t) i] = i * 32 + (i * 7) % 32;
    auto token = [&](int i) { return sub[(size_t) cand[(size_t) i]]; };
    SamplerParams sp;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.temperature = 0.8f;
    sp.seed = 77;
    sp.penalty_last_n = 64;
    sp.penalty_repeat = 1.1f;
    sp.penalty_freq = 0.2f;
    sp.penalty_present = 1.5f;
    // the window ring[CAP + J - 64, CAP + J): the best candidates once to three times, unused slots, tokens no candidate
    // has; the best candidate of all outside the window too, where nothing may count
    std::vector<int> order((size_t) NCAND);
    for (int i = 0; i < NCAND; ++i) order[(size_t) i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[(size_t) a] > l[(size_t) b]; });
    std::vector<int32_t> ring((size_t) SLOTS, token(order[0]));
    const int from = CAP + J - sp.penalty_last_n;
    for (int i = from; i < CAP + J; ++i) ring[(size_t) i] = i < from + 10 ? -1 : 4 + 3 * i;   // 3 * x + 4: in no list
    std::vector<float> pen = l;
    int at = CAP + J - 1;
    for (int r = 1; r < 24; r += 2)
        for (int n = 0; n < 1 + r % 3; ++n) ring[(size_t) at--] = token(order[(size_t) r]);
    for (int i = 0; i < NCAND; ++i) {
        int count = 0;
        for (int w = from; w < CAP + J; ++w) count += ring[(size_t) w] == token(i);
        if (count == 0) continue;
        float& v = pen[(size_t) i];
        v = v <= 0.0f ? v * sp.penalty_repeat : v / sp.penalty_repeat;
        v -= (float) count * sp.penalty_freq + sp.penalty_present;
    }
    float* d_l = dev.alloc<float>(NCAND);
    const int32_t *d_cand = dev.upload(cand), *d_sub = dev.upload(sub);
    const SamplerParams* d_sp = dev.upload(std::vector<SamplerParams>{sp});
    int32_t* d_ring = dev.alloc<int32_t>(SLOTS);
    const int32_t* d_step = dev.upload(std::vector<int32_t>{365, 366, 91, 366});
    void* scratch = dev.alloc<unsigned char>(kernels::coupled_draft_scratch_bytes(NCAND));
    int32_t* d_id = dev.alloc<int32_t>(1);
    float* d_prob = dev.alloc<float>(1);
    int32_t* d_rows = dev.alloc<int32_t>((size_t) (J + 1) * core::kSpecQStride);
    bool ok = true;
    for (const bool on : {true, false}) {
        parity::copy_in(d_l, l.data(), l.size());
        parity::copy_in(d_ring, ring.data(), ring.size());
        kernels::spec_draft_sample(d_l, NCAND, d_sub, nullptr, 3 * NSUB + 5, d_sp, d_ring, CAP, J, d_step, scratch, d_id,
                                   d_prob, d_rows, parity::stream(), d_cand, on);
        std::vector<int32_t> row((size_t) core::kSpecQStride), got_ring((size_t) SLOTS);
        int32_t id = -1;
        float top = 0.0f;
        parity::copy_out(row.data(), d_rows + (size_t) J * core::kSpecQStride, row.size());
        parity::copy_out(got_ring.data(), d_ring, got_ring.size());
        parity::copy_out(&id, d_id, 1);
        parity::copy_out(&top, d_prob, 1);
        const auto want = chain(on ? pen : l, sp);
        int bad = 0;
        bool drawn = false;
        for (size_t i = 0; i < (size_t) core::kSpecQEntries; ++i) {
            float q;
            std::memcpy(&q, &row[(size_t) core::kSpecQEntries + i], 4);
            if (i >= want.size()) {
                bad += row[i] != -1;
                continue;
            }
            bad += row[i] != token(want[i].first) || std::fabs((double) q - want[i].second) > 1e-5;
            drawn = drawn || row[i] == id;
        }
        const bool good = bad == 0 && drawn && got_ring[(size_t) CAP + J] == id &&
                          std::fabs((double) top - want[0].second) <= 1e-5;
        std::printf("  q over the candidates, penalties %-3s (%zu tokens, top %.4f): %s\n", on ? "on" : "off", want.size(),
                    (double) top, good ? "the host's chain" : "differs from the host's chain");
        ok = ok && good;
    }
    // the argmax drafts' form: the penalised logits themselves, and the token's slot in the ring
    parity::copy_in(d_l, l.data(), l.size());
    parity::copy_in(d_ring, ring.data(), ring.size());
    kernels::draft_cand_penalties(d_l, NCAND, d_sub, d_cand, d_sp, d_ring, CAP, J, parity::stream());
    const int32_t mark = 12345;
    parity::copy_in(d_id, &mark, 1);
    kernels::draft_history_put(d_id, d_ring, CAP, J + 1, parity::stream());
    std::vector<float> got((size_t) NCAND);
    std::vector<int32_t> got_ring((size_t) SLOTS);
    parity::copy_out(got.data(), d_l, got.size());
    parity::copy_out(got_ring.data(), d_ring, got_ring.size());
    int bad = got_ring[(size_t) CAP + J + 1] != mark;
    for (int i = 0; i < NCAND; ++i) bad += std::fabs(got[(size_t) i] - pen[(size_t) i]) > 1e-5f;
    std::printf("  the candidates' penalised logits: %s\n", bad == 0 ? "the host's" : "differ from the host's");
    return ok && bad == 0;
}

}  // namespace

int main() {
    using namespace strata;
    constexpr int NV = 6000, T = 3, TRIALS = 40000;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> row((size_t) NV);
    for (auto& v : row) v = nd(rng);
    std::vector<float> logits((size_t) T * NV);
    for (int t = 0; t < T; ++t) std::copy(row.begin(), row.end(), logits.begin() + (size_t) t * NV);
    SamplerParams sp;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.temperature = 0.8f;
    sp.seed = 1234;
    const auto P = chain(row, sp);
    // q: p's list with the probabilities reversed (mass moved to the tail) and a token outside p's support
    std::vector<std::pair<int, double>> Q;
    {
        double s = 0;
        for (size_t i = 0; i < P.size(); ++i) { Q.push_back({P[i].first, P[P.size() - 1 - i].second}); s += Q.back().second; }
        int outsider = 0;
        while (std::any_of(P.begin(), P.end(), [&](auto& e) { return e.first == outsider; })) ++outsider;
        Q.push_back({outsider, 0.1});
        s += 0.1;
        for (auto& e : Q) e.second /= s;
    }
    std::vector<int32_t> qrow(core::kSpecQStride, -1);
    for (size_t i = 0; i < Q.size(); ++i) {
        qrow[i] = Q[i].first;
        const float f = (float) Q[i].second;
        std::memcpy(&qrow[core::kSpecQEntries + i], &f, 4);
    }
    for (size_t i = Q.size(); i < (size_t) core::kSpecQEntries; ++i) { const float z = 0; std::memcpy(&qrow[core::kSpecQEntries + i], &z, 4); }

    parity::Device dev;
    float* d_logits = dev.upload(logits);
    int32_t* d_q = dev.upload(qrow);
    int32_t* d_tok = dev.alloc<int32_t>(T);
    int* d_out = dev.alloc<int>(T);
    std::vector<double> qw, pw;
    for (auto& e : Q) qw.push_back(e.second);
    for (auto& e : P) pw.push_back(e.second);
    std::discrete_distribution<int> qd(qw.begin(), qw.end()), pd(pw.begin(), pw.end());
    std::map<int, long> rows[T], drafts, plain;
    long kept = 0;
    std::vector<int32_t> dt(T - 1);
    std::vector<int> out(T);
    for (int n = 0; n < TRIALS; ++n) {
        dt[0] = Q[(size_t) qd(rng)].first;   // drawn from q
        dt[1] = P[(size_t) pd(rng)].first;   // a point-mass draft (a lookup's): any token, here one from p
        ++drafts[dt[0]];
        parity::copy_in(d_tok, dt.data(), dt.size());
        SamplerParams s = sp;
        s.counter = (uint64_t) n * 64;
        if (!kernels::sample_tokens_spec(d_logits, T, NV, nullptr, 0, s, d_tok, d_q, 1, d_out, parity::stream())) {
            std::printf("spec_prob_parity: the split sampler cannot run here\n");
            return 1;
        }
        parity::copy_out(out.data(), d_out, T);
        for (int t = 0; t < T; ++t) ++rows[t][out[(size_t) t]];
        kept += out[0] == dt[0];
        if (n < 4000) {   // control: the plain sampler at the same counters
            kernels::sample_tokens(d_logits, 1, NV, nullptr, 0, s, d_out, parity::stream());
            parity::copy_out(out.data(), d_out, 1);
            ++plain[out[0]];
        }
    }
    const double l = core::spec_lenience();
    double accept = 0, left = 0;   // the expected acceptance sum min(q, p / l), and sum (p - q)+
    auto q_of = [&](int id) {
        for (auto& [qi, qp] : Q)
            if (qi == id) return qp;
        return 0.0;
    };
    for (auto& [id, pr] : P) {
        accept += std::min(q_of(id), pr / l);
        left += std::max(0.0, pr - q_of(id));
    }
    // row 0's law, and row 1's (its drafts drawn from p, kept with min(1, p / l), else p without the draft)
    std::vector<std::pair<int, double>> L0 = P, L1 = P;
    for (auto& [id, pr] : L0)
        pr = std::min(q_of(id), pr / l) + (1.0 - accept) * std::max(0.0, pr - q_of(id)) / left;
    for (size_t x = 0; x < P.size(); ++x) {
        double s = P[x].second * std::min(1.0, P[x].second / l);
        for (size_t d = 0; d < P.size(); ++d)
            if (d != x) s += P[d].second * (1.0 - std::min(1.0, P[d].second / l)) * P[x].second / (1.0 - P[d].second);
        L1[x].second = s;
    }
    std::printf("spec_prob_parity: %d windows, %zu tokens in p, lenience %.3f, row 0 kept its q draft %.3f (min(q, p / l) "
                "sums to %.3f)\n", TRIALS, P.size(), l, (double) kept / TRIALS, accept);
    bool ok = chi2_ok(rows[0], L0, TRIALS, "row 0 (q draft)");
    ok = chi2_ok(rows[1], L1, TRIALS, "row 1 (point-mass draft)") && ok;
    ok = chi2_ok(rows[2], P, TRIALS, "row 2 (no draft)") && ok;
    ok = chi2_ok(plain, P, 4000, "control: sample_tokens") && ok;
    const bool q_fails = !chi2_ok(drafts, P, TRIALS, "control: the drafts (q), must differ");
    ok = ok && q_fails && std::fabs((double) kept / TRIALS - accept) < 0.02;
    ok = draft_penalties_ok(dev) && ok;
    std::printf("spec_prob_parity: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
