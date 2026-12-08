// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/sk_rows.hpp - .strata's super-block codes as 32 int8 values and their scale, for the kernels that
// read the rows as the file has them: the prompt's expert products (iq_mmq_kernels.hpp) and the decode's
// (iq_kernels.cpp).  A super-block is fp16 D, four sub-group bytes u (64 values each, eff = D u / 255), then the
// code's payload of 256 values (quant/sk_codecs.hpp; upstream's src/q4lite/q4_codec.hpp for codes 1 and 7).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "iq_bits.hpp"

namespace strata::kernels::sk_rows {

/// 32 values as four bytes a word, and the scale each is multiplied by.
struct Block32 {
    uint32_t v[8];
    float s;
};

/// A super-block's bytes: 6 of header, then the payload.
constexpr int sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 || code == 7 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166
           : code == 6 ? 198 : code == 8 ? 262 : 0;
}

/// The two tables the codes 7 and 1 are read through (2,560 bytes: a kernel may keep its own copy in local memory).
/// e8p: S2_E8P's codebook, eight magnitudes (0..4) a word: quant/sk_codecs.cpp's e8p_codebook (upstream's
/// build_e8p_codebook), the same rows in the same order.  t5: an S1.5 byte's five base-3 digits, two bits each from
/// the lowest (a byte of 243 or more, which no file has: five ones, the value 0, as the host's table).
struct Tables {
    uint64_t e8p[256]{};
    uint16_t t5[256]{};
    constexpr Tables() {
        for (unsigned b = 0; b < 256; ++b) {
            unsigned x = b, code = 0;
            for (unsigned j = 0; j < 5; ++j) {
                code |= (b < 243 ? x % 3 : 1u) << (2u * j);
                x /= 3;
            }
            t5[b] = (uint16_t) code;
        }
        int n = 0;
        const auto put = [&](const int (&r)[8]) {
            uint64_t w = 0;
            for (unsigned j = 0; j < 8; ++j) w |= (uint64_t) r[j] << (8u * j);
            e8p[n++] = w;
        };
        { const int r[8] = {0, 0, 0, 0, 0, 0, 0, 0}; put(r); }
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b) { int r[8] = {0, 0, 0, 0, 0, 0, 0, 0}; r[a] = 2; r[b] = 2; put(r); }
        { const int r[8] = {1, 1, 1, 1, 1, 1, 1, 1}; put(r); }
        for (int a = 0; a < 8; ++a) { int r[8] = {0, 0, 0, 0, 0, 0, 0, 0}; r[a] = 4; put(r); }
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b)
                for (int c = b + 1; c < 8; ++c)
                    for (int d = c + 1; d < 8; ++d) {
                        int r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        r[a] = r[b] = r[c] = r[d] = 2;
                        put(r);
                    }
        for (int a = 0; a < 8; ++a) { int r[8] = {1, 1, 1, 1, 1, 1, 1, 1}; r[a] = 3; put(r); }
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b)
                for (int c = b + 1; c < 8; ++c)
                    for (int d = c + 1; d < 8; ++d)
                        for (int e = d + 1; e < 8; ++e)
                            for (int f = e + 1; f < 8; ++f) {
                                int r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                                r[a] = r[b] = r[c] = r[d] = r[e] = r[f] = 2;
                                put(r);
                            }
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b) { int r[8] = {1, 1, 1, 1, 1, 1, 1, 1}; r[a] = 3; r[b] = 3; put(r); }
        for (int p4 = 0; p4 < 8; ++p4) {
            int rem[7] = {0, 0, 0, 0, 0, 0, 0}, k = 0;
            for (int i = 0; i < 8; ++i)
                if (i != p4) rem[k++] = i;
            for (int i = 0; i < 7; ++i)
                for (int j = i + 1; j < 7; ++j)
                    if (((p4 + rem[i] + rem[j]) % 2) == 0) {
                        int r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        r[p4] = 4; r[rem[i]] = 2; r[rem[j]] = 2;
                        put(r);
                    }
        }
    }
};
inline constexpr Tables kTables{};

/// Eight bytes at any address as the aligned words around them (an unaligned word is read a byte at a time): up to
/// three bytes before p and seven after it are read with them, so a blob has that much after its last row.
inline uint64_t load_u64(const uint8_t* p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t* w = (const uint32_t*) (a & ~(uintptr_t) 3);
    const uint32_t sh = (uint32_t) (a & 3u) * 8u;
    const uint64_t lo = (uint64_t) w[0] | (uint64_t) w[1] << 32u;
    return sh == 0 ? lo : (lo >> sh) | ((uint64_t) w[2] << (64u - sh));
}

/// The magnitudes g (0..4, a zero among them) negated where m is 0xFF: iq_bits' signed bytes without the carry out
/// of a zero.
inline uint32_t signed_bytes0(uint32_t g, uint32_t m) {
    const uint32_t x = g ^ m;
    return ((x & 0x7F7F7F7Fu) + (m & 0x01010101u)) ^ (x & 0x80808080u);
}

// SWAR bit-spread helpers: 1, 2 or 4 bits per element packed into four bytes without branches.
inline uint32_t spread2(uint32_t b) {
    const uint32_t t = (b & 0x0Fu) | ((b & 0xF0u) << 12u);
    return (t & 0x00030003u) | ((t & 0x000C000Cu) << 6u);
}
inline uint32_t spread4(uint32_t x) {
    const uint32_t t = (x & 0x00FFu) | ((x & 0xFF00u) << 8u);
    return (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
}
inline uint32_t spread1(uint32_t h) { return (h * 0x00204081u) & 0x01010101u; }

/// Word w (values 4w .. 4w + 3) of the 32 values from value j0 of the S_K payload pl (C 2 to 6, 8): the codes q as
/// 2 q - (2^bits - 1) a byte each (carry-free SWAR add and xor: 2 q + (128 - half) <= 191 < 256), or S8_K's bytes.
template<int C> inline uint32_t sk_word(const uint8_t* pl, uint32_t j0, uint32_t w) {
    const uint32_t j = j0 + 4u * w;
    if constexpr (C == 8) {
        return (uint32_t) pl[j] | (uint32_t) pl[j + 1] << 8u | (uint32_t) pl[j + 2] << 16u | (uint32_t) pl[j + 3] << 24u;
    } else {
        uint32_t v;
        if constexpr (C == 2 || C == 3) v = spread2(pl[j >> 2u]);
        else v = spread4((uint32_t) pl[j >> 1u] | (uint32_t) pl[(j >> 1u) + 1] << 8u);
        if constexpr (C == 3) v |= spread1(((uint32_t) pl[64 + (j >> 3u)] >> (j & 4u)) & 15u) << 2u;
        if constexpr (C == 5) v |= spread1(((uint32_t) pl[128 + (j >> 3u)] >> (j & 4u)) & 15u) << 4u;
        if constexpr (C == 6) v |= spread2(pl[128 + (j >> 2u)]) << 4u;
        constexpr uint32_t half = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        return ((v << 1u) + (128u - half) * 0x01010101u) ^ 0x80808080u;
    }
}

/// N words from p at any address, as the aligned words around them joined by shifts (an unaligned word is read a byte
/// at a time; 32-bit steps only: on the 890M the 64-bit joins of load_u64 cost more than the loads they saved).  The
/// aligned word after the last is read too, so up to three bytes before p and seven after the N words are read.
template<int N> inline void load_words(const uint8_t* p, uint32_t (&out)[N]) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t* w = (const uint32_t*) (a & ~(uintptr_t) 3);
    const uint32_t sh = (uint32_t) (a & 3u) * 8u;
    uint32_t prev = w[0];
    for (int i = 0; i < N; ++i) {
        const uint32_t next = w[i + 1];
        out[i] = (prev >> sh) | ((next << 1u) << (31u - sh));   // (sh 0: the second term is 0)
        prev = next;
    }
}

/// The 32 values from value j0 of an S_K payload (C 2 to 6, 8) read as whole words (load_words: the decode's rows,
/// whose blobs have bytes to spare after their last row): the same bytes as sk_word's.
template<int C> inline void sk_words(const uint8_t* pl, uint32_t j0, uint32_t (&v)[8]) {
    if constexpr (C == 8) {
        load_words<8>(pl + j0, v);
    } else {
        constexpr uint32_t half = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        if constexpr (C == 2 || C == 3) {   // two bits a value: a byte a word
            uint32_t q[2];
            load_words<2>(pl + (j0 >> 2u), q);
            for (uint32_t w = 0; w < 8; ++w) v[w] = spread2((q[w / 4] >> (8u * (w % 4))) & 0xFFu);
        } else {                            // four bits a value: two bytes a word
            uint32_t q[4];
            load_words<4>(pl + (j0 >> 1u), q);
            for (size_t w = 0; w < 4; ++w) {
                v[2 * w] = spread4(q[w] & 0xFFFFu);
                v[2 * w + 1] = spread4(q[w] >> 16u);
            }
        }
        if constexpr (C == 3 || C == 5) {   // a high bit a value: four bits a word
            uint32_t hi[1];
            load_words<1>(pl + (C == 3 ? 64 : 128) + (j0 >> 3u), hi);
            for (uint32_t w = 0; w < 8; ++w) v[w] |= spread1((hi[0] >> (4u * w)) & 15u) << (C == 3 ? 2u : 4u);
        }
        if constexpr (C == 6) {             // two high bits a value: a byte a word
            uint32_t hi[2];
            load_words<2>(pl + 128 + (j0 >> 2u), hi);
            for (uint32_t w = 0; w < 8; ++w) v[w] |= spread2((hi[w / 4] >> (8u * (w % 4))) & 0xFFu) << 4u;
        }
        for (uint32_t w = 0; w < 8; ++w) v[w] = ((v[w] << 1u) + (128u - half) * 0x01010101u) ^ 0x80808080u;
    }
}

/// The 32 values from value j0 (a multiple of 32, below 256) of the super-block at blk, code C; `t`: the tables (the
/// global ones, or a kernel's copy); WIDE: codes 2 to 6 and 8 by sk_words (codes 1 and 7 read whole words either way):
///  1 (S1.5): 52 payload bytes of five base-3 digits each, value j the digit j % 5 of byte j / 5 less one (a byte is
///            below 243); the scale is eff.  The eight bytes from byte j0 / 5 hold the 32 values: their digits from
///            the table as two-bit codes in one stream, then Q2_0's bytes (code - 1).
///  2..6 (S2_K..S6_K): value j is (q_j - (2^bits - 1) / 2) eff: as int8 2 q_j - (2^bits - 1), the scale eff / 2
///            (exact: a halving).
///  7 (S2_E8P): 32 two-byte codes of eight values each, the low byte a row of the codebook, bit j of the high byte
///            value j's sign; the scale is eff.
///  8 (S8_K): its int8 q_j; the scale is eff.
template<int C, bool WIDE = false> inline Block32 block32(const uint8_t* blk, int j0, const Tables* t = &kTables) {
    const uint32_t v0 = (uint32_t) j0;
    const float u = (float) blk[2 + (v0 >> 6u)];
    const float eff = (float) *reinterpret_cast<const sycl::half*>(blk) * (u / 255.0f);
    const uint8_t* pl = blk + 6;
    Block32 r;
    if constexpr (C == 1) {
        const uint32_t by = (v0 * 205u) >> 10u, o = v0 - 5u * by;   // j0 / 5 and j0 % 5 (j0 < 256)
        const uint64_t b8 = load_u64(pl + by);
        uint64_t acc = 0;
        for (uint32_t i = 0; i < 6; ++i) acc |= (uint64_t) t->t5[(b8 >> (8u * i)) & 0xFFu] << (10u * i);
        // 32 values from digit o: six bytes' 30 digits, the seventh's, and with o 4 the eighth's first
        uint64_t codes = (acc >> (2u * o)) | ((uint64_t) t->t5[(b8 >> 48u) & 0xFFu] << (60u - 2u * o));
        if (o == 4) codes |= (uint64_t) t->t5[b8 >> 56u] << 62u;
        for (uint32_t w = 0; w < 8; ++w) r.v[w] = iq_bits::q2_0_bytes((uint32_t) (codes >> (8u * w)) & 0xFFu);
        r.s = eff;
    } else if constexpr (C == 7) {
        uint32_t cd[2];   // two bytes a code of eight values
        load_words<2>(pl + (v0 >> 2u), cd);
        for (size_t l = 0; l < 4; ++l) {
            const uint32_t c = cd[l / 2] >> (16u * (uint32_t) (l % 2));
            const iq_bits::Int2 gp = iq_bits::grid_pair(t->e8p, (int) (c & 0xFFu));
            r.v[2 * l] = signed_bytes0((uint32_t) gp.x, iq_bits::sign_mask(c >> 8u));
            r.v[2 * l + 1] = signed_bytes0((uint32_t) gp.y, iq_bits::sign_mask(c >> 12u));
        }
        r.s = eff;
    } else {
        if constexpr (WIDE) sk_words<C>(pl, v0, r.v);
        else
            for (uint32_t w = 0; w < 8; ++w) r.v[w] = sk_word<C>(pl, v0, w);
        r.s = C == 8 ? eff : eff * 0.5f;
    }
    return r;
}

}  // namespace strata::kernels::sk_rows
