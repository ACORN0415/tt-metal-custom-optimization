// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SiLU of whole bf16 DST tiles: 32 values in 11 clocks of the SFPU.  Without SFPLOADMACRO they are 14 instructions
// (silu_tile: 27), in 16.5 clocks on the pack thread and 20 on the math thread.
//
//   silu(x) = max(x, 0) - t / (1 + e^t),  t = min(|x|, 87)
//
// e^t = 2^k * 2^f: t / ln2 + 127 + 512 lies in [512, 1024), so its bits shifted left by 9 hold k + 127 where a float
// has its exponent and f in the mantissa: they are 2^k * m, m = 1 + f.  A quadratic in m gives 2^f / m (0.4%), so that
// one multiply-add makes 1 + e^t of them, and SFPARECIP gives the reciprocal to 0.55%.  Both errors only scale the
// second term, which is at most 0.28: the result is within 2 ulp of bf16 for every x (silu_tile: 1), and for normally
// distributed x its rms error is 15% above that of exact rounding.
//
// It runs on the math thread or, so that the math engine can go on with the next subblock, on the pack thread, which
// has the version with SFPLOADMACRO.
#pragma once
#include <cstdint>

#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"

namespace flat_silu {

constexpr uint32_t FP16B = 2;  // SFPLOAD / SFPSTORE format
constexpr uint32_t C1 = 11;    // -1 for everyone else: see restore_constants()

template <uint32_t LREG, float VALUE>
inline void load_constant() {
    constexpr uint32_t BITS = __builtin_bit_cast(uint32_t, VALUE);
    TTI_SFPLOADI(LREG, 10 /* low half */, BITS & 0xffff);
    TTI_SFPLOADI(LREG, 8 /* high half */, BITS >> 16);
}

// The constants, kept in the SFPU's registers: once, on one thread, before the first use on any.
inline void load_constants() {
    // LaneConfig as every LLK init leaves it: a program before may have ended with another one.
    TTI_SFPCONFIG(0, 15, 1);
    load_constant<0, 87.0f>();
    TTI_SFPCONFIG(0, 12, 0);
    load_constant<0, 0.23417161f>();  // 2^f / m = (C2 * m + C1) * m + C0, m = 1 + f
    TTI_SFPCONFIG(0, 13, 0);
    load_constant<0, 1.45473593f>();
    TTI_SFPCONFIG(0, 14, 0);
    load_constant<0, -0.69363870f>();
    TTI_SFPCONFIG(0, C1, 0);
    load_constant<6, 1.4426950408889634f>();  // 1 / ln2
    load_constant<7, 639.0f>();
}

// At the end of the kernel, on the thread that has used the SFPU last.
inline void restore_constants() {
    load_constant<0, -1.0f>();
    TTI_SFPCONFIG(0, C1, 0);
}

// Once per thread.
inline void init_addr_mods() {
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::addr_mod_t{.dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
#if defined(TRISC_PACK) && !defined(DISABLE_SFPLOADMACRO)
    ckernel::addr_mod_t{.dest = {.incr = 2 + 16}}.set(ckernel::ADDR_MOD_5);
#endif
}

// run() goes over h x w DST tiles from the thread's DST base on.  Only `halves` tile halves (16 channels) of a row of
// tiles and `rows` rows of a column are in use, and of the first row of tiles maybe only the upper half: faces with
// nothing in them are left alone.
FORCE_INLINE bool is_used(
    uint32_t row, uint32_t column, uint32_t face, int32_t halves, uint32_t rows, bool upper_half_of_first) {
    const uint32_t lower = face & 2;
    return static_cast<int32_t>(column + (face & 1)) < halves && row + lower * 8 < rows &&
           !(upper_half_of_first && row + lower == 2);
}

#if defined(DISABLE_SFPLOADMACRO) || !defined(TRISC_PACK)
// The SFPU stalls an instruction that reads what a multiply-add has written the clock before, and any that follows a
// swap: a row on its own takes 20 clocks for its 14 instructions.
#ifdef TRISC_MATH
constexpr uint32_t ROWS = 1, LENGTH = 14;  // all that there is in the SFPU's half of the replay buffer

// Whenever something else has used the replay buffer.
inline void record() {
    ckernel::load_replay_buf(0, LENGTH, [] {
        TTI_SFPLOAD(0, FP16B, ckernel::ADDR_MOD_7, 0);   // x
        TTI_SFPABS(0, 0, 1, 1);                          // t = |x|
        TTI_SFPSWAP(0, 12, 1, 1);                        // t = min(t, 87)
        TTI_SFPMAD(1, 6, 7, 2, 0);                       // e = t / ln2 + 639
        TTI_SFPSWAP(0, 0, 9, 1);                         // x = max(x, 0)
        TTI_SFPSHFT(9, 2, 2, 1);                         // e = 2^k * m
        TTI_SFPSETEXP(127, 2, 3, 1);                     // m
        TTI_SFPMAD(3, 13, C1, 4, 0);                     // q = C2 * m + C1
        TTI_SFPMAD(4, 3, 14, 4, 0);                      // q = q * m + C0
        TTI_SFPMAD(2, 4, 10, 2, 0);                      // e * q + 1
        TTI_SFPARECIP(0, 2, 2, 0);                       // y = 1 / (1 + e^t)
        TTI_SFPMAD(1, 2, 0, 0, 1);                       // x - t * y
        TTI_SFP_STOCH_RND(0, 0, 0, 0, 0, 1);             // to bf16, to nearest
        TTI_SFPSTORE(0, FP16B, ckernel::ADDR_MOD_6, 0);  // and on to the next row
    });
}
#else
// The same for two rows, the instructions of one where the other would stall: 33 clocks, of which the swaps cost 4 and
// the last rounding 1.  The six registers that the constants leave allow no better order of these two rows.  Loading
// the next row before that rounding would, but the end of a run and the faces left out would have to undo that.
constexpr uint32_t ROWS = 2, LENGTH = 28;

inline void record() {
    ckernel::load_replay_buf(0, LENGTH, [] {
        TTI_SFPLOAD(0, FP16B, ckernel::ADDR_MOD_7, 0);       // x
        TTI_SFPABS(0, 0, 1, 1);                              // t
        TTI_SFPSWAP(0, 12, 1, 1);                            // t
        TTI_SFPMAD(1, 6, 7, 2, 0);                           // e
        /**/ TTI_SFPLOAD(3, FP16B, ckernel::ADDR_MOD_7, 2);  // x of the second row
        TTI_SFPSHFT(9, 2, 2, 1);                             // e
        TTI_SFPSETEXP(127, 2, 4, 1);                         // m
        TTI_SFPMAD(4, 13, C1, 5, 0);                         // q
        TTI_SFPSWAP(0, 0, 9, 1);                             // x
        TTI_SFPMAD(5, 4, 14, 4, 0);                          // q
        /**/ TTI_SFPABS(0, 3, 5, 1);
        /**/ TTI_SFPSWAP(0, 12, 5, 1);
        TTI_SFPMAD(2, 4, 10, 2, 0);  // e * q + 1
        /**/ TTI_SFPMAD(5, 6, 7, 4, 0);
        TTI_SFPARECIP(0, 2, 2, 0);  // y
        /**/ TTI_SFPSHFT(9, 4, 4, 1);
        TTI_SFPMAD(1, 2, 0, 0, 1);  // x - t * y
        /**/ TTI_SFPSETEXP(127, 4, 1, 1);
        /**/ TTI_SFPMAD(1, 13, C1, 2, 0);
        /**/ TTI_SFPSWAP(0, 3, 9, 1);
        /**/ TTI_SFPMAD(2, 1, 14, 1, 0);
        TTI_SFP_STOCH_RND(0, 0, 0, 0, 0, 1);
        /**/ TTI_SFPMAD(4, 1, 10, 1, 0);
        TTI_SFPSTORE(0, FP16B, ckernel::ADDR_MOD_6, 0);
        /**/ TTI_SFPARECIP(0, 1, 0, 0);
        /**/ TTI_SFPMAD(5, 0, 3, 0, 1);
        /**/ TTI_SFP_STOCH_RND(0, 0, 0, 0, 0, 1);
        /**/ TTI_SFPSTORE(0, FP16B, ckernel::ADDR_MOD_6, 0);
    });
}
#endif

inline void run(uint32_t h, uint32_t w, int32_t halves, uint32_t rows, bool upper_half_of_first) {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t row = 0; row < h * 32; row += 32) {
        for (uint32_t column = 0; column < w * 2; column += 2) {
            for (uint32_t face = 0; face < 4; ++face) {
                if (is_used(row, column, face, halves, rows, upper_half_of_first)) {
#pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8 / ROWS; ++i) {
                        TTI_REPLAY(0, LENGTH, 0, 0);
                    }
                } else {
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
            }
        }
    }
}
#endif

#ifndef DISABLE_SFPLOADMACRO
// The same with SFPLOADMACRO, a load that also schedules an instruction for each other unit of the SFPU: they do a
// swap, the last multiply-add, the rounding and the store while other instructions are issued.  A row takes 23 clocks,
// and the next one starts after 11:
//
//    0  load t, schedule A       6  e = t / ln2 + 639       14  load x, schedule B    19  B: x - t * y
//    1  t = |t|                  8  e = 2^k * m             15  y = e * q + 1         21  B: to bf16
//    3  A: t = min(t, 87)        9  m                       16  B: x = max(x, 0)      22  B: store
//                               10  q = C2 * m + C1         18  y = 1 / y
//                               13  q = q * m + C0
//
// Slot 5 of the 11 stays empty: the swap at 16 keeps the multiply-add unit busy.  Scheduled instructions wait for
// issued ones, not for clocks, so that nothing changes if the thread falls behind.  A result of the multiply-add unit
// is only there two clocks later, which nothing checks when one of the two instructions is a scheduled one.
constexpr uint32_t WINDOW_LENGTH = 22;  // two rows, whose t are in registers 0 and 1
constexpr uint32_t E = 2, M = 3, Q = 4, X = 5;

template <uint32_t UNIT /* simple, multiply-add, round, store */>
constexpr uint32_t schedule(uint32_t slots, uint32_t instruction, uint32_t flags = 0) {
    return (flags | (slots - 1) << 3 | instruction) << (8 * UNIT);
}
constexpr uint32_t STORE = 3, TEMPLATE = 4;            // instruction
constexpr uint32_t TO_16 = 0x40, LOADED_IS_VB = 0x80;  // flags: result to register 16 (store: from it); not VC

inline void configure(uint32_t index, uint32_t value) {
    TT_SFPLOADI(0, 10 /* low half */, value & 0xffff);
    TT_SFPLOADI(0, 8 /* high half */, value >> 16);
    TT_SFPCONFIG(0, index, 0);
}

// Once, on one thread, before the first use on any.
inline void init_macros() {
    // Template 0 is A's min(t, register 12).  In B, the register loaded takes the place of both 12 and the first
    // operand, and gets the larger one of itself and register 9 (0).
    configure(0, TT_OP_SFPSWAP(0, 12, 9, 1));
    configure(1, TT_OP_SFPMAD(0, Q, 0, 0, 1));  // x - t * y, x being the register loaded
    configure(2, TT_OP_SFPMAD(1, Q, 0, 0, 1));
    configure(3, TT_OP_SFP_STOCH_RND(0, 0, 0, 0, 0, 1));
    constexpr uint32_t SEQUENCE = 4, MISC = 8;
    const uint32_t b = schedule<0>(2, TEMPLATE) | schedule<2>(7, TEMPLATE + 3, TO_16) | schedule<3>(8, STORE, TO_16);
    configure(SEQUENCE, schedule<0>(3, TEMPLATE, LOADED_IS_VB));
    configure(SEQUENCE + 1, b | schedule<1>(5, TEMPLATE + 1));
    configure(SEQUENCE + 2, b | schedule<1>(5, TEMPLATE + 2));
    TTI_SFPCONFIG(0xF00 /* wait for instructions */ | FP16B /* of the store */, MISC, 1);
    TTI_SFPNOP;
}

#ifdef TRISC_PACK
#define FLAT_SILU_LOAD_T(ODD, ADDRESS) TTI_SFPLOADMACRO(0 << 2 | (ODD), FP16B, ckernel::ADDR_MOD_7, ADDRESS)
#define FLAT_SILU_LOAD_X(ODD, ADDR_MOD) TTI_SFPLOADMACRO((1 + (ODD)) << 2 | (X & 3), FP16B, ADDR_MOD, X >> 2)

inline void record() {
    ckernel::load_replay_buf(0, WINDOW_LENGTH, [] {
        FLAT_SILU_LOAD_T(0, 2);
        TTI_SFPABS(0, 0, 0, 1);
        TTI_SFPMAD(Q, M, 14, Q, 0);
        FLAT_SILU_LOAD_X(1, ckernel::ADDR_MOD_6);
        TTI_SFPMAD(E, Q, 10, Q, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(0, 6, 7, E, 0);
        TTI_SFPARECIP(0, Q, Q, 0);
        TTI_SFPSHFT(9, E, E, 1);
        TTI_SFPSETEXP(127, E, M, 1);
        TTI_SFPMAD(M, 13, C1, Q, 0);
        FLAT_SILU_LOAD_T(1, 2);
        TTI_SFPABS(0, 1, 1, 1);
        TTI_SFPMAD(Q, M, 14, Q, 0);
        FLAT_SILU_LOAD_X(0, ckernel::ADDR_MOD_6);
        TTI_SFPMAD(E, Q, 10, Q, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(1, 6, 7, E, 0);
        TTI_SFPARECIP(0, Q, Q, 0);
        TTI_SFPSHFT(9, E, E, 1);
        TTI_SFPSETEXP(127, E, M, 1);
        TTI_SFPMAD(M, 13, C1, Q, 0);
    });
}

// The first window of a face also ends the last row of the face before it.
inline void run(uint32_t h, uint32_t w, int32_t halves, uint32_t rows, bool upper_half_of_first) {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    bool started = false;
    uint32_t skipped = 0;  // faces
    const auto skip_faces = [](uint32_t faces) {
        for (; faces; --faces) {
            TTI_INCRWC(0, 8, 0, 0);
            TTI_INCRWC(0, 8, 0, 0);
        }
    };
    for (uint32_t row = 0; row < h * 32; row += 32) {
        for (uint32_t column = 0; column < w * 2; column += 2) {
            for (uint32_t face = 0; face < 4; ++face) {
                if (!is_used(row, column, face, halves, rows, upper_half_of_first)) {
                    ++skipped;
                    continue;
                }
                if (!started) {
                    skip_faces(skipped);
                    FLAT_SILU_LOAD_T(0, 0);
                    TTI_REPLAY(1, 2, 0, 0);
                    TTI_SFPNOP;
                    TTI_REPLAY(4, WINDOW_LENGTH - 4, 0, 0);
                    started = true;
                } else if (skipped) {
                    TT_SFPLOADMACRO(0, FP16B, ckernel::ADDR_MOD_7, 2 + 16 * skipped);
                    TTI_REPLAY(1, 2, 0, 0);
                    FLAT_SILU_LOAD_X(1, ckernel::ADDR_MOD_5);
                    skip_faces(skipped - 1);
                    TTI_REPLAY(4, WINDOW_LENGTH - 4, 0, 0);
                } else {
                    TTI_REPLAY(0, WINDOW_LENGTH, 0, 0);
                }
                skipped = 0;
#pragma GCC unroll 3
                for (uint32_t i = 0; i < 3; ++i) {
                    TTI_REPLAY(0, WINDOW_LENGTH, 0, 0);
                }
            }
        }
    }
    if (started) {
        TTI_REPLAY(2, 6, 0, 0);  // up to the reciprocal
        TTI_SFPNOP;              // for what it has scheduled
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}
#undef FLAT_SILU_LOAD_T
#undef FLAT_SILU_LOAD_X
#endif
#endif

}  // namespace flat_silu
#endif
