// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SiLU of whole bf16 DST tiles in 15 SFPU instructions for 32 values (silu_tile: 27), Blackhole only.
//
//   silu(x) = max(x, 0) - t / (1 + e^t),  t = min(|x|, 87)
//
// e^t = 2^k * 2^f: t / ln2 + 127 + 512 lies in [512, 1024), so its bits shifted left by 9 hold k + 127 where a float
// has its exponent and f in the mantissa.  A quadratic turns the mantissa 1 + f into 2^f (0.17%), and SFPARECIP gives
// the reciprocal to 0.55%.  Both errors only scale the second term, which is at most 0.28: the result is within 2 ulp
// of bf16 for every x (silu_tile: 1), and for normally distributed x its rms error is 11% above that of exact rounding.
//
// It runs on the math thread or, so that the math engine can go on with the next subblock, on the pack thread.
#pragma once
#include <cstdint>

#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"

namespace flat_silu {

constexpr uint32_t ROW_LENGTH = 15;  // in the SFPU's half of the replay buffer
constexpr uint32_t FP16B = 2;        // SFPLOAD / SFPSTORE format

template <uint32_t LREG>
inline void load_constant(float value) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    TT_SFPLOADI(LREG, 10 /* low half */, bits & 0xffff);
    TT_SFPLOADI(LREG, 8 /* high half */, bits >> 16);
}

// The constants, kept in the SFPU's registers: once, on one thread, before the first use on any.
inline void load_constants() {
    load_constant<0>(87.0f);
    TTI_SFPCONFIG(0, 12, 0);
    load_constant<0>(0.33718306f);  // 2^f = (C2 * m + C1) * m + C0, m = 1 + f
    TTI_SFPCONFIG(0, 13, 0);
    load_constant<0>(0.68127141f);
    TTI_SFPCONFIG(0, 14, 0);
    load_constant<5>(-0.01672866f);
    load_constant<6>(1.4426950408889634f);  // 1 / ln2
    load_constant<7>(639.0f);
}

// Once per thread.
inline void init_addr_mods() {
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::addr_mod_t{.dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
}

// Whenever something else has used the replay buffer.
inline void record() {
    ckernel::load_replay_buf(0, ROW_LENGTH, [] {
        TTI_SFPLOAD(0, FP16B, ckernel::ADDR_MOD_7, 0);   // x
        TTI_SFPABS(0, 0, 1, 1);                          // t = |x|
        TTI_SFPSWAP(0, 12, 1, 1);                        // t = min(t, 87)
        TTI_SFPMAD(1, 6, 7, 2, 0);                       // e = t / ln2 + 639
        TTI_SFPSWAP(0, 0, 9, 1);                         // x = max(x, 0)
        TTI_SFPSHFT(9, 2, 2, 1);                         // e = 2^k * (1 + f)
        TTI_SFPSETEXP(127, 2, 3, 1);                     // m = 1 + f
        TTI_SFPMAD(3, 13, 5, 4, 0);                      // p = C2 * m + C1
        TTI_SFPMAD(4, 3, 14, 4, 0);                      // p = p * m + C0
        TTI_SFPSETEXP(0, 4, 2, 2);                       // e = 2^k * p
        TTI_SFPADD(10, 2, 10, 2, 0);                     // e + 1
        TTI_SFPARECIP(0, 2, 2, 0);                       // y = 1 / (e + 1)
        TTI_SFPMAD(1, 2, 0, 0, 1);                       // x - t * y
        TTI_SFP_STOCH_RND(0, 0, 0, 0, 0, 1);             // to bf16, to nearest
        TTI_SFPSTORE(0, FP16B, ckernel::ADDR_MOD_6, 0);  // and on to the next row
    });
}

// h x w DST tiles from the thread's DST base on.  Only `halves` tile halves (16 channels) of a row of tiles and `rows`
// rows of a column are in use: faces with nothing in them are left alone.
inline void run(uint32_t h, uint32_t w, int32_t halves, uint32_t rows) {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t row = 0; row < h * 32; row += 32) {
        for (uint32_t column = 0; column < w * 2; column += 2) {
            for (uint32_t face = 0; face < 4; ++face) {
                if (static_cast<int32_t>(column + (face & 1)) < halves && row + (face & 2) * 8 < rows) {
#pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; ++i) {
                        TTI_REPLAY(0, ROW_LENGTH, 0, 0);
                    }
                } else {
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
            }
        }
    }
}

}  // namespace flat_silu
#endif
