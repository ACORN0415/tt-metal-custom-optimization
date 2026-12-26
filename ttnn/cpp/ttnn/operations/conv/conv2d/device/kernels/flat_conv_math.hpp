// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The math thread's part of a subblock, Blackhole only: the MVMULs of llk_math_matmul, but
// - where only the left half of a tile is in use (16 channels), just those of its faces: half as many for the input
//   channels, half for the output channels;
// - nothing in between: the last MVMUL of a tile also releases the operand and moves DST on to the next tile;
// and add_bias(), which gives what add_reuse_dest_tiles does and leaves the set-up for the products as it is.
#pragma once
#include <cstdint>

#if defined(TRISC_MATH) && defined(ARCH_BLACKHOLE)
namespace flat_math {
using namespace ckernel;

constexpr uint32_t PHASES = is_high_fidelity(MATH_FIDELITY) ? to_underlying(MATH_FIDELITY) : 1;

// Faces of a tile: 0 1 / 2 3.  SrcB has the activations (16 channels to a face), SrcA the weights (their rows are the
// input channels).  DST[0] = B0 * A0 + B1 * A2, DST[1] = B0 * A1 + B1 * A3, DST[2] = B2 * A0 + B3 * A2, ...
// Address modes, by what they go on to:
constexpr uint32_t NEXT_ROWS = ADDR_MOD_0;       // the other half of the face of SrcB and DST
constexpr uint32_t LOWER_FACE = ADDR_MOD_1;      // of SrcB and DST
constexpr uint32_t RIGHT_FACE = ADDR_MOD_2;      // of SrcA and DST, both back at the top of SrcB and DST
constexpr uint32_t RIGHT_CHANNELS = ADDR_MOD_3;  // of the input: the lower faces of SrcA, the right ones of SrcB
constexpr uint32_t NEXT_PHASE = ADDR_MOD_4;
constexpr uint32_t NEXT_TILE = ADDR_MOD_5;
constexpr uint32_t STAY = ADDR_MOD_7;  // the SFPU's too: always this
inline void init_once() { addr_mod_t{}.set(STAY); }

// In the replay buffer.  A part of it does for a tile with half of the channels, always without the last MVMUL.
constexpr uint32_t REPLAY_START = math::replay_buf_offset, ALL = 15, HALF = 7, QUARTER = 3;
constexpr uint32_t HALF_OF_OUTPUT = 4;  // where it starts; the others at 0
inline void record() {
    load_replay_buf(REPLAY_START, ALL, [] {
        const auto face = [] {  // of the weights, by both faces of the activations
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, LOWER_FACE, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
        };
        face();
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_FACE, 0);
        face();
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_CHANNELS, 0);
        face();
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_FACE, 0);
        face();
    });
}

// All of init() that depends on the rows of a subblock.
template <uint32_t W>
FORCE_INLINE void set_rows(uint32_t h) {
    constexpr addr_mod_t::addr_mod_src_t CLEAR{.incr = 0, .clr = 1, .cr = 1};
    // Along a row, or down a column (W < h).
    constexpr auto next_tile = [](int16_t tiles) {
        return addr_mod_t{
            .srca = CLEAR,
            .srcb = CLEAR,
            .dest = {.incr = static_cast<int16_t>(tiles * 64), .clr = 0, .cr = 1},
            .fidelity = {.incr = 0, .clr = 1}};
    };
    if (W >= h) {
        next_tile(1).set(NEXT_TILE);
    } else {
        next_tile(W).set(NEXT_TILE);
    }
}

// Whenever something else has used the address modes, for blocks of h x W tiles.  PLANES: the lower faces of SrcB come
// right behind the upper ones (flat_conv_planes.hpp), B0 B2 B1 B3.
template <uint32_t W, bool PLANES>
inline void init(uint32_t h) {
    using Src = addr_mod_t::addr_mod_src_t;
    constexpr Src CLEAR{.incr = 0, .clr = 1, .cr = 1};
    addr_mod_t{.srcb = {.incr = 8}, .dest = {.incr = 8}}.set(NEXT_ROWS);
    addr_mod_t{.srcb = {.incr = PLANES ? 8 : 24}, .dest = {.incr = 24}}.set(LOWER_FACE);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = -24}}.set(RIGHT_FACE);
    addr_mod_t{
        .srca = {.incr = 32, .clr = 0, .cr = 1},
        .srcb = {.incr = PLANES ? 32 : 16, .clr = 0, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1}}
        .set(RIGHT_CHANNELS);
    addr_mod_t{.srca = CLEAR, .srcb = CLEAR, .dest = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = 1}}.set(
        NEXT_PHASE);
    set_rows<W>(h);
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::_configure_default_zero_flag_state_();
}

// Firmware asks for it when the chip draws too much power (see matmul_block_math_dynamic_throttle).
FORCE_INLINE bool is_throttled() { return MM_THROTTLE > 0 || *throttle_ptr % 2 != 0; }
// A third of the rate, as with the highest throttle level.
__attribute__((noinline)) void replay_throttled(uint32_t start, uint32_t length) {
    for (uint32_t i = start; i < start + length; ++i) {
        TTI_NOP;
        TTI_NOP;
        TT_REPLAY(i, 1, 0, 0);
    }
    TTI_NOP;
    TTI_NOP;
}

template <bool WHOLE_INPUT, bool WHOLE_OUTPUT, uint32_t RELEASE>
FORCE_INLINE void multiply_tile(bool throttled) {
    constexpr uint32_t START = REPLAY_START + (WHOLE_INPUT && !WHOLE_OUTPUT ? HALF_OF_OUTPUT : 0);
    constexpr uint32_t LENGTH = WHOLE_INPUT && WHOLE_OUTPUT ? ALL : WHOLE_INPUT || WHOLE_OUTPUT ? HALF : QUARTER;
    [&]<uint32_t... PHASE>(std::integer_sequence<uint32_t, PHASE...>) __attribute__((always_inline)) {
        const auto run = [&]<uint32_t P>() __attribute__((always_inline)) {
            constexpr bool LAST = P + 1 == PHASES;
            if (throttled) [[unlikely]] {
                replay_throttled(START, LENGTH);
            } else {
                TTI_REPLAY(START, LENGTH, 0, 0);
            }
            TTI_MVMUL(LAST ? RELEASE : p_setrwc::CLR_NONE, 0, LAST ? NEXT_TILE : NEXT_PHASE, 0);
        };
        (run.template operator()<PHASE>(), ...);
    }(std::make_integer_sequence<uint32_t, PHASES>{});
}

// The same for an activation tile with only 16 pixels, rows 0-15 of DST's tile.  By the same address modes: RIGHT_FACE
// takes DST from the end of a whole tile's face back to the top, here 32 rows too far.
template <bool WHOLE_INPUT, bool WHOLE_OUTPUT, uint32_t RELEASE>
__attribute__((noinline)) void multiply_upper_half(bool throttled) {
    const auto mvmul = [&]<uint32_t THEN, uint32_t DST, uint32_t FREE>() __attribute__((always_inline)) {
        if (throttled) [[unlikely]] {
            TTI_NOP;
            TTI_NOP;
        }
        TTI_MVMUL(FREE, 0, THEN, DST);
    };
    const auto channels = [&]<uint32_t THEN, uint32_t FREE>() __attribute__((always_inline)) {
        mvmul.template operator()<NEXT_ROWS, 0, p_setrwc::CLR_NONE>();
        if constexpr (WHOLE_OUTPUT) {
            mvmul.template operator()<RIGHT_FACE, 0, p_setrwc::CLR_NONE>();
            mvmul.template operator()<NEXT_ROWS, 32, p_setrwc::CLR_NONE>();
        }
        mvmul.template operator()<THEN, WHOLE_OUTPUT ? 32 : 0, FREE>();
    };
    const auto phase = [&]<uint32_t P>() __attribute__((always_inline)) {
        constexpr bool LAST = P + 1 == PHASES;
        if constexpr (WHOLE_INPUT) {
            channels.template operator()<RIGHT_CHANNELS, p_setrwc::CLR_NONE>();
        }
        channels.template operator()<LAST ? NEXT_TILE : NEXT_PHASE, LAST ? RELEASE : p_setrwc::CLR_NONE>();
    };
    [&]<uint32_t... P>(std::integer_sequence<uint32_t, P...>) __attribute__((always_inline)) {
        (phase.template operator()<P>(), ...);
    }(std::make_integer_sequence<uint32_t, PHASES>{});
}

FORCE_INLINE void set_dst_tile(uint32_t i) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(i);
}
// Calls tile<C, RELEASE>(r) for the h x W tiles of DST, in the order in which llk_unpack_AB_matmul gives the operands:
// one tile of the operand that has fewer of them, all of the other one, the next tile, ...: row by row if W >= h, else
// column by column.  RELEASE: the source registers to give back, IN_ROW / IN_COLUMN or at its END.  Then AT_END.
template <
    uint32_t W,
    uint32_t IN_ROW,
    uint32_t ROW_END,
    uint32_t IN_COLUMN,
    uint32_t COLUMN_END,
    uint32_t AT_END,
    typename Tile>
FORCE_INLINE void for_each_tile(uint32_t h, Tile tile) {
    const auto columns = [&](auto f) __attribute__((always_inline)) {
        [&]<uint32_t... C>(std::integer_sequence<uint32_t, C...>) __attribute__((always_inline)) {
            (f.template operator()<C>(), ...);
        }(std::make_integer_sequence<uint32_t, W>{});
    };
    if (W >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            columns([&]<uint32_t C>() __attribute__((always_inline)) {
                tile.template operator()<C, C + 1 == W ? ROW_END : IN_ROW>(r);
            });
        }
        TTI_SETRWC(AT_END, 0, 0, 0, 0, p_setrwc::SET_D);
    } else {
        columns([&]<uint32_t C>() __attribute__((always_inline)) {
            if (C > 0) {
                set_dst_tile(C);
            }
            for (uint32_t r = 1; r < h; ++r) {
                tile.template operator()<C, IN_COLUMN>(r - 1);
            }
            tile.template operator()<C, COLUMN_END>(h - 1);
            TTI_SETRWC(C + 1 == W ? AT_END : p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        });
        if (W > 1) {
            set_dst_tile(0);
        }
    }
}

// Before the first product of a subblock.
FORCE_INLINE void start_subblock() { set_dst_tile(0); }
// Adds a product of h x 1 activation tiles by 1 x W weight tiles to DST.  HALF_ROWS: some of the former, those with
// their bit in `half_rows`, have 16 pixels.
template <uint32_t W, bool WHOLE_INPUT, bool CAN_BE_HALF, bool HALF_ROWS>
FORCE_INLINE void multiply(uint32_t h, bool half_of_last_column, uint32_t half_rows) {
    const bool throttled = is_throttled();
    for_each_tile<W, p_setrwc::CLR_A, p_setrwc::CLR_AB, p_setrwc::CLR_B, p_setrwc::CLR_AB, p_setrwc::CLR_NONE>(
        h, [&]<uint32_t C, uint32_t RELEASE>(uint32_t r) __attribute__((always_inline)) {
            const auto multiply_by = [&]<bool WHOLE_OUTPUT>() __attribute__((always_inline)) {
                if (HALF_ROWS && (half_rows >> r & 1)) {
                    multiply_upper_half<WHOLE_INPUT, WHOLE_OUTPUT, RELEASE>(throttled);
                } else {
                    multiply_tile<WHOLE_INPUT, WHOLE_OUTPUT, RELEASE>(throttled);
                }
            };
            if (CAN_BE_HALF && C + 1 == W && half_of_last_column) {
                multiply_by.template operator()<false>();
            } else {
                multiply_by.template operator()<true>();
            }
        });
}

// DST = DST + bias, by way of SrcB: DST += bias would round some sums the other way.  All rows of a bias tile are the
// same, so SrcA only has to move on for the right half, by the address modes of the products.
template <uint32_t ROW, uint32_t TO>  // a face of DST to rows TO.. of SrcB
FORCE_INLINE void move_face() {
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO, STAY, p_movd2b::MOV_4_ROWS, ROW);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 4, STAY, p_movd2b::MOV_4_ROWS, ROW + 4);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 8, STAY, p_movd2b::MOV_4_ROWS, ROW + 8);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 12, STAY, p_movd2b::MOV_4_ROWS, ROW + 12);
}
template <bool PLANES, uint32_t RELEASE, bool WHOLE>
FORCE_INLINE void add_bias_tile() {
    constexpr auto add_half = []<uint32_t THEN, uint32_t FREE>() __attribute__((always_inline)) {
        move_face<0, 0>();
        move_face<32, PLANES ? 16 : 32>();  // where LOWER_FACE goes
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, LOWER_FACE, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_ELWADD(FREE, 0, p_elwise::SRCB_NO_BCAST, THEN, 0);
    };
    if constexpr (WHOLE) {
        add_half.template operator()<RIGHT_FACE, p_setrwc::CLR_NONE>();
    }
    add_half.template operator()<NEXT_TILE, RELEASE>();
}
// Only the upper faces.
template <uint32_t RELEASE, bool WHOLE>
FORCE_INLINE void add_bias_upper_half() {
    move_face<0, 0>();
    if constexpr (WHOLE) {
        move_face<16, 16>();
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_INCRWC(0, 0, 0, 8);  // SrcA, to the right face
        TTI_INCRWC(0, 0, 0, 8);
    }
    TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
    TTI_ELWADD(RELEASE, 0, p_elwise::SRCB_NO_BCAST, NEXT_TILE, 0);
}
template <uint32_t W, bool PLANES, bool CAN_BE_HALF, bool HALF_ROWS>
__attribute__((noinline)) void add_bias(uint32_t h, bool half_of_last_column, uint32_t half_rows) {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCB_VLD);  // MOVD2B does not wait for the bank
    for_each_tile<W, p_setrwc::CLR_A, p_setrwc::CLR_A, p_setrwc::CLR_NONE, p_setrwc::CLR_A, p_setrwc::CLR_B>(
        h, [&]<uint32_t C, uint32_t RELEASE>(uint32_t r) __attribute__((always_inline)) {
            const auto add = [&]<bool WHOLE>() __attribute__((always_inline)) {
                if (HALF_ROWS && (half_rows >> r & 1)) {
                    add_bias_upper_half<RELEASE, WHOLE>();
                } else {
                    add_bias_tile<PLANES, RELEASE, WHOLE>();
                }
            };
            if (CAN_BE_HALF && C + 1 == W && half_of_last_column) {
                add.template operator()<false>();
            } else {
                add.template operator()<true>();
            }
        });
}

}  // namespace flat_math
#endif
