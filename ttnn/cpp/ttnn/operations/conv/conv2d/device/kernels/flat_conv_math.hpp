// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The math thread's part of a matmul_block, Blackhole only: the MVMULs of llk_math_matmul, but
// - where only the left half of a tile is in use (16 channels), just those of its faces: half as many for the input
//   channels, half for the output channels;
// - nothing in between: the last MVMUL of a tile also releases the operand and moves DST on to the next tile.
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

// Whenever something else has used the address modes, for blocks of h x W tiles.
template <uint32_t W>
inline void init(uint32_t h) {
    using Src = addr_mod_t::addr_mod_src_t;
    constexpr Src CLEAR{.incr = 0, .clr = 1, .cr = 1};
    addr_mod_t{.srcb = {.incr = 8}, .dest = {.incr = 8}}.set(NEXT_ROWS);
    addr_mod_t{.srcb = {.incr = 24}, .dest = {.incr = 24}}.set(LOWER_FACE);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = -24}}.set(RIGHT_FACE);
    addr_mod_t{
        .srca = {.incr = 32, .clr = 0, .cr = 1},
        .srcb = {.incr = 16, .clr = 0, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1}}
        .set(RIGHT_CHANNELS);
    addr_mod_t{.srca = CLEAR, .srcb = CLEAR, .dest = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = 1}}.set(
        NEXT_PHASE);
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

// Before the first product of a subblock.
FORCE_INLINE void start_subblock() { math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0); }
// Adds a product of h x 1 activation tiles by 1 x W weight tiles to DST.  The unpackers give the operands in the order
// of llk_unpack_AB_matmul: one tile of the operand that has fewer of them, all of the other one, the next tile, ...
template <uint32_t W, bool WHOLE_INPUT, bool CAN_BE_HALF>
FORCE_INLINE void multiply(uint32_t h, bool half_of_last_column) {
    const bool throttled = is_throttled();
    const auto column = [&]<uint32_t C, uint32_t RELEASE>() __attribute__((always_inline)) {
        if (CAN_BE_HALF && C + 1 == W && half_of_last_column) {
            multiply_tile<WHOLE_INPUT, false, RELEASE>(throttled);
        } else {
            multiply_tile<WHOLE_INPUT, true, RELEASE>(throttled);
        }
    };
    const auto columns = [&](auto f) __attribute__((always_inline)) {
        [&]<uint32_t... C>(std::integer_sequence<uint32_t, C...>) __attribute__((always_inline)) {
            (f.template operator()<C>(), ...);
        }(std::make_integer_sequence<uint32_t, W>{});
    };
    if (W >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            columns([&]<uint32_t C>() __attribute__((always_inline)) {
                column.template operator()<C, C + 1 == W ? p_setrwc::CLR_AB : p_setrwc::CLR_A>();
            });
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    } else {
        columns([&]<uint32_t C>() __attribute__((always_inline)) {
            if (C > 0) {
                math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(C);
            }
            for (uint32_t r = 1; r < h; ++r) {
                column.template operator()<C, p_setrwc::CLR_B>();
            }
            column.template operator()<C, p_setrwc::CLR_AB>();
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        });
        if (W > 1) {
            start_subblock();
        }
    }
}

}  // namespace flat_math
#endif
