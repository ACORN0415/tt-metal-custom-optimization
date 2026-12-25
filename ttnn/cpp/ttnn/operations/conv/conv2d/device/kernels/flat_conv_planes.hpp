// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Activations as planes of 16 channels, Blackhole only: 32 bytes per pixel, pixels in raster order, one plane after the
// other.  Half a face of a tile is 8 pixels of a plane, and any 32 consecutive ones, wherever they start, are the left
// or the right half of an activation tile.  So the unpacker takes the activations of a 3x3 conv out of F
// (flat_conv_common.hpp) by itself, a face at a time, and nobody has to untilize or tilize them.  Where the window
// leaves the image at a row end, it overwrites the pixel in SrcB with zeros, from a pixel that is kept at the end of
// every other plane for that: no copies of F either.
#pragma once
#include <cstdint>

namespace flat_planes {

constexpr uint32_t PLANE_TILE_BYTES = 1024;  // 32 pixels of a plane

#ifdef TRISC_UNPACK
// The counters Y and Z of an unpacker each count faces of 512 bytes in L1.  Y moves SrcB's between the two planes of a
// tile, Z along them.
// UNPACR's address modes.
constexpr uint32_t Z0_1 = 0b00'00'00'01, Z1_1 = 0b00'01'00'00, Z1_2 = 0b00'10'00'00, NEXT_TILE = 0b00'00'01'11;
// In the replay buffer: a weight tile, an activation tile, the last face of one that is not complete yet, zeros over a
// pixel of it, and over its last one; an activation tile of which only the left half is in use.
constexpr uint32_t WEIGHT_TILE = 0, ACT_TILE = 1, ACT_TILE_LENGTH = 9, FIRST_FACES_LENGTH = 6;
constexpr uint32_t LAST_FACE = ACT_TILE + ACT_TILE_LENGTH, LAST_FACE_LENGTH = 2;
constexpr uint32_t ZERO_PIXEL = LAST_FACE + LAST_FACE_LENGTH, ZERO_PIXEL_LENGTH = 3;
constexpr uint32_t LAST_ZERO_PIXEL = ZERO_PIXEL + ZERO_PIXEL_LENGTH, LAST_ZERO_PIXEL_LENGTH = 5;
constexpr uint32_t HALF_ACT_TILE = LAST_ZERO_PIXEL + LAST_ZERO_PIXEL_LENGTH, HALF_ACT_TILE_LENGTH = 3;
constexpr uint32_t REPLAY_LENGTH = HALF_ACT_TILE + HALF_ACT_TILE_LENGTH;

// Once per step: W of SrcB's channel 1 counts rows (every kernel starts with 0, see llk_unpack_hw_configure).
inline void init_rows() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    ckernel::cfg_reg_rmw_tensix<UNP1_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(FACE_C_DIM * 2);
}

// For blocks of h activation tiles by w weight tiles, instead of llk_unpack_AB_matmul_init.  The planes are
// plane_bytes apart, at most 255 faces.
inline void init_unpack(uint32_t h, uint32_t w, uint32_t plane_bytes) {
    using namespace ckernel;
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    TTI_SETADCXX(p_setadc::UNP_B, FACE_R_DIM * FACE_C_DIM - 1, 0);
    const uint32_t plane = plane_bytes / 512;
    load_replay_buf(WEIGHT_TILE, REPLAY_LENGTH, [plane] {
        TTI_UNPACR(p_srcs::SrcA, NEXT_TILE, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcB, Z1_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, plane);
        TTI_UNPACR(p_srcs::SrcB, Z0_1 | Z1_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, 0);
        TTI_UNPACR(p_srcs::SrcB, Z1_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, plane);
        TTI_UNPACR(p_srcs::SrcB, Z0_1, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, 0);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
        // LAST_FACE
        TTI_UNPACR(p_srcs::SrcB, Z0_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
        // ZERO_PIXEL
        TTI_UNPACR(p_srcs::SrcB, Z1_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
        // LAST_ZERO_PIXEL
        TTI_UNPACR(p_srcs::SrcB, Z1_1, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b1100);
        TTI_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, 0);
        TTI_SETADCXX(p_setadc::UNP_B, FACE_R_DIM * FACE_C_DIM - 1, 0);
        // HALF_ACT_TILE
        TTI_UNPACR(p_srcs::SrcB, Z0_1 | Z1_2, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcB, Z0_1, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
    });
    // The operand that changes with every product (llk_math_matmul keeps the other one for a row or a column).  The
    // MOP's mask bit is for the activation tiles that are half in use.
    ckernel_unpack_template mop(
        false,
        false,
        w >= h ? TT_OP_REPLAY(WEIGHT_TILE, 1, 0, 0) : TT_OP_REPLAY(ACT_TILE, ACT_TILE_LENGTH, 0, 0),
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        w >= h ? TT_OP_REPLAY(WEIGHT_TILE, 1, 0, 0) : TT_OP_REPLAY(HALF_ACT_TILE, HALF_ACT_TILE_LENGTH, 0, 0),
        TT_OP_NOP,
        TT_OP_NOP);
    mop.program();
}

template <bool WHOLE>
FORCE_INLINE void unpack_act_tile() {
    if constexpr (WHOLE) {
        TTI_REPLAY(ACT_TILE, ACT_TILE_LENGTH, 0, 0);
    } else {
        TTI_REPLAY(HALF_ACT_TILE, HALF_ACT_TILE_LENGTH, 0, 0);
    }
}

// The pixels of the activation tiles of a matmul_block that are zero: `first` (counted from the start of the first
// tile) and every W-th one after it.  Where the zeros are, from there: `face` faces and `datum` datums on.
struct RowEnds {
    uint32_t first, face, datum;
};
template <uint32_t W, bool WHOLE>
FORCE_INLINE void unpack_with_zeros(RowEnds& z) {
    using namespace ckernel;
    z.face -= 2;  // Z counts on
    if (z.first >= 32) {
        unpack_act_tile<WHOLE>();
        z.first -= 32;
        return;
    }
    if constexpr (WHOLE) {
        TTI_REPLAY(ACT_TILE, FIRST_FACES_LENGTH, 0, 0);
    } else {
        TTI_REPLAY(HALF_ACT_TILE, 1, 0, 0);
    }
    TTI_REPLAY(LAST_FACE, LAST_FACE_LENGTH, 0, 0);
    TT_SETADCXX(p_setadc::UNP_B, z.datum + FACE_C_DIM - 1, z.datum);
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, z.face);
    const auto set_row = [](uint32_t pixel) __attribute__((always_inline)) {
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, pixel + (pixel & 16));  // rows 16-31: 2nd plane
    };
    for (; z.first + W < 32; z.first += W) {
        set_row(z.first);
        TTI_REPLAY(ZERO_PIXEL, ZERO_PIXEL_LENGTH, 0, 0);
    }
    set_row(z.first);
    TTI_REPLAY(LAST_ZERO_PIXEL, LAST_ZERO_PIXEL_LENGTH, 0, 0);
    z.first += W - 32;
}

// The operands of a matmul_block: h activation tiles, 32 pixels apart, whose first plane starts at `act`, and w
// consecutive weight tiles from `weights` on (addresses in 16-byte units).  WHOLE: otherwise only the plane at `act`
// and the upper half of the weight tiles, for the left half of SrcB and the upper one of SrcA.
template <uint32_t W, bool HAS_ROW_ENDS, bool WHOLE>
FORCE_INLINE void unpack(uint32_t act, uint32_t weights, uint32_t h, uint32_t w, RowEnds ends) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(weights - 1, act - 1, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    if constexpr (!WHOLE) {
        TTI_SETADCXX(p_setadc::UNP_A, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    }
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            if constexpr (HAS_ROW_ENDS) {
                unpack_with_zeros<W, WHOLE>(ends);
            } else {
                unpack_act_tile<WHOLE>();
            }
            TT_MOP(0, w - 1, 0);
            TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
            TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
        }
    } else {
        for (uint32_t c = 0; c < w; ++c) {
            TTI_REPLAY(WEIGHT_TILE, 1, 0, 0);
            if constexpr (HAS_ROW_ENDS) {
                RowEnds e = ends;
                for (uint32_t r = 0; r < h; ++r) {
                    unpack_with_zeros<W, WHOLE>(e);
                }
            } else {
                TT_MOP(0, h - 1, WHOLE ? 0 : 0xffff);
            }
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);
        }
        TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
    }
    if (w >= h) {
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);
    }
    if constexpr (!WHOLE) {
        TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}

// For flat_math::add_bias: the bias tile of every tile of a subblock of h x w, or of a column if w < h, from `bias` on
// in SrcA, and an SrcB to use.  The unpackers stay set up for the products.
__attribute__((noinline)) void unpack_bias(uint32_t bias, uint32_t h, uint32_t w) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(bias - 1, bias - 1, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_UNPACR_NOP(
        p_srcs::SrcB,
        0,
        0,
        p_unpacr_nop::SET_DVALID,
        0,
        p_unpacr_nop::WAIT_LIKE_UNPACR,
        0,
        0,
        p_unpacr_nop::UNP_ZEROSRC);
    for (uint32_t r = 0; r < (w >= h ? h : 1); ++r) {
        for (uint32_t c = 0; c < w; ++c) {
            TTI_UNPACR(p_srcs::SrcA, NEXT_TILE, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        }
        TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

}  // namespace flat_planes
