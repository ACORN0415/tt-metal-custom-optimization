// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Activations as planes of 16 channels, Blackhole only: 32 bytes per pixel, pixels in raster order, one plane after the
// other.  Any 32 consecutive pixels of a plane, wherever they start, are the left or the right half of an activation
// tile.  So the unpacker takes the activations of a 3x3 conv out of F (flat_conv_common.hpp) by itself, a plane of a
// tile per instruction, and nobody has to untilize or tilize them.  Where the window leaves the image at a row end, it
// overwrites the pixel in SrcB with zeros, which are kept behind the planes for that: no copies of F either.
//
// In SrcB the pixels of a tile are rows 0-31 for its first plane and rows 32-63 for the second one, unlike the faces of
// a tile: flat_math::init<.., PLANES>.
#pragma once
#include <cstdint>

namespace flat_planes {

constexpr uint32_t ROW_BYTES = 512;          // of 16 pixels of a plane
constexpr uint32_t PLANE_TILE_BYTES = 1024;  // 32 of them

#ifdef TRISC_UNPACK
// How the counters Y and Z of SrcB's unpacker reach a place in F: Y counts rows of 16 pixels, Z Y_DIM of those, and
// both have 8 bits.  A plane is Z_PER_PLANE steps of Z (conv2d_flat_layout sees to it that it can be).
template <uint32_t PLANE_BYTES>
struct Steps {
    static constexpr uint32_t ROWS = PLANE_BYTES / ROW_BYTES, Z_PER_PLANE = (ROWS + 254) / 255;
    static constexpr uint32_t Y_DIM = ROWS / Z_PER_PLANE;
    static_assert(PLANE_BYTES % ROW_BYTES == 0 && ROWS % Z_PER_PLANE == 0 && Z_PER_PLANE <= 3);
};

// UNPACR's address modes: what is added to a counter of channel 0 (L1) or 1 (the source register).  Z1 counts faces.
constexpr uint32_t Z0_1 = 0b00'00'00'01, Y0_2 = 0b00'00'10'00, Z1_2 = 0b00'10'00'00;
constexpr uint32_t NEXT_TILE = 0b00'00'01'11;  // of SrcA's unpacker: its Y and Z count faces
// In the replay buffer: an activation tile; one that is not complete yet, zeros over a pixel of it, and over its last
// one; behind them the weight tiles of a row.  Without their first instruction the others are for a tile with only its
// first plane in use.
constexpr uint32_t ACT_TILE = 0, ACT_TILE_LENGTH = 3;
constexpr uint32_t OPEN_TILE = ACT_TILE + ACT_TILE_LENGTH, OPEN_TILE_LENGTH = 4;
constexpr uint32_t ZERO_PIXEL = OPEN_TILE + OPEN_TILE_LENGTH, ZERO_PIXEL_LENGTH = 3;
constexpr uint32_t LAST_ZERO_PIXEL = ZERO_PIXEL + ZERO_PIXEL_LENGTH, LAST_ZERO_PIXEL_LENGTH = 4;
constexpr uint32_t WEIGHT_TILES = LAST_ZERO_PIXEL + LAST_ZERO_PIXEL_LENGTH;  // w, and back to the first one: w + 2

// Once per step: W of SrcB's channel 1 counts rows (every kernel starts with 0, see llk_unpack_hw_configure).
inline void init_step() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    ckernel::cfg_reg_rmw_tensix<UNP1_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(FACE_C_DIM * 2);
}
// Y_DIM is in SrcB's tile descriptor.  Before anything but products and biases uses that unpacker it has to be 1 again.
inline void set_y_dim(uint32_t y_dim) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0xff>(y_dim);
}
inline void end_products() { set_y_dim(1); }

// For blocks of h activation tiles by w weight tiles, instead of llk_unpack_AB_matmul_init.
template <typename Steps>
inline void init_unpack(uint32_t h, uint32_t w) {
    using namespace ckernel;
    set_y_dim(Steps::Y_DIM);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    TTI_SETADCXX(p_setadc::UNP_B, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    load_replay_buf(0, WEIGHT_TILES + w + 2, [h, w] {
        constexpr auto unpack_b = []<uint32_t MODE, uint32_t DONE>() __attribute__((always_inline)) {
            TTI_UNPACR(p_srcs::SrcB, MODE, 0, 0, 0, 1, DONE, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        };
        // ACT_TILE
        unpack_b.template operator()<Z1_2 | Z0_1 * Steps::Z_PER_PLANE, 0>();
        unpack_b.template operator()<Y0_2, 1>();
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);
        // OPEN_TILE
        unpack_b.template operator()<Z1_2 | Z0_1 * Steps::Z_PER_PLANE, 0>();
        unpack_b.template operator()<0, 0>();
        TTI_SETADCXX(p_setadc::UNP_B, FACE_C_DIM - 1, 0);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
        // ZERO_PIXEL
        unpack_b.template operator()<Z1_2, 0>();
        unpack_b.template operator()<0, 0>();
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
        // LAST_ZERO_PIXEL
        unpack_b.template operator()<Z1_2, 0>();
        unpack_b.template operator()<0, 1>();
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b1101);
        TTI_SETADCXX(p_setadc::UNP_B, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0);
        // WEIGHT_TILES
        for (uint32_t c = 0; c < w; ++c) {
            TTI_UNPACR(p_srcs::SrcA, NEXT_TILE, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        }
        TT_SETADCXY(h == 1 ? p_setadc::UNP_AB : p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
    });
}

// The pixels of the activation tiles of a product that are zero: `first` (counted from the start of the first tile) and
// every W-th one after it.  Counters for where zeros are, from there.
struct RowEnds {
    uint32_t first, y, z;
};
// An activation tile of a product, tile r of h.  WHOLE: otherwise only its first plane.
template <bool WHOLE>
FORCE_INLINE void unpack_act_tile() {
    using namespace ckernel;
    TTI_REPLAY(ACT_TILE + !WHOLE, ACT_TILE_LENGTH - !WHOLE, 0, 0);
}
template <uint32_t W, bool WHOLE>
FORCE_INLINE void unpack_with_zeros(uint32_t r, uint32_t h, uint32_t& first, const RowEnds& ends) {
    using namespace ckernel;
    if (first >= 32) {
        unpack_act_tile<WHOLE>();
        first -= 32;
        return;
    }
    TTI_REPLAY(OPEN_TILE + !WHOLE, OPEN_TILE_LENGTH - !WHOLE, 0, 0);
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, ends.y);
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Z, ends.z);
    for (; first + W < 32; first += W) {
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, first);
        TTI_REPLAY(ZERO_PIXEL + !WHOLE, ZERO_PIXEL_LENGTH - !WHOLE, 0, 0);
    }
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, first);
    TTI_REPLAY(LAST_ZERO_PIXEL + !WHOLE, LAST_ZERO_PIXEL_LENGTH - !WHOLE, 0, 0);
    if (r + 1 < h) {
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, 2 * (r + 1));
    }
    first += W - 32;
}

// The operands of a product: h activation tiles, 32 pixels apart, whose first plane starts at `act`, and w consecutive
// weight tiles from `weights` on (addresses in 16-byte units).  WHOLE: otherwise only the plane at `act` and the upper
// half of the weight tiles, for the upper half of both source registers.
template <uint32_t W, bool HAS_ROW_ENDS, bool WHOLE>
FORCE_INLINE void unpack(uint32_t act, uint32_t weights, uint32_t h, uint32_t w, const RowEnds& ends) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const auto unpack_tile = [&](uint32_t r, uint32_t& first) __attribute__((always_inline)) {
        if constexpr (HAS_ROW_ENDS) {
            unpack_with_zeros<W, WHOLE>(r, h, first, ends);
        } else {
            unpack_act_tile<WHOLE>();
        }
    };
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(weights - 1, act - 1, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    if constexpr (!WHOLE) {
        TTI_SETADCXX(p_setadc::UNP_A, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    }
    uint32_t first = ends.first;
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            unpack_tile(r, first);
            TT_REPLAY(WEIGHT_TILES, w + 2, 0, 0);
        }
        if (h > 1) {
            TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
        }
    } else {
        for (uint32_t c = 0; c < w; ++c, first = ends.first) {
            TTI_REPLAY(WEIGHT_TILES, 1, 0, 0);
            for (uint32_t r = 0; r < h; ++r) {
                unpack_tile(r, first);
            }
            TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
        }
        TT_REPLAY(WEIGHT_TILES + w, 2, 0, 0);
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
