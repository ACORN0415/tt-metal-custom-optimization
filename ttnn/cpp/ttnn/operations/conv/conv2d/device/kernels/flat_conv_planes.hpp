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
//
// Activation tiles (a 1x1 conv has its input as it is) go the same way, unpack_tiles(): llk_unpack_AB_matmul changes
// the base address for every tile of a column, five instructions and a stall, where a counter does it with one.
#pragma once
#include <cstdint>

namespace flat_planes {

constexpr uint32_t ROW_BYTES = 512;   // of 16 pixels of a plane
constexpr uint32_t MOST_PITCH = 255;  // of unpack_tiles()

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
// How many rows of 16 pixels (faces, for tiles) Z counts, and how many of those W: in SrcB's tile descriptor.
template <uint32_t DIMS = 0x00ff00ff>
inline void set_dims(uint32_t y_dim, uint32_t z_dim) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, DIMS>(z_dim << 16 | y_dim);
}
// Before anything but products and biases uses that unpacker.
inline void end_products() { set_dims(1, 4); }

inline void init_counters() {
    using namespace ckernel;
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
}
FORCE_INLINE void record_weight_tiles(uint32_t w, bool rewind_b) {
    using namespace ckernel;
    for (uint32_t c = 0; c < w; ++c) {
        TTI_UNPACR(p_srcs::SrcA, NEXT_TILE, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    TT_SETADCXY(rewind_b ? p_setadc::UNP_AB : p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
}

// For blocks of h activation tiles by w weight tiles, instead of llk_unpack_AB_matmul_init.
template <typename Steps>
inline void init_unpack(uint32_t h, uint32_t w) {
    using namespace ckernel;
    set_dims<0xff>(Steps::Y_DIM, 0);
    init_counters();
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
        record_weight_tiles(w, h == 1);
    });
}

// All of init_unpack() that depends on the rows of a subblock.
inline void set_rows(uint32_t h, uint32_t w) {
    ckernel::load_replay_buf(WEIGHT_TILES, w + 2, [h, w] { record_weight_tiles(w, h == 1); });
}

// The pixels of the activation tiles of a product that are zero: `first` (counted from the start of the first tile) and
// every W-th one after it.  Counters for where zeros are, from there.
struct RowEnds {
    uint32_t first, y, z;
};
// Which of the activation tiles of a product have only 16 pixels, by a bit each: the first one or the last one.
struct HalfRows {
    uint32_t tiles;
    bool contains(uint32_t r) const { return (tiles >> r & 1) != 0; }
    // Rows of 16 pixels in front of tile r > 0.
    uint32_t start_of(uint32_t r) const { return 2 * r - (tiles & 1); }
};
// An activation tile of a product, tile r of h.  WHOLE: otherwise only its first plane.
template <bool WHOLE>
FORCE_INLINE void unpack_act_tile() {
    using namespace ckernel;
    TTI_REPLAY(ACT_TILE + !WHOLE, ACT_TILE_LENGTH - !WHOLE, 0, 0);
}
// How much of a plane an UNPACR takes.
template <uint32_t PIXELS>
FORCE_INLINE void set_pixels() {
    TTI_SETADCXX(p_setadc::UNP_B, PIXELS * FACE_C_DIM - 1, 0);
}
FORCE_INLINE void set_y(uint32_t y) { TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, y); }
template <uint32_t W, bool WHOLE, bool HALF_ROWS>
FORCE_INLINE void unpack_with_zeros(uint32_t r, uint32_t h, uint32_t& first, const RowEnds& ends, HalfRows half_rows) {
    using namespace ckernel;
    const bool half = HALF_ROWS && half_rows.contains(r);
    const uint32_t pixels = half ? 16 : 32;
    if (half) {
        set_pixels<16>();
    }
    if (first >= pixels) {
        unpack_act_tile<WHOLE>();
        if (half) {
            set_pixels<32>();
            set_y(half_rows.start_of(r + 1));
        }
        first -= pixels;
        return;
    }
    TTI_REPLAY(OPEN_TILE + !WHOLE, OPEN_TILE_LENGTH - !WHOLE, 0, 0);
    set_y(ends.y);
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Z, ends.z);
    for (; first + W < pixels; first += W) {
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, first);
        TTI_REPLAY(ZERO_PIXEL + !WHOLE, ZERO_PIXEL_LENGTH - !WHOLE, 0, 0);
    }
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, first);
    TTI_REPLAY(LAST_ZERO_PIXEL + !WHOLE, LAST_ZERO_PIXEL_LENGTH - !WHOLE, 0, 0);
    if (r + 1 < h) {
        set_y(HALF_ROWS ? half_rows.start_of(r + 1) : 2 * (r + 1));
    }
    first += W - pixels;
}

// The operands of a product, h x 1 activation tiles by 1 x w weight tiles: act_tile(r) unpacks one of the former, and
// rewind() goes back to the first one.  The latter follow each other from `weights` on.  Addresses are in 16-byte
// units.  WHOLE: otherwise only the upper half of the weight tiles, for the upper half of SrcA.  Calls wait() before
// the first UNPACR, when nothing else is left to do.
template <bool WHOLE, typename Wait, typename ActTile, typename Rewind>
FORCE_INLINE void unpack_operands(
    uint32_t act, uint32_t weights, uint32_t h, uint32_t w, Wait wait, ActTile act_tile, Rewind rewind) {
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
    wait();
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            act_tile(r);
            TT_REPLAY(WEIGHT_TILES, w + 2, 0, 0);
        }
        if (h > 1) {
            rewind();
        }
    } else {
        for (uint32_t c = 0; c < w; ++c) {
            TTI_REPLAY(WEIGHT_TILES, 1, 0, 0);
            for (uint32_t r = 0; r < h; ++r) {
                act_tile(r);
            }
            rewind();
        }
        TT_REPLAY(WEIGHT_TILES + w, 2, 0, 0);
    }
    if constexpr (!WHOLE) {
        TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
// Of planes: the pixels of the activation tiles follow each other, the first plane of the first one starts at `act`.
// Not WHOLE: only that plane.
template <uint32_t W, bool HAS_ROW_ENDS, bool WHOLE, bool HALF_ROWS, typename Wait>
FORCE_INLINE void unpack(
    uint32_t act, uint32_t weights, uint32_t h, uint32_t w, const RowEnds& ends, HalfRows half_rows, Wait wait) {
    uint32_t first = ends.first;
    unpack_operands<WHOLE>(
        act,
        weights,
        h,
        w,
        wait,
        [&](uint32_t r) __attribute__((always_inline)) {
            if constexpr (HAS_ROW_ENDS) {
                unpack_with_zeros<W, WHOLE, HALF_ROWS>(r, h, first, ends, half_rows);
            } else if (HALF_ROWS && half_rows.contains(r)) {
                set_pixels<16>();
                unpack_act_tile<WHOLE>();
                set_pixels<32>();
                set_y(half_rows.start_of(r + 1));
            } else {
                unpack_act_tile<WHOLE>();
            }
        },
        [&]() __attribute__((always_inline)) {
            TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
            first = ends.first;
        });
}

// Activation tiles, PITCH tiles from one of a product to the next: W counts those steps.
template <uint32_t PITCH>
inline void init_unpack_tiles(uint32_t w) {
    using namespace ckernel;
    static_assert(PITCH <= MOST_PITCH);
    set_dims(4, PITCH);
    init_counters();
    set_pixels<64>();  // 32 of 32 channels
    load_replay_buf(WEIGHT_TILES, w + 2, [w] { record_weight_tiles(w, false); });
}
// lower_half: the half of the first activation tile, if it is one of the half_rows, is its lower one.
template <bool WHOLE, bool HALF_ROWS, typename Wait>
FORCE_INLINE void unpack_tiles(
    uint32_t act, uint32_t weights, uint32_t h, uint32_t w, HalfRows half_rows, bool lower_half, Wait wait) {
    const auto unpack_tile = []() __attribute__((always_inline)) {
        TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    };
    unpack_operands<WHOLE>(
        act,
        weights,
        h,
        w,
        wait,
        [&](uint32_t r) __attribute__((always_inline)) {
            if (HALF_ROWS && half_rows.contains(r)) {
                set_pixels<32>();
                set_y(r == 0 && lower_half ? 2 : 0);
                unpack_tile();
                set_y(0);
                set_pixels<64>();
            } else {
                unpack_tile();
            }
            if (h > 1) {
                TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 1, 0);
            }
        },
        []() __attribute__((always_inline)) { TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010); });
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
