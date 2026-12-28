// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Activations as planes of 16 channels: 32 bytes per pixel, pixels in raster order, one plane after the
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
// How the counters of SrcB's unpacker reach a place in F: Y counts rows of 16 pixels, Z and W y_dim of those, and all
// have 8 bits.  A plane is z_per_plane (at most 3) steps of Z, conv2d_flat_layout sees to it that it can be.
struct Steps {
    static constexpr uint32_t MOST_Y_DIM = 255 - 2 * MOST_SUBBLOCK_TILES;  // Y goes on for the rows of a subblock
    uint32_t y_dim, z_per_plane;
    Steps() = default;
    FORCE_INLINE explicit Steps(uint32_t plane_bytes) {
        const uint32_t rows = plane_bytes / ROW_BYTES;
        z_per_plane = (rows + MOST_Y_DIM - 1) / MOST_Y_DIM;
        y_dim = z_per_plane == 1 ? rows : rows / z_per_plane;
    }
};

// An instruction that is not known at compile time.
FORCE_INLINE void issue(uint32_t instruction) { ckernel::instrn_buffer[0] = instruction; }
// TT_REPLAY only for constants: otherwise sfpi 8.5.0 can compile it to code that takes a part of the instruction from a
// stack slot that was not written on the way there.
FORCE_INLINE void issue_replay(uint32_t start, uint32_t length) {
    if (__builtin_constant_p(start) && __builtin_constant_p(length)) {
        TT_REPLAY(start, length, 0, 0);
    } else {
        issue(TT_OP_REPLAY(start, length, 0, 0));
    }
}
// Those that set a counter of SrcB's unpacker, or W of SrcA's: to be added to the value.
constexpr uint32_t SET_Y = TT_OP_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Y, 0);
constexpr uint32_t SET_Z = TT_OP_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Z, 0);
constexpr uint32_t SET_W = TT_OP_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_W, 0);
constexpr uint32_t SET_PIXEL = TT_OP_SETADC(p_setadc::UNP_B, p_setadc::CH_1, p_setadc::SET_W, 0);  // of the tile
constexpr uint32_t SET_WEIGHTS = TT_OP_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_W, 0);
// What an UNPACR for SrcB takes: so many pixels of 16 channels, from pixel x of the row on.
constexpr uint32_t set_pixels(uint32_t pixels, uint32_t x = 0) {
    return TT_OP_SETADCXX(p_setadc::UNP_B, (x + pixels) * FACE_C_DIM - 1, x * FACE_C_DIM);
}

// UNPACR's address modes: what is added to a counter of channel 0 (L1) or 1 (the source register).  Z1 counts faces.
constexpr uint32_t Z0_1 = 0b00'00'00'01, Y0_2 = 0b00'00'10'00, Z1_2 = 0b00'10'00'00;
constexpr uint32_t NEXT_TILE = 0b00'00'01'11;  // of SrcA's unpacker: its Y and Z count faces
// In the replay buffer, for planes: an activation tile that is not complete yet, zeros over a pixel of it, and over its
// last one; a complete one; the weight tiles of a row, w of them and back to the first one; on to the next product.
// Without their first instruction the first four are for a tile with only its first plane in use.
constexpr uint32_t OPEN_TILE = 0, OPEN_TILE_LENGTH = 4;
constexpr uint32_t ZERO_PIXEL = OPEN_TILE + OPEN_TILE_LENGTH, ZERO_PIXEL_LENGTH = 3;
constexpr uint32_t LAST_ZERO_PIXEL = ZERO_PIXEL + ZERO_PIXEL_LENGTH, LAST_ZERO_PIXEL_LENGTH = 3;
constexpr uint32_t ACT_TILE = LAST_ZERO_PIXEL + LAST_ZERO_PIXEL_LENGTH, ACT_TILE_LENGTH = 3;
constexpr uint32_t WEIGHT_TILES = ACT_TILE + ACT_TILE_LENGTH;
// For tiles: an activation tile and on to the one below, if there is one; the rest likewise.
constexpr uint32_t WHOLE_ACT_TILE = 0;
constexpr uint32_t act_tile_length(uint32_t h) { return h > 1 ? 2 : 1; }
// A single tile stays where it is.
constexpr uint32_t rewind_length(uint32_t w) { return w > 1 ? 2 : 0; }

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
FORCE_INLINE void record_weight_tiles(uint32_t w) {
    using namespace ckernel;
    if (w == 1) {
        TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        return;
    }
    for (uint32_t c = 0; c < w; ++c) {
        TTI_UNPACR(p_srcs::SrcA, NEXT_TILE, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
}

// For blocks of h activation tiles by w weight tiles, instead of llk_unpack_AB_matmul_init.
__attribute__((noinline)) void init_unpack(const Steps& steps, uint32_t h, uint32_t w) {
    using namespace ckernel;
    set_dims(steps.y_dim, 1);
    init_counters();
    const uint32_t next_plane = Z1_2 | Z0_1 * steps.z_per_plane, next_rows = h > 1 ? Y0_2 : 0;
    const uint32_t next_product = TT_OP_INCADCZW(p_setadc::UNP_B, 0, 0, 2 * steps.z_per_plane, 0);
    load_replay_buf(0, WEIGHT_TILES + w + rewind_length(w) + 1, [w, next_plane, next_rows, next_product] {
        const auto unpack_first_plane = [next_plane]() __attribute__((always_inline)) {
            TT_UNPACR(p_srcs::SrcB, next_plane, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        };
        constexpr auto unpack_b = []<uint32_t MODE, uint32_t DONE>() __attribute__((always_inline)) {
            TTI_UNPACR(p_srcs::SrcB, MODE, 0, 0, 0, 1, DONE, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        };
        // OPEN_TILE
        unpack_first_plane();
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
        // ACT_TILE
        unpack_first_plane();
        TT_UNPACR(p_srcs::SrcB, next_rows, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);
        // WEIGHT_TILES
        record_weight_tiles(w);
        issue(next_product);
    });
}
// Activation tiles, `pitch` (at most MOST_PITCH) tiles from one of a product to the next: W counts those steps, Z
// tiles.
__attribute__((noinline)) void init_unpack_tiles(uint32_t pitch, uint32_t h, uint32_t w) {
    using namespace ckernel;
    set_dims(4, pitch);
    init_counters();
    issue(set_pixels(64));  // 32 of 32 channels
    load_replay_buf(0, 2 * act_tile_length(h) + w + rewind_length(w), [h, w] {
        TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (h > 1) {
            TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 1, 0);
        }
        record_weight_tiles(w);
        if (h > 1) {
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
        }
        TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 0, 1);
    });
}

// Which of the activation tiles of a product have only 16 pixels, by a bit each: the first one or the last one.
struct HalfRows {
    uint32_t tiles;
    FORCE_INLINE bool contains(uint32_t r) const { return (tiles >> r & 1) != 0; }
    // Rows of 16 pixels in front of tile r > 0.
    FORCE_INLINE uint32_t start_of(uint32_t r) const { return 2 * r - (tiles & 1); }
};
// Of a product, in which part of the channels of its input tiles there is something: both halves, or one.
enum class Channels { BOTH, FIRST, SECOND };
FORCE_INLINE void set_weight_faces(Channels channels) {
    using namespace ckernel;
    if (channels == Channels::BOTH) {
        TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    } else if (channels == Channels::FIRST) {
        TTI_SETADCXX(p_setadc::UNP_A, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0);
    } else {  // always to the upper half of SrcA
        TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 2 * FACE_R_DIM * FACE_C_DIM);
    }
}

// The operands of the products of a subblock: h x 1 activation tiles by 1 x w weight tiles each, one product for every
// input channel tile of every position in the window.  All of them from the same base addresses, in 16-byte units:
// what differs is in the counters, one or two instructions instead of the 20 that it takes to change an address.
// The weights of a product start `pitch` tiles behind those of the one before.
class Operands {
    const uint32_t act, pitch;
    uint32_t weights, set_weights = SET_WEIGHTS;

    FORCE_INLINE void open() const {
        using namespace ckernel;
        using namespace ckernel::unpacker;
        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        wait_for_next_context(2);
        _llk_unpack_configure_addresses_(weights - 1, act - 1, cfg);
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    }
    static FORCE_INLINE void close() {
        using namespace ckernel;
        using namespace ckernel::unpacker;
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }

public:
    FORCE_INLINE Operands(uint32_t act, uint32_t weights, uint32_t pitch) : act(act), pitch(pitch), weights(weights) {
        open();
    }
    FORCE_INLINE void next_weights() {
        set_weights += pitch;
        if (set_weights > SET_WEIGHTS + 255) [[unlikely]] {
            weights += (set_weights - SET_WEIGHTS) * (TILE_BYTES / 16);
            set_weights = SET_WEIGHTS;
            close();
            open();
        }
        issue(set_weights);
    }
    FORCE_INLINE void end() const {
        using namespace ckernel;
        TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
        TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b0011);
        close();
    }
};

// Where the first activation tile of a subblock is for a position in the window, from the base address: instructions.
struct Window {
    uint32_t set_x, set_y, set_w;
};
// What has the counters of the zeros, for a position in the window: instructions, too.
struct Zeros {
    uint32_t set_y, set_z;
};
// A product of planes: the pixels of the activation tiles follow each other.  HAS_ROW_ENDS: some of them are zero,
// number `row_end`, counted from the start of the first tile, and every out_w-th one after it.  set_x: for the first
// tile if there is no other one, for a whole one otherwise.
template <bool HAS_ROW_ENDS, bool HALF_ROWS>
FORCE_INLINE void unpack_planes(
    uint32_t set_x,
    uint32_t set_y,
    uint32_t h,
    uint32_t w,
    uint32_t row_end,
    uint32_t out_w,
    const Zeros& zeros,
    HalfRows half_rows,
    Channels channels,
    uint32_t set_second_plane) {
    using namespace ckernel;
    const bool whole = channels == Channels::BOTH;
    const uint32_t weights_length = w + rewind_length(w);
    // The first plane of a tile only if it is not the only one.
    const auto replay = [whole]<uint32_t START, uint32_t LENGTH>() __attribute__((always_inline)) {
        if (whole) {
            TTI_REPLAY(START, LENGTH, 0, 0);
        } else {
            TTI_REPLAY(START + 1, LENGTH - 1, 0, 0);
        }
    };
    if (!whole) {
        set_weight_faces(channels);
    }
    // Zeros in a tile of so many pixels, the first one at `end`.  Returns where the next one behind the tile is.
    const auto open_tile = [&](uint32_t end, uint32_t pixels) __attribute__((always_inline)) {
        replay.template operator()<OPEN_TILE, OPEN_TILE_LENGTH>();
        issue(zeros.set_y);
        issue(zeros.set_z);
        for (; end + out_w < pixels; end += out_w) {
            issue(SET_PIXEL + end);
            replay.template operator()<ZERO_PIXEL, ZERO_PIXEL_LENGTH>();
        }
        issue(SET_PIXEL + end);
        replay.template operator()<LAST_ZERO_PIXEL, LAST_ZERO_PIXEL_LENGTH>();
        issue(set_x);
        return end + out_w - pixels;
    };
    if (h == 1) {
        const uint32_t pixels = HALF_ROWS && half_rows.tiles != 0 ? 16 : 32;
        if (channels == Channels::SECOND) {
            issue(set_second_plane);
        }
        if (!HAS_ROW_ENDS || row_end >= pixels) {
            if (whole) [[likely]] {
                issue_replay(ACT_TILE, ACT_TILE_LENGTH + weights_length + 1);
            } else {
                issue_replay(ACT_TILE + 1, ACT_TILE_LENGTH - 1 + weights_length + 1);
            }
        } else {
            open_tile(row_end, pixels);
            issue(set_y);
            issue_replay(WEIGHT_TILES, weights_length + 1);
        }
    } else {
        uint32_t end = row_end;
        const auto act_tile = [&](uint32_t r) __attribute__((always_inline)) {
            const bool half = HALF_ROWS && half_rows.contains(r);
            if (half) {
                issue(set_x - (set_pixels(32) - set_pixels(16)));
            }
            if (channels == Channels::SECOND) {
                issue(set_second_plane);
            }
            const uint32_t pixels = half ? 16 : 32;
            if (HAS_ROW_ENDS && end < pixels) {
                end = open_tile(end, pixels);
            } else {
                replay.template operator()<ACT_TILE, ACT_TILE_LENGTH>();
                end -= pixels;
                if (!half) {
                    return;
                }
                issue(set_x);
            }
            issue(set_y + (HALF_ROWS ? half_rows.start_of(r + 1) : 2 * (r + 1)));
        };
        if (w >= h) {
            for (uint32_t r = 0; r < h; ++r) {
                act_tile(r);
                issue_replay(WEIGHT_TILES, weights_length + (r + 1 == h));
            }
            issue(set_y);
        } else {
            for (uint32_t c = 0; c < w; ++c, end = row_end) {
                TTI_REPLAY(WEIGHT_TILES, 1, 0, 0);
                for (uint32_t r = 0; r < h; ++r) {
                    act_tile(r);
                }
                issue(set_y);
            }
            issue_replay(WEIGHT_TILES + w, rewind_length(w) + 1);
        }
    }
    if (!whole) {
        set_weight_faces(Channels::BOTH);
    }
}

// lower_half: the half of the first activation tile, if it is one of the half_rows, is its lower one.
template <bool HALF_ROWS>
FORCE_INLINE void unpack_tiles(uint32_t h, uint32_t w, HalfRows half_rows, bool lower_half, bool whole_input) {
    using namespace ckernel;
    const uint32_t act_length = act_tile_length(h), weights = WHOLE_ACT_TILE + act_length;
    const uint32_t weights_length = w + rewind_length(w), next_length = act_length;
    if (!whole_input) {
        set_weight_faces(Channels::FIRST);
    }
    const auto act_tile = [&](uint32_t r, uint32_t more) __attribute__((always_inline)) {
        const bool half = HALF_ROWS && half_rows.contains(r);
        if (half) {
            issue(set_pixels(32));
            issue(SET_Y + (r == 0 && lower_half ? 2 : 0));
        }
        issue_replay(WHOLE_ACT_TILE, act_length + more);
        if (half) {
            issue(SET_Y);
            issue(set_pixels(64));
        }
    };
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            act_tile(r, weights_length + (r + 1 == h ? next_length : 0));
        }
    } else {
        for (uint32_t c = 0; c < w; ++c) {
            issue_replay(weights, 1);
            for (uint32_t r = 0; r < h; ++r) {
                act_tile(r, 0);
            }
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
        }
        issue_replay(weights + w, weights_length - w + next_length);
    }
    if (!whole_input) {
        set_weight_faces(Channels::BOTH);
    }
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
