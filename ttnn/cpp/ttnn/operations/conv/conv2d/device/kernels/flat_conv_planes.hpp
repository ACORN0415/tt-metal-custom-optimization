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
constexpr uint32_t Z0_1 = 0b00'00'00'01, Z1_1 = 0b00'01'00'00, NEXT_TILE = 0b00'00'01'11;  // UNPACR's address modes
// In the replay buffer: a weight tile, an activation tile, the last face of one that is not complete yet, zeros over a
// pixel of it, and over its last one.
constexpr uint32_t WEIGHT_TILE = 0, ACT_TILE = 1, ACT_TILE_LENGTH = 9, FIRST_FACES_LENGTH = 6;
constexpr uint32_t LAST_FACE = ACT_TILE + ACT_TILE_LENGTH, LAST_FACE_LENGTH = 2;
constexpr uint32_t ZERO_PIXEL = LAST_FACE + LAST_FACE_LENGTH, ZERO_PIXEL_LENGTH = 3;
constexpr uint32_t LAST_ZERO_PIXEL = ZERO_PIXEL + ZERO_PIXEL_LENGTH, LAST_ZERO_PIXEL_LENGTH = 5;
constexpr uint32_t REPLAY_LENGTH = LAST_ZERO_PIXEL + LAST_ZERO_PIXEL_LENGTH;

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
    });
    // The operand that changes with every product (llk_math_matmul keeps the other one for a row or a column).
    ckernel_unpack_template mop(
        false,
        false,
        w >= h ? TT_OP_REPLAY(WEIGHT_TILE, 1, 0, 0) : TT_OP_REPLAY(ACT_TILE, ACT_TILE_LENGTH, 0, 0),
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP);
    mop.program();
}

// The pixels of the activation tiles of a matmul_block that are zero: `first` (counted from the start of the first
// tile) and every W-th one after it.  Where the zeros are, from there: `face` faces and `datum` datums on.
struct RowEnds {
    uint32_t first, face, datum;
};
template <uint32_t W>
FORCE_INLINE void unpack_with_zeros(RowEnds& z) {
    using namespace ckernel;
    z.face -= 2;  // Z counts on
    if (z.first >= 32) {
        TTI_REPLAY(ACT_TILE, ACT_TILE_LENGTH, 0, 0);
        z.first -= 32;
        return;
    }
    TTI_REPLAY(ACT_TILE, FIRST_FACES_LENGTH, 0, 0);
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
// consecutive weight tiles from `weights` on (addresses in 16-byte units).
template <uint32_t W, bool HAS_ROW_ENDS>
FORCE_INLINE void unpack(uint32_t act, uint32_t weights, uint32_t h, uint32_t w, RowEnds ends) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(weights - 1, act - 1, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            if constexpr (HAS_ROW_ENDS) {
                unpack_with_zeros<W>(ends);
            } else {
                TTI_REPLAY(ACT_TILE, ACT_TILE_LENGTH, 0, 0);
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
                    unpack_with_zeros<W>(e);
                }
            } else {
                TT_MOP(0, h - 1, 0);
            }
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);
        }
        TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001);
    }
    if (w >= h) {
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_PACK
// The packer takes the faces of a plane, 0 and 2 or 1 and 3 of every tile of a column, in one run of PACRs, and moves
// on to the next plane.
inline void init_pack(uint32_t plane_bytes) {
    using namespace ckernel;
    using namespace ckernel::packer;
    addr_mod_pack_t{.y_src = {.incr = 4}}.set(ADDR_MOD_0);                       // 4 rows
    addr_mod_pack_t{.y_src = {.clr = 1}, .z_src = {.incr = 1}}.set(ADDR_MOD_1);  // two faces on
    addr_mod_pack_t{.y_src = {.clr = 1}, .z_src = {.clr = 1}}.set(ADDR_MOD_2);
    constexpr auto pacr = [](uint32_t addr_mod, uint32_t last) {
        return TT_OP_PACR(
            p_pacr::CFG_CTXT_0,
            p_pacr::NO_ROW_PAD_ZERO,
            p_pacr::DST_ACCESS_NORMAL_MODE,
            addr_mod,
            p_pacr::ADDR_CNT_CTXT_0,
            0,
            p_pacr::ALL_INTF_ACTIVE,
            0,
            0,
            p_pacr::NO_CTXT_CTRL,
            0,
            last);
    };
    ckernel_template mop(2, FACE_R_DIM / 4, pacr(ADDR_MOD_0, 0));
    mop.set_last_inner_loop_instr(pacr(ADDR_MOD_1, 0));
    mop.set_last_outer_loop_instr(pacr(ADDR_MOD_2, 1));
    mop.program();
    // Z steps over two faces, W (the plane) over one.  What CFGSHIFTMASK adds to the address.
    TTI_SETDMAREG(0, 2 * 512, 0, LO_16(p_gpr_pack::TMP1));
    TTI_SETDMAREG(0, 512, 0, HI_16(p_gpr_pack::TMP1));
    TT_SETDMAREG(0, plane_bytes / 16, 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TTI_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::TMP1, p_cfg::WRCFG_32b, PCK0_ADDR_CTRL_ZW_REG_0_Zstride_ADDR32);
    TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
}
// The two planes of the tiles in DST, a column of them.
FORCE_INLINE void pack_column() {
    using namespace ckernel;
#pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        if (half == 0) {
            TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
        } else {
            TTI_SETADCZW(p_setadc::PAC, 0, 0, 1, 0, 0b0011);
        }
        ckernel_template::run();
        TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
        TTI_NOP;
    }
}
#endif

}  // namespace flat_planes
