// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A 3x3 conv with stride 2 from planes of 16 channels (Config::IN_PLANES).  Its windows touch every
// other pixel, but the unpacker takes consecutive ones (flat_conv_planes.hpp).  So the compute kernel first splits the
// input into four images of the size of the output, by whether the row and the column of a pixel are even or odd.  With
// p an output pixel and OW the width of the output, the windows find in them, as with stride 1,
//   window row  0:  even rows,  column 0: even columns at p,       columns -1, +1: odd columns at p - 1 and p,
//   window rows -1, +1: the same in the odd rows, OW pixels before that and there.
//
// F has the input as the splitting wants it: per plane, the even rows of the image, one after the other, then the odd
// ones.  Consecutive output pixels are two apart in both, also from one row to the next.  The data-movement kernels
// read them from the faces of the tiles (read_pairs in flat_conv_common.hpp).
//
// Splitting is a matmul: 16 pixels in SrcA, times rows of an identity matrix of which every other one is left out, are
// the 8 even (or odd) ones.  Two fidelity phases take all bits of a bfloat16, so the products are exact, for finite
// pixels: the matrix engine does not follow IEEE 754 for infinities and NaNs, and here one meets the zeros of the
// matrix. The images come out of DST as one stream of faces, image after image and plane after plane, into CB_ACT.
#pragma once
#include <cstdint>
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_args.hpp"

// Must match conv2d_flat_layout.
template <typename Cfg>
struct Split {
    static constexpr uint32_t FACE = 512, PAIR = 64;                     // bytes; a pair of pixels of a plane
    static constexpr Derived OW{[]() constexpr { return Cfg::W / 2; }};  // of the output
    static constexpr Derived PIXELS{[]() constexpr { return 16 * Cfg::FACE_ROWS; }};
    // F, in pairs: the even rows from the pair of the pixel before the core's first output pixel on, the odd ones from
    // a row before that.
    static constexpr Derived ODD_ROWS{[]() constexpr { return PIXELS + 1; }};
    static constexpr Derived F_PLANE_BYTES{[]() constexpr {
        const uint32_t pairs = ODD_ROWS + OW + PIXELS + 1;
        return (pairs * PAIR + FACE - 1) / FACE * FACE;
    }};

    // The images: even rows, their even and odd columns; odd rows, likewise.
    struct Image {
        uint32_t pair;          // of F, where it starts: at the first output pixel or, odd columns, the one before
        uint32_t start, faces;  // in a plane of images
    };
    static constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
    static constexpr Derived PLANE_FACES{[]() constexpr { return Cfg::PLANE_BYTES / FACE; }};
    struct Images {
        Image image[4];
    };
    static constexpr Images images() {
        const uint32_t odd_rows = ODD_ROWS, faces = PIXELS / 16, above = div_up(OW, 16);
        const uint32_t second = faces, third = 2 * faces + 1, fourth = third + faces + above;
        return {
            {{1, 0, faces},
             {0, second, faces + 1},
             {odd_rows + 1, third, faces + above},
             {odd_rows, fourth, PLANE_FACES - fourth}}};
    }
    static constexpr uint32_t FIRST_PLANE = Cfg::SKIP_FIRST_HALF;
    static constexpr Derived END_PLANE{[]() constexpr { return Cfg::PLANES - Cfg::SKIP_LAST_HALF; }};
    static constexpr Derived STREAM_TILES{
        []() constexpr { return div_up((END_PLANE - FIRST_PLANE) * PLANE_FACES, 4); }};
    // In CB_ACT behind them, from the reader: a face of zeros (as with stride 1), and the matrix.
    static constexpr Derived ZEROS{[]() constexpr { return (Cfg::template CB_TILES<CB_ACT> - 1) * TILE_BYTES; }};
    static constexpr Derived MATRIX{[]() constexpr { return ZEROS + FACE; }};
};

#ifdef COMPILE_FOR_TRISC
namespace flat_split {
using namespace ckernel;
constexpr uint32_t DST_FACES = 32;  // of half of DST
constexpr uint32_t DST_TILES = DST_FACES / 4;

#ifdef TRISC_UNPACK
template <typename Cfg>
inline void init_unpack() {
    using S = Split<Cfg>;
    // Of SrcA's unpacker: Z counts faces, at most 255 to a plane of F, and W those planes.
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(S::F_PLANE_BYTES / S::FACE);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_B, FACE_R_DIM * FACE_C_DIM - 1, 0);
    // 32 pixels, for a face of an image.
    constexpr uint32_t PIXELS =
        TT_OP_UNPACR(p_srcs::SrcA, 0b00'00'00'10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    ckernel_unpack_template(false, false, PIXELS, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, PIXELS, TT_OP_NOP, TT_OP_NOP)
        .program();
}
// Addresses in 16-byte units.  wait() returns when F and the matrix are there.
template <typename Cfg, typename Wait>
inline void unpack(const typename Split<Cfg>::Images& images, uint32_t f, uint32_t matrix, Wait wait) {
    using namespace ckernel::unpacker;
    using S = Split<Cfg>;
    const uint32_t end_plane = S::END_PLANE;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(f - 1, matrix - 1, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    wait();
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    for (uint32_t plane = S::FIRST_PLANE; plane < end_plane; ++plane) {
        TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_W, plane);
        for (const auto& image : images.image) {
            constexpr uint32_t PAIRS_PER_FACE = S::FACE / S::PAIR;
            const uint32_t x = image.pair % PAIRS_PER_FACE * (S::PAIR / 2);
            TT_SETADCXX(p_setadc::UNP_A, x + 2 * FACE_R_DIM * FACE_C_DIM - 1, x);
            TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Z, image.pair / PAIRS_PER_FACE);
            TT_MOP(0, image.faces - 1, 0);  // at most 128
        }
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
    // What the LLK expects.
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(TILE_NUM_FACES);
}
#endif

#ifdef TRISC_MATH
constexpr uint32_t REPLAY_START = math::replay_buf_offset, REPLAY_LENGTH = 4;
inline void init_math() {
    constexpr uint32_t NEXT_ROWS = ADDR_MOD_0, NEXT_PHASE = ADDR_MOD_1, NEXT_FACE = ADDR_MOD_2;
    constexpr addr_mod_t::addr_mod_src_t CLEAR{.incr = 0, .clr = 1, .cr = 1};
    addr_mod_t{.srca = {.incr = 16}, .dest = {.incr = 8}}.set(NEXT_ROWS);
    addr_mod_t{.srca = CLEAR, .dest = {.incr = -8}, .fidelity = {.incr = 1}}.set(NEXT_PHASE);
    addr_mod_t{.srca = CLEAR, .dest = {.incr = 8}, .fidelity = {.incr = 0, .clr = 1}}.set(NEXT_FACE);
    load_replay_buf(REPLAY_START, REPLAY_LENGTH, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_PHASE, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
        TTI_MVMUL(p_setrwc::CLR_A, 0, NEXT_FACE, 0);
    });
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::_configure_default_zero_flag_state_();
}
// next_dst(): hands the half of DST that is full over and waits for the other one.
template <typename Cfg, typename NextDst>
inline void split(const typename Split<Cfg>::Images& images, NextDst next_dst) {
    using S = Split<Cfg>;
    const uint32_t end_plane = S::END_PLANE;
    uint32_t left = DST_FACES;
    for (uint32_t plane = S::FIRST_PLANE; plane < end_plane; ++plane) {
        for (uint32_t i = 0; i < 4; ++i) {
            if (i % 2 == 0) {
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_B);
            } else {
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 8, 0, p_setrwc::SET_B);  // the rows for odd columns
            }
            for (uint32_t faces = images.image[i].faces; faces > 0; --faces, --left) {
                if (left == 0) {
                    next_dst();
                    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                    left = DST_FACES;
                }
                TTI_REPLAY(REPLAY_START, REPLAY_LENGTH, 0, 0);
            }
        }
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}
#endif
}  // namespace flat_split
#endif
