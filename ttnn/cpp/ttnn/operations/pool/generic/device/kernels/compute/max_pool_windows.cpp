// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MaxPoolWindowsProgramFactory compute, Blackhole only.  The input is a plane of 16 channels: 32 bytes per pixel, in
// raster order.  The unpacker takes any run of up to 16 pixels of a row, wherever it starts, into 16 rows of SrcA whose
// rest is -inf, and GMPOOL makes the maximum of them in one instruction.  So pool i of the chain comes straight from
// the input, with a window of (i + 1) * (kernel - 1) + 1 pixels: one pass over the rows, one over the columns.
//
// Both passes are the same code: the window slides along the lines of the plane, and for every place of it the unpacker
// goes down all lines before the next place.  That writes the transposed plane, whose lines are the columns.  It also
// means that the window is cut off at the edges of the image only between two places, not for every pixel.
//
// GMPOOL writes the first of four rows of DST and zeros to the others.  The packer reads four rows that are 16 apart,
// so it takes four pixels per instruction and nothing has to be compacted.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"

namespace {

constexpr uint32_t CB_IN = get_compile_time_arg_val(0);    // a page is a plane of all images
constexpr uint32_t CB_ONES = get_compile_time_arg_val(1);  // 16 times 1.0
constexpr uint32_t CB_MID = get_compile_time_arg_val(2);   // a page is the transposed plane of an image
constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);   // a page is a plane of an image
constexpr uint32_t N = get_compile_time_arg_val(4);
constexpr uint32_t H = get_compile_time_arg_val(5);
constexpr uint32_t W = get_compile_time_arg_val(6);
constexpr uint32_t RADIUS = get_compile_time_arg_val(7);
constexpr uint32_t POOLS = get_compile_time_arg_val(8);
constexpr uint32_t POOLS_AT_ONCE = get_compile_time_arg_val(9);  // that CB_MID and CB_OUT have room for

constexpr uint32_t PIXEL = 32 / 16;  // in the units of L1 addresses

constexpr uint32_t DST_UNITS = 8;  // a unit of DST is 64 rows, for 16 pixels
constexpr uint32_t CHUNK = 128;    // the most lines that fit in DST

constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
constexpr uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }

#ifdef TRISC_UNPACK
// In the replay buffer: -inf everywhere, three windows, and the fourth one, which completes the bank.
constexpr uint32_t BANK = 0, BANK_LENGTH = 5;
constexpr uint32_t NEXT_LINE_AND_BLOCK = 0b00'01'00'01;  // UNPACR's address mode: Z of L1 and of SrcA

template <uint32_t DONE>
FORCE_INLINE void unpack_window() {
    TTI_UNPACR(p_srcs::SrcA, NEXT_LINE_AND_BLOCK, 0, 0, 0, 1, DONE, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}
#endif
#ifdef TRISC_MATH
constexpr auto NEXT_BLOCK = ckernel::ADDR_MOD_0, NEXT_BANK = ckernel::ADDR_MOD_1, NEXT_UNIT = ckernel::ADDR_MOD_2;
constexpr uint32_t UNIT = 0, TAIL_UNIT = 16;  // in the replay buffer
#endif
#ifdef TRISC_PACK
constexpr auto NEXT_ROWS = ckernel::ADDR_MOD_0, NEXT_UNIT = ckernel::ADDR_MOD_1;

template <uint32_t PIXELS>
FORCE_INLINE void pack_pixels(uint32_t addr_mod, uint32_t last) {
    TT_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_STRIDED_MODE,
        addr_mod,
        p_pacr::ADDR_CNT_CTXT_0,
        0,
        (1 << PIXELS) - 1,
        0,
        0,
        p_pacr::NO_CTXT_CTRL,
        0,
        last);
}
#endif

void init() {
#ifdef TRISC_UNPACK
    using namespace ckernel;
    // X counts pixels' channels, Y pixels, Z lines and W chunks of them (see Pass::init).
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(16 << 16 | 16);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    load_replay_buf(BANK, BANK_LENGTH, [] {
        TTI_UNPACR_NOP(
            p_srcs::SrcA,
            0,
            0,
            0,
            0,
            p_unpacr_nop::WAIT_LIKE_UNPACR,
            0,
            p_unpacr_nop::CLR_SRC_NEGINF,
            p_unpacr_nop::CLR_SRC);
        unpack_window<0>();
        unpack_window<0>();
        unpack_window<0>();
        unpack_window<1>();
    });
    // GMPOOL scales by SrcB.  One bank with 1.0 stays there to the end.
    cb_wait_front(CB_ONES, 1);
    get_cfg_pointer()[THCON_SEC1_REG3_Base_address_ADDR32] = get_local_cb_interface(CB_ONES).fifo_rd_ptr - 1;
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_SETADCXX(p_setadc::UNP_B, FACE_C_DIM - 1, 0);
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
#endif
#ifdef TRISC_MATH
    using namespace ckernel;
    _llk_math_reconfig_remap_(true);  // the packer's rows are 16 apart
    TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_0, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    addr_mod_t{.srca = {.incr = 16}}.set(NEXT_BLOCK);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}}.set(NEXT_BANK);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .dest = {.incr = 64}}.set(NEXT_UNIT);
#endif
#ifdef TRISC_PACK
    using namespace ckernel;
    addr_mod_pack_t{.y_src = {.incr = 4}}.set(NEXT_ROWS);
    addr_mod_pack_t{.y_src = {.clr = 1}, .z_src = {.incr = 1}}.set(NEXT_UNIT);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(64 * FACE_C_DIM * 2);
#endif
}

void finish() {
    UNPACK((cb_pop_front(CB_ONES, 1)));
    MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
}

// Maxima along the lines of a plane.
template <uint32_t LINES, uint32_t LENGTH>
struct Pass {
    static constexpr uint32_t CHUNKS = div_up(LINES, CHUNK), LAST_CHUNK = LINES - (CHUNKS - 1) * CHUNK;
    static constexpr uint32_t TAIL = LAST_CHUNK % 16;

    static void init() {
#ifdef TRISC_UNPACK
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
        ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1, 0, 0x00ff00ff>(CHUNK << 16 | LENGTH);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010);  // W: the first chunk
#endif
#ifdef TRISC_MATH
        record<UNIT, 16>();
        if constexpr (TAIL > 0) {
            record<TAIL_UNIT, TAIL>();
        }
#endif
    }

#ifdef TRISC_UNPACK
    template <uint32_t PIXELS>
    static FORCE_INLINE void unpack_chunk() {
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < PIXELS / 4; ++i) {
            TTI_REPLAY(BANK, BANK_LENGTH, 0, 0);
        }
        if constexpr (PIXELS % 4 > 0) {
            TTI_REPLAY(BANK, PIXELS % 4, 0, 0);
            unpack_window<1>();
        }
    }

    // `plane` is an address in L1.
    static void unpack(uint32_t plane, uint32_t radius) {
        using namespace ckernel;
        wait_for_next_context(2);
        get_cfg_pointer()
            [unp_cfg_context == 0 ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32] =
                plane - 1;
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        // The window around pixel i, as far as it is in the image.
        uint32_t first = TT_OP_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Y, 0);
        constexpr uint32_t ONE_PIXEL = TT_OP_SETADCXX(0, 16, 0) - TT_OP_SETADCXX(0, 0, 0);
        uint32_t size = TT_OP_SETADCXX(p_setadc::UNP_A, 16 - 1, 0) + min(radius, LENGTH - 1) * ONE_PIXEL;
        for (uint32_t i = 0; i < LENGTH; ++i) {
            instrn_buffer[0] = first;
            instrn_buffer[0] = size;
            if constexpr (CHUNKS > 1) {
                for (uint32_t chunk = 0; chunk + 1 < CHUNKS; ++chunk) {
                    TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_W, chunk);
                    unpack_chunk<CHUNK>();
                }
                TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_W, CHUNKS - 1);
            }
            unpack_chunk<LAST_CHUNK>();
            if (i + radius + 1 < LENGTH) {
                size += ONE_PIXEL;
            }
            if (i >= radius) {
                size -= ONE_PIXEL;
                ++first;
            }
        }
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }
#endif

#ifdef TRISC_MATH
    // The maxima of 16 pixels, or fewer at the end of a chunk, where the bank of SrcA may not be full.
    template <uint32_t AT, uint32_t PIXELS>
    static void record() {
        ckernel::load_replay_buf(AT, PIXELS, [] {
            [&]<uint32_t... I>(std::integer_sequence<uint32_t, I...>) {
                (
                    [&] {
                        constexpr bool last = I + 1 == PIXELS, bank_done = last || I % 4 == 3;
                        TTI_GMPOOL(
                            bank_done ? p_setrwc::CLR_A : p_setrwc::CLR_NONE,
                            p_gpool::DIM_16X16,
                            last ? NEXT_UNIT : (bank_done ? NEXT_BANK : NEXT_BLOCK),
                            p_gpool::INDEX_DIS,
                            I % 4 * 16 + I / 4 * 4);
                    }(),
                    ...);
            }(std::make_integer_sequence<uint32_t, PIXELS>{});
        });
    }
#endif

    template <uint32_t PIXELS>
    static FORCE_INLINE void math_chunk() {
#ifdef TRISC_MATH
#pragma GCC unroll 8
        for (uint32_t i = 0; i < PIXELS / 16; ++i) {
            TTI_REPLAY(UNIT, 16, 0, 0);
        }
        if constexpr (PIXELS % 16 > 0) {
            TTI_REPLAY(TAIL_UNIT, PIXELS % 16, 0, 0);
        }
#endif
    }

    template <uint32_t PIXELS>
    static FORCE_INLINE void pack_chunk(bool end_of_plane) {
#ifdef TRISC_PACK
#pragma GCC unroll 32
        for (uint32_t i = 0; i < div_up(PIXELS, 4) - 1; ++i) {
            pack_pixels<4>(i % 4 == 3 ? NEXT_UNIT : NEXT_ROWS, 0);
        }
        pack_pixels<(PIXELS - 1) % 4 + 1>(NEXT_UNIT, end_of_plane);
#endif
    }

    // Maxima into the plane at the end of cb_out.
    static void math_and_pack(uint32_t cb_out) {
        cb_reserve_back(cb_out, 1);
        PACK((ckernel::packer::program_packer_destination(get_local_cb_interface(cb_out).fifo_wr_ptr - 1)));
        uint32_t room = 0;
        const auto chunk = [&]<uint32_t PIXELS>(bool first, bool last) __attribute__((always_inline)) {
            constexpr uint32_t units = div_up(PIXELS, 16);
            if (room < units) {
                if (!first) {
                    end_section();
                }
                begin_section();
                room = DST_UNITS;
            }
            math_chunk<PIXELS>();
            pack_chunk<PIXELS>(last);
            room -= units;
        };
        for (uint32_t i = 0; i < LENGTH; ++i) {
            for (uint32_t c = 0; c + 1 < CHUNKS; ++c) {
                chunk.template operator()<CHUNK>(i + c == 0, false);
            }
            chunk.template operator()<LAST_CHUNK>(i + CHUNKS == 1, i + 1 == LENGTH);
        }
        end_section();
        cb_push_back(cb_out, 1);
    }
    static FORCE_INLINE void begin_section() {
        tile_regs_acquire();
        tile_regs_wait();
        PACK((TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011)));
        PACK((TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0011)));
    }
    static FORCE_INLINE void end_section() {
        tile_regs_commit();
        MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D)));
        tile_regs_release();
    }
};

}  // namespace

void kernel_main() {
    // Which pools this core makes: number i is pool i % POOLS of channel group i / POOLS.
    uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(CB_IN, CB_ONES, CB_MID);
    init();
    using Rows = Pass<H, W>;
    using Columns = Pass<W, H>;
    for (uint32_t pools; begin < end; begin += pools) {
        const uint32_t first = begin % POOLS;
        pools = min(POOLS - first, end - begin);
        cb_wait_front(CB_IN, 1);
        for (uint32_t done = 0, now; done < pools; done += now) {
            now = min(pools - done, POOLS_AT_ONCE);
            const uint32_t least = (first + done + 1) * RADIUS;
            Rows::init();
            for (uint32_t i = 0; i < now; ++i) {
                for (uint32_t image = 0; image < N; ++image) {
                    UNPACK((Rows::unpack(
                        get_local_cb_interface(CB_IN).fifo_rd_ptr + image * H * W * PIXEL, least + i * RADIUS)));
                    Rows::math_and_pack(CB_MID);
                }
            }
            if (done + now == pools) {
                cb_pop_front(CB_IN, 1);
            }
            Columns::init();
            for (uint32_t i = 0; i < now; ++i) {
                for (uint32_t image = 0; image < N; ++image) {
                    cb_wait_front(CB_MID, 1);
                    UNPACK((Columns::unpack(get_local_cb_interface(CB_MID).fifo_rd_ptr, least + i * RADIUS)));
                    cb_pop_front(CB_MID, 1);
                    Columns::math_and_pack(CB_OUT);
                }
            }
        }
    }
    finish();
}
