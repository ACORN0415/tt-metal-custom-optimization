// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The math thread's part of a subblock: the MVMULs of llk_math_matmul, but
// - where only the left half of a tile is in use (16 channels), just those of its faces: half as many for the input
//   channels, half for the output channels;
// - nothing in between: the last MVMUL of a tile also releases the operand and moves DST on to the next tile;
// and add_bias(), which gives what add_reuse_dest_tiles does and leaves the set-up for the products as it is.
#pragma once
#include <cstdint>

#ifdef TRISC_MATH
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
constexpr uint32_t JUMP = ADDR_MOD_6;  // of DST, to the next column of tiles or the first tile; the SFPU's, too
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

// In the SFPU's part of the replay buffer: for an activation tile with only 16 pixels, rows 0-15 of DST's tile.  By the
// same address modes: RIGHT_FACE takes DST from the end of a whole tile's face back to the top, here 32 rows too far.
constexpr uint32_t UPPER = 0, UPPER_ALL = 7, UPPER_HALF_OF_INPUT = 3;
constexpr uint32_t UPPER_HALF_OF_OUTPUT = UPPER + UPPER_ALL, UPPER_HALF = 3, UPPER_QUARTER = 1;
__attribute__((noinline)) void record_upper_half() {
    load_replay_buf(UPPER, UPPER_ALL + UPPER_HALF, [] {
        const auto channels = [] {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_FACE, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 32);
        };
        channels();
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_CHANNELS, 32);
        channels();

        TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, RIGHT_CHANNELS, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_ROWS, 0);
    });
}

// The tiles of a block with more rows than columns are done column by column.
FORCE_INLINE bool jumps_to_next_column(uint32_t h, uint32_t w) { return h > w && w > 1; }
// All of init() that depends on the size of a subblock.
__attribute__((noinline)) void set_size(uint32_t h, uint32_t w) {
    constexpr auto to_tile = [](int16_t tiles) {  // so many tiles on; 0: the first one
        constexpr addr_mod_t::addr_mod_src_t CLEAR{.incr = 0, .clr = 1, .cr = 1};
        return addr_mod_t{
            .srca = CLEAR,
            .srcb = CLEAR,
            .dest = {.incr = static_cast<int16_t>(tiles * 64), .clr = tiles == 0, .cr = 1},
            .fidelity = {.incr = 0, .clr = 1}};
    };
    if (!jumps_to_next_column(h, w)) {  // along a row, or the only column
        to_tile(1).set(NEXT_TILE);
        to_tile(0).set(JUMP);
    } else {
        static_assert(MOST_SUBBLOCK_TILES == 2 * 4);  // so w is 2, and h 3 or 4
        to_tile(2).set(NEXT_TILE);
        if (h == 3) {
            to_tile(1 - 2 * 2).set(JUMP);
        } else {
            to_tile(1 - 3 * 2).set(JUMP);
        }
    }
}

// Whenever something else has used the replay buffer or the address modes, for blocks of h x w tiles.  PLANES: the
// lower faces of SrcB come right behind the upper ones (flat_conv_planes.hpp), B0 B2 B1 B3.
template <bool PLANES>
__attribute__((noinline)) void init(uint32_t h, uint32_t w) {
    record();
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
    set_size(h, w);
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

FORCE_INLINE void issue(uint32_t instruction) { instrn_buffer[0] = instruction; }

FORCE_INLINE void set_dst_tile(uint32_t i) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(i);
}
// tile_regs_commit() in two parts: with the arithmetic in the first one, so that it is done when the math engine runs
// out of work.  Whoever goes on with the other half of DST starts at its first tile.
FORCE_INLINE uint32_t set_next_dst_half() {
    return TT_OP_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dest_offset_id == 0 ? DEST_REGISTER_HALF_SIZE : 0);
}
FORCE_INLINE void commit(uint32_t next_dst_half) {
    t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::MATH_PACK);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::WAIT_SFPU);
    issue(next_dst_half);
    update_dest_offset_id();
}

// The last instruction for a tile also gives source registers back, CLR_A, CLR_B or both, and may jump: what it takes
// to add that to an MVMUL or an ELWADD with NEXT_TILE.
constexpr uint32_t RELEASE_A = TT_OP_MVMUL(p_setrwc::CLR_A, 0, 0, 0) - TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, 0, 0);
constexpr uint32_t RELEASE_B = TT_OP_MVMUL(p_setrwc::CLR_B, 0, 0, 0) - TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, 0, 0);
constexpr uint32_t AND_JUMP = TT_OP_MVMUL(0, 0, JUMP, 0) - TT_OP_MVMUL(0, 0, NEXT_TILE, 0);
static_assert(
    TT_OP_ELWADD(p_setrwc::CLR_AB, 0, 0, JUMP, 0) - TT_OP_ELWADD(p_setrwc::CLR_NONE, 0, 0, NEXT_TILE, 0) ==
    RELEASE_A + RELEASE_B + AND_JUMP);

// Calls tile(row, last_column, then) for the h x w tiles of DST, in the order in which llk_unpack_AB_matmul gives the
// operands: one tile of the operand that has fewer of them, all of the other one, the next tile, ...: row by row if
// w >= h, else column by column.  then: to be added to the last instruction for the tile; AT_END: to that of the last
// one, too.  Returns the instruction that goes back to the first tile, 0 if that has been done.
template <uint32_t IN_ROW, uint32_t ROW_END, uint32_t IN_COLUMN, uint32_t COLUMN_END, uint32_t AT_END, typename Tile>
FORCE_INLINE uint32_t for_each_tile(uint32_t h, uint32_t w, Tile tile) {
    if (w >= h) {
        for (uint32_t r = 0; r < h; ++r) {
            for (uint32_t c = 1; c < w; ++c) {
                tile(r, false, IN_ROW);
            }
            tile(r, true, r + 1 < h ? ROW_END : ROW_END + AT_END + AND_JUMP);
        }
    } else {
        for (uint32_t c = 1; c <= w; ++c) {
            for (uint32_t r = 0; r + 1 < h; ++r) {
                tile(r, c == w, IN_COLUMN);
            }
            tile(h - 1, c == w, c < w ? COLUMN_END + AND_JUMP : COLUMN_END + AT_END + AND_JUMP);
        }
    }
    return jumps_to_next_column(h, w) ? TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D) : 0;
}

// The tiles of DST that are multiplied, or have a bias added, together.
struct Block {
    uint32_t h, w;
    // Of the rows with their bit in `half_rows` there are only 16 pixels; of the last column, only the first half.
    uint32_t half_rows;
    bool half_of_last_column;

    // A row or a column of tiles that all have the same products.
    FORCE_INLINE bool is_uniform() const { return h == 1 ? w == 1 || !half_of_last_column : w == 1 && half_rows == 0; }
    FORCE_INLINE uint32_t key() const { return h | w << 8 | half_rows << 16 | uint32_t{half_of_last_column} << 31; }
};

// The MVMULs of a tile: for every phase those that REPLAY has recorded, and one more, on DST rows from `dst` on.
struct TileProduct {
    uint32_t replay, next_phase, next_tile;
    constexpr TileProduct(uint32_t start, uint32_t length, uint32_t dst = 0) :
        replay(TT_OP_REPLAY(start, length, 0, 0)),
        next_phase(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_PHASE, dst)),
        next_tile(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, NEXT_TILE, dst)) {}
};
// By whether there are only 16 pixels, all of the input channels, all of the output channels.
constexpr TileProduct TILE_PRODUCTS[2][2][2] = {
    {{{REPLAY_START, QUARTER}, {REPLAY_START, HALF}}, {{REPLAY_START + HALF_OF_OUTPUT, HALF}, {REPLAY_START, ALL}}},
    {{{UPPER, UPPER_QUARTER}, {UPPER, UPPER_HALF_OF_INPUT, 32}},
     {{UPPER_HALF_OF_OUTPUT, UPPER_HALF}, {UPPER, UPPER_ALL, 32}}}};

// The instructions of a product of h x 1 activation tiles by 1 x w weight tiles, which is added to a block of DST.  All
// products of a block have the same ones, so they are worked out in advance: the RISC has to be faster than the MVMULs.
class Product {
    static constexpr uint32_t TILE_WORDS = 2 * PHASES;
    // All, or for a MOP: REPLAY, the last MVMUL of a phase, of a tile, of the last tile.
    uint32_t words[MOST_SUBBLOCK_TILES * TILE_WORDS + 1];
    uint32_t key = 0;
    uint16_t length;
    uint8_t tiles;        // of a MOP, otherwise 0
    bool in_mop = false;  // which has been programmed

    __attribute__((noinline)) void work_out(const Block& block, bool whole_input, bool may_be_mop) {
        in_mop = false;
        tiles = 0;
        if (may_be_mop && block.is_uniform()) {
            const TileProduct& tile = TILE_PRODUCTS[block.half_rows & 1][whole_input][!block.half_of_last_column];
            words[0] = tile.replay;
            words[1] = tile.next_phase;
            words[2] = tile.next_tile + (block.h == 1 ? RELEASE_A : RELEASE_B);
            words[3] = tile.next_tile + RELEASE_A + RELEASE_B + AND_JUMP;
            tiles = block.h * block.w;
            return;
        }
        uint32_t* end = words;
        const auto add = [&end](uint32_t instruction) __attribute__((always_inline)) { *end++ = instruction; };
        const uint32_t first_tile =
            for_each_tile<RELEASE_A, RELEASE_A + RELEASE_B, RELEASE_B, RELEASE_A + RELEASE_B, 0>(
                block.h, block.w, [&](uint32_t r, bool last_column, uint32_t then) __attribute__((always_inline)) {
                    const TileProduct& tile = TILE_PRODUCTS[block.half_rows >> r & 1][whole_input]
                                                           [!(last_column && block.half_of_last_column)];
                    for (uint32_t phase = 1; phase < PHASES; ++phase) {
                        add(tile.replay);
                        add(tile.next_phase);
                    }
                    add(tile.replay);
                    add(tile.next_tile + then);
                });
        if (first_tile != 0) {
            add(first_tile);
        }
        length = end - words;
    }
    __attribute__((noinline)) void program_mop(Product*& owner) {
        release_mop(owner);
        in_mop = true;
        owner = this;
        ckernel_template mop(tiles, PHASES, words[0], words[1]);
        mop.set_last_inner_loop_instr(words[2]);
        mop.set_last_outer_loop_instr(words[3]);
        mop.program();
    }

public:
    // whole_input: otherwise only one half of the input channels is in use.  may_be_mop: there is only one MOP, which
    // can do the products of a row or a column of tiles that are all alike; set_up() is needed for it then.
    FORCE_INLINE void set(const Block& block, bool whole_input, bool may_be_mop) {
        const uint32_t new_key = block.key() | uint32_t{may_be_mop} << 7;
        if (key != new_key) {
            key = new_key;
            work_out(block, whole_input, may_be_mop);
        }
    }
    // Before products are run.  owner: whose the MOP is.
    FORCE_INLINE void set_up(Product*& owner) {
        if (tiles != 0 && !in_mop) {
            program_mop(owner);
        }
    }
    // Whenever something else has used the MOP.
    static FORCE_INLINE void release_mop(Product*& owner) {
        if (owner != nullptr) {
            owner->in_mop = false;
            owner = nullptr;
        }
    }
    // Adds `count` products.
    FORCE_INLINE void run(uint32_t count) const {
        if (tiles != 0) {
            for (; count > 0; --count) {
                if (is_throttled()) [[unlikely]] {
                    run_throttled();
                } else {
                    ckernel_template::run();
                }
            }
            return;
        }
        for (; count > 0; --count) {
            if (is_throttled()) [[unlikely]] {
                run_throttled();
                continue;
            }
            const uint32_t *word = words, *const end = words + length;
            for (; word + 4 <= end; word += 4) {
                const uint32_t a = word[0], b = word[1], c = word[2], d = word[3];
                issue(a);
                issue(b);
                issue(c);
                issue(d);
            }
            for (; word != end; ++word) {
                issue(*word);
            }
        }
    }

private:
    static void issue_throttled(uint32_t word) {
        if (word >> 24 == TT_OP_REPLAY(0, 0, 0, 0) >> 24) {
            replay_throttled(word >> 14 & 0x3ff, word >> 4 & 0x3ff);
        } else {
            issue(word);
        }
    }
    __attribute__((noinline)) void run_throttled() const {
        if (tiles == 0) {
            for (uint32_t i = 0; i < length; ++i) {
                issue_throttled(words[i]);
            }
            return;
        }
        for (uint32_t tile = 1; tile <= tiles; ++tile) {
            for (uint32_t phase = 1; phase < PHASES; ++phase) {
                issue_throttled(words[0]);
                issue_throttled(words[1]);
            }
            issue_throttled(words[0]);
            issue_throttled(words[tile < tiles ? 2 : 3]);
        }
    }
};

// DST = DST + bias, by way of SrcB: DST += bias would round some sums the other way.  All rows of a bias tile are the
// same, so SrcA only has to move on for the right half, by the address modes of the products.
template <uint32_t ROW, uint32_t TO>  // a face of DST to rows TO.. of SrcB
FORCE_INLINE void move_face() {
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO, STAY, p_movd2b::MOV_4_ROWS, ROW);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 4, STAY, p_movd2b::MOV_4_ROWS, ROW + 4);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 8, STAY, p_movd2b::MOV_4_ROWS, ROW + 8);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + TO + 12, STAY, p_movd2b::MOV_4_ROWS, ROW + 12);
}
// Four rows of DST to rows `to`.. of SrcB.
constexpr uint32_t move_rows(uint32_t row, uint32_t to) {
    return TT_OP_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + to, STAY, p_movd2b::MOV_4_ROWS, row);
}
constexpr uint32_t add_rows(uint32_t then) {
    return TT_OP_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, then, 0);
}
// move_lower_face: the first instruction that moves the lower face of DST to where LOWER_FACE goes in SrcB.
FORCE_INLINE void add_bias_tile(bool whole, uint32_t then, uint32_t move_lower_face) {
    const auto add_half = [move_lower_face](uint32_t last) __attribute__((always_inline)) {
        constexpr uint32_t NEXT = move_rows(4, 4) - move_rows(0, 0);
        move_face<0, 0>();
        issue(move_lower_face);
        issue(move_lower_face + NEXT);
        issue(move_lower_face + 2 * NEXT);
        issue(move_lower_face + 3 * NEXT);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, LOWER_FACE, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        issue(last);
    };
    if (whole) {
        add_half(add_rows(RIGHT_FACE));
    }
    add_half(add_rows(NEXT_TILE) + then);
}
// Only the upper faces.
FORCE_INLINE void add_bias_upper_half(bool whole, uint32_t then) {
    move_face<0, 0>();
    if (whole) {
        move_face<16, 16>();
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
        TTI_INCRWC(0, 0, 0, 8);  // SrcA, to the right face
        TTI_INCRWC(0, 0, 0, 8);
    }
    TTI_ELWADD(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, NEXT_ROWS, 0);
    issue(add_rows(NEXT_TILE) + then);
}
__attribute__((noinline, noclone)) void add_bias(const Block& block, bool planes) {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCB_VLD);  // MOVD2B does not wait for the bank
    const uint32_t move_lower_face = planes ? move_rows(32, 16) : move_rows(32, 32);
    const uint32_t first_tile = for_each_tile<RELEASE_A, RELEASE_A, 0, RELEASE_A, RELEASE_B>(
        block.h, block.w, [&](uint32_t r, bool last_column, uint32_t then) __attribute__((always_inline)) {
            const bool whole = !(last_column && block.half_of_last_column);
            if ((block.half_rows >> r & 1) != 0) {
                add_bias_upper_half(whole, then);
            } else {
                add_bias_tile(whole, then, move_lower_face);
            }
        });
    if (first_tile != 0) {
        issue(first_tile);
    }
}

}  // namespace flat_math
#endif
