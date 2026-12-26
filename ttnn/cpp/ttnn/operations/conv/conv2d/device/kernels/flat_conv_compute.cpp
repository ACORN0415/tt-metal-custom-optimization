// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory compute: untilize the input tile rows into F; tilize the activation matrix straight out
// of the images of flat_conv_common.hpp by moving the read pointer of cb_f (neither with Config::IN_PLANES, see
// flat_conv_planes.hpp); multiply by the weights; bias (a full tile per column, every row the same), activation and
// residual are applied in DST.  A 1x1 conv only has the second half: its activation matrix is the input, pushed tile
// row by tile row by the reader.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_args.hpp"
#ifdef ARCH_BLACKHOLE
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_math.hpp"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_planes.hpp"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_split.hpp"
#endif
#ifdef FLAT_SILU
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_silu.hpp"
#elif defined(SFPU_OP_INIT_ACTIVATION)
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#endif

struct Compute {
    const uint32_t region = cb_region_start();
    // Of the step, from the core's first output tile on: tile halves with channels, and pixels.
    int32_t out_halves = 0;
    uint32_t out_rows = 0;  // 0 as long as there has been no work with an activation
    uint32_t pack_run = 0;  // tiles per run of the packer's MOP; 0: not known

    template <typename Part>
    FORCE_INLINE void run(uint32_t step) {
        run_step<typename Part::Cfg>(step);
    }

private:
#ifdef FLAT_SILU
    static constexpr bool OWN_ACTIVATION = true;
#else
    static constexpr bool OWN_ACTIVATION = false;
#endif
    // On the math engine, not by the packer.
    template <typename Cfg>
    static constexpr bool ADDS_RESIDUAL = Cfg::HAS_RESIDUAL && !Cfg::RESIDUAL_IN_OUTPUT;

    // For what a step's first product needs, or its first subblock.
    template <typename Cfg>
    static FORCE_INLINE void wait_for_operands() {
        cb_wait_front(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
        if constexpr (Cfg::HAS_BIAS) {
            cb_wait_front(CB_BIAS, Cfg::KC);
        }
        if constexpr (ADDS_RESIDUAL<Cfg>) {
            cb_wait_front(CB_RESIDUAL, Cfg::template CB_TILES<CB_RESIDUAL>);
        }
        if constexpr (Cfg::IN_PLANES && Cfg::STRIDE == 1) {
            cb_wait_front(CB_READY_READER, 1);
            cb_wait_front(CB_READY_WRITER, 1);
        } else if constexpr (Cfg::IN_PLANES) {
            cb_wait_front(CB_ACT, Split<Cfg>::STREAM_TILES);
        }
    }

    template <typename Cfg>
    __attribute__((noinline)) void run_step(uint32_t step) {
        constexpr uint32_t KERNEL = Cfg::KERNEL, KC = Cfg::KC, CHUNK_ROWS = Cfg::CHUNK_ROWS;
        constexpr uint32_t SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        constexpr uint32_t ACT = KERNEL == 1 ? CB_SRC : CB_ACT;
        constexpr uint32_t ACT_W = act_width<Cfg>(), RESIDUAL_TILES = Cfg::template CB_TILES<CB_RESIDUAL>;
        const FlatGeometry g = flat_geometry(step);
        if (g.nt == 0) {
            return;
        }
        set_up_circular_buffers<Cfg>(region, step);
        if constexpr (Cfg::HAS_ACTIVATION || Cfg::OUT_HALVES % 2 == 1) {
            out_halves = static_cast<int32_t>(Cfg::OUT_HALVES - 2 * step_arg(step, ARG_K0));
            const uint32_t end = Cfg::HALF_ROWS && 16 * g.end < Cfg::OUT_PIXELS ? 16 * g.end : Cfg::OUT_PIXELS;
            out_rows = end - 32 * g.t0;
        }
        if constexpr (KERNEL == FLAT_UPSAMPLE) {
            untilize_to_images<Cfg::Ct>(g.nv, CB_ACT, Cfg::Ct, CB_OUT);
            pop_images(g.nv * Cfg::Ct);
            tilize_output(g.nt, Cfg::Ct);
            return;
        }
        uint32_t base = 0;
        if constexpr (Cfg::IN_PLANES) {
            UNPACK((flat_planes::init_step()));
            if constexpr (Cfg::STRIDE == 1) {
                UNPACK((base = cb_start(CB_F) + static_cast<uint32_t>(static_cast<int32_t>(g.first * 16) - g.f0) * 2));
            } else {
                split_input<Cfg>();
                UNPACK((base = cb_start(CB_ACT) - Cfg::SKIP_FIRST_HALF * (Cfg::PLANE_BYTES / 16)));
            }
        } else if constexpr (KERNEL == 3) {
            base = untilize_input<Cfg>(g);
        }

        for (uint32_t chunk = 0; chunk < g.nt; chunk += CHUNK_ROWS) {
            const uint32_t rows = g.nt - chunk < CHUNK_ROWS ? g.nt - chunk : CHUNK_ROWS;
            if constexpr (KERNEL == 3 && !Cfg::IN_PLANES) {
                if (chunk > 0) {
                    init_tilize(CB_F, windows<Cfg>().block_w, CB_ACT);
                }
                base = tilize_windows<Cfg>(base, rows);
                if (chunk + rows == g.nt) {
                    // The data-movement kernels wait on this CB too, in the next step: it must be empty before this
                    // step's last output can be packed, i.e. before the multiplications below.
                    pop_images(g.nv * Cfg::Ct);
                }
            }
            // Before waiting for anything.
            finish_operation();
            SubblockRows<Cfg> subblocks(g, rows);
            uint32_t set_up = subblocks.rows;
            init_multiply<Cfg>(set_up);
            pack_run = 0;
            if constexpr (Cfg::HAS_ACTIVATION) {
                init_activation<ADDS_RESIDUAL<Cfg>>();
            }
            if constexpr (Cfg::RESIDUAL_IN_OUTPUT) {
                pack_reconfig_l1_acc(1);
            }
            for (; subblocks.left > 0; subblocks.next()) {
                const uint32_t r = subblocks.row, h = subblocks.rows;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    const bool first = c == 0 && subblocks.left == rows;
                    if (!first && !KEEPS_SET_UP<Cfg>) {
                        init_multiply<Cfg>(h);
                    } else if (h != set_up) {
                        set_rows<Cfg>(h);
                    }
                    set_up = h;
                    // Called when the unpacker has nothing else left to do before the subblock's first product.
                    const auto wait = [&]() __attribute__((always_inline)) {
                        if (chunk == 0 && first) {
                            wait_for_operands<Cfg>();
                        }
                        if constexpr (!Cfg::IN_PLANES) {
                            cb_wait_front(ACT, (r + h) * ACT_W);
                        }
                    };
                    if constexpr (Cfg::IN_PLANES) {
                        multiply_planes<Cfg>(base, g, chunk + r, c, h, first, wait);
                    } else {
                        multiply<Cfg>(r, g, chunk + r, c, h, first, wait);
                    }
                }
            }
            if constexpr (!Cfg::IN_PLANES) {
                cb_pop_front(ACT, rows * ACT_W);
            }
            if constexpr (Cfg::RESIDUAL_IN_OUTPUT) {
                pack_reconfig_l1_acc(0);
                cb_pop_front(CB_RESIDUAL, 1);
            }
        }

        cb_pop_front(CB_WEIGHTS, Cfg::WEIGHT_ROWS * KC);
        if constexpr (Cfg::HAS_BIAS) {
            cb_pop_front(CB_BIAS, KC);
        }
        if constexpr (ADDS_RESIDUAL<Cfg>) {
            cb_pop_front(CB_RESIDUAL, RESIDUAL_TILES);
        }
#ifdef ARCH_BLACKHOLE
        if constexpr (Cfg::IN_PLANES || UNPACKS_TILES<Cfg>) {
            UNPACK((flat_planes::end_products()));
        }
#endif
        if constexpr (Cfg::IN_PLANES && Cfg::STRIDE == 1) {
            cb_pop_front(CB_READY_READER, 1);
            cb_pop_front(CB_READY_WRITER, 1);
        } else if constexpr (Cfg::IN_PLANES) {
            cb_pop_front(CB_ACT, Split<Cfg>::STREAM_TILES);
        }
    }
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    template <typename Cfg>
    using PlaneSteps = flat_planes::Steps<Cfg::PLANE_BYTES>;
#endif

    // One activation tile row: 3 window rows of 3 blocks of Ct tiles (stride 1), or of 2 blocks of 2 * Ct (stride 2:
    // pixel pairs; the first Ct tiles of a window row are window column -2 and are never multiplied).
    template <typename Cfg>
    static constexpr uint32_t window_row_width() {
        return Cfg::STRIDE == 1 ? Cfg::KERNEL * Cfg::Ct : 4 * Cfg::Ct;
    }
    template <typename Cfg>
    static constexpr uint32_t act_width() {
        return Cfg::KERNEL * window_row_width<Cfg>();
    }
#ifdef ARCH_BLACKHOLE
    // Activation tiles by flat_planes::unpack_tiles, not by the LLK.
    template <typename Cfg>
    static constexpr bool UNPACKS_TILES = !Cfg::IN_PLANES && act_width<Cfg>() <= flat_planes::MOST_PITCH;
#endif

    static FORCE_INLINE uint32_t cb_start(uint32_t cb) {
        return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size;
    }

    // Between two operations nothing has to be reconfigured, because every CB has the same format and tile size.  But
    // the unpacker, the math engine and the packer must be done with the last one before the next one's init changes
    // their registers.
    static FORCE_INLINE void finish_operation() {
        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
        MATH((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::WAIT_SFPU)));
        PACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK | p_stall::THCON)));
    }

    static FORCE_INLINE void init_tilize(uint32_t images, uint32_t block_w, uint32_t tiles) {
        finish_operation();
        fast_tilize_init(images, block_w, tiles);
    }

    // Untilize a single column of tiles.  Its rows of pixels follow each other in L1, so the packer writes a tile as
    // one run of 32 PACRs of a row each; pack_untilize sets the address again for every row (5 instructions).
    static __attribute__((noinline)) void untilize_column(uint32_t tiles) {
        pack_untilize_init<1, 1>(CB_SRC, CB_F);
#ifdef TRISC_PACK
        // The three address modes: next row; next pair of faces; back to the first one.
        addr_mod_pack_t{.y_src = {.incr = 1}}.set(ADDR_MOD_0);
        addr_mod_pack_t{.y_src = {.clr = 1}, .z_src = {.incr = 1}}.set(ADDR_MOD_1);
        addr_mod_pack_t{.y_src = {.clr = 1}, .z_src = {.clr = 1}}.set(ADDR_MOD_2);
        constexpr auto pacr = [](uint32_t addr_mod, uint32_t last) {
            return TT_OP_PACR(
                p_pacr::CFG_CTXT_0,
                p_pacr::NO_ROW_PAD_ZERO,
                p_pacr::DST_ACCESS_STRIDED_MODE,
                addr_mod,
                p_pacr::ADDR_CNT_CTXT_0,
                0,
                p_pacr::TWO_INTFS_ACTIVE,
                0,
                0,
                p_pacr::NO_CTXT_CTRL,
                0,
                last);
        };
        ckernel_template mop(2, FACE_R_DIM, pacr(ADDR_MOD_0, 0));
        mop.set_last_inner_loop_instr(pacr(ADDR_MOD_1, 0));
        mop.set_last_outer_loop_instr(pacr(ADDR_MOD_2, 1));
        mop.program();
        // What CFGSHIFTMASK adds to the address.
        TTI_SETDMAREG(0, TILE_BYTES / 16, 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TTI_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
        TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
        program_packer_destination(get_local_cb_interface(CB_F).fifo_wr_ptr - 1);
#endif
        constexpr uint32_t DST_TILES = 8;
        cb_reserve_back(CB_F, tiles);
        for (uint32_t left = tiles, n; left > 0; left -= n) {
            n = left < DST_TILES ? left : DST_TILES;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                cb_wait_front(CB_SRC, i + 1);
                copy_tile(CB_SRC, i, i);
            }
            cb_pop_front(CB_SRC, n);
            tile_regs_commit();
            tile_regs_wait();
#ifdef TRISC_PACK
            TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
            for (uint32_t i = 0; i < n; ++i) {
                ckernel_template::run();
                TTI_INCADCZW(p_setadc::PAC, 0, 0, 1, 0);
                TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
                TTI_NOP;
            }
            TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
#endif
            tile_regs_release();
        }
        cb_push_back(CB_F, tiles);
        pack_untilize_uninit(CB_F);
    }

    // Untilize the input tile rows into CB_F and wait until the data-movement kernels have made their images of it.
    // Meanwhile get ready to tilize blocks of `block_w` tiles from `images` into `tiles`.
    template <uint32_t Ct>
    static FORCE_INLINE void untilize_to_images(uint32_t rows, uint32_t images, uint32_t block_w, uint32_t tiles) {
        finish_operation();
        if constexpr (Ct == 1) {
            untilize_column(rows);
        } else {
            compute_kernel_lib::untilize<Ct, CB_SRC, CB_F>(rows);
        }
        init_tilize(images, block_w, tiles);
        wait_for_images();
    }
    static FORCE_INLINE void wait_for_images() {
        cb_wait_front(CB_READY_READER, 1);
        cb_wait_front(CB_READY_WRITER, 1);
        cb_pop_front(CB_READY_READER, 1);
        cb_pop_front(CB_READY_WRITER, 1);
    }
    static FORCE_INLINE void pop_images(uint32_t tiles) {
        UNPACK((get_local_cb_interface(CB_F).fifo_rd_ptr = cb_start(CB_F)));
        cb_pop_front(CB_F, tiles);
    }

    // Upsample: the output image, `rows` tile rows of `width` tiles at the start of CB_ACT, straight into CB_OUT.
    static __attribute__((noinline)) void tilize_output(uint32_t rows, uint32_t width) {
        for (uint32_t t = 0; t < rows; ++t) {
            cb_reserve_back(CB_OUT, width);
            fast_tilize_block(CB_ACT, width, CB_OUT);
            cb_push_back(CB_OUT, width);
            UNPACK((get_local_cb_interface(CB_ACT).fifo_rd_ptr += width * (TILE_BYTES / 16)));
        }
        fast_tilize_uninit(CB_ACT, CB_OUT, width);
    }

    // Stride 2, IN_PLANES: F into the images that are multiplied, flat_conv_split.hpp.  Whoever multiplies them has to
    // wait for CB_ACT.
    template <typename Cfg>
    FORCE_INLINE void split_input() {
#ifdef ARCH_BLACKHOLE
        using S = Split<Cfg>;
        finish_operation();
        UNPACK((flat_split::init_unpack<Cfg>()));
        MATH((flat_split::init_math()));
        UNPACK((flat_split::unpack<Cfg>(cb_start(CB_F), cb_start(CB_ACT) + S::MATRIX / 16, wait_for_images)));
        const auto acquire = []() __attribute__((always_inline)) {
            tile_regs_acquire();
            MATH((flat_math::start_subblock()));
        };
        acquire();
        MATH((flat_split::split<Cfg>([&]() __attribute__((always_inline)) {
            tile_regs_commit();
            acquire();
        })));
        tile_regs_commit();
        pack_run = 0;
        for (uint32_t left = S::STREAM_TILES, n; left > 0; left -= n) {
            n = left < flat_split::DST_TILES ? left : flat_split::DST_TILES;
            tile_regs_wait();
            pack_tiles<4>(CB_ACT, n);
            tile_regs_release();
            cb_push_back(CB_ACT, n);
        }
#endif
    }

    // Returns (on the unpacker) the address, in 16-byte units, of the first output pixel's stick at window position
    // (0, 0).
    template <typename Cfg>
    FORCE_INLINE uint32_t untilize_input(const FlatGeometry& g) {
        constexpr uint32_t PIXEL = 4 * Cfg::Ct;  // one pixel's stick
        if constexpr (Cfg::STRIDE == 1) {
            PACK(
                (get_local_cb_interface(CB_F).fifo_wr_ptr +=
                 static_cast<uint32_t>(static_cast<int32_t>(g.v0 * 32) - g.f0) * PIXEL));
        }
        untilize_to_images<Cfg::Ct>(g.nv, CB_F, windows<Cfg>().block_w, CB_ACT);
        uint32_t base = 0;
        const int32_t first = static_cast<int32_t>(g.t0 * 32);
        if constexpr (Cfg::STRIDE == 1) {
            UNPACK((base = cb_start(CB_F) + static_cast<uint32_t>(first - g.f0) * PIXEL));
        } else {
            UNPACK(
                (base = cb_start(CB_F) + Cfg::F_BYTES / 16 +
                        static_cast<uint32_t>(first - g.i0 * static_cast<int32_t>(Cfg::W / 2)) * 2 * PIXEL));
        }
        return base;
    }

    // Where the blocks of an activation tile row start, in 16-byte units from the stick of its first output pixel: 3
    // window rows of 3 blocks of Ct tiles (stride 1), or of 2 blocks of 2 * Ct (stride 2: pixel pairs; the first Ct
    // tiles of a window row are window column -2 and are never multiplied).
    struct Windows {
        uint32_t start[9];
        uint32_t blocks, block_w;
        uint32_t next_row;  // from one tile row to the next
    };
    template <typename Cfg>
    static constexpr Windows windows() {
        constexpr uint32_t PIXEL = Cfg::PIXEL_BYTES / 16, ROW = Cfg::W * PIXEL;
        constexpr uint32_t IMG = Cfg::IN_PLANES ? 0 : Cfg::IMG_BYTES / 16;  // no copies of F
        Windows w{};
        if constexpr (Cfg::STRIDE == 1) {
            for (uint32_t y = 0; y < 3; ++y) {
                const uint32_t row = (y - 1) * ROW;
                w.start[3 * y] = row + 2 * IMG - PIXEL;
                w.start[3 * y + 1] = row;
                w.start[3 * y + 2] = row + IMG + PIXEL;
            }
            w.blocks = 9;
            w.block_w = Cfg::Ct;
        } else if constexpr (Cfg::IN_PLANES) {
            // The images start at the first output pixel or, odd columns, the one before; odd rows: a row before that.
            constexpr uint32_t OUT_ROW = Cfg::W / 2 * PIXEL;
            for (uint32_t y = 0; y < 3; ++y) {
                const uint32_t rows = y == 1 ? 0 : 2, down = y == 2 ? OUT_ROW : 0;
                const uint32_t even = Split<Cfg>::image(rows).start * (Split<Cfg>::FACE / 16) + down;
                const uint32_t odd = Split<Cfg>::image(rows + 1).start * (Split<Cfg>::FACE / 16) + down;
                w.start[3 * y] = odd;
                w.start[3 * y + 1] = even;
                w.start[3 * y + 2] = odd + PIXEL;
            }
            w.blocks = 9;
            w.block_w = Cfg::Ct;
        } else {
            // Even rows for the middle; odd rows for the next one and, one output row (W / 2 pairs) up, the one
            // before.  The pair before a pair comes from the image next to it.
            const uint32_t before = IMG - 2 * PIXEL;
            const uint32_t row[3] = {2 * IMG - ROW, 0, 2 * IMG};
            for (uint32_t y = 0; y < 3; ++y) {
                w.start[2 * y] = row[y] + before;
                w.start[2 * y + 1] = row[y];
            }
            w.blocks = 6;
            w.block_w = 2 * Cfg::Ct;
        }
        w.next_row = 32 * Cfg::STRIDE * PIXEL;
        return w;
    }

    // After init_tilize: the activation matrix of `rows` tile rows; returns the base of the next ones.
    template <typename Cfg>
    FORCE_INLINE uint32_t tilize_windows(uint32_t base, uint32_t rows) {
        static constexpr Windows w = windows<Cfg>();
        if constexpr (w.block_w == 1) {
            tilize_columns(w, base, rows);
        } else {
            tilize(w, base, rows);
        }
        return base + rows * w.next_row;
    }
    // tilize() for blocks a tile wide.  Their rows of pixels follow each other in L1, so the unpacker reads a tile with
    // one instruction, and the packer takes the rows of the left faces and of the right ones apart, two at a time.
    // tilize_block hands DST over and sets the address for every tile (16 instructions besides the 32 PACRs); this
    // fills DST's half and packs it as one run of PACRs.
    __attribute__((noinline)) void tilize_columns(const Windows& w, uint32_t base, uint32_t rows) {
        constexpr uint32_t DST_TILES = 8;
        const uint32_t tiles = rows * w.blocks;
        cb_reserve_back(CB_ACT, tiles);
        pack_run = 0;
        for (uint32_t left = tiles, block = 0, n; left > 0; left -= n) {
            n = left < DST_TILES ? left : DST_TILES;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                UNPACK((get_local_cb_interface(CB_F).fifo_rd_ptr = base + w.start[block]));
                UNPACK((llk_unpack_tilize_block(CB_F, 1)));
                MATH((llk_math_eltwise_unary_datacopy<
                      DataCopyType::A2D,
                      DST_ACCUM_MODE,
                      BroadcastType::NONE,
                      UnpackToDestEn>(i, CB_F)));
                if (++block == w.blocks) {
                    block = 0;
                    base += w.next_row;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tiles<2>(CB_ACT, n);  // tilize_init's MOP goes over pairs of faces
            tile_regs_release();
            cb_push_back(CB_ACT, n);
        }
        fast_tilize_uninit(CB_F, CB_ACT, 1);
    }
    // Tiles that fast_tilize takes at a time when `tiles` are left of a block.
    static FORCE_INLINE uint32_t tilize_width(uint32_t tiles) { return tiles > 5 ? 4 : tiles == 5 ? 2 : tiles; }
    static __attribute__((noinline)) void tilize(const Windows& w, uint32_t base, uint32_t rows) {
        const uint32_t blocks = w.blocks, block_w = w.block_w;
        cb_reserve_back(CB_ACT, rows * blocks * block_w);
        // Its address advances by itself from tile to tile.
        PACK((llk_pack_fast_tilize_row_begin(CB_ACT, 0)));
        uint32_t width = tilize_width(block_w);  // set up by init_tilize
        for (uint32_t t = 0; t < rows; ++t, base += w.next_row) {
            for (uint32_t i = 0; i < blocks; ++i) {
                [[maybe_unused]] uint32_t address = base + w.start[i];
                for (uint32_t left = block_w; left > 0; left -= width, address += width * 4) {
                    const uint32_t next = tilize_width(left);
                    if (next != width) {
                        width = next;
                        UNPACK((llk_unpack_fast_tilize_reinit_xdim(width)));
                        PACK((llk_pack_fast_tilize_reinit_unit_dim(CB_ACT, width)));
                    }
                    MATH((llk_math_wait_for_dest_available()));
                    PACK((llk_packer_wait_for_math_done()));
                    UNPACK((_llk_unpack_fast_tilize_block_(address - 1, 0, 0, width)));
                    MATH((llk_math_fast_tilize_block_<DST_ACCUM_MODE>(0, CB_F, 4)));
                    PACK((llk_pack_fast_tilize_row_chunk(0, CB_ACT, width)));
                    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                    PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
                }
            }
            cb_push_back(CB_ACT, blocks * block_w);
        }
        fast_tilize_uninit(CB_F, CB_ACT, block_w);
    }

#ifdef TRISC_PACK
    static FORCE_INLINE void set_mop_outer_loop(uint32_t n) {
        mop_sync();
        reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE)[0] = n;
    }
#endif
    // The first `tiles` tiles of DST to the free space of `cb` as one run of PACRs: pack_block sets the address for
    // every tile (12 instructions).  LOOPS: outer iterations per tile of the MOP that the packer was set up with.  Its
    // last PACR closes the run.
    template <uint32_t LOOPS>
    FORCE_INLINE void pack_tiles(uint32_t cb, uint32_t tiles) {
#ifdef TRISC_PACK
        if (tiles != pack_run) {
            pack_run = tiles;
            set_mop_outer_loop(LOOPS * tiles);
        }
        llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0, cb, 0);
#endif
    }

    // Whether nothing between the products of two subblocks undoes init_multiply().
#ifdef ARCH_BLACKHOLE
    template <typename Cfg>
    static constexpr bool KEEPS_SET_UP = !ADDS_RESIDUAL<Cfg> && (!Cfg::HAS_ACTIVATION || OWN_ACTIVATION);
#else
    template <typename Cfg>
    static constexpr bool KEEPS_SET_UP = false;
#endif
    template <typename Cfg>
    static FORCE_INLINE void init_multiply(uint32_t h) {
        constexpr uint32_t ACT = Cfg::KERNEL == 1 ? CB_SRC : CB_ACT;
#ifdef ARCH_BLACKHOLE
        MATH((flat_math::init<Cfg::SUBBLOCK_W, Cfg::IN_PLANES>(h)));
        // The tilizers use the replay buffer too, and activations of the LLK, or the compiler for them, all of it.
        MATH((flat_math::record()));
        if constexpr (Cfg::IN_PLANES) {
            UNPACK((flat_planes::init_unpack<PlaneSteps<Cfg>>(h, Cfg::SUBBLOCK_W)));
        } else if constexpr (UNPACKS_TILES<Cfg>) {
            UNPACK((flat_planes::init_unpack_tiles<act_width<Cfg>()>(Cfg::SUBBLOCK_W)));
        } else {
            UNPACK((matmul_block_init(ACT, CB_WEIGHTS, false, Cfg::SUBBLOCK_W, h, act_width<Cfg>())));
        }
#else
        matmul_block_init(ACT, CB_WEIGHTS, false, Cfg::SUBBLOCK_W, h, act_width<Cfg>());
#endif
    }
    // The same after init_multiply() for subblocks of another height.
    template <typename Cfg>
    static FORCE_INLINE void set_rows(uint32_t h) {
#ifdef ARCH_BLACKHOLE
        if constexpr (Cfg::IN_PLANES || UNPACKS_TILES<Cfg>) {
            MATH((flat_math::set_rows<Cfg::SUBBLOCK_W>(h)));
            if constexpr (Cfg::IN_PLANES) {
                UNPACK((flat_planes::set_rows(h, Cfg::SUBBLOCK_W)));
            }
            return;
        }
#endif
        init_multiply<Cfg>(h);
    }
    // The packer adds the output to the residual in CB_OUT, so this chunk's must be there.  It cannot begin before the
    // first subblock has been multiplied: early enough before the last product of it.
    template <typename Cfg>
    static FORCE_INLINE void wait_for_residual() {
        if constexpr (Cfg::RESIDUAL_IN_OUTPUT) {
            cb_wait_front(CB_RESIDUAL, 1);
        }
    }
    // Which of the output rows [row, row + h) of the core are half rows, by a bit each.
    template <typename Cfg>
    static FORCE_INLINE uint32_t half_rows(const FlatGeometry& g, uint32_t row, uint32_t h) {
        if constexpr (Cfg::HALF_ROWS) {
            return (row == 0 && g.from_lower_half()) | (row + h == g.nt && g.to_upper_half()) << (h - 1);
        }
        return 0;
    }
    // Bias of the subblock in DST; elsewhere finish_subblock() adds it.
    template <typename Cfg>
    FORCE_INLINE void add_bias(
        [[maybe_unused]] uint32_t c, [[maybe_unused]] uint32_t h, [[maybe_unused]] uint32_t half_rows) {
#ifdef ARCH_BLACKHOLE
        if constexpr (Cfg::HAS_BIAS) {
            UNPACK((flat_planes::unpack_bias(
                get_local_cb_interface(CB_BIAS).fifo_rd_ptr + c * (TILE_BYTES / 16), h, Cfg::SUBBLOCK_W)));
            MATH((flat_math::add_bias<Cfg::SUBBLOCK_W, Cfg::IN_PLANES, Cfg::OUT_HALVES % 2 == 1, Cfg::HALF_ROWS>(
                h, static_cast<int32_t>(2 * (c + Cfg::SUBBLOCK_W)) > out_halves, half_rows)));
        }
#endif
    }
#ifdef ARCH_BLACKHOLE
    // On the math thread: the product of h activation tiles by SUBBLOCK_W weight tiles, for the output columns from c
    // on.  WHOLE_INPUT: otherwise only the left half of the activation tiles is in use.
    template <typename Cfg, bool WHOLE_INPUT>
    FORCE_INLINE void multiply_tiles(uint32_t c, uint32_t h, uint32_t half_rows) {
        constexpr uint32_t SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const bool half_of_last_column = static_cast<int32_t>(2 * (c + SUBBLOCK_W)) > out_halves;
        MATH((flat_math::multiply<SUBBLOCK_W, WHOLE_INPUT, Cfg::OUT_HALVES % 2 == 1, Cfg::HALF_ROWS>(
            h, half_of_last_column, half_rows)));
    }
#endif
    // One output subblock: h rows from activation row r (row `row` of the core's output) on, columns
    // [c, c + SUBBLOCK_W).
    template <typename Cfg, typename Wait>
    FORCE_INLINE void multiply(
        uint32_t r, const FlatGeometry& g, uint32_t row, uint32_t c, uint32_t h, bool first, Wait wait) {
        constexpr uint32_t KC = Cfg::KC, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        constexpr uint32_t ACT_W = act_width<Cfg>(), WINDOW_ROW_W = window_row_width<Cfg>();
        constexpr uint32_t ACT = Cfg::KERNEL == 1 ? CB_SRC : CB_ACT;
        constexpr uint32_t UNUSED = Cfg::STRIDE == 1 ? 0 : Cfg::Ct;
        tile_regs_acquire();
#ifdef ARCH_BLACKHOLE
        MATH((flat_math::start_subblock()));
#endif
        const uint32_t half = half_rows<Cfg>(g, row, h);
        const bool from_lower_half = Cfg::HALF_ROWS && row == 0 && g.from_lower_half();
        [[maybe_unused]] uint32_t weight = c;
        [[maybe_unused]] uint32_t acts = 0, weights = 0;  // addresses
        UNPACK((acts = get_local_cb_interface(ACT).fifo_rd_ptr));
        UNPACK((weights = get_local_cb_interface(CB_WEIGHTS).fifo_rd_ptr));
        [[maybe_unused]] bool waiting = true;
        [[maybe_unused]] const auto wait_once = [&]() __attribute__((always_inline)) {
            if (waiting) {
                wait();
                waiting = false;
            }
        };
#ifdef ARCH_BLACKHOLE
        if constexpr (!UNPACKS_TILES<Cfg>)
#endif
        {
            wait();
        }
        for (uint32_t y = 0; y < Cfg::KERNEL; ++y) {
            for (uint32_t k = UNUSED; k < WINDOW_ROW_W; ++k, weight += KC) {
                if (first && y + 1 == Cfg::KERNEL && k + 1 == WINDOW_ROW_W) {
                    wait_for_residual<Cfg>();
                }
                [[maybe_unused]] const uint32_t act = r * ACT_W + y * WINDOW_ROW_W + k;
#ifdef ARCH_BLACKHOLE
                const auto multiply_tile = [&]<bool WHOLE_INPUT>() __attribute__((always_inline)) {
                    if constexpr (UNPACKS_TILES<Cfg>) {
                        constexpr uint32_t TILE = TILE_BYTES / 16;
                        UNPACK((flat_planes::unpack_tiles<WHOLE_INPUT, Cfg::HALF_ROWS>(
                            acts + act * TILE,
                            weights + weight * TILE,
                            h,
                            SUBBLOCK_W,
                            {half},
                            from_lower_half,
                            wait_once)));
                    } else {
                        UNPACK((matmul_block(ACT, CB_WEIGHTS, act, weight, 0, false, SUBBLOCK_W, h, ACT_W)));
                    }
                    multiply_tiles<Cfg, WHOLE_INPUT>(c, h, half);
                };
                if (Cfg::SKIP_LAST_HALF && k % Cfg::Ct + 1 == Cfg::Ct) {
                    multiply_tile.template operator()<false>();
                } else {
                    multiply_tile.template operator()<true>();
                }
#else
                matmul_block(ACT, CB_WEIGHTS, act, weight, 0, false, SUBBLOCK_W, h, ACT_W);
#endif
            }
        }
        add_bias<Cfg>(c, h, half);
        finish_subblock(
            Subblock{
                h, SUBBLOCK_W, KC, c, row, from_lower_half, Cfg::HAS_BIAS, Cfg::HAS_ACTIVATION, ADDS_RESIDUAL<Cfg>});
    }

    // As multiply(), from the planes of F: `base` is where the first output pixel of the core is.
    template <typename Cfg, typename Wait>
    FORCE_INLINE void multiply_planes(
        uint32_t base, const FlatGeometry& g, uint32_t row, uint32_t c, uint32_t h, bool first, Wait wait) {
#ifdef ARCH_BLACKHOLE
        const uint32_t half = half_rows<Cfg>(g, row, h);
        tile_regs_acquire();
#ifdef TRISC_UNPACK
        unpack_planes<Cfg>(base, g, row, c, h, half, first, wait);
#endif
#ifdef TRISC_MATH
        flat_math::start_subblock();
        for (uint32_t i = 0; i < windows<Cfg>().blocks; ++i) {
            for (uint32_t k = 0; k < Cfg::Ct; ++k) {
                if (is_half_plane_pair<Cfg>(k)) {
                    multiply_tiles<Cfg, false>(c, h, half);
                } else {
                    multiply_tiles<Cfg, true>(c, h, half);
                }
            }
        }
#endif
        add_bias<Cfg>(c, h, half);
        finish_subblock(
            Subblock{
                h,
                Cfg::SUBBLOCK_W,
                Cfg::KC,
                c,
                row,
                Cfg::HALF_ROWS && row == 0 && g.from_lower_half(),
                Cfg::HAS_BIAS,
                Cfg::HAS_ACTIVATION,
                ADDS_RESIDUAL<Cfg>});
#endif
    }
    // Of the two planes of input tile column k only one is in the channel window.
    template <typename Cfg>
    static constexpr bool is_half_plane_pair(uint32_t k) {
        return (Cfg::SKIP_FIRST_HALF && k == 0) || (Cfg::SKIP_LAST_HALF && k + 1 == Cfg::Ct);
    }
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    template <typename Cfg, typename Wait>
    FORCE_INLINE void unpack_planes(
        uint32_t base,
        const FlatGeometry& g,
        uint32_t row,
        uint32_t c,
        uint32_t h,
        uint32_t half_rows,
        bool first,
        Wait wait) {
        constexpr uint32_t KC = Cfg::KC, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        constexpr uint32_t OUT_W = Cfg::W / Cfg::STRIDE, ROW = flat_planes::ROW_BYTES / 16;
        static constexpr Windows w = windows<Cfg>();
        // Rows of faces in front of the subblock, and x of its first pixel.
        const uint32_t faces_down = 2 * row - (Cfg::HALF_ROWS && row > 0 && g.from_lower_half());
        const uint32_t rows_down = base + faces_down * ROW, x = (g.first + faces_down) * 16 % OUT_W;
        uint32_t weights = get_local_cb_interface(CB_WEIGHTS).fifo_rd_ptr + c * (TILE_BYTES / 16);
        uint32_t zeros;
        if constexpr (Cfg::STRIDE == 1) {
            zeros = cb_start(CB_F) + Cfg::IMG_BYTES / 16;
        } else {
            zeros = cb_start(CB_ACT) + Split<Cfg>::ZEROS / 16;
        }
        const auto unpack_block =
            [&]<bool HAS_ROW_ENDS>(uint32_t start, uint32_t row_end, bool last, auto wait)
                __attribute__((always_inline)) {
                    uint32_t act = rows_down + start;
                    const uint32_t rows = (zeros - act + ROW - 1) / ROW;
                    flat_planes::RowEnds ends{row_end, rows % PlaneSteps<Cfg>::Y_DIM, rows / PlaneSteps<Cfg>::Y_DIM};
                    for (uint32_t k = 0; k < Cfg::Ct; ++k) {
                        if (last && k + 1 == Cfg::Ct) {
                            wait_for_residual<Cfg>();
                        }
                        // Half a tile: its plane instead of the first one, and the rows of the weights that belong to
                        // it.
                        const bool second_half = Cfg::SKIP_FIRST_HALF && k == 0;
                        if (is_half_plane_pair<Cfg>(k)) {
                            ends.z -= second_half * PlaneSteps<Cfg>::Z_PER_PLANE;
                            flat_planes::unpack<OUT_W, HAS_ROW_ENDS, false, Cfg::HALF_ROWS>(
                                act + second_half * (Cfg::PLANE_BYTES / 16),
                                weights + second_half * (TILE_BYTES / 2 / 16),
                                h,
                                SUBBLOCK_W,
                                ends,
                                {half_rows},
                                wait);
                        } else {
                            flat_planes::unpack<OUT_W, HAS_ROW_ENDS, true, Cfg::HALF_ROWS>(
                                act, weights, h, SUBBLOCK_W, ends, {half_rows}, wait);
                        }
                        act += 2 * Cfg::PLANE_BYTES / 16;
                        ends.z -= (2 - second_half) * PlaneSteps<Cfg>::Z_PER_PLANE;
                        weights += KC * (TILE_BYTES / 16);
                    }
                };
        // Window column -1 leaves the image at the first pixel of a row; column +1 at the last one, but with stride 2
        // that is not the middle of a window.
        bool waiting = true;
        const auto wait_once = [&]() __attribute__((always_inline)) {
            if (waiting) {
                wait();
                waiting = false;
            }
        };
        const auto no_wait = []() __attribute__((always_inline)) {};
        for (uint32_t i = 0; i < w.blocks; i += 3) {
            unpack_block.template operator()<true>(w.start[i], x == 0 ? 0 : OUT_W - x, false, wait_once);
            unpack_block.template operator()<false>(w.start[i + 1], 0, false, no_wait);
            unpack_block.template operator()<Cfg::STRIDE == 1>(
                w.start[i + 2], OUT_W - x - 1, first && i + 3 == w.blocks, no_wait);
        }
    }
#endif

    // After the tilizer, which uses the same part of the replay buffer.
    template <bool MATH_ADDS_RESIDUAL>
    static FORCE_INLINE void init_activation() {
#ifdef FLAT_SILU
        if constexpr (MATH_ADDS_RESIDUAL) {
            // The math thread takes the SFPU over from the pack thread, which may still be busy with the last step.
            MATH((flat_silu::record()));
            MATH((tensix_sync()));
            MATH(while (semaphore_read(semaphore::MATH_PACK) > 0){});
        } else {
            PACK((flat_silu::record()));
        }
#endif
    }

    struct Subblock {
        uint32_t h, w, kc, column, row;  // column, row: of its first tile, in the core's output
        bool from_lower_half;            // of its first row there is only a half, FlatGeometry::from_lower_half()
        bool has_bias, has_activation, adds_residual;
    };
#if defined(FLAT_SILU) && !defined(TRISC_UNPACK)
    FORCE_INLINE void run_silu(const Subblock& s) {
        flat_silu::run(
            s.h, s.w, out_halves - 2 * static_cast<int32_t>(s.column), out_rows - 32 * s.row, s.from_lower_half);
    }
#endif
    // Bias, activation and residual of the subblock in DST, then pack it.  SiLU runs on the pack thread while the math
    // engine multiplies the next subblock, unless a residual has to be added to its result here.
    __attribute__((noinline)) void finish_subblock(const Subblock& s) {
        const uint32_t tiles = s.h * s.w;
#ifndef ARCH_BLACKHOLE
        if (s.has_bias) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_BIAS);
            for (uint32_t i = 0, j = 0; i < tiles; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_BIAS, s.column + j, i);
                j = j + 1 == s.w ? 0 : j + 1;
            }
        }
#endif
#ifdef FLAT_SILU
        if (s.has_activation && s.adds_residual) {
            MATH((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH)));
            MATH((TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base())));
            MATH((run_silu(s)));
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_CFG, p_stall::WAIT_SFPU)));
            MATH((math::clear_dst_reg_addr()));
        }
#elif defined(SFPU_OP_INIT_ACTIVATION)
        if (s.has_activation) {
#ifdef ARCH_BLACKHOLE
            SFPU_OP_INIT_ACTIVATION  // it may have recorded something where flat_math::record() has since
#endif
                for (uint32_t i = 0; i < tiles; ++i) {
                SFPU_OP_FUNC_ACTIVATION
            }
        }
#endif
        if (s.adds_residual) {
#ifdef ARCH_BLACKHOLE
            UNPACK((flat_planes::end_products()));
#endif
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_RESIDUAL);
            for (uint32_t i = 0, idst = 0, row = s.row * s.kc + s.column; i < s.h; ++i, row += s.kc) {
                for (uint32_t j = 0; j < s.w; ++j, ++idst) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_RESIDUAL, row + j, idst);
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, tiles);
        tile_regs_wait();
#ifdef FLAT_SILU
        if (s.has_activation && !s.adds_residual) {
            PACK((TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_CFG,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO)));
            PACK((TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, packer::get_packer_dest_offset())));
            PACK((run_silu(s)));
            PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        }
#endif
        pack_tiles<4>(CB_OUT, tiles);
        tile_regs_release();
        cb_push_back(CB_OUT, tiles);
    }
};

void kernel_main() {
    init_circular_buffers();
    compute_kernel_hw_startup(CB_SRC, CB_F);  // every CB holds bf16 tiles: once is enough
#ifdef ARCH_BLACKHOLE
    MATH((flat_math::init_once()));
#endif
#ifdef FLAT_SILU
    MATH((flat_silu::load_constants()));
#ifndef DISABLE_SFPLOADMACRO
    MATH((flat_silu::init_macros()));
#endif
    MATH((flat_silu::init_addr_mods()));
    PACK((flat_silu::init_addr_mods()));
#elif defined(SFPU_OP_INIT_ACTIVATION)
    SFPU_OP_INIT_ACTIVATION
#endif
    Compute compute;
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) { compute.run<Part>(STEP); });
    });
#ifdef FLAT_SILU
    if (compute.out_rows > 0) {
        PACK((flat_silu::restore_constants()));
    } else {
        MATH((flat_silu::restore_constants()));  // the pack thread may not have waited for load_constants()
    }
#endif
}
