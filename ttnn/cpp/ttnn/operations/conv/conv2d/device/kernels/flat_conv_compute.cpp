// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory compute: untilize the input tile rows into F; tilize the activation matrix straight out
// of the images of flat_conv_common.hpp by moving the read pointer of cb_f; multiply by the weights; bias (a full
// tile per column, every row the same), activation and residual are applied in DST.  A 1x1 conv only has the second
// half: its activation matrix is the input, pushed tile row by tile row by the reader.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#ifdef SFPU_OP_INIT_ACTIVATION
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#endif

void kernel_main() {
    constexpr uint32_t STRIDE = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t F_16B = get_compile_time_arg_val(4) / 16;  // addresses here are in 16-byte units
    constexpr uint32_t IMG_16B = get_compile_time_arg_val(5) / 16;
    constexpr uint32_t KERNEL = get_compile_time_arg_val(6);
    constexpr uint32_t cb_src = get_compile_time_arg_val(7);
    constexpr uint32_t cb_f = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ready_reader = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ready_writer = get_compile_time_arg_val(10);
    constexpr uint32_t cb_act = get_compile_time_arg_val(11);
    constexpr uint32_t cb_weights = get_compile_time_arg_val(12);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(13);
    constexpr uint32_t cb_residual = get_compile_time_arg_val(14);
    constexpr uint32_t cb_out = get_compile_time_arg_val(15);
    constexpr uint32_t KC = get_compile_time_arg_val(16);
    constexpr uint32_t SUBBLOCK_H = get_compile_time_arg_val(17);
    constexpr uint32_t SUBBLOCK_W = get_compile_time_arg_val(18);
    constexpr uint32_t CHUNK_ROWS = get_compile_time_arg_val(19);  // tile rows tilized before they are multiplied
    constexpr bool HAS_BIAS = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t RESIDUAL_TILES = get_compile_time_arg_val(21);  // 0: no residual

    const int32_t f0 = static_cast<int32_t>(get_arg_val<uint32_t>(0));
    const uint32_t v0 = get_arg_val<uint32_t>(1);
    const uint32_t nv = get_arg_val<uint32_t>(2);
    const uint32_t t0 = get_arg_val<uint32_t>(3);
    const uint32_t nt = get_arg_val<uint32_t>(4);
    const int32_t i0 = static_cast<int32_t>(get_arg_val<uint32_t>(5));
    if (nt == 0) {
        return;
    }

    // One activation tile row: 3 window rows of 3 blocks of Ct tiles (stride 1), or of 2 blocks of 2 * Ct (stride 2:
    // pixel pairs; the first Ct tiles of a window row are window column -2 and are never multiplied).
    constexpr uint32_t BLOCK_W = STRIDE == 1 ? Ct : 2 * Ct;
    constexpr uint32_t WINDOW_ROW_W = STRIDE == 1 ? KERNEL * Ct : 4 * Ct;
    constexpr uint32_t UNUSED = STRIDE == 1 ? 0 : Ct;
    constexpr uint32_t ACT_W = KERNEL * WINDOW_ROW_W;
    constexpr uint32_t PIXEL = 4 * Ct;  // one pixel's stick

    uint32_t base = 0;  // the first output pixel's stick, window position (0, 0)
    if constexpr (KERNEL == 1) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weights, cb_out);
    } else {
        compute_kernel_hw_startup(cb_src, cb_f);
        if constexpr (STRIDE == 1) {
            PACK((get_local_cb_interface(cb_f).fifo_wr_ptr +=
                  static_cast<uint32_t>(static_cast<int32_t>(v0 * 32) - f0) * PIXEL));
        }
        compute_kernel_lib::untilize<Ct, cb_src, cb_f>(nv);

        cb_wait_front(cb_ready_reader, 1);
        cb_wait_front(cb_ready_writer, 1);
        UNPACK((base = get_local_cb_interface(cb_f).fifo_rd_ptr));
        if constexpr (STRIDE == 1) {
            UNPACK((base += static_cast<uint32_t>(static_cast<int32_t>(t0 * 32) - f0) * PIXEL));
        } else {
            UNPACK((
                base += F_16B + static_cast<uint32_t>(static_cast<int32_t>(t0 * 32) - i0 * static_cast<int32_t>(W / 2)) *
                                    2 * PIXEL));
        }
    }

#ifdef SFPU_OP_INIT_ACTIVATION
    SFPU_OP_INIT_ACTIVATION
#endif
    for (uint32_t chunk = 0; chunk < nt; chunk += CHUNK_ROWS) {
        const uint32_t rows = nt - chunk < CHUNK_ROWS ? nt - chunk : CHUNK_ROWS;

        if constexpr (KERNEL == 3) {
            reconfig_data_format(cb_f, cb_f);
            pack_reconfig_data_format(cb_act);
            cb_reserve_back(cb_act, CHUNK_ROWS * ACT_W);
            fast_tilize_init(cb_f, BLOCK_W, cb_act);
            for (uint32_t t = 0; t < rows; ++t) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    if constexpr (STRIDE == 1) {
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            UNPACK((
                                get_local_cb_interface(cb_f).fifo_rd_ptr =
                                    base + (dx == 0 ? 0 : (dx > 0 ? IMG_16B : 2 * IMG_16B)) +
                                    static_cast<uint32_t>(
                                        (dy * static_cast<int32_t>(W) + dx) * static_cast<int32_t>(PIXEL))));
                            fast_tilize_block(cb_f, BLOCK_W, cb_act);
                            cb_push_back(cb_act, BLOCK_W);
                        }
                    } else {
                        // Even rows for dy 0; odd rows for dy +1 and, one output row (W / 2 pairs) up, for dy -1.
                        for (int32_t pair = -1; pair <= 0; ++pair) {
                            UNPACK((
                                get_local_cb_interface(cb_f).fifo_rd_ptr =
                                    base + (dy == 0 ? 0 : 2 * IMG_16B) + (pair < 0 ? IMG_16B : 0) +
                                    static_cast<uint32_t>(
                                        ((dy < 0 ? -static_cast<int32_t>(W / 2) : 0) + pair) * 2 *
                                        static_cast<int32_t>(PIXEL))));
                            fast_tilize_block(cb_f, BLOCK_W, cb_act);
                            cb_push_back(cb_act, BLOCK_W);
                        }
                    }
                }
                UNPACK((base += 32 * STRIDE * PIXEL));
            }
            fast_tilize_uninit(cb_f, cb_act, BLOCK_W);
        }

        if (chunk == 0) {
            cb_wait_front(cb_weights, KERNEL * KERNEL * Ct * KC);
            if constexpr (HAS_BIAS) {
                cb_wait_front(cb_bias, KC);
            }
            if constexpr (RESIDUAL_TILES != 0) {
                cb_wait_front(cb_residual, RESIDUAL_TILES);
            }
        }
        reconfig_data_format(cb_weights, cb_act);
        pack_reconfig_data_format(cb_out);
        for (uint32_t r = 0; r < rows; r += SUBBLOCK_H) {
            const uint32_t h = rows - r < SUBBLOCK_H ? rows - r : SUBBLOCK_H;
            cb_wait_front(cb_act, (r + h) * ACT_W);
            for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                matmul_block_init(cb_act, cb_weights, false, SUBBLOCK_W, h, ACT_W);
                tile_regs_acquire();
                uint32_t weight = c;
                for (uint32_t y = 0; y < KERNEL; ++y) {
                    for (uint32_t k = UNUSED; k < WINDOW_ROW_W; ++k, weight += KC) {
                        matmul_block(
                            cb_act,
                            cb_weights,
                            r * ACT_W + y * WINDOW_ROW_W + k,
                            weight,
                            0,
                            false,
                            SUBBLOCK_W,
                            h,
                            ACT_W);
                    }
                }
                if constexpr (HAS_BIAS) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bias);
                    for (uint32_t i = 0; i < h * SUBBLOCK_W; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_bias, c + i % SUBBLOCK_W, i);
                    }
                }
#ifdef SFPU_OP_INIT_ACTIVATION
                for (uint32_t i = 0; i < h * SUBBLOCK_W; ++i) {
                    SFPU_OP_FUNC_ACTIVATION
                }
#endif
                if constexpr (RESIDUAL_TILES != 0) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_residual);
                    for (uint32_t i = 0, idst = 0; i < h; ++i) {
                        for (uint32_t j = 0; j < SUBBLOCK_W; ++j, ++idst) {
                            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                cb_residual, (chunk + r + i) * KC + c + j, idst);
                        }
                    }
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, h * SUBBLOCK_W);
                tile_regs_wait();
                pack_block(0, cb_out, h * SUBBLOCK_W);
                tile_regs_release();
                cb_push_back(cb_out, h * SUBBLOCK_W);
            }
        }
        cb_pop_front(cb_act, rows * ACT_W);
        if (rows < CHUNK_ROWS) {
            break;  // last chunk; the partly used reservation is not reused
        }
    }
}
