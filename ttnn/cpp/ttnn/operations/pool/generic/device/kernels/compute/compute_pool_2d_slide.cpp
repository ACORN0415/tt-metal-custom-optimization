// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sliding max pool compute (see reader_pool_2d_slide.cpp): per 32 outputs, tilize the k gathered blocks and take the
// element-wise max over them, one channel tile at a time, into the tiled output shard.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

void kernel_main() {
    constexpr uint32_t work_cb = get_compile_time_arg_val(0);
    constexpr uint32_t tiled_cb = get_compile_time_arg_val(1);  // k * ntiles_c tiles
    constexpr uint32_t out_cb = get_compile_time_arg_val(2);    // tiled output shard, globally allocated
    constexpr uint32_t ntiles_c = get_compile_time_arg_val(3);
    constexpr uint32_t window = get_compile_time_arg_val(4);    // k = kernel_h * kernel_w
    const uint32_t nchunks = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(work_cb, tiled_cb);
    for (uint32_t c = 0; c < nchunks; ++c) {
        tilize_init(work_cb, ntiles_c, tiled_cb);
        for (uint32_t j = 0; j < window; ++j) {
            cb_wait_front(work_cb, ntiles_c);
            cb_reserve_back(tiled_cb, ntiles_c);
            tilize_block(work_cb, ntiles_c, tiled_cb);
            cb_push_back(tiled_cb, ntiles_c);
            cb_pop_front(work_cb, ntiles_c);
        }
        tilize_uninit(work_cb, tiled_cb);

        cb_wait_front(tiled_cb, window * ntiles_c);
        cb_reserve_back(out_cb, ntiles_c);
        // window <= 8: all k tiles of one channel tile fit in DST at once, so each init runs once per tile.
        for (uint32_t t = 0; t < ntiles_c; ++t) {
            tile_regs_acquire();
            copy_init(tiled_cb);
            for (uint32_t j = 0; j < window; ++j) {
                copy_tile(tiled_cb, j * ntiles_c + t, j);
            }
            binary_max_tile_init();
            for (uint32_t j = 1; j < window; ++j) {
                binary_max_tile(0, j, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out_cb, t);
            tile_regs_release();
        }
        cb_push_back(out_cb, ntiles_c);
        cb_pop_front(tiled_cb, window * ntiles_c);
    }
}
