// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MaxPoolCascadeProgramFactory compute: each pass, the elementwise max of K windows of the source buffer offset
// by s*step sticks (step 1: row pass, Wp: column pass), packed into the other buffer.  cb_buf has 32-byte pages,
// so tile indices are stick offsets.  The data is row-major, not tilized; an elementwise max does not care.
// From the second pool on the source already holds maxima over a radius >= R, so the 3 windows at -R, 0, +R cover
// all K (also at the image edge: what a window centred outside the image would add, the one at 0 already has).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t cb_go = get_compile_time_arg_val(1);
    constexpr uint32_t cb_done = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);  // 64-stick tiles per pass
    constexpr uint32_t PASSES = get_compile_time_arg_val(4);  // per channel group: 2 per pool
    constexpr uint32_t R = get_compile_time_arg_val(5);
    constexpr uint32_t Wp = get_compile_time_arg_val(6);
    constexpr uint32_t S = get_compile_time_arg_val(7);
    const uint32_t npasses = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_buf, cb_buf);
    copy_init(cb_buf);
    binary_max_tile_init();
    for (uint32_t p = 0; p < npasses; ++p) {
        cb_wait_front(cb_go, 1);
        cb_pop_front(cb_go, 1);
        const uint32_t step = (p % 2 == 0) ? 1 : Wp;
        const uint32_t src = (p % 2) * S + R * Wp + R;
        const uint32_t dst = ((p + 1) % 2) * S + R * Wp + R;
        const uint32_t stride = p % PASSES < 2 ? step : R * step;
        for (uint32_t t = 0; t < T; ++t) {
            tile_regs_acquire();
            uint32_t window = src + t * 64 - R * step;
            const uint32_t last = window + 2 * R * step;
            copy_tile(cb_buf, window, 0);
            while (window != last) {
                window += stride;
                copy_tile(cb_buf, window, 1);
                binary_max_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_buf, dst + t * 64);
            tile_regs_release();
        }
        cb_reserve_back(cb_done, 1);
        cb_push_back(cb_done, 1);
    }
}
