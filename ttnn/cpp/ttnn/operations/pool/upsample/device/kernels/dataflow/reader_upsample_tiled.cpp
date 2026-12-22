// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// UpsampleTiledProgramFactory reader: this core's input tile rows, one row (Ct tiles) at a time.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t src_wt = get_compile_time_arg_val(2);  // input row width in tiles
    constexpr uint32_t src_c0 = get_compile_time_arg_val(3);  // first channel tile read
    constexpr auto src_args = TensorAccessorArgs<4>();
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t page_bytes = get_tile_size(cb_in);
    const auto src = TensorAccessor(src_args, src_addr, page_bytes);
    for (uint32_t r = row0; r < row0 + nrows; ++r) {
        cb_reserve_back(cb_in, Ct);
        uint32_t dst = get_write_ptr(cb_in);
        for (uint32_t c = 0; c < Ct; ++c, dst += page_bytes) {
            noc_async_read_page(r * src_wt + src_c0 + c, src, dst);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, Ct);
    }
}
