// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MaxPoolWindowsProgramFactory reader: for every channel group its faces, one after the other, which is a plane of 16
// channels in raster order.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t faces = get_compile_time_arg_val(1);
    constexpr uint32_t src_wt = get_compile_time_arg_val(2);
    constexpr uint32_t first_group = get_compile_time_arg_val(3);
    constexpr uint32_t pools = get_compile_time_arg_val(4);
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr uint32_t FACE_BYTES = 512;
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t begin = get_arg_val<uint32_t>(1);
    const uint32_t end = get_arg_val<uint32_t>(2);
    const auto src = TensorAccessor(src_args, src_addr, 4 * FACE_BYTES);

    for (uint32_t g = begin / pools; g * pools < end; ++g) {
        const uint32_t group = first_group + g;
        cb_reserve_back(cb_in, 1);
        uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t face = 0, page = group / 2; face < faces; face += 2, page += src_wt) {
            const uint64_t upper = src.get_noc_addr(page, group % 2 * FACE_BYTES);
            noc_async_read(upper, l1, FACE_BYTES);
            l1 += FACE_BYTES;
            if (face + 1 < faces) {
                noc_async_read(upper + 2 * FACE_BYTES, l1, FACE_BYTES);
                l1 += FACE_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
}
