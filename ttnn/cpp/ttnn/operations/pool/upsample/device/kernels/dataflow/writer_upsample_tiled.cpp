// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// UpsampleTiledProgramFactory writer: builds each output tile row (32 C-wide sticks) from the untilized input
// rows, hands it to the compute kernel to tilize, and writes the tilized rows out.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t Ct = get_compile_time_arg_val(3);
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t total_out = get_compile_time_arg_val(5);
    constexpr uint32_t W = get_compile_time_arg_val(8);
    constexpr uint32_t Wo = get_compile_time_arg_val(10);
    constexpr uint32_t sh = get_compile_time_arg_val(11);
    constexpr uint32_t sw = get_compile_time_arg_val(12);
    constexpr uint32_t dst_wt = get_compile_time_arg_val(13);  // output row width in tiles
    constexpr uint32_t dst_c0 = get_compile_time_arg_val(14);  // first channel tile written
    constexpr auto dst_args = TensorAccessorArgs<15>();

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t nt = get_arg_val<uint32_t>(2);
    const uint32_t i0 = get_arg_val<uint32_t>(3);
    const uint32_t ni = get_arg_val<uint32_t>(4);
    const uint32_t page_bytes = get_tile_size(cb_out);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);

    auto write_row = [&](uint32_t t) {
        cb_wait_front(cb_out, Ct);
        uint32_t src = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < Ct; ++c, src += page_bytes) {
            noc_async_write_page(t * dst_wt + dst_c0 + c, dst, src);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, Ct);
    };

    // Walk the output pixels: every input row repeats sh times, every pixel of it sw times.  Images follow each other
    // without a gap in input and output, so the batch needs no special care.  All sticks are the same size and come
    // from this core, so the NoC command is programmed once and only the two addresses change.
    static_assert(stick_bytes <= NOC_MAX_BURST_SIZE);
    const uint32_t first = t0 * 32, out_row = first / Wo;
    uint32_t row_repeat = out_row % sh, x = (first % Wo) / sw, pixel_repeat = (first % Wo) % sw;
    uint32_t row_addr = get_read_ptr(cb_rm) + (out_row / sh) * W * stick_bytes - i0 * 32 * stick_bytes;
    uint32_t src = row_addr + x * stick_bytes;
    uint32_t left = total_out - first;  // output pixels still to come
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if (nt > 0) {
        // The input rows this core needs are all untilized before the first gather.
        cb_wait_front(cb_rm, ni * Ct);
    }
    for (uint32_t k = 0; k < nt; ++k) {
        cb_reserve_back(cb_g, Ct);
        uint32_t g = get_write_ptr(cb_g);
        const uint32_t end = g + 32 * stick_bytes, valid = left < 32 ? left : 32;
        noc_async_read_one_packet_set_state(get_noc_addr(src), stick_bytes);
        for (const uint32_t valid_end = g + valid * stick_bytes; g < valid_end; g += stick_bytes) {
            noc_async_read_one_packet_with_state(src, g);
            if (++pixel_repeat < sw) {
                continue;
            }
            pixel_repeat = 0;
            src += stick_bytes;
            if (++x == W) {
                x = 0;
                if (++row_repeat == sh) {
                    row_repeat = 0;
                    row_addr += W * stick_bytes;
                }
                src = row_addr;
            }
        }
        left -= valid;
        for (; g < end; g += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, g, end - g < MEM_ZEROS_SIZE ? end - g : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, Ct);
        if (k > 0) {
            write_row(t0 + k - 1);
        }
    }
    if (nt > 0) {
        write_row(t0 + nt - 1);
    }
}
