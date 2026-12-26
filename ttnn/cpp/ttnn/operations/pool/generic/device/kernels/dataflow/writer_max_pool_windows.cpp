// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MaxPoolWindowsProgramFactory writer: every pool of a channel group, a plane of 16 channels in raster order, to its
// faces of the output, with zeros below the last pixel.  Before that, the ones that GMPOOL needs.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
    constexpr uint32_t images = get_compile_time_arg_val(2);  // pages of cb_out per plane
    constexpr uint32_t pixels = get_compile_time_arg_val(3);  // of all images
    constexpr uint32_t dst_wt = get_compile_time_arg_val(4);
    constexpr uint32_t first_group = get_compile_time_arg_val(5);
    constexpr uint32_t groups = get_compile_time_arg_val(6);
    constexpr uint32_t pools = get_compile_time_arg_val(7);
    constexpr auto dst_args = TensorAccessorArgs<8>();
    constexpr uint32_t PIXEL_BYTES = 32, FACE_PIXELS = 16, FACE_BYTES = FACE_PIXELS * PIXEL_BYTES;
    static_assert(MEM_ZEROS_SIZE >= FACE_BYTES);
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t begin = get_arg_val<uint32_t>(1);
    const uint32_t end = get_arg_val<uint32_t>(2);
    const auto dst = TensorAccessor(dst_args, dst_addr, 4 * FACE_BYTES);

    volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < PIXEL_BYTES / 4; ++i) {
        ones[i] = 0x3F803F80;  // 1.0, twice
    }
    cb_push_back(cb_ones, 1);

    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t group = first_group + i % pools * groups + i / pools;
        cb_wait_front(cb_out, images);
        const uint32_t plane = get_read_ptr(cb_out);
        const auto write_face = [&](uint32_t first, uint64_t to) {
            uint32_t bytes = 0;
            if (first < pixels) {
                bytes = pixels - first < FACE_PIXELS ? (pixels - first) * PIXEL_BYTES : FACE_BYTES;
                noc_async_write(plane + first * PIXEL_BYTES, to, bytes);
            }
            if (bytes < FACE_BYTES) {
                noc_async_write(MEM_ZEROS_BASE, to + bytes, FACE_BYTES - bytes);
            }
        };
        for (uint32_t first = 0, page = group / 2; first < pixels; first += 2 * FACE_PIXELS, page += dst_wt) {
            const uint64_t upper = dst.get_noc_addr(page, group % 2 * FACE_BYTES);
            write_face(first, upper);
            write_face(first + FACE_PIXELS, upper + 2 * FACE_BYTES);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, images);
    }
    noc_async_write_barrier();
}
