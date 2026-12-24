// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory writer: weights and bias (read by a few cores of the group, a slice each, and multicast),
// the images of flat_conv_common.hpp that belong to this kernel (stride 1: column -1; stride 2: the odd rows), and
// the output tiles as the compute kernel produces them.
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_f = get_compile_time_arg_val(COMMON_CT_ARGS);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(COMMON_CT_ARGS + 1);
    constexpr uint32_t cb_weights = get_compile_time_arg_val(COMMON_CT_ARGS + 2);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(COMMON_CT_ARGS + 3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(COMMON_CT_ARGS + 4);
    constexpr uint32_t KT = get_compile_time_arg_val(COMMON_CT_ARGS + 5);         // weight width in tiles
    constexpr uint32_t KC = get_compile_time_arg_val(COMMON_CT_ARGS + 6);         // output tile columns per core
    constexpr uint32_t DST_WT = get_compile_time_arg_val(COMMON_CT_ARGS + 7);     // output tensor width in tiles
    constexpr uint32_t DST_C0 = get_compile_time_arg_val(COMMON_CT_ARGS + 8);     // first tile column written
    constexpr uint32_t SUBBLOCK_H = get_compile_time_arg_val(COMMON_CT_ARGS + 9);
    constexpr uint32_t SUBBLOCK_W = get_compile_time_arg_val(COMMON_CT_ARGS + 10);
    constexpr uint32_t CHUNK_ROWS = get_compile_time_arg_val(COMMON_CT_ARGS + 11);
    constexpr uint32_t SLICES = get_compile_time_arg_val(COMMON_CT_ARGS + 12);    // weight slices; semaphore ids 0..
    constexpr bool HAS_BIAS = get_compile_time_arg_val(COMMON_CT_ARGS + 13) != 0;
    constexpr auto w_args = TensorAccessorArgs<COMMON_CT_ARGS + 14>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr uint32_t WEIGHT_ROWS = KERNEL * KERNEL * Ct;

    const FlatGeometry g = flat_geometry();
    uint32_t arg = GEOMETRY_RT_ARGS;
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t o_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t k0 = get_arg_val<uint32_t>(arg++);      // first output tile column of this core
    const uint32_t slice = get_arg_val<uint32_t>(arg++);   // weight slice this core reads; >= SLICES: none
    const uint32_t others = get_arg_val<uint32_t>(arg++);  // the other cores of the group
    const uint32_t x0 = get_arg_val<uint32_t>(arg++), y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t x1 = get_arg_val<uint32_t>(arg++), y1 = get_arg_val<uint32_t>(arg++);

    const uint32_t weights = get_write_ptr(cb_weights);
    const uint32_t bias = HAS_BIAS ? get_write_ptr(cb_bias) : 0;
    if (slice < SLICES) {
        const auto w = TensorAccessor(w_args, w_addr, TILE_BYTES);
        const uint32_t r0 = WEIGHT_ROWS * slice / SLICES, r1 = WEIGHT_ROWS * (slice + 1) / SLICES;
        const uint32_t start = weights + r0 * KC * TILE_BYTES;
        uint32_t dst = start;
        for (uint32_t r = r0; r < r1; ++r) {
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                noc_async_read_page(r * KT + k0 + c, w, dst);
            }
        }
        if (HAS_BIAS && slice == 0) {
            const auto b = TensorAccessor(b_args, b_addr, TILE_BYTES);
            for (uint32_t c = 0; c < KC; ++c) {
                noc_async_read_page(k0 + c, b, bias + c * TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        const uint32_t semaphore = get_semaphore(slice);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore) = 1;
        if (others > 0) {
            noc_async_write_multicast(start, get_noc_multicast_addr(x0, y0, x1, y1, start), dst - start, others);
            if (HAS_BIAS && slice == 0) {
                noc_async_write_multicast(
                    bias, get_noc_multicast_addr(x0, y0, x1, y1, bias), KC * TILE_BYTES, others);
            }
            // The data must leave before the flag: on Blackhole they go through separate command FIFOs.
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(semaphore, get_noc_multicast_addr(x0, y0, x1, y1, semaphore), others);
        }
    }
    if (g.nt == 0) {
        noc_async_write_barrier();
        return;
    }

    if constexpr (KERNEL == 3) {
        const uint32_t f = get_read_ptr(cb_f);
        if constexpr (STRIDE == 1) {
            make_image_stride1<true>(g, f, f + 2 * IMG_BYTES, cb_f);
        } else {
            make_images_stride2<1>(g, f, f + F_BYTES + 2 * IMG_BYTES, f + F_BYTES + 3 * IMG_BYTES, cb_f);
        }
        cb_reserve_back(cb_ready, 1);
        cb_push_back(cb_ready, 1);
    }

    for (uint32_t s = 0; s < SLICES; ++s) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s)), 1);
    }
    cb_reserve_back(cb_weights, WEIGHT_ROWS * KC);
    cb_push_back(cb_weights, WEIGHT_ROWS * KC);
    if constexpr (HAS_BIAS) {
        cb_reserve_back(cb_bias, KC);
        cb_push_back(cb_bias, KC);
    }

    // Subblocks in the order the compute kernel packs them.
    const auto out = TensorAccessor(o_args, o_addr, TILE_BYTES);
    for (uint32_t chunk = 0; chunk < g.nt; chunk += CHUNK_ROWS) {
        const uint32_t chunk_end = chunk + CHUNK_ROWS < g.nt ? chunk + CHUNK_ROWS : g.nt;
        for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
            const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
            for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                cb_wait_front(cb_out, h * SUBBLOCK_W);
                uint32_t src = get_read_ptr(cb_out);
                for (uint32_t i = 0; i < h; ++i) {
                    uint32_t page = (g.t0 + r + i) * DST_WT + DST_C0 + k0 + c;
                    for (uint32_t j = 0; j < SUBBLOCK_W; ++j, src += TILE_BYTES) {
                        noc_async_write_page(page++, out, src);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, h * SUBBLOCK_W);
            }
        }
    }
    noc_async_write_barrier();
}
