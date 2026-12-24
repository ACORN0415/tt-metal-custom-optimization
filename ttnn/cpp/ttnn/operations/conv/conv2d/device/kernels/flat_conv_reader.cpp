// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory reader: the residual tiles, the input tile rows this core's windows touch (1x1 conv:
// straight into the activation CB), and the images of flat_conv_common.hpp that belong to this kernel (stride 1: F and
// column +1; stride 2: the even rows).
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

// Channels 16 * SRC_HALF .. + 16 of a tile page into channels 16 * dst_half .. + 16 of the tile at dst.
template <typename Accessor>
FORCE_INLINE void read_half_tile(
    const Accessor& src, uint32_t page, uint32_t src_half, uint32_t dst, uint32_t dst_half) {
    noc_async_read(src.get_noc_addr(page, src_half * FACE_BYTES), dst + dst_half * FACE_BYTES, FACE_BYTES);
    noc_async_read(
        src.get_noc_addr(page, (2 + src_half) * FACE_BYTES), dst + (2 + dst_half) * FACE_BYTES, FACE_BYTES);
}
FORCE_INLINE void zero_half_tile(uint32_t dst, uint32_t half) {
    zero(dst + half * FACE_BYTES, FACE_BYTES);
    zero(dst + (2 + half) * FACE_BYTES, FACE_BYTES);
}

void kernel_main() {
    constexpr uint32_t cb_src = get_compile_time_arg_val(COMMON_CT_ARGS);
    constexpr uint32_t cb_f = get_compile_time_arg_val(COMMON_CT_ARGS + 1);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(COMMON_CT_ARGS + 2);
    constexpr uint32_t cb_residual = get_compile_time_arg_val(COMMON_CT_ARGS + 3);
    constexpr uint32_t SRC_WT = get_compile_time_arg_val(COMMON_CT_ARGS + 4);  // input width in tiles
    constexpr uint32_t SRC_C0 = get_compile_time_arg_val(COMMON_CT_ARGS + 5);  // first tile column read
    // The channel window starts / ends in the middle of a tile: the other half belongs to someone else, read zeros.
    constexpr bool SKIP_FIRST_HALF = get_compile_time_arg_val(COMMON_CT_ARGS + 6) != 0;
    constexpr bool SKIP_LAST_HALF = get_compile_time_arg_val(COMMON_CT_ARGS + 7) != 0;
    constexpr uint32_t RES_WT = get_compile_time_arg_val(COMMON_CT_ARGS + 8);  // residual width in tiles, 0: none
    constexpr uint32_t RES_HALF0 = get_compile_time_arg_val(COMMON_CT_ARGS + 9);  // first residual channel / 16
    constexpr uint32_t OUT_HALVES = get_compile_time_arg_val(COMMON_CT_ARGS + 10);  // output channels / 16, rounded up
    constexpr uint32_t KC = get_compile_time_arg_val(COMMON_CT_ARGS + 11);          // output tile columns per core
    constexpr uint32_t NT = get_compile_time_arg_val(COMMON_CT_ARGS + 12);          // most output tile rows per core
    constexpr uint32_t SRC_CB_ROWS = get_compile_time_arg_val(COMMON_CT_ARGS + 13);  // capacity of cb_src
    constexpr uint32_t READ_ROWS = 4;
    constexpr auto src_args = TensorAccessorArgs<COMMON_CT_ARGS + 14>();
    constexpr auto res_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const FlatGeometry g = flat_geometry();
    if (g.nt == 0) {
        return;
    }
    auto read_residual = [&]() {
        const uint32_t res_addr = get_arg_val<uint32_t>(GEOMETRY_RT_ARGS + 1);
        const uint32_t k0 = get_arg_val<uint32_t>(GEOMETRY_RT_ARGS + 2);  // first output tile column of this core
        const auto res = TensorAccessor(res_args, res_addr, TILE_BYTES);
        cb_reserve_back(cb_residual, NT * KC);
        uint32_t dst = get_write_ptr(cb_residual);
        for (uint32_t r = 0; r < g.nt; ++r) {
            const uint32_t row_page = (g.t0 + r) * RES_WT;
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                const uint32_t out_half = 2 * (k0 + c), res_half = RES_HALF0 + out_half;
                const bool has_second = out_half + 1 < OUT_HALVES;
                if (RES_HALF0 % 2 == 0 && has_second) {
                    noc_async_read_page(row_page + res_half / 2, res, dst);
                    continue;
                }
                read_half_tile(res, row_page + res_half / 2, res_half % 2, dst, 0);
                if (has_second) {
                    read_half_tile(res, row_page + (res_half + 1) / 2, (res_half + 1) % 2, dst, 1);
                } else {
                    zero_half_tile(dst, 1);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_residual, NT * KC);
    
    };
    if constexpr (KERNEL == 1 && RES_WT != 0) {
        read_residual();  // first: the compute kernel wants it before it frees any activation
    }

    const uint32_t src_addr = get_arg_val<uint32_t>(GEOMETRY_RT_ARGS);
    const auto src = TensorAccessor(src_args, src_addr, TILE_BYTES);
    // A few rows per DRAM round trip, never across the end of the CB.
    for (uint32_t r = 0, cb_row = 0, batch = 0; r < g.nv; r += batch) {
        batch = g.nv - r < READ_ROWS ? g.nv - r : READ_ROWS;
        batch = SRC_CB_ROWS - cb_row < batch ? SRC_CB_ROWS - cb_row : batch;
        cb_row = cb_row + batch == SRC_CB_ROWS ? 0 : cb_row + batch;
        cb_reserve_back(cb_src, batch * Ct);
        uint32_t dst = get_write_ptr(cb_src);
        for (uint32_t i = 0; i < batch; ++i) {
            uint32_t page = (g.v0 + r + i) * SRC_WT + SRC_C0;
            for (uint32_t c = 0; c < Ct; ++c, ++page, dst += TILE_BYTES) {
                if (SKIP_FIRST_HALF && c == 0) {
                    zero_half_tile(dst, 0);
                    read_half_tile(src, page, 1, dst, 1);
                } else if (SKIP_LAST_HALF && c == Ct - 1) {
                    read_half_tile(src, page, 0, dst, 0);
                    zero_half_tile(dst, 1);
                } else {
                    noc_async_read_page(page, src, dst);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_src, batch * Ct);
    }

    if constexpr (KERNEL == 3) {
        if constexpr (RES_WT != 0) {
            read_residual();
        }
        const uint32_t f = get_read_ptr(cb_f);
        if constexpr (STRIDE == 1) {
            make_image_stride1<false>(g, f, f + IMG_BYTES, cb_f);
        } else {
            make_images_stride2<0>(g, f, f + F_BYTES, f + F_BYTES + IMG_BYTES, cb_f);
        }
        cb_reserve_back(cb_ready, 1);
        cb_push_back(cb_ready, 1);
    }
}
