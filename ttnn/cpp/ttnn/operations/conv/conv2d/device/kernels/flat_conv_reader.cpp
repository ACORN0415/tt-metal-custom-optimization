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

struct Reader {
    const uint32_t region = cb_region_start();

    template <typename Cfg>
    __attribute__((noinline)) void run(uint32_t step) {
        constexpr uint32_t Ct = Cfg::Ct, KC = Cfg::KC;
        const FlatGeometry g = flat_geometry(step);
        if (g.nt == 0) {
            return;
        }
        wait_for_step(step);
        set_up_circular_buffers<Cfg>(region);
        if constexpr (Cfg::KERNEL == 1 && Cfg::RES_WT != 0) {
            read_residual<Cfg>(step, g);  // first: the compute kernel wants it before it frees any activation
        }

        // The input, a few rows per DRAM round trip, never across the end of the CB.
        constexpr uint32_t SRC_CB_ROWS = Cfg::template CB_TILES<CB_SRC> / Ct, READ_ROWS = 4;
        const auto src = TensorAccessor(accessor_args, step_arg(step, ARG_IN_ADDR), TILE_BYTES);
        const uint32_t first_page = g.v0 * Cfg::SRC_WT + step_arg(step, ARG_IN_C0);
        for (uint32_t r = 0, cb_row = 0, batch = 0; r < g.nv; r += batch) {
            batch = g.nv - r < READ_ROWS ? g.nv - r : READ_ROWS;
            batch = SRC_CB_ROWS - cb_row < batch ? SRC_CB_ROWS - cb_row : batch;
            cb_row = cb_row + batch == SRC_CB_ROWS ? 0 : cb_row + batch;
            cb_reserve_back(CB_SRC, batch * Ct);
            uint32_t dst = get_write_ptr(CB_SRC);
            for (uint32_t i = 0; i < batch; ++i) {
                uint32_t page = first_page + (r + i) * Cfg::SRC_WT;
                for (uint32_t c = 0; c < Ct; ++c, ++page, dst += TILE_BYTES) {
                    if (Cfg::SKIP_FIRST_HALF && c == 0) {
                        zero_half_tile(dst, 0);
                        read_half_tile(src, page, 1, dst, 1);
                    } else if (Cfg::SKIP_LAST_HALF && c == Ct - 1) {
                        read_half_tile(src, page, 0, dst, 0);
                        zero_half_tile(dst, 1);
                    } else {
                        noc_async_read_one_packet(src.get_noc_addr(page), dst, TILE_BYTES);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_SRC, batch * Ct);
        }

        if constexpr (Cfg::KERNEL == 3) {
            if constexpr (Cfg::RES_WT != 0) {
                read_residual<Cfg>(step, g);
            }
            const uint32_t f = get_read_ptr(CB_F);
            if constexpr (Cfg::STRIDE == 1) {
                make_image_stride1<Cfg, false>(g, f, f + Cfg::IMG_BYTES);
            } else {
                make_images_stride2<Cfg, 0>(g, f, f + Cfg::F_BYTES, f + Cfg::F_BYTES + Cfg::IMG_BYTES);
            }
            cb_reserve_back(CB_READY_READER, 1);
            cb_push_back(CB_READY_READER, 1);
        }
    }

    template <typename Cfg>
    FORCE_INLINE void read_residual(uint32_t step, const FlatGeometry& g) {
        constexpr uint32_t KC = Cfg::KC, TILES = Cfg::template CB_TILES<CB_RESIDUAL>;
        const auto res = TensorAccessor(accessor_args, step_arg(step, ARG_RES_ADDR), TILE_BYTES);
        const uint32_t half0 = step_arg(step, ARG_RES_HALF0), k0 = step_arg(step, ARG_K0);
        cb_reserve_back(CB_RESIDUAL, TILES);
        uint32_t dst = get_write_ptr(CB_RESIDUAL);
        for (uint32_t r = 0; r < g.nt; ++r) {
            const uint32_t row_page = (g.t0 + r) * Cfg::RES_WT;
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                const uint32_t out_half = 2 * (k0 + c), res_half = half0 + out_half;
                const bool has_second = out_half + 1 < Cfg::OUT_HALVES;
                if (half0 % 2 == 0 && has_second) {
                    noc_async_read_one_packet(res.get_noc_addr(row_page + res_half / 2), dst, TILE_BYTES);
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
        cb_push_back(CB_RESIDUAL, TILES);
    }

    static constexpr auto accessor_args = TensorAccessorArgs<ACCESSOR_CT_BASE>();
};

void kernel_main() {
    Reader reader;
    run_steps(reader);
}
