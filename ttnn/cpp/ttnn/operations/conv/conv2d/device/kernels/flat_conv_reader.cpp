// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory reader: the residual tiles, the input tile rows this core's windows touch (1x1 conv:
// straight into the activation CB), and the images of flat_conv_common.hpp that belong to this kernel (stride 1: F and
// column +1; stride 2: the even rows).  Config::IN_PLANES: a share of the faces of the input, straight into F.  An
// upsample step: the input, and the first half of the output image.
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

struct Reader {
    const FlatRegion region;

    template <typename Part>
    FORCE_INLINE void run(uint32_t step) {
        run_step<typename Part::Cfg>(step, Part::SRC_WT, Part::RES_WT);
        if (ZERO_TILES > 0 && step == 0) {
            make_own_zeros(region.zeros());
        }
    }

private:
    template <typename Cfg>
    __attribute__((noinline)) void run_step(uint32_t step, uint32_t src_wt, uint32_t res_wt) {
        constexpr uint32_t Ct = Cfg::Ct;
        const FlatGeometry g = flat_geometry(step);
        if (g.nt == 0) {
            return;
        }
        if constexpr (Cfg::IN_PLANES) {
            run_planes<Cfg>(step, src_wt, res_wt, g);
            return;
        }
        if constexpr (!Cfg::HOLDS_INPUT) {
            // What cb_reserve_back goes by.
            get_local_cb_interface(CB_SRC).fifo_num_pages = Cfg::template CB_TILES<CB_SRC>;
        }
        const uint32_t src = region.at<Cfg, CB_SRC>();
        FlatSpan span{};
        if constexpr (Cfg::KERNEL == 3 && Cfg::STRIDE == 1) {
            span = flat_span<Cfg>(g);
        }
        const bool has_border = span.has_border();
        const uint32_t rows = step_arg(step, ARG_READER_ROWS);
        // All that can be done before the step may start.
        InputRows in = input_rows(step, src_wt, 0);
        begin_read_tiles();
        wait_for_step(step);
        if constexpr (Cfg::RESIDUAL_IN_OUTPUT && !Cfg::HOLDS_OUTPUT) {
            output_written = *get_cb_tiles_acked_ptr(CB_OUT);
        }
        if (has_border) {
            clear_border<Cfg>(span, region.at<Cfg, CB_F>());  // the barriers below cover it
            begin_read_tiles();
        }
        if constexpr (Cfg::KERNEL == 1 && Cfg::HAS_RESIDUAL) {
            // First: the compute kernel wants it before it frees any activation.
            read_residual<Cfg>(step, res_wt, g, 0);
            begin_read_tiles();
        }

        // This kernel's share of the input, a few rows per DRAM round trip, never across the end of the CB.
        constexpr uint32_t SRC_CB_ROWS = Cfg::template CB_TILES<CB_SRC> / Ct, READ_ROWS = 4;
        if constexpr (Cfg::HOLDS_INPUT && SRC_CB_ROWS <= READ_ROWS) {
            if (rows > 0) {
                read_input_rows<Cfg>(in, rows, src);
                noc_async_read_barrier();
                push_tiles(CB_SRC, rows * Ct);
            }
        } else {
            for (uint32_t r = 0, cb_row = 0, batch = 0; r < rows; r += batch) {
                batch = rows - r < READ_ROWS ? rows - r : READ_ROWS;
                if (r > 0) {
                    if constexpr (Cfg::KERNEL == 1 && RESIDUAL_CHUNKS<Cfg>) {
                        // CB_SRC holds a chunk.
                        if (cb_row == 0) {
                            read_residual<Cfg>(step, res_wt, g, r);
                            begin_read_tiles();
                        }
                    }
                    in = input_rows(step, src_wt, r);
                    if constexpr (Cfg::SKIP_FIRST_HALF || Cfg::SKIP_LAST_HALF) {
                        begin_read_tiles();
                    }
                }
                if constexpr (!Cfg::HOLDS_INPUT) {
                    batch = SRC_CB_ROWS - cb_row < batch ? SRC_CB_ROWS - cb_row : batch;
                    cb_reserve_back(CB_SRC, batch * Ct);
                }
                read_input_rows<Cfg>(in, batch, src + cb_row * Ct * TILE_BYTES);
                cb_row = !Cfg::HOLDS_INPUT && cb_row + batch == SRC_CB_ROWS ? 0 : cb_row + batch;
                noc_async_read_barrier();
                push_tiles(CB_SRC, batch * Ct);
            }
        }
        if (rows < g.nv) {
            // The writer put the other rows right behind (the CB holds all of them then).
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INPUT)), step + 1);
            push_tiles(CB_SRC, (g.nv - rows) * Ct);
        }

        if constexpr (Cfg::KERNEL == FLAT_UPSAMPLE) {
            upsample_pixels<Cfg>(g, 0, g.nt * 16, region.at<Cfg, CB_F>(), region.at<Cfg, CB_ACT>());
            push_tiles(CB_READY_READER, 1);
        }
        if constexpr (Cfg::KERNEL == 3) {
            if constexpr (Cfg::HAS_RESIDUAL) {
                read_residual<Cfg>(step, res_wt, g, 0);
            }
            const uint32_t f = region.at<Cfg, CB_F>();
            if constexpr (Cfg::STRIDE == 1) {
                make_image_stride1<Cfg, false>(g, step, f, f + Cfg::IMG_BYTES);
            } else {
                make_images_stride2<Cfg, 0>(g, f, f + Cfg::F_BYTES, f + Cfg::F_BYTES + Cfg::IMG_BYTES);
            }
            push_tiles(CB_READY_READER, 1);
            read_other_residual_chunks<Cfg>(step, res_wt, g);
        }
    }

    // A 3x3 step whose activations are multiplied from planes of F.
    template <typename Cfg>
    FORCE_INLINE void run_planes(uint32_t step, uint32_t src_wt, uint32_t res_wt, const FlatGeometry& g) {
        const uint32_t f = region.at<Cfg, CB_F>(), share = step_arg(step, ARG_READER_ROWS);
        const auto start = [&]() __attribute__((always_inline)) {
            wait_for_step(step);
            if constexpr (Cfg::RESIDUAL_IN_OUTPUT && !Cfg::HOLDS_OUTPUT) {
                output_written = *get_cb_tiles_acked_ptr(CB_OUT);
            }
        };
        if constexpr (Cfg::STRIDE == 1) {
            const FlatSpan span = flat_span<Cfg>(g);
            const FacesToRead faces = faces_to_read<Cfg>(step, src_wt, g, f, 0, share);
            start();
            read_planes<Cfg>(faces);
            zero(f + Cfg::IMG_BYTES, FACE_BYTES);
            clear_border<Cfg>(span, f);
            noc_async_read_barrier();
        } else {
            using S = Split<Cfg>;
            const PairSpan span = pair_span<Cfg>(g, f);
            const uint32_t behind_images = region.at<Cfg, CB_ACT>() + S::ZEROS;
            start();
            read_pairs<Cfg>(step, src_wt, span, 0, share);
            if (span.odd < 0) {
                const uint32_t above = span.f_odd + span.odd * Cfg::PIXEL_BYTES;
                zero_every(above, f + Cfg::PLANES * S::F_PLANE_BYTES, S::F_PLANE_BYTES, -span.odd * Cfg::PIXEL_BYTES);
            }
            zero(behind_images, 2 * FACE_BYTES);
            noc_async_read_barrier();
            write_matrix(region.at<Cfg, CB_ACT>() + S::MATRIX);
        }
        push_tiles(CB_READY_READER, 1);
        if constexpr (Cfg::HAS_RESIDUAL) {
            read_residual<Cfg>(step, res_wt, g, 0);
            read_other_residual_chunks<Cfg>(step, res_wt, g);
        }
    }

    // Over a face of zeros, the matrix that flat_conv_split.hpp multiplies by: row i takes pixel 2 * i of 16, row 8 + i
    // the one after it.
    static __attribute__((noinline)) void write_matrix(uint32_t face) {
        constexpr uint16_t ONE = 0x3f80;
        volatile tt_l1_ptr uint16_t* const matrix = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face);
        for (uint32_t i = 0; i < 8; ++i) {
            matrix[i * 16 + 2 * i] = ONE;
            matrix[(8 + i) * 16 + 2 * i + 1] = ONE;
        }
        (void)matrix[255];  // the last one has arrived
    }

    // The residual comes in chunks, as the output leaves.
    template <typename Cfg>
    static constexpr bool RESIDUAL_CHUNKS = Cfg::RESIDUAL_IN_OUTPUT && !Cfg::HOLDS_OUTPUT;
    uint16_t output_written = 0;  // tiles the writer has taken out of CB_OUT, before the chunk

    template <typename Cfg>
    FORCE_INLINE void read_other_residual_chunks(uint32_t step, uint32_t res_wt, const FlatGeometry& g) {
        if constexpr (RESIDUAL_CHUNKS<Cfg>) {
            for (uint32_t r = Cfg::CHUNK_ROWS; r < g.nt; r += Cfg::CHUNK_ROWS) {
                read_residual<Cfg>(step, res_wt, g, r);
            }
        }
    }

    // The tiles from output row r0 on: all of them, or those of the chunk, as soon as the last chunk has left CB_OUT.
    template <typename Cfg>
    FORCE_INLINE void read_residual(uint32_t step, uint32_t res_wt, const FlatGeometry& g, uint32_t r0) {
        constexpr uint32_t KC = Cfg::KC, TILES = Cfg::template CB_TILES<CB_RESIDUAL>;
        uint32_t nt = g.nt - r0;
        if constexpr (RESIDUAL_CHUNKS<Cfg>) {
            if (nt > Cfg::CHUNK_ROWS) {
                nt = Cfg::CHUNK_ROWS;
            }
            if (r0 > 0) {
                output_written += Cfg::CHUNK_ROWS * KC;
                volatile tt_reg_ptr uint32_t* const acked = get_cb_tiles_acked_ptr(CB_OUT);
                while (static_cast<uint16_t>(*acked) != output_written) {
                }
            }
        }
        const uint32_t address = step_arg(step, ARG_RES_ADDR);
        const uint32_t half0 = step_arg(step, ARG_RES_HALF0), k0 = step_arg(step, ARG_K0);
        uint32_t dst = region.at<Cfg, Cfg::RESIDUAL_IN_OUTPUT ? CB_OUT : CB_RESIDUAL>();
        const bool from_lower_half = Cfg::HALF_ROWS && r0 == 0 && g.from_lower_half();
        if (half0 % 2 == 0 && 2 * (k0 + KC) <= Cfg::OUT_HALVES) {  // whole tiles
            uint32_t page = (g.t0 + r0) * res_wt + half0 / 2 + k0;
            begin_read_tiles();
            if (from_lower_half) {
                move_half_tiles<false>(find_page(address, page), true, KC, dst);
                page += res_wt;
                dst += KC * TILE_BYTES;
                --nt;
            }
            if (!Cfg::HALF_ROWS || nt > 0) {
                read_tiles(address, page, res_wt, nt, KC, dst);
            }
            noc_async_read_barrier();
            push_tiles(CB_RESIDUAL, TILES);
            return;
        }
        const auto res = TensorAccessor(accessor_args, address, TILE_BYTES);
        const auto read_row = [&]<bool LOWER_ROWS>(uint32_t row_page) {
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                const uint32_t out_half = 2 * (k0 + c), res_half = half0 + out_half;
                const bool has_second = out_half + 1 < Cfg::OUT_HALVES;
                if (half0 % 2 == 0 && has_second) {
                    constexpr uint32_t SKIPPED = LOWER_ROWS ? TILE_BYTES / 2 : 0;
                    noc_async_read_one_packet(
                        res.get_noc_addr(row_page + res_half / 2, SKIPPED), dst, TILE_BYTES - SKIPPED);
                    continue;
                }
                read_half_tile<LOWER_ROWS>(res, row_page + res_half / 2, res_half % 2, dst, 0);
                if (has_second) {
                    read_half_tile<LOWER_ROWS>(res, row_page + (res_half + 1) / 2, (res_half + 1) % 2, dst, 1);
                } else {
                    zero_half_tile(dst, 1);
                }
            }
        };
        for (uint32_t r = 0; r < nt; ++r) {
            const uint32_t row_page = (g.t0 + r0 + r) * res_wt;
            if constexpr (Cfg::HALF_ROWS) {
                if (r == 0 && from_lower_half) {
                    read_row.template operator()<true>(row_page);
                    continue;
                }
            }
            read_row.template operator()<false>(row_page);
        }
        noc_async_read_barrier();
        push_tiles(CB_RESIDUAL, TILES);
    }
};

void kernel_main() {
    Reader reader;
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) { reader.run<Part>(STEP); });
    });
}
