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
        if (step == 0) {
            constexpr bool RELEASES = NUM_STEPS > 1 && NUM_CORES > 1;
            const bool first_core = RELEASES && get_arg_val<uint32_t>(ARG_IS_FIRST_CORE) != 0;
            if (first_core) {
                // The first message of wait_for_step(): no step is over yet.
                const uint32_t released = get_semaphore(SEM_STEP);
                const uint64_t all = get_noc_multicast_addr(
                    get_arg_val<uint32_t>(ARG_ALL_X0),
                    get_arg_val<uint32_t>(ARG_ALL_Y0),
                    get_arg_val<uint32_t>(ARG_ALL_X1),
                    get_arg_val<uint32_t>(ARG_ALL_Y1),
                    released);
                noc_semaphore_set_multicast(released, all, NUM_CORES - 1);
            }
            if constexpr (ZERO_TILES > 0) {
                make_own_zeros(region.zeros());
            }
            if (first_core) {
                // The next one may not set out before it has arrived: two multicasts can block each other's path.
                noc_async_write_barrier();
            }
        }
    }

private:
    template <typename Cfg>
    __attribute__((noinline)) void run_step(uint32_t step, uint32_t src_wt, uint32_t res_wt) {
        constexpr uint32_t Ct = Cfg::Ct;
        const FlatGeometry g = flat_geometry(step);
        if (g.nt == 0) {
            sit_out(step);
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
        constexpr bool INPUT_FIRST = !Cfg::HAS_RESIDUAL && !(Cfg::KERNEL == 3 && Cfg::STRIDE == 1);
        if (!INPUT_FIRST || rows == 0) {
            wait_for_step(step);
        }
        const auto wait = [&](uint32_t r) __attribute__((always_inline)) {
            if (INPUT_FIRST && r == 0) {
                wait_for_step(step);
            }
        };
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
                read_input_rows<Cfg>(in, rows, src, [&]() __attribute__((always_inline)) { wait(0); });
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
                read_input_rows<Cfg>(
                    in, batch, src + cb_row * Ct * TILE_BYTES, [&]() __attribute__((always_inline)) { wait(r); });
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
        if constexpr (Cfg::STRIDE == 1) {
            const FlatSpan span = flat_span<Cfg>(g);
            const FacesToRead faces = faces_to_read<Cfg>(step, src_wt, g, f, 0, share);
            begin_read_planes();
            read_planes<Cfg>(faces, step);
            zero(f + Cfg::IMG_BYTES, FACE_BYTES);
            clear_border<Cfg>(span, f);
            noc_async_read_barrier();
        } else {
            using S = Split<Cfg>;
            const PairSpan span = pair_span<Cfg>(g, f);
            const uint32_t behind_images = region.at<Cfg, CB_ACT>() + S::ZEROS;
            wait_for_step(step);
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
            if constexpr (RESIDUAL_CHUNKS<Cfg>) {
                output_written = *get_cb_tiles_acked_ptr(CB_OUT);  // the first output waits for this chunk
            }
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

    // `rows` rows of `halves` tile halves, beginning with the second half of `page`, into the tiles at `dst`.
    // from_lower_half: of the first row only the lower halves of the tiles, into the upper ones.
    template <bool HALF_ROWS>
    static __attribute__((noinline)) void read_shifted_residual(
        uint32_t address,
        uint32_t page,
        uint32_t res_wt,
        uint32_t rows,
        uint32_t halves,
        uint32_t dst,
        uint32_t row_bytes,
        bool from_lower_half) {
        noc_async_read_one_packet_set_state(0, FACE_BYTES);
        const auto read = [](uint32_t source, uint32_t destination) __attribute__((always_inline)) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, source);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, destination);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        };
        noc_reads_num_issued[noc_index] += (2 * rows - (HALF_ROWS && from_lower_half)) * halves;
        for (; rows > 0; --rows, page += res_wt, dst += row_bytes) {
            uint32_t to = dst;
            for (uint32_t half = 1; half <= halves; ++half) {
                const TilePage at = find_page(address, page + half / 2);
                const uint32_t from = at.bank_address + *at.offset + half % 2 * FACE_BYTES;
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, *at.xy);
                if (HALF_ROWS && from_lower_half) {
                    read(from + 2 * FACE_BYTES, to);
                } else {
                    read(from, to);
                    read(from + 2 * FACE_BYTES, to + 2 * FACE_BYTES);
                }
                to += half % 2 != 0 ? FACE_BYTES : TILE_BYTES - FACE_BYTES;
            }
            from_lower_half = false;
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
        constexpr uint32_t ROW = KC * TILE_BYTES;
        const uint32_t begin = region.at<Cfg, Cfg::RESIDUAL_IN_OUTPUT ? CB_OUT : CB_RESIDUAL>(), end = begin + nt * ROW;
        const bool whole_tiles = half0 % 2 == 0;
        if (whole_tiles) {
            begin_read_tiles();
        }
        uint32_t row = r0, rows = nt;
        if constexpr (Cfg::RESIDUAL_IN_OUTPUT && Cfg::HOLDS_OUTPUT) {
            // In the order of the output: the first subblock may have the last rows.
            const SubblockRows<Cfg> first(g, nt);
            if (first.row > 0) {
                row = first.row;
                rows = first.rows;
            }
        }
        for (uint32_t dst = begin; dst < end; row = 0, rows = (end - dst) / ROW) {
            uint32_t page = (g.t0 + row) * res_wt + half0 / 2 + k0;
            const bool from_lower_half = Cfg::HALF_ROWS && row == 0 && g.from_lower_half();
            if (!whole_tiles) {
                const uint32_t halves = 2 * (k0 + KC) > Cfg::OUT_HALVES ? 2 * KC - 1 : 2 * KC;
                read_shifted_residual<Cfg::HALF_ROWS>(address, page, res_wt, rows, halves, dst, ROW, from_lower_half);
                dst += rows * ROW;
                continue;
            }
            if (from_lower_half) {
                read_lower_halves(find_page(address, page), KC, dst);
                page += res_wt;
                dst += ROW;
                --rows;
            }
            if (!Cfg::HALF_ROWS || rows > 0) {
                read_tiles(address, page, res_wt, rows, KC, dst);
                dst += rows * ROW;
            }
        }
        // Of the last tile column there may be only the first half in the output: zeros in the second one.
        if (2 * (k0 + KC) > Cfg::OUT_HALVES) {
            if (whole_tiles) {
                noc_async_read_barrier();
            }
            const uint32_t first = begin + ROW - 3 * FACE_BYTES;
            zero_chunks(first, end, ROW, FACE_BYTES);
            zero_chunks(first + 2 * FACE_BYTES, end, ROW, FACE_BYTES);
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
    noc_async_write_barrier();  // of wait_for_step()
}
