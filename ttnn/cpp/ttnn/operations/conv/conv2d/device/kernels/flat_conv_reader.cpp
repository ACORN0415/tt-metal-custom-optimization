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

    Reader() {
        find_no_reads();
        noc_async_read_set_trid(0);  // read_id; the kernel before may have left another one
    }

    // The weights of `step` that this core sends to others, if any, are the next ones to request.
    __attribute__((noinline)) void plan_weights(uint32_t step) {
        if (const uint32_t word = step_arg(step, ARG_WEIGHTS_TO_REQUEST); word != 0) {
            units = WeightUnits(step, word);
            weights = {.page = step_arg(step, ARG_K0), .l1 = region.weights(step), .rows = units.rows_of_next()};
        }
    }
    // Before anything that waits for the writer to write output: that may be waiting for these, and for all cores to
    // start the step.
    __attribute__((noinline)) void request_weights() {
        if (units.units > 0) {
            begin_read_tiles();
            do {
                request_some_weights(ALL_ROWS);
            } while (units.units > 0);
            set_id(0);
        }
        if (NUM_STEPS > 1 && step_to_start != 0) {
            start_step(step_to_start, true);
        }
    }

    template <typename Part>
    FORCE_INLINE void run(uint32_t step) {
        run_step<typename Part::Cfg>(step, Part::SRC, Part::RESIDUAL);
        request_weights();
        if constexpr (ZERO_TILES > 0) {
            if (step == 0) {
                make_own_zeros(region.zeros());
            }
        }
    }

private:
    WeightUnits units;
    struct {
        uint32_t page, l1;
        uint32_t rows;  // of the unit
    } weights;
    uint32_t weights_on_their_way = 0;  // the ids: bits

    // The transaction id of the reads that follow.  0: they are none of weights, nor of batches of input rows.
    uint32_t read_id = 0;
    FORCE_INLINE void set_id(uint32_t id) {
        if (id != read_id) {
            read_id = id;
            noc_async_read_set_trid(id);
        }
    }

    static constexpr uint32_t ALL_ROWS = 0xffffffff;
    // After begin_read_tiles(), which it leaves in force: of the next unit, the bias or up to `most` rows.
    __attribute__((noinline)) void request_some_weights(uint32_t most) {
        const uint32_t id = units.id(), kc = units.kc;
        volatile tt_l1_ptr uint32_t* const requested =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REQUESTED));
        if (weights_on_their_way == 0) {
            noc_semaphore_wait_min(requested, 1);
        }
        weights_on_their_way |= 1u << id;
        set_id(id);
        if (units.rows == 0) {
            read_weights(step_arg(units.step, ARG_BIAS_ADDR), step_arg(units.step, ARG_K0), 0, 1, kc, weights.l1);
        } else {
            const uint32_t rows = weights.rows < most ? weights.rows : most;
            const uint32_t pitch = step_arg(units.step, ARG_WEIGHTS_PITCH);
            read_weights(step_arg(units.step, ARG_WEIGHTS_ADDR), weights.page, pitch, rows, kc, weights.l1);
            weights.page += rows * pitch;
            weights.l1 += rows * kc * TILE_BYTES;
            weights.rows -= rows;
        }
        if (units.rows == 0 || weights.rows == 0) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {  // the last request counts
            }
            *requested = units.requested();
            units.next();
            weights.rows = units.rows_of_next();
        }
    }
    // The same, so few that what has arrived in the meantime does not wait long; if there are any.
    FORCE_INLINE void request_few_weights() {
        if (units.units > 0 || (NUM_STEPS > 1 && step_to_start != 0)) {
            start_or_request();
        }
    }
    __attribute__((noinline)) void start_or_request() {
        if (NUM_STEPS > 1 && step_to_start != 0) {
            start_step(step_to_start, false);
        }
        if (units.units > 0) {
            request_some_weights(units.kc < 4 ? 4 / units.kc : 1);
        }
    }
    // Waits for all reads but those of weights, and requests some of these in the meantime.
    __attribute__((noinline)) void read_barrier() {
        if (units.units > 0) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            begin_read_tiles();
        }
        while (true) {
            // In this order: what arrives in between counts as something to wait for.
            const uint32_t reads =
                noc_reads_num_issued[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
            uint32_t of_weights = 0;
            for (uint32_t id = WeightUnits::FIRST_ID; reads > 0 && weights_on_their_way >> id != 0; ++id) {
                if ((weights_on_their_way >> id & 1) != 0) {
                    const uint32_t n = reads_on_their_way(id);
                    of_weights += n;
                    if (n == 0 && !(units.units > 0 && units.id() == id)) {
                        weights_on_their_way &= ~(1u << id);
                    }
                }
            }
            if (reads == of_weights) {
                break;
            }
            request_few_weights();
        }
        set_id(0);
        invalidate_l1_cache();
    }

    template <typename Cfg>
    __attribute__((noinline)) void run_step(uint32_t step, FlatTensor input, FlatTensor residual) {
        const uint32_t Ct = Cfg::Ct;
        const FlatGeometry g = flat_geometry(step);
        if (g.nt == 0) {
            wait_for_step(step);
            return;
        }
        if constexpr (Cfg::IN_PLANES) {
            run_planes<Cfg>(step, input, residual, g);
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
        InputRows in = input_rows(step, input, 0);
        begin_read_tiles();
        const bool input_first = !(Cfg::KERNEL == 3 && Cfg::STRIDE == 1) && !Cfg::HAS_RESIDUAL;
        if (!input_first || rows == 0) {
            wait_for_step(step);
        }
        const auto wait = [&](uint32_t r) __attribute__((always_inline)) {
            if (input_first && r == 0) {
                wait_for_step(step);
            }
        };
        if constexpr (RESIDUAL_CHUNKS<Cfg>) {
            output_written = *get_cb_tiles_acked_ptr(CB_OUT);
        }
        if (has_border) {
            clear_border<Cfg>(span, region.at<Cfg, CB_F>());  // the barriers below cover it
            begin_read_tiles();
        }
        if (Cfg::KERNEL == 1 && Cfg::HAS_RESIDUAL) {
            // First: the compute kernel wants it before it frees any activation.
            read_residual<Cfg>(step, residual, g, 0);
            begin_read_tiles();
        }

        // This kernel's share of the input, a few rows at a time, never across the end of the CB, each of these batches
        // with its own transaction id: the compute kernel gets the first ones while the others are on their way.
        constexpr uint32_t FIRST_ID = WeightUnits::END_ID, BATCHES = END_OF_IDS - FIRST_ID, READ_ROWS = 4;
        const uint32_t src_cb_rows = Cfg::HOLDS_INPUT ? 0 : Cfg::template CB_TILES<CB_SRC> / Ct;
        constexpr uint32_t MOST_READS = 255;  // that the NoC counts for an id
        const uint32_t most = READ_ROWS * Ct <= MOST_READS ? READ_ROWS : Ct <= MOST_READS ? MOST_READS / Ct : 1;
        struct {
            uint32_t rows, l1;
        } batches[BATCHES];
        uint32_t first = 0, on_their_way = 0;  // batches
        const auto next_of = [](uint32_t i) __attribute__((always_inline)) { return i + 1 == BATCHES ? 0 : i + 1; };
        for (uint32_t r = 0, cb_row = 0, arrived = 0, last = 0; arrived < rows;) {
            if (Ct > MOST_READS && on_their_way > 0) {
                read_barrier();
                begin_read_tiles();
            }
            if (on_their_way > 0 && reads_on_their_way(FIRST_ID + first) == 0) {
                const auto& batch = batches[first];
                if constexpr (Cfg::SKIP_FIRST_HALF || Cfg::SKIP_LAST_HALF) {
                    set_id(FIRST_ID + first);
                    clear_other_channels<Cfg>(batch.rows, batch.l1);
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    begin_read_tiles();
                    while (reads_on_their_way(FIRST_ID + first) != 0) {
                    }
                }
                push_tiles(CB_SRC, batch.rows * Ct);
                arrived += batch.rows;
                first = next_of(first);
                --on_their_way;
                continue;
            }
            uint32_t batch = 0;  // rows to request now
            if (r < rows && on_their_way < BATCHES) {
                batch = rows - r < most ? rows - r : most;
                if constexpr (!Cfg::HOLDS_INPUT) {
                    batch = src_cb_rows - cb_row < batch ? src_cb_rows - cb_row : batch;
                    if (!cb_pages_reservable_at_back(CB_SRC, (r - arrived + batch) * Ct)) {
                        batch = 0;
                    }
                }
                if constexpr (Cfg::KERNEL == 1 && RESIDUAL_CHUNKS<Cfg>) {
                    // CB_SRC holds a chunk.  All of the last one has to leave first.
                    if (Cfg::HAS_RESIDUAL && r > 0 && cb_row == 0 && batch > 0) {
                        if (arrived == r) {
                            request_weights();
                            set_id(0);
                            read_residual<Cfg>(step, residual, g, r);
                            begin_read_tiles();
                        } else {
                            batch = 0;
                        }
                    }
                }
            }
            if (batch == 0) {
                // Also if there is no room: the writer may be waiting for them before it makes some.  But if it is the
                // step before that takes it, that may still need what is where the weights go.
                wait(r);
                request_few_weights();
                continue;
            }
            set_id(FIRST_ID + last);
            if (r > 0) {
                in = input_rows(step, input, r);
            }
            batches[last] = {batch, src + cb_row * Ct * TILE_BYTES};
            read_input_rows<Cfg>(in, batch, batches[last].l1, [&]() __attribute__((always_inline)) { wait(r); });
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {  // the last request counts
            }
            r += batch;
            cb_row = !Cfg::HOLDS_INPUT && cb_row + batch == src_cb_rows ? 0 : cb_row + batch;
            last = next_of(last);
            ++on_their_way;
        }
        if (rows < g.nv) {
            // The writer put the other rows right behind (the CB holds all of them then).
            volatile tt_l1_ptr uint32_t* const steps_read =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INPUT));
            while (*steps_read < step + 1) {
                request_few_weights();
                invalidate_l1_cache();
            }
            push_tiles(CB_SRC, (g.nv - rows) * Ct);
        }
        set_id(0);

        if constexpr (Cfg::KERNEL == FLAT_UPSAMPLE) {
            request_weights();
            upsample_pixels<Cfg>(
                g, 0, step_arg(step, ARG_READER_FACES) * 16, region.at<Cfg, CB_F>(), region.at<Cfg, CB_ACT>());
            push_tiles(CB_READY_READER, 1);
        }
        if constexpr (Cfg::KERNEL == 3) {
            if (Cfg::HAS_RESIDUAL) {
                read_residual<Cfg>(step, residual, g, 0);
            }
            const uint32_t f = region.at<Cfg, CB_F>();
            if constexpr (Cfg::STRIDE == 1) {
                make_image_stride1<Cfg, false>(g, step, f, f + Cfg::IMG_BYTES);
            } else {
                make_images_stride2<Cfg, 0>(g, f, f + Cfg::F_BYTES, f + Cfg::F_BYTES + Cfg::IMG_BYTES);
            }
            push_tiles(CB_READY_READER, 1);
            if (Cfg::HAS_RESIDUAL) {
                read_other_residual_chunks<Cfg>(step, residual, g);
            }
        }
    }

    // A 3x3 step whose activations are multiplied from planes of F.
    template <typename Cfg>
    FORCE_INLINE void run_planes(uint32_t step, FlatTensor input, FlatTensor residual, const FlatGeometry& g) {
        const uint32_t f = region.at<Cfg, CB_F>(), share = step_arg(step, ARG_READER_ROWS);
        if constexpr (Cfg::STRIDE == 1) {
            const FlatSpan span = flat_span<Cfg>(g);
            const FacesToRead faces = faces_to_read<Cfg>(step, input, g, f, 0, share);
            begin_read_planes();
            read_planes<Cfg>(faces, step);
            zero(f + Cfg::IMG_BYTES, FACE_BYTES);
            clear_border<Cfg>(span, f);
            read_barrier();
        } else {
            using S = Split<Cfg>;
            const PairSpan span = pair_span<Cfg>(g, f);
            const uint32_t behind_images = region.at<Cfg, CB_ACT>() + S::ZEROS;
            wait_for_step(step);
            read_pairs<Cfg>(step, input, span, 0, share);
            if (span.odd < 0) {
                const uint32_t above = span.f_odd + span.odd * Cfg::PIXEL_BYTES;
                zero_every(above, f + Cfg::PLANES * S::F_PLANE_BYTES, S::F_PLANE_BYTES, -span.odd * Cfg::PIXEL_BYTES);
            }
            zero(behind_images, 2 * FACE_BYTES);
            read_barrier();
            write_matrix(region.at<Cfg, CB_ACT>() + S::MATRIX);
        }
        push_tiles(CB_READY_READER, 1);
        if (Cfg::HAS_RESIDUAL) {
            if constexpr (RESIDUAL_CHUNKS<Cfg>) {
                output_written = *get_cb_tiles_acked_ptr(CB_OUT);  // the first output waits for this chunk
            }
            read_residual<Cfg>(step, residual, g, 0);
            read_other_residual_chunks<Cfg>(step, residual, g);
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
    FORCE_INLINE void read_other_residual_chunks(uint32_t step, FlatTensor residual, const FlatGeometry& g) {
        if constexpr (RESIDUAL_CHUNKS<Cfg>) {
            request_weights();
            for (uint32_t r = Cfg::CHUNK_ROWS; r < g.nt; r += Cfg::CHUNK_ROWS) {
                read_residual<Cfg>(step, residual, g, r);
            }
        }
    }

    // `rows` rows of `halves` tile halves, beginning with the second half of the tile at (row, column), into the tiles
    // at `dst`.  from_lower_half: of the first row only the lower halves of the tiles, into the upper ones.
    template <bool HALF_ROWS>
    static __attribute__((noinline)) void read_shifted_residual(
        const TensorAt& residual,
        uint32_t row,
        uint32_t column,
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
        for (; rows > 0; --rows, ++row, dst += row_bytes) {
            uint32_t to = dst;
            TilePage<TENSORS_IN> at = find_page(residual, row, column);
            for (uint32_t half = 1; half <= halves; ++half) {
                if (half % 2 == 0) {
                    at.next();
                }
                const uint32_t from = at.bank_address + half % 2 * FACE_BYTES;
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
    FORCE_INLINE void read_residual(uint32_t step, FlatTensor residual, const FlatGeometry& g, uint32_t r0) {
        const uint32_t KC = Cfg::KC;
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
        const TensorAt from = tensor_at(step, ARG_RES_ADDR, residual);
        const uint32_t half0 = step_arg(step, ARG_RES_HALF0), k0 = step_arg(step, ARG_K0);
        const uint32_t ROW = KC * TILE_BYTES;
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
            uint32_t from_row = g.t0 + row;
            const uint32_t column = half0 / 2 + k0;
            const bool from_lower_half = Cfg::HALF_ROWS && row == 0 && g.from_lower_half();
            if (!whole_tiles) {
                const uint32_t halves = 2 * (k0 + KC) > Cfg::OUT_HALVES ? 2 * KC - 1 : 2 * KC;
                read_shifted_residual<Cfg::HALF_ROWS>(from, from_row, column, rows, halves, dst, ROW, from_lower_half);
                dst += rows * ROW;
                continue;
            }
            if (from_lower_half) {
                read_lower_halves(find_page(from, from_row, column), KC, dst);
                ++from_row;
                dst += ROW;
                --rows;
            }
            if (!Cfg::HALF_ROWS || rows > 0) {
                read_tiles(from, find_page(from, from_row, column), from_row, column, rows, KC, dst, NO_WAIT);
                dst += rows * ROW;
            }
        }
        // Of the last tile column there may be only the first half in the output: zeros in the second one.
        if (2 * (k0 + KC) > Cfg::OUT_HALVES) {
            if (whole_tiles) {
                read_barrier();
            }
            const uint32_t first = begin + ROW - 3 * FACE_BYTES;
            zero_chunks(first, end, ROW, FACE_BYTES);
            zero_chunks(first + 2 * FACE_BYTES, end, ROW, FACE_BYTES);
        }
        read_barrier();
        push_tiles(CB_RESIDUAL, Cfg::template CB_TILES<CB_RESIDUAL>);
    }
};

void kernel_main() {
    Reader reader;
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        if constexpr (weights_are_late<STEP>()) {
            wait_for_step(STEP);
            reader.plan_weights(STEP);
            reader.request_weights();
        }
        if constexpr (weights_are_ahead<STEP + 1>()) {
            reader.plan_weights(STEP + 1);
        }
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) { reader.run<Part>(STEP); });
        reader.request_weights();  // if it has no part in the step
    });
    noc_async_write_barrier();  // of wait_for_step()
    noc_async_read_barrier();   // weights: only the writer has waited for them
}
