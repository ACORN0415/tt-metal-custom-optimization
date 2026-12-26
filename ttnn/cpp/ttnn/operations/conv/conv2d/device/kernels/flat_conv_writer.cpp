// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory writer: weights and bias (read by a few cores of the group, a slice each, and multicast; a
// step ahead), a share of the input tile rows (Config::IN_PLANES: of their faces), the images of flat_conv_common.hpp
// that belong to this kernel (stride 1: column -1; stride 2: the odd rows), and the output tiles as the compute kernel
// produces them.
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

struct Writer {
    const FlatRegion region;
    // Of the step that comes next.
    struct {
        FlatGeometry geometry;
        uint32_t reader_rows;
        union {  // the share of the input
            InputRows rows;
            FacesToRead faces;  // Config::IN_PLANES, stride 1
            PairSpan pairs;     // and stride 2
        };
    } next;
    uint32_t told = 0;  // ARG_FINISHED of the last message

    // All of a step that can be done before it may start.  There is time for it in the step before, while the compute
    // kernel multiplies, but not once that one is over.  Nothing may be read between this and begin().
    template <typename Cfg>
    __attribute__((noinline)) void prepare(uint32_t step, uint32_t src_wt) {
        const FlatGeometry g = flat_geometry(step);
        const uint32_t reader_rows = step_arg(step, ARG_READER_ROWS);
        next.geometry = g;
        next.reader_rows = reader_rows;
        if constexpr (!Cfg::IN_PLANES) {
            next.rows = input_rows(step, src_wt, reader_rows);
            begin_read_tiles();
        } else if constexpr (Cfg::STRIDE == 2) {
            next.pairs = pair_span<Cfg>(g, region.at<Cfg, CB_F>());
        } else {
            next.faces = faces_to_read<Cfg>(step, src_wt, g, region.at<Cfg, CB_F>(), reader_rows, g.nv - reader_rows);
            begin_read_planes();
        }
    }

    // Up to where the compute kernel has what it needs.  arrived: that the weights are there needs no check.
    template <typename Cfg>
    __attribute__((noinline)) void begin(uint32_t step, uint32_t src_wt, bool arrived) {
        const FlatGeometry& g = next.geometry;
        const uint32_t reader_rows = next.reader_rows;
        const auto wait = [step]() __attribute__((always_inline)) { wait_for_step(step); };
        if (g.nt == 0) {
            sit_out(step);
            return;
        }
        if constexpr (Cfg::KERNEL != FLAT_UPSAMPLE) {
            push_weights<Cfg>(step, arrived);
        }
        if constexpr (Cfg::IN_PLANES) {
            if constexpr (Cfg::STRIDE == 2) {
                wait();
                read_pairs<Cfg>(step, src_wt, next.pairs, reader_rows, ALL_PIXELS);
            } else {
                read_planes<Cfg>(next.faces, step);
            }
            noc_async_read_barrier();
            push_tiles(CB_READY_WRITER, 1);
            return;
        }
        if (reader_rows < g.nv) {
            read_input_rows<Cfg>(
                next.rows, g.nv - reader_rows, region.at<Cfg, CB_SRC>() + reader_rows * Cfg::Ct * TILE_BYTES, wait);
            noc_async_read_barrier();
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INPUT)) = step + 1;
        } else {
            wait();
        }
        if constexpr (Cfg::KERNEL == FLAT_UPSAMPLE) {
            upsample_pixels<Cfg>(g, g.nt * 16, g.nt * 32, region.at<Cfg, CB_F>(), region.at<Cfg, CB_ACT>());
            push_tiles(CB_READY_WRITER, 1);
        }
        if constexpr (Cfg::KERNEL == 3) {
            const uint32_t f = region.at<Cfg, CB_F>();
            if constexpr (Cfg::STRIDE == 1) {
                make_image_stride1<Cfg, true>(g, step, f, f + 2 * Cfg::IMG_BYTES);
            } else {
                make_images_stride2<Cfg, 1>(
                    g, f, f + Cfg::F_BYTES + 2 * Cfg::IMG_BYTES, f + Cfg::F_BYTES + 3 * Cfg::IMG_BYTES);
            }
            push_tiles(CB_READY_WRITER, 1);
        }
    }

    // Weights and bias: this core's slice from DRAM to all cores of its channel group.  Sent during the step before,
    // whose own weights are in the other area; that of `step` was last used two steps ago, or even before, which all
    // cores of the group have finished: the same barrier has let them start the step before.  Or, where it has not
    // (FlatStart::ALL_THEN_WEIGHTS), after that of `step`.  (Step 0: the program has only just started.)
    struct WeightShape {
        uint32_t rows, kt, kc, slices;  // WEIGHT_ROWS, KT, KC, SLICES
        bool bias;
    };
    template <typename Cfg>
    FORCE_INLINE void send_weights(uint32_t step) {
        send_weights(step, WeightShape{Cfg::WEIGHT_ROWS, Cfg::KT, Cfg::KC, Cfg::SLICES, Cfg::HAS_BIAS});
    }
    __attribute__((noinline)) void send_weights(uint32_t step, const WeightShape& shape) {
        const uint32_t KC = shape.kc, SLICES = shape.slices;
        const uint32_t slice = step_arg(step, ARG_SLICE);
        if (slice >= SLICES) {
            return;
        }
        const uint32_t k0 = step_arg(step, ARG_K0), others = step_arg(step, ARG_OTHERS);
        const uint32_t weights = region.weights(step), bias = weights + shape.rows * KC * TILE_BYTES;
        const uint32_t r0 = shape.rows * slice / SLICES, r1 = shape.rows * (slice + 1) / SLICES;
        const uint32_t start = weights + r0 * KC * TILE_BYTES;
        const uint32_t bytes = (r1 - r0) * KC * TILE_BYTES;
        begin_read_tiles();
        if (r0 < r1) {
            read_tiles(step_arg(step, ARG_WEIGHTS_ADDR), r0 * shape.kt + k0, shape.kt, r1 - r0, KC, start);
        }
        const bool with_bias = shape.bias && slice == 0;
        if (with_bias) {
            read_tiles(step_arg(step, ARG_BIAS_ADDR), k0, 0, 1, KC, bias);
        }
        noc_async_read_barrier();
        const uint32_t arrived = weight_semaphore(step, slice / 4) + slice % 4;
        store_before_sending<uint8_t>(arrived, step + 1);
        if (others > 0) {
            const uint64_t group = get_noc_multicast_addr(
                step_arg(step, ARG_X0), step_arg(step, ARG_Y0), step_arg(step, ARG_X1), step_arg(step, ARG_Y1), 0);
            noc_async_write_multicast(start, group | start, bytes, others);
            if (with_bias) {
                noc_async_write_multicast(bias, group | bias, KC * TILE_BYTES, others);
            }
            noc_async_writes_flushed();  // the data must leave before the flag
            noc_async_write_multicast_one_packet(arrived, group | arrived, 1, others);
        }
    }

    template <typename Cfg>
    __attribute__((noinline)) void end(uint32_t step, uint32_t dst_wt) {
        const FlatGeometry g = flat_geometry(step);
        const uint32_t finished = step_arg(step, ARG_FINISHED);
        if (finished != 0 && finished != told) {
            tell(finished);
        }
        if (g.nt > 0) {
            write_output<Cfg>(step, dst_wt, g);
        }
        // Output tiles and the next step's weights have landed.
        noc_async_write_barrier();
        if (finished != 0) {
            send_again<write_at_cmd_buf>();
            noc_nonposted_atomics_acked[noc_index] += 1;
        }
    }

private:
    // Prepares the messages to the core that waits for this one to finish a step: ARG_FINISHED is its x, its y, whether
    // the barrier is that of a part, and a 1, a byte each.
    __attribute__((noinline)) void tell(uint32_t finished) {
        told = finished;
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        const uint64_t to = get_noc_addr(
            finished & 0xff,
            finished >> 8 & 0xff,
            get_semaphore((finished >> 16 & 0xff) != 0 ? SEM_PART_FINISHED : SEM_FINISHED));
        // As noc_fast_atomic_increment() would for noc_semaphore_inc().
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_LO, static_cast<uint32_t>(to));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_TARG_ADDR_COORDINATE,
            static_cast<uint32_t>(to >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_CTRL,
            NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED | NOC_CMD_AT);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_AT_LEN_BE,
            NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32((to >> 2) & 0x3) | NOC_AT_IND_32_SRC(0));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_AT_DATA, 1);
    }

    // Not a signal to start: the compute kernel waits for the input, too.  That is read when all cores have finished
    // the step before, and whoever sent the weights has waited until they were there before it was done with that one.
    // Unless they are sent during the step.
    template <typename Cfg>
    FORCE_INLINE void push_weights(uint32_t step, bool arrived) {
        for (uint32_t s = 0; !arrived && s < Cfg::SLICES; s += 4) {
            const uint32_t slices = 0x01010101u >> (Cfg::SLICES - s < 4 ? 8 * (4 - (Cfg::SLICES - s)) : 0);
            volatile tt_l1_ptr uint32_t* last_steps =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weight_semaphore(step, s / 4));
            do {
                invalidate_l1_cache();
            } while ((*last_steps & slices * 0xff) != slices * (step + 1));
        }
        push_tiles(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
        if constexpr (Cfg::HAS_BIAS) {
            push_tiles(CB_BIAS, Cfg::KC);
        }
    }

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, uint32_t dst_wt, const FlatGeometry& g) {
        const uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const uint32_t out = step_arg(step, ARG_OUT_ADDR);
        noc_async_write_one_packet_set_state(0, TILE_BYTES);
        const uint32_t first_page = g.t0 * dst_wt + step_arg(step, ARG_OUT_C0) + step_arg(step, ARG_K0);
        const uint32_t cb_start = region.at<Cfg, CB_OUT>();
        if constexpr (Cfg::HOLDS_OUTPUT) {
            // No tile has to make room for another one.
            volatile tt_reg_ptr uint32_t* const received = get_cb_tiles_received_ptr(CB_OUT);
            volatile tt_reg_ptr uint32_t* const acked = get_cb_tiles_acked_ptr(CB_OUT);
            const uint32_t before = *acked;
            uint32_t src = cb_start, c = 0;
            for (SubblockRows<Cfg> rows(g, g.nt); rows.left > 0;) {
                const uint32_t r = rows.row, h = rows.rows, page = first_page + r * dst_wt + c, tiles = src;
                src += h * SUBBLOCK_W * TILE_BYTES;
                write_subblock<Cfg>(out, page, dst_wt, g, r, h, tiles, [&]() __attribute__((always_inline)) {
                    // Also of the next one everything is known before this one is there.
                    c += SUBBLOCK_W;
                    if (c >= KC) {
                        c = 0;
                        rows.next();
                    }
                    const uint16_t ready = before + (src - cb_start) / TILE_BYTES;
                    while (static_cast<int16_t>(static_cast<uint16_t>(*received) - ready) < 0) {
                    }
                });
            }
            // The compute kernel packs none before the next step, i.e. after the write barrier.
            *acked = before + g.nt * KC;
            return;
        }
        const uint32_t cb_end = cb_start + Cfg::template CB_TILES<CB_OUT> * TILE_BYTES;
        uint32_t src = cb_start;
        for (uint32_t chunk = 0; chunk < g.nt; chunk += Cfg::CHUNK_ROWS) {
            const uint32_t chunk_end = chunk + Cfg::CHUNK_ROWS < g.nt ? chunk + Cfg::CHUNK_ROWS : g.nt;
            for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
                const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    write_subblock<Cfg>(
                        out, first_page + r * dst_wt + c, dst_wt, g, r, h, src, [&]() __attribute__((always_inline)) {
                            cb_wait_front(CB_OUT, h * SUBBLOCK_W);
                        });
                    src += h * SUBBLOCK_W * TILE_BYTES;
                    noc_async_writes_flushed();
                    pop_tiles(CB_OUT, h * SUBBLOCK_W);
                    if (src == cb_end) {
                        src = cb_start;
                    }
                }
            }
        }
    }

    // Rows [r, r + h) of the core's output, SUBBLOCK_W tiles from `page` on, which are at `src` after wait(): by then
    // everything about the transfers is known, and the first one only has to be started.
    template <typename Cfg, typename Wait>
    FORCE_INLINE void write_subblock(
        uint32_t out,
        uint32_t page,
        uint32_t dst_wt,
        const FlatGeometry& g,
        uint32_t r,
        uint32_t h,
        uint32_t src,
        Wait wait) {
        struct {
            uint32_t coordinate, dram, l1, bytes;
        } writes[MOST_SUBBLOCK_TILES], *end = writes;
        // Behind the last pixel of the tensor the tile is whole: nobody else writes the padding.
        const bool to_upper_half = Cfg::HALF_ROWS && g.to_upper_half() && 16 * g.end < Cfg::OUT_PIXELS;
        const uint32_t first = src, subblock_w = Cfg::SUBBLOCK_W;
        for (const uint32_t rows_end = r + h; r < rows_end; ++r, page += dst_wt) {
            TilePage at = find_page(out, page);
            uint32_t bytes = TILE_BYTES;
            if (Cfg::HALF_ROWS && r == 0 && g.from_lower_half()) {
                bytes = TILE_BYTES / 2;
                at.bank_address += TILE_BYTES / 2;
            } else if (to_upper_half && r + 1 == g.nt) {
                bytes = TILE_BYTES / 2;
            }
            for (uint32_t c = subblock_w; c > 0; --c, src += TILE_BYTES) {
                *end++ = {*at.xy, at.bank_address + *at.offset, src, bytes};
                at.next();
            }
        }
        const uint32_t n = (src - first) / TILE_BYTES;
        noc_nonposted_writes_num_issued[noc_index] += n;
        noc_nonposted_writes_acked[noc_index] += n;
        for (auto* write = writes; write != end; ++write) {
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(
                noc_index, get_noc_addr_helper(write->coordinate, write->dram), write->l1, write->bytes);
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, write->coordinate);
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, write->dram);
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, write->l1);
            if constexpr (Cfg::HALF_ROWS) {
                NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_AT_LEN_BE, write->bytes);
            }
            if (write == writes) {
                wait();
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        }
    }
};

void kernel_main() {
    Writer writer;
    const auto send_weights_and_prepare = [&]<uint32_t STEP>() __attribute__((always_inline)) {
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) {
            writer.send_weights<typename Part::Cfg>(STEP);
            writer.prepare<typename Part::Cfg>(STEP, Part::SRC_WT);
        });
    };
    send_weights_and_prepare.operator()<0>();
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        constexpr bool SENDS_LATE = start_of<STEP>() == FlatStart::ALL_THEN_WEIGHTS;
        if constexpr (SENDS_LATE) {
            wait_for_step(STEP);
            send_weights_and_prepare.template operator()<STEP>();
        }
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) {
            writer.begin<typename Part::Cfg>(STEP, Part::SRC_WT, STEP > 0 && !SENDS_LATE);
        });
        if constexpr (STEP + 1 < NUM_STEPS && start_of<STEP + 1>() != FlatStart::ALL_THEN_WEIGHTS) {
            send_weights_and_prepare.template operator()<STEP + 1>();
        }
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.end<typename Part::Cfg>(STEP, Part::DST_WT); });
    });
    noc_async_atomic_barrier();
}
