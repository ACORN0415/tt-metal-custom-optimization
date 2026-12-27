// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory writer: weights and bias (read by one core of the group, and multicast; a step ahead), a
// share of the input tile rows (Config::IN_PLANES: of their faces), the images of flat_conv_common.hpp that belong to
// this kernel (stride 1: column -1; stride 2: the odd rows), and the output tiles as the compute kernel produces them.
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
    __attribute__((noinline)) void prepare(uint32_t step, FlatTensor input) {
        const FlatGeometry g = flat_geometry(step);
        const uint32_t reader_rows = step_arg(step, ARG_READER_ROWS);
        next.geometry = g;
        next.reader_rows = reader_rows;
        if constexpr (!Cfg::IN_PLANES) {
            next.rows = input_rows(step, input, reader_rows);
            begin_read_tiles();
        } else if constexpr (Cfg::STRIDE == 2) {
            next.pairs = pair_span<Cfg>(g, region.at<Cfg, CB_F>());
        } else {
            next.faces = faces_to_read<Cfg>(step, input, g, region.at<Cfg, CB_F>(), reader_rows, g.nv - reader_rows);
            begin_read_planes();
        }
    }

    // Up to where the compute kernel has what it needs.  late: the weights have not been sent ahead.
    template <typename Cfg>
    __attribute__((noinline)) void begin(uint32_t step, FlatTensor input, bool late) {
        const FlatGeometry& g = next.geometry;
        const uint32_t reader_rows = next.reader_rows;
        const auto wait = [step]() __attribute__((always_inline)) { wait_for_step(step); };
        if (g.nt == 0) {
            send_weights(step);  // if they are late
            sit_out(step);
            return;
        }
        // Weights that have been sent ahead are no signal to start: the compute kernel waits for the input, too.  That
        // is read when all cores have finished the step before, and whoever sent the weights has waited until they were
        // there before it was done with that one.
        // Otherwise they are waited for as soon as the input has been requested.
        late = late && Cfg::KERNEL != FLAT_UPSAMPLE;
        if (!late) {
            push_weights<Cfg>();
        }
        const auto receive = [&]() __attribute__((always_inline)) {
            if (late) {
                receive_weights(step);
                push_weights<Cfg>();
            }
        };
        if constexpr (Cfg::IN_PLANES) {
            if constexpr (Cfg::STRIDE == 2) {
                wait();
                read_pairs<Cfg>(step, input, next.pairs, reader_rows, ALL_PIXELS);
            } else {
                read_planes<Cfg>(next.faces, step);
            }
            receive();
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
        receive();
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

    // Weights and bias: one core of every channel group reads them from DRAM, and sends them to the others.  That
    // happens during the step before, whose own weights are in the other area; that of `step` was last used two steps
    // ago, or even before, which all cores of the group have finished: the same barrier has let them start the step
    // before.  Or, where it has not (FlatStart::ALL_THEN_WEIGHTS), after that of `step`.  (Step 0: the program has only
    // just started.)
    //
    // A NoC of the chip can hang if a multicast comes to a router that another one is just passing through
    // (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE).  So
    // - the core that sends is the one where the group's rectangle starts, in the direction of the NoC: from there the
    //   packets do not leave the rectangle (from any other one they go all the way around the chip);
    // - all packets of a step are linked: one transaction;
    // - before a core sends, the multicasts of the step before have been acknowledged.  Those that were sent ahead were
    //   so before the barrier of that step.  For one that was not, its senders tell those of the next one (SEM_SENT).
    struct WeightShape {
        uint32_t rows, kt, kc;  // WEIGHT_ROWS, KT, KC
        bool bias;

        // The reads have transaction ids, FIRST_ID and up, to send what is there while the rest is on its way: one for
        // so many rows, and one for the bias.  (At most 255 tiles each, which the NoC can count: conv2d_flat_layout().)
        static constexpr uint32_t FIRST_ID = 1, MOST_IDS = 9, PACKET_TILES = NOC_MAX_BURST_SIZE / TILE_BYTES;
        uint32_t rows_per_id() const {
            const uint32_t least = (rows + MOST_IDS - 2) / (MOST_IDS - 1), packet = PACKET_TILES / kc;
            return least > packet ? least : packet;
        }
    };
    static uint32_t reads_outstanding(uint32_t id) {
        return NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id)) & 0xff;
    }
    // What that is if there are none: multicasts leave it at any number.
    uint8_t none_outstanding[WeightShape::MOST_IDS];

    WeightShape requested{};  // rows 0: none

    template <typename Cfg>
    FORCE_INLINE void request_weights(uint32_t step) {
        if constexpr (Cfg::KERNEL != FLAT_UPSAMPLE) {
            if ((step_arg(step, ARG_GROUP) & 256) != 0) {
                requested = {Cfg::WEIGHT_ROWS, Cfg::KT, Cfg::KC, Cfg::HAS_BIAS};
                request_weights(step);
            }
        }
    }
    // Sends them on.  Until the last packet has left, the NoC takes nothing else from this core.
    __attribute__((noinline)) void send_weights(uint32_t step) {
        const WeightShape shape = requested;
        if (shape.rows == 0) {
            return;
        }
        requested.rows = 0;
        const uint32_t group = step_arg(step, ARG_GROUP), others = group & 0xff,
                       cores = step_arg(step, ARG_GROUP_CORES);
        const uint64_t to = get_noc_multicast_addr(cores & 0xff, cores >> 8 & 0xff, cores >> 16 & 0xff, cores >> 24, 0);
        uint32_t l1 = region.weights(step), id = WeightShape::FIRST_ID;
        const auto send = [&](uint32_t tiles) __attribute__((always_inline)) {
            while (reads_outstanding(id) != none_outstanding[id - WeightShape::FIRST_ID]) {
            }
            ++id;
            while (tiles > 0) {
                const uint32_t packet = tiles < WeightShape::PACKET_TILES ? tiles : WeightShape::PACKET_TILES;
                if (others > 0) {
                    noc_async_write_multicast_one_packet(l1, to | l1, packet * TILE_BYTES, others, true);
                }
                l1 += packet * TILE_BYTES;
                tiles -= packet;
            }
        };
        noc_async_write_barrier();
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SENT)), group >> 9);
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {  // the last request counts
        }
        const uint32_t most = shape.rows_per_id();
        for (uint32_t left = shape.rows; left > 0;) {
            const uint32_t rows = left < most ? left : most;
            send(rows * shape.kc);
            left -= rows;
        }
        if (shape.bias) {
            send(shape.kc);
        }
        if (others > 0) {
            const uint32_t arrived = get_semaphore(SEM_WEIGHTS);
            store_before_sending<uint32_t>(arrived, step + 1);
            noc_async_write_multicast_one_packet(arrived, to | arrived, sizeof(uint32_t), others);
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
        }
    }
    // During a step whose weights were sent late, when this core has sent its own, if any.
    __attribute__((noinline)) void tell_next_senders(uint32_t step) {
        const uint32_t list = step_arg(step, ARG_NEXT_SENDERS);
        if (list == 0) {
            return;
        }
        noc_async_write_barrier();
        for (uint32_t i = list >> 8, end = i + (list & 0xff); i < end; ++i) {
            const uint32_t core = get_arg_val<uint32_t>(i);
            noc_semaphore_inc(get_noc_addr(core & 0xff, core >> 8, get_semaphore(SEM_SENT)), 1);
        }
        told = 0;  // the registers were those of tell()
    }

    template <typename Cfg>
    __attribute__((noinline)) void end(uint32_t step, FlatTensor dst) {
        const FlatGeometry g = flat_geometry(step);
        const uint32_t finished = step_arg(step, ARG_FINISHED);
        if (finished != 0 && finished != told) {
            tell(finished);
        }
        if (g.nt > 0) {
            write_output<Cfg>(step, dst, g);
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

    __attribute__((noinline)) void request_weights(uint32_t step) {
        const WeightShape shape = requested;
        uint32_t page = step_arg(step, ARG_K0), l1 = region.weights(step), id = WeightShape::FIRST_ID;
        const auto begin_id = [&]() __attribute__((always_inline)) {
            none_outstanding[id - WeightShape::FIRST_ID] = reads_outstanding(id);
            noc_async_read_set_trid(id++);
        };
        begin_read_tiles();
        const uint32_t address = step_arg(step, ARG_WEIGHTS_ADDR), most = shape.rows_per_id();
        for (uint32_t left = shape.rows; left > 0;) {
            const uint32_t rows = left < most ? left : most;
            begin_id();
            read_tiles<IN_DRAM>(address, page, shape.kt, rows, shape.kc, l1);
            page += rows * shape.kt;
            l1 += rows * shape.kc * TILE_BYTES;
            left -= rows;
        }
        if (shape.bias) {
            begin_id();
            read_tiles<IN_DRAM>(step_arg(step, ARG_BIAS_ADDR), step_arg(step, ARG_K0), 0, 1, shape.kc, l1);
        }
        noc_async_read_set_trid(0);
    }
    template <typename Cfg>
    FORCE_INLINE void push_weights() {
        if constexpr (Cfg::KERNEL != FLAT_UPSAMPLE) {
            push_tiles(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
            if constexpr (Cfg::HAS_BIAS) {
                push_tiles(CB_BIAS, Cfg::KC);
            }
        }
    }
    __attribute__((noinline)) void receive_weights(uint32_t step) {
        send_weights(step);
        if ((step_arg(step, ARG_GROUP) & 0xff) == 0) {
            return;  // It has read them itself.
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WEIGHTS)), step + 1);
    }

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, FlatTensor dst, const FlatGeometry& g) {
        const uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const uint32_t out = address_of(step, ARG_OUT_ADDR, dst), dst_wt = dst.width();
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
            uint32_t coordinate, address, l1, bytes;
        } writes[MOST_SUBBLOCK_TILES], *end = writes;
        // Behind the last pixel of the tensor the tile is whole: nobody else writes the padding.
        const bool to_upper_half = Cfg::HALF_ROWS && g.to_upper_half() && 16 * g.end < Cfg::OUT_PIXELS;
        const uint32_t first = src, subblock_w = Cfg::SUBBLOCK_W;
        for (const uint32_t rows_end = r + h; r < rows_end; ++r, page += dst_wt) {
            TilePage<TENSORS_IN> at = find_page<TENSORS_IN>(out, page);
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
                noc_index, get_noc_addr_helper(write->coordinate, write->address), write->l1, write->bytes);
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, write->coordinate);
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, write->address);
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
    const auto request_weights_and_prepare = [&]<uint32_t STEP>() __attribute__((always_inline)) {
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) {
            writer.request_weights<typename Part::Cfg>(STEP);
            writer.prepare<typename Part::Cfg>(STEP, Part::SRC);
        });
    };
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        constexpr bool LATE = STEP == 0 || start_of<STEP>() == FlatStart::ALL_THEN_WEIGHTS;
        if constexpr (LATE) {
            wait_for_step(STEP);
            request_weights_and_prepare.template operator()<STEP>();
        }
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) {
            writer.begin<typename Part::Cfg>(STEP, Part::SRC, LATE);
        });
        if constexpr (STEP + 1 < NUM_STEPS) {
            if constexpr (start_of<STEP + 1>() != FlatStart::ALL_THEN_WEIGHTS) {
                if constexpr (LATE) {
                    writer.tell_next_senders(STEP);
                }
                request_weights_and_prepare.template operator()<STEP + 1>();
                writer.send_weights(STEP + 1);
            }
        }
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.end<typename Part::Cfg>(STEP, Part::DST); });
    });
    noc_async_atomic_barrier();
}
