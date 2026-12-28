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

    Writer() {
        find_no_reads();
        if (NUM_STEPS > 1) {
            set_up_messages();
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REQUESTED)) = 1;  // now the reader may begin
    }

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
            wait();
            // It gets the weights of its group all the same, and if the next step is ARG_NEAR it would go on to read
            // others into their place.
            if (NUM_STEPS > 1) {
                receive_weights(step, late);
            }
            return;
        }
        // Weights that have been sent ahead are no signal to start: the compute kernel waits for the input, too.  That
        // is read when all cores have finished the step before, and whoever sent the weights has waited until they were
        // there before it was done with that one.  Not so in an ARG_NEAR step: that core may still be busy with it.
        // Weights that are not there yet are waited for as soon as the input has been requested.
        late = late && Cfg::KERNEL != FLAT_UPSAMPLE;
        const bool are_here = !late && (Cfg::KERNEL == FLAT_UPSAMPLE || have_weights_arrived(step));
        if (are_here) {
            push_weights<Cfg>();
        }
        const auto receive = [&]() __attribute__((always_inline)) {
            if (!are_here) {
                receive_weights(step, late);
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
            read_barrier();
            receive();
            push_tiles(CB_READY_WRITER, 1);
            return;
        }
        if (reader_rows < g.nv) {
            read_input_rows<Cfg>(
                next.rows, g.nv - reader_rows, region.at<Cfg, CB_SRC>() + reader_rows * Cfg::Ct * TILE_BYTES, wait);
            if constexpr (Cfg::SKIP_FIRST_HALF || Cfg::SKIP_LAST_HALF) {
                noc_async_read_barrier();
                clear_other_channels<Cfg>(
                    g.nv - reader_rows, region.at<Cfg, CB_SRC>() + reader_rows * Cfg::Ct * TILE_BYTES);
            }
            // Not if more is to be requested from this NoC before the weights have been sent.
            if (Cfg::KERNEL == 1 || late ||
                (Cfg::KERNEL == FLAT_UPSAMPLE && step_arg(step, ARG_READER_FACES) == 2 * g.nt)) {
                read_barrier();
            } else {
                noc_async_read_barrier();
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INPUT)) = step + 1;
        } else {
            wait();
        }
        receive();
        if constexpr (Cfg::KERNEL == FLAT_UPSAMPLE) {
            if (const uint32_t of_reader = step_arg(step, ARG_READER_FACES); of_reader < 2 * g.nt) {
                upsample_pixels<Cfg>(g, of_reader * 16, g.nt * 32, region.at<Cfg, CB_F>(), region.at<Cfg, CB_ACT>());
            }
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

    // Weights and bias (WeightUnits): they are sent during the step before, whose own weights are in the other area;
    // that of `step` was last used two steps ago, or even before, which all cores of the group have finished: the same
    // barrier has let them start the step before, or, if that one is ARG_NEAR, this core waits for it before it sends
    // (sending.started).  Or, where it has not (weights_are_late()), after that of `step`.
    // (Step 0: the program has only just started.)
    //
    // A NoC of the chip can hang if a multicast comes to a router that another one is just passing through
    // (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE).  So
    // - the core that sends is the one where the group's rectangle starts, in the direction of the NoC: from there the
    //   packets do not leave the rectangle (from any other one they go all the way around the chip);
    // - all packets of a step are linked: one transaction;
    // - before a core sends, the multicasts of the step before have been acknowledged.  Those that were sent ahead were
    //   so before the barrier of that step, which this core has waited for, now at the latest.  For one that was not,
    //   its senders tell those of the next one (SEM_SENT).
    __attribute__((noinline)) void plan_weights(uint32_t step) {
        if (const uint32_t word = step_arg(step, ARG_WEIGHTS_TO_SEND); word != 0) {
            units = WeightUnits(step, word);
            const uint32_t group = step_arg(step, ARG_GROUP), cores = step_arg(step, ARG_GROUP_CORES);
            sending = {
                .to = get_noc_multicast_addr(cores & 0xff, cores >> 8 & 0xff, cores >> 16 & 0xff, cores >> 24, 0),
                .others = group & 0xff,
                .messages = group >> 9,
                .started = step > 0 && step_arg(step - 1, ARG_NEAR) != 0 ? step - 1 : 0,
                .l1 = region.weights(step)};
        }
    }
    // All of them.  From the first packet to the last one the NoC takes nothing else from this core.
    __attribute__((noinline)) void send_weights() {
        while (units.units > 0) {
            send_some_weights();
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
    }

    template <typename Cfg>
    __attribute__((noinline)) void end(uint32_t step, FlatTensor dst) {
        using Output = OutputConfig<Cfg::HOLDS_OUTPUT>;
        Output::template set<Cfg>(region);
        end_as<Output>(step, dst);
    }

private:
    // What of a step's configuration matters once there is output: variables, so that all kinds of steps share the
    // code.
    template <bool HOLDS_ALL>
    struct OutputConfig {
        static constexpr bool HOLDS_OUTPUT = HOLDS_ALL;
        static constexpr bool HALF_ROWS = ANY_HALF_ROWS;
        static constexpr bool IN_PLANES = true;  // or not, but whole rows are never taken from below
        static inline uint32_t KC, SUBBLOCK_W, SUBBLOCK_H, CHUNK_ROWS, OUT_PIXELS, CB_START, TILES;

        template <typename Cfg>
        static FORCE_INLINE void set(const FlatRegion& region) {
            KC = Cfg::KC;
            SUBBLOCK_W = Cfg::SUBBLOCK_W;
            SUBBLOCK_H = Cfg::SUBBLOCK_H;
            CHUNK_ROWS = Cfg::CHUNK_ROWS;
            OUT_PIXELS = Cfg::OUT_PIXELS;
            CB_START = region.at<Cfg, CB_OUT>();
            TILES = Cfg::template CB_TILES<CB_OUT>;
        }
    };

    template <typename Cfg>
    __attribute__((noinline)) void end_as(uint32_t step, FlatTensor dst) {
        const FlatGeometry g = flat_geometry(step);
        // Everything about the first message is known before the output is there.
        const uint32_t finished = NUM_STEPS > 1 ? step_arg(step, ARG_FINISHED) : 0;
        const uint32_t near_cores = NUM_STEPS > 1 ? step_arg(step, ARG_NEAR_CORES) : 0;
        const auto address_first_core = [finished]() __attribute__((always_inline)) {
            address_message(finished >> 16 & 0xff, finished & 0xff, finished >> 8 & 0xff);
        };
        if (near_cores != 0) {
            address_message(SEM_NEAR + (step + 1) % 2, 0, 0);
        } else if (finished != 0) {
            address_first_core();
        }
        if (g.nt > 0) {
            write_output<Cfg>(step, dst, g);
        }
        // Output tiles and the next step's weights have landed.
        noc_async_write_barrier();
        *semaphore(SEM_OWN_FINISHED) = step + 1;
        if (near_cores != 0) {
            tell_near_cores(step, near_cores);
            address_first_core();
        }
        if (finished != 0) {
            send_again<write_at_cmd_buf>();
            noc_nonposted_atomics_acked[noc_index] += 1;
        }
    }

    // A message adds one to a semaphore of another core.  What is the same in all of them, as
    // noc_fast_atomic_increment() has it for noc_semaphore_inc().
    static FORCE_INLINE void set_up_messages() {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_CTRL,
            NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED | NOC_CMD_AT);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_AT_LEN_BE,
            NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32(0) | NOC_AT_IND_32_SRC(0));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_AT_DATA, 1);
    }
    static FORCE_INLINE void address_core(uint32_t x, uint32_t y) {
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_TARG_ADDR_COORDINATE,
            static_cast<uint32_t>(get_noc_addr(x, y, 0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
    }
    static __attribute__((noinline)) void address_message(uint32_t semaphore_id, uint32_t x, uint32_t y) {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_LO, get_semaphore(semaphore_id));
        address_core(x, y);
    }
    // ARG_NEAR_CORES: they may start the next step as far as this core is concerned.
    __attribute__((noinline)) void tell_near_cores(uint32_t step, uint32_t cores) {
        const uint32_t grid = step_arg(step, ARG_NEAR_GRID), cols = grid & 0xff, rows = grid >> 8 & 0xff;
        const uint32_t x0 = grid >> 16 & 0xff, count = cores >> 8 & 0xff, in_row = cores >> 24;
        uint32_t first_x = 0, first_y = grid >> 24, groups = cores >> 16 & 0xff;  // columns from 0 on
        noc_nonposted_atomics_acked[noc_index] += groups * count;
        for (uint32_t of_row = in_row; groups > 0; --groups) {
            uint32_t x = first_x + (cores & 0xf), y = first_y + (cores >> 4 & 0xf);
            for (uint32_t i = 0; i < count; ++i) {
                while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
                }
                address_core(x0 + x + (x >= COLUMNS_BEFORE_GAP ? GAP : 0), y);
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                if (++x == first_x + cols) {
                    x = first_x;
                    ++y;
                }
            }
            first_x += cols;
            if (--of_row == 0) {
                of_row = in_row;
                first_x = 0;
                first_y += rows;
            }
        }
    }

    WeightUnits units;  // to be sent
    struct {
        uint64_t to;
        uint32_t others, messages;  // cores besides this one; SEM_SENT before the first packet
        uint32_t started;           // and SEM_STEP: all cores of the group have finished with what was there
        uint32_t l1;
        uint32_t tiles = 0;      // that are left of the unit; 0: it has not arrived yet
        bool has_begun = false;  // the transaction
    } sending;

    // A packet of them, if there is one and the last one has left.
    __attribute__((noinline)) void send_some_weights() {
        invalidate_l1_cache();
        if (sending.tiles == 0) {
            const uint32_t id = units.id();
            if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REQUESTED)) < units.requested() ||
                reads_on_their_way(id) != 0) {
                return;
            }
            sending.tiles = (units.rows > 0 ? units.rows_of_next() : 1) * units.kc;
        }
        const bool sends = sending.others > 0;
        if (sends && !sending.has_begun) {
            if (!ncrisc_noc_nonposted_writes_flushed(noc_index) || *semaphore(SEM_SENT) < sending.messages ||
                *semaphore(SEM_STEP) < sending.started) {
                return;
            }
            sending.has_begun = true;
        }
        if (sends && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            return;
        }
        const uint32_t tiles = sending.tiles < WeightUnits::PACKET_TILES ? sending.tiles : WeightUnits::PACKET_TILES;
        if (sends) {
            noc_async_write_multicast_one_packet(
                sending.l1, sending.to | sending.l1, tiles * TILE_BYTES, sending.others, true);
        }
        sending.l1 += tiles * TILE_BYTES;
        sending.tiles -= tiles;
        if (sending.tiles > 0) {
            return;
        }
        units.next();
        if (sends && units.units == 0) {
            const uint32_t arrived = get_semaphore(SEM_WEIGHTS);
            store_before_sending<uint32_t>(arrived, units.step + 1);
            noc_async_write_multicast_one_packet(arrived, sending.to | arrived, sizeof(uint32_t), sending.others);
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
        }
    }
    // Waits for all reads, and sends weights in the meantime.
    __attribute__((noinline)) void read_barrier() {
        while (!ncrisc_noc_reads_flushed(noc_index)) {
            if (units.units > 0) {
                send_some_weights();
            }
        }
        invalidate_l1_cache();
    }
    template <typename Cfg>
    __attribute__((noinline)) void push_weights() {
        if constexpr (Cfg::KERNEL != FLAT_UPSAMPLE) {
            push_tiles(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
            if constexpr (Cfg::HAS_BIAS) {
                push_tiles(CB_BIAS, Cfg::KC);
            }
        }
    }
    __attribute__((noinline)) void receive_weights(uint32_t step, bool late) {
        if (late) {
            send_weights();
        }
        while (!have_weights_arrived(step)) {
        }
    }
    __attribute__((noinline)) bool have_weights_arrived(uint32_t step) {
        invalidate_l1_cache();
        return (step_arg(step, ARG_GROUP) & 0xff) == 0 ||  // It has read them itself, or gets none.
               *semaphore(SEM_WEIGHTS) > step;
    }

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, FlatTensor dst, const FlatGeometry& g) {
        const uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const TensorAt out = tensor_at(step, ARG_OUT_ADDR, dst);
        noc_async_write_one_packet_set_state(0, TILE_BYTES);
        const uint32_t first_column = step_arg(step, ARG_OUT_C0) + step_arg(step, ARG_K0);
        const uint32_t cb_start = Cfg::CB_START;
        if constexpr (Cfg::HOLDS_OUTPUT) {
            // No tile has to make room for another one.
            volatile tt_reg_ptr uint32_t* const received = get_cb_tiles_received_ptr(CB_OUT);
            volatile tt_reg_ptr uint32_t* const acked = get_cb_tiles_acked_ptr(CB_OUT);
            const uint32_t before = *acked;
            uint32_t src = cb_start, c = 0;
            for (SubblockRows<Cfg> rows(g, g.nt); rows.left > 0;) {
                const uint32_t r = rows.row, h = rows.rows, column = first_column + c, tiles = src;
                src += h * SUBBLOCK_W * TILE_BYTES;
                write_subblock<Cfg>(out, column, g, r, h, tiles, [&]() __attribute__((always_inline)) {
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
        const uint32_t cb_end = cb_start + Cfg::TILES * TILE_BYTES;
        uint32_t src = cb_start;
        for (uint32_t chunk = 0; chunk < g.nt; chunk += Cfg::CHUNK_ROWS) {
            const uint32_t chunk_end = chunk + Cfg::CHUNK_ROWS < g.nt ? chunk + Cfg::CHUNK_ROWS : g.nt;
            for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
                const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    write_subblock<Cfg>(out, first_column + c, g, r, h, src, [&]() __attribute__((always_inline)) {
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

    // Rows [r, r + h) of the core's output, SUBBLOCK_W tiles from a column of the tensor on, which are at `src` after
    // wait(): by then everything about the transfers is known, and the first one only has to be started.
    template <typename Cfg, typename Wait>
    FORCE_INLINE void write_subblock(
        const TensorAt& out, uint32_t column, const FlatGeometry& g, uint32_t r, uint32_t h, uint32_t src, Wait wait) {
        struct {
            uint32_t coordinate, address, l1, bytes;
        } writes[MOST_SUBBLOCK_TILES], *end = writes;
        // Behind the last pixel of the tensor the tile is whole: nobody else writes the padding.
        const bool to_upper_half = Cfg::HALF_ROWS && g.to_upper_half() && 16 * g.end < Cfg::OUT_PIXELS;
        const uint32_t first = src, subblock_w = Cfg::SUBBLOCK_W;
        for (const uint32_t rows_end = r + h; r < rows_end; ++r) {
            TilePage<TENSORS_IN> at = find_page(out, g.t0 + r, column);
            uint32_t bytes = TILE_BYTES;
            if (Cfg::HALF_ROWS && r == 0 && g.from_lower_half()) {
                bytes = TILE_BYTES / 2;
                at.bank_address += TILE_BYTES / 2;
            } else if (to_upper_half && r + 1 == g.nt) {
                bytes = TILE_BYTES / 2;
            }
            for (uint32_t c = subblock_w; c > 0; --c, src += TILE_BYTES) {
                *end++ = {*at.xy, at.bank_address, src, bytes};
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
    const auto prepare = [&]<uint32_t STEP>() __attribute__((always_inline)) {
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.prepare<typename Part::Cfg>(STEP, Part::SRC); });
    };
    for_each_step([&]<uint32_t STEP>() __attribute__((always_inline)) {
        // Whether the weights of the next step, and those of the one after that, are sent a step ahead.
        constexpr bool LATE = weights_are_late<STEP>(), AHEAD = weights_are_ahead<STEP + 1>();
        if constexpr (LATE) {
            wait_for_step(STEP);
            writer.plan_weights(STEP);
            prepare.template operator()<STEP>();
        }
        with_part<STEP>([&]<typename Part>() __attribute__((always_inline)) {
            writer.begin<typename Part::Cfg>(STEP, Part::SRC, LATE);
        });
        if constexpr (LATE) {
            writer.send_weights();  // if it has no work in the step
        }
        if constexpr (AHEAD) {
            if constexpr (LATE) {
                writer.tell_next_senders(STEP);
                writer.plan_weights(STEP + 1);
            }
            prepare.template operator()<STEP + 1>();
            writer.send_weights();
            if constexpr (weights_are_ahead<STEP + 2>()) {
                // There is more time for it now than once this step is over.
                writer.plan_weights(STEP + 2);
            }
        }
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.end<typename Part::Cfg>(STEP, Part::DST); });
    });
    noc_async_atomic_barrier();
}
