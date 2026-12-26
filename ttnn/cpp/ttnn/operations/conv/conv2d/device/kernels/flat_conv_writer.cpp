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

    // Up to where the compute kernel has what it needs.
    template <typename Cfg>
    __attribute__((noinline)) void begin(uint32_t step, uint32_t src_wt) {
        const FlatGeometry& g = next.geometry;
        const uint32_t reader_rows = next.reader_rows;
        if (g.nt == 0) {
            wait_for_step(step);
            return;
        }
        if constexpr (!Cfg::IN_PLANES || Cfg::STRIDE != 1) {
            wait_for_step(step);
        }
        if constexpr (Cfg::IN_PLANES) {
            if constexpr (Cfg::STRIDE == 2) {
                read_pairs<Cfg>(step, src_wt, next.pairs, reader_rows, ALL_PIXELS);
                noc_async_read_barrier();
                push_tiles(CB_READY_WRITER, 1);
            } else {
                read_planes<Cfg>(next.faces, step);
                noc_async_read_barrier();
            }
            push_weights<Cfg>(step);  // the compute kernel waits for them
            return;
        }
        if constexpr (Cfg::KERNEL == 1) {
            push_weights<Cfg>(step);  // it multiplies the first rows as soon as they arrive
        }
        if (reader_rows < g.nv) {
            read_input_rows<Cfg>(
                next.rows, g.nv - reader_rows, region.at<Cfg, CB_SRC>() + reader_rows * Cfg::Ct * TILE_BYTES);
            noc_async_read_barrier();
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INPUT)) = step + 1;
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
            push_weights<Cfg>(step);
        }
    }

    // Weights and bias: this core's slice from DRAM to all cores of its channel group.  Sent during the step before,
    // whose own weights are in the other area; that of `step` was last used two steps ago, which every core has
    // finished.  (Step 0: the program has only just started.)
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
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(arrived) = step + 1;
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
        if (g.nt > 0) {
            write_output<Cfg>(step, dst_wt, g);
        }
        // Output tiles and the next step's weights have landed.
        noc_async_write_barrier();
        if (step + 1 < NUM_STEPS) {
            finish_step(step);
        }
    }

private:
    template <typename Cfg>
    FORCE_INLINE void push_weights(uint32_t step) {
        for (uint32_t s = 0; s < Cfg::SLICES; s += 4) {
            const uint32_t slices = 0x01010101u >> (Cfg::SLICES - s < 4 ? 8 * (4 - (Cfg::SLICES - s)) : 0);
            volatile tt_l1_ptr uint32_t* arrived =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weight_semaphore(step, s / 4));
            do {
                invalidate_l1_cache();
            } while ((*arrived & slices * 0xff) != slices * (step + 1));
        }
        push_tiles(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
        if constexpr (Cfg::HAS_BIAS) {
            push_tiles(CB_BIAS, Cfg::KC);
        }
    }

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, uint32_t dst_wt, const FlatGeometry& g) {
        constexpr uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const uint32_t out = step_arg(step, ARG_OUT_ADDR);
        begin_write_tiles();
        const uint32_t first_page = g.t0 * dst_wt + step_arg(step, ARG_OUT_C0) + step_arg(step, ARG_K0);
        const uint32_t cb_start = region.at<Cfg, CB_OUT>();
        if constexpr (Cfg::HOLDS_OUTPUT) {
            // No tile has to make room for another one.
            volatile tt_reg_ptr uint32_t* const received = get_cb_tiles_received_ptr(CB_OUT);
            uint16_t ready = *get_cb_tiles_acked_ptr(CB_OUT);
            uint32_t src = cb_start;
            for (uint32_t r = 0; r < g.nt; r += SUBBLOCK_H) {
                const uint32_t h = g.nt - r < SUBBLOCK_H ? g.nt - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    const uint32_t page = first_page + r * dst_wt + c;
                    const TilePage at = find_page(out, page);  // before waiting
                    ready += h * SUBBLOCK_W;
                    while (static_cast<int16_t>(static_cast<uint16_t>(*received) - ready) < 0) {
                    }
                    write_subblock<Cfg>(at, out, page, dst_wt, g, r, h, src);
                    src += h * SUBBLOCK_W * TILE_BYTES;
                }
            }
            // The compute kernel packs none before the next step, i.e. after the write barrier.
            pop_tiles(CB_OUT, g.nt * KC);
            return;
        }
        const uint32_t cb_end = cb_start + Cfg::template CB_TILES<CB_OUT> * TILE_BYTES;
        uint32_t src = cb_start;
        for (uint32_t chunk = 0; chunk < g.nt; chunk += Cfg::CHUNK_ROWS) {
            const uint32_t chunk_end = chunk + Cfg::CHUNK_ROWS < g.nt ? chunk + Cfg::CHUNK_ROWS : g.nt;
            for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
                const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    const uint32_t page = first_page + r * dst_wt + c;
                    const TilePage at = find_page(out, page);  // before waiting
                    cb_wait_front(CB_OUT, h * SUBBLOCK_W);
                    write_subblock<Cfg>(at, out, page, dst_wt, g, r, h, src);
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

    // Rows [r, r + h) of the core's output, SUBBLOCK_W tiles from `page` on, which is at `at`.
    template <typename Cfg>
    FORCE_INLINE void write_subblock(
        TilePage at,
        uint32_t out,
        uint32_t page,
        uint32_t dst_wt,
        const FlatGeometry& g,
        uint32_t r,
        uint32_t h,
        uint32_t src) {
        constexpr uint32_t W = Cfg::SUBBLOCK_W;
        if constexpr (Cfg::HALF_ROWS) {
            // Behind the last pixel of the tensor the tile is whole: nobody else writes the padding.
            const bool to_upper_half = r + h == g.nt && g.to_upper_half() && 16 * g.end < Cfg::OUT_PIXELS;
            if (r == 0 && g.from_lower_half()) {
                move_half_tiles<true>(at, true, W, src);
                if (--h == 0) {
                    return;
                }
                page += dst_wt;
                at = find_page(out, page);
                src += W * TILE_BYTES;
            }
            if (to_upper_half) {
                if (--h > 0) {
                    move_tiles<true>(at, out, page, dst_wt, h, W, src);
                }
                move_half_tiles<true>(find_page(out, page + h * dst_wt), false, W, src + h * W * TILE_BYTES);
                return;
            }
        }
        move_tiles<true>(at, out, page, dst_wt, h, W, src);
    }

    // Tell the first core that this one is done with the step; it releases the next step once all are.  Both messages
    // are the same in every step and nothing else uses their command buffers: after the first time only the request to
    // send is written again.
    template <uint32_t CMD_BUF>
    static FORCE_INLINE void send_again() {
        while (!noc_cmd_buf_ready(noc_index, CMD_BUF)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, CMD_BUF, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    }
    FORCE_INLINE void finish_step(uint32_t step) {
        const uint32_t finished = get_semaphore(SEM_FINISHED), released = get_semaphore(SEM_STEP);
        if (get_arg_val<uint32_t>(ARG_IS_FIRST_CORE) == 0) {
            if (step == 0) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_arg_val<uint32_t>(ARG_FIRST_CORE_X), get_arg_val<uint32_t>(ARG_FIRST_CORE_Y), finished),
                    1);
            } else {
                send_again<write_at_cmd_buf>();
                noc_nonposted_atomics_acked[noc_index] += 1;
            }
            return;
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(finished), (NUM_CORES - 1) * (step + 1));
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(released) = step + 1;
        if constexpr (NUM_CORES > 1) {
            if (step == 0) {
                const uint64_t all = get_noc_multicast_addr(
                    get_arg_val<uint32_t>(ARG_ALL_X0),
                    get_arg_val<uint32_t>(ARG_ALL_Y0),
                    get_arg_val<uint32_t>(ARG_ALL_X1),
                    get_arg_val<uint32_t>(ARG_ALL_Y1),
                    released);
                noc_semaphore_set_multicast(released, all, NUM_CORES - 1);
            } else {
                send_again<write_reg_cmd_buf>();
                noc_nonposted_writes_num_issued[noc_index] += 1;
                noc_nonposted_writes_acked[noc_index] += NUM_CORES - 1;
            }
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
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.begin<typename Part::Cfg>(STEP, Part::SRC_WT); });
        if constexpr (STEP + 1 < NUM_STEPS) {
            send_weights_and_prepare.template operator()<STEP + 1>();
        }
        with_part<STEP>([&]<typename Part>()
                            __attribute__((always_inline)) { writer.end<typename Part::Cfg>(STEP, Part::DST_WT); });
    });
    noc_async_atomic_barrier();
}
