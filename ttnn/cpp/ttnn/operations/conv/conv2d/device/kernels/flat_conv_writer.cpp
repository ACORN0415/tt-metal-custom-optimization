// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory writer: weights and bias (read by a few cores of the group, a slice each, and multicast; a
// step ahead), a share of the input tile rows, the images of flat_conv_common.hpp that belong to this kernel (stride 1: column -1; stride 2: the odd rows), and
// the output tiles as the compute kernel produces them.
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

struct Writer {
    const FlatRegion region;

    // Up to where the compute kernel has what it needs.
    template <typename Cfg>
    __attribute__((noinline)) void begin(uint32_t step) {
        const FlatGeometry g = flat_geometry(step);
        wait_for_step(step);
        if (g.nt == 0) {
            return;
        }
        if constexpr (Cfg::KERNEL == 1) {
            push_weights<Cfg>(step);  // it multiplies the first rows as soon as they arrive
        }
        const uint32_t reader_rows = step_arg(step, ARG_READER_ROWS);
        if (reader_rows < g.nv) {
            read_input_rows<Cfg>(
                step, reader_rows, g.nv - reader_rows, region.at<Cfg, CB_SRC>() + reader_rows * Cfg::Ct * TILE_BYTES);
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
        const auto w = TensorAccessor(accessor_args, step_arg(step, ARG_WEIGHTS_ADDR), TILE_BYTES);
        const uint32_t r0 = shape.rows * slice / SLICES, r1 = shape.rows * (slice + 1) / SLICES;
        const uint32_t start = weights + r0 * KC * TILE_BYTES;
        uint32_t dst = start;
        for (uint32_t r = r0; r < r1; ++r) {
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                noc_async_read_one_packet(w.get_noc_addr(r * shape.kt + k0 + c), dst, TILE_BYTES);
            }
        }
        const bool with_bias = shape.bias && slice == 0;
        if (with_bias) {
            const auto b = TensorAccessor(accessor_args, step_arg(step, ARG_BIAS_ADDR), TILE_BYTES);
            for (uint32_t c = 0; c < KC; ++c) {
                noc_async_read_one_packet(b.get_noc_addr(k0 + c), bias + c * TILE_BYTES, TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        const uint32_t semaphore = weight_semaphore(step, slice);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore) = step + 1;
        if (others > 0) {
            const uint64_t group = get_noc_multicast_addr(
                step_arg(step, ARG_X0), step_arg(step, ARG_Y0), step_arg(step, ARG_X1), step_arg(step, ARG_Y1), 0);
            noc_async_write_multicast(start, group | start, dst - start, others);
            if (with_bias) {
                noc_async_write_multicast(bias, group | bias, KC * TILE_BYTES, others);
            }
            // The data must leave before the flag: on Blackhole they go through separate command FIFOs.
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(semaphore, group | semaphore, others);
        }
    }

    template <typename Cfg>
    __attribute__((noinline)) void end(uint32_t step) {
        const FlatGeometry g = flat_geometry(step);
        if (g.nt > 0) {
            write_output<Cfg>(step, g);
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
        for (uint32_t s = 0; s < Cfg::SLICES; ++s) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weight_semaphore(step, s)), step + 1);
        }
        push_tiles(CB_WEIGHTS, Cfg::WEIGHT_ROWS * Cfg::KC);
        if constexpr (Cfg::HAS_BIAS) {
            push_tiles(CB_BIAS, Cfg::KC);
        }
    }

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, const FlatGeometry& g) {
        constexpr uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const auto out = TensorAccessor(accessor_args, step_arg(step, ARG_OUT_ADDR), TILE_BYTES);
        const uint32_t first_page = g.t0 * Cfg::DST_WT + step_arg(step, ARG_OUT_C0) + step_arg(step, ARG_K0);
        const uint32_t cb_start = region.at<Cfg, CB_OUT>();
        const uint32_t cb_end = cb_start + Cfg::template CB_TILES<CB_OUT> * TILE_BYTES;
        uint32_t src = cb_start;
        for (uint32_t chunk = 0; chunk < g.nt; chunk += Cfg::CHUNK_ROWS) {
            const uint32_t chunk_end = chunk + Cfg::CHUNK_ROWS < g.nt ? chunk + Cfg::CHUNK_ROWS : g.nt;
            for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
                const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    cb_wait_front(CB_OUT, h * SUBBLOCK_W);
                    for (uint32_t i = 0; i < h; ++i) {
                        uint32_t page = first_page + (r + i) * Cfg::DST_WT + c;
                        for (uint32_t j = 0; j < SUBBLOCK_W; ++j, src += TILE_BYTES) {
                            noc_async_write_one_packet(src, out.get_noc_addr(page++), TILE_BYTES);
                        }
                    }
                    noc_async_writes_flushed();
                    pop_tiles(CB_OUT, h * SUBBLOCK_W);
                    if (src == cb_end) {
                        src = cb_start;
                    }
                }
            }
        }
    }

    // Tell the first core that this one is done with the step; it releases the next step once all are.
    FORCE_INLINE void finish_step(uint32_t step) {
        const uint32_t finished = get_semaphore(SEM_FINISHED), released = get_semaphore(SEM_STEP);
        if (get_arg_val<uint32_t>(ARG_IS_FIRST_CORE) == 0) {
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(ARG_FIRST_CORE_X), get_arg_val<uint32_t>(ARG_FIRST_CORE_Y), finished),
                1);
            return;
        }
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(finished), (NUM_CORES - 1) * (step + 1));
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(released) = step + 1;
        if constexpr (NUM_CORES > 1) {
            const uint64_t all = get_noc_multicast_addr(
                get_arg_val<uint32_t>(ARG_ALL_X0),
                get_arg_val<uint32_t>(ARG_ALL_Y0),
                get_arg_val<uint32_t>(ARG_ALL_X1),
                get_arg_val<uint32_t>(ARG_ALL_Y1),
                released);
            noc_semaphore_set_multicast(released, all, NUM_CORES - 1);
        }
    }
};

void kernel_main() {
    Writer writer;
    writer.send_weights<StepConfig<0>>(0);
    [&]<uint32_t... S>(std::integer_sequence<uint32_t, S...>) {
        auto run = [&]<uint32_t STEP>() {
            writer.begin<StepConfig<STEP>>(STEP);
            if constexpr (STEP + 1 < NUM_STEPS) {
                writer.send_weights<StepConfig<STEP + 1>>(STEP + 1);
            }
            writer.end<StepConfig<STEP>>(STEP);
        };
        (run.template operator()<S>(), ...);
    }(std::make_integer_sequence<uint32_t, NUM_STEPS>{});
    noc_async_atomic_barrier();
}
