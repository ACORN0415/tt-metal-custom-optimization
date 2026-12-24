// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv2dFlatProgramFactory writer: weights and bias (read by a few cores of the group, a slice each, and multicast),
// the images of flat_conv_common.hpp that belong to this kernel (stride 1: column -1; stride 2: the odd rows), and
// the output tiles as the compute kernel produces them.
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_common.hpp"

struct Writer {
    const uint32_t region = cb_region_start();

    template <typename Cfg>
    __attribute__((noinline)) void run(uint32_t step) {
        constexpr uint32_t Ct = Cfg::Ct, KC = Cfg::KC;
        const FlatGeometry g = flat_geometry(step);
        wait_for_step(step);
        set_up_circular_buffers<Cfg>(region);
        send_weights<Cfg>(step);
        if (g.nt > 0) {
            if constexpr (Cfg::KERNEL == 3) {
                const uint32_t f = get_read_ptr(CB_F);
                if constexpr (Cfg::STRIDE == 1) {
                    make_image_stride1<Cfg, true>(g, f, f + 2 * Cfg::IMG_BYTES);
                } else {
                    make_images_stride2<Cfg, 1>(
                        g, f, f + Cfg::F_BYTES + 2 * Cfg::IMG_BYTES, f + Cfg::F_BYTES + 3 * Cfg::IMG_BYTES);
                }
                cb_reserve_back(CB_READY_WRITER, 1);
                cb_push_back(CB_READY_WRITER, 1);
            }
            for (uint32_t s = 0; s < Cfg::SLICES; ++s) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s)), step + 1);
            }
            cb_reserve_back(CB_WEIGHTS, Cfg::WEIGHT_ROWS * KC);
            cb_push_back(CB_WEIGHTS, Cfg::WEIGHT_ROWS * KC);
            if constexpr (Cfg::HAS_BIAS) {
                cb_reserve_back(CB_BIAS, KC);
                cb_push_back(CB_BIAS, KC);
            }
            write_output<Cfg>(step, g);
        }
        if (step + 1 < NUM_STEPS) {
            finish_step(step);
        }
    }

    // Weights and bias: this core's slice from DRAM to all cores of its channel group.  The receivers' L1 is free
    // (wait_for_step; before the first step, the program has only just started).
    template <typename Cfg>
    FORCE_INLINE void send_weights(uint32_t step) {
        constexpr uint32_t KC = Cfg::KC, SLICES = Cfg::SLICES;
        const uint32_t slice = step_arg(step, ARG_SLICE);
        if (slice >= SLICES) {
            return;
        }
        const uint32_t k0 = step_arg(step, ARG_K0), others = step_arg(step, ARG_OTHERS);
        const uint32_t bias = get_write_ptr(CB_BIAS);
        const auto w = TensorAccessor(accessor_args, step_arg(step, ARG_WEIGHTS_ADDR), TILE_BYTES);
        const uint32_t r0 = Cfg::WEIGHT_ROWS * slice / SLICES, r1 = Cfg::WEIGHT_ROWS * (slice + 1) / SLICES;
        const uint32_t start = get_write_ptr(CB_WEIGHTS) + r0 * KC * TILE_BYTES;
        uint32_t dst = start;
        for (uint32_t r = r0; r < r1; ++r) {
            for (uint32_t c = 0; c < KC; ++c, dst += TILE_BYTES) {
                noc_async_read_one_packet(w.get_noc_addr(r * Cfg::KT + k0 + c), dst, TILE_BYTES);
            }
        }
        const bool with_bias = Cfg::HAS_BIAS && slice == 0;
        if (with_bias) {
            const auto b = TensorAccessor(accessor_args, step_arg(step, ARG_BIAS_ADDR), TILE_BYTES);
            for (uint32_t c = 0; c < KC; ++c) {
                noc_async_read_one_packet(b.get_noc_addr(k0 + c), bias + c * TILE_BYTES, TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        const uint32_t semaphore = get_semaphore(slice);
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

    // Subblocks in the order the compute kernel packs them.
    template <typename Cfg>
    FORCE_INLINE void write_output(uint32_t step, const FlatGeometry& g) {
        constexpr uint32_t KC = Cfg::KC, SUBBLOCK_H = Cfg::SUBBLOCK_H, SUBBLOCK_W = Cfg::SUBBLOCK_W;
        const auto out = TensorAccessor(accessor_args, step_arg(step, ARG_OUT_ADDR), TILE_BYTES);
        const uint32_t first_page = g.t0 * Cfg::DST_WT + step_arg(step, ARG_OUT_C0) + step_arg(step, ARG_K0);
        for (uint32_t chunk = 0; chunk < g.nt; chunk += Cfg::CHUNK_ROWS) {
            const uint32_t chunk_end = chunk + Cfg::CHUNK_ROWS < g.nt ? chunk + Cfg::CHUNK_ROWS : g.nt;
            for (uint32_t r = chunk; r < chunk_end; r += SUBBLOCK_H) {
                const uint32_t h = chunk_end - r < SUBBLOCK_H ? chunk_end - r : SUBBLOCK_H;
                for (uint32_t c = 0; c < KC; c += SUBBLOCK_W) {
                    cb_wait_front(CB_OUT, h * SUBBLOCK_W);
                    uint32_t src = get_read_ptr(CB_OUT);
                    for (uint32_t i = 0; i < h; ++i) {
                        uint32_t page = first_page + (r + i) * Cfg::DST_WT + c;
                        for (uint32_t j = 0; j < SUBBLOCK_W; ++j, src += TILE_BYTES) {
                            noc_async_write_one_packet(src, out.get_noc_addr(page++), TILE_BYTES);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, h * SUBBLOCK_W);
                }
            }
        }
        noc_async_write_barrier();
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

    static constexpr auto accessor_args = TensorAccessorArgs<ACCESSOR_CT_BASE>();
};

void kernel_main() {
    Writer writer;
    run_steps(writer);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
