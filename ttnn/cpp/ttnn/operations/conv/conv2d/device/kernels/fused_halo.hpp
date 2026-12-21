// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Halo fused into a height-sharded conv (Conv2dInputs::halo_input): the conv's two data-movement kernels do the
// work of the halo op's two gather kernels before the conv starts, and the compute kernel untilizes the input
// first (fused_halo_untilize in conv_bmm_tilize.cpp).  The halo output is the conv's sharded activation buffer.
//
// Cross-core completion: after its own writes land, each gather kernel increments the FH_SEM semaphore of every
// core it wrote to and of its own core; a core reads its activations only once its semaphore reaches the count
// the host worked out from the gather configs (runtime arg FH_RT).
//
// Defines (set by append_fused_halo):
//   FH_PAD_CFG_CB, FH_GATHER_CFG_CB, FH_SRC_CB, FH_IN_CB, FH_OUT_CB  circular buffers (FH_PAD_CFG_CB 0: no padding)
//   FH_STICK_NBYTES, FH_IN_NPAGES, FH_BLOCK_H, FH_BLOCK_WT          gather geometry, as in halo_gather.cpp
//   FH_BLOCK_OFFSET                                                 0 or 1: which half of the blocks
//   FH_SEM, FH_RT                                                   semaphore id, runtime-arg base
//   FH_SRC_CTA (FH_BLOCK_OFFSET 0 only)                             interleaved input: tensor-accessor args
//   Runtime args at FH_RT: expected count (0: core outside the halo grid, nothing to do), then for FH_SRC_CTA: input address, first page, page count.
#pragma once

#ifdef FUSED_HALO
#include "ttnn/cpp/ttnn/operations/sliding_window/halo/device/kernels/dataflow/halo_gather_common.hpp"

FORCE_INLINE void fused_halo_gather() {
    if (get_arg_val<uint32_t>(FH_RT) == 0) {
        return;  // a core of the conv grid outside the halo's (no circular buffers here)
    }
    Noc noc;
    experimental::CB gather_config_cb(FH_GATHER_CFG_CB);
    experimental::CB src_cb(FH_SRC_CB);
    experimental::CB in_cb(FH_IN_CB);
    experimental::CB out_cb(FH_OUT_CB);

    if constexpr (FH_BLOCK_OFFSET == 0) {
        src_cb.reserve_back(FH_IN_NPAGES);
#ifdef FH_SRC_CTA
        {
            constexpr auto src_args = TensorAccessorArgs<FH_SRC_CTA>();
            const uint32_t src_addr = get_arg_val<uint32_t>(FH_RT + 1);
            const uint32_t first_page = get_arg_val<uint32_t>(FH_RT + 2);
            const uint32_t npages = get_arg_val<uint32_t>(FH_RT + 3);
            const uint32_t page_bytes = get_tile_size(FH_SRC_CB);
            const auto src = TensorAccessor(src_args, src_addr, page_bytes);
            // The first block alone, so the untilize can start on it, then the rest in one batch.
            constexpr uint32_t block_pages = FH_BLOCK_WT * (FH_BLOCK_H / 32);
            const uint32_t first_n = npages < block_pages ? npages : block_pages;
            uint32_t dst = src_cb.get_write_ptr();
            for (uint32_t i = 0; i < first_n; ++i, dst += page_bytes) {
                noc_async_read_page(first_page + i, src, dst);
            }
            noc_async_read_barrier();
            src_cb.push_back(block_pages);
            for (uint32_t i = first_n; i < npages; ++i, dst += page_bytes) {
                noc_async_read_page(first_page + i, src, dst);
            }
            noc_async_read_barrier();
            src_cb.push_back(FH_IN_NPAGES - block_pages);
        }
#else
        src_cb.push_back(FH_IN_NPAGES);
#endif
    }

#if FH_PAD_CFG_CB != 0
    {
        experimental::CB padding_config_cb(FH_PAD_CFG_CB);
        copy_padding<FH_PAD_CFG_CB, FH_OUT_CB, FH_STICK_NBYTES, MEM_ZEROS_SIZE>(
            noc, padding_config_cb, out_cb, MEM_ZEROS_BASE);
    }
#endif

    const tt_l1_ptr uint16_t* config =
        reinterpret_cast<const tt_l1_ptr uint16_t*>(gather_config_cb.get_read_ptr());
    const uint16_t my_noc_x = my_x[noc.get_noc_id()];
    const uint16_t my_noc_y = my_y[noc.get_noc_id()];
    run_halo_gather<
        FH_IN_CB,
        FH_OUT_CB,
        FH_STICK_NBYTES,
        FH_BLOCK_H,
        FH_BLOCK_WT,
        2,
        FH_BLOCK_OFFSET,
        true,
        false,
        false,
        false>(noc, in_cb, out_cb, config, my_noc_x, my_noc_y);
    noc.async_read_barrier();
    noc.async_write_barrier();

    // Signal every core written to (one increment per route), then this core.
    const uint32_t sem_addr = get_semaphore(FH_SEM);
    uint16_t idx = 0;
    uint16_t nsegments = config[idx++];
    while (nsegments--) {
        const uint16_t x = config[idx++];
        const uint16_t y = config[idx++];
        const uint16_t ntransfers = config[idx++];
        idx += 3 * ntransfers;
        noc_semaphore_inc(get_noc_addr(x, y, sem_addr), 1);
    }
    noc_semaphore_inc(get_noc_addr(my_noc_x, my_noc_y, sem_addr), 1);
    noc_async_atomic_barrier();
}

// Block until every halo write into this core's activation buffer has landed.
FORCE_INLINE void fused_halo_wait() {
    const uint32_t expected = get_arg_val<uint32_t>(FH_RT);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FH_SEM)), expected);
}
#endif
