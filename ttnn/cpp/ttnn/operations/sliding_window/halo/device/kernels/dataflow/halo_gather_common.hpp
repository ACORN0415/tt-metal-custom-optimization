// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#define ENABLE_DEBUG 0

#if ENABLE_DEBUG
#include "api/debug/dprint.h"
#include "api/debug/dprint_pages.h"
#endif

constexpr uint16_t TILE_SIZE = 32;

template <uint32_t N, uint16_t PaddingValue>
FORCE_INLINE void fill_with_val(uint32_t begin_addr) {
    volatile tt_l1_ptr uint16_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(begin_addr);
    for (uint32_t i = 0; i < N; ++i) {
        ptr[i] = PaddingValue;
    }
}

template <uint32_t StickNBytes, uint32_t MaxChunkSize>
FORCE_INLINE void copy_padding_small_sticks(
    Noc noc, uint32_t padding_l1_addr, uint32_t dst_addr, uint16_t nsticks) {
    static_assert(MaxChunkSize >= StickNBytes, "This function assumes max chunk size > stick size");

    constexpr uint32_t sticks_per_batch = MaxChunkSize / StickNBytes;
    constexpr uint32_t batch_size_bytes = sticks_per_batch * StickNBytes;
    static_assert(batch_size_bytes <= NOC_MAX_BURST_SIZE, "batch_size_bytes must be single-packet");

    if constexpr (sticks_per_batch > 1) {
        const uint16_t num_full_batches = nsticks / sticks_per_batch;
        const uint16_t remaining_sticks = nsticks % sticks_per_batch;

        uint32_t current_dst = dst_addr;

        experimental::set_read_state<batch_size_bytes>(noc, padding_l1_addr);
        for (uint16_t batch = 0; batch < num_full_batches; ++batch) {
            experimental::read_with_state(noc, current_dst, padding_l1_addr);
            current_dst += batch_size_bytes;
        }

        if (remaining_sticks > 0) {
            experimental::set_read_state<StickNBytes>(noc, padding_l1_addr);
            for (uint16_t k = 0; k < remaining_sticks; ++k) {
                experimental::read_with_state(noc, current_dst, padding_l1_addr);
                current_dst += StickNBytes;
            }
        }
    } else {
        experimental::set_read_state<StickNBytes>(noc, padding_l1_addr);
        uint32_t current_dst = dst_addr;
        for (uint16_t k = 0; k < nsticks; ++k) {
            experimental::read_with_state(noc, current_dst, padding_l1_addr);
            current_dst += StickNBytes;
        }
    }
}

template <uint32_t StickNBytes, uint32_t MaxChunkSize>
FORCE_INLINE void copy_padding_large_sticks(
    Noc noc, uint32_t padding_l1_addr, uint32_t dst_addr, uint16_t nsticks) {
    constexpr uint32_t num_full_chunks = StickNBytes / MaxChunkSize;
    constexpr uint32_t remainder_bytes = StickNBytes % MaxChunkSize;
    constexpr uint32_t remainder_offset = num_full_chunks * MaxChunkSize;
    static_assert(MaxChunkSize <= NOC_MAX_BURST_SIZE, "MaxChunkSize must be single-packet");
    static_assert(remainder_bytes <= NOC_MAX_BURST_SIZE, "remainder must be single-packet");

    // Copy all full chunks for all sticks
    if constexpr (num_full_chunks > 0) {
        experimental::set_read_state<MaxChunkSize>(noc, padding_l1_addr);

        uint32_t stick_base_addr = dst_addr;
        for (uint16_t stick = 0; stick < nsticks; ++stick) {
            uint32_t chunk_addr = stick_base_addr;
            for (uint32_t chunk = 0; chunk < num_full_chunks; ++chunk) {
                experimental::read_with_state(noc, chunk_addr, padding_l1_addr);
                chunk_addr += MaxChunkSize;
            }
            stick_base_addr += StickNBytes;
        }
    }

    // Copy all remainder chunks for all sticks
    if constexpr (remainder_bytes > 0) {
        experimental::set_read_state<remainder_bytes>(noc, padding_l1_addr);

        uint32_t remainder_base_addr = dst_addr + remainder_offset;
        for (uint16_t stick = 0; stick < nsticks; ++stick) {
            experimental::read_with_state(noc, remainder_base_addr, padding_l1_addr);
            remainder_base_addr += StickNBytes;
        }
    }
}

template <uint32_t PaddingConfigCBId, uint32_t OutCBId, uint32_t StickNBytes, uint32_t MaxChunkSize>
FORCE_INLINE void copy_padding(
    Noc noc, experimental::CB padding_config_cb, experimental::CB out_cb, uint32_t padding_l1_addr) {
    const uint32_t padding_config_l1_addr = padding_config_cb.get_read_ptr();
    volatile tt_l1_ptr uint16_t* config_data = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(padding_config_l1_addr);

    const uint32_t dst_base_addr = out_cb.get_write_ptr();

    uint16_t nsticks = 1;
    constexpr uint32_t stick_stride = StickNBytes;
    for (uint16_t j = 0; nsticks != 0; j += 2) {
        uint16_t dst_local_idx = config_data[j + 0];
        nsticks = config_data[j + 1];

        const uint32_t dst_addr = dst_base_addr + (static_cast<uint32_t>(dst_local_idx) * stick_stride);
        if constexpr (StickNBytes <= MaxChunkSize) {
            copy_padding_small_sticks<StickNBytes, MaxChunkSize>(noc, padding_l1_addr, dst_addr, nsticks);
        } else {
            copy_padding_large_sticks<StickNBytes, MaxChunkSize>(noc, padding_l1_addr, dst_addr, nsticks);
        }
    }
}

template <bool IsBlockSharded, bool IsWidthSharded, bool IsColumnMajor>
static inline void resolve_destination_coords(
    uint16_t destination_noc_x,
    uint16_t destination_noc_y,
    uint16_t my_noc_x,
    uint16_t my_noc_y,
    uint16_t& out_noc_x,
    uint16_t& out_noc_y) {
    static_assert(!(IsBlockSharded && IsWidthSharded), "Cannot be block and width sharding");
    if constexpr ((IsBlockSharded && !IsColumnMajor) || IsWidthSharded) {
        out_noc_x = my_noc_x;
    } else {
        out_noc_x = destination_noc_x;
    }
    if constexpr ((IsBlockSharded && IsColumnMajor) || IsWidthSharded) {
        out_noc_y = my_noc_y;
    } else {
        out_noc_y = destination_noc_y;
    }
}

template <uint32_t StickSizeBytes, bool EnableBlocking, uint32_t BlockHeightSticks, typename Src>
static inline void write_stick_async(
    Noc noc,
    const Src& in_src,
    uint32_t out_base_l1_addr,
    uint16_t dst_noc_x,
    uint16_t dst_noc_y,
    uint16_t src_offset_id,
    uint16_t dst_offset_id,
    uint16_t transfer_size) {
    uint32_t src_offset;
    if constexpr (EnableBlocking) {
        src_offset = (src_offset_id % BlockHeightSticks) * StickSizeBytes;
    } else {
        src_offset = src_offset_id * StickSizeBytes;
    }
    const uint32_t dst_offset = dst_offset_id * StickSizeBytes;
    const uint32_t size = transfer_size * StickSizeBytes;
    const uint32_t dst_addr = out_base_l1_addr + dst_offset;

    noc.async_write(
        in_src,
        UnicastEndpoint{},
        size,
        {.offset_bytes = src_offset},
        {.noc_x = dst_noc_x, .noc_y = dst_noc_y, .addr = dst_addr});
}

template <
    uint32_t InputCBIndex,
    uint32_t OutputCBIndex,
    uint32_t StickSizeBytes,
    uint32_t BlockSizeHeight,
    uint32_t BlockSizeWidthTiles,
    uint32_t BlockStride,
    uint32_t BlockStartOffset,
    bool EnableBlocking,
    bool IsBlockSharded,
    bool IsWidthSharded,
    bool IsColumnMajor>
static inline void run_halo_gather(
    Noc noc,
    experimental::CB in_cb,
    experimental::CB out_cb,
    const tt_l1_ptr uint16_t* config,
    uint16_t my_noc_x,
    uint16_t my_noc_y) {
    static_assert(BlockStride >= 1, "Blocks stride must be at least 1");

    constexpr uint32_t block_size_height_tiles = BlockSizeHeight / TILE_SIZE;
    constexpr uint32_t total_tiles_in_single_block = block_size_height_tiles * BlockSizeWidthTiles;

    uint16_t current_config_index = 0;
    uint16_t number_of_segments_remaining = config[current_config_index++];

    if (number_of_segments_remaining == 0) {
        return;
    }

    const uint32_t out_base_l1_addr = out_cb.get_write_ptr();
    auto in_src = use<experimental::CB::AddrSelector::READ_PTR>(in_cb);

    // Assume input is already ready when !EnableBlocking (like when using RM)
    if constexpr (EnableBlocking) {
        in_cb.wait_front(total_tiles_in_single_block);
    }

    uint16_t block_id = BlockStartOffset;
    uint16_t block_boundary_offset = BlockSizeHeight + (BlockSizeHeight * BlockStartOffset);
    while (number_of_segments_remaining) {
        //  Read header for to get destination for this route
        const uint16_t destination_noc_x = config[current_config_index++];
        const uint16_t destination_noc_y = config[current_config_index++];
        uint16_t transfers_remaining = config[current_config_index++];

        uint16_t dst_noc_x, dst_noc_y;
        resolve_destination_coords<IsBlockSharded, IsWidthSharded, IsColumnMajor>(
            destination_noc_x, destination_noc_y, my_noc_x, my_noc_y, dst_noc_x, dst_noc_y);

        // Perform all transfers in this route
        while (transfers_remaining > 0) {
            const uint16_t src_offset = config[current_config_index++];
            const uint16_t dst_offset = config[current_config_index++];
            const uint16_t transfer_size = config[current_config_index++];
            if constexpr (EnableBlocking) {
                // Pop blocks until we have the right one - this works because transfers are globally ordered by
                // ascending block IDs
                while (src_offset >= block_boundary_offset) {
                    noc.async_write_barrier();
                    in_cb.pop_front(total_tiles_in_single_block);
                    in_cb.wait_front(total_tiles_in_single_block);
                    block_boundary_offset +=
                        BlockSizeHeight *
                        BlockStride;  // When block stride > 1 we are expecting the input CB to skip
                                      // BlockStride number of blocks (like when splitting work across cores)
                    block_id += BlockStride;
                    // in_src tracks the CB's read_ptr dynamically via AddrSelector::READ_PTR
                }
            }
            write_stick_async<StickSizeBytes, EnableBlocking, BlockSizeHeight>(
                noc, in_src, out_base_l1_addr, dst_noc_x, dst_noc_y, src_offset, dst_offset, transfer_size);
            transfers_remaining--;
        }
        number_of_segments_remaining--;
    }

    if constexpr (EnableBlocking) {
        in_cb.pop_front(total_tiles_in_single_block);
    }
}

