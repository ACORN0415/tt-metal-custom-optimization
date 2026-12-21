// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "halo_gather_common.hpp"

void kernel_main() {
    constexpr uint32_t padding_config_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t gather_config_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t src_cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(3);
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(4);
    constexpr uint32_t pad_cb_id = get_compile_time_arg_val(5);
    constexpr uint32_t pad_val_u32 = get_compile_time_arg_val(6);
    constexpr uint32_t in_nsticks = get_compile_time_arg_val(7);
    constexpr uint32_t aligned_stick_nbytes = get_compile_time_arg_val(8);
    constexpr bool is_block_sharded = get_compile_time_arg_val(9) == 1;
    constexpr bool remote_read = get_compile_time_arg_val(10) == 1;
    constexpr bool is_col_major = get_compile_time_arg_val(11) == 1;
    constexpr bool is_width_sharded = get_compile_time_arg_val(12) == 1;
    constexpr bool skip_untilize = get_compile_time_arg_val(13) == 1;
    constexpr uint32_t block_size_height = get_compile_time_arg_val(14);
    constexpr uint32_t block_size_width_tiles = get_compile_time_arg_val(15);
    constexpr uint32_t block_start_offset = get_compile_time_arg_val(16);
    constexpr uint32_t block_stride = get_compile_time_arg_val(17);

    static_assert(!remote_read, "Remote read is not supported in this kernel");

    constexpr uint32_t elem_nbytes = sizeof(uint16_t);
    constexpr bool enable_blocking = !skip_untilize;

    Noc noc;
    experimental::CB padding_config_cb(padding_config_cb_id);
    experimental::CB gather_config_cb(gather_config_cb_id);
    experimental::CB src_cb(src_cb_id);
    experimental::CB in_cb(in_cb_id);
    experimental::CB out_cb(out_cb_id);
    experimental::CB pad_cb(pad_cb_id);

#ifdef CONFIG_TENSOR_IN_DRAM
    constexpr uint32_t padding_config_dram_addr = get_compile_time_arg_val(18);
    constexpr uint32_t padding_config_page_size = get_compile_time_arg_val(19);
    constexpr uint32_t gather_config_dram_addr = get_compile_time_arg_val(20);
    constexpr uint32_t gather_config_page_size = get_compile_time_arg_val(21);

    constexpr auto padding_config_tensor_args = TensorAccessorArgs<22>();
    constexpr auto gather_config_tensor_args =
        TensorAccessorArgs<padding_config_tensor_args.next_compile_time_args_offset()>();

    const auto padding_config_accessor = TensorAccessor(padding_config_tensor_args, padding_config_dram_addr);
    const auto gather_config_accessor = TensorAccessor(gather_config_tensor_args, gather_config_dram_addr);

    uint32_t config_read_index = get_arg_val<uint32_t>(0);

    noc.async_read(
        padding_config_accessor, padding_config_cb, padding_config_page_size, {.page_id = config_read_index}, {});
    noc.async_read(
        gather_config_accessor, gather_config_cb, gather_config_page_size, {.page_id = config_read_index}, {});
    noc.async_read_barrier();
#endif

    const uint16_t my_noc_x = my_x[noc.get_noc_id()];
    const uint16_t my_noc_y = my_y[noc.get_noc_id()];

    // Only one of the cores should push the input
    if constexpr (block_start_offset == 0) {
        src_cb.reserve_back(in_nsticks);
#ifdef FUSED_TILE_INPUT
        // The input is interleaved: read this core's shard (consecutive tile pages) into the input CB, which
        // here is a plain CB rather than an alias of a sharded buffer.
        {
            constexpr auto src_args = TensorAccessorArgs<18>();
            const uint32_t src_addr = get_arg_val<uint32_t>(0);
            const uint32_t first_page = get_arg_val<uint32_t>(1);
            const uint32_t npages = get_arg_val<uint32_t>(2);
            const uint32_t page_bytes = get_tile_size(src_cb_id);
            const auto src = TensorAccessor(src_args, src_addr, page_bytes);
            uint32_t dst = src_cb.get_write_ptr();
            for (uint32_t i = 0; i < npages; ++i, dst += page_bytes) {
                noc_async_read_page(first_page + i, src, dst);
            }
            noc_async_read_barrier();
        }
#endif
        src_cb.push_back(in_nsticks);
    }

    if constexpr (padding_config_cb_id != 0) {
        if constexpr (pad_val_u32 == 0) {
            // Use MEM_ZEROS_BASE if we are zero padded
            constexpr uint32_t padding_region_size = MEM_ZEROS_SIZE;
            copy_padding<padding_config_cb_id, out_cb_id, aligned_stick_nbytes, padding_region_size>(
                noc, padding_config_cb, out_cb, MEM_ZEROS_BASE);
        } else {
            constexpr uint16_t pad_val = static_cast<uint16_t>(pad_val_u32);
            constexpr uint32_t num_elements_to_fill = aligned_stick_nbytes / elem_nbytes;
            fill_with_val<num_elements_to_fill, pad_val>(pad_cb.get_write_ptr());

            // MaxChunkSize must be in bytes and >= StickNBytes to avoid misaligned NOC transactions
            constexpr uint32_t padding_region_size = aligned_stick_nbytes;
            copy_padding<padding_config_cb_id, out_cb_id, aligned_stick_nbytes, padding_region_size>(
                noc, padding_config_cb, out_cb, pad_cb.get_read_ptr());
        }
    }

    // src_cb is the resident input shard, read in place by both split readers. Only the
    // block_start_offset == 0 reader does the reserve/push bookkeeping that marks it ready, so only
    // that reader waits on (and later pops) it; the other reader reads the already-resident shard
    // directly. Confining the wait/pop to the single producing reader keeps the shared input CB's
    // received/acked counts balanced and avoids a cross-reader race on the shared read pointer (a
    // pop from one reader must not retire pages the other reader is still waiting on).
    if constexpr (skip_untilize && block_start_offset == 0) {
        src_cb.wait_front(in_nsticks);
    }

    const uint32_t config_data_l1_addr = gather_config_cb.get_read_ptr();
    const tt_l1_ptr uint16_t* config_data = reinterpret_cast<const tt_l1_ptr uint16_t*>(config_data_l1_addr);
    run_halo_gather<
        in_cb_id,
        out_cb_id,
        aligned_stick_nbytes,
        block_size_height,
        block_size_width_tiles,
        block_stride,
        block_start_offset,
        enable_blocking,
        is_block_sharded,
        is_width_sharded,
        is_col_major>(noc, in_cb, out_cb, config_data, my_noc_x, my_noc_y);

    noc.async_read_barrier();
    noc.async_write_barrier();

    // Balance the reserve/push + wait above on the single producing reader. The other split
    // reader never waited src_cb, so it has nothing to pop and the shared read pointer is only
    // advanced once, after this reader's reads are complete.
    if constexpr (skip_untilize && block_start_offset == 0) {
        src_cb.pop_front(in_nsticks);
    }
}
