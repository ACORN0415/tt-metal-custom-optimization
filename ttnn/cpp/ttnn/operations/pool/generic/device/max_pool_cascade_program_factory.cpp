// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Chained separable max pools on -inf padded row-major 16-channel groups, one or more groups per core (see the
// kernels).
// YOLOv8n SPPF @320 (10x10x128, three 5x5 pools + the concat): see the README patch table.

#include "ttnn/operations/pool/generic/device/max_pool_cascade_device_operation.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

tt::tt_metal::ProgramDescriptor MaxPoolCascadeProgramFactory::create_descriptor(
    const MaxPoolCascadeParams& args, const MaxPoolCascadeInputs& tensors, Tensor& output) {
    const Tensor& input = tensors.input;
    const uint32_t N = args.nhw[0], H = args.nhw[1], W = args.nhw[2];
    const uint32_t NHW = N * H * W;
    const uint32_t Mt = tt::div_up(NHW, tt::constants::TILE_HEIGHT);
    const uint32_t G = args.channels / 16;
    // One 16-channel group is Mt*32 32-byte sticks: Mt/2 pages of 2 KB.
    const uint32_t P = tt::div_up(Mt, 2);
    const uint32_t K = args.kernel;
    const uint32_t src_wt = input.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t dst_wt = output.padded_shape()[-1] / tt::constants::TILE_WIDTH;

    auto* device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t ncores = std::min<uint32_t>(grid.x * grid.y, G);
    const auto cores = grid_to_cores(ncores, grid.x, grid.y, true);
    CoreRangeSet all_cores = num_cores_to_corerangeset(ncores, grid, true);

    // R sticks of border between two rows, and R rows between two images: what is right of one is left of the next.
    const uint32_t R = K / 2, Wp = W + R, Hp = H + R;
    // Compute range: every position from the first pixel of image 0 to the last of image N-1.
    const uint32_t T = tt::div_up(((N - 1) * Hp + H - 1) * Wp + W, 64);
    const uint32_t S = 2 * (R * Wp + R) + T * 64;
    constexpr uint32_t SB = 32;

    const tt::DataFormat df = datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_bytes = tt::tile_size(df);
    constexpr uint32_t cb_src = 0, cb_buf = 1, cb_ninf = 2, cb_go = 3, cb_done = 4;
    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t id, uint32_t pages, uint32_t page_bytes) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * page_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id), .data_format = df, .page_size = page_bytes}}},
        });
    };
    // The allocator does not guard L1_SMALL (persistent config tensors of other programs) against circular buffers.
    TT_FATAL(
        uint64_t{P} * tile_bytes + (2 * uint64_t{S} + R * Wp + R + 4) * SB <=
            device->allocator()->get_bank_size(BufferType::L1),
        "max_pool2d_cascade: a {}x{}x{} image does not fit in L1",
        N,
        H,
        W);
    add_cb(cb_src, P, tile_bytes);
    add_cb(cb_buf, 2 * S, SB);
    add_cb(cb_ninf, R * Wp + R, SB);
    add_cb(cb_go, 2, SB);
    add_cb(cb_done, 2, SB);

    const std::string dir = "ttnn/cpp/ttnn/operations/pool/generic/device/kernels/";
    std::vector<uint32_t> dm_ct = {cb_src, cb_buf, cb_ninf, cb_go, cb_done, Mt, N, H, W, R, S, args.num_pools,
                                   src_wt, args.input_channel_offset / 16, dst_wt, args.output_channel_offset / 16, G};
    TensorAccessorArgs(*input.buffer()).append_to(dm_ct);
    TensorAccessorArgs(*output.buffer()).append_to(dm_ct);

    KernelDescriptor dm;
    dm.kernel_source = dir + "dataflow/max_pool_cascade.cpp";
    dm.core_ranges = all_cores;
    dm.compile_time_args = dm_ct;
    dm.config = ReaderConfigDescriptor{};
    KernelDescriptor compute;
    compute.kernel_source = dir + "compute/max_pool_cascade.cpp";
    compute.core_ranges = all_cores;
    compute.compile_time_args = {cb_buf, cb_go, cb_done, T, 2 * args.num_pools, R, Wp, S};
    compute.config = ComputeConfigDescriptor{};

    for (uint32_t k = 0; k < ncores; ++k) {
        const uint32_t g0 = k * G / ncores, g1 = (k + 1) * G / ncores;
        dm.emplace_runtime_args(cores[k], {input.buffer(), output.buffer(), g0, g1});
        compute.runtime_args.emplace_back(cores[k], std::vector<uint32_t>{(g1 - g0) * 2 * args.num_pools});
    }
    desc.kernels.push_back(std::move(dm));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
