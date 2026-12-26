// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Chained max pools as one row pass and one column pass per pool, each straight from the input with a larger window
// (see kernels/compute/max_pool_windows.cpp).  A core makes some pools of some 16-channel groups.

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

namespace {
constexpr uint32_t FACE_PIXELS = tt::constants::FACE_HEIGHT;
constexpr uint32_t PIXEL_BYTES = tt::constants::FACE_WIDTH * 2;  // 16 bf16 channels
}  // namespace

uint32_t max_pool_windows_at_once(const MaxPoolCascadeParams& args, IDevice* device) {
    const uint32_t H = args.nhw[1], W = args.nhw[2];
    // The unpacker counts pixels and lines with 8 bits.
    if (device->arch() != tt::ARCH::BLACKHOLE || std::max(H, W) > 255) {
        return 0;
    }
    // A window is as large as the image at most, and has to fit in one of the four blocks of SrcA.
    const uint64_t window = uint64_t{args.num_pools} * (args.kernel - 1) + 1;
    if (std::min<uint64_t>(window, std::max(H, W)) > FACE_PIXELS) {
        return 0;
    }
    const uint64_t pixels = uint64_t{args.nhw[0]} * H * W, l1 = device->allocator()->get_bank_size(BufferType::L1);
    for (const uint32_t pools : {args.num_pools, 1u}) {
        // The input, and the transposed and the finished planes of `pools` pools.
        if ((tt::round_up(pixels, FACE_PIXELS) + 2 * pools * pixels + 1) * PIXEL_BYTES <= l1) {
            return pools;
        }
    }
    return 0;
}

ProgramDescriptor MaxPoolWindowsProgramFactory::create_descriptor(
    const MaxPoolCascadeParams& args, const MaxPoolCascadeInputs& tensors, Tensor& output) {
    const Tensor& input = tensors.input;
    const auto [N, H, W] = args.nhw;
    const uint32_t pixels = N * H * W, faces = tt::div_up(pixels, FACE_PIXELS);
    const uint32_t groups = args.channels / 16, pools = args.num_pools;
    const uint32_t src_wt = input.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t dst_wt = output.padded_shape()[-1] / tt::constants::TILE_WIDTH;

    auto* device = input.device();
    const uint32_t at_once = max_pool_windows_at_once(args, device);
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t jobs = groups * pools;
    const uint32_t ncores = std::min<uint32_t>(grid.x * grid.y, jobs);
    const auto cores = grid_to_cores(ncores, grid.x, grid.y, true);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(ncores, grid, true);

    const tt::DataFormat df = datatype_to_dataformat_converter(input.dtype());
    constexpr uint32_t cb_in = 0, cb_ones = 1, cb_mid = 2, cb_out = 3;
    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t id, uint32_t pages, uint32_t page_bytes) {
        desc.cbs.push_back(
            CBDescriptor{
                .total_size = pages * page_bytes,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(id), .data_format = df, .page_size = page_bytes}}},
            });
    };
    add_cb(cb_in, 1, faces * FACE_PIXELS * PIXEL_BYTES);
    add_cb(cb_ones, 1, PIXEL_BYTES);
    add_cb(cb_mid, at_once * N, H * W * PIXEL_BYTES);
    add_cb(cb_out, at_once * N, H * W * PIXEL_BYTES);

    const std::string dir = "ttnn/cpp/ttnn/operations/pool/generic/device/kernels/";
    KernelDescriptor reader;
    reader.kernel_source = dir + "dataflow/reader_max_pool_windows.cpp";
    reader.core_ranges = all_cores;
    reader.compile_time_args = {cb_in, faces, src_wt, args.input_channel_offset / 16, pools};
    TensorAccessorArgs(*input.buffer()).append_to(reader.compile_time_args);
    reader.config = ReaderConfigDescriptor{};
    KernelDescriptor writer;
    writer.kernel_source = dir + "dataflow/writer_max_pool_windows.cpp";
    writer.core_ranges = all_cores;
    writer.compile_time_args = {cb_out, cb_ones, N, pixels, dst_wt, args.output_channel_offset / 16, groups, pools};
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    writer.config = WriterConfigDescriptor{};
    KernelDescriptor compute;
    compute.kernel_source = dir + "compute/max_pool_windows.cpp";
    compute.core_ranges = all_cores;
    compute.compile_time_args = {cb_in, cb_ones, cb_mid, cb_out, N, H, W, args.kernel / 2, pools, at_once};
    compute.config = ComputeConfigDescriptor{};

    for (uint32_t k = 0; k < ncores; ++k) {
        const uint32_t begin = k * jobs / ncores, end = (k + 1) * jobs / ncores;
        reader.emplace_runtime_args(cores[k], {input.buffer(), begin, end});
        writer.emplace_runtime_args(cores[k], {output.buffer(), begin, end});
        compute.runtime_args.emplace_back(cores[k], std::vector<uint32_t>{begin, end});
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
