// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Nearest upsample of a TILE [1, 1, N*H*W, C] tensor straight into a TILE [1, 1, N*Ho*Wo, C] tensor (both
// interleaved), replacing untilize -> upsample -> tilize (YOLOv8 neck, ttsim, 20 cores: 10x10x256 x2 5,632 ->
// 2,060 clocks, 20x20x128 x2 8,448 -> 2,832; bit-identical).  Each core takes a run of output tile rows:
//   reader : reads the input tile rows those outputs come from
//   compute: untilizes them, then tilizes the gathered output rows
//   writer : gathers each output row (one C-wide stick) from the untilized input, then writes the output tiles

#include "ttnn/operations/pool/upsample/device/upsample_tiled_device_operation.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

tt::tt_metal::ProgramDescriptor UpsampleTiledProgramFactory::create_descriptor(
    const UpsampleTiledParams& args, const UpsampleTiledInputs& tensors, Tensor& output) {
    const Tensor& input = tensors.input;
    const uint32_t N = args.nhw[0], H = args.nhw[1], W = args.nhw[2];
    const uint32_t sh = args.scale[0], sw = args.scale[1];
    const uint32_t Ho = H * sh, Wo = W * sw;
    const uint32_t C = args.channels;
    const uint32_t Ct = C / tt::constants::TILE_WIDTH;
    const uint32_t src_wt = input.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t src_c0 = args.input_channel_offset / tt::constants::TILE_WIDTH;
    const uint32_t dst_wt = output.padded_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t dst_c0 = args.output_channel_offset / tt::constants::TILE_WIDTH;
    const uint32_t total_out = N * Ho * Wo;
    const uint32_t out_tile_rows = tt::div_up(total_out, tt::constants::TILE_HEIGHT);

    auto in_pixel = [&](uint32_t r) {
        const uint32_t n = r / (Ho * Wo), rem = r % (Ho * Wo);
        return n * H * W + (rem / Wo / sh) * W + (rem % Wo) / sw;
    };

    auto* device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t ncores = std::min<uint32_t>(grid.x * grid.y, out_tile_rows);
    const auto cores = grid_to_cores(ncores, grid.x, grid.y, true);
    CoreRangeSet all_cores = num_cores_to_corerangeset(ncores, grid, true);

    struct Work {
        uint32_t t0, nt, i0, ni;
    };
    std::vector<Work> work;
    uint32_t max_ni = 0;
    for (uint32_t k = 0; k < ncores; ++k) {
        const uint32_t t0 = k * out_tile_rows / ncores, t1 = (k + 1) * out_tile_rows / ncores;
        // Not monotonic: each output image row restarts at the start of its input row.
        uint32_t lo = UINT32_MAX, hi = 0;
        for (uint32_t r = t0 * 32; r < std::min(t1 * 32, total_out); ++r) {
            lo = std::min(lo, in_pixel(r));
            hi = std::max(hi, in_pixel(r));
        }
        work.push_back({t0, t1 - t0, lo / 32, hi / 32 - lo / 32 + 1});
        max_ni = std::max(max_ni, hi / 32 - lo / 32 + 1);
    }

    const tt::DataFormat df = datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_bytes = tt::tile_size(df);
    constexpr uint32_t cb_in = 0, cb_rm = 1, cb_g = 2, cb_out = 16;
    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t id, uint32_t pages) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id), .data_format = df, .page_size = tile_bytes}}},
        });
    };
    // The allocator does not guard L1_SMALL (persistent config tensors of other programs) against circular buffers.
    TT_FATAL(
        uint64_t{max_ni + 6} * Ct * tile_bytes <= device->allocator()->get_bank_size(BufferType::L1),
        "upsample_tiled: {} input tile rows of {} tiles per core do not fit in L1",
        max_ni,
        Ct);
    add_cb(cb_in, 2 * Ct);
    add_cb(cb_rm, max_ni * Ct);
    add_cb(cb_g, 2 * Ct);
    add_cb(cb_out, 2 * Ct);

    const std::string dir = "ttnn/cpp/ttnn/operations/pool/upsample/device/kernels/";
    std::vector<uint32_t> reader_ct = {cb_in, Ct, src_wt, src_c0};
    TensorAccessorArgs(*input.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct = {cb_rm, cb_g, cb_out, Ct, C * 2, total_out, N, H, W, Ho, Wo, sh, sw, dst_wt, dst_c0};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    KernelDescriptor reader;
    reader.kernel_source = dir + "dataflow/reader_upsample_tiled.cpp";
    reader.core_ranges = all_cores;
    reader.compile_time_args = reader_ct;
    reader.config = ReaderConfigDescriptor{};
    KernelDescriptor writer;
    writer.kernel_source = dir + "dataflow/writer_upsample_tiled.cpp";
    writer.core_ranges = all_cores;
    writer.compile_time_args = writer_ct;
    writer.config = WriterConfigDescriptor{};
    KernelDescriptor compute;
    compute.kernel_source = dir + "compute/upsample_tiled.cpp";
    compute.core_ranges = all_cores;
    compute.compile_time_args = {cb_in, cb_rm, cb_g, cb_out, Ct};
    compute.config = ComputeConfigDescriptor{};

    for (uint32_t k = 0; k < ncores; ++k) {
        const auto& w = work[k];
        reader.emplace_runtime_args(cores[k], {input.buffer(), w.i0, w.ni});
        writer.emplace_runtime_args(cores[k], {output.buffer(), w.t0, w.nt, w.i0, w.ni});
        compute.runtime_args.emplace_back(cores[k], std::vector<uint32_t>{w.ni, w.nt});
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
