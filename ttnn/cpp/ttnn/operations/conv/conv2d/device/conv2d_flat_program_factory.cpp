// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <algorithm>
#include <map>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
constexpr uint32_t FLAT_TILE_BYTES = 2048;
constexpr uint32_t FLAT_DST_TILES = 8;
constexpr uint32_t FLAT_MAX_WEIGHT_SLICES = 8;

int32_t floor_div(int32_t a, int32_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
int32_t ceil_div(int32_t a, int32_t b) { return -floor_div(-a, b); }
}  // namespace

Conv2dFlatLayout conv2d_flat_layout(
    CoreCoord grid,
    uint32_t input_height,
    uint32_t input_width,
    uint32_t kernel,
    uint32_t stride,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t input_channel_offset,
    bool has_residual,
    uint32_t groups,
    uint32_t chunk_rows) {
    constexpr int32_t T = tt::constants::TILE_HEIGHT;
    const int32_t H = input_height, W = input_width, OH = H / stride, OW = W / stride;
    const uint32_t in_tile_rows = tt::div_up(H * W, T), out_tile_rows = tt::div_up(OH * OW, T);
    const uint32_t kt = tt::div_up(out_channels, tt::constants::TILE_WIDTH);

    Conv2dFlatLayout l;
    l.ct = tt::div_up(input_channel_offset % tt::constants::TILE_WIDTH + in_channels, tt::constants::TILE_WIDTH);
    // Channel groups are whole grid rows, so that the weights of a group are one multicast rectangle.
    TT_FATAL(groups > 0 && groups <= grid.y && kt % groups == 0, "conv2d_flat: {} channel groups", groups);
    l.groups = groups;
    l.group_grid_rows = grid.y / groups;
    l.group_cores = l.group_grid_rows * grid.x;
    l.cols = kt / l.groups;
    l.rows = tt::div_up(out_tile_rows, l.group_cores);
    l.all_cores = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, l.groups * l.group_grid_rows - 1}));
    for (uint32_t w = 1; w <= std::min(l.cols, FLAT_DST_TILES); ++w) {
        if (l.cols % w == 0) {
            l.subblock_w = w;
        }
    }
    l.subblock_h = std::min(FLAT_DST_TILES / l.subblock_w, l.rows);
    l.chunk_rows = chunk_rows == 0 ? l.rows : std::min(chunk_rows, l.rows);

    uint32_t f_rows = 0, image_rows = 0;  // pixels of F; output rows of an image (stride 2)
    for (uint32_t g = 0; g < l.groups; ++g) {
        for (uint32_t i = 0; i < l.group_cores; ++i) {
            Conv2dFlatLayout::Core c;
            c.coord = CoreCoord(i % grid.x, g * l.group_grid_rows + i / grid.x);
            c.group = g;
            c.index = i;
            c.t0 = std::min(i * l.rows, out_tile_rows);
            c.nt = std::min(l.rows, out_tile_rows - c.t0);
            if (c.nt > 0) {
                const int32_t p0 = c.t0 * T, p1 = (c.t0 + c.nt) * T;
                if (kernel == 1) {
                    c.v0 = c.t0;
                    c.nv = c.nt;
                } else if (stride == 1) {
                    c.f0 = floor_div(p0 - W - 1, T) * T;
                    const int32_t f1 = ceil_div(p1 + W + 1, T) * T;
                    c.v0 = std::max(c.f0, 0) / T;
                    c.nv = std::min<uint32_t>(f1 / T, in_tile_rows) - c.v0;
                    f_rows = std::max<uint32_t>(f_rows, f1 - c.f0);
                } else {
                    c.i0 = floor_div(p0 - OW - 1, OW);
                    const int32_t i1 = ceil_div(p1, OW);
                    c.in = i1 - c.i0;
                    c.v0 = std::max(c.i0, 0) * 2 * W / T;
                    c.nv = tt::div_up(std::min(i1, OH) * 2 * W, T) - c.v0;
                    c.f0 = c.v0 * T;
                    f_rows = std::max(f_rows, c.nv * T);
                    image_rows = std::max(image_rows, c.in);
                }
                if (kernel == 3) {
                    l.cb_src_tiles = std::max(l.cb_src_tiles, std::min(c.nv, 8u) * l.ct);
                }
            }
            l.cores.push_back(c);
        }
    }
    const uint32_t stick = l.ct * 64;
    const uint32_t act_width = (kernel == 1 ? 1 : (stride == 1 ? 9 : 12)) * l.ct;
    if (kernel == 1) {
        // no images
    } else if (stride == 1) {
        l.image_bytes = f_rows * stick;
        l.cb_f_tiles = 3 * l.image_bytes / FLAT_TILE_BYTES;
    } else {
        l.f_bytes = f_rows * stick;
        l.image_bytes = image_rows * W * stick;
        l.cb_f_tiles = tt::div_up(l.f_bytes + 4 * l.image_bytes, FLAT_TILE_BYTES);
    }
    l.cb_act_tiles = l.chunk_rows * act_width;
    l.cb_weights_tiles = kernel * kernel * l.ct * l.cols;
    l.cb_out_tiles = l.chunk_rows * l.cols;
    l.l1_bytes = static_cast<uint64_t>(FLAT_TILE_BYTES) *
                 (l.cb_src_tiles + l.cb_f_tiles + 2 + l.cb_act_tiles + l.cb_weights_tiles + l.cols + l.cb_out_tiles +
                  (has_residual ? l.rows * l.cols : 0));
    return l;
}

std::vector<uint32_t> conv2d_flat_group_counts(CoreCoord grid, uint32_t out_channels) {
    const uint32_t kt = tt::div_up(out_channels, tt::constants::TILE_WIDTH);
    std::vector<uint32_t> counts;
    for (uint32_t groups = 1; groups <= std::min<uint32_t>(grid.y, kt); ++groups) {
        if (kt % groups == 0) {
            counts.push_back(groups);
        }
    }
    return counts;
}

uint64_t conv2d_flat_cycles(const Conv2dFlatLayout& l, uint32_t kernel, tt::ARCH arch, uint32_t fidelity_phases) {
    // Peak DRAM bytes per clock of the chip, one tile through a core's NoC port, one DRAM round trip.
    const uint64_t dram_bytes_per_clk = arch == tt::ARCH::BLACKHOLE ? 380 : 288;
    constexpr uint64_t TILE_CLKS = 32, ROUND_TRIP_CLKS = 700, READ_ROWS = 4;
    uint64_t rows_read = 0, most_rows_read = 0;
    for (const auto& c : l.cores) {
        rows_read += c.nv;
        most_rows_read = std::max<uint64_t>(most_rows_read, c.nv);
    }
    const uint64_t read = std::max(
        rows_read * l.ct * FLAT_TILE_BYTES / dram_bytes_per_clk,
        tt::div_up(most_rows_read, READ_ROWS) * ROUND_TRIP_CLKS + most_rows_read * l.ct * TILE_CLKS);
    const uint64_t multiply = uint64_t{kernel} * kernel * l.ct * l.rows * l.cols * 16 * fidelity_phases;
    return read + multiply;
}

ProgramDescriptor Conv2dFlatProgramFactory::create_descriptor(
    const Conv2dFlatParams& args, const Conv2dFlatInputs& tensors, Tensor& output) {
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    auto* device = tensors.input.device();
    const bool has_bias = tensors.bias.has_value(), has_residual = tensors.residual.has_value();
    const auto l = conv2d_flat_layout(
        device->compute_with_storage_grid_size(),
        args.input_height,
        args.input_width,
        args.kernel,
        args.stride,
        args.in_channels,
        args.out_channels,
        args.input_channel_offset,
        has_residual,
        args.groups,
        args.chunk_rows);
    const uint32_t kt = l.groups * l.cols;
    const uint32_t slices = std::min({l.group_cores, args.kernel * args.kernel * l.ct, FLAT_MAX_WEIGHT_SLICES});

    enum : uint32_t { SRC, F, READY_READER, READY_WRITER, ACT, WEIGHTS, BIAS, RESIDUAL, OUT };
    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t id, uint32_t tiles) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = tiles * FLAT_TILE_BYTES,
            .core_ranges = l.all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id),
                .data_format = tt::DataFormat::Float16_b,
                .page_size = FLAT_TILE_BYTES}}},
        });
    };
    if (args.kernel == 3) {
        add_cb(SRC, l.cb_src_tiles);
        add_cb(F, l.cb_f_tiles);
        add_cb(READY_READER, 1);
        add_cb(READY_WRITER, 1);
    }
    add_cb(ACT, l.cb_act_tiles);
    add_cb(WEIGHTS, l.cb_weights_tiles);
    if (has_bias) {
        add_cb(BIAS, l.cols);
    }
    if (has_residual) {
        add_cb(RESIDUAL, l.rows * l.cols);
    }
    add_cb(OUT, l.cb_out_tiles);
    for (uint32_t s = 0; s < slices; ++s) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = s, .core_ranges = l.all_cores, .initial_value = 0});
    }

    const std::string dir = "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/";
    const std::vector<uint32_t> common = {
        args.stride, l.ct, args.input_height, args.input_width, l.f_bytes, l.image_bytes, args.kernel};
    const uint32_t first_half = args.input_channel_offset % TW;
    const Tensor& residual = has_residual ? *tensors.residual : tensors.input;
    const Tensor& bias = has_bias ? *tensors.bias : tensors.weights;

    std::vector<uint32_t> reader_ct = common;
    reader_ct.insert(
        reader_ct.end(),
        {args.kernel == 1 ? ACT : SRC,
         F,
         READY_READER,
         RESIDUAL,
         tensors.input.padded_shape()[-1] / TW,
         args.input_channel_offset / TW,
         first_half != 0,
         (first_half + args.in_channels) % TW != 0,
         has_residual ? residual.padded_shape()[-1] / TW : 0,
         args.residual_channel_offset / 16,
         tt::div_up(args.out_channels, 16),
         l.cols,
         l.rows,
         (args.kernel == 1 ? l.cb_act_tiles : l.cb_src_tiles) / l.ct});
    TensorAccessorArgs(*tensors.input.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*residual.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = common;
    writer_ct.insert(
        writer_ct.end(),
        {F,
         READY_WRITER,
         WEIGHTS,
         BIAS,
         OUT,
         kt,
         l.cols,
         output.padded_shape()[-1] / TW,
         args.output_channel_offset / TW,
         l.subblock_h,
         l.subblock_w,
         l.chunk_rows,
         slices,
         has_bias});
    TensorAccessorArgs(*tensors.weights.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*bias.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = common;
    compute_ct.insert(
        compute_ct.end(),
        {SRC,
         F,
         READY_READER,
         READY_WRITER,
         ACT,
         WEIGHTS,
         BIAS,
         RESIDUAL,
         OUT,
         l.cols,
         l.subblock_h,
         l.subblock_w,
         l.chunk_rows,
         has_bias,
         has_residual ? l.rows * l.cols : 0});

    KernelDescriptor reader;
    reader.kernel_source = dir + "flat_conv_reader.cpp";
    reader.core_ranges = l.all_cores;
    reader.compile_time_args = reader_ct;
    const NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch())};
    KernelDescriptor writer;
    writer.kernel_source = dir + "flat_conv_writer.cpp";
    writer.core_ranges = l.all_cores;
    writer.compile_time_args = writer_ct;
    writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = writer_noc};
    KernelDescriptor compute;
    compute.kernel_source = dir + "flat_conv_compute.cpp";
    compute.core_ranges = l.all_cores;
    compute.compile_time_args = compute_ct;
    std::map<std::string, std::string> defines;
    if (args.activation.has_value()) {
        defines = ttnn::operations::unary::utils::get_defines(
            args.activation->op_type, args.activation->params, "ACTIVATION", "i", DataType::BFLOAT16);
    }
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device->arch(),
        l.all_cores.num_cores(),
        defines,
        ttnn::get_throttle_level(args.compute_kernel_config));
    for (const auto& [name, value] : defines) {
        compute.defines.emplace_back(name, value);
    }
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    // Like the sharded conv, math_approx_mode is left at its default.
    compute.config = ComputeConfigDescriptor{.math_fidelity = math_fidelity};

    for (const auto& c : l.cores) {
        const std::vector<uint32_t> geometry = {
            static_cast<uint32_t>(c.f0), c.v0, c.nv, c.t0, c.nt, static_cast<uint32_t>(c.i0), c.in};
        const uint32_t k0 = c.group * l.cols;
        const uint32_t y0 = c.group * l.group_grid_rows;
        auto start = device->worker_core_from_logical_core(CoreCoord(0, y0));
        auto end = device->worker_core_from_logical_core(
            CoreCoord(device->compute_with_storage_grid_size().x - 1, y0 + l.group_grid_rows - 1));
        if (writer_noc == NOC::NOC_1) {
            std::swap(start, end);  // NOC 1 runs from the bottom-right to the top-left core
        }
        KernelDescriptor::RTArgList r, w;
        for (uint32_t v : geometry) {
            r.push_back(v);
            w.push_back(v);
        }
        r.push_back(tensors.input.buffer());
        r.push_back(residual.buffer());
        r.push_back(k0);
        w.push_back(tensors.weights.buffer());
        w.push_back(bias.buffer());
        w.push_back(output.buffer());
        for (uint32_t v :
             {k0,
              c.index,
              l.group_cores - 1,
              static_cast<uint32_t>(start.x),
              static_cast<uint32_t>(start.y),
              static_cast<uint32_t>(end.x),
              static_cast<uint32_t>(end.y)}) {
            w.push_back(v);
        }
        reader.emplace_runtime_args(c.coord, r);
        writer.emplace_runtime_args(c.coord, w);
        compute.runtime_args.emplace_back(c.coord, geometry);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
