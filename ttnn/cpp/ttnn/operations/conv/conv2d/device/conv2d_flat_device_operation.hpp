// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// 1x1 conv2d, and 3x3 conv2d with padding 1 and stride 1 or 2 (even H, W), of one image (1x1: H * W may span several),
// DRAM-interleaved TILE to DRAM-interleaved TILE, without sharding, halo exchange or per-pixel window assembly: see kernels/flat_conv_common.hpp.  The cores
// split the output by tile rows and, for small images, also by channels.  Input, residual and output may be channel
// windows of wider tensors.  ttnn::conv2d uses it where it applies (try_conv2d_flat).
struct Conv2dFlatParams {
    uint32_t input_height = 0;
    uint32_t input_width = 0;
    uint32_t kernel = 3;  // 1 or 3
    uint32_t stride = 1;
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t input_channel_offset = 0;     // multiple of 16
    uint32_t residual_channel_offset = 0;  // multiple of 16
    uint32_t output_channel_offset = 0;    // multiple of 32
    uint32_t groups = 1;                   // channel groups (Conv2dFlatLayout::groups)
    uint32_t chunk_rows = 0;               // output tile rows whose activations are held in L1 at a time
    std::optional<ttnn::operations::unary::UnaryWithParam> activation;
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
};

struct Conv2dFlatInputs {
    Tensor input;
    Tensor weights;  // conv2d_flat_weights_shape(): row (y, x, input channel), column output channel
    std::optional<Tensor> bias;  // [1, 1, 32, out_channels]: every row the bias
    std::optional<Tensor> residual;
    std::optional<Tensor> output;
};

// How the work is split, and the L1 it takes.
struct Conv2dFlatLayout {
    struct Core {
        CoreCoord coord;
        uint32_t group = 0;     // output tile columns [group * cols, + cols)
        uint32_t index = 0;     // within the group
        int32_t f0 = 0;         // the FlatGeometry of flat_conv_common.hpp
        uint32_t v0 = 0, nv = 0, t0 = 0, nt = 0;
        int32_t i0 = 0;
        uint32_t in = 0;
    };
    std::vector<Core> cores;
    CoreRangeSet all_cores;
    uint32_t groups = 1, group_grid_rows = 1, group_cores = 1;
    uint32_t ct = 0;             // activation width in tiles, over the whole (tile-aligned) input window
    uint32_t cols = 0;           // output tile columns per core
    uint32_t rows = 0;           // most output tile rows per core
    uint32_t chunk_rows = 0;
    uint32_t subblock_h = 1, subblock_w = 1;
    uint32_t f_bytes = 0, image_bytes = 0;
    uint32_t cb_src_tiles = 0, cb_f_tiles = 0, cb_act_tiles = 0, cb_weights_tiles = 0, cb_out_tiles = 0;
    uint64_t l1_bytes = 0;
};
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
    uint32_t chunk_rows);  // 0: all rows of a core
// The numbers of channel groups the grid and the output allow (always 1).
std::vector<uint32_t> conv2d_flat_group_counts(CoreCoord grid, uint32_t out_channels);
// A rough cycle count on silicon, for choosing between layouts: every group reads the whole input, but more groups
// leave fewer multiplications per core.
uint64_t conv2d_flat_cycles(const Conv2dFlatLayout& layout, uint32_t kernel, tt::ARCH arch, uint32_t fidelity_phases);

// [1, 9, C, K] ([1, 1, C, K] for a 1x1 conv, as a matmul would take them), or [9, 1, C, K] when the input window starts in the middle of a tile; C is the width of the
// tile-aligned input window (the channels outside the window have zero weights).
ttnn::Shape conv2d_flat_weights_shape(
    uint32_t kernel, uint32_t in_channels, uint32_t out_channels, uint32_t input_channel_offset);

struct Conv2dFlatProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const Conv2dFlatParams& args, const Conv2dFlatInputs& tensors, Tensor& output);
};

struct Conv2dFlatOperation {
    using operation_attributes_t = Conv2dFlatParams;
    using tensor_args_t = Conv2dFlatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Conv2dFlatProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Conv2dFlatProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensors);
    static spec_return_value_t compute_output_specs(const operation_attributes_t& args, const tensor_args_t& tensors);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t& tensors);
};

ttnn::Tensor conv2d_flat(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);

}  // namespace ttnn::prim
