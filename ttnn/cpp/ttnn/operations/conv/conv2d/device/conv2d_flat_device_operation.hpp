// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// One or more convs ("steps"), run one after the other by a single program.  A step may read what earlier ones wrote,
// except that its weights and bias, which are read while the step before it runs, must not be that one's output.
// Or some of them side by side, each on some rows of the grid (Conv2dFlatStep::beside_previous): those must not depend
// on each other.
//
// A step is a 1x1 conv2d, or a 3x3 one with padding 1, stride 1 or 2 (even H, W) and a single image (1x1: H * W may
// span several), bf16 DRAM-interleaved TILE to DRAM-interleaved TILE, without sharding, halo exchange or per-pixel
// window assembly: see kernels/flat_conv_common.hpp.  The cores split the output by tile rows and, for small images,
// also by channels.  Input, residual and output may be channel windows of wider tensors.  ttnn::conv2d uses this op
// where it applies (try_conv2d_flat), one step per program, or several in a conv2d sequence
// (ttnn::begin_conv2d_sequence).
//
// Or a nearest upsample (kernel == CONV2D_FLAT_UPSAMPLE) of a tile-aligned channel window, so that one between two
// convs does not split the program (ttnn::upsample_tiled).
constexpr uint32_t CONV2D_FLAT_UPSAMPLE = 2;
struct Conv2dFlatStep {
    uint32_t input_height = 0;
    uint32_t input_width = 0;
    uint32_t kernel = 3;  // 1 or 3, or CONV2D_FLAT_UPSAMPLE
    uint32_t stride = 1;  // upsample: vertical scale
    uint32_t scale_w = 1;  // upsample: horizontal scale
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t input_channel_offset = 0;     // multiple of 16
    uint32_t residual_channel_offset = 0;  // multiple of 16
    uint32_t output_channel_offset = 0;    // multiple of 32
    uint32_t groups = 1;                   // channel groups (Conv2dFlatLayout::groups)
    uint32_t chunk_rows = 0;               // output tile rows whose activations are held in L1 at a time
    uint32_t fidelity_phases = 4;          // of the compute config; for conv2d_flat_layout()
    // Runs at the same time as the step before it, on other cores: grid rows [first_grid_row, + grid_rows).
    bool beside_previous = false;
    uint32_t first_grid_row = 0;
    uint32_t grid_rows = 0;  // 0: all
    std::optional<ttnn::operations::unary::UnaryWithParam> activation;
    // Indices into Conv2dFlatInputs::tensors.
    uint32_t input = 0;
    uint32_t weights = 0;            // conv2d_flat_weights_shape(): row (y, x, input channel), column output channel
    std::optional<uint32_t> bias;      // [1, 1, 32, out_channels]: every row the bias
    std::optional<uint32_t> residual;
    uint32_t output = 0;
};

inline bool same_activation(
    const ttnn::operations::unary::UnaryWithParam& a, const ttnn::operations::unary::UnaryWithParam& b) {
    return a.op_type == b.op_type && a.params == b.params;
}

struct Conv2dFlatParams {
    std::vector<Conv2dFlatStep> steps;  // at most one kind of activation among them
    DeviceComputeKernelConfig compute_kernel_config;
};

struct Conv2dFlatInputs {
    std::vector<Tensor> tensors;  // each tensor of the steps once
};

// Limits of a program: runtime arguments (24 words per step; a kernel may have 4096, and they take room in the kernel
// config buffer, too), and kernels that fit in that buffer.  Steps that differ only in tensors, their widths, channel
// offsets of whole tiles and the like share their code; every other one adds up to 13 KB (3x3) or 6 KB (1x1), usually
// less: here 2 units or 1.  A YOLO C2f block takes 6, or 4 without a residual.  11 units are tried in the usual 69 KB;
// a device opened with a smaller worker_l1_size has a larger buffer.  If the kernels do not fit after all, ttnn::conv2d
// leaves steps to the next program.
constexpr uint32_t CONV2D_FLAT_MAX_STEPS = 48;
uint32_t conv2d_flat_max_code(tt::tt_metal::distributed::MeshDevice* device);
uint32_t conv2d_flat_code(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);
// L1 of the program: with several steps, two sets of weights.
uint64_t conv2d_flat_l1_bytes(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);

// What the kernels can do on a chip.
struct Conv2dFlatFeatures {
    // While the math engine goes on multiplying, on the pack thread:
    bool packer_activation = false;  // kernels/flat_conv_silu.hpp; not if the math engine adds a residual after it
    bool packer_residual = false;    // the packer adds the output to the residual in L1
    // Multiply the activations of a 3x3 conv as planes of 16 channels, kernels/flat_conv_planes.hpp, without tilizing
    // them.
    bool planes = false;
    // Where only half of a tile's channels are in use, multiply just those, kernels/flat_conv_math.hpp.
    bool half_tiles = false;
    // Split the output between the cores in units of 16 pixels: half a row of tiles.
    bool half_rows = false;
};
Conv2dFlatFeatures conv2d_flat_features(
    tt::ARCH arch, const std::optional<ttnn::operations::unary::UnaryWithParam>& activation);

// How the work is split, and the L1 it takes.
struct Conv2dFlatLayout {
    struct Core {
        uint32_t group = 0;     // output tile columns [group * cols, + cols)
        uint32_t index = 0;     // within the group
        int32_t f0 = 0;         // the FlatGeometry of flat_conv_common.hpp
        uint32_t v0 = 0, nv = 0, first = 0, end = 0;
        int32_t i0 = 0;
        uint32_t in = 0;
        // The order of its subblocks: rows of the first one, whether those are its last rows; then the others from the
        // top, at the end the rows that are left over.
        uint32_t first_rows = 1;
        bool last_rows_first = false;
        // The output tile rows [first / 2, end / 2 rounded up).
        uint32_t tile_rows() const { return (end + 1) / 2 - first / 2; }
    };
    std::vector<Core> cores;  // of the step's grid rows, row by row
    uint32_t groups = 1, group_grid_rows = 1, group_cores = 1;
    uint32_t ct = 0;             // activation width in tiles, over the whole (tile-aligned) input window
    uint32_t cols = 0;           // output tile columns per core
    uint32_t face_rows = 0;      // most output rows of faces (16 pixels) per core
    uint32_t rows = 0;           // most output tile rows per core, whole or half ones
    uint32_t chunk_rows = 0;
    uint32_t subblock_h = 1, subblock_w = 1;  // output tiles that are multiplied, then packed, together
    bool residual_in_output = false;          // the residual is read into CB_OUT, and the packer adds the output to it
    uint64_t multiply_clks = 0;  // estimate for the busiest core on silicon, activation and packing included
    bool in_planes = false;      // Conv2dFlatFeatures::planes
    uint32_t f_bytes = 0, image_bytes = 0;
    // In the order of FlatCb in kernels/flat_conv_args.hpp.
    uint32_t cb_src_tiles = 0, cb_f_tiles = 0, cb_ready_tiles = 0, cb_act_tiles = 0, cb_weights_tiles = 0;
    uint32_t cb_bias_tiles = 0, cb_residual_tiles = 0, cb_out_tiles = 0;
    uint64_t l1_bytes = 0;
    // Of which for weights and bias.  Steps, and those side by side, share both parts, each as large as the largest.
    uint64_t weights_bytes() const {
        return uint64_t{cb_weights_tiles + cb_bias_tiles} * tt::constants::TILE_HW * sizeof(uint16_t);
    }
};
// Of the step's tensors only whether there is a residual matters.  chunk_rows 0: all rows of a core.
Conv2dFlatLayout conv2d_flat_layout(CoreCoord grid, const Conv2dFlatStep& step, Conv2dFlatFeatures features);
// A rough cycle count on silicon, for choosing between layouts: every group reads the whole input, but more groups
// leave fewer multiplications per core.
struct Conv2dFlatCycles {
    uint64_t dram = 0;  // to read the input, all cores together, at the most the DRAM can do
    uint64_t core = 0;  // the busiest core, to read its part of it
    uint64_t multiply = 0;
    uint64_t total() const { return std::max(dram, core) + multiply; }
};
Conv2dFlatCycles conv2d_flat_cycles(const Conv2dFlatLayout& layout, tt::ARCH arch);
// Sets the groups and chunk_rows of a conv to those that look fastest on silicon among those that fit, and returns the
// layout; none if nothing does.  They hold as many activation rows in L1 as fit.  Both from a fixed budget, 3/4 of L1
// or else all of it, so that they do not depend on what else is allocated; only if the free L1 is even smaller, use
// shorter chunks.
std::optional<Conv2dFlatLayout> conv2d_flat_choose_layout(
    tt::tt_metal::distributed::MeshDevice* device, Conv2dFlatStep& step, uint64_t l1_size, uint64_t l1_free);

// Of any two steps, whether their order matters.  Empty: they have to stay as they are.
using Conv2dFlatConflicts = std::vector<std::vector<uint32_t>>;
Conv2dFlatConflicts conv2d_flat_conflicts(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);
// The steps, each with its index, in an order and on cores that let those run side by side that do not depend on each
// other, where that looks faster (conv2d_flat_schedule.cpp).
std::vector<std::pair<uint32_t, Conv2dFlatStep>> conv2d_flat_schedule(
    const Conv2dFlatParams& params,
    const Conv2dFlatInputs& tensors,
    const Conv2dFlatConflicts& conflicts,
    uint64_t l1_size,
    uint64_t l1_free);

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
    // The caller has labelled the outputs of all steps.
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t& args, const tensor_args_t& tensors);
};

// Returns the output of the last step.
ttnn::Tensor conv2d_flat(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);

}  // namespace ttnn::prim
