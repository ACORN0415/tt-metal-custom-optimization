// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
void validate_flat_conv_tiles(const Tensor& t, bool may_be_in_l1, std::string_view name) {
    const auto& tile = t.tensor_spec().tile();
    TT_FATAL(
        t.layout() == Layout::TILE && t.dtype() == DataType::BFLOAT16 && conv2d_flat_memory(t.memory_config()) &&
            (may_be_in_l1 || t.memory_config().is_dram()) && tile.get_height() == tt::constants::TILE_HEIGHT &&
            tile.get_width() == tt::constants::TILE_WIDTH && !tile.get_transpose_of_faces() &&
            !tile.get_transpose_within_face(),
        "conv2d_flat: the {} must be a bf16 tensor of 32x32 tiles, interleaved in DRAM{}",
        name,
        may_be_in_l1 ? " or L1" : "");
}
void validate_flat_conv_tensor(
    const Tensor& t, uint32_t rows, uint32_t channels_end, std::string_view name, bool may_be_in_l1 = true) {
    validate_flat_conv_tiles(t, may_be_in_l1, name);
    TT_FATAL(
        t.logical_shape().rank() == 4 && t.logical_shape()[0] == 1 && t.logical_shape()[1] == 1 &&
            t.logical_shape()[2] == rows && channels_end <= t.padded_shape()[-1],
        "conv2d_flat: the {} must be [1, 1, {}, C] with C >= {}, got {}",
        name,
        rows,
        channels_end,
        t.logical_shape());
}
}  // namespace

ttnn::Shape conv2d_flat_weights_shape(
    uint32_t kernel, uint32_t in_channels, uint32_t out_channels, uint32_t input_channel_offset) {
    const uint32_t first_half = input_channel_offset % tt::constants::TILE_WIDTH;
    const uint32_t width =
        kernel == 1 ? in_channels : tt::round_up(first_half + in_channels, tt::constants::TILE_WIDTH);
    const uint32_t positions = kernel * kernel;
    return first_half == 0 ? ttnn::Shape({1, positions, width, out_channels})
                           : ttnn::Shape({positions, 1, width, out_channels});
}

namespace {
void validate_flat_conv_step(const Conv2dFlatStep& args, const std::vector<Tensor>& tensors) {
    auto tensor = [&](uint32_t i) -> const Tensor& {
        TT_FATAL(i < tensors.size(), "conv2d_flat: tensor {} of {}", i, tensors.size());
        return tensors[i];
    };
    const Tensor &input = tensor(args.input), &weights = tensor(args.weights), &output = tensor(args.output);
    const uint32_t H = args.input_height, W = args.input_width, s = args.stride;
    auto same_buffer = [](const Tensor& a, const Tensor& b) {
        return conv2d_flat_same_buffer(*a.buffer(), *b.buffer());
    };
    if (args.kernel == CONV2D_FLAT_UPSAMPLE) {
        constexpr uint32_t T = tt::constants::TILE_WIDTH;
        TT_FATAL(
            H > 0 && W > 0 && s > 0 && args.scale_w > 0 && args.groups == 1 && args.in_channels > 0 &&
                args.in_channels == args.out_channels && args.in_channels % T == 0 &&
                args.input_channel_offset % T == 0 && args.output_channel_offset % T == 0 &&
                !args.residual.has_value() && !args.bias.has_value() && !args.activation.has_value(),
            "conv2d_flat: an upsample takes an image, scales, and tile-aligned channel windows, nothing else");
        const uint32_t in_end = args.input_channel_offset + args.in_channels;
        const uint32_t out_end = args.output_channel_offset + args.in_channels;
        validate_flat_conv_tensor(input, H * W, in_end, "input");
        validate_flat_conv_tensor(output, H * s * W * args.scale_w, out_end, "output");
        TT_FATAL(
            !same_buffer(output, input) || in_end <= args.output_channel_offset ||
                out_end <= args.input_channel_offset,
            "conv2d_flat: input and output channel windows of the same tensor must not overlap");
        return;
    }
    TT_FATAL(
        (args.kernel == 1 && H > 0 && W > 0 && s == 1 && args.input_channel_offset % tt::constants::TILE_WIDTH == 0) ||
            (args.kernel == 3 && H > 0 && W > 1 && (s == 1 || (s == 2 && H % 2 == 0 && W % 2 == 0))),
        "conv2d_flat: needs a 1x1 kernel with stride 1 and a tile-aligned input window, or a 3x3 one with stride 1, or "
        "with stride 2 and even height and width");
    TT_FATAL(
        args.in_channels > 0 && args.in_channels % 16 == 0 && args.input_channel_offset % 16 == 0 &&
            args.out_channels > 0 && args.residual_channel_offset % 16 == 0 &&
            args.output_channel_offset % tt::constants::TILE_WIDTH == 0,
        "conv2d_flat: input and residual channel windows must be 16-aligned, output windows tile-aligned");
    const uint32_t out_rows = (H / s) * (W / s);
    const uint32_t out_end = args.output_channel_offset + tt::round_up(args.out_channels, tt::constants::TILE_WIDTH);
    validate_flat_conv_tensor(input, H * W, args.input_channel_offset + args.in_channels, "input");
    const auto weights_shape =
        conv2d_flat_weights_shape(args.kernel, args.in_channels, args.out_channels, args.input_channel_offset);
    validate_flat_conv_tiles(weights, /*may_be_in_l1=*/false, "weights");
    TT_FATAL(
        weights.logical_shape() == weights_shape,
        "conv2d_flat: the weights must be {}, got {}",
        weights_shape,
        weights.logical_shape());
    if (args.bias.has_value()) {
        validate_flat_conv_tensor(
            tensor(*args.bias), tt::constants::TILE_HEIGHT, args.out_channels, "bias", /*may_be_in_l1=*/false);
    }
    validate_flat_conv_tensor(output, out_rows, out_end, "output");
    // Every core reads the input rows around its own while the others already write.
    TT_FATAL(
        !same_buffer(output, input) ||
            args.input_channel_offset + args.in_channels <= args.output_channel_offset ||
            out_end <= args.input_channel_offset,
        "conv2d_flat: input and output channel windows of the same tensor must not overlap");
    if (args.residual.has_value()) {
        const Tensor& residual = tensor(*args.residual);
        const uint32_t first = args.residual_channel_offset, end = first + args.out_channels;
        validate_flat_conv_tensor(residual, out_rows, end, "residual");
        // A core reads its residual tiles before it writes the same tiles, so an exact overlap is fine.
        TT_FATAL(
            !same_buffer(output, residual) || end <= args.output_channel_offset || out_end <= first ||
                first == args.output_channel_offset,
            "conv2d_flat: residual and output channel windows of the same tensor must not partly overlap");
    }
}
}  // namespace

void Conv2dFlatOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    TT_FATAL(
        !args.steps.empty() && args.steps.size() <= CONV2D_FLAT_MAX_STEPS,
        "conv2d_flat: {} steps, but a program takes 1 to {}",
        args.steps.size(),
        CONV2D_FLAT_MAX_STEPS);
    const auto same_buffer = [&](uint32_t a, uint32_t b) {
        return conv2d_flat_same_buffer(*tensors.tensors[a].buffer(), *tensors.tensors[b].buffer());
    };
    const auto grid = tensors.tensors.front().device()->compute_with_storage_grid_size();
    const auto cores_of = [&](const Conv2dFlatStep& step) {
        const CoreCoord first(step.first_grid_col, step.first_grid_row);
        return step.grid_rows == 0 ? CoreRange({0, 0}, {grid.x - 1, grid.y - 1})
                                   : CoreRange(first, {first.x + step.grid_cols - 1, first.y + step.grid_rows - 1});
    };
    std::optional<ttnn::operations::unary::UnaryWithParam> activation;
    size_t begin = 0, before = 0;  // steps [begin, i) run beside step i, [before, begin) before it
    for (size_t i = 0; i < args.steps.size(); ++i) {
        const auto& step = args.steps[i];
        validate_flat_conv_step(step, tensors.tensors);
        if (!step.beside_previous) {
            before = std::exchange(begin, i);
        }
        TT_FATAL(
            (i > 0 || (!step.beside_previous && !step.after_own_cores)) &&
                (step.grid_rows > 0) == (step.grid_cols > 0) && step.first_grid_col + step.grid_cols <= grid.x &&
                step.first_grid_row + step.grid_rows <= grid.y,
            "conv2d_flat: step {} is to run on {} x {} cores from column {} and row {} on",
            i,
            step.grid_cols,
            step.grid_rows,
            step.first_grid_col,
            step.first_grid_row);
        const CoreRange cores = cores_of(step);
        for (size_t j = begin; j < i; ++j) {
            TT_FATAL(
                !cores.intersects(cores_of(args.steps[j])) && args.steps[j].after_own_cores == step.after_own_cores,
                "conv2d_flat: steps {} and {} are to run side by side",
                j,
                i);
        }
        TT_FATAL(
            !step.after_own_cores || std::any_of(
                                         args.steps.begin() + before,
                                         args.steps.begin() + begin,
                                         [&](const auto& other) { return cores_of(other) == cores; }),
            "conv2d_flat: step {} is to follow one on the same cores",
            i);
        for (size_t j = before; j < i && step.kernel != CONV2D_FLAT_UPSAMPLE; ++j) {
            const auto written = args.steps[j].output;
            TT_FATAL(
                !same_buffer(step.weights, written) && (!step.bias.has_value() || !same_buffer(*step.bias, written)),
                "conv2d_flat: the weights or bias of step {} are the output of step {}, the one before it",
                i,
                j);
        }
        if (step.activation.has_value()) {
            TT_FATAL(
                !activation.has_value() || same_activation(*activation, *step.activation),
                "conv2d_flat: all steps with an activation must have the same");
            activation = step.activation;
        }
    }
}

Conv2dFlatOperation::spec_return_value_t Conv2dFlatOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    return tensors.tensors.at(args.steps.back().output).tensor_spec();
}

Conv2dFlatOperation::tensor_return_value_t Conv2dFlatOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    return tensors.tensors.at(args.steps.back().output);
}

std::vector<TensorTopology> Conv2dFlatOperation::compute_output_topologies(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    return {tensors.tensors.at(args.steps.back().output).tensor_topology()};
}

namespace {
// Conv2dFlatParams::memory.
std::vector<uint32_t> memory_of(const std::vector<Tensor>& tensors) {
    std::vector<uint32_t> memory;
    for (uint32_t i = 0; i < tensors.size(); ++i) {
        const auto& buffer = *tensors[i].buffer();
        const uint64_t begin = buffer.address(), end = begin + buffer.aligned_size_per_bank();
        uint32_t first = i;
        for (uint32_t j = 0; j < i; ++j) {
            const auto& other = *tensors[j].buffer();
            if (conv2d_flat_same_buffer(buffer, other)) {
                if (tensors[i].padded_shape()[-1] != tensors[j].padded_shape()[-1]) {
                    return {};  // their rows and channels are not the same ones
                }
                first = std::min(first, j);
            } else if (
                buffer.buffer_type() == other.buffer_type() && begin != 0 && other.address() != 0 &&
                begin < other.address() + other.aligned_size_per_bank() && other.address() < end) {
                return {};
            }
        }
        memory.push_back(first);
    }
    return memory;
}
}  // namespace

ttnn::Tensor conv2d_flat(Conv2dFlatParams params, const Conv2dFlatInputs& tensors) {
    params.memory = params.steps.size() > 1 ? memory_of(tensors.tensors) : std::vector<uint32_t>{};
    return ttnn::device_operation::launch<Conv2dFlatOperation>(params, tensors);
}

}  // namespace ttnn::prim
