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
void validate_flat_conv_tensor(const Tensor& t, uint32_t rows, uint32_t channels_end, std::string_view name) {
    const auto& tile = t.tensor_spec().tile();
    TT_FATAL(
        t.layout() == Layout::TILE && t.dtype() == DataType::BFLOAT16 && !t.memory_config().is_sharded() &&
            tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
            !tile.get_transpose_of_faces() && !tile.get_transpose_within_face(),
        "conv2d_flat: the {} must be an interleaved bf16 tensor of 32x32 tiles",
        name);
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

void Conv2dFlatOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    const uint32_t H = args.input_height, W = args.input_width, s = args.stride;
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
    validate_flat_conv_tensor(tensors.input, H * W, args.input_channel_offset + args.in_channels, "input");
    const auto weights_shape =
        conv2d_flat_weights_shape(args.kernel, args.in_channels, args.out_channels, args.input_channel_offset);
    TT_FATAL(
        tensors.weights.layout() == Layout::TILE && tensors.weights.dtype() == DataType::BFLOAT16 &&
            !tensors.weights.memory_config().is_sharded() && tensors.weights.logical_shape() == weights_shape,
        "conv2d_flat: the weights must be interleaved bf16 TILE {}, got {}",
        weights_shape,
        tensors.weights.logical_shape());
    if (tensors.bias.has_value()) {
        validate_flat_conv_tensor(*tensors.bias, tt::constants::TILE_HEIGHT, args.out_channels, "bias");
    }
    auto same_buffer = [](const Tensor& a, const Tensor& b) {
        return a.buffer()->address() == b.buffer()->address() && a.buffer()->buffer_type() == b.buffer()->buffer_type();
    };
    if (tensors.output.has_value()) {
        validate_flat_conv_tensor(*tensors.output, out_rows, out_end, "output");
        // Every core reads the input rows around its own while the others already write.
        TT_FATAL(
            !same_buffer(*tensors.output, tensors.input) ||
                args.input_channel_offset + args.in_channels <= args.output_channel_offset ||
                out_end <= args.input_channel_offset,
            "conv2d_flat: input and output channel windows of the same tensor must not overlap");
    }
    if (tensors.residual.has_value()) {
        const uint32_t first = args.residual_channel_offset, end = first + args.out_channels;
        validate_flat_conv_tensor(*tensors.residual, out_rows, end, "residual");
        // A core reads its residual tiles before it writes the same tiles, so an exact overlap is fine.
        TT_FATAL(
            !tensors.output.has_value() || !same_buffer(*tensors.output, *tensors.residual) ||
                end <= args.output_channel_offset || out_end <= first || first == args.output_channel_offset,
            "conv2d_flat: residual and output channel windows of the same tensor must not partly overlap");
    }
}

Conv2dFlatOperation::spec_return_value_t Conv2dFlatOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return tensors.output->tensor_spec();
    }
    return TensorSpec(
        ttnn::Shape(
            {1,
             1,
             (args.input_height / args.stride) * (args.input_width / args.stride),
             args.output_channel_offset + args.out_channels}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_mem_config));
}

Conv2dFlatOperation::tensor_return_value_t Conv2dFlatOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return *tensors.output;
    }
    return create_device_tensor(compute_output_specs(args, tensors), tensors.input.device());
}

ttnn::Tensor conv2d_flat(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    return ttnn::device_operation::launch<Conv2dFlatOperation>(params, tensors);
}

}  // namespace ttnn::prim
