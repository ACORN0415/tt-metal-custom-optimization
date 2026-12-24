// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/pool/upsample/device/upsample_tiled_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
// The kernels use the standard 2 KB tile as page size.
bool upsample_standard_tile(const Tensor& t) {
    const auto& tile = t.tensor_spec().tile();
    return tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
           !tile.get_transpose_of_faces() && !tile.get_transpose_within_face();
}
}  // namespace

void UpsampleTiledOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    const auto& in = tensors.input;
    const auto& s = in.logical_shape();
    constexpr uint32_t T = tt::constants::TILE_WIDTH;
    TT_FATAL(
        in.layout() == Layout::TILE && in.dtype() == DataType::BFLOAT16 && !in.memory_config().is_sharded() &&
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == args.nhw[0] * args.nhw[1] * args.nhw[2] &&
            args.channels % T == 0 && args.input_channel_offset % T == 0 &&
            args.input_channel_offset + args.channels <= in.padded_shape()[-1] && args.output_channel_offset % T == 0 &&
            args.scale[0] >= 1 && args.scale[1] >= 1,
        "upsample_tiled: needs an interleaved bf16 TILE [1, 1, N*H*W, C] input and tile-aligned channel windows");
    TT_FATAL(
        upsample_standard_tile(in) && args.channels > 0 && args.nhw[0] > 0 && args.nhw[1] > 0 && args.nhw[2] > 0,
        "upsample_tiled: needs 32x32 tiles and a non-empty image");
    if (tensors.output.has_value()) {
        const auto& o = *tensors.output;
        TT_FATAL(upsample_standard_tile(o), "upsample_tiled: the output tensor needs 32x32 tiles");
        TT_FATAL(
            o.layout() == Layout::TILE && o.dtype() == DataType::BFLOAT16 && !o.memory_config().is_sharded() &&
                o.logical_shape()[-2] == args.nhw[0] * args.nhw[1] * args.scale[0] * args.nhw[2] * args.scale[1] &&
                args.output_channel_offset + args.channels <= o.padded_shape()[-1],
            "upsample_tiled: the output tensor must be interleaved bf16 TILE with the output rows and channel window");
    }
}

UpsampleTiledOperation::spec_return_value_t UpsampleTiledOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return tensors.output->tensor_spec();
    }
    const uint32_t rows = args.nhw[0] * args.nhw[1] * args.scale[0] * args.nhw[2] * args.scale[1];
    return TensorSpec(
        ttnn::Shape({1, 1, rows, args.output_channel_offset + args.channels}),
        TensorLayout(tensors.input.dtype(), PageConfig(Layout::TILE), args.output_mem_config));
}

UpsampleTiledOperation::tensor_return_value_t UpsampleTiledOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return *tensors.output;
    }
    return create_device_tensor(compute_output_specs(args, tensors), tensors.input.device());
}

ttnn::Tensor upsample_tiled(
    const ttnn::Tensor& input_tensor,
    std::array<uint32_t, 3> nhw,
    std::array<uint32_t, 2> scale,
    uint32_t channels,
    uint32_t input_channel_offset,
    const std::optional<ttnn::Tensor>& output_tensor,
    uint32_t output_channel_offset,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    return ttnn::device_operation::launch<UpsampleTiledOperation>(
        UpsampleTiledParams{
            .nhw = nhw,
            .scale = scale,
            .channels = channels,
            .input_channel_offset = input_channel_offset,
            .output_channel_offset = output_channel_offset,
            .output_mem_config = output_tensor.has_value() ? output_tensor->memory_config() : output_mem_config},
        UpsampleTiledInputs{.input = input_tensor, .output = output_tensor});
}

}  // namespace ttnn::prim
