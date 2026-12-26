// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/pool/generic/device/max_pool_cascade_device_operation.hpp"

#include <cstdlib>
#include <string_view>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
// The kernels address the faces of standard 2 KB tiles directly.
bool cascade_standard_tile(const Tensor& t) {
    const auto& tile = t.tensor_spec().tile();
    return tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
           !tile.get_transpose_of_faces() && !tile.get_transpose_within_face();
}
}  // namespace

void MaxPoolCascadeOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    const auto& in = tensors.input;
    const auto& s = in.logical_shape();
    TT_FATAL(
        in.layout() == Layout::TILE && in.dtype() == DataType::BFLOAT16 && !in.memory_config().is_sharded() &&
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == args.nhw[0] * args.nhw[1] * args.nhw[2] &&
            args.channels % 16 == 0 && args.channels > 0 && args.input_channel_offset % 16 == 0 &&
            args.input_channel_offset + args.channels <= in.padded_shape()[-1] &&
            args.output_channel_offset % 16 == 0 && args.kernel % 2 == 1 && args.kernel >= 3 && args.num_pools >= 1,
        "max_pool2d_cascade: needs an interleaved bf16 TILE [1, 1, N*H*W, C] input, 16-aligned channel windows and an "
        "odd kernel >= 3");
    TT_FATAL(
        cascade_standard_tile(in) && args.nhw[0] > 0 && args.nhw[1] > 0 && args.nhw[2] > 0,
        "max_pool2d_cascade: needs 32x32 tiles and a non-empty image");
    if (tensors.output.has_value()) {
        const auto& o = *tensors.output;
        // Cores read and write their channel groups independently, so a pool must not land on unread input.
        const uint32_t i0 = args.input_channel_offset, o0 = args.output_channel_offset;
        const bool aliased = o.buffer()->address() == in.buffer()->address() &&
                             o.buffer()->buffer_type() == in.buffer()->buffer_type();
        TT_FATAL(
            !aliased || i0 + args.channels <= o0 || o0 + args.num_pools * args.channels <= i0,
            "max_pool2d_cascade: input and output channel windows of the same tensor must not overlap");
        TT_FATAL(cascade_standard_tile(o), "max_pool2d_cascade: the output tensor needs 32x32 tiles");
        TT_FATAL(
            o.layout() == Layout::TILE && o.dtype() == DataType::BFLOAT16 && !o.memory_config().is_sharded() &&
                o.logical_shape()[-2] == s[2] &&
                args.output_channel_offset + args.num_pools * args.channels <= o.padded_shape()[-1],
            "max_pool2d_cascade: the output tensor must be interleaved bf16 TILE with the input rows and room for "
            "num_pools channel windows");
    }
}

MaxPoolCascadeOperation::spec_return_value_t MaxPoolCascadeOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return tensors.output->tensor_spec();
    }
    return TensorSpec(
        ttnn::Shape({1, 1, args.nhw[0] * args.nhw[1] * args.nhw[2],
                     args.output_channel_offset + args.num_pools * args.channels}),
        TensorLayout(tensors.input.dtype(), PageConfig(Layout::TILE), args.output_mem_config));
}

MaxPoolCascadeOperation::tensor_return_value_t MaxPoolCascadeOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return *tensors.output;
    }
    return create_device_tensor(compute_output_specs(args, tensors), tensors.input.device());
}

ttnn::Tensor max_pool2d_cascade(
    const ttnn::Tensor& input_tensor, const MaxPoolCascadeParams& params,
    const std::optional<ttnn::Tensor>& output_tensor) {
    auto p = params;
    if (output_tensor.has_value()) {
        p.output_mem_config = output_tensor->memory_config();
    }
    const char* env = std::getenv("TT_MAX_POOL_WINDOWS");
    const bool is_valid = p.num_pools > 0 && p.kernel > 0;
    p.windows = (env == nullptr || std::string_view(env) != "0") && is_valid &&
                max_pool_windows_at_once(p, input_tensor.device()) > 0;
    return ttnn::device_operation::launch<MaxPoolCascadeOperation>(
        p, MaxPoolCascadeInputs{.input = input_tensor, .output = output_tensor});
}

}  // namespace ttnn::prim
