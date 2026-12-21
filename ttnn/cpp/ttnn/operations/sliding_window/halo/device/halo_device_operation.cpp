// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "untilize_with_halo_program_factory.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/operations/sliding_window/halo/device/halo_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include <array>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

thread_local std::unordered_map<std::size_t, std::uint32_t>
    HaloDeviceOperation::sliding_window_max_out_nsticks_per_core = {};

// TODO: Look into increasing this to tradeoff some L1 for performance (#19980)

void HaloDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;
    if (args.input_memory_config_override.has_value()) {
        const auto& mc = *args.input_memory_config_override;
        TT_FATAL(
            input_tensor.layout() == Layout::TILE && !input_tensor.memory_config().is_sharded() &&
                mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && mc.shard_spec().has_value() &&
                mc.shard_spec()->shape[1] == input_tensor.padded_shape()[-1] &&
                mc.shard_spec()->shape[0] % tt::constants::TILE_HEIGHT == 0,
            "Halo input override: needs an interleaved TILE input and a full-width height-sharded config");
        return;
    }

    // validate input data tensor
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        // skip the untilize, only do halo
        log_debug(tt::LogOp, "Input is ROW_MAJOR, no need to untilize.");
    } else {
        TT_FATAL(
            input_tensor.physical_volume() % tt::constants::TILE_HW == 0,
            "Input tensor physical volume ({}) must be divisible by TILE_HW ({})",
            input_tensor.physical_volume(),
            tt::constants::TILE_HW);
    }
    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED ||
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED ||
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "Only height, width or block sharded tensors are supported.");
    TT_FATAL(input_tensor.shard_spec().has_value(), "Shard spec should not be empty");
    const auto& shard_spec = input_tensor.shard_spec().value();
    const bool is_block_sharded = input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED;
    ttnn::operations::sliding_window::validate_sliding_window_shard_grid(
        shard_spec.grid, is_block_sharded, shard_spec.orientation);
}

HaloDeviceOperation::spec_return_value_t HaloDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args;
    const auto in_mc = args.input_memory_config_override.value_or(input_tensor.memory_config());
    const auto& input_shape = input_tensor.padded_shape();
    ttnn::Shape output_shape = ttnn::Shape(input_shape.to_array_4D());

    uint32_t nbatch = input_shape[0];
    uint32_t total_nsticks = args.config.num_cores_nhw * args.max_out_nsticks_per_core;

    // output_shape[0] remains same
    // output_shape[1] remains same
    // output_shape[2] changes
    // output_shape[3] remains same
    output_shape[2] = (uint32_t)std::ceil((float)total_nsticks / nbatch);

    log_debug(
        tt::LogOp, "output_shape: [{} {} {} {}]", output_shape[0], output_shape[1], output_shape[2], output_shape[3]);
    log_debug(tt::LogOp, "max_out_nsticks_per_core: {}", args.max_out_nsticks_per_core);
    log_debug(
        tt::LogOp, "size : {}", args.in_nsticks_per_core * in_mc.shard_spec()->shape[1] * 2);
    log_debug(tt::LogOp, "num_cores_nhw: {}", args.config.num_cores_nhw);

    tt::tt_metal::DataType output_dtype;
    switch (input_tensor.dtype()) {
        case tt::tt_metal::DataType::FLOAT32: output_dtype = tt::tt_metal::DataType::FLOAT32; break;
        case tt::tt_metal::DataType::UINT16: output_dtype = tt::tt_metal::DataType::UINT16; break;
        default: output_dtype = tt::tt_metal::DataType::BFLOAT16; break;
    }

    std::array<uint32_t, 2> shard_shape = {
        tt::div_up(output_shape[0] * output_shape[2], args.config.num_cores_nhw),
        in_mc.shard_spec()->shape[1]};

    auto out_mem_config = MemoryConfig(
        in_mc.memory_layout(),
        in_mc.buffer_type(),
        ShardSpec{
            in_mc.shard_spec()->grid,
            shard_shape,
            in_mc.shard_spec()->orientation});
    auto padded_output_shape = output_shape;
    padded_output_shape[-2] = tt::round_up(padded_output_shape[-2], shard_shape[0]);
    padded_output_shape[-1] = tt::round_up(padded_output_shape[-1], shard_shape[1]);
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            output_dtype, PageConfig(Layout::ROW_MAJOR), out_mem_config, output_shape, padded_output_shape));
}

HaloDeviceOperation::tensor_return_value_t HaloDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto output_spec = compute_output_specs(args, tensor_args);
    return create_device_tensor(output_spec, tensor_args.device());
}

HaloParams make_halo_params(
    const Tensor& input_tensor,
    const ttnn::operations::sliding_window::SlidingWindowConfig& config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<tt::tt_metal::MemoryConfig>& input_memory_config_override) {
    using OperationType = HaloDeviceOperation;
    const auto in_mc = input_memory_config_override.value_or(input_tensor.memory_config());
    auto sliding_window_hash = config.get_hash();
    if (!OperationType::sliding_window_max_out_nsticks_per_core.contains(sliding_window_hash)) {
        auto op_trace_metadata = ttnn::operations::sliding_window::generate_op_trace_metadata(config);
        auto shard_boundaries = ttnn::operations::sliding_window::generate_shard_boundaries(config);
        OperationType::sliding_window_max_out_nsticks_per_core.emplace(
            sliding_window_hash, ttnn::operations::sliding_window::generate_max_out_nsticks_per_core(shard_boundaries));
    }

    uint32_t max_out_nsticks_per_core = OperationType::sliding_window_max_out_nsticks_per_core.at(sliding_window_hash);
    uint32_t in_nsticks_per_core = in_mc.shard_spec()->shape[0];
    ttnn::operations::sliding_window::ParallelConfig p_config;
    p_config.grid = in_mc.shard_spec().value().grid;
    p_config.shard_scheme = in_mc.memory_layout();
    p_config.shard_orientation = in_mc.shard_spec().value().orientation;

    return HaloParams{
        .config = config,
        .parallel_config = p_config,
        .pad_val = 0,
        .remote_read = false,
        .transpose_mcast = false,
        .max_out_nsticks_per_core = max_out_nsticks_per_core,
        .in_nsticks_per_core = in_nsticks_per_core,
        .is_out_tiled = true,
        .config_tensors_in_dram = false,
        .compute_kernel_config = compute_kernel_config,
        .input_memory_config_override = input_memory_config_override};
}

tt::tt_metal::TensorSpec halo_output_spec(const HaloParams& params, const Tensor& input_tensor) {
    return HaloDeviceOperation::compute_output_specs(params, input_tensor);
}

Tensor halo(
    const Tensor& input_tensor,
    const ttnn::operations::sliding_window::SlidingWindowConfig& config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    uint32_t pad_val,
    bool remote_read,
    bool transpose_mcast,
    bool is_out_tiled,
    bool config_tensors_in_dram,
    const std::optional<tt::tt_metal::MemoryConfig>& input_memory_config_override) {
    using OperationType = HaloDeviceOperation;
    const auto in_mc = input_memory_config_override.value_or(input_tensor.memory_config());

    TT_FATAL(in_mc.is_sharded(), "Halo expects sharded input tensor");
    TT_FATAL(
        in_mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED ||
            in_mc.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED ||
            in_mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "Only height, width or block sharded tensors are supported.");
    // NOTE: for HEIGHT_SHARDED, ncores_nhw == ncores
    //       for BLOCK_SHARDED, ncores_nhw is just the ncores along height dim (last tensor dim is split along
    //       width)
    auto sliding_window_hash = config.get_hash();
    if (!OperationType::sliding_window_max_out_nsticks_per_core.contains(sliding_window_hash)) {
        auto op_trace_metadata = ttnn::operations::sliding_window::generate_op_trace_metadata(config);
        auto shard_boundaries = ttnn::operations::sliding_window::generate_shard_boundaries(config);
        OperationType::sliding_window_max_out_nsticks_per_core.emplace(
            sliding_window_hash, ttnn::operations::sliding_window::generate_max_out_nsticks_per_core(shard_boundaries));
    }

    uint32_t max_out_nsticks_per_core = OperationType::sliding_window_max_out_nsticks_per_core.at(sliding_window_hash);
    uint32_t in_nsticks_per_core = in_mc.shard_spec()->shape[0];
    ttnn::operations::sliding_window::ParallelConfig p_config;
    p_config.grid = in_mc.shard_spec().value().grid;
    p_config.shard_scheme = in_mc.memory_layout();
    p_config.shard_orientation = in_mc.shard_spec().value().orientation;

    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .config = config,
            .parallel_config = p_config,
            .pad_val = pad_val,
            .remote_read = remote_read,
            .transpose_mcast = transpose_mcast,
            .max_out_nsticks_per_core = max_out_nsticks_per_core,
            .in_nsticks_per_core = in_nsticks_per_core,
            .is_out_tiled = is_out_tiled,
            .config_tensors_in_dram = config_tensors_in_dram,
            .compute_kernel_config = compute_kernel_config,
            .input_memory_config_override = input_memory_config_override},
        input_tensor);
}
}  // namespace ttnn::prim
