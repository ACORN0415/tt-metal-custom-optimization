// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <tuple>
#include "ttnn/operations/core/core.hpp"

#include "ttnn/device_operation.hpp"

#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include "ttnn/operations/sliding_window/halo/device/halo_device_operation_types.hpp"
#include "ttnn/operations/sliding_window/halo/device/untilize_with_halo_program_factory.hpp"

namespace ttnn::prim {

struct HaloDeviceOperation {
    thread_local static std::unordered_map<std::size_t, std::uint32_t> sliding_window_max_out_nsticks_per_core;
    using operation_attributes_t = HaloParams;
    using tensor_args_t = Tensor;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<UntilizeWithHaloProgramFactory>;
    static void validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensor_args);
    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& args, const tensor_args_t& tensor_args);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& args, const tensor_args_t& tensor_args);
};

// The attributes halo() launches with, and its output spec: for a conv that runs the halo itself
// (Conv2dInputs::halo_input).
HaloParams make_halo_params(
    const Tensor& input_tensor,
    const ttnn::operations::sliding_window::SlidingWindowConfig& config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<tt::tt_metal::MemoryConfig>& input_memory_config_override);
tt::tt_metal::TensorSpec halo_output_spec(const HaloParams& params, const Tensor& input_tensor);

Tensor halo(
    const Tensor& input_tensor,
    const ttnn::operations::sliding_window::SlidingWindowConfig& config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    uint32_t pad_val,
    bool remote_read,
    bool transpose_mcast,
    bool is_out_tiled,
    bool config_tensors_in_dram,
    const std::optional<tt::tt_metal::MemoryConfig>& input_memory_config_override = std::nullopt);

}  // namespace ttnn::prim
