// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <variant>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// num_pools chained k x k stride-1 max pools ("same" padding, as in YOLO SPPF) of a TILE [1, 1, N*H*W, *] tensor in
// one program: pool i's output goes to channels [output_channel_offset + i*channels, + channels) of the output.
// Reads channels [input_channel_offset, + channels).  Channel windows are 16-aligned; both tensors interleaved.
struct MaxPoolCascadeParams {
    std::array<uint32_t, 3> nhw{};
    uint32_t kernel = 0;
    uint32_t num_pools = 0;
    uint32_t channels = 0;
    uint32_t input_channel_offset = 0;
    uint32_t output_channel_offset = 0;
    tt::tt_metal::MemoryConfig output_mem_config;
    bool windows = false;  // MaxPoolWindowsProgramFactory
};

struct MaxPoolCascadeInputs {
    Tensor input;
    std::optional<Tensor> output;
};

struct MaxPoolCascadeProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MaxPoolCascadeParams& args, const MaxPoolCascadeInputs& tensors, Tensor& output);
};

// With the FPU's GMPOOL, on Blackhole for windows of up to 16 pixels; the factory above takes the SFPU for the others.
struct MaxPoolWindowsProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MaxPoolCascadeParams& args, const MaxPoolCascadeInputs& tensors, Tensor& output);
};
// For how many pools at once its buffers fit in L1; 0 if it cannot run at all.
uint32_t max_pool_windows_at_once(const MaxPoolCascadeParams& args, tt::tt_metal::IDevice* device);

struct MaxPoolCascadeOperation {
    using operation_attributes_t = MaxPoolCascadeParams;
    using tensor_args_t = MaxPoolCascadeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<MaxPoolCascadeProgramFactory, MaxPoolWindowsProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t& args, const tensor_args_t&) {
        if (args.windows) {
            return MaxPoolWindowsProgramFactory{};
        }
        return MaxPoolCascadeProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensors);
    static spec_return_value_t compute_output_specs(const operation_attributes_t& args, const tensor_args_t& tensors);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t& tensors);
};

ttnn::Tensor max_pool2d_cascade(const ttnn::Tensor& input_tensor, const MaxPoolCascadeParams& params,
    const std::optional<ttnn::Tensor>& output_tensor);

}  // namespace ttnn::prim
