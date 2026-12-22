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

// Nearest upsample of a TILE [1, 1, N*H*W, *] tensor straight into a TILE [1, 1, N*Ho*Wo, *] tensor (both interleaved),
// in one program: untilize, nearest gather, tilize.  The channels read are a tile-aligned window of the input and
// the channels written a tile-aligned window of the output, so a concat buffer can be either.
struct UpsampleTiledParams {
    std::array<uint32_t, 3> nhw{};
    std::array<uint32_t, 2> scale{};
    uint32_t channels = 0;
    uint32_t input_channel_offset = 0;
    uint32_t output_channel_offset = 0;
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct UpsampleTiledInputs {
    Tensor input;
    std::optional<Tensor> output;  // set: written into (at output_channel_offset) and returned
};

struct UpsampleTiledProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const UpsampleTiledParams& args, const UpsampleTiledInputs& tensors, Tensor& output);
};

struct UpsampleTiledOperation {
    using operation_attributes_t = UpsampleTiledParams;
    using tensor_args_t = UpsampleTiledInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<UpsampleTiledProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return UpsampleTiledProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensors);
    static spec_return_value_t compute_output_specs(const operation_attributes_t& args, const tensor_args_t& tensors);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t& tensors);
};

ttnn::Tensor upsample_tiled(
    const ttnn::Tensor& input_tensor,
    std::array<uint32_t, 3> nhw,
    std::array<uint32_t, 2> scale,
    uint32_t channels,
    uint32_t input_channel_offset,
    const std::optional<ttnn::Tensor>& output_tensor,
    uint32_t output_channel_offset,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
