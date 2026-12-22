// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

namespace operations::upsample {

ttnn::Tensor upsample(
    const ttnn::Tensor& input_tensor,
    std::variant<int, std::array<int, 2>, float, std::array<float, 2>> scale_factor,
    const std::string& mode = std::string("nearest"),
    const std::optional<MemoryConfig>& output_mem_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

// Nearest upsample of a TILE [1, 1, N*H*W, C] tensor into a TILE [1, 1, N*Ho*Wo, C] tensor, both interleaved, in
// one op (no untilize/tilize around it).  Optionally reads channels [input_channel_offset, + channels) of a wider
// input and writes them into channels [output_channel_offset, + channels) of output_tensor (e.g. a concat buffer).
ttnn::Tensor upsample_tiled(
    const ttnn::Tensor& input_tensor,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> scale_factor,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    uint32_t channels = 0,
    uint32_t input_channel_offset = 0,
    const std::optional<ttnn::Tensor>& output_tensor = std::nullopt,
    uint32_t output_channel_offset = 0);

}  // namespace operations::upsample

using ttnn::operations::upsample::upsample;
using ttnn::operations::upsample::upsample_tiled;

}  // namespace ttnn
