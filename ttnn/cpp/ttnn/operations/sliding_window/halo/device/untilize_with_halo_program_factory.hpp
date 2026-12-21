// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/sliding_window/halo/device/halo_device_operation_types.hpp"

namespace ttnn::prim {

struct UntilizeWithHaloProgramFactory {
    // create_workload_descriptor() allocates the four sliding-window halo
    // config tensors (pad_config0/1, gather_config0/1) on device and parks
    // them on the returned WorkloadDescriptor so their backing buffers
    // outlive the cached programs.  The buffers are bound to the
    // CBDescriptor entries that the reader kernels stream from.
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const HaloParams& operation_attributes,
        const Tensor& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

// Halo fused into a height-sharded conv (see conv/conv2d/device/kernels/fused_halo.hpp).
struct FusedHaloConfigs {
    std::vector<std::shared_ptr<Tensor>> owners;  // park on the WorkloadDescriptor
    tt::tt_metal::Buffer* pad_config[2] = {nullptr, nullptr};
    tt::tt_metal::Buffer* gather_config[2] = {nullptr, nullptr};
    std::vector<uint16_t> number_of_blocks_per_core;
    std::vector<std::vector<uint16_t>> gather_config_host[2];
};
FusedHaloConfigs make_fused_halo_configs(const HaloParams& params, const Tensor& input_tensor);

struct FusedHaloKernelArgs {
    // Data-movement kernel defines for block offset 0 and 1 (FH_RT, FH_SRC_CTA are left to the caller).
    std::vector<std::pair<std::string, std::string>> dm_defines[2];
    std::vector<std::pair<std::string, std::string>> compute_defines;  // FH_RT left to the caller
    tt::tt_metal::Buffer* src_dram_buffer = nullptr;  // set: the offset-0 kernel reads the input from DRAM (FH_SRC_CTA)
    struct PerCore {
        uint32_t expected = 0;  // semaphore increments the core waits for
        uint32_t nblocks = 0;   // untilize blocks
        uint32_t first_page = 0, npages = 0;
    };
    std::map<CoreCoord, PerCore> per_core;
};
// Adds the halo's circular buffers (from index first_cb) to a conv program whose activation CB out_cb is the halo
// output buffer.
FusedHaloKernelArgs append_fused_halo(
    tt::tt_metal::ProgramDescriptor& desc,
    const HaloParams& params,
    const Tensor& input_tensor,
    const Tensor& halo_output,
    const FusedHaloConfigs& configs,
    uint32_t first_cb,
    uint32_t out_cb,
    uint32_t sem_id);

}  // namespace ttnn::prim
