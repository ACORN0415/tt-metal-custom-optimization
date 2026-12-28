// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <string_view>
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>

#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/sliding_window/op_slicing/op_slicing.hpp"
#include "ttnn/deferred_work.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/conv/conv2d/conv2d.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/conv/conv2d/prepare_conv2d_weights.hpp"
#include "ttnn/operations/data_movement/move/move.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config.hpp"
#include "ttnn/operations/sliding_window/halo/halo.hpp"
#include "ttnn/operations/sliding_window/halo/device/halo_device_operation.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"

namespace ttnn::operations::conv::conv2d {

using ttnn::Conv2dResult;
using ttnn::Conv2dResultWithOptions;
using Result = Conv2dResult;
using ResultWithOptions = Conv2dResultWithOptions;

namespace {
std::optional<const CoreGrid> mm_fused_act_core_grid(
    const ttnn::Tensor& input, const Conv2dConfig& conv_config, MeshDevice* device) {
    const char* env = std::getenv("TT_CONV_MM_FUSE_ACT");
    if (input.is_sharded() || !conv_config.activation.has_value() || (env != nullptr && std::string_view(env) == "0")) {
        return std::nullopt;
    }
    const auto g = device->compute_with_storage_grid_size();
    return CoreGrid(g.x, g.y);
}

// Program config for the interleaved matmul of a 1x1 conv on the full grid with the activation fused.
// Tall outputs (at least two tile rows per core, tile-aligned K and N) get a 1D in1-multicast config with the fewest
// rows per core and the whole K (up to 6 tiles) per block; ttsim, 20 cores, YOLOv8n @320 vs the auto config:
// 80x80 32->32 1,290 -> 1,094 clocks, 40x40 128->64 1,731 -> 1,391, 40x40 192->64 1,769 -> 1,324 (20x20 outputs
// got slower, so shorter outputs keep the auto config).  TT_CONV_MM_TALL_1D=0 disables.
// Returns nullopt (the matmul picks) when neither applies and no output window needs a config.
std::optional<ttnn::operations::matmul::MatmulProgramConfig> conv_mm_program_config(
    const ttnn::Tensor& input,
    const ttnn::Tensor& weight,
    const std::optional<ttnn::Tensor>& bias,
    const Conv2dConfig& conv_config,
    const DeviceComputeKernelConfig& compute_config,
    DataType output_dtype,
    MeshDevice* device,
    bool output_window) {
    using namespace ttnn::operations::matmul;
    const auto g = device->compute_with_storage_grid_size();
    const uint32_t ncores = g.x * g.y;
    const auto& as = input.padded_shape();
    const auto& ws = weight.padded_shape();
    const uint32_t Mt = as.volume() / as[-1] / tt::constants::TILE_HEIGHT;
    const uint32_t Kt = as[-1] / tt::constants::TILE_WIDTH;
    const uint32_t Nt = ws[-1] / tt::constants::TILE_WIDTH;
    const char* env = std::getenv("TT_CONV_MM_TALL_1D");
    if ((env == nullptr || std::string_view(env) != "0") && conv_config.activation.has_value() && Mt >= 2 * ncores &&
        input.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0 &&
        weight.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0) {
        const bool fp32_acc = std::get<2>(get_compute_kernel_config_args(device->arch(), compute_config));
        const uint32_t max_sub = fp32_acc ? 4 : 8;
        uint32_t sub_w = 1;
        for (uint32_t d = 1; d <= std::min(Nt, max_sub); ++d) {
            if (Nt % d == 0) {
                sub_w = d;
            }
        }
        const uint32_t pcm = tt::div_up(Mt, ncores);
        return MatmulMultiCoreReuseMultiCast1DProgramConfig{
            .compute_with_storage_grid_size = g,
            .in0_block_w = Kt <= 6 ? Kt : 1,
            .out_subblock_h = 1,
            .out_subblock_w = sub_w,
            .out_block_h = pcm,
            .out_block_w = Nt,
            .per_core_M = pcm,
            .per_core_N = Nt,
            .fuse_batch = true,
            .fused_activation = conv_config.activation,
            .mcast_in0 = false};
    }
    if (!output_window) {
        return std::nullopt;
    }
    ttnn::prim::MatmulParams attrs;
    attrs.output_mem_config = ttnn::DRAM_MEMORY_CONFIG;
    attrs.output_dtype = output_dtype;
    attrs.compute_kernel_config = compute_config;
    attrs.user_core_coord = CoreCoord(g.x, g.y);
    attrs.user_fused_activation = conv_config.activation;
    const uint32_t bias_tile =
        bias.has_value() ? tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(bias->dtype())) : 0;
    auto cfg = get_program_config(input, weight, false, false, bias_tile, attrs);
    TT_FATAL(
        std::holds_alternative<MatmulMultiCoreReuseMultiCastProgramConfig>(cfg) ||
            (std::holds_alternative<MatmulMultiCoreReuseMultiCast1DProgramConfig>(cfg) &&
             !std::get<MatmulMultiCoreReuseMultiCast1DProgramConfig>(cfg).gather_in0),
        "conv2d output_tensor: the 1x1 conv's matmul does not use a multicast config");
    return cfg;
}
}  // namespace

namespace {
// Residual handed from ttnn::conv2d to the conv2d_L1 call that produces the whole output (see residual_tensor).
// conv2d_L1 clears it when it fuses the add; ttnn::conv2d adds it separately otherwise.
thread_local std::optional<ttnn::Tensor> g_pending_residual;
// Set by Conv2dSliceAttr::run_L1_op around its conv2d_L1 call when L1 has ample headroom (the case that skips the
// halo-output move): conv2d_L1 may then run the halo inside the conv (Conv2dInputs::halo_input), whose extra
// circular buffers need that headroom.
thread_local bool g_halo_fusion_ok = false;
// output_tensor of ttnn::conv2d: the conv writes into its channel window [offset, offset + out_channels).
// conv2d_L1 clears it once a fused path has taken it.
struct PendingOutput {
    ttnn::Tensor tensor;
    uint32_t channel_offset;
};
thread_local std::optional<PendingOutput> g_pending_output;
}  // namespace

Result conv2d_L1(
    const ttnn::Tensor& input_tensor_,
    const ttnn::Tensor& weight_tensor_,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor_,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config) {
    Conv2dConfig conv_config = conv_config_.value_or(Conv2dConfig());
    const DataType output_dtype = dtype.value_or(input_tensor_.dtype());
    std::array<uint32_t, 4> padding_n4 = sliding_window::get_pair_n4_padding(padding);
    const auto& weight_tensor = weight_tensor_;
    std::optional<ttnn::Tensor> bias_tensor = bias_tensor_;
    bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
    // Store the original stride size for weight folding
    auto orig_stride = stride;

    keep_unfolded_if_weights_prepared_unfolded(conv_config, weight_tensor, in_channels, kernel_size, stride);
    auto input_tensor = fold_input_tensor_if_required(
        input_tensor_,
        device,
        batch_size,
        input_height,
        input_width,
        in_channels,
        kernel_size,
        stride,
        dilation,
        padding_n4,
        mm_conv,
        conv_config);

    if (conv_config.enable_activation_reuse) {
        if (conv_config.enable_act_double_buffer) {
            conv_config.enable_act_double_buffer = false;
            log_debug(
                tt::LogOp,
                "Activation double buffering is currently not supported when activation reuse optimization is enabled, "
                "disabling double buffering.");
        }

        if (conv_config.enable_weights_double_buffer) {
            conv_config.enable_weights_double_buffer = false;
            log_debug(
                tt::LogOp,
                "Weights are already fully buffered when activation reuse optimization is enabled, disabling weights "
                "double buffering.");
        }
    }
    auto [output_height, output_width] =
        calculate_output_image_size({input_height, input_width}, kernel_size, stride, padding_n4, dilation);

    // Use weights_dtype from config if set, otherwise use weight tensor's dtype
    DataType weight_dtype = conv_config.weights_dtype.value_or(weight_tensor_.dtype());
    ttnn::verify_numerical_configuration(device->arch(), compute_config_);
    DeviceComputeKernelConfig compute_config =
        compute_config_.value_or(get_conv_default_compute_kernel_config(device, input_tensor_.dtype(), weight_dtype));

    const auto compute_grid_size = device->compute_with_storage_grid_size();

    bool auto_shard = false;
    if (!input_tensor.is_sharded() && !conv_config.shard_layout.has_value()) {
        if (!conv_config.weights_dtype.has_value()) {
            conv_config.weights_dtype = weight_tensor.dtype();
        }
        // In this case we deduce the shard layout.
        conv_config = determine_conv_config_for_auto_shard(
            *device,
            conv_config,
            mm_conv,
            batch_size,
            in_channels,
            out_channels,
            output_height,
            output_width,
            kernel_size[1],
            input_height,
            input_width,
            compute_grid_size,
            input_tensor.layout(),
            input_tensor.dtype(),
            output_dtype,
            ttnn::is_device_tensor(input_tensor) ? std::make_optional(input_tensor.memory_config()) : std::nullopt,
            kernel_size,
            stride,
            dilation,
            padding_n4,
            groups,
            bias_tensor.has_value(),
            compute_config);
        auto_shard = true;
    }
    const bool should_deallocate_act = conv_config.deallocate_activation && !input_tensor.memory_config().is_dram();
    // Fold the interleaved-to-sharded copy of a TILE input into the halo (ttsim, 20 cores: one ~1k-clock op per
    // 3x3 conv on an interleaved input).  TT_CONV_HALO_FUSED_INPUT=0 disables.
    std::optional<MemoryConfig> deferred_input_mc;
    const char* fuse_env = std::getenv("TT_CONV_HALO_FUSED_INPUT");
    const bool try_fuse_input = !mm_conv && !conv_config.config_tensors_in_dram && (fuse_env == nullptr || std::string_view(fuse_env) != "0");
    auto [input_tensor_post_tm, parallel_config, output_parallel_config] = shard_or_reshard_tensor_if_required(
        device,
        input_tensor,
        conv_config,
        batch_size,
        output_height,
        output_width,
        in_channels,
        out_channels,
        mm_conv,
        auto_shard,
        try_fuse_input ? &deferred_input_mc : nullptr);
    const MemoryConfig post_tm_mc = deferred_input_mc.value_or(input_tensor_post_tm.memory_config());

    const auto device_props = tt::tt_metal::experimental::get_device_properties(*device);
    const uint32_t input_channels_alignment = get_input_channels_alignment(
        post_tm_mc.memory_layout(),
        input_tensor_post_tm.layout(),
        false,
        mm_conv,
        post_tm_mc,
        device_props.node_local_mem_alignment());
    const uint32_t in_channels_padded = tt::round_up(
        in_channels, get_num_cores_channels_from_parallel_config(parallel_config) * input_channels_alignment);

    const bool conv_is_1d_depthwise =
        is_1d_depthwise_conv(groups, in_channels, out_channels, kernel_size[0], input_height, bias_tensor.has_value());
    const bool coalesce_1d_depthwise_kw_reads = should_coalesce_1d_depthwise_conv_reads(
        conv_is_1d_depthwise,
        parallel_config.shard_scheme,
        in_channels_padded,
        kernel_size[1],
        dilation[1],
        input_tensor_post_tm.dtype(),
        device_props.arch());

    auto [opt_conv_op_parallel_config, opt_conv_op_block_config, conv_out_memory_config] = get_conv_configs(
        conv_config,
        compute_config,
        parallel_config,
        output_parallel_config,
        in_channels_padded,
        out_channels,
        batch_size,
        output_height,
        output_width,
        kernel_size,
        compute_grid_size,
        conv_is_1d_depthwise,
        coalesce_1d_depthwise_kw_reads);

    ttnn::Tensor weight_tensor_on_device = weight_tensor;
    std::optional<ttnn::Tensor> bias_tensor_on_device = bias_tensor;

    // Configure weight and bias preparation parameters
    Conv2dWeightsBiasPrepConfig params(
        input_channels_alignment,
        conv_config.weights_dtype,
        opt_conv_op_block_config.act_block_w_ntiles,
        opt_conv_op_block_config.out_subblock_w_ntiles,
        parallel_config,
        output_parallel_config,
        groups,
        opt_conv_op_block_config.act_block_h_ntiles,
        input_height,
        input_width,
        conv_mm_runs_interleaved(
            auto_shard, mm_conv, in_channels, out_channels, batch_size * output_height * output_width, device,
            input_tensor.layout() == Layout::TILE),
        out_channels,
        bias_tensor.has_value(),
        conv_config.enable_kernel_stride_folding.value(),
        conv_config.full_inner_dim,
        conv_config.enable_activation_reuse,
        coalesce_1d_depthwise_kw_reads,
        orig_stride);

    // Prepare weights and move to device if necessary
    if (!is_device_tensor(weight_tensor)) {
        log_trace(tt::LogOp, "conv2d: Preprocessing weights on host and moving to device.");
        std::tie(weight_tensor_on_device, bias_tensor_on_device) =
            prepare_conv_weights_biases_and_move_to_device(weight_tensor, bias_tensor, params, device);
    } else {
        // Check if device weights are properly prepared
        if (is_valid_device_conv_weights(
                weight_tensor_on_device, in_channels, out_channels, conv_config.weights_dtype)) {
            log_debug(tt::LogOp, "conv2d: Using preprocessed weights from device.");
        } else {
            log_warning(
                tt::LogOp,
                "conv2d: Device weights not properly prepared, pulling back to host and trying to reprocess.");
            // Pull weights back to host, prepare them, and push back to device
            ttnn::Tensor host_weight_tensor = ttnn::operations::core::from_device(weight_tensor_on_device);
            std::tie(weight_tensor_on_device, bias_tensor_on_device) =
                prepare_conv_weights_biases_and_move_to_device(host_weight_tensor, bias_tensor, params, device);
        }
    }

    // Prepare bias tensor if it exists and is not yet on device
    if (bias_tensor_on_device.has_value()) {
        if (!is_device_tensor(bias_tensor_on_device.value())) {
            log_trace(tt::LogOp, "conv2d: Preprocessing bias on host and moving to device.");

            bias_tensor_on_device = prepare_conv_bias_internal(
                bias_tensor_on_device, out_channels, params, weight_tensor_on_device.dtype(), device);
        } else {
            // Check if device bias is properly prepared
            if (is_valid_device_conv_bias(bias_tensor_on_device.value(), out_channels, conv_config.weights_dtype)) {
                log_debug(tt::LogOp, "conv2d: Using preprocessed bias from device.");
            } else {
                log_warning(
                    tt::LogOp, "conv2d: Device bias not properly prepared, pulling back to host and reprocessing.");
                // Pull bias back to host, prepare it, and push back to device
                ttnn::Tensor host_bias_tensor = ttnn::operations::core::from_device(bias_tensor_on_device.value());
                bias_tensor_on_device = prepare_conv_bias_internal(
                    std::optional<const ttnn::Tensor>(host_bias_tensor),
                    out_channels,
                    params,
                    weight_tensor_on_device.dtype(),
                    device);
            }
        }
    }

    // call conv op or matmul micro op
    bool input_is_on_device = ttnn::is_device_tensor(input_tensor_post_tm);
    TT_ASSERT(input_is_on_device);

    if (!mm_conv) {
        // call halo op
        sliding_window::SlidingWindowConfig sliding_window_config = sliding_window::SlidingWindowConfig{
            .batch_size = batch_size,
            .input_hw = {input_height, input_width},
            .window_hw = {kernel_size[0], kernel_size[1]},
            .stride_hw = {stride[0], stride[1]},
            .padding = {{padding_n4[0], padding_n4[1], padding_n4[2], padding_n4[3]}},
            .dilation_hw = {dilation[0], dilation[1]},
            .num_cores_nhw = opt_conv_op_parallel_config.num_cores_nhw,
            .core_range_set = post_tm_mc.shard_spec().value().grid,
            .snap_to_tile = true,
            .padding_mode = conv_config.padding_mode,
        };

        // A DRAM-interleaved output is written by the conv's own writer kernels (Conv2dInputs::dram_out) instead
        // of a separate sharded-to-interleaved op: ttsim, 20 cores, ~1.3k clocks per conv.
        // TT_CONV_FUSED_DRAM_OUT=0 disables.
        std::optional<Tensor> fused_dram_out;
        {
            const char* env = std::getenv("TT_CONV_FUSED_DRAM_OUT");
            if ((env == nullptr || std::string_view(env) != "0") && memory_config.has_value() &&
                memory_config->is_dram() && !memory_config->is_sharded() &&
                conv_config.output_layout == Layout::TILE && !conv_config.enable_activation_reuse &&
                conv_out_memory_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED &&
                output_parallel_config.grid == parallel_config.grid && groups == 1) {
                fused_dram_out = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, batch_size * output_height * output_width, out_channels}),
                        tt::tt_metal::TensorLayout(output_dtype, tt::tt_metal::PageConfig(Layout::TILE), *memory_config)),
                    device);
            }
        }
        // output_tensor of ttnn::conv2d: the writers put the output straight into its channel window.
        uint32_t dram_out_column_offset = 0;
        if (fused_dram_out.has_value() && g_pending_output.has_value() &&
            g_pending_output->tensor.logical_shape()[-2] == fused_dram_out->logical_shape()[-2] &&
            g_pending_output->tensor.dtype() == output_dtype &&
            g_pending_output->tensor.memory_config().buffer_type() == BufferType::DRAM) {
            fused_dram_out->deallocate(/*force*/ true);
            fused_dram_out = g_pending_output->tensor;
            dram_out_column_offset = g_pending_output->channel_offset;
            g_pending_output.reset();
        }

        // The halo runs inside the conv (Conv2dInputs::halo_input, conv kernels/fused_halo.hpp) instead of as its own
        // op: ttsim, 20 cores, ~1.4k clocks per 3x3 conv.  Needs the fused DRAM output (same conv shape limits)
        // and ample L1.  TT_CONV_FUSED_HALO=0 disables.
        std::optional<Tensor> fused_halo_input;
        std::optional<MemoryConfig> fused_halo_input_mc;
        {
            const char* env = std::getenv("TT_CONV_FUSED_HALO");
            if ((env == nullptr || std::string_view(env) != "0") && g_halo_fusion_ok && fused_dram_out.has_value() &&
                !conv_is_1d_depthwise && input_tensor_post_tm.layout() == Layout::TILE &&
                post_tm_mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                sliding_window_config.padding_mode == sliding_window::PaddingMode::Zeros &&
                !conv_config.config_tensors_in_dram && opt_conv_op_parallel_config.num_cores_nhw > 1) {
                fused_halo_input = input_tensor_post_tm;
                fused_halo_input_mc = deferred_input_mc;
                const auto params = ttnn::prim::make_halo_params(
                    input_tensor_post_tm, sliding_window_config, compute_config, deferred_input_mc);
                input_tensor_post_tm =
                    ttnn::create_device_tensor(ttnn::prim::halo_output_spec(params, *fused_halo_input), device);
            }
        }

        if (!fused_halo_input.has_value() && (parallel_config.shard_scheme != TensorMemoryLayout::WIDTH_SHARDED ||
            input_tensor_post_tm.layout() != Layout::ROW_MAJOR || sliding_window_config.get_pad_h() != 0 ||
            sliding_window_config.get_pad_w() != 0)) {
            ttnn::Tensor halo_output = ttnn::halo(
                input_tensor_post_tm,
                sliding_window_config,
                compute_config,
                0,
                false,
                parallel_config.shard_orientation == ShardOrientation::COL_MAJOR,
                true,
                conv_config.config_tensors_in_dram,
                deferred_input_mc);

            // In cases where input tensor is in DRAM and it gets sharded, we need to deallocate the sharded input
            // tensor at this point (it will be deallocated automatically because nothing is using it, but reallocating
            // halo output will be affected so we need to deallocate it manually before reallocating halo output)
            if (conv_config.deallocate_activation && !input_tensor_post_tm.memory_config().is_dram()) {
                input_tensor_post_tm.deallocate(/*force*/ true);
            }

            input_tensor_post_tm = std::move(halo_output);

            if (conv_config.reallocate_halo_output) {
                input_tensor_post_tm = ttnn::move(input_tensor_post_tm);
            }
        }

        const std::array<std::uint32_t, 4> input_tensor_shape = {
            batch_size,
            input_height,
            input_width,
            in_channels,
        };

        std::optional<Tensor> fused_residual;
        if (fused_dram_out.has_value() && g_pending_residual.has_value() &&
            g_pending_residual->padded_shape()[-2] == fused_dram_out->padded_shape()[-2] &&
            g_pending_residual->padded_shape()[-1] == tt::round_up(out_channels, tt::constants::TILE_WIDTH) &&
            g_pending_residual->layout() == Layout::TILE && !g_pending_residual->memory_config().is_sharded() &&
            g_pending_residual->dtype() == output_dtype) {
            fused_residual = g_pending_residual;
            g_pending_residual.reset();
        }

        // call conv micro op
        auto conv_output = ttnn::prim::conv2d(
            input_tensor_post_tm,
            weight_tensor_on_device,
            bias_tensor_on_device,
            sliding_window_config,
            out_channels,
            groups,
            conv_config.output_layout == Layout::ROW_MAJOR,
            conv_config.activation,
            opt_conv_op_parallel_config,
            opt_conv_op_block_config,
            conv_out_memory_config,
            output_dtype,
            input_tensor_shape,
            compute_config,
            conv_config.enable_act_double_buffer,
            conv_config.enable_weights_double_buffer,
            conv_config.full_inner_dim,
            conv_config.enable_activation_reuse,
            conv_config.config_tensors_in_dram,
            conv_config.force_split_reader,
            fused_dram_out,
            fused_residual,
            fused_halo_input,
            fused_halo_input_mc,
            dram_out_column_offset);
        if (fused_halo_input.has_value()) {
            input_tensor_post_tm.deallocate(/*force*/ true);
            if (conv_config.deallocate_activation && !fused_halo_input->memory_config().is_dram()) {
                fused_halo_input->deallocate(/*force*/ true);
            }
        }

        if (fused_dram_out.has_value()) {
            conv_output.deallocate(/*force*/ true);
            conv_output = *fused_dram_out;
        }
        if (memory_config.has_value() && memory_config.value() != conv_output.memory_config()) {
            conv_output = ttnn::to_memory_config(conv_output, memory_config.value(), std::nullopt);
        }
        return {conv_output, output_height, output_width, weight_tensor_on_device, bias_tensor_on_device};
    }  // Matmul expects inputs to be in Tile Layout
    tilize_with_optional_deallocation(input_tensor_post_tm, should_deallocate_act);

    // run conv as matmul
    std::optional<ttnn::operations::matmul::MatmulProgramConfig> program_config = std::nullopt;
    std::optional<MemoryConfig> mm_output_memory_config = std::nullopt;

    if (input_tensor_post_tm.is_sharded()) {
        uint32_t num_cores_c = get_num_cores_channels_from_parallel_config(parallel_config);
        program_config = determine_matmul_op_config_from_conv_op_config(
            opt_conv_op_parallel_config,
            opt_conv_op_block_config,
            parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED,
            conv_config.activation,
            parallel_config.shard_orientation == ShardOrientation::COL_MAJOR,
            num_cores_c);
        mm_output_memory_config = conv_out_memory_config;
    }

    // output_tensor of ttnn::conv2d: write into its channel window (MatmulParams::out_column_offset, which needs
    // the 2D multicast config); concat buffers then need no concat op.
    std::optional<Tensor> mm_output_tensor;
    std::optional<uint32_t> mm_out_column_offset;
    if (g_pending_output.has_value() && !input_tensor_post_tm.is_sharded() && !program_config.has_value()) {
        mm_output_tensor = g_pending_output->tensor;
        mm_out_column_offset = g_pending_output->channel_offset;
        program_config = conv_mm_program_config(
            input_tensor_post_tm,
            weight_tensor_on_device,
            bias_tensor_on_device,
            conv_config,
            compute_config,
            output_dtype,
            device,
            /*output_window=*/true);
        mm_output_memory_config = mm_output_tensor->memory_config();
        g_pending_output.reset();
    }
    bool mm_config_has_activation = mm_out_column_offset.has_value();
    if (!program_config.has_value() && !input_tensor_post_tm.is_sharded() && conv_config.activation.has_value() &&
        (!memory_config.has_value() || !memory_config->is_sharded())) {
        program_config = conv_mm_program_config(
            input_tensor_post_tm,
            weight_tensor_on_device,
            bias_tensor_on_device,
            conv_config,
            compute_config,
            output_dtype,
            device,
            /*output_window=*/false);
        mm_config_has_activation = program_config.has_value();
    }

    ttnn::Tensor matmul_output =
        mm_out_column_offset.has_value()
            ? ttnn::linear_into_columns(
                  input_tensor_post_tm,
                  weight_tensor_on_device,
                  bias_tensor_on_device,
                  *program_config,
                  output_dtype,
                  compute_config,
                  *mm_output_tensor,
                  *mm_out_column_offset)
            : ttnn::linear(
                  input_tensor_post_tm,
                  weight_tensor_on_device,
                  bias_tensor_on_device,
                  false,
                  false,
                  mm_output_memory_config,
                  output_dtype,
                  program_config,
                  // for sharded input, activation is set on program config
                  (input_tensor_post_tm.is_sharded() || mm_config_has_activation) ? std::nullopt
                                                                                    : conv_config.activation,
                  compute_config,
                  // Interleaved input: matmul only fuses a user activation into the kernel when a core grid is given;
                  // otherwise it runs it as a separate unary op after the matmul (ttsim, 20 cores, 1x1 conv 32->32
                  // @80x80: SiLU 972 clocks on top of a 1,370-clock matmul).  TT_CONV_MM_FUSE_ACT=0 keeps the
                  // separate op.
                  mm_config_has_activation ? std::nullopt
                                           : mm_fused_act_core_grid(input_tensor_post_tm, conv_config, device));

    if (should_deallocate_act) {
        input_tensor_post_tm.deallocate(/*force*/ true);
    }
    if (memory_config.has_value() && memory_config.value() != matmul_output.memory_config()) {
        matmul_output = ttnn::to_memory_config(matmul_output, memory_config.value(), std::nullopt);
    }

    return {matmul_output, output_height, output_width, weight_tensor_on_device, bias_tensor_on_device};
}

ResultWithOptions result_to_result_with_options(
    const Result& result, const bool return_output_dim, const bool return_weights_and_bias) {
    if (return_output_dim && return_weights_and_bias) {
        return std::make_tuple(
            std::get<0>(result),
            std::make_tuple(std::get<1>(result), std::get<2>(result)),
            std::make_tuple(std::get<3>(result), std::get<4>(result)));
    }
    if (return_output_dim) {
        return std::make_tuple(std::get<0>(result), std::make_tuple(std::get<1>(result), std::get<2>(result)));
    }
    if (return_weights_and_bias) {
        return std::make_tuple(std::get<0>(result), std::make_tuple(std::get<3>(result), std::get<4>(result)));
    }
    return std::get<0>(result);
}

class Conv2dSliceAttr : public ttnn::operations::op_slicing::OpSliceAttr {
    using OptionalRefTensor = std::optional<std::reference_wrapper<ttnn::Tensor>>;

    Conv2dConfig auto_slice_conv_config;
    uint32_t batch_size;
    IOShape input_shape;
    uint32_t input_channels;
    uint32_t output_channels;
    std::array<uint32_t, 2> kernel_size;
    std::array<uint32_t, 2> stride;
    std::array<uint32_t, 4> padding_n4;
    std::array<uint32_t, 2> dilation;
    uint32_t groups;
    tt::tt_metal::Layout input_layout;
    tt::tt_metal::DataType input_dtype;
    tt::tt_metal::DataType output_dtype;
    Tensor& weight_tensor;
    OptionalRefTensor bias_tensor;
    Conv2dConfig conv_config;
    DeviceComputeKernelConfig compute_config;
    MeshDevice* device;

public:
    // false: skip the halo-output ttnn::move in run_L1_op (set by conv2d_DRAM only when L1 has ample headroom).
    bool reallocate_halo_output = true;
    // Passed to conv2d_L1 as its output memory config (the direct single-slice DRAM path asks for DRAM).
    std::optional<MemoryConfig> l1_op_output_memory_config;

    Conv2dSliceAttr(
        uint32_t batch_size,
        IOShape input_shape,
        uint32_t input_channels,
        uint32_t output_channels,
        std::array<uint32_t, 2> kernel_size,
        std::array<uint32_t, 2> stride,
        std::array<uint32_t, 4> padding_n4,
        std::array<uint32_t, 2> dilation,
        uint32_t groups,
        tt::tt_metal::Layout input_layout,
        tt::tt_metal::DataType input_dtype,
        tt::tt_metal::DataType output_dtype,
        Tensor& weight_tensor,
        OptionalRefTensor bias_tensor,
        const Conv2dConfig& conv_config,
        const DeviceComputeKernelConfig& compute_config,
        MeshDevice* device) :
        batch_size(batch_size),
        input_shape(input_shape),
        input_channels(input_channels),
        output_channels(output_channels),
        kernel_size(kernel_size),
        stride(stride),
        padding_n4(padding_n4),
        dilation(dilation),
        groups(groups),
        input_layout(input_layout),
        input_dtype(input_dtype),
        output_dtype(output_dtype),
        weight_tensor(weight_tensor),
        bias_tensor(bias_tensor),
        conv_config(conv_config),
        compute_config(compute_config),
        device(device) {}

    std::tuple<std::tuple<IOShape, IOShape>, std::array<uint32_t, 4>> get_input_slice_and_padding(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const {
        auto [output_slice_height_start, output_slice_width_start] = output_slice_start;
        auto [output_slice_height_end, output_slice_width_end] = output_slice_end;
        auto [input_height, input_width] = input_shape;

        // Calculate required input slice range based on output slice
        // Formula: input_start = (output_start * stride) - padding
        // Formula: input_end = ((output_end - 1) * stride) - padding + dilated_kernel_size
        int input_slice_height_start = (output_slice_height_start * stride[0]) - padding_n4[0];
        int input_slice_height_end = ((output_slice_height_end - 1) * stride[0]) - padding_n4[0] +
                                     ((kernel_size[0] - 1) * (dilation[0] - 1)) + kernel_size[0];
        int input_slice_width_start = (output_slice_width_start * stride[1]) - padding_n4[2];
        int input_slice_width_end = ((output_slice_width_end - 1) * stride[1]) - padding_n4[2] +
                                    ((kernel_size[1] - 1) * (dilation[1] - 1)) + kernel_size[1];

        // Calculate padding needed if input slice extends beyond input tensor
        uint32_t pad_top = std::max<int>(0, -input_slice_height_start);
        uint32_t pad_bottom = std::max<int>(0, input_slice_height_end - input_height);
        uint32_t pad_left = std::max<int>(0, -input_slice_width_start);
        uint32_t pad_right = std::max<int>(0, input_slice_width_end - input_width);

        // Clamp input slice to valid input tensor bounds
        input_slice_height_start = std::max<int>(0, input_slice_height_start);
        input_slice_height_end = std::min<int>(input_height, input_slice_height_end);
        input_slice_width_start = std::max<int>(0, input_slice_width_start);
        input_slice_width_end = std::min<int>(input_width, input_slice_width_end);

        // Calculate full output dimensions
        auto [output_height, output_width] = calculate_output_image_size(
            std::array<uint32_t, 2>{input_height, input_width}, kernel_size, stride, padding_n4, dilation);

        // Special handling for edges: if output slice starts/ends at tensor boundary,
        // use the full original padding and reset input slice to tensor boundary
        if (output_slice_height_start == 0) {
            pad_top = padding_n4[0];
            input_slice_height_start = 0;
        }
        if (output_slice_height_end == output_height) {
            pad_bottom = padding_n4[1];
            input_slice_height_end = input_height;
        }
        if (output_slice_width_start == 0) {
            pad_left = padding_n4[2];
            input_slice_width_start = 0;
        }
        if (output_slice_width_end == output_width) {
            pad_right = padding_n4[3];
            input_slice_width_end = input_width;
        }
        uint32_t input_slice_height = input_slice_height_end - input_slice_height_start;
        uint32_t input_slice_width = input_slice_width_end - input_slice_width_start;
        uint32_t output_slice_width = output_slice_width_end - output_slice_width_start;
        // Apply width rounding and adjust right padding if necessary
        uint32_t width_rounding_value =
            (conv_config.output_layout == tt::tt_metal::Layout::TILE) ? tt::constants::TILE_HEIGHT : 1;

        bool single_slice =
            (input_slice_height == std::get<0>(input_shape)) && (input_slice_width == std::get<1>(input_shape));

        if (output_slice_width % width_rounding_value != 0 && !single_slice) {
            uint32_t additional_padded_width = width_rounding_value - (output_slice_width % width_rounding_value);
            log_trace(
                tt::LogOp,
                "Conv2d DRAM Slicing: Additional padding of {} added to the right side.",
                additional_padded_width);
            pad_right += additional_padded_width * stride[1];  // Adjust right padding
        }

        return {
            {{input_slice_height_start, input_slice_width_start}, {input_slice_height_end, input_slice_width_end}},
            {pad_top, pad_bottom, pad_left, pad_right}};
    }

    std::tuple<IOShape, IOShape> get_input_slice(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const override {
        return std::get<0>(get_input_slice_and_padding(output_slice_start, output_slice_end));
    }

    uint32_t get_L1_usage(
        const IOShape& output_slice_start,
        const IOShape& output_slice_end,
        const op_slicing::Op2DSliceConfig& slice_config) const override {
        // Remove this->conv_config from scope so that for each slice, conv_config can be calculated independently.
        auto conv_config = this->conv_config;
        bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
        TT_FATAL(!mm_conv, "Conv2D DRAM with matmul should never use the slicing code path.");

        auto [input_slicing, slice_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_slice_start, input_slice_end] = input_slicing;
        auto [input_slice_height_start, input_slice_width_start] = input_slice_start;
        auto [input_slice_height_end, input_slice_width_end] = input_slice_end;
        auto input_slice_height = input_slice_height_end - input_slice_height_start;
        auto input_slice_width = input_slice_width_end - input_slice_width_start;

        auto [output_slice_height, output_slice_width] = calculate_output_image_size(
            {input_slice_height, input_slice_width}, kernel_size, stride, slice_padding, dilation);
        auto compute_grid = device->compute_with_storage_grid_size();
        log_trace(
            tt::LogOp,
            "Conv2D DRAM Auto Slice Max Input Size : {}x{}, Max Output Size : {}x{}",
            input_slice_height,
            input_slice_width,
            output_slice_height,
            output_slice_width);

        auto sliced_input_tensor_memory_config = get_input_memory_config(output_slice_start, output_slice_end);
        if (!conv_config.shard_layout.has_value()) {
            conv_config.shard_layout = sliced_input_tensor_memory_config.memory_layout();
        }
        auto conv_L1_usage = calculate_L1_usage_for_conv_op(
            *device,
            batch_size,
            input_channels,
            output_channels,
            input_slice_height,
            input_slice_width,
            output_slice_height,
            output_slice_width,
            kernel_size,
            stride,
            slice_padding,
            dilation,
            groups,
            bias_tensor.has_value(),
            input_dtype,
            output_dtype,
            input_layout,
            compute_grid,
            false,
            conv_config.shard_layout.value(),
            compute_config,
            conv_config,
            sliced_input_tensor_memory_config);

        log_trace(
            tt::LogOp,
            "Conv DRAM Auto slicing: num_slices = {}, input_memory_config = {}, L1 usage = {}",
            slice_config.num_slices,
            sliced_input_tensor_memory_config,
            conv_L1_usage);
        return std::max(conv_L1_usage.halo_input_size + conv_L1_usage.halo_output_size, conv_L1_usage.total_size);
    }

    tt::tt_metal::MemoryConfig get_input_memory_config(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const override {
        auto compute_grid_size = device->compute_with_storage_grid_size();
        auto conv_config = this->conv_config;

        auto [input_slicing, slice_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_start, input_end] = input_slicing;
        uint32_t input_slice_height = std::get<0>(input_end) - std::get<0>(input_start);
        uint32_t input_slice_width = std::get<1>(input_end) - std::get<1>(input_start);
        // Use padded output dimensions to match what the halo op actually produces.
        // The halo output is tile-aligned, so edge slices get additional padding
        // (e.g., output width 4 pads to 32). Without this, the shard spec is computed
        // for the unpadded dimensions, leading to L1 underestimation.
        auto [output_slice_height, output_slice_width] = calculate_output_image_size(
            {input_slice_height, input_slice_width}, kernel_size, stride, slice_padding, dilation);

        bool single_slice =
            (input_slice_height == std::get<0>(input_shape)) && (input_slice_width == std::get<1>(input_shape));

        if (!conv_config.shard_layout.has_value()) {
            if (!conv_config.weights_dtype.has_value()) {
                conv_config.weights_dtype = weight_tensor.dtype();
            }
            conv_config = determine_conv_config_for_auto_shard(
                *device,
                conv_config,
                false,
                batch_size,
                input_channels,
                output_channels,
                output_slice_height,
                output_slice_width,
                weight_tensor.logical_shape()[3],
                input_slice_height,
                input_slice_width,
                device->compute_with_storage_grid_size(),
                input_layout,
                input_dtype,
                output_dtype,
                std::nullopt,
                kernel_size,
                stride,
                dilation,
                padding_n4,
                groups,
                bias_tensor.has_value(),
                compute_config);
        }
        TT_FATAL(conv_config.shard_layout.has_value(), " Conv2D DRAM Slicing must have a shard layout set.");

        ShardOrientation shard_orientation =
            conv_config.transpose_shards ? ShardOrientation::COL_MAJOR : ShardOrientation::ROW_MAJOR;
        auto sliced_input_tensor_memory_config = std::get<1>(determine_input_memory_config(
            conv_config.shard_layout.value(),
            shard_orientation,
            batch_size,
            ttnn::Shape({batch_size, input_slice_height, input_slice_width, input_channels}),
            ttnn::Shape({batch_size, output_slice_height, output_slice_width, output_channels}),
            false,
            compute_grid_size,
            input_layout,
            single_slice ? BufferType::L1 : BufferType::DRAM,
            tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment()));
        return sliced_input_tensor_memory_config;
    }

    std::string name() const override { return "Conv2D"; }

    std::vector<ttnn::Tensor> run_L1_op(
        const ttnn::Tensor& sliced_input_tensor,
        const IOShape& output_slice_start,
        const IOShape& output_slice_end) override {
        // Use helper function to calculate slice bounds and padding
        auto [input_slicing, this_op_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_slice_start, input_slice_end] = input_slicing;
        auto [input_slice_height_start, input_slice_width_start] = input_slice_start;
        auto [input_slice_height_end, input_slice_width_end] = input_slice_end;
        // Calculate dimensions directly from result
        uint32_t input_slice_height = input_slice_height_end - input_slice_height_start;
        uint32_t input_slice_width = input_slice_width_end - input_slice_width_start;

        if (!conv_config.shard_layout.has_value() && sliced_input_tensor.is_sharded()) {
            conv_config.shard_layout = sliced_input_tensor.memory_config().memory_layout();
        }
        auto conv_config_l1 = conv_config;

        conv_config_l1.deallocate_activation = true;
        conv_config_l1.reallocate_halo_output = reallocate_halo_output;

        // Force Conv2d_L1 to always output tiled layout to reduce CB Memory usage.
        conv_config_l1.output_layout = Layout::TILE;

        struct HaloFusionGuard {
            explicit HaloFusionGuard(bool ok) { g_halo_fusion_ok = ok; }
            ~HaloFusionGuard() { g_halo_fusion_ok = false; }
        } halo_fusion_guard(!reallocate_halo_output);
        auto conv2d_result = conv2d_L1(
            sliced_input_tensor,
            weight_tensor,
            device,
            input_channels,
            output_channels,
            batch_size,
            input_slice_height,
            input_slice_width,
            kernel_size,
            stride,
            this_op_padding,
            dilation,
            groups,
            output_dtype,
            bias_tensor,
            conv_config_l1,
            compute_config,
            l1_op_output_memory_config);
        weight_tensor = std::get<3>(conv2d_result);
        if (bias_tensor.has_value()) {
            bias_tensor->get() = std::get<4>(conv2d_result).value();
        }
        return {std::get<0>(conv2d_result)};
    }
};

// This function is used for DRAM Slicing
// It divides the output tensor into slices, and calculates the corresponding input slices.
// Uses ttnn::slice to slice the input tensor and bring it to L1.
// Calls conv2d_L1 to perform the convolution on the sliced input tensor.
// Finally, it uses ttnn::experimental::slice_write to write the output tensor back to DRAM.
// The function is called in a loop for each slice of the output tensor.
// The Conv2dSliceConfig is used to determine the slicing configuration. The dimension along which it is sliced, and the
// number of such slices.
// Conv2dConfig does not control the final output, but rather the conv2d_L1 function that is called internally.
Result conv2d_DRAM(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor_arg,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config_,
    const std::optional<const Conv2dSliceConfig>& dram_slice_config_) {
    Conv2dConfig conv_config = conv_config_.value_or(Conv2dConfig());
    const DataType output_dtype = dtype.value_or(input_tensor.dtype());
    std::array<uint32_t, 4> padding_n4 = sliding_window::get_pair_n4_padding(padding);
    bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
    // Use weights_dtype from config if set, otherwise use weight tensor's dtype
    DataType weight_dtype = conv_config.weights_dtype.value_or(weight_tensor_arg.dtype());
    DeviceComputeKernelConfig compute_config =
        compute_config_.value_or(get_conv_default_compute_kernel_config(device, input_tensor.dtype(), weight_dtype));
    TT_FATAL(
        !conv_config.override_output_sharding_config,
        "Conv2D DRAM slicing doesn't support override_output_sharding_config.");

    keep_unfolded_if_weights_prepared_unfolded(conv_config, weight_tensor_arg, in_channels, kernel_size, stride);
    // Fold the input tensor if required - this may update mm_conv after folding
    const auto pre_fold_stride = stride;
    const auto pre_fold_kernel = kernel_size;
    ttnn::Tensor input_tensor_on_device = fold_input_tensor_if_required(
        input_tensor,
        device,
        batch_size,
        input_height,
        input_width,
        in_channels,
        kernel_size,
        stride,
        dilation,
        padding_n4,
        mm_conv,
        conv_config);
    // The slices below run conv2d_L1 with the folded shape (stride 1), so conv2d_L1 can no longer fold the weights
    // itself: it would fold them with stride 1, i.e. not at all, and fail (or mis-compute) whenever kernel != stride
    // (e.g. 3x3/s2 -> 2x2/s1).  Fold host weights here with the original stride and tell the slices that the
    // operands are already folded.  Device weights returned by an earlier call were prepared folded already.
    const bool folded_here = pre_fold_stride != stride;
    std::optional<ttnn::Tensor> pre_folded_weight;
    if (folded_here && pre_fold_kernel != pre_fold_stride) {
        if (!is_device_tensor(weight_tensor_arg)) {
            pre_folded_weight = fold_conv_weights_for_stride(weight_tensor_arg, pre_fold_stride);
        }
        conv_config.enable_kernel_stride_folding = false;
    }
    const ttnn::Tensor& weight_tensor = pre_folded_weight.has_value() ? pre_folded_weight.value() : weight_tensor_arg;
    // A host input (e.g. the host-folded stem image) stays on the host for the direct single-slice path below:
    // conv2d_L1 then uploads it straight into its sharded layout instead of DRAM + an interleaved-to-sharded copy
    // (ttsim, 20 cores, YOLOv8n stem @320: that copy was 145k of a 165k conv).  TT_CONV_STEM_HOST_SHARD=0 disables.
    const char* host_env = std::getenv("TT_CONV_STEM_HOST_SHARD");
    const bool keep_host_input = !is_device_tensor(input_tensor_on_device) && !mm_conv &&
                                 (host_env == nullptr || std::string_view(host_env) != "0");
    if (!is_device_tensor(input_tensor_on_device) && !keep_host_input) {
        input_tensor_on_device =
            ttnn::operations::core::to_device(input_tensor_on_device, device, ttnn::DRAM_MEMORY_CONFIG);
    }

    // After folding, check if this can be implemented as matmul and delegate to conv2d_L1
    // Note: mm_conv may have been updated by fold_input_tensor_if_required
    if (mm_conv) {
        return conv2d_L1(
            input_tensor_on_device,
            weight_tensor,
            device,
            in_channels,
            out_channels,
            batch_size,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding_n4,
            dilation,
            groups,
            output_dtype,
            bias_tensor,
            conv_config,
            compute_config_,
            memory_config_);
    }

    // DRAM slicing path - only executed when mm_conv is false
    const bool should_deallocate_act = conv_config.deallocate_activation && !input_tensor.memory_config().is_dram();
    ttnn::Tensor weight_tensor_on_device;
    std::optional<ttnn::Tensor> bias_tensor_on_device;
    if (memory_config_.has_value()) {
        log_warning(
            tt::LogOp,
            "Conv2D DRAM doesn't support specifying memory config, as the output will always be DRAM Interleaved");
    }

    TT_FATAL(
        !(conv_config.output_layout == Layout::ROW_MAJOR && output_dtype == DataType::BFLOAT8_B),
        "Conv output can't be in Row Major if output dtype is BFloat8_B.");

    auto [output_height, output_width] =
        calculate_output_image_size({input_height, input_width}, kernel_size, stride, padding_n4, dilation);

    if (!conv_config.weights_dtype.has_value()) {
        conv_config.weights_dtype = weight_tensor.dtype();
    }

    const auto unflattened_input_shape = ttnn::Shape{batch_size, input_height, input_width, in_channels};
    TT_FATAL(
        keep_host_input || input_tensor_on_device.memory_config().is_dram(),
        "Conv DRAM expects the input tensor to be in DRAM.");
    TT_FATAL(
        keep_host_input || input_tensor_on_device.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Input Tensor to Conv DRAM should be in Interleaved Memory Layout");

    ttnn::Tensor dram_output_tensor = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({batch_size, output_height, output_width, out_channels}),
            tt::tt_metal::TensorLayout(
                output_dtype,
                tt::tt_metal::PageConfig(conv_config.output_layout),
                MemoryConfig{
                    TensorMemoryLayout::INTERLEAVED,
                    BufferType::DRAM,
                })),
        device);

    weight_tensor_on_device = weight_tensor;
    bias_tensor_on_device = bias_tensor;
    auto slice_attr = Conv2dSliceAttr(
        batch_size,
        {input_height, input_width},
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding_n4,
        dilation,
        groups,
        input_tensor.layout(),
        input_tensor.dtype(),
        output_dtype,
        std::ref(weight_tensor_on_device),
        bias_tensor_on_device.has_value() ? std::make_optional(std::ref(bias_tensor_on_device.value())) : std::nullopt,
        conv_config,
        compute_config,
        device);

    // When the auto slice search would pick a single slice (everything fits in L1), run the L1 conv directly on the
    // flattened [1, 1, N*H*W, C] input.  run_sliced_op would do the same, but only after reshaping the input to
    // [N, H, W, C] (and the output back), which for a TILE tensor with H % 32 != 0 is a full re-layout on device:
    // ttsim, 20 cores, 80x80x16 3x3 conv: 7.3k clocks of reshape around a 3.3k conv.  TT_CONV_DRAM_SINGLE_SLICE_DIRECT=0
    // restores the old route.
    bool direct_single_slice = false;
    {
        const char* env = std::getenv("TT_CONV_DRAM_SINGLE_SLICE_DIRECT");
        const auto& in_shape = input_tensor_on_device.logical_shape();
        const bool flat_input = in_shape.rank() == 4 && in_shape[0] == 1 && in_shape[1] == 1 &&
                                in_shape[2] == batch_size * input_height * input_width;
        const bool auto_slices = !(dram_slice_config_.has_value() && dram_slice_config_->num_slices > 0);
        if ((env == nullptr || std::string_view(env) != "0") && flat_input && auto_slices) {
            const auto cfg = ttnn::operations::op_slicing::determine_slice_config(
                &slice_attr,
                unflattened_input_shape,
                dram_output_tensor.logical_shape(),
                dram_slice_config_,
                dram_output_tensor.layout(),
                device);
            direct_single_slice = cfg.num_slices == 1;
            // The halo-output move only defragments L1: the freed sharded input leaves a hole above the halo
            // output, which would shrink the space left for circular buffers.  With at least twice the estimated
            // L1 usage free, the hole cannot matter; skip the move.  ttsim, 20 cores, 80x80x16 3x3 conv: the move
            // is ~720 clocks of a ~7.4k conv.  TT_CONV_DRAM_HALO_MOVE=1 keeps it.
            const char* move_env = std::getenv("TT_CONV_DRAM_HALO_MOVE");
            if (direct_single_slice && (move_env == nullptr || std::string_view(move_env) != "1")) {
                const uint32_t usage = slice_attr.get_L1_usage({0, 0}, {output_height, output_width}, cfg);
                const auto free_l1 = device->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_free_bytes;
                slice_attr.reallocate_halo_output = !(free_l1 >= 2ull * usage);
            }
        }
    }
    if (direct_single_slice) {
        dram_output_tensor.deallocate(true);
        const MemoryConfig dram_mc{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        slice_attr.l1_op_output_memory_config = dram_mc;
        auto out = slice_attr.run_L1_op(input_tensor_on_device, {0, 0}, {output_height, output_width});
        dram_output_tensor = out[0].memory_config() == dram_mc ? out[0] : ttnn::to_memory_config(out[0], dram_mc);
    } else {
        if (!is_device_tensor(input_tensor_on_device)) {
            input_tensor_on_device =
                ttnn::operations::core::to_device(input_tensor_on_device, device, ttnn::DRAM_MEMORY_CONFIG);
        }
        input_tensor_on_device =
            ttnn::reshape(input_tensor_on_device, unflattened_input_shape, unflattened_input_shape);
        std::vector<std::reference_wrapper<Tensor>> output_tensors = {std::ref(dram_output_tensor)};
        ttnn::operations::op_slicing::run_sliced_op(
            input_tensor_on_device, output_tensors, &slice_attr, dram_slice_config_);
    }

    if (should_deallocate_act) {
        input_tensor_on_device.deallocate(true);
    }
    const auto flattened_output_shape = flatten_4d_shape(dram_output_tensor.logical_shape());
    const auto flattened_padded_output_shape = flatten_4d_shape(dram_output_tensor.padded_shape());

    dram_output_tensor = ttnn::reshape(dram_output_tensor, flattened_output_shape, flattened_padded_output_shape);

    return {dram_output_tensor, output_height, output_width, weight_tensor_on_device, bias_tensor_on_device};
}

namespace {

// A buffer in L1 that move_flat_tensors_to_l1 made, for a tensor that was in DRAM or for one that was in L1.
struct MovedFlatTensor {
    size_t buffer;
    bool was_in_dram;
};

// A conv2d sequence (ttnn::begin_conv2d_sequence): the flat convs accepted but not launched yet.
struct FlatSequence {
    bool active = false;
    std::optional<QueueId> queue;  // the one they were called on
    ttnn::prim::Conv2dFlatParams params;
    ttnn::prim::Conv2dFlatInputs inputs;
    uint64_t l1_bytes = 0;               // the most that one of them needs in a program of its own, as it was accepted
    std::vector<MovedFlatTensor> moved;  // those among the inputs; no other has a face_rows_per_core
};
thread_local FlatSequence g_flat_sequence;

// The index of a tensor among those of the sequence, where it is added if it is new.
// 32x32 tiles with everything in its usual place, as the kernels read and write them.
bool has_flat_tiles(const ttnn::Tensor& t) {
    const auto& tile = t.tensor_spec().tile();
    return t.layout() == Layout::TILE && tile.get_height() == tt::constants::TILE_HEIGHT &&
           tile.get_width() == tt::constants::TILE_WIDTH && !tile.get_transpose_of_faces() &&
           !tile.get_transpose_within_face();
}

uint32_t flat_tensor_index(const ttnn::Tensor& tensor) {
    auto& tensors = g_flat_sequence.inputs.tensors;
    const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const ttnn::Tensor& known) {
        return known.buffer() == tensor.buffer() && known.tensor_spec() == tensor.tensor_spec();
    });
    if (it != tensors.end()) {
        return it - tensors.begin();
    }
    tensors.push_back(tensor);
    return tensors.size() - 1;
}

// Bytes of a core's L1 for buffers, and of those the free ones.
std::pair<uint64_t, uint64_t> flat_l1(MeshDevice* device) {
    return {
        device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1),
        ttnn::operations::core::available_program_l1_capacity(device)};
}

bool flat_steps_fit(
    const ttnn::prim::Conv2dFlatParams& params, const ttnn::prim::Conv2dFlatInputs& inputs, uint32_t max_code) {
    auto* device = inputs.tensors.front().device();
    return params.steps.size() <= ttnn::prim::CONV2D_FLAT_MAX_STEPS &&
           ttnn::prim::conv2d_flat_code(params, inputs) <= max_code &&
           ttnn::prim::conv2d_flat_l1_bytes(params, inputs) <=
               ttnn::operations::core::available_program_l1_capacity(device);
}

// A program of steps of a sequence: which ones, in the order and on the cores that conv2d_flat_schedule gives them.
struct FlatProgram {
    std::vector<uint32_t> steps;
    ttnn::prim::Conv2dFlatParams params;

    // Those that run side by side count as one.
    size_t last_step() const {
        size_t s = params.steps.size() - 1;
        while (params.steps[s].beside_previous) {
            --s;
        }
        return s;
    }
    void resize(size_t n) {
        steps.resize(n);
        params.steps.resize(n);
    }
};

// Launches steps of the sequence as one program, as many as fit, and returns which.  How much code a conv takes is only
// estimated (conv2d_flat_code): the kernels may turn out not to fit in the kernel config buffer.
std::vector<uint32_t> launch_flat_steps(
    const ttnn::prim::Conv2dFlatParams& params, const ttnn::prim::Conv2dFlatInputs& inputs) {
    // What ran for the same steps before.
    static std::mutex mutex;
    static std::unordered_map<std::uint64_t, FlatProgram> known;
    auto* device = inputs.tensors.front().device();
    const auto [l1_size, l1_free] = flat_l1(device);
    const auto conflicts = ttnn::prim::conv2d_flat_conflicts(params, inputs);
    std::vector<tt::tt_metal::TensorSpec> specs;
    for (const auto& t : inputs.tensors) {
        specs.push_back(t.tensor_spec());
    }
    const auto grid = device->compute_with_storage_grid_size();
    uint32_t max_code = ttnn::prim::conv2d_flat_max_code(device);
    const std::uint64_t key = ttsl::hash::hash_objects_with_default_seed(
        params,
        specs,
        conflicts,
        static_cast<uint32_t>(device->arch()),
        grid.x,
        grid.y,
        l1_size,
        l1_free,
        max_code,
        ttnn::prim::conv2d_flat_switches(),
        ttnn::prim::conv2d_flat_side_by_side());
    const auto launch = [&](const FlatProgram& program) {
        ttnn::prim::conv2d_flat(program.params, inputs);
        // A graph capture without dispatch does not compile the kernels: they may yet turn out not to fit.
        if (!ttnn::device_operation::detail::graph_capture_blocks_dispatch()) {
            const std::lock_guard lock(mutex);
            known.emplace(key, program);
        }
        return program.steps;
    };
    std::optional<FlatProgram> remembered;
    {
        const std::lock_guard lock(mutex);
        if (const auto it = known.find(key); it != known.end()) {
            remembered = it->second;
        }
    }
    if (remembered.has_value()) {
        return launch(*remembered);
    }

    for (uint32_t attempt = 1;; ++attempt) {
        const auto schedule = ttnn::prim::conv2d_flat_schedule(params, inputs, conflicts, l1_size, l1_free, max_code);
        FlatProgram program{
            .params = {
                .compute_kernel_config = params.compute_kernel_config,
                .face_rows_per_core = params.face_rows_per_core}};
        for (const auto& [index, step] : schedule) {
            program.steps.push_back(index);
            program.params.steps.push_back(step);
        }
        // Without the last steps, those that run side by side at once, until it fits.
        while (program.steps.size() > 1 && !flat_steps_fit(program.params, inputs, max_code)) {
            const size_t last = program.last_step();
            program.resize(std::max<size_t>(last, 1));
            if (last == 0) {
                program.params.steps[0] = params.steps[program.steps[0]];  // alone, as it was
            }
        }
        try {
            return launch(program);
        } catch (const std::exception& e) {
            if (program.steps.size() == 1) {
                throw;
            }
            // Which limit it was differs between chips and builds; an error that is not about the size comes back from
            // the convs one by one, which is where this ends after a few attempts.
            log_debug(
                tt::LogOp, "conv2d sequence: {} convs do not run as one program: {}", program.steps.size(), e.what());
            // With about as much code another one does not fit either.
            max_code = attempt < 6 ? ttnn::prim::conv2d_flat_code(program.params, inputs) / 32 * (32 - attempt) : 0;
        }
    }
}

// If move_flat_tensors_to_l1 made the buffer of the tensor: its entry.
const MovedFlatTensor* find_moved(const ttnn::Tensor& tensor, const std::vector<MovedFlatTensor>& moved) {
    const auto it = std::ranges::find(moved, tensor.buffer()->unique_id(), &MovedFlatTensor::buffer);
    return it != moved.end() ? &*it : nullptr;
}

// The tensors of the sequence that move_flat_tensors_to_l1 may replace, in the order in which they are written: those
// whose contents nobody can ask for later.  The caller has dropped them, no other tensor shares their memory, which
// they own (those of unit_mesh::aggregate do not), and convs of the sequence write all channels that any of them reads.
std::vector<uint32_t> movable_flat_tensors(
    const ttnn::prim::Conv2dFlatParams& params,
    const ttnn::prim::Conv2dFlatInputs& inputs,
    const std::vector<MovedFlatTensor>& moved) {
    const char* env = std::getenv("TT_CONV_FLAT_L1");
    if (env != nullptr && std::string_view(env) == "0") {
        return {};
    }
    const auto& tensors = inputs.tensors;
    struct Use {
        std::vector<std::pair<uint32_t, uint32_t>> written;  // channels [first, second)
        bool is_read = false;
        bool is_other = false;  // a weight, or something is read that is not from the convs before
    };
    std::vector<Use> uses(tensors.size());
    std::vector<uint32_t> order;  // of the first writes
    const auto read = [&](uint32_t index, uint32_t begin, uint32_t channels) {
        auto& use = uses[index];
        use.is_read = true;
        std::sort(use.written.begin(), use.written.end());
        const uint32_t end = begin + channels;
        for (const auto& [first, last] : use.written) {
            if (first <= begin) {
                begin = std::max(begin, last);
            }
        }
        use.is_other |= begin < end;
    };
    for (const auto& step : params.steps) {
        read(step.input, step.input_channel_offset, step.in_channels);
        if (step.residual.has_value()) {
            read(*step.residual, step.residual_channel_offset, step.out_channels);
        }
        if (step.kernel != ttnn::prim::CONV2D_FLAT_UPSAMPLE) {
            uses[step.weights].is_other = true;
        }
        if (step.bias.has_value()) {
            uses[*step.bias].is_other = true;
        }
        auto& written = uses[step.output].written;
        if (written.empty()) {
            order.push_back(step.output);
        }
        written.emplace_back(step.output_channel_offset, step.output_channel_offset + step.out_channels);
    }
    std::erase_if(order, [&](uint32_t index) {
        const auto& tensor = tensors[index];
        const auto& storage = tensor.device_storage();
        return !uses[index].is_read || uses[index].is_other || find_moved(tensor, moved) != nullptr ||
               tensor.tensor_attributes.use_count() != 1 || !storage.is_sole_owner_of_device_memory() ||
               !storage.is_root_allocated() || !storage.get_root_mesh_buffer().unique_id().has_value() ||
               storage.get_coords().size() != tensor.device()->num_devices();
    });
    return order;
}

// What a program can count on while tensors of the sequence are in L1: enough for any step alone, as it was accepted,
// or with the groups that choose_flat_groups gives it.
uint64_t flat_l1_for_programs(uint64_t l1_size) { return std::max(g_flat_sequence.l1_bytes, l1_size / 2); }

// Whether another tensor that takes so many bytes of every bank may be there, besides those that have been moved.
bool may_move_to_l1(uint64_t bytes, uint64_t moved_bytes, uint64_t l1_size, uint64_t l1_free) {
    return moved_bytes + bytes <= l1_size / 4 && bytes + flat_l1_for_programs(l1_size) <= l1_free;
}

uint64_t flat_moved_bytes(const ttnn::prim::Conv2dFlatInputs& inputs, const std::vector<MovedFlatTensor>& moved) {
    uint64_t bytes = 0;
    for (const auto& tensor : inputs.tensors) {
        bytes += find_moved(tensor, moved) != nullptr ? tensor.buffer()->aligned_size_per_bank() : 0;
    }
    return bytes;
}

uint64_t bytes_per_l1_bank(const tt::tt_metal::TensorSpec& spec, MeshDevice* device) {
    const auto& allocator = *device->allocator();
    return spec.compute_consumed_memory_bytes_per_bank(
        allocator.get_alignment(tt::tt_metal::BufferType::L1), allocator.get_num_banks(tt::tt_metal::BufferType::L1));
}

// Puts these tensors into L1 if they are in DRAM, before the convs that write them are launched: the convs that read
// them then do not wait for the banks of the DRAM.  Some are not interleaved there, but stay on the cores that write
// them (Conv2dFlatParams::face_rows_per_core); for that, tensors that are in L1 already are replaced, too.  Up to a
// quarter of L1; for the others there may be room before the next program.  TT_CONV_FLAT_L1=0 turns it off.
void move_flat_tensors_to_l1(
    ttnn::prim::Conv2dFlatParams& params,
    ttnn::prim::Conv2dFlatInputs& inputs,
    const std::vector<uint32_t>& movable,
    std::vector<MovedFlatTensor>& moved) {
    auto& tensors = inputs.tensors;
    params.face_rows_per_core.resize(tensors.size());
    if (movable.empty()) {
        return;
    }
    auto* device = tensors.front().device();
    const auto places = ttnn::prim::conv2d_flat_places(params, inputs);
    const auto& allocator = *device->allocator();
    // Counted here, not by what is free: so that the choice, and with it the programs, is the same whatever else is in
    // L1 (as long as half of it is left), and in a graph capture without dispatch, which allocates nothing.
    uint64_t moved_bytes = flat_moved_bytes(inputs, moved);
    for (const uint32_t index : movable) {
        auto& tensor = tensors[index];
        if (!tensor.memory_config().is_dram() && places[index] == 0) {
            continue;
        }
        const auto& spec = tensor.tensor_spec();
        tt::tt_metal::TensorSpec in_l1(
            spec.logical_shape(), spec.tensor_layout().with_memory_config(ttnn::L1_MEMORY_CONFIG));
        if (places[index] > 0) {
            // So many tile rows that every bank has room for those of a core.
            auto shape = spec.padded_shape();
            shape[-2] = std::max<uint32_t>(
                shape[-2],
                tt::div_up(places[index], 2) * tt::constants::TILE_HEIGHT *
                    allocator.get_num_banks(tt::tt_metal::BufferType::L1));
            in_l1 = tt::tt_metal::TensorSpec(
                spec.logical_shape(),
                tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                    spec.data_type(),
                    spec.page_config(),
                    ttnn::L1_MEMORY_CONFIG,
                    tt::tt_metal::Alignment({shape[-2], shape[-1]})));
        }
        const uint64_t bytes = bytes_per_l1_bank(in_l1, device);
        const auto [l1_size, l1_free] = flat_l1(device);
        if (!may_move_to_l1(bytes, moved_bytes, l1_size, l1_free) ||
            bytes > allocator.get_statistics(tt::tt_metal::BufferType::L1).largest_free_block_bytes) {
            continue;
        }
        const bool was_in_dram = tensor.memory_config().is_dram();
        tensor = ttnn::create_device_tensor(in_l1, device, tensor.tensor_topology());
        moved.push_back({.buffer = tensor.buffer()->unique_id(), .was_in_dram = was_in_dram});
        moved_bytes += bytes;
        params.face_rows_per_core[index] = places[index];
    }
}

// Once it is known which convs follow each other, and where their inputs are going to be: in L1 also what
// move_flat_tensors_to_l1 has room for.  It does that afterwards: the places of a tensor depend on the groups.
void choose_flat_groups(
    ttnn::prim::Conv2dFlatParams& params,
    const ttnn::prim::Conv2dFlatInputs& inputs,
    const std::vector<uint32_t>& movable,
    const std::vector<MovedFlatTensor>& moved) {
    if (params.steps.size() < 2) {
        return;
    }
    std::vector<bool> in_l1;
    for (const auto& tensor : inputs.tensors) {
        in_l1.push_back(tensor.memory_config().is_l1());
    }
    auto* device = inputs.tensors.front().device();
    const auto [l1_size, l1_free] = flat_l1(device);
    uint64_t left = l1_free, moved_bytes = flat_moved_bytes(inputs, moved);
    for (const uint32_t index : movable) {
        const auto& spec = inputs.tensors[index].tensor_spec();
        const uint64_t bytes = bytes_per_l1_bank(
            tt::tt_metal::TensorSpec(
                spec.logical_shape(), spec.tensor_layout().with_memory_config(ttnn::L1_MEMORY_CONFIG)),
            device);
        if (!in_l1[index] && may_move_to_l1(bytes, moved_bytes, l1_size, left)) {
            in_l1[index] = true;
            moved_bytes += bytes;
            left -= bytes;
        }
    }
    params.steps = ttnn::prim::conv2d_flat_choose_groups(
        device->compute_with_storage_grid_size(),
        params.steps,
        in_l1,
        l1_size,
        std::min(l1_free, flat_l1_for_programs(l1_size)));
}

// Launches the first program of the sequence; the steps that are not in it stay.
void run_flat_program() {
    ttnn::set_deferred_work(nullptr);
    // From here on an error leaves the sequence empty.
    auto params = std::exchange(g_flat_sequence.params, {});
    auto inputs = std::exchange(g_flat_sequence.inputs, {});
    auto moved = std::exchange(g_flat_sequence.moved, {});
    const auto movable = movable_flat_tensors(params, inputs, moved);
    choose_flat_groups(params, inputs, movable, moved);
    move_flat_tensors_to_l1(params, inputs, movable, moved);
    const auto queue = ttnn::core::with_command_queue_id(*g_flat_sequence.queue);
    const auto launched = launch_flat_steps(params, inputs);
    g_flat_sequence.params.compute_kernel_config = params.compute_kernel_config;
    for (uint32_t s = 0; s < params.steps.size(); ++s) {
        if (std::find(launched.begin(), launched.end(), s) != launched.end()) {
            continue;
        }
        auto step = params.steps[s];
        auto keep = [&](uint32_t& index) {
            const uint32_t before = index;
            index = flat_tensor_index(inputs.tensors[index]);
            g_flat_sequence.params.face_rows_per_core.resize(g_flat_sequence.inputs.tensors.size());
            g_flat_sequence.params.face_rows_per_core[index] = params.face_rows_per_core[before];
        };
        keep(step.input);
        keep(step.weights);
        if (step.bias.has_value()) {
            keep(*step.bias);
        }
        if (step.residual.has_value()) {
            keep(*step.residual);
        }
        keep(step.output);
        g_flat_sequence.params.steps.push_back(std::move(step));
    }
    for (const auto& tensor : g_flat_sequence.inputs.tensors) {
        if (const auto* entry = find_moved(tensor, moved)) {
            g_flat_sequence.moved.push_back(*entry);
        }
    }
}

void run_flat_sequence() {
    ttnn::set_deferred_work(nullptr);
    while (!g_flat_sequence.params.steps.empty()) {
        run_flat_program();
    }
}

bool flat_windows_overlap(
    const ttnn::Tensor& a, uint32_t a0, uint32_t a1, const ttnn::Tensor& b, uint32_t b0, uint32_t b1) {
    return ttnn::prim::conv2d_flat_same_buffer(*a.buffer(), *b.buffer()) && a0 < b1 && b0 < a1;
}

// Gives the output of a step its mesh topology, like that of any operation: the program returns only the output of its
// last step.
void label_flat_output(ttnn::Tensor output, const std::vector<std::reference_wrapper<const ttnn::Tensor>>& operands) {
    const auto [placements, shape] = ttnn::device_operation::detail::compute_output_placements_and_shape(operands);
    output.update_tensor_topology(
        tt::tt_metal::TensorTopology(shape, placements, output.tensor_topology().mesh_coords()));
}

struct FlatStepTensors {
    ttnn::Tensor input, weights;
    std::optional<ttnn::Tensor> bias, residual;
    ttnn::Tensor output;
};

// Whether ttnn::prim::conv2d_flat can run there, and may.  TT_CONV_FLAT=0 turns it off.
bool runs_flat_convs(MeshDevice* device) {
    const char* env = std::getenv("TT_CONV_FLAT");
    return device->arch() == tt::ARCH::BLACKHOLE && (env == nullptr || std::string_view(env) != "0");
}

// The compute config of flat convs whose caller gives none: HiFi2, where the other convs on Blackhole have HiFi4.  The
// two fidelity phases left out only add the lowest mantissa bit of the bf16 activations.  But every phase also rounds
// the sum in the 16-bit DST once more, so a conv that sums up many products gets no more exact with four phases, and
// takes twice as long.  TT_CONV_FLAT_FIDELITY=4: HiFi4.
DeviceComputeKernelConfig flat_default_compute_config(MeshDevice* device) {
    const char* env = std::getenv("TT_CONV_FLAT_FIDELITY");
    if (env != nullptr && std::string_view(env) == "4") {
        return get_conv_default_compute_kernel_config(device, DataType::BFLOAT16, DataType::BFLOAT16);
    }
    return init_device_compute_kernel_config(
        device->arch(),
        std::nullopt,
        tt::tt_metal::MathFidelity::HiFi2,
        /*default_approx_mode=*/true,
        /*default_fp32_acc=*/false,
        /*default_l1_acc=*/false);
}

// How many convs of a sequence are collected before the first program is launched: more than a program holds, so that
// it can take those that depend on nothing from further on.
constexpr size_t FLAT_LOOKAHEAD = 48;

// Runs the step, or in a sequence adds it to those collected; if they are many, some are launched.
// l1_bytes: that it needs in a program of its own.  No compute_config: an upsample, which goes with any.
void run_flat_step(
    ttnn::prim::Conv2dFlatStep step,
    uint64_t l1_bytes,
    const FlatStepTensors& t,
    const std::optional<DeviceComputeKernelConfig>& requested_compute_config) {
    auto& sequence = g_flat_sequence;
    auto& steps = sequence.params.steps;
    auto other_kind = [&](const ttnn::prim::Conv2dFlatStep& s) {
        return s.activation.has_value() && step.activation.has_value() &&
               !ttnn::prim::same_activation(*s.activation, *step.activation);
    };
    const DeviceComputeKernelConfig compute_config = requested_compute_config.value_or(
        !steps.empty() ? sequence.params.compute_kernel_config : flat_default_compute_config(t.input.device()));
    const QueueId queue = ttnn::core::get_current_command_queue_id_for_thread();
    // A program runs on the mesh coordinates of its first tensor.
    auto coordinates = [](const ttnn::Tensor& tensor) { return tensor.device_storage().get_coords(); };
    // The weights of a step are read while the one before it runs, which must not be the one that writes them.  (By
    // address: a view of its output is another tensor.)
    auto written_by_last_step = [&](const ttnn::Tensor& tensor) {
        return ttnn::prim::conv2d_flat_same_buffer(
            *sequence.inputs.tensors[steps.back().output].buffer(), *tensor.buffer());
    };
    const bool upsample = step.kernel == ttnn::prim::CONV2D_FLAT_UPSAMPLE;  // no weights
    if (!steps.empty() && ((!upsample && written_by_last_step(t.weights)) || (t.bias.has_value() && written_by_last_step(*t.bias)) ||
                           sequence.queue != queue ||
                           !std::ranges::equal(coordinates(sequence.inputs.tensors.front()), coordinates(t.input)) ||
                           sequence.inputs.tensors.front().device() != t.input.device() ||
                           ttsl::hash::hash_objects_with_default_seed(sequence.params.compute_kernel_config) !=
                               ttsl::hash::hash_objects_with_default_seed(compute_config) ||
                           std::any_of(steps.begin(), steps.end(), other_kind))) {
        run_flat_sequence();
    }
    sequence.queue = queue;
    sequence.l1_bytes = steps.empty() ? l1_bytes : std::max(sequence.l1_bytes, l1_bytes);
    sequence.params.compute_kernel_config = compute_config;
    step.input = flat_tensor_index(t.input);
    step.weights = flat_tensor_index(t.weights);
    step.bias = t.bias.has_value() ? std::optional(flat_tensor_index(*t.bias)) : std::nullopt;
    step.residual = t.residual.has_value() ? std::optional(flat_tensor_index(*t.residual)) : std::nullopt;
    step.output = flat_tensor_index(t.output);
    steps.push_back(std::move(step));
    if (steps.size() > FLAT_LOOKAHEAD) {
        run_flat_program();
    }
    if (sequence.active) {
        // Tensors in L1 may take a quarter of it before the convs run.  The rest is what conv2d_flat_choose_layout
        // plans with; and tensors that are lower because of others that the sequence still held stay there after it. If
        // it holds some that the caller has in DRAM, the convs run before any other tensor goes there.
        const uint64_t l1_size = flat_l1(t.input.device()).first;
        ttnn::set_deferred_work(
            run_flat_sequence,
            std::ranges::any_of(sequence.moved, &MovedFlatTensor::was_in_dram)
                ? l1_size
                : std::max(sequence.l1_bytes, l1_size * 3 / 4));
    } else {
        run_flat_sequence();
    }
}

}  // namespace

bool try_upsample_flat(
    const ttnn::Tensor& input,
    std::array<uint32_t, 3> nhw,
    std::array<uint32_t, 2> scale,
    uint32_t channels,
    uint32_t input_channel_offset,
    const ttnn::Tensor& output,
    uint32_t output_channel_offset) {
    constexpr uint32_t T = tt::constants::TILE_WIDTH;
    auto flat_tensor = [](const ttnn::Tensor& t) {
        return is_device_tensor(t) && t.device_storage().is_uniform_storage() &&  // the output is on every device
               has_flat_tiles(t) && t.dtype() == DataType::BFLOAT16 &&
               ttnn::prim::conv2d_flat_memory(t.memory_config()) && t.logical_shape().rank() == 4 &&
               t.logical_shape()[0] == 1 && t.logical_shape()[1] == 1;
    };
    if (!flat_tensor(input) || !runs_flat_convs(input.device()) || !flat_tensor(output) || channels == 0 ||
        channels % T != 0 || input_channel_offset % T != 0 || output_channel_offset % T != 0 ||
        flat_windows_overlap(
            input,
            input_channel_offset,
            input_channel_offset + channels,
            output,
            output_channel_offset,
            output_channel_offset + channels)) {
        return false;
    }
    auto* device = input.device();
    ttnn::prim::Conv2dFlatStep step{
        .input_height = nhw[0] * nhw[1],  // the images need not be told apart
        .input_width = nhw[2],
        .kernel = ttnn::prim::CONV2D_FLAT_UPSAMPLE,
        .stride = scale[0],
        .scale_w = scale[1],
        .in_channels = channels,
        .out_channels = channels,
        .input_channel_offset = input_channel_offset,
        .output_channel_offset = output_channel_offset};
    const auto layout = ttnn::prim::conv2d_flat_layout(device->compute_with_storage_grid_size(), step, /*features=*/{});
    const auto fits = [&]() {
        const auto [l1_size, l1_free] = flat_l1(device);
        return layout.l1_bytes <= std::min(l1_size * 3 / 4, l1_free);
    };
    if (!fits()) {
        ttnn::run_deferred_work();  // the L1 may be that of tensors which only it still uses
        if (!fits()) {
            return false;
        }
    }
    label_flat_output(output, {input});
    step.chunk_rows = layout.chunk_rows;
    run_flat_step(
        std::move(step),
        layout.l1_bytes,
        FlatStepTensors{.input = input, .weights = input, .output = output},
        std::nullopt);
    return true;
}

namespace {

struct FlatConvResult {
    ttnn::Tensor output;
    ttnn::Tensor weights;
    std::optional<ttnn::Tensor> bias;
};

// Weights prepared by try_conv2d_flat are told from every other prepared layout by their [1, 9, C, K] or
// [9, 1, C, K] shape.
bool is_flat_conv_weights(const ttnn::Tensor& w) {
    const auto& s = w.logical_shape();
    return is_device_tensor(w) && w.layout() == Layout::TILE && s.rank() == 4 && s[0] * s[1] == 9 &&
           s[0] != 3 && s[2] % tt::constants::TILE_WIDTH == 0;
}

// The bias such a call returns: [1, 1, 32, K], every row the bias.
bool is_flat_conv_bias(const ttnn::Tensor& b, uint32_t out_channels) {
    return is_device_tensor(b) && b.layout() == Layout::TILE &&
           b.logical_shape() == ttnn::Shape({1, 1, tt::constants::TILE_HEIGHT, out_channels});
}

// Runs the conv as ttnn::prim::conv2d_flat if it is one that op covers: 1x1, or 3x3 with padding 1, stride 1 or 2 and
// one image; bf16 TILE in and out, interleaved in DRAM or L1, no sharding wishes, weights and bias on the host or
// prepared by an earlier such call.
std::optional<FlatConvResult> try_conv2d_flat(
    const ttnn::Tensor& input,
    const ttnn::Tensor& weights,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    const std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>>& padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias,
    const Conv2dConfig& config,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config,
    const std::optional<const ttnn::Tensor>& residual,
    const std::optional<const ttnn::Tensor>& output,
    uint32_t output_channel_offset,
    uint32_t input_channel_offset,
    uint32_t residual_channel_offset) {
    if (!runs_flat_convs(device)) {
        return std::nullopt;
    }
    auto flat_tensor = [](const ttnn::Tensor& t, uint32_t rows, uint32_t channels_end) {
        const auto& s = t.logical_shape();
        return is_device_tensor(t) && t.device_storage().is_uniform_storage() &&  // the output is on every device
               has_flat_tiles(t) && t.dtype() == DataType::BFLOAT16 &&
               ttnn::prim::conv2d_flat_memory(t.memory_config()) && s.rank() == 4 && s[0] == 1 && s[1] == 1 &&
               s[2] == rows && channels_end <= s[3];
    };
    const uint32_t s = stride[0];
    const auto pad = sliding_window::get_pair_n4_padding(padding);
    const uint32_t k = kernel_size[0];
    const bool covered_3x3 = k == 3 && batch_size == 1 && pad == std::array<uint32_t, 4>{1, 1, 1, 1} &&
                             input_width >= 2 &&
                             (s == 1 || (s == 2 && input_height % 2 == 0 && input_width % 2 == 0));
    // Weights on the device are the matrix of a matmul only for the convs that run as one.
    const bool covered_1x1 = k == 1 && s == 1 && input_channel_offset % tt::constants::TILE_WIDTH == 0 &&
                             use_matmul_for_1x1_conv(kernel_size, stride, pad, dilation, groups, config);
    if (!(covered_3x3 || covered_1x1) || groups != 1 || kernel_size[1] != k || stride[1] != s ||
        dilation != std::array<uint32_t, 2>{1, 1} || in_channels % 16 != 0 || input_channel_offset % 16 != 0 || residual_channel_offset % 16 != 0 ||
        slice_config.has_value() || dtype.value_or(DataType::BFLOAT16) != DataType::BFLOAT16 ||
        config.weights_dtype.value_or(DataType::BFLOAT16) != DataType::BFLOAT16 || config.shard_layout.has_value() ||
        config.core_grid.has_value() || config.override_sharding_config || config.act_block_h_override != 0 ||
        config.act_block_w_div != 1 || config.output_layout != Layout::TILE ||
        config.padding_mode != sliding_window::PaddingMode::Zeros) {
        return std::nullopt;
    }
    const uint32_t rows = batch_size * input_height;  // the images of a 1x1 conv need not be told apart
    const uint32_t out_rows = (rows / s) * (input_width / s);
    if (!flat_tensor(input, rows * input_width, input_channel_offset + in_channels)) {
        return std::nullopt;
    }
    if (output.has_value() ? !flat_tensor(*output, out_rows, output_channel_offset + out_channels)
                           : !(memory_config.has_value() && ttnn::prim::conv2d_flat_memory(*memory_config))) {
        return std::nullopt;
    }
    const uint32_t output_end =
        output_channel_offset + tt::round_up(out_channels, tt::constants::TILE_WIDTH);  // whole tiles are written
    if (output.has_value() &&
        flat_windows_overlap(
            *output, output_channel_offset, output_end, input, input_channel_offset, input_channel_offset + in_channels)) {
        return std::nullopt;
    }
    if (residual.has_value() &&
        (!flat_tensor(*residual, out_rows, residual_channel_offset + out_channels) ||
         (output.has_value() && residual_channel_offset != output_channel_offset &&
          flat_windows_overlap(
              *output,
              output_channel_offset,
              output_end,
              *residual,
              residual_channel_offset,
              residual_channel_offset + out_channels)))) {
        return std::nullopt;
    }
    const auto flat_shape = ttnn::prim::conv2d_flat_weights_shape(k, in_channels, out_channels, input_channel_offset);
    const bool prepared = is_device_tensor(weights) && has_flat_tiles(weights) &&
                          weights.logical_shape() == flat_shape && weights.dtype() == DataType::BFLOAT16 &&
                          weights.memory_config().is_dram() && !weights.memory_config().is_sharded();
    auto host_values = [&](const ttnn::Tensor& t) {
        return !is_device_tensor(t) && t.layout() == Layout::ROW_MAJOR &&
               (t.dtype() == DataType::BFLOAT16 ||
                (t.dtype() == DataType::FLOAT32 && config.weights_dtype == DataType::BFLOAT16));
    };
    if (prepared) {
        if (bias.has_value() && !(is_flat_conv_bias(*bias, out_channels) && bias->dtype() == DataType::BFLOAT16 &&
                                  bias->memory_config().is_dram() && !bias->memory_config().is_sharded())) {
            return std::nullopt;
        }
    } else if (
        !host_values(weights) || weights.logical_shape() != ttnn::Shape({out_channels, in_channels, k, k}) ||
        (bias.has_value() && (!host_values(*bias) || bias->logical_shape().volume() != out_channels))) {
        return std::nullopt;
    }
    const DeviceComputeKernelConfig compute_config = compute_config_.value_or(flat_default_compute_config(device));
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_config);
    if (fp32_dest_acc_en || dst_full_sync_en) {
        return std::nullopt;
    }
    ttnn::prim::Conv2dFlatStep step{
        .input_height = rows,
        .input_width = input_width,
        .kernel = k,
        .stride = s,
        .in_channels = in_channels,
        .out_channels = out_channels,
        .input_channel_offset = input_channel_offset,
        .residual_channel_offset = residual_channel_offset,
        .output_channel_offset = output.has_value() ? output_channel_offset : 0,
        .fidelity_phases = math_fidelity == tt::tt_metal::MathFidelity::LoFi    ? 1u
                           : math_fidelity == tt::tt_metal::MathFidelity::HiFi2 ? 2u
                           : math_fidelity == tt::tt_metal::MathFidelity::HiFi3 ? 3u
                                                                                : 4u,
        .activation = config.activation};
    if (residual.has_value()) {
        step.residual = 0;  // its index is not known yet
    }
    std::optional<tt::tt_metal::TensorSpec> output_spec;  // of a new one
    uint64_t output_l1 = 0;                               // that it takes in every bank
    if (!output.has_value()) {
        output_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, out_rows, out_channels}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), *memory_config));
        if (memory_config->is_l1()) {
            const auto& allocator = *device->allocator();
            output_l1 = output_spec->compute_consumed_memory_bytes_per_bank(
                allocator.get_alignment(tt::tt_metal::BufferType::L1),
                allocator.get_num_banks(tt::tt_metal::BufferType::L1));
        }
    }
    const auto choose_layout = [&]() {
        const auto [l1_size, l1_free] = flat_l1(device);
        return ttnn::prim::conv2d_flat_choose_layout(
            device, step, input.memory_config().is_l1(), l1_size, l1_free - std::min(l1_free, output_l1));
    };
    auto layout = choose_layout();
    if (!layout.has_value()) {
        ttnn::run_deferred_work();  // the L1 may be that of tensors which only it still uses
        layout = choose_layout();
        if (!layout.has_value()) {
            return std::nullopt;  // the other paths take less L1
        }
    }

    FlatConvResult r;
    r.weights = weights;
    if (bias.has_value()) {
        r.bias = *bias;
    }
    if (!prepared) {
        auto upload = [&](const ttnn::Tensor& host) {
            auto t = ttnn::to_device(ttnn::to_layout(host, Layout::TILE), device, ttnn::DRAM_MEMORY_CONFIG);
            return t.dtype() == DataType::BFLOAT16 ? t : ttnn::typecast(t, DataType::BFLOAT16);
        };
        r.weights = upload(flat_host_weights(weights, flat_shape, input_channel_offset % tt::constants::TILE_WIDTH));
        if (bias.has_value()) {
            r.bias = upload(flat_host_bias(*bias, out_channels));
        }
    }
    r.output = output.has_value() ? *output : ttnn::create_device_tensor(*output_spec, device);
    std::vector<std::reference_wrapper<const Tensor>> operands = {input, r.weights};
    if (r.bias.has_value()) {
        operands.push_back(*r.bias);
    }
    if (residual.has_value()) {
        operands.push_back(*residual);
    }
    label_flat_output(r.output, operands);
    run_flat_step(
        std::move(step),
        layout->l1_bytes,
        FlatStepTensors{
            .input = input,
            .weights = r.weights,
            .bias = r.bias,
            .residual = residual.has_value() ? std::optional<Tensor>(*residual) : std::nullopt,
            .output = r.output},
        compute_config);
    return r;
}

}  // namespace

}  // namespace ttnn::operations::conv::conv2d

namespace ttnn {

Conv2dResultWithOptions conv2d(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias) {
    return conv2d_with_residual(input_tensor, weight_tensor, device, in_channels, out_channels, batch_size, input_height, input_width, kernel_size, stride, padding, dilation, groups, dtype, bias_tensor, conv_config_, compute_config_, memory_config, slice_config_, return_output_dim, return_weights_and_bias, std::nullopt);
}

void begin_conv2d_sequence() {
    auto& sequence = operations::conv::conv2d::g_flat_sequence;
    TT_FATAL(!sequence.active, "begin_conv2d_sequence: a conv2d sequence is active on this thread");
    sequence.active = true;
}

void end_conv2d_sequence(bool run) {
    auto& sequence = operations::conv::conv2d::g_flat_sequence;
    TT_FATAL(sequence.active, "end_conv2d_sequence: no conv2d sequence is active on this thread");
    sequence.active = false;
    if (run) {
        operations::conv::conv2d::run_flat_sequence();
    } else {
        ttnn::set_deferred_work(nullptr);
        sequence.params = {};
        sequence.inputs = {};
    }
}

Conv2dResultWithOptions conv2d_with_residual(
    const ttnn::Tensor& input_arg,
    const ttnn::Tensor& weight_arg,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_arg,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias,
    const std::optional<const ttnn::Tensor>& residual_arg,
    const std::optional<const ttnn::Tensor>& output_tensor,
    uint32_t output_channel_offset,
    const std::optional<uint32_t>& input_channel_offset,
    uint32_t residual_channel_offset) {
    using namespace operations::conv::conv2d;
    struct OutputGuard {
        ~OutputGuard() { g_pending_output.reset(); }
    } output_guard;
    g_pending_output.reset();
    if (output_tensor.has_value()) {
        TT_FATAL(
            output_tensor->layout() == Layout::TILE && !output_tensor->memory_config().is_sharded() &&
                output_channel_offset % tt::constants::TILE_WIDTH == 0 &&
                output_channel_offset + out_channels <= output_tensor->logical_shape()[-1] &&
                (out_channels % tt::constants::TILE_WIDTH == 0 ||
                 output_channel_offset + out_channels == output_tensor->logical_shape()[-1]) &&
                output_channel_offset + tt::round_up(out_channels, tt::constants::TILE_WIDTH) <=
                    output_tensor->padded_shape()[-1],
            "conv2d output_tensor: needs an interleaved TILE tensor holding the tile-aligned channels [{}, {}); whole tiles "
            "are written, so a window that ends in the middle of a tile must end at the last channel",
            output_channel_offset,
            output_channel_offset + out_channels);
        g_pending_output = PendingOutput{*output_tensor, output_channel_offset};
    }
    auto check_window = [](const ttnn::Tensor& t, uint32_t offset, uint32_t channels, std::string_view what) {
        TT_FATAL(
            is_device_tensor(t) && t.layout() == Layout::TILE && !t.memory_config().is_sharded() &&
                t.logical_shape().rank() == 4 && offset + channels <= t.logical_shape()[-1],
            "conv2d {}: needs an interleaved rank-4 TILE device tensor holding the channels [{}, {})",
            what,
            offset,
            offset + channels);
    };
    if (input_channel_offset.has_value()) {
        check_window(input_arg, *input_channel_offset, in_channels, "input_channel_offset");
    }
    const bool residual_is_window =
        residual_arg.has_value() &&
        (residual_channel_offset != 0 || residual_arg->logical_shape()[-1] > out_channels);
    if (residual_is_window) {
        check_window(*residual_arg, residual_channel_offset, out_channels, "residual_channel_offset");
    }
    if (input_channel_offset.has_value() || input_arg.logical_shape()[-1] == in_channels) {
        auto flat = try_conv2d_flat(
            input_arg,
            weight_arg,
            device,
            in_channels,
            out_channels,
            batch_size,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            dtype,
            bias_arg,
            conv_config_.value_or(Conv2dConfig()),
            compute_config_,
            memory_config,
            slice_config_,
            residual_arg,
            output_tensor,
            output_channel_offset,
            input_channel_offset.value_or(0),
            residual_channel_offset);
        if (flat.has_value()) {
            g_pending_output.reset();
            // As on the other paths, which leave a tensor alone that the input is only a window of.
            if (conv_config_.has_value() && conv_config_->deallocate_activation && input_arg.memory_config().is_l1() &&
                input_channel_offset.value_or(0) == 0 && input_arg.logical_shape()[-1] == in_channels) {
                ttnn::Tensor(input_arg).deallocate(/*force=*/true);
            }
            return result_to_result_with_options(
                Result{flat->output, input_height / stride[0], input_width / stride[1], flat->weights, flat->bias},
                return_output_dim,
                return_weights_and_bias);
        }
    }
    // Stem conv on a host image (few channels, so kh * kw * C fits a tile or two): im2col on the host and one
    // interleaved matmul, instead of a sliding-window conv whose activation reads are 6-24-byte sticks.  ttsim,
    // 20 cores, YOLOv8n stem 3->16 @320 3x3/s2: 16.7k clocks for the folded conv (patch 19).
    // TT_CONV_STEM_HOST_IM2COL=0 disables.
    {
        const char* env = std::getenv("TT_CONV_STEM_HOST_IM2COL");
        const uint32_t k = in_channels * kernel_size[0] * kernel_size[1];
        const uint32_t k_padded = tt::round_up(k, tt::constants::TILE_WIDTH);
        const auto& ws = weight_arg.logical_shape();
        const bool host_weights = !is_device_tensor(weight_arg) && weight_arg.layout() == Layout::ROW_MAJOR &&
                                  ws.rank() == 4 && ws[0] == out_channels && ws[1] == in_channels &&
                                  ws[2] == kernel_size[0] && ws[3] == kernel_size[1];
        // (Those of the other paths can have the same shape, but then more padding.)
        const bool device_weights = is_device_tensor(weight_arg) && weight_arg.layout() == Layout::TILE &&
                                    ws.rank() == 4 && ws[0] == 1 && ws[1] == 1 && ws[2] == k_padded &&
                                    weight_arg.padded_shape()[2] == k_padded && ws[3] == out_channels;
        // Only conv2d_flat puts the output into L1.
        const bool output_covered =
            memory_config.has_value() &&
            ((memory_config->is_dram() && !memory_config->is_sharded()) ||
             (runs_flat_convs(device) && !slice_config_.has_value() && ttnn::prim::conv2d_flat_memory(*memory_config)));
        if ((env == nullptr || std::string_view(env) != "0") && !is_device_tensor(input_arg) &&
            input_arg.layout() == Layout::ROW_MAJOR &&
            (input_arg.dtype() == DataType::BFLOAT16 || input_arg.dtype() == DataType::FLOAT32) &&
            input_arg.logical_shape().volume() == (uint64_t)batch_size * input_height * input_width * in_channels &&
            groups == 1 && dilation[0] == 1 && dilation[1] == 1 && in_channels <= 4 && k_padded <= 64 &&
            conv_config_.value_or(Conv2dConfig()).padding_mode == operations::sliding_window::PaddingMode::Zeros &&
            (kernel_size[0] > 1 || kernel_size[1] > 1) && !residual_arg.has_value() && !output_tensor.has_value() &&
            conv_config_.value_or(Conv2dConfig()).output_layout == Layout::TILE && output_covered &&
            (host_weights || device_weights) &&
            (!bias_arg.has_value() || !is_device_tensor(*bias_arg) || bias_arg->layout() == Layout::TILE)) {
            const auto padding_n4 = operations::sliding_window::get_pair_n4_padding(padding);
            auto [oh, ow] = operations::conv::calculate_output_image_size(
                {input_height, input_width}, kernel_size, stride, padding_n4, dilation);
            const Conv2dConfig conv_config = conv_config_.value_or(Conv2dConfig());
            const DataType out_dtype = dtype.value_or(input_arg.dtype());
            Tensor a = operations::conv::im2col_host_input_nhwc(
                input_arg, kernel_size, stride, padding_n4, batch_size, input_height, input_width, in_channels, k_padded);
            a = ttnn::to_device(ttnn::to_layout(a, Layout::TILE), device, ttnn::DRAM_MEMORY_CONFIG);
            Tensor w = weight_arg;
            if (host_weights) {
                w = ttnn::to_device(
                    ttnn::to_layout(operations::conv::im2col_host_weights(weight_arg, k_padded), Layout::TILE),
                    device,
                    ttnn::DRAM_MEMORY_CONFIG);
                if (conv_config.weights_dtype.has_value() && *conv_config.weights_dtype != w.dtype()) {
                    w = ttnn::typecast(w, *conv_config.weights_dtype);
                }
            }
            // The matmul is a 1x1 conv of the im2col'ed image: conv2d_flat, if it covers this one, else ttnn::linear.
            const bool host_bias = bias_arg.has_value() && !is_device_tensor(*bias_arg);
            std::optional<Tensor> b = bias_arg.has_value() ? std::optional<Tensor>(*bias_arg) : std::nullopt;
            if (host_bias) {
                b = ttnn::to_device(
                    ttnn::to_layout(operations::conv::flat_host_bias(*b, out_channels), Layout::TILE),
                    device,
                    ttnn::DRAM_MEMORY_CONFIG);
                if (b->dtype() != w.dtype()) {
                    b = ttnn::typecast(*b, w.dtype());
                }
            }
            if (auto flat = try_conv2d_flat(
                    a,
                    w,
                    device,
                    k_padded,
                    out_channels,
                    batch_size,
                    oh,
                    ow,
                    {1, 1},
                    {1, 1},
                    std::array<uint32_t, 2>{0, 0},
                    {1, 1},
                    1,
                    dtype,
                    b,
                    conv_config,
                    compute_config_,
                    memory_config,
                    slice_config_,
                    std::nullopt,
                    std::nullopt,
                    0,
                    0,
                    0)) {
                return result_to_result_with_options(
                    Result{flat->output, oh, ow, w, b}, return_output_dim, return_weights_and_bias);
            }
            if (b.has_value() && is_flat_conv_bias(*b, out_channels)) {
                b = ttnn::to_device(
                    ttnn::to_layout(
                        operations::conv::first_row_host(
                            ttnn::to_layout(ttnn::from_device(*b), Layout::ROW_MAJOR)),
                        Layout::TILE),
                    device,
                    ttnn::DRAM_MEMORY_CONFIG);
            }
            const DeviceComputeKernelConfig compute_config = compute_config_.value_or(
                operations::conv::get_conv_default_compute_kernel_config(device, input_arg.dtype(), w.dtype()));
            const auto g = device->compute_with_storage_grid_size();
            if (memory_config->is_l1()) {
                log_warning(
                    tt::LogOp, "conv2d: the output will be DRAM-interleaved, as this conv does not run as conv2d_flat");
            }
            Tensor out = ttnn::linear(
                a,
                w,
                b,
                false,
                false,
                ttnn::DRAM_MEMORY_CONFIG,
                out_dtype,
                std::nullopt,
                conv_config.activation,
                compute_config,
                CoreGrid(g.x, g.y));
            a.deallocate(/*force*/ true);
            return result_to_result_with_options(
                Result{out, oh, ow, w, b}, return_output_dim, return_weights_and_bias);
        }
    }
    ttnn::run_deferred_work();  // the other paths plan with the L1 that is free now
    // They take whole tensors, and know nothing of weights prepared for the flat conv.
    std::optional<ttnn::Tensor> input_slice, residual_slice, host_weights, host_bias;
    if (input_channel_offset.has_value() &&
        (*input_channel_offset != 0 || input_arg.logical_shape()[-1] != in_channels)) {
        input_slice = operations::conv::slice_channel_window(input_arg, *input_channel_offset, in_channels);
    }
    if (residual_is_window) {
        residual_slice = operations::conv::slice_channel_window(*residual_arg, residual_channel_offset, out_channels);
    }
    if (is_flat_conv_weights(weight_arg)) {
        log_warning(
            tt::LogOp,
            "conv2d: the weights were prepared by a call that ran as conv2d_flat, but this one cannot; preparing them "
            "again");
        const uint32_t first = weight_arg.logical_shape()[0] == 9 ? tt::constants::TILE_WIDTH / 2 : 0;
        TT_FATAL(
            groups == 1 && kernel_size[0] == 3 && kernel_size[1] == 3 &&
                weight_arg.logical_shape()[2] == tt::round_up(first + in_channels, tt::constants::TILE_WIDTH) &&
                weight_arg.logical_shape()[3] == out_channels,
            "conv2d: the weights {} were prepared for a different conv",
            weight_arg.logical_shape());
        host_weights = operations::conv::unflatten_host_weights(
            ttnn::to_layout(ttnn::from_device(weight_arg), Layout::ROW_MAJOR), in_channels, first);
    }
    if (bias_arg.has_value() && is_flat_conv_bias(*bias_arg, out_channels)) {
        host_bias = operations::conv::first_row_host(ttnn::to_layout(ttnn::from_device(*bias_arg), Layout::ROW_MAJOR));
        if (!host_weights.has_value()) {
            // 1x1: the weights are the matmul's own; so must the bias be.
            host_bias = ttnn::to_device(ttnn::to_layout(*host_bias, Layout::TILE), device, ttnn::DRAM_MEMORY_CONFIG);
        }
    }
    const ttnn::Tensor& input_tensor = input_slice.has_value() ? *input_slice : input_arg;
    const ttnn::Tensor& weight_tensor = host_weights.has_value() ? *host_weights : weight_arg;
    const std::optional<const ttnn::Tensor> bias_tensor =
        host_bias.has_value() ? std::optional<const ttnn::Tensor>(*host_bias) : bias_arg;
    const std::optional<const ttnn::Tensor> residual_tensor =
        residual_slice.has_value() ? std::optional<const ttnn::Tensor>(*residual_slice) : residual_arg;
    auto finish = [&](Result r) {
        if (output_tensor.has_value()) {
            TT_FATAL(
                !g_pending_output.has_value(),
                "conv2d output_tensor: this conv configuration cannot write into an output tensor");
            std::get<0>(r) = *output_tensor;
        }
        return r;
    };
    // residual_tensor: try to fuse the add into the conv (Conv2dInputs::residual); fall back to a separate add.
    struct ResidualGuard {
        ~ResidualGuard() { g_pending_residual.reset(); }
    } residual_guard;
    g_pending_residual.reset();
    const char* fuse_res_env = std::getenv("TT_CONV_FUSED_RESIDUAL");
    if (residual_tensor.has_value() && (fuse_res_env == nullptr || std::string_view(fuse_res_env) != "0")) {
        g_pending_residual = *residual_tensor;
    }
    auto add_residual = [&](Result r) {
        if (residual_tensor.has_value() && (g_pending_residual.has_value() || !(fuse_res_env == nullptr || std::string_view(fuse_res_env) != "0"))) {
            TT_FATAL(!output_tensor.has_value(), "conv2d output_tensor: the residual add could not be fused");
            std::get<0>(r) = ttnn::add(std::get<0>(r), *residual_tensor);
        }
        return r;
    };
    using operations::conv::Conv2dExecutionPath;
    using operations::conv::determine_conv2d_execution_path;
    // Kernel-stride folding takes `% stride` before the output size is computed, and the L1 estimate divides
    // by the kernel size, channels and batch.
    operations::conv::validate_conv_params(in_channels, out_channels, batch_size, kernel_size, stride, groups);
    // Determine execution path based on configuration and input properties
    Conv2dExecutionPath path = determine_conv2d_execution_path(input_tensor, slice_config_);

    // Execute L1 path
    if (path == Conv2dExecutionPath::L1) {
        log_trace(tt::LogOp, "Conv2d L1 {}", slice_config_.has_value() ? "with slice config" : "without slice config");
        return result_to_result_with_options(
            finish(add_residual(conv2d_L1(
                input_tensor,
                weight_tensor,
                device,
                in_channels,
                out_channels,
                batch_size,
                input_height,
                input_width,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                dtype,
                bias_tensor,
                conv_config_,
                compute_config_,
                memory_config))),
            return_output_dim,
            return_weights_and_bias);
    }

    // Execute DRAM path
    log_trace(tt::LogOp, "Conv2d DRAM {}", slice_config_.has_value() ? "with slice config" : "without slice config");
    return result_to_result_with_options(
        finish(add_residual(conv2d_DRAM(
            input_tensor,
            weight_tensor,
            device,
            in_channels,
            out_channels,
            batch_size,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            dtype,
            bias_tensor,
            conv_config_,
            compute_config_,
            memory_config,
            slice_config_))),
        return_output_dim,
        return_weights_and_bias);
}

}  // namespace ttnn

namespace ttnn::operations::conv::conv2d {

std::unique_ptr<op_slicing::OpSliceAttr> get_conv2d_slice_attr(
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    uint32_t in_channels,
    uint32_t out_channels,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::array<uint32_t, 4> padding_n4,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    Layout input_layout,
    DataType input_dtype,
    DataType conv_output_dtype,
    Tensor& weight_tensor,
    std::optional<std::reference_wrapper<Tensor>> bias_tensor,
    const Conv2dConfig& conv_config_,
    const DeviceComputeKernelConfig& compute_config,
    MeshDevice* device) {
    return std::unique_ptr<op_slicing::OpSliceAttr>(new Conv2dSliceAttr(
        batch_size,
        {input_height, input_width},
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding_n4,
        dilation,
        groups,
        input_layout,
        input_dtype,
        conv_output_dtype,
        weight_tensor,
        bias_tensor,
        conv_config_,
        compute_config,
        device));
}
}  // namespace ttnn::operations::conv::conv2d
