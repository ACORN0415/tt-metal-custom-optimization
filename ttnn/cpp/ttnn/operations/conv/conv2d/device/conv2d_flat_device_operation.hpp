// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// One or more convs ("steps"), run one after the other by a single program.  A step may read what earlier ones wrote,
// except that its weights and bias, which are read while the step before it runs, must not be that one's output.
// Or some of them side by side, each on a rectangle of the grid (Conv2dFlatStep::beside_previous): those must not
// depend on each other.  Nor must whole rows of steps that go on side by side, each on its own cores (after_own_cores).
//
// A step is a 1x1 conv2d, or a 3x3 one with padding 1, stride 1 or 2 (even H, W) and a single image (1x1: H * W may
// span several), bf16 TILE to bf16 TILE, each tensor interleaved in DRAM or in L1 (or see face_rows_per_core), without
// sharding, halo exchange or per-pixel window assembly: see kernels/flat_conv_common.hpp.  The cores split the output
// by tile rows and, for small images, also by channels.  Input, residual and output may be channel windows of wider
// tensors.  ttnn::conv2d uses this op where it applies (try_conv2d_flat), one step per program, or several in a conv2d
// sequence (ttnn::begin_conv2d_sequence).  Blackhole only: the kernels program its unpackers, math engine and packer
// themselves.
//
// Or a nearest upsample (kernel == CONV2D_FLAT_UPSAMPLE) of a tile-aligned channel window, so that one between two
// convs does not split the program (ttnn::upsample_tiled).
constexpr uint32_t CONV2D_FLAT_UPSAMPLE = 2;
struct Conv2dFlatStep {
    uint32_t input_height = 0;
    uint32_t input_width = 0;
    uint32_t kernel = 3;  // 1 or 3, or CONV2D_FLAT_UPSAMPLE
    uint32_t stride = 1;  // upsample: vertical scale
    uint32_t scale_w = 1;  // upsample: horizontal scale
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t input_channel_offset = 0;     // multiple of 16
    uint32_t residual_channel_offset = 0;  // multiple of 16
    uint32_t output_channel_offset = 0;    // multiple of 32
    uint32_t groups = 1;                   // channel groups (Conv2dFlatLayout::groups)
    uint32_t chunk_rows = 0;               // output tile rows whose activations are held in L1 at a time
    uint32_t fidelity_phases = 4;          // of the compute config; for conv2d_flat_layout()
    // Its cores: grid columns [first_grid_col, + grid_cols), and the same for rows; 0 of them: all.
    uint32_t first_grid_col = 0, first_grid_row = 0;
    uint32_t grid_cols = 0, grid_rows = 0;
    // Runs at the same time as the step before it, on other cores.
    bool beside_previous = false;
    // Follows the step that ran on the same cores just before, as soon as those have finished it, whatever the others
    // are doing.  Otherwise a step (and those beside it) waits for all cores, or, where starts_near() in
    // conv2d_flat_program_factory.cpp allows it, for those that write what it reads.
    bool after_own_cores = false;
    std::optional<ttnn::operations::unary::UnaryWithParam> activation;
    // Indices into Conv2dFlatInputs::tensors.
    uint32_t input = 0;
    uint32_t weights = 0;            // conv2d_flat_weights_shape(): row (y, x, input channel), column output channel
    std::optional<uint32_t> bias;      // [1, 1, 32, out_channels]: every row the bias
    std::optional<uint32_t> residual;
    uint32_t output = 0;
};

inline bool same_activation(
    const ttnn::operations::unary::UnaryWithParam& a, const ttnn::operations::unary::UnaryWithParam& b) {
    return a.op_type == b.op_type && a.params == b.params;
}

struct Conv2dFlatParams {
    std::vector<Conv2dFlatStep> steps;  // at most one kind of activation among them
    DeviceComputeKernelConfig compute_kernel_config;
    // Of each of the tensors, the first one that is the same memory: which steps may overlap in time depends on it
    // (starts_near() in conv2d_flat_program_factory.cpp), so it has to be part of what a cached program is found by.
    // conv2d_flat() fills it in.  Empty: there is only one step, or tensors overlap in some other way.
    std::vector<uint32_t> memory;
    // Of each of the tensors.  Not 0: it is in L1, but not interleaved: of its rows of faces (16 pixels) every core of
    // the grid, row by row, has so many, and the tiles that begin in them, with all channels.  Only for a tensor that
    // nobody but convs of a sequence reads and writes (conv2d_flat_places).  Empty: all are interleaved.
    std::vector<uint32_t> face_rows_per_core;
};

struct Conv2dFlatInputs {
    std::vector<Tensor> tensors;  // each tensor of the steps once
};
// Where the tensors may be, other than weights and bias: those are in DRAM.
inline bool conv2d_flat_memory(const tt::tt_metal::MemoryConfig& config) {
    return !config.is_sharded() && (config.buffer_type() == tt::tt_metal::BufferType::DRAM ||
                                    config.buffer_type() == tt::tt_metal::BufferType::L1);
}
// Whether they are the same memory.  In a graph capture without dispatch nothing is allocated: all addresses are 0.
inline bool conv2d_flat_same_buffer(const tt::tt_metal::Buffer& a, const tt::tt_metal::Buffer& b) {
    return &a == &b || (a.address() == b.address() && a.address() != 0 && a.buffer_type() == b.buffer_type());
}

// The face_rows_per_core for tensors that steps of a sequence write: as such a step is divided between the cores.  What
// they have computed then stays where it is: the last of it does not take a way around the chip and back before the
// next step can start, and most of what that one reads is on the same core or on the one beside it.  0 if a tensor had
// better be interleaved.  TT_CONV_FLAT_PLACES=0: always.
std::vector<uint32_t> conv2d_flat_places(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);

// Limits of a program: runtime arguments (up to 25 words per step, and in the writer one for every core of
// ARG_NEXT_SENDERS; a kernel may have 4096, and they take room in the kernel config buffer, too), and kernels that fit
// in that buffer: 69 KB, or more on a device opened with a smaller worker_l1_size.  Steps of the same kind (kernel,
// stride, bias, activation, ...) share their code whatever their sizes are, and whether or not the packer adds their
// output to a residual (SharedConfigs); every other kind adds to it.  Both functions are in bytes.  How many it will be
// is only estimated: if the kernels do not fit after all, ttnn::conv2d leaves steps to the next program.
constexpr uint32_t CONV2D_FLAT_MAX_STEPS = 48;
uint32_t conv2d_flat_max_code(tt::tt_metal::distributed::MeshDevice* device);
uint32_t conv2d_flat_code(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);
// Zeros at the end of its L1, to clear the pixels around the image with, for a step that is not the first one.
struct Conv2dFlatLayout;
uint32_t conv2d_flat_zero_tiles(const Conv2dFlatStep& step, const Conv2dFlatLayout& layout);
// L1 of the program: with several steps, two sets of weights.
uint64_t conv2d_flat_l1_bytes(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);

// What the kernels may do for a step.  Each can be turned off by an environment variable.
struct Conv2dFlatFeatures {
    // While the math engine goes on multiplying, on the pack thread:
    bool packer_activation = false;  // kernels/flat_conv_silu.hpp; not if the math engine adds a residual after it
    bool packer_residual = false;    // the packer adds the output to the residual in L1
    // Multiply the activations of a 3x3 conv as planes of 16 channels, kernels/flat_conv_planes.hpp, without tilizing
    // them.
    bool planes = false;
    // Split the output between the cores in units of 16 pixels: half a row of tiles.
    bool half_rows = false;
};
Conv2dFlatFeatures conv2d_flat_features(const std::optional<ttnn::operations::unary::UnaryWithParam>& activation);
// The environment variables that the layouts depend on, as they are now.
std::vector<uint32_t> conv2d_flat_switches();

// How the work is split, and the L1 it takes.
struct Conv2dFlatLayout {
    struct Core {
        uint32_t group = 0;     // output tile columns [group * cols, + cols)
        uint32_t index = 0;     // within the group
        int32_t f0 = 0;         // the FlatGeometry of flat_conv_common.hpp
        uint32_t v0 = 0, nv = 0, first = 0, end = 0;
        int32_t i0 = 0;
        uint32_t in = 0;
        // The order of its subblocks: rows of the first one, whether those are its last rows; then the others from the
        // top, at the end the rows that are left over.
        uint32_t first_rows = 1;
        bool last_rows_first = false;
        // The output tile rows [first / 2, end / 2 rounded up).
        uint32_t tile_rows() const { return (end + 1) / 2 - first / 2; }
    };
    std::vector<Core> cores;  // group by group, each row by row
    // Every group has a rectangle of cores, so that its weights are one multicast; so many of them in a row.
    uint32_t groups = 1, groups_in_row = 1, group_grid_cols = 1, group_grid_rows = 1, group_cores = 1;
    // The core at a place in the step's part of the grid, or none if the step has no use for it.
    const Core* core_at(uint32_t x, uint32_t y) const {
        const uint32_t column = x / group_grid_cols, row = y / group_grid_rows, group = row * groups_in_row + column;
        return column < groups_in_row && group < groups
                   ? &cores[group * group_cores + y % group_grid_rows * group_grid_cols + x % group_grid_cols]
                   : nullptr;
    }
    uint32_t ct = 0;             // activation width in tiles, over the whole (tile-aligned) input window
    uint32_t cols = 0;           // output tile columns per core
    uint32_t face_rows = 0;      // most output rows of faces (16 pixels) per core
    uint32_t rows = 0;           // most output tile rows per core, whole or half ones
    uint32_t chunk_rows = 0;
    uint32_t subblock_h = 1, subblock_w = 1;  // output tiles that are multiplied, then packed, together
    bool residual_in_output = false;          // the residual is read into CB_OUT, and the packer adds the output to it
    uint64_t multiply_clks = 0;  // estimate for the busiest core on silicon, activation and packing included
    bool in_planes = false;      // Conv2dFlatFeatures::planes
    uint32_t f_bytes = 0, image_bytes = 0;
    // In the order of FlatCb in kernels/flat_conv_args.hpp.
    uint32_t cb_src_tiles = 0, cb_f_tiles = 0, cb_ready_tiles = 0, cb_act_tiles = 0, cb_weights_tiles = 0;
    uint32_t cb_bias_tiles = 0, cb_residual_tiles = 0, cb_out_tiles = 0;
    uint64_t l1_bytes = 0;
    // Of which for weights and bias.  Steps, and those side by side, share both parts, each as large as the largest.
    uint64_t weights_bytes() const {
        return uint64_t{cb_weights_tiles + cb_bias_tiles} * tt::constants::TILE_HW * sizeof(uint16_t);
    }
};
// Of the step's tensors only whether there is a residual matters.  chunk_rows 0: all rows of a core.
Conv2dFlatLayout conv2d_flat_layout(CoreCoord grid, const Conv2dFlatStep& step, Conv2dFlatFeatures features);
// A rough cycle count on silicon, for choosing between layouts: every group reads the whole input, but more groups
// leave fewer multiplications per core.
struct Conv2dFlatCycles {
    // If the input is in DRAM: until the first of it is there, and what it takes of the bandwidth, for all cores.
    uint64_t dram_wait = 0, dram = 0;
    uint64_t core = 0;  // the busiest core, to read its part of it
    uint64_t multiply = 0;
    // A 1x1 conv multiplies as soon as the first of so many batches of rows is there; the others as a whole input.
    uint32_t batches = 1;
    // The least that the step before takes, because its cores send the weights of this one.
    uint64_t weights = 0;
    uint64_t total() const {
        const uint64_t read = std::max(dram_wait + dram, core), first = read / batches;
        return first + std::max(multiply, read - first);
    }
};
Conv2dFlatCycles conv2d_flat_cycles(const Conv2dFlatLayout& layout, bool input_in_l1);
// Estimates the code of programs like conv2d_flat_code(), for many sets of the same steps.
class Conv2dFlatCode {
public:
    // The kinds of steps in a program: a bit each, for the unpacker and for the data-movement kernels.
    struct Kinds {
        std::array<std::array<uint64_t, 2>, 2> bits{};
        uint32_t other_bytes = 0;  // of kinds that there was no bit left for, in every step

        Kinds& operator|=(const Kinds& other) {
            for (size_t risc = 0; risc < bits.size(); ++risc) {
                for (size_t i = 0; i < bits[risc].size(); ++i) {
                    bits[risc][i] |= other.bits[risc][i];
                }
            }
            other_bytes += other.other_bytes;
            return *this;
        }
    };
    Kinds kinds_of(const Conv2dFlatStep& step, const Conv2dFlatLayout& layout);
    uint32_t bytes(const Kinds& kinds, uint32_t steps, bool side_by_side) const;

private:
    std::array<std::vector<std::vector<uint32_t>>, 2> kinds_;  // a configuration of each
};
// Sets the groups and chunk_rows of a conv to those that look fastest on silicon among those that fit, and returns the
// layout; none if nothing does.  They hold as many activation rows in L1 as fit.  Both from a fixed budget, 3/4 of L1
// or else all of it, so that they do not depend on what else is allocated; only if the free L1 is even smaller, use
// shorter chunks, or if that is not enough other groups (more of them: less weights on each core).
std::optional<Conv2dFlatLayout> conv2d_flat_choose_layout(
    tt::tt_metal::distributed::MeshDevice* device,
    Conv2dFlatStep& step,
    bool input_in_l1,
    uint64_t l1_size,
    uint64_t l1_free);
// The layouts of a conv with any number of groups that fit in so much L1.
std::vector<Conv2dFlatLayout> conv2d_flat_layouts(CoreCoord grid, const Conv2dFlatStep& step, uint64_t budget);

// The steps with the groups that take the fewest cycles if they follow each other as they are, on the whole grid.  A
// step takes as long as its own work, or as it takes to send the weights of the next one, which more groups divide
// among more senders.  in_l1: which of the tensors are there when they run.  Each step alone fits in l1_free, and all
// of them do in no more programs than before.
std::vector<Conv2dFlatStep> conv2d_flat_choose_groups(
    CoreCoord grid,
    const std::vector<Conv2dFlatStep>& steps,
    const std::vector<bool>& in_l1,
    uint64_t l1_size,
    uint64_t l1_free);

// TT_CONV_FLAT_SIDE_BY_SIDE=0: never; =always, for tests: with as few barriers of all cores as possible.
enum class Conv2dFlatSideBySide : uint32_t { NEVER, IF_FASTER, ALWAYS };
Conv2dFlatSideBySide conv2d_flat_side_by_side();
// Of any two steps, whether their order matters.  Empty: they have to stay as they are.
using Conv2dFlatConflicts = std::vector<std::vector<uint32_t>>;
Conv2dFlatConflicts conv2d_flat_conflicts(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors);
// The steps of the next program, or more, each with its index, in an order and on cores that let those run side by side
// that do not depend on each other, where that looks faster (conv2d_flat_schedule.cpp).
std::vector<std::pair<uint32_t, Conv2dFlatStep>> conv2d_flat_schedule(
    const Conv2dFlatParams& params,
    const Conv2dFlatInputs& tensors,
    const Conv2dFlatConflicts& conflicts,
    uint64_t l1_size,
    uint64_t l1_free,
    uint32_t max_code);

// [1, 9, C, K] ([1, 1, C, K] for a 1x1 conv, as a matmul would take them), or [9, 1, C, K] when the input window starts in the middle of a tile; C is the width of the
// tile-aligned input window (the channels outside the window have zero weights).
ttnn::Shape conv2d_flat_weights_shape(
    uint32_t kernel, uint32_t in_channels, uint32_t out_channels, uint32_t input_channel_offset);

struct Conv2dFlatProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const Conv2dFlatParams& args, const Conv2dFlatInputs& tensors, Tensor& output);
};

struct Conv2dFlatOperation {
    using operation_attributes_t = Conv2dFlatParams;
    using tensor_args_t = Conv2dFlatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Conv2dFlatProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Conv2dFlatProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensors);
    static spec_return_value_t compute_output_specs(const operation_attributes_t& args, const tensor_args_t& tensors);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t& tensors);
    // The caller has labelled the outputs of all steps.
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t& args, const tensor_args_t& tensors);
};

// Returns the output of the last step.
ttnn::Tensor conv2d_flat(Conv2dFlatParams params, const Conv2dFlatInputs& tensors);

}  // namespace ttnn::prim
