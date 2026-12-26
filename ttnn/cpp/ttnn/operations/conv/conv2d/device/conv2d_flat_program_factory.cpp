// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
constexpr uint32_t FLAT_TILE_BYTES = 2048;
constexpr uint32_t FLAT_DST_TILES = 8;
constexpr uint32_t FLAT_FACE_BYTES = 512;
constexpr uint32_t FLAT_MAX_WEIGHT_SLICES = 8;  // MAX_WEIGHT_SLICES in kernels/flat_conv_common.hpp
constexpr uint32_t FLAT_MOST_TILE_PITCH = 255;  // MOST_PITCH in kernels/flat_conv_planes.hpp

// kernels/flat_conv_silu.hpp instead of the LLK's SiLU.  TT_CONV_FLAT_SILU=0 turns it off.
bool own_silu(tt::ARCH arch) {
    const char* env = std::getenv("TT_CONV_FLAT_SILU");
    return arch == tt::ARCH::BLACKHOLE && (env == nullptr || std::string(env) != "0");
}

// Clocks of it for a tile half (16 rows of 32 values): 11 a row, or 14 and the stalls between dependent instructions
// when the kernels are built without SFPLOADMACRO.
uint64_t silu_half_clks() {
    const char* env = std::getenv("TT_METAL_DISABLE_SFPLOADMACRO");
    return env == nullptr || env[0] != '1' ? 180 : 270;
}

// 3x3 convs without an activation matrix.  TT_CONV_FLAT_PLANES=0 turns it off.
bool multiply_planes(tt::ARCH arch) {
    const char* env = std::getenv("TT_CONV_FLAT_PLANES");
    return arch == tt::ARCH::BLACKHOLE && (env == nullptr || std::string(env) != "0");
}

// Residuals through the packer's L1 accumulation instead of the math engine.  TT_CONV_FLAT_L1_ACC=0 turns it off.
bool accumulate_residual(tt::ARCH arch) {
    const char* env = std::getenv("TT_CONV_FLAT_L1_ACC");
    return arch == tt::ARCH::BLACKHOLE && (env == nullptr || std::string(env) != "0");
}

// TT_CONV_FLAT_HALF_ROWS=0 turns it off.
bool split_tile_rows(tt::ARCH arch) {
    const char* env = std::getenv("TT_CONV_FLAT_HALF_ROWS");
    return arch == tt::ARCH::BLACKHOLE && (env == nullptr || std::string(env) != "0");
}

// What there is to multiply for a step, in tile halves (16 channels): in_halves of activations for every output tile,
// out_halves per output row of a core, and activation_halves of those for the pack thread to activate.
struct Multiplication {
    uint32_t in_halves, out_halves, activation_halves, fidelity_phases;
};
// Clocks of a core on silicon to multiply, activate and pack its output, `cols` tiles wide and the rows of faces
// [first, end), in the order of its subblocks.  DST is double-buffered: while the math engine multiplies a subblock,
// the pack thread works on the one before it.  So small subblocks keep both of them busy sooner, but the unpackers have
// more to do: a weight tile for every output tile if w >= h, else one for every h of them, and an activation tile for
// every w output tiles or for every one.  Together they read up to 80 bytes of L1 per clock.
uint64_t multiply_clks(
    const Multiplication& work,
    const Conv2dFlatLayout::Core& core,
    uint32_t h,
    uint32_t w,
    uint32_t chunk_rows,
    uint32_t cols) {
    constexpr uint64_t UNPACK_BYTES = 80, PHASE_CLKS = 16, PACK_CLKS = 32;
    // Per subblock: on the math thread, setting up the math engine for the bias and back, and for every tile the bias;
    // on the pack thread, taking DST over and the output address.
    constexpr uint64_t SUBBLOCK_CLKS = 80, BIAS_CLKS = 24, SUBBLOCK_PACK_CLKS = 40;
    const uint32_t rows = core.tile_rows(), t0 = core.first / 2;
    uint64_t multiplied = 0, packed = 0, packed_before = 0;  // when; the last one: the subblock before the last
    const auto add = [&](uint32_t row, uint32_t h) {
        const uint32_t faces = std::min(core.end, (t0 + row + h) * 2) - std::max(core.first, (t0 + row) * 2);
        for (uint32_t c = 0; c < cols; c += w) {
            const auto halves = [&](uint32_t of_row) { return std::min(2 * w, of_row - std::min(of_row, 2 * c)); };
            // A product of two halves takes a quarter of the MVMULs of two tiles.
            const uint64_t multiply = uint64_t{faces} * halves(work.out_halves) * PHASE_CLKS * work.fidelity_phases / 8;
            const uint64_t unpack = (uint64_t{w >= h ? h * w : w} * FLAT_TILE_BYTES / 2 +
                                     uint64_t{faces} * (w >= h ? 1 : w) * FLAT_FACE_BYTES) /
                                    UNPACK_BYTES;
            multiplied = std::max(multiplied, packed_before) + work.in_halves * std::max(multiply, unpack) +
                         SUBBLOCK_CLKS + h * w * BIAS_CLKS;
            packed_before = packed;
            packed = std::max(packed, multiplied) + h * w * PACK_CLKS +
                     uint64_t{faces} * halves(work.activation_halves) * silu_half_clks() / 2 + SUBBLOCK_PACK_CLKS;
        }
    };
    for (uint32_t done = 0, n = 0; done < rows; done += n) {
        n = done == 0 ? core.first_rows : std::min({h, rows - done, chunk_rows - done % chunk_rows});
        add(!core.last_rows_first ? done : done == 0 ? rows - n : done - core.first_rows, n);
    }
    return packed;
}
// Sets the order of the core's subblocks, h x w tiles at the most, to the fastest one, and returns its clocks.
uint64_t order_subblocks(
    const Multiplication& work,
    Conv2dFlatLayout::Core& core,
    uint32_t h,
    uint32_t w,
    uint32_t chunk_rows,
    uint32_t cols,
    bool any_order) {
    const uint32_t rows = core.tile_rows(), most = std::min({h, rows, chunk_rows});
    auto best = core;
    uint64_t least = std::numeric_limits<uint64_t>::max();
    // First the order from the top, the rows that are left over at the end, which every step can have.
    for (uint32_t first = most; first > 0 && (first == most || rows <= chunk_rows); --first) {
        for (const bool from_below : {false, true}) {
            if (from_below && (!any_order || rows > chunk_rows || first == rows)) {
                continue;
            }
            core.first_rows = first;
            core.last_rows_first = from_below;
            const uint64_t clks = multiply_clks(work, core, h, w, chunk_rows, cols);
            if (clks < least) {
                least = clks;
                best = core;
            }
        }
    }
    core = best;
    return least;
}

int32_t floor_div(int32_t a, int32_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
int32_t ceil_div(int32_t a, int32_t b) { return -floor_div(-a, b); }

// The counters of an unpacker go up to 255.  It reaches the next plane in up to 3 equal steps of up to 255 faces, and
// what is behind all planes in up to 255 such steps (flat_planes::Steps).
constexpr uint32_t MOST_COUNTED = 255, MOST_STEPS = 3;
bool can_count(uint32_t faces, uint32_t planes) {
    const uint32_t steps = tt::div_up(faces, MOST_COUNTED);
    return steps <= MOST_STEPS && planes * steps < MOST_COUNTED;
}
uint32_t round_up_to_steps(uint32_t faces) { return tt::round_up(faces, tt::div_up(faces, MOST_COUNTED)); }

// Stride 2: the sizes of F and of the images made from it, Split in kernels/flat_conv_split.hpp.
bool set_split_planes(Conv2dFlatLayout& l, uint32_t out_width) {
    constexpr uint32_t F = tt::constants::FACE_HEIGHT;
    const uint32_t planes = 2 * l.ct, pixels = l.face_rows * F;
    const uint32_t read_faces = tt::div_up((pixels + 1) + (out_width + pixels + 1), F / 2);
    const uint32_t faces = 4 * (pixels / F) + 1 + tt::div_up(out_width, F) + tt::div_up(out_width + 1, F);
    if (read_faces > MOST_COUNTED || !can_count(faces, planes)) {
        return false;
    }
    l.in_planes = true;
    l.f_bytes = planes * read_faces * FLAT_FACE_BYTES;
    l.image_bytes = planes * round_up_to_steps(faces) * FLAT_FACE_BYTES;
    l.cb_f_tiles = tt::div_up(l.f_bytes, FLAT_TILE_BYTES);
    l.cb_act_tiles = tt::div_up(l.image_bytes, FLAT_TILE_BYTES) + 1;
    l.cb_src_tiles = 0;
    return true;
}
// The pixels of a core's F that are read: PairSpan in kernels/flat_conv_common.hpp.
struct PairsRead {
    uint32_t odd, even, end;
    uint32_t pixels() const { return end - odd + end - even; }
};
PairsRead pairs_read(const Conv2dFlatLayout::Core& c, uint32_t out_height, uint32_t out_width) {
    constexpr uint32_t F = tt::constants::FACE_HEIGHT;
    const uint32_t first = c.first * F, even = 2 * first - (first % out_width != 0 ? 1 : 0);
    return {even - std::min(even, 2 * out_width), even, 2 * std::min(c.end * F, out_height * out_width)};
}
}  // namespace

Conv2dFlatLayout conv2d_flat_layout(CoreCoord grid, const Conv2dFlatStep& step, Conv2dFlatFeatures features) {
    if (step.grid_rows != 0) {
        grid.y = step.grid_rows;
    }
    const uint32_t kernel = step.kernel, stride = step.stride, scale_w = step.scale_w, groups = step.groups;
    const uint32_t in_channels = step.in_channels, out_channels = step.out_channels;
    const uint32_t input_channel_offset = step.input_channel_offset;
    const bool has_residual = step.residual.has_value();
    constexpr int32_t T = tt::constants::TILE_HEIGHT, FACE = tt::constants::FACE_HEIGHT;
    const bool upsample = kernel == CONV2D_FLAT_UPSAMPLE;
    const int32_t H = step.input_height, W = step.input_width;
    const int32_t OH = upsample ? H * stride : H / stride, OW = upsample ? W * scale_w : W / stride;
    const uint32_t in_tile_rows = tt::div_up(H * W, T);
    const uint32_t kt = tt::div_up(out_channels, tt::constants::TILE_WIDTH);

    Conv2dFlatLayout l;
    l.ct = tt::div_up(input_channel_offset % tt::constants::TILE_WIDTH + in_channels, tt::constants::TILE_WIDTH);
    // Channel groups are whole grid rows, so that the weights of a group are one multicast rectangle.
    TT_FATAL(groups > 0 && groups <= grid.y && kt % groups == 0, "conv2d_flat: {} channel groups", groups);
    l.groups = groups;
    l.group_grid_rows = grid.y / groups;
    l.group_cores = l.group_grid_rows * grid.x;
    l.cols = kt / l.groups;
    // Shares of half a tile row only where the kernels can take half a tile of activations.
    uint32_t out_face_rows = tt::div_up(OH * OW, FACE);
    l.face_rows = tt::div_up(out_face_rows, l.group_cores);
    if (!features.half_rows || (kernel == 1 ? l.ct > FLAT_MOST_TILE_PITCH : kernel != 3 || !features.planes)) {
        l.face_rows = tt::round_up(l.face_rows, 2);
    }
    if (l.face_rows % 2 == 0) {
        out_face_rows = tt::round_up(out_face_rows, 2);
    }
    l.rows = tt::div_up(l.face_rows, 2);
    l.chunk_rows = step.chunk_rows == 0 ? l.rows : std::min(step.chunk_rows, l.rows);
    // The residual tiles of a chunk are read, row by row, to where the packer will write.
    l.residual_in_output = has_residual && features.packer_residual;
    const bool packer_activation = features.packer_activation && (!has_residual || l.residual_in_output);
    // A 1x1 conv multiplies the rows as they arrive: if that is not all at once (READ_ROWS in the reader), a few
    // subblocks per core, so that reading, multiplying and writing overlap.
    const uint32_t first_channel = input_channel_offset % tt::constants::TILE_WIDTH;
    const uint32_t out_halves = tt::div_up(out_channels, tt::constants::FACE_WIDTH);
    uint32_t in_halves = 2 * l.ct, core_out_halves = 2 * l.cols;
    if (features.half_tiles) {
        in_halves = tt::div_up(first_channel + in_channels, tt::constants::FACE_WIDTH);
        if (features.planes && kernel == 3) {
            in_halves -= first_channel / tt::constants::FACE_WIDTH;
        }
        core_out_halves = std::min(core_out_halves, out_halves);
    }
    constexpr uint32_t READ_ROWS = 4;
    const uint32_t most_h = std::min(l.chunk_rows, kernel == 1 && l.rows > READ_ROWS ? tt::div_up(l.rows, 4) : l.rows);
    const Multiplication work{
        kernel * kernel * in_halves,
        core_out_halves,
        packer_activation ? tt::div_up(out_halves, l.groups) : 0,
        step.fidelity_phases};
    const bool any_order = kernel == 3 && features.planes;  // SubblockRows in kernels/flat_conv_args.hpp
    l.multiply_clks = std::numeric_limits<uint64_t>::max();
    for (uint32_t w = 1; w <= std::min(l.cols, FLAT_DST_TILES); ++w) {
        for (uint32_t h = 1; l.cols % w == 0 && h <= std::min(FLAT_DST_TILES / w, most_h); ++h) {
            if (l.residual_in_output && h > 1 && w < l.cols) {
                continue;  // the output tiles are not in the order of the residual tiles
            }
            // The cores differ in which of their ends is in the middle of a tile.
            uint64_t clks = 0;
            for (uint32_t i = 0; i < std::min(l.group_cores, 2u) && i * l.face_rows < out_face_rows; ++i) {
                Conv2dFlatLayout::Core c;
                c.first = i * l.face_rows;
                c.end = std::min(c.first + l.face_rows, out_face_rows);
                clks = std::max(clks, order_subblocks(work, c, h, w, l.chunk_rows, l.cols, any_order));
            }
            if (clks < l.multiply_clks) {
                l.multiply_clks = clks;
                l.subblock_h = h;
                l.subblock_w = w;
            }
        }
    }

    uint32_t f_rows = 0, image_rows = 0;  // pixels of F; output rows of an image (stride 2)
    for (uint32_t g = 0; g < l.groups; ++g) {
        for (uint32_t i = 0; i < l.group_cores; ++i) {
            Conv2dFlatLayout::Core c;
            c.group = g;
            c.index = i;
            if (i * l.face_rows < out_face_rows) {
                c.first = i * l.face_rows;
                c.end = std::min(c.first + l.face_rows, out_face_rows);
                order_subblocks(work, c, l.subblock_h, l.subblock_w, l.chunk_rows, l.cols, any_order);
                const int32_t p0 = c.first * FACE, p1 = c.end * FACE;
                if (kernel == 1) {
                    c.v0 = c.first / 2;
                    c.nv = c.tile_rows();
                } else if (upsample) {
                    // Whole input image rows.
                    const int32_t first = p0 / OW / static_cast<int32_t>(stride);
                    const int32_t last = (std::min(p1, OH * OW) - 1) / OW / static_cast<int32_t>(stride);
                    c.v0 = first * W / T;
                    c.nv = tt::div_up((last + 1) * W, T) - c.v0;
                    c.f0 = c.v0 * T;
                    f_rows = std::max(f_rows, c.nv * T);
                } else if (stride == 1) {
                    c.f0 = floor_div(p0 - W - 1, T) * T;
                    const int32_t f1 = ceil_div(p1 + W + 1, T) * T;
                    c.v0 = std::max(c.f0, 0) / T;
                    c.nv = std::min<uint32_t>(f1 / T, in_tile_rows) - c.v0;
                    f_rows = std::max<uint32_t>(f_rows, f1 - c.f0);
                } else {
                    c.i0 = floor_div(p0 - OW - 1, OW);
                    const int32_t i1 = ceil_div(p1, OW);
                    c.in = i1 - c.i0;
                    c.v0 = std::max(c.i0, 0) * 2 * W / T;
                    c.nv = tt::div_up(std::min(i1, OH) * 2 * W, T) - c.v0;
                    c.f0 = c.v0 * T;
                    f_rows = std::max(f_rows, c.nv * T);
                    image_rows = std::max(image_rows, c.in);
                }
                if (kernel != 1) {
                    // The writer reads ahead only into a CB that holds all the rows.  When L1 is short (see
                    // chunk_rows), a few rows have to do.
                    const uint32_t most = l.chunk_rows == l.rows ? 16 : 8;
                    l.cb_src_tiles = std::max(l.cb_src_tiles, std::min(c.nv, most) * l.ct);
                }
            }
            l.cores.push_back(c);
        }
    }
    const uint32_t stick = l.ct * 64;
    const uint32_t act_width = (kernel == 1 ? 1 : (stride == 1 ? 9 : 12)) * l.ct;
    if (kernel == 1) {
        // no images
    } else if (upsample) {
        l.cb_f_tiles = f_rows * stick / FLAT_TILE_BYTES;
    } else if (stride == 1) {
        const uint32_t faces = f_rows / FACE;
        l.in_planes = features.planes && can_count(faces, 2 * l.ct);
        if (l.in_planes) {
            f_rows = round_up_to_steps(faces) * FACE;
        }
        // The planes and a face of zeros, or the image and two copies.
        l.image_bytes = f_rows * stick;
        l.cb_f_tiles = l.in_planes ? tt::div_up(l.image_bytes + FLAT_FACE_BYTES, FLAT_TILE_BYTES)
                                   : tt::div_up(3 * l.image_bytes, FLAT_TILE_BYTES);
        if (l.in_planes) {
            // Read as faces, only those the windows touch, straight into F.
            for (auto& c : l.cores) {
                if (c.end > 0) {
                    const int32_t p0 = c.first * FACE, p1 = c.end * FACE;
                    c.v0 = std::max(p0 - W - 1, 0) / FACE;
                    c.nv = tt::div_up(std::min(p1 + W + 1, H * W), FACE) - c.v0;
                }
            }
            l.cb_src_tiles = 0;
        }
    } else if (features.planes && set_split_planes(l, OW)) {
        for (auto& c : l.cores) {
            if (c.end > 0) {
                c.nv = tt::div_up(pairs_read(c, OH, OW).pixels(), FACE);
            }
        }
    } else {
        l.f_bytes = f_rows * stick;
        l.image_bytes = image_rows * W * stick;
        l.cb_f_tiles = tt::div_up(l.f_bytes + 4 * l.image_bytes, FLAT_TILE_BYTES);
    }
    if (upsample) {
        l.subblock_h = 1;
        l.subblock_w = l.cols;
        l.cb_act_tiles = l.rows * l.ct;
    } else {
        if (!l.in_planes) {
            (kernel == 1 ? l.cb_src_tiles : l.cb_act_tiles) = l.chunk_rows * act_width;
        }
        l.cb_weights_tiles = kernel * kernel * l.ct * l.cols;
    }
    if (kernel == 3 && !l.in_planes && l.face_rows % 2 != 0) {
        // Too much for the counters of the unpacker.  The tilizer makes whole tiles.
        features.planes = false;
        return conv2d_flat_layout(grid, step, features);
    }
    l.cb_out_tiles = l.chunk_rows * l.cols;
    l.cb_ready_tiles = kernel == 1 ? 0 : 1;
    l.cb_bias_tiles = upsample ? 0 : l.cols;
    l.cb_residual_tiles = !has_residual ? 0 : l.residual_in_output ? 1 : l.rows * l.cols;
    l.l1_bytes = static_cast<uint64_t>(FLAT_TILE_BYTES) *
                 (l.cb_src_tiles + l.cb_f_tiles + 2 * l.cb_ready_tiles + l.cb_act_tiles + l.cb_weights_tiles +
                  l.cb_bias_tiles + l.cb_residual_tiles + l.cb_out_tiles);
    return l;
}

Conv2dFlatFeatures conv2d_flat_features(
    tt::ARCH arch, const std::optional<ttnn::operations::unary::UnaryWithParam>& activation) {
    return {
        .packer_activation = activation.has_value() &&
                             activation->op_type == ttnn::operations::unary::UnaryOpType::SILU && own_silu(arch),
        .packer_residual = accumulate_residual(arch),
        .planes = multiply_planes(arch),
        .half_tiles = arch == tt::ARCH::BLACKHOLE,
        .half_rows = split_tile_rows(arch)};
}

Conv2dFlatCycles conv2d_flat_cycles(const Conv2dFlatLayout& l, tt::ARCH arch) {
    // Peak DRAM bytes per clock of the chip, one tile through a core's NoC port, one DRAM round trip.
    const uint64_t dram_bytes_per_clk = arch == tt::ARCH::BLACKHOLE ? 380 : 288;
    constexpr uint64_t TILE_CLKS = 32, ROUND_TRIP_CLKS = 700, READ_ROWS = 4;
    uint64_t rows_read = 0, most_rows_read = 0;
    for (const auto& c : l.cores) {
        const uint32_t tile_rows = l.in_planes ? tt::div_up(c.nv, 2) : c.nv;
        rows_read += tile_rows;
        most_rows_read = std::max<uint64_t>(most_rows_read, tile_rows);
    }
    return {
        .dram = rows_read * l.ct * FLAT_TILE_BYTES / dram_bytes_per_clk,
        .core = tt::div_up(most_rows_read, READ_ROWS) * ROUND_TRIP_CLKS + most_rows_read * l.ct * TILE_CLKS,
        .multiply = l.multiply_clks};
}

std::optional<Conv2dFlatLayout> conv2d_flat_choose_layout(
    tt::tt_metal::distributed::MeshDevice* device, Conv2dFlatStep& step, uint64_t l1_size, uint64_t l1_free) {
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const auto features = conv2d_flat_features(device->arch(), step.activation);
    auto fitting_layout = [&](uint32_t groups, uint64_t budget) {
        step.groups = groups;
        step.chunk_rows = 0;
        auto l = conv2d_flat_layout(grid, step, features);
        while (l.l1_bytes > budget && l.chunk_rows > 1) {
            step.chunk_rows = tt::div_up(l.chunk_rows, 2);
            l = conv2d_flat_layout(grid, step, features);
        }
        return l.l1_bytes <= budget ? std::optional(l) : std::nullopt;
    };
    const uint32_t kt = tt::div_up(step.out_channels, tt::constants::TILE_WIDTH);
    const uint32_t grid_rows = step.grid_rows != 0 ? step.grid_rows : grid.y;
    std::optional<Conv2dFlatLayout> best;
    uint64_t best_cycles = 0;
    for (const uint64_t budget : {l1_size * 3 / 4, l1_size}) {
        for (uint32_t groups = 1; groups <= std::min(grid_rows, kt); ++groups) {
            if (kt % groups != 0) {
                continue;
            }
            auto l = fitting_layout(groups, budget);
            if (l.has_value()) {
                const uint64_t cycles = conv2d_flat_cycles(*l, device->arch()).total();
                if (!best.has_value() || cycles < best_cycles) {
                    best = std::move(l);
                    best_cycles = cycles;
                }
            }
        }
        if (best.has_value()) {
            break;
        }
    }
    if (best.has_value() && best->l1_bytes > l1_free) {
        best = fitting_layout(best->groups, l1_free);
    }
    if (best.has_value()) {
        step.groups = best->groups;
        step.chunk_rows = best->chunk_rows;
    }
    return best;
}

namespace {
constexpr uint32_t NUM_FLAT_CBS = 9;  // FlatCb in kernels/flat_conv_args.hpp

Conv2dFlatLayout layout_of(const Conv2dFlatStep& step, const Tensor& input) {
    const auto* device = input.device();
    return conv2d_flat_layout(
        device->compute_with_storage_grid_size(), step, conv2d_flat_features(device->arch(), step.activation));
}

// The same for a step whose activations are multiplied from planes: of its rows of faces those of whole tiles, so that
// both kernels are done at the same time.  The reader also clears the pixels around the image and the zero pixels; the
// writer needs writer_start clocks for other things.
uint32_t planes_reader_rows(
    const Conv2dFlatStep& step, const Conv2dFlatLayout& l, const Conv2dFlatLayout::Core& c, uint32_t writer_start) {
    constexpr uint32_t T = tt::constants::TILE_HEIGHT, F = tt::constants::FACE_HEIGHT;
    // Clocks of the RISC, measured: a row of tiles, one of its tiles, one of their faces; the zero pixels; a loop over
    // the planes, and one of them.
    constexpr uint32_t ROW = 19, TILE = 8, FACE = 7, ZEROS = 41, CLEAR = 36, PLANE = 7;
    const auto read = [&](uint32_t rows) { return tt::div_up(rows, 2) * (ROW + l.ct * TILE) + rows * 2 * l.ct * FACE; };
    const uint32_t clear = CLEAR + 2 * l.ct * PLANE, pixels = step.input_height * step.input_width;
    const bool top = c.first * F<step.input_width + 1, bottom = c.end * F + step.input_width + 1> pixels;
    const uint32_t others = ZEROS + (top ? clear : 0) + (bottom ? clear : 0);
    uint32_t best = 0, least = std::numeric_limits<uint32_t>::max();
    for (uint32_t end = c.v0; end <= c.v0 + c.nv; end = std::max(end + 1, tt::div_up(end + 1, 2) * 2)) {
        const uint32_t rows = end - c.v0, clks = std::max(read(rows) + others, writer_start + read(c.nv - rows));
        if (clks < least) {
            least = clks;
            best = rows;
        }
    }
    static_assert(T == 2 * F);
    return best;
}

// The same with stride 2, in pixels: the reader begins with the odd rows of the image, the writer ends with the even
// ones.  Both take the pixels of a row of the image that are in the same tile together, or else those in the same face.
uint32_t pairs_reader_pixels(
    const Conv2dFlatStep& step, const Conv2dFlatLayout& l, const Conv2dFlatLayout::Core& c, uint32_t writer_start) {
    constexpr uint32_t T = tt::constants::TILE_HEIGHT, F = tt::constants::FACE_HEIGHT;
    constexpr uint32_t PIECE = 40, TILE = 12, FACE = 9, CLEAR = 40, PLANE = 9, MATRIX = 40;
    const uint32_t w = step.input_width;
    const auto span = pairs_read(c, step.input_height / 2, w / 2);
    std::vector<std::pair<uint32_t, uint32_t>> pieces;  // pixels and clocks of the RISC, up to there
    uint32_t pixels = 0, clks = 0;
    for (const bool odd : {true, false}) {
        for (uint32_t at = odd ? span.odd : span.even, n; at < span.end; at += n) {
            const uint32_t x = at % w, pixel = (at / w * 2 + odd) * w + x, left = std::min(w - x, span.end - at);
            const bool whole = pixel % T == 0 && left >= T;
            n = whole ? T : std::min(F - pixel % F, left);
            pixels += n;
            clks += PIECE + l.ct * (TILE + (whole ? 4 : 2) * FACE);
            pieces.emplace_back(pixels, clks);
        }
    }
    const uint32_t others = CLEAR + MATRIX + (c.first * F < w / 2 ? CLEAR + 2 * l.ct * PLANE : 0);
    uint32_t best = 0, least = std::max(others, writer_start + clks);
    for (const auto& [n, reader] : pieces) {
        const uint32_t most = std::max(reader + others, writer_start + clks - reader);
        if (most < least) {
            least = most;
            best = n;
        }
    }
    return best;
}

// How many of a core's input tile rows the reader reads; the writer reads the others at the same time.  Only if the CB
// holds them all.  A 3x3 conv cannot start before the last row is there.  A 1x1 conv multiplies them as they come,
// and the writer has the output to write, too: it takes fewer.
// The weights of the first step of a program are not sent ahead: at its start the writer is busy with them, if it sends
// any.  The first core's also has to start every other step (starts_step).
uint32_t reader_rows(
    const Conv2dFlatStep& step,
    const Conv2dFlatLayout& l,
    const Conv2dFlatLayout::Core& c,
    bool sends_weights,
    bool starts_step) {
    if (l.in_planes) {
        const uint32_t writer_start = sends_weights ? 480 : starts_step ? 100 : 40;  // clocks, measured
        return step.stride == 1 ? planes_reader_rows(step, l, c, writer_start)
                                : pairs_reader_pixels(step, l, c, writer_start);
    }
    if (sends_weights) {
        return c.nv;
    }
    if (c.nv * l.ct > l.cb_src_tiles) {
        return c.nv;
    }
    if (step.kernel != 1) {
        return std::max(c.nv / 2, 1u);
    }
    const uint32_t pages_read = c.nv * l.ct, pages_written = c.tile_rows() * l.cols;
    return pages_read > pages_written ? c.nv - tt::div_up((pages_read - pages_written) / 2, l.ct) : c.nv;
}

uint32_t weight_slices(const Conv2dFlatStep& step, const Conv2dFlatLayout& l) {
    if (step.kernel == CONV2D_FLAT_UPSAMPLE) {
        return 0;
    }
    return std::min({l.group_cores, step.kernel * step.kernel * l.ct, FLAT_MAX_WEIGHT_SLICES});
}

// The compile-time words of a step: Config in kernels/flat_conv_args.hpp.
std::vector<uint32_t> config_of(const Conv2dFlatStep& step, const Conv2dFlatLayout& l) {
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    const uint32_t first_half = step.input_channel_offset % TW;
    const bool holds_input =
        std::all_of(l.cores.begin(), l.cores.end(), [&](const auto& core) { return core.nv * l.ct <= l.cb_src_tiles; });
    const bool half_rows = std::any_of(
        l.cores.begin(), l.cores.end(), [](const auto& core) { return core.first % 2 != 0 || core.end % 2 != 0; });
    return {
        step.kernel,
        step.stride,
        l.ct,
        step.input_height,
        step.input_width,
        l.in_planes && step.stride == 2 ? l.face_rows : l.f_bytes,
        l.image_bytes,
        (first_half != 0 ? 1u : 0u) | ((first_half + step.in_channels) % TW != 0 ? 2u : 0u),
        tt::div_up(step.out_channels, 16),
        l.groups * l.cols,
        l.cols,
        l.subblock_w,
        l.subblock_h,
        l.chunk_rows,
        weight_slices(step, l),
        (step.bias.has_value() ? 1u : 0u) | (step.activation.has_value() ? 2u : 0u) | (holds_input ? 4u : 0u) |
            (l.chunk_rows == l.rows ? 8u : 0u) | (l.in_planes ? 16u : 0u) | (half_rows ? 32u : 0u),
        step.scale_w,
        !step.residual.has_value() ? 0u
        : l.residual_in_output     ? 2u
                                   : 1u,
        l.cb_src_tiles,
        l.cb_f_tiles,
        l.cb_ready_tiles,
        l.cb_ready_tiles,
        l.cb_act_tiles,
        l.cb_weights_tiles,
        l.cb_bias_tiles,
        l.cb_residual_tiles,
        l.cb_out_tiles};
}
}  // namespace

namespace {
uint32_t code_of(const std::vector<std::vector<uint32_t>>& configs) {
    uint32_t units = 0;
    for (const auto& config : configs) {
        units += config[0] == 3 ? 2 : 1;  // the kernel size
    }
    return units;
}
}  // namespace

namespace {
// The region of all circular buffers (set_up_circular_buffers in kernels/flat_conv_args.hpp).
struct FlatRegionSize {
    uint32_t weight_area_tiles = 0;
    // At the end: zeros to clear the pixels around the image with, once the first step is done.
    uint32_t zero_tiles = 0;
    uint64_t bytes = 0;
};
FlatRegionSize region_size(const std::vector<Conv2dFlatStep>& steps, const std::vector<Conv2dFlatLayout>& layouts) {
    FlatRegionSize size;
    uint64_t others = 0;
    bool first_step = true;
    for (size_t s = 0; s < steps.size(); ++s) {
        first_step = first_step && (s == 0 || steps[s].beside_previous);
        const auto& l = layouts[s];
        const uint32_t w = l.cb_weights_tiles + l.cb_bias_tiles;
        size.weight_area_tiles = std::max(size.weight_area_tiles, w);
        others = std::max(others, l.l1_bytes - uint64_t{w} * FLAT_TILE_BYTES);
        if (!first_step && steps[s].kernel != 1) {
            // At most a row and two pixels at a time (flat_span, make_images_stride2); an upsample: under a tile row.
            const uint32_t sticks = steps[s].kernel == 3 ? steps[s].input_width + 2 : tt::constants::TILE_HEIGHT;
            size.zero_tiles = std::max(size.zero_tiles, tt::div_up(sticks * l.ct * 64, FLAT_TILE_BYTES));
        }
    }
    size.bytes = (uint64_t{first_step ? 1u : 2u} * size.weight_area_tiles + size.zero_tiles) * FLAT_TILE_BYTES + others;
    return size;
}
}  // namespace

uint64_t conv2d_flat_l1_bytes(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    std::vector<Conv2dFlatLayout> layouts;
    for (const auto& step : params.steps) {
        layouts.push_back(layout_of(step, tensors.tensors[step.input]));
    }
    return region_size(params.steps, layouts).bytes;
}

// Rather low: a program that turns out too large is launched again without its last steps (launch_flat_steps), but one
// that could have held more is not noticed.
constexpr uint32_t FLAT_CODE_UNIT_BYTES = 3840;

uint32_t conv2d_flat_max_code(tt::tt_metal::distributed::MeshDevice* device) {
    if (device->arch() == tt::ARCH::WORMHOLE_B0) {
        return 8;  // the reader must fit in its 16 KB of IRAM
    }
    // From the start of the kernel config buffer to that of the L1 the allocator has.
    const uint64_t buffer =
        device->allocator()->get_base_allocator_addr(HalMemType::L1) +
        tt::tt_metal::experimental::get_device_properties(*device).max_worker_node_local_mem_unreserved_size() -
        device->l1_size_per_core();
    constexpr uint64_t SHARED = 19 * 1024;  // what the steps have in common, and the runtime arguments of 14 steps
    return buffer < SHARED + 2 * FLAT_CODE_UNIT_BYTES ? 2 : (buffer - SHARED) / FLAT_CODE_UNIT_BYTES;
}

uint32_t conv2d_flat_code(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    std::vector<std::vector<uint32_t>> configs;
    for (const auto& step : params.steps) {
        auto config = config_of(step, layout_of(step, tensors.tensors[step.input]));
        if (std::find(configs.begin(), configs.end(), config) == configs.end()) {
            configs.push_back(std::move(config));
        }
    }
    return code_of(configs);
}

ProgramDescriptor Conv2dFlatProgramFactory::create_descriptor(
    const Conv2dFlatParams& args, const Conv2dFlatInputs& tensor_args, Tensor& /*output*/) {
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    const auto& tensors = tensor_args.tensors;
    auto* device = tensors[0].device();
    const CoreCoord grid = device->compute_with_storage_grid_size();

    std::vector<Conv2dFlatLayout> layouts;
    std::vector<std::vector<uint32_t>> configs;
    std::vector<uint32_t> config_index;
    // The steps as the kernels count them: args.steps[begin, end), side by side.
    std::vector<std::pair<size_t, size_t>> kernel_steps;
    uint32_t grid_rows = 0;
    for (const auto& step : args.steps) {
        if (!step.beside_previous) {
            kernel_steps.emplace_back(layouts.size(), layouts.size());
        }
        ++kernel_steps.back().second;
        const auto& l = layouts.emplace_back(layout_of(step, tensors[step.input]));
        grid_rows = std::max(grid_rows, step.first_grid_row + l.groups * l.group_grid_rows);
        auto config = config_of(step, l);
        const auto it = std::find(configs.begin(), configs.end(), config);
        config_index.push_back(it - configs.begin());
        if (it == configs.end()) {
            configs.push_back(std::move(config));
        }
    }
    TT_FATAL(
        code_of(configs) <= conv2d_flat_max_code(device),
        "conv2d_flat: {} different steps take {} units of kernel code, but a program holds {}",
        configs.size(),
        code_of(configs),
        conv2d_flat_max_code(device));
    const auto region = region_size(args.steps, layouts);
    const uint32_t num_cores = grid.x * grid_rows;
    const CoreRangeSet all_cores(CoreRange({0, 0}, {grid.x - 1, grid_rows - 1}));

    ProgramDescriptor desc;
    // One region for all circular buffers; the kernels divide it for each step.
    CBDescriptor cbs{.total_size = static_cast<uint32_t>(region.bytes), .core_ranges = all_cores};
    cbs.experimental_options.kernels_set_up_interfaces = true;
    for (uint32_t id = 0; id < NUM_FLAT_CBS; ++id) {
        cbs.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id),
            .data_format = tt::DataFormat::Float16_b,
            .page_size = FLAT_TILE_BYTES});
    }
    desc.cbs.push_back(std::move(cbs));
    // Two sets for the weight slices, then SEM_FINISHED, SEM_STEP, SEM_INPUT and SEM_BORDER
    // (kernels/flat_conv_common.hpp).
    for (uint32_t id = 0; id < 2 * FLAT_MAX_WEIGHT_SLICES / 4 + 4; ++id) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all_cores, .initial_value = 0});
    }

    std::vector<uint32_t> accessor;
    TensorAccessorArgs(*tensors[0].buffer()).append_to(accessor);  // the same for every DRAM-interleaved tensor
    std::vector<uint32_t> compile_time_args = {
        static_cast<uint32_t>(kernel_steps.size()),
        static_cast<uint32_t>(configs.size()),
        num_cores,
        region.weight_area_tiles,
        region.zero_tiles,
        static_cast<uint32_t>(accessor.size()),
        static_cast<uint32_t>(args.steps.size())};
    compile_time_args.insert(compile_time_args.end(), accessor.begin(), accessor.end());
    auto width = [&](uint32_t tensor) -> uint32_t { return tensors[tensor].padded_shape()[-1] / TW; };
    for (uint32_t k = 0; k < kernel_steps.size(); ++k) {
        for (size_t s = kernel_steps[k].first; s < kernel_steps[k].second; ++s) {  // Part in kernels/flat_conv_args.hpp
            const auto& step = args.steps[s];
            compile_time_args.insert(
                compile_time_args.end(),
                {k, config_index[s], width(step.input), step.residual ? width(*step.residual) : 0, width(step.output)});
        }
    }
    for (const auto& config : configs) {
        compile_time_args.insert(compile_time_args.end(), config.begin(), config.end());
    }

    const std::string dir = "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/";
    const NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    KernelDescriptor reader, writer, compute;
    reader.kernel_source = dir + "flat_conv_reader.cpp";
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch())};
    writer.kernel_source = dir + "flat_conv_writer.cpp";
    writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = writer_noc};
    compute.kernel_source = dir + "flat_conv_compute.cpp";
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    // Like the sharded conv, math_approx_mode is left at its default.
    compute.config = ComputeConfigDescriptor{.math_fidelity = math_fidelity};
    std::map<std::string, std::string> defines;
    for (const auto& step : args.steps) {
        if (step.activation.has_value()) {
            if (step.activation->op_type == ttnn::operations::unary::UnaryOpType::SILU && own_silu(device->arch())) {
                defines["FLAT_SILU"] = "1";
            } else {
                defines = ttnn::operations::unary::utils::get_defines(
                    step.activation->op_type, step.activation->params, "ACTIVATION", "i", DataType::BFLOAT16);
            }
            break;
        }
    }
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device->arch(), num_cores, defines, ttnn::get_throttle_level(args.compute_kernel_config));
    for (const auto& [name, value] : defines) {
        compute.defines.emplace_back(name, value);
    }
    for (auto* kernel : {&reader, &writer, &compute}) {
        kernel->core_ranges = all_cores;
        kernel->compile_time_args = compile_time_args;
    }

    // Multicast rectangle of logical rows [y0, y0 + rows) in the direction the writer's NoC runs.
    auto rectangle = [&](uint32_t y0, uint32_t rows) {
        auto start = device->worker_core_from_logical_core(CoreCoord(0, y0));
        auto end = device->worker_core_from_logical_core(CoreCoord(grid.x - 1, y0 + rows - 1));
        if (writer_noc == NOC::NOC_1) {
            std::swap(start, end);
        }
        return std::array<uint32_t, 4>{
            static_cast<uint32_t>(start.x),
            static_cast<uint32_t>(start.y),
            static_cast<uint32_t>(end.x),
            static_cast<uint32_t>(end.y)};
    };
    const auto first_core = device->worker_core_from_logical_core(CoreCoord(0, 0));
    const auto everyone = rectangle(0, grid_rows);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord coord(i % grid.x, i / grid.x);
        // For the writer FlatProgramArg, then FlatStepArg for every step (kernels/flat_conv_args.hpp).
        std::vector<std::variant<uint32_t, Buffer*>> rt = {
            uint32_t{i == 0}, static_cast<uint32_t>(first_core.x), static_cast<uint32_t>(first_core.y)};
        rt.insert(rt.end(), everyone.begin(), everyone.end());
        std::vector<std::variant<uint32_t, Buffer*>> reader_rt;
        std::vector<uint32_t> compute_rt;
        for (size_t k = 0; k < kernel_steps.size(); ++k) {
            const auto [begin, end] = kernel_steps[k];
            size_t s = end - 1;  // the part on this row of the grid
            while (s > begin && args.steps[s].first_grid_row > coord.y) {
                --s;
            }
            const auto& step = args.steps[s];
            const auto& l = layouts[s];
            const size_t core = i - step.first_grid_row * grid.x;
            // Cores the step has no use for only take part in the barrier.
            const auto c =
                core < l.cores.size() ? l.cores[core] : Conv2dFlatLayout::Core{.index = FLAT_MAX_WEIGHT_SLICES};
            const std::array<uint32_t, 11> work = {
                static_cast<uint32_t>(c.f0),
                c.v0,
                c.nv,
                c.first,
                c.end,
                static_cast<uint32_t>(c.i0),
                c.in,
                c.group * l.cols,
                static_cast<uint32_t>(s - begin),
                c.first_rows + (c.last_rows_first ? 256 : 0),
                reader_rows(step, l, c, k == 0 && c.index < weight_slices(step, l), i == 0)};
            // FlatStepArg: all kernels need the first ones, the reader some more, the writer all.
            compute_rt.insert(compute_rt.end(), work.begin(), work.end() - 1);
            for (auto* const args_of : {&reader_rt, &rt}) {
                args_of->insert(args_of->end(), work.begin(), work.end());
                args_of->emplace_back(tensors[step.input].buffer());
                args_of->emplace_back(step.input_channel_offset / TW);
                args_of->emplace_back(tensors[step.residual.value_or(step.input)].buffer());
                args_of->emplace_back(step.residual_channel_offset / 16);
            }
            rt.emplace_back(tensors[step.weights].buffer());
            rt.emplace_back(tensors[step.bias.value_or(step.weights)].buffer());
            rt.emplace_back(tensors[step.output].buffer());
            rt.emplace_back(step.output_channel_offset / TW);
            rt.emplace_back(c.index);
            rt.emplace_back(l.group_cores - 1);
            const auto group = rectangle(step.first_grid_row + c.group * l.group_grid_rows, l.group_grid_rows);
            rt.insert(rt.end(), group.begin(), group.end());
        }
        reader.emplace_runtime_args(coord, reader_rt);
        writer.emplace_runtime_args(coord, rt);
        compute.runtime_args.emplace_back(coord, compute_rt);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
