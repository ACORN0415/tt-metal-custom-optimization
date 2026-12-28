// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <algorithm>
#include <array>
#include <bit>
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
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
constexpr uint32_t FLAT_TILE_BYTES = 2048;
constexpr uint32_t FLAT_DST_TILES = 8;
constexpr uint32_t FLAT_FACE_BYTES = 512;
// WeightUnits::MOST - 1; the NoC counts 255 reads for a transaction id, and a unit is rounded up to a packet of 8
// tiles.
constexpr uint32_t FLAT_WEIGHT_UNITS = 7, FLAT_MOST_READS_PER_UNIT = 248;
// FlatStepArg, NO_PART, COLUMNS_BEFORE_GAP, GAP and FlatStart in kernels/flat_conv_args.hpp.
constexpr uint32_t FLAT_COMPUTE_STEP_ARGS = 10, FLAT_READER_STEP_ARGS = 22, FLAT_WRITER_STEP_ARGS = 25;
constexpr uint32_t FLAT_ARG_PART = 8, FLAT_NO_PART = 255, COLUMNS_BEFORE_GAP = 7, GAP = 2;
constexpr uint32_t SEM_FINISHED = 2, SEM_PART_FINISHED = 6, SEM_FINISHED_ODD = 8, NUM_FLAT_SEMAPHORES = 12;
enum class FlatStart : uint32_t { ALL, OWN, ALL_THEN_WEIGHTS };
constexpr uint32_t FLAT_MOST_TILE_PITCH = 255;  // MOST_PITCH in kernels/flat_conv_planes.hpp

// kernels/flat_conv_silu.hpp instead of the LLK's SiLU.  TT_CONV_FLAT_SILU=0 turns it off.
bool own_silu() {
    const char* env = std::getenv("TT_CONV_FLAT_SILU");
    return env == nullptr || std::string(env) != "0";
}

// Clocks of it for a tile half (16 rows of 32 values): 11 a row, or 14 and the stalls between dependent instructions
// when the kernels are built without SFPLOADMACRO.
uint64_t silu_half_clks() {
    const char* env = std::getenv("TT_METAL_DISABLE_SFPLOADMACRO");
    return env == nullptr || env[0] != '1' ? 180 : 270;
}

// 3x3 convs without an activation matrix.  TT_CONV_FLAT_PLANES=0 turns it off.
bool multiply_planes() {
    const char* env = std::getenv("TT_CONV_FLAT_PLANES");
    return env == nullptr || std::string(env) != "0";
}

// Residuals through the packer's L1 accumulation instead of the math engine.  TT_CONV_FLAT_L1_ACC=0 turns it off.
bool accumulate_residual() {
    const char* env = std::getenv("TT_CONV_FLAT_L1_ACC");
    return env == nullptr || std::string(env) != "0";
}

// TT_CONV_FLAT_HALF_ROWS=0 turns it off.
bool split_tile_rows() {
    const char* env = std::getenv("TT_CONV_FLAT_HALF_ROWS");
    return env == nullptr || std::string(env) != "0";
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
    const uint64_t activation_clks = work.activation_halves == 0 ? 0 : silu_half_clks();
    uint64_t multiplied = 0, packed = 0, packed_before = 0;  // when; the last one: the subblock before the last
    const auto faces_of = [&](uint32_t row, uint32_t h) {
        return std::min(core.end, (t0 + row + h) * 2) - std::max(core.first, (t0 + row) * 2);
    };
    const auto add = [&](uint32_t faces, uint32_t h) {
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
                     uint64_t{faces} * halves(work.activation_halves) * activation_clks / 2 + SUBBLOCK_PACK_CLKS;
        }
    };
    uint64_t clks = 0, multiplied_after = 0, packed_after = 0;  // the last row of subblocks; from its end to the others
    for (uint32_t done = 0, n = 0; done < rows; done += n) {
        n = done == 0 ? core.first_rows : std::min({h, rows - done, chunk_rows - done % chunk_rows});
        const uint32_t row = !core.last_rows_first ? done : done == 0 ? rows - n : done - core.first_rows;
        const uint64_t before = packed;
        add(faces_of(row, n), n);
        // Once two whole rows of them have taken as long, and have left the threads as far apart, all others will.
        const bool same = done > 0 && n == h && faces_of(row, n) == 2 * h && packed - before == clks &&
                          packed - multiplied == multiplied_after && packed - packed_before == packed_after;
        if (same && rows <= chunk_rows) {
            const uint32_t end = rows - (core.last_rows_first ? 0 : 1);  // the last row may be half a one
            const uint32_t others = end > done + n ? (end - done - n) / h : 0;
            for (uint64_t* at : {&multiplied, &packed, &packed_before}) {
                *at += others * clks;
            }
            done += others * h;
        }
        clks = n == h && faces_of(row, n) == 2 * h ? packed - before : 0;
        multiplied_after = packed - multiplied;
        packed_after = packed - packed_before;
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

// The counters of an unpacker go up to 255.  It reaches the next plane in up to 3 equal steps of so many faces that it
// can count on for the rows of a subblock, and what is behind all planes in up to 255 such steps (flat_planes::Steps).
constexpr uint32_t MOST_COUNTED = 255, MOST_STEP_FACES = MOST_COUNTED - 2 * 8, MOST_STEPS = 3;
bool can_count(uint32_t faces, uint32_t planes) {
    const uint32_t steps = tt::div_up(faces, MOST_STEP_FACES);
    return steps <= MOST_STEPS && planes * steps < MOST_COUNTED;
}
uint32_t round_up_to_steps(uint32_t faces) { return tt::round_up(faces, tt::div_up(faces, MOST_STEP_FACES)); }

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

// Whether there is a rectangle of cores for each of so many groups.
bool groups_fit(const CoreCoord& grid, uint32_t groups) {
    return groups > 0 && tt::div_up<uint32_t>(groups, std::min<uint32_t>(groups, grid.x)) <= grid.y;
}
}  // namespace

Conv2dFlatLayout conv2d_flat_layout(CoreCoord grid, const Conv2dFlatStep& step, Conv2dFlatFeatures features) {
    if (step.grid_rows != 0) {
        grid = {step.grid_cols, step.grid_rows};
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
    TT_FATAL(groups_fit(grid, groups) && kt % groups == 0, "conv2d_flat: {} channel groups", groups);
    l.groups = groups;
    l.group_cores = 0;
    for (uint32_t in_row = 1; in_row <= std::min<uint32_t>(groups, grid.x); ++in_row) {
        const uint32_t cols = grid.x / in_row, rows = grid.y / tt::div_up(groups, in_row);
        if (cols * rows > l.group_cores) {
            l.groups_in_row = in_row;
            l.group_grid_cols = cols;
            l.group_grid_rows = rows;
            l.group_cores = cols * rows;
        }
    }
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
    // Where only half of a tile's channels are in use, just those are multiplied (kernels/flat_conv_math.hpp).
    uint32_t in_halves = tt::div_up(first_channel + in_channels, tt::constants::FACE_WIDTH);
    if (features.planes && kernel == 3) {
        in_halves -= first_channel / tt::constants::FACE_WIDTH;
    }
    constexpr uint32_t READ_ROWS = 4;
    const uint32_t most_h = std::min(l.chunk_rows, kernel == 1 && l.rows > READ_ROWS ? tt::div_up(l.rows, 4) : l.rows);
    const Multiplication work{
        kernel * kernel * in_halves,
        std::min(2 * l.cols, out_halves),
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
    std::vector<Conv2dFlatLayout::Core> ordered;  // cores with other numbers of rows
    for (uint32_t g = 0; g < l.groups; ++g) {
        for (uint32_t i = 0; i < l.group_cores; ++i) {
            Conv2dFlatLayout::Core c;
            c.group = g;
            c.index = i;
            if (i * l.face_rows < out_face_rows) {
                c.first = i * l.face_rows;
                c.end = std::min(c.first + l.face_rows, out_face_rows);
                const auto like = std::find_if(ordered.begin(), ordered.end(), [&](const auto& o) {
                    return o.end - o.first == c.end - c.first && o.first % 2 == c.first % 2;
                });
                if (like != ordered.end()) {
                    c.first_rows = like->first_rows;
                    c.last_rows_first = like->last_rows_first;
                } else {
                    order_subblocks(work, c, l.subblock_h, l.subblock_w, l.chunk_rows, l.cols, any_order);
                    ordered.push_back(c);
                }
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
        l.subblock_w = std::min(l.cols, FLAT_DST_TILES);  // of the writer
        while (l.cols % l.subblock_w != 0) {
            --l.subblock_w;
        }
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
    // More weights than WeightUnits of kernels/flat_conv_common.hpp takes.
    // Too much to fit, for the purposes of everybody who asks.
    if (!upsample && tt::div_up(kernel * kernel * l.ct, FLAT_WEIGHT_UNITS) * l.cols > FLAT_MOST_READS_PER_UNIT) {
        l.l1_bytes = std::numeric_limits<uint32_t>::max();
    }
    return l;
}

Conv2dFlatFeatures conv2d_flat_features(const std::optional<ttnn::operations::unary::UnaryWithParam>& activation) {
    return {
        .packer_activation =
            activation.has_value() && activation->op_type == ttnn::operations::unary::UnaryOpType::SILU && own_silu(),
        .packer_residual = accumulate_residual(),
        .planes = multiply_planes(),
        .half_rows = split_tile_rows()};
}

std::vector<uint32_t> conv2d_flat_switches() {
    return {
        own_silu(),
        static_cast<uint32_t>(silu_half_clks()),
        accumulate_residual(),
        multiply_planes(),
        split_tile_rows()};
}

Conv2dFlatCycles conv2d_flat_cycles(const Conv2dFlatLayout& l, bool input_in_l1) {
    // What steps of all kinds took in a simulator of the chip with the latencies of
    // tt_metal/impl/experimental/noc_estimator/latencies/noc_latencies.yaml.  DRAM: what comes from all banks per
    // clock, once it does.  L1 of other cores: for every tile, while those read, too.
    constexpr uint64_t DRAM_BYTES_PER_CLK = 350, DRAM_CLKS = 700, TILE_CLKS = 40, ROUND_TRIP_CLKS = 600;
    // About what is there when a 1x1 conv begins to multiply: the kernels read 4 rows at a time, some of them both.
    constexpr uint64_t BATCH_ROWS = 8;
    // The sender reads its input and then the weights, sends them, and only then the output tiles it has by then.
    constexpr uint64_t SEND_CLKS = 2000, SEND_TILE_CLKS = 37;
    uint64_t rows_read = 0, most_rows_read = 0;
    for (const auto& c : l.cores) {
        const uint32_t tile_rows = l.in_planes ? tt::div_up(c.nv, 2) : c.nv;
        rows_read += tile_rows;
        most_rows_read = std::max<uint64_t>(most_rows_read, tile_rows);
    }
    const uint64_t weight_tiles = l.weights_bytes() / FLAT_TILE_BYTES;
    return {
        .dram_wait = input_in_l1 ? 0 : DRAM_CLKS,
        .dram = input_in_l1 ? 0 : rows_read * l.ct * FLAT_TILE_BYTES / DRAM_BYTES_PER_CLK,
        .core = ROUND_TRIP_CLKS + most_rows_read * l.ct * TILE_CLKS,
        .multiply = l.multiply_clks,
        .batches = l.cb_f_tiles == 0 ? std::max<uint32_t>(tt::div_up(most_rows_read, BATCH_ROWS), 1) : 1,
        .weights = weight_tiles == 0 ? 0 : SEND_CLKS + weight_tiles * SEND_TILE_CLKS};
}

namespace {
// Of the step with so many groups, in chunks that are short enough.
std::optional<Conv2dFlatLayout> fitting_layout(
    CoreCoord grid, Conv2dFlatStep step, const Conv2dFlatFeatures& features, uint32_t groups, uint64_t budget) {
    step.groups = groups;
    step.chunk_rows = 0;
    auto l = conv2d_flat_layout(grid, step, features);
    while (l.l1_bytes > budget && l.chunk_rows > 1) {
        step.chunk_rows = tt::div_up(l.chunk_rows, 2);
        l = conv2d_flat_layout(grid, step, features);
    }
    return l.l1_bytes <= budget ? std::optional(l) : std::nullopt;
}
}  // namespace

std::vector<Conv2dFlatLayout> conv2d_flat_layouts(CoreCoord grid, const Conv2dFlatStep& step, uint64_t budget) {
    const auto features = conv2d_flat_features(step.activation);
    const uint32_t kt = tt::div_up(step.out_channels, tt::constants::TILE_WIDTH);
    std::vector<Conv2dFlatLayout> layouts;
    for (uint32_t groups = 1; groups <= kt && groups_fit(grid, groups); ++groups) {
        if (kt % groups == 0) {
            if (auto l = fitting_layout(grid, step, features, groups, budget)) {
                layouts.push_back(std::move(*l));
            }
        }
    }
    return layouts;
}

std::optional<Conv2dFlatLayout> conv2d_flat_choose_layout(
    tt::tt_metal::distributed::MeshDevice* device,
    Conv2dFlatStep& step,
    bool input_in_l1,
    uint64_t l1_size,
    uint64_t l1_free) {
    const CoreCoord grid =
        step.grid_rows != 0 ? CoreCoord(step.grid_cols, step.grid_rows) : device->compute_with_storage_grid_size();
    auto best_layout = [&](uint64_t budget) -> std::optional<Conv2dFlatLayout> {
        auto layouts = conv2d_flat_layouts(grid, step, budget);
        const auto best = std::ranges::min_element(
            layouts, {}, [&](const Conv2dFlatLayout& l) { return conv2d_flat_cycles(l, input_in_l1).total(); });
        return best != layouts.end() ? std::optional(std::move(*best)) : std::nullopt;
    };
    auto best = best_layout(l1_size * 3 / 4);
    if (!best.has_value()) {
        best = best_layout(l1_size);
    }
    if (best.has_value() && best->l1_bytes > l1_free) {
        best = fitting_layout(grid, step, conv2d_flat_features(step.activation), best->groups, l1_free);
        if (!best.has_value()) {
            best = best_layout(l1_free);  // more groups: less weights on each core
        }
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
    return conv2d_flat_layout(device->compute_with_storage_grid_size(), step, conv2d_flat_features(step.activation));
}

// The same for a step whose activations are multiplied from planes: of its rows of faces those of whole tiles, so that
// both kernels are done at the same time.  The reader also clears the pixels around the image and the zero pixels; each
// of them needs so many clocks for other things first.
uint32_t planes_reader_rows(
    const Conv2dFlatStep& step,
    const Conv2dFlatLayout& l,
    const Conv2dFlatLayout::Core& c,
    uint32_t reader_start,
    uint32_t writer_start) {
    constexpr uint32_t T = tt::constants::TILE_HEIGHT, F = tt::constants::FACE_HEIGHT;
    // Clocks of the RISC, measured: a row of tiles, one of its tiles, one of their faces; the zero pixels; a loop over
    // the planes, and one of them.
    constexpr uint32_t ROW = 19, TILE = 8, FACE = 7, ZEROS = 41, CLEAR = 36, PLANE = 7;
    const auto read = [&](uint32_t rows) { return tt::div_up(rows, 2) * (ROW + l.ct * TILE) + rows * 2 * l.ct * FACE; };
    const uint32_t clear = CLEAR + 2 * l.ct * PLANE, pixels = step.input_height * step.input_width;
    const bool top = c.first * F<step.input_width + 1, bottom = c.end * F + step.input_width + 1> pixels;
    const uint32_t others = reader_start + ZEROS + (top ? clear : 0) + (bottom ? clear : 0);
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
    const Conv2dFlatStep& step,
    const Conv2dFlatLayout& l,
    const Conv2dFlatLayout::Core& c,
    uint32_t reader_start,
    uint32_t writer_start) {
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
    const uint32_t others = reader_start + CLEAR + MATRIX + (c.first * F < w / 2 ? CLEAR + 2 * l.ct * PLANE : 0);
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
// The reader of the core that sends the weights requests them first if they have not been sent ahead.
uint32_t reader_rows(
    const Conv2dFlatStep& step, const Conv2dFlatLayout& l, const Conv2dFlatLayout::Core& c, bool sends_weights) {
    if (l.in_planes) {
        constexpr uint32_t WRITER_START = 20;
        const uint32_t reader_start = sends_weights ? 60 + 25 * (l.cb_weights_tiles + l.cb_bias_tiles) : 0;
        return step.stride == 1 ? planes_reader_rows(step, l, c, reader_start, WRITER_START)
                                : pairs_reader_pixels(step, l, c, reader_start, WRITER_START);
    }
    if (sends_weights) {
        return c.nv;  // its rows will be there before the weights have come to all cores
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

// The words of a step's configuration: Config in kernels/flat_conv_args.hpp.
constexpr uint32_t FLAT_BYTES_UNIT = 64;  // of the numbers of bytes among them
constexpr size_t KERNEL_WORD = 0, STRIDE_WORD = 1, CT_WORD = 2, F_BYTES_WORD = 5, PLANE_BYTES_WORD = 6,
                 CHANNEL_WINDOW_WORD = 7, KT_WORD = 9, SUBBLOCK_W_WORD = 11, SUBBLOCK_H_WORD = 12, FLAGS_WORD = 14,
                 SCALE_W_WORD = 15, RESIDUAL_WORD = 16, FIRST_CB_WORD = 17,
                 CB_STARTS_WORD = FIRST_CB_WORD + NUM_FLAT_CBS;  // of CB_F, CB_ACT, CB_RESIDUAL, CB_OUT
constexpr uint32_t FLAG_BIAS = 1, FLAG_ACTIVATION = 2, FLAG_HOLDS_INPUT = 4, FLAG_HOLDS_OUTPUT = 8, FLAG_IN_PLANES = 16,
                   FLAG_HALF_ROWS = 32, FLAG_ODD_HALVES = 64, FLAG_WIDE = 128;
constexpr uint32_t NO_RESIDUAL = 0, RESIDUAL_BY_MATH = 1, RESIDUAL_IN_OUTPUT = 2;
std::vector<uint32_t> config_of(const Conv2dFlatStep& step, const Conv2dFlatLayout& l) {
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    const uint32_t first_half = step.input_channel_offset % TW;
    const bool holds_input =
        std::all_of(l.cores.begin(), l.cores.end(), [&](const auto& core) { return core.nv * l.ct <= l.cb_src_tiles; });
    const bool half_rows = std::any_of(
        l.cores.begin(), l.cores.end(), [](const auto& core) { return core.first % 2 != 0 || core.end % 2 != 0; });
    // Where the circular buffers start, in the order of FlatCb.  Weights and bias have a place of their own.
    const uint32_t cb_act = l.cb_src_tiles + l.cb_f_tiles + 2 * l.cb_ready_tiles;
    const uint32_t out_halves = tt::div_up(step.out_channels, 16);
    // Of the activation matrix, if there is one, in tiles.
    const uint32_t act_width = l.ct * (step.kernel != 3 ? 1 : step.stride == 1 ? 9 : 12);
    const uint32_t cb_residual = cb_act + l.cb_act_tiles, cb_out = cb_residual + l.cb_residual_tiles;
    return {
        step.kernel,
        step.stride,
        l.ct,
        step.input_height,
        step.input_width,
        l.in_planes && step.stride == 2 ? l.face_rows : l.f_bytes / FLAT_BYTES_UNIT,
        l.image_bytes / (l.in_planes ? 2 * l.ct : 1) / FLAT_BYTES_UNIT,
        (first_half != 0 ? 1u : 0u) | ((first_half + step.in_channels) % TW != 0 ? 2u : 0u),
        out_halves,
        l.groups * l.cols,
        l.cols,
        l.subblock_w,
        l.subblock_h,
        l.chunk_rows,
        (step.bias.has_value() ? FLAG_BIAS : 0u) | (step.activation.has_value() ? FLAG_ACTIVATION : 0u) |
            (holds_input ? FLAG_HOLDS_INPUT : 0u) | (l.chunk_rows == l.rows ? FLAG_HOLDS_OUTPUT : 0u) |
            (l.in_planes ? FLAG_IN_PLANES : 0u) | (half_rows ? FLAG_HALF_ROWS : 0u) |
            (out_halves % 2 != 0 ? FLAG_ODD_HALVES : 0u) | (!l.in_planes && act_width > 255 ? FLAG_WIDE : 0u),
        step.scale_w,
        !step.residual.has_value() ? NO_RESIDUAL
        : l.residual_in_output     ? RESIDUAL_IN_OUTPUT
                                   : RESIDUAL_BY_MATH,
        l.cb_src_tiles,
        l.cb_f_tiles,
        l.cb_ready_tiles,
        l.cb_ready_tiles,
        l.cb_act_tiles,
        l.cb_weights_tiles,
        l.cb_bias_tiles,
        l.cb_residual_tiles,
        l.cb_out_tiles,
        l.cb_src_tiles,
        cb_act,
        cb_residual,
        cb_out};
}

// Who has code of its own: the data-movement kernels, and the three threads of the compute kernel.
enum class FlatRisc { DATA_MOVEMENT, UNPACK, MATH, PACK };

// Configurations as a kernel is compiled for them.  Those of the same kind share one, and its code: words that they do
// not have in common are in a table then, 16 bits each.
struct SharedConfigs {
    // Of the part_configs that they are made from: which one, and where its words start in the table.
    std::vector<uint32_t> index, table_offset;
    std::vector<uint32_t> compile_time_args;  // of all: a bit for every word that is in the table, and the words
    std::vector<uint32_t> firsts;             // of every kind: the first of the part_configs that has it
    std::vector<uint32_t> table;              // two words each

    // What there is no use for.
    static void drop_unused(std::vector<uint32_t>& config, FlatRisc risc);
    static bool same_kind(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, FlatRisc risc);

    SharedConfigs(std::vector<std::vector<uint32_t>> part_configs, FlatRisc risc) {
        for (auto& config : part_configs) {
            drop_unused(config, risc);
        }
        std::vector<std::vector<size_t>> groups;
        for (size_t i = 0; i < part_configs.size(); ++i) {
            const auto group = std::find_if(groups.begin(), groups.end(), [&](const auto& g) {
                return same_kind(part_configs[g.front()], part_configs[i], risc);
            });
            if (group == groups.end()) {
                groups.push_back({i});
            } else {
                group->push_back(i);
            }
        }
        index.resize(part_configs.size());
        table_offset.resize(part_configs.size());
        std::vector<uint32_t> words;
        for (uint32_t g = 0; g < groups.size(); ++g) {
            firsts.push_back(groups[g].front());
            auto common = part_configs[groups[g].front()];
            uint32_t in_table = 0;
            for (const size_t i : groups[g]) {
                common[FLAGS_WORD] |= part_configs[i][FLAGS_WORD];
                for (size_t w = 0; w < common.size(); ++w) {
                    in_table |= uint32_t{w != FLAGS_WORD && part_configs[i][w] != common[w]} << w;
                }
            }
            compile_time_args.push_back(in_table);
            for (size_t w = 0; w < common.size(); ++w) {
                compile_time_args.push_back((in_table >> w & 1) != 0 ? 0 : common[w]);
            }
            for (const size_t i : groups[g]) {
                index[i] = g;
                table_offset[i] = words.size();
                for (size_t w = 0; w < common.size(); ++w) {
                    if ((in_table >> w & 1) != 0) {
                        words.push_back(part_configs[i][w]);
                    }
                }
            }
        }
        for (size_t i = 0; i < words.size(); i += 2) {
            table.push_back(words[i] | (i + 1 < words.size() ? words[i + 1] << 16 : 0));
        }
    }
};

void SharedConfigs::drop_unused(std::vector<uint32_t>& config, FlatRisc risc) {
    const auto drop = [&](uint32_t flags, std::initializer_list<uint32_t> cbs) {
        config[FLAGS_WORD] &= ~flags;
        for (const uint32_t cb : cbs) {
            config[FIRST_CB_WORD + cb] = 0;
        }
    };
    switch (risc) {
        // Not the tiles of CB_F, of the two CBs that only count, of weights and bias.
        case FlatRisc::DATA_MOVEMENT: drop(FLAG_ACTIVATION | FLAG_ODD_HALVES | FLAG_WIDE, {1, 2, 3, 5, 6}); break;
        case FlatRisc::UNPACK: drop(FLAG_ACTIVATION | FLAG_ODD_HALVES, {}); break;
        case FlatRisc::MATH:
            drop(FLAG_HOLDS_INPUT | FLAG_WIDE, {});
            std::fill(config.begin() + FIRST_CB_WORD, config.end(), 0);
            if (config[RESIDUAL_WORD] == RESIDUAL_IN_OUTPUT) {
                config[RESIDUAL_WORD] = NO_RESIDUAL;
            }
            break;
        case FlatRisc::PACK: {
            drop(FLAG_BIAS | FLAG_HOLDS_INPUT | FLAG_WIDE, {2, 3, 5, 6, 7});
            config[CB_STARTS_WORD + 2] = 0;
            const bool from_planes = config[KERNEL_WORD] == 3 && (config[FLAGS_WORD] & FLAG_IN_PLANES) != 0;
            if (config[KERNEL_WORD] == 1 || (from_planes && config[STRIDE_WORD] == 1)) {
                // The thread only packs the output, so all of these are the same to it: planes.
                config[KERNEL_WORD] = 3;
                config[FLAGS_WORD] |= FLAG_IN_PLANES;
                for (const size_t word :
                     {CT_WORD,
                      F_BYTES_WORD,
                      PLANE_BYTES_WORD,
                      CHANNEL_WINDOW_WORD,
                      KT_WORD,
                      CB_STARTS_WORD,
                      CB_STARTS_WORD + 1}) {
                    config[word] = 0;
                }
                drop(0, {0, 1, 4});
            }
            break;
        }
    }
}

bool SharedConfigs::same_kind(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, FlatRisc risc) {
    if (a == b) {
        return true;
    }
    // Words that decide what code there is.
    for (const size_t word : {KERNEL_WORD, STRIDE_WORD, CHANNEL_WINDOW_WORD, SCALE_W_WORD}) {
        if (a[word] != b[word]) {
            return false;
        }
    }
    // The code for a residual in the output does for a step without any, too.
    if ((a[RESIDUAL_WORD] == RESIDUAL_BY_MATH) != (b[RESIDUAL_WORD] == RESIDUAL_BY_MATH)) {
        return false;
    }
    // The LLK's tilizer and untilizer are compiled for the width of a block.
    if (risc != FlatRisc::DATA_MOVEMENT &&
        (a[KERNEL_WORD] == CONV2D_FLAT_UPSAMPLE || (a[KERNEL_WORD] == 3 && (a[FLAGS_WORD] & FLAG_IN_PLANES) == 0))) {
        return false;
    }
    const auto fits = [](uint32_t word) { return word <= std::numeric_limits<uint16_t>::max(); };
    // Code for half rows, or half tiles, does for a step without them, too.
    constexpr uint32_t MERGED = FLAG_HALF_ROWS | FLAG_ODD_HALVES;
    return (a[FLAGS_WORD] | MERGED) == (b[FLAGS_WORD] | MERGED) && std::all_of(a.begin(), a.end(), fits) &&
           std::all_of(b.begin(), b.end(), fits);
}
}  // namespace

namespace {
// Bytes in the kernel config buffer of a program of several steps, about.  Of the 50 programs of 4 to 39 steps that
// YOLOv8n makes with buffers of 60 to 200 KB, most take 2 to 9 KB less, and none that this lets into the buffer more:
// one that turns out too large costs more than room to spare (launch_flat_steps).
uint32_t code_of_steps(uint32_t steps, bool side_by_side) { return 17000 + 870 * steps + (side_by_side ? 6600 : 0); }
// Of a kind of step, with its share of the other threads' code: the math thread has about as many kinds as the
// data-movement kernels, the pack thread mostly fewer (drop_unused).
constexpr std::array CODE_RISCS = {FlatRisc::UNPACK, FlatRisc::DATA_MOVEMENT};
uint32_t code_of_kind(const std::vector<uint32_t>& config, FlatRisc risc) {
    const uint32_t kernel = config[KERNEL_WORD];
    if (risc == FlatRisc::UNPACK) {
        return kernel == 1 ? 2100 : kernel == 3 ? 7500 : 6300;
    }
    return kernel == 1 ? 1600 : kernel == 3 ? 2900 : 0;
}
uint32_t code_of(const std::vector<std::vector<uint32_t>>& configs, const std::vector<Conv2dFlatStep>& steps) {
    uint32_t bytes = code_of_steps(
        steps.size(), std::any_of(steps.begin(), steps.end(), [](const auto& step) { return step.beside_previous; }));
    for (const FlatRisc risc : CODE_RISCS) {
        for (const uint32_t config : SharedConfigs(configs, risc).firsts) {
            bytes += code_of_kind(configs[config], risc);
        }
    }
    return bytes;
}
}  // namespace

Conv2dFlatCode::Kinds Conv2dFlatCode::kinds_of(const Conv2dFlatStep& step, const Conv2dFlatLayout& layout) {
    Kinds result;
    for (size_t r = 0; r < CODE_RISCS.size(); ++r) {
        auto config = config_of(step, layout);
        SharedConfigs::drop_unused(config, CODE_RISCS[r]);
        const auto kind = std::find_if(kinds_[r].begin(), kinds_[r].end(), [&](const auto& k) {
            return SharedConfigs::same_kind(k, config, CODE_RISCS[r]);
        });
        const size_t i = kind - kinds_[r].begin();
        if (i == 64 * result.bits[r].size()) {
            result.other_bytes += code_of_kind(config, CODE_RISCS[r]);
            continue;
        }
        result.bits[r][i / 64] = uint64_t{1} << i % 64;
        if (kind == kinds_[r].end()) {
            kinds_[r].push_back(std::move(config));
        }
    }
    return result;
}

uint32_t Conv2dFlatCode::bytes(const Kinds& kinds, uint32_t steps, bool side_by_side) const {
    uint32_t bytes = code_of_steps(steps, side_by_side) + kinds.other_bytes;
    for (size_t r = 0; r < CODE_RISCS.size(); ++r) {
        for (size_t i = 0; i < kinds.bits[r].size(); ++i) {
            for (uint64_t left = kinds.bits[r][i]; left != 0; left &= left - 1) {
                bytes += code_of_kind(kinds_[r][64 * i + std::countr_zero(left)], CODE_RISCS[r]);
            }
        }
    }
    return bytes;
}

uint32_t conv2d_flat_zero_tiles(const Conv2dFlatStep& step, const Conv2dFlatLayout& layout) {
    if (step.kernel == 1) {
        return 0;
    }
    // At most a row and two pixels at a time (flat_span, make_images_stride2); an upsample: under a tile row.
    const uint32_t sticks = step.kernel == 3 ? step.input_width + 2 : tt::constants::TILE_HEIGHT;
    return tt::div_up(sticks * layout.ct * 64, FLAT_TILE_BYTES);
}

namespace {
// The region of all circular buffers (set_up_circular_buffers in kernels/flat_conv_args.hpp).
struct FlatRegionSize {
    uint32_t weight_area_tiles = 0;
    uint32_t zero_tiles = 0;  // at the end, see conv2d_flat_zero_tiles()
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
        others = std::max(others, l.l1_bytes - l.weights_bytes());
        if (!first_step) {
            size.zero_tiles = std::max(size.zero_tiles, conv2d_flat_zero_tiles(steps[s], l));
        }
    }
    size.bytes = (uint64_t{first_step ? 1u : 2u} * size.weight_area_tiles + size.zero_tiles) * FLAT_TILE_BYTES + others;
    return size;
}
}  // namespace

namespace {
// The rows of tiles of the input that a core reads, [first, second).
std::pair<uint32_t, uint32_t> input_rows(
    const Conv2dFlatStep& step, const Conv2dFlatLayout& l, const Conv2dFlatLayout::Core& c) {
    if (c.nv == 0) {
        return {0, 0};
    }
    if (l.in_planes && step.stride == 1) {
        return {c.v0 / 2, tt::div_up(c.v0 + c.nv, 2)};
    }
    if (l.in_planes) {
        const uint32_t image_rows = 2 * std::min<uint32_t>(c.i0 + c.in, step.input_height / 2);
        return {c.v0, tt::div_up(image_rows * step.input_width, tt::constants::TILE_HEIGHT)};
    }
    return {c.v0, c.v0 + c.nv};
}
}  // namespace

std::vector<uint32_t> conv2d_flat_places(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    std::vector<uint32_t> places(tensors.tensors.size());
    const char* env = std::getenv("TT_CONV_FLAT_PLACES");
    if (env != nullptr && std::string_view(env) == "0") {
        return places;
    }
    const auto& steps = params.steps;
    std::vector<Conv2dFlatLayout> layouts;
    for (const auto& step : steps) {
        layouts.push_back(layout_of(step, tensors.tensors[step.input]));
    }
    const auto grid = tensors.tensors.front().device()->compute_with_storage_grid_size();
    std::vector<uint32_t> sent(grid.x * grid.y);
    for (uint32_t tensor = 0; tensor < places.size(); ++tensor) {
        // The rows that most of the channels are written in, as far as a core then writes all channels of its rows.
        std::map<uint32_t, uint32_t> channels;
        uint32_t face_rows = 0, writers = 0;
        for (size_t s = 0; s < steps.size(); ++s) {
            if (steps[s].output == tensor) {
                ++writers;
                if (layouts[s].groups == 1) {
                    channels[layouts[s].face_rows] += steps[s].out_channels;
                }
            }
        }
        for (const auto& [rows, written] : channels) {
            face_rows = face_rows == 0 || written > channels[face_rows] ? rows : face_rows;
        }
        if (face_rows == 0) {
            continue;
        }
        // Not if few cores have it and many read it, as all channel groups do: a step then takes longer to read it by
        // about the clocks in which the busiest core sends, on two NoCs, what a bank would not have to if it were
        // interleaved.  What there is to gain is one way around the chip, for every step that writes it.
        constexpr uint32_t SEND_CLKS = FLAT_TILE_BYTES / 64 / 2, WAY_CLKS = 250;
        uint32_t clks = 0;
        for (size_t s = 0; s < steps.size(); ++s) {
            const auto& l = layouts[s];
            const bool is_input = steps[s].input == tensor, is_residual = steps[s].residual == tensor;
            if (!is_input && !is_residual) {
                continue;
            }
            uint32_t all = 0;
            std::fill(sent.begin(), sent.end(), 0);
            const auto send = [&](std::pair<uint32_t, uint32_t> rows, uint32_t tiles) {
                for (uint32_t row = rows.first; row < rows.second; ++row) {
                    sent[2 * row / face_rows] += tiles;
                    all += tiles;
                }
            };
            for (const auto& core : l.cores) {
                if (is_input) {
                    send(input_rows(steps[s], l, core), l.ct);
                }
                if (is_residual) {
                    send({core.first / 2, tt::div_up(core.end, 2)}, l.cols);
                }
            }
            clks += (*std::max_element(sent.begin(), sent.end()) - all / sent.size()) * SEND_CLKS;
        }
        places[tensor] = clks <= writers * WAY_CLKS ? face_rows : 0;
    }
    return places;
}

uint64_t conv2d_flat_l1_bytes(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    std::vector<Conv2dFlatLayout> layouts;
    for (const auto& step : params.steps) {
        layouts.push_back(layout_of(step, tensors.tensors[step.input]));
    }
    return region_size(params.steps, layouts).bytes;
}

uint32_t conv2d_flat_max_code(tt::tt_metal::distributed::MeshDevice* device) {
    // From the start of the kernel config buffer to that of the L1 the allocator has.
    const uint64_t buffer =
        device->allocator()->get_base_allocator_addr(HalMemType::L1) +
        tt::tt_metal::experimental::get_device_properties(*device).max_worker_node_local_mem_unreserved_size() -
        device->l1_size_per_core();
    // code_of() is an estimate, rather too high than too low, but no upper bound: if a program turns out too large
    // after all, a smaller one takes its place (launch_flat_steps).
    return buffer;
}

uint32_t conv2d_flat_code(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    std::vector<std::vector<uint32_t>> configs;
    for (const auto& step : params.steps) {
        auto config = config_of(step, layout_of(step, tensors.tensors[step.input]));
        if (std::find(configs.begin(), configs.end(), config) == configs.end()) {
            configs.push_back(std::move(config));
        }
    }
    return code_of(configs, params.steps);
}

namespace {
// Rows of faces: 16 pixels.
struct FaceRows {
    uint32_t begin = 0, end = 0;
    bool overlaps(const FaceRows& other) const { return std::max(begin, other.begin) < std::min(end, other.end); }
};
// Those of the input that a core needs.
FaceRows input_of(const Conv2dFlatStep& step, const Conv2dFlatLayout::Core& core) {
    constexpr int64_t F = tt::constants::FACE_HEIGHT;
    if (core.first == core.end) {
        return {};
    }
    if (step.kernel == 1) {
        return {core.first, core.end};
    }
    const bool upsample = step.kernel == CONV2D_FLAT_UPSAMPLE;
    const int64_t H = step.input_height, W = step.input_width, stride = step.stride;
    const int64_t OH = upsample ? H * stride : H / stride, OW = upsample ? W * step.scale_w : W / stride;
    // The first and the last output pixel.
    const int64_t p0 = core.first * F, p1 = std::min(core.end * F, OH * OW) - 1;
    int64_t begin = 0, end = 0;
    if (upsample) {  // whole rows of the image
        begin = p0 / OW / stride * W;
        end = (p1 / OW / stride + 1) * W;
    } else {
        begin = (stride * (p0 / OW) - 1) * W + stride * (p0 % OW) - 1;
        end = (stride * (p1 / OW) + 1) * W + stride * (p1 % OW) + 2;
    }
    return {
        static_cast<uint32_t>(std::max<int64_t>(begin, 0) / F),
        static_cast<uint32_t>(tt::div_up(std::min(end, H * W), F))};
}

// Which cores have to have finished a step before others can start the next one: those that write what these read.
struct NearCores {
    std::vector<bool> groups;  // channel groups of the step before that write any of it
    // For every core of such a group, by its place in it, those of every group of the next step: the first one and how
    // many.
    std::vector<std::pair<uint32_t, uint32_t>> readers;
    std::vector<uint32_t> messages;  // to every core of a group of the next step
};
// TT_CONV_FLAT_NEAR=0: a step always starts when all cores have finished the one before.
bool may_start_near() {
    const char* env = std::getenv("TT_CONV_FLAT_NEAR");
    return env == nullptr || std::string(env) != "0";
}
// None: what the step writes is read or written by the one before it, or there would be more messages than it is worth.
std::optional<NearCores> starts_near(
    const Conv2dFlatStep& before,
    const Conv2dFlatLayout& before_layout,
    const Conv2dFlatStep& step,
    const Conv2dFlatLayout& layout,
    const std::vector<uint32_t>& memory) {
    constexpr uint32_t MOST_MESSAGES = 24;
    const auto overlap = [&](uint32_t a, uint32_t a0, uint32_t a1, uint32_t b, uint32_t b0, uint32_t b1) {
        return memory[a] == memory[b] && a0 < b1 && b0 < a1;
    };
    const uint32_t out0 = step.output_channel_offset, out1 = out0 + tt::round_up(step.out_channels, 32);
    const uint32_t from0 = before.output_channel_offset, from1 = from0 + tt::round_up(before.out_channels, 32);
    const uint32_t in0 = before.input_channel_offset, res0 = before.residual_channel_offset;
    if (overlap(step.output, out0, out1, before.output, from0, from1) ||
        overlap(step.output, out0, out1, before.input, in0, in0 + before.in_channels) ||
        (before.residual.has_value() &&
         overlap(step.output, out0, out1, *before.residual, res0, res0 + before.out_channels))) {
        return std::nullopt;
    }
    NearCores near;
    bool reads_input = false, reads_residual = false;
    for (uint32_t g = 0; g < before_layout.groups; ++g) {
        const uint32_t first = from0 + g * before_layout.cols * 32, end = first + before_layout.cols * 32;
        const uint32_t in = step.input_channel_offset, res = step.residual_channel_offset;
        const bool input = overlap(before.output, first, end, step.input, in, in + step.in_channels);
        const bool residual = step.residual.has_value() &&
                              overlap(before.output, first, end, *step.residual, res, res + step.out_channels);
        near.groups.push_back(input || residual);
        reads_input |= input;
        reads_residual |= residual;
    }
    near.messages.resize(layout.group_cores);
    const uint32_t groups = std::count(near.groups.begin(), near.groups.end(), true);
    for (uint32_t w = 0; w < before_layout.group_cores; ++w) {
        const FaceRows written{before_layout.cores[w].first, before_layout.cores[w].end};
        uint32_t first = 0, end = 0;
        for (uint32_t c = 0; c < layout.group_cores; ++c) {
            const auto& core = layout.cores[c];
            if ((reads_input && written.overlaps(input_of(step, core))) ||
                (reads_residual && written.overlaps({core.first, core.end}))) {
                first = end == 0 ? c : first;
                end = c + 1;
            }
        }
        if ((end - first) * layout.groups > MOST_MESSAGES) {
            return std::nullopt;
        }
        near.readers.emplace_back(first, end - first);
        for (uint32_t c = first; c < end; ++c) {
            near.messages[c] += groups;
        }
    }
    return near;
}
}  // namespace

ProgramDescriptor Conv2dFlatProgramFactory::create_descriptor(
    const Conv2dFlatParams& args, const Conv2dFlatInputs& tensor_args, Tensor& /*output*/) {
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    const auto& tensors = tensor_args.tensors;
    auto* device = tensors[0].device();
    const CoreCoord grid = device->compute_with_storage_grid_size();

    std::vector<Conv2dFlatLayout> layouts;
    std::vector<std::vector<uint32_t>> configs;
    std::vector<uint32_t> config_index;
    // The steps as the kernels count them.
    struct KernelStep {
        size_t begin, end;  // args.steps[begin, end), side by side
        FlatStart start;
    };
    std::vector<KernelStep> kernel_steps;
    uint32_t grid_rows = 0;
    for (const auto& step : args.steps) {
        if (!step.beside_previous) {
            // Behind steps that not all cores had a part in, or had to wait for each other for.
            const bool cores_are_apart = !kernel_steps.empty() && kernel_steps.back().start == FlatStart::OWN;
            kernel_steps.push_back(
                {layouts.size(),
                 layouts.size(),
                 step.after_own_cores ? FlatStart::OWN
                 : cores_are_apart    ? FlatStart::ALL_THEN_WEIGHTS
                                      : FlatStart::ALL});
        }
        ++kernel_steps.back().end;
        const auto& l = layouts.emplace_back(layout_of(step, tensors[step.input]));
        grid_rows = std::max<uint32_t>(
            grid_rows,
            step.grid_rows != 0 ? step.first_grid_row + step.grid_rows
                                : l.group_grid_rows * tt::div_up(l.groups, l.groups_in_row));
        auto config = config_of(step, l);
        const auto it = std::find(configs.begin(), configs.end(), config);
        config_index.push_back(it - configs.begin());
        if (it == configs.end()) {
            configs.push_back(std::move(config));
        }
    }
    const auto region = region_size(args.steps, layouts);
    const uint32_t num_cores = grid.x * grid_rows;
    const CoreRange every_core({0, 0}, {grid.x - 1, grid_rows - 1});
    const CoreRangeSet all_cores(every_core);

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
    // SEM_WEIGHTS and the others of kernels/flat_conv_common.hpp.
    for (uint32_t id = 0; id < NUM_FLAT_SEMAPHORES; ++id) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all_cores, .initial_value = 0});
    }

    // FlatTensor in kernels/flat_conv_args.hpp.  noc: that of a data-movement kernel.  In its table are the coordinates
    // of all cores, before anything else, and the FlatPlaces (kernels/flat_conv_common.hpp).
    const auto flat_tensor = [&](uint32_t tensor, KernelDescriptor& kernel, std::optional<NOC> noc) -> uint32_t {
        const auto& t = tensors[tensor];
        const uint32_t word = 2 * (t.padded_shape()[-1] / TW) + (t.memory_config().is_l1() ? 1 : 0);
        TT_FATAL(word >> 16 == 0, "conv2d_flat: a tensor with {} channels", t.padded_shape()[-1]);
        const uint32_t face_rows = args.face_rows_per_core.empty() ? 0 : args.face_rows_per_core[tensor];
        if (face_rows == 0 || !noc.has_value()) {
            return word;
        }
        auto& table = kernel.common_runtime_args;
        const size_t places = tt::div_up(grid.x * grid.y, 2);
        if (table.empty()) {
            table.resize(places);
            for (uint32_t i = 0; i < grid.x * grid.y; ++i) {
                const auto core = device->worker_core_from_logical_core({i % grid.x, i / grid.x});
                table[i / 2] |= device->get_noc_unicast_encoding(*noc, core) << i % 2 * 16;
            }
        }
        size_t at = places;
        while (at < table.size() && table[at + 1] != face_rows) {
            at += 2;
        }
        if (at == table.size()) {
            table.push_back(tt::div_up(uint32_t{1} << 31, face_rows));
            table.push_back(face_rows);
        }
        return word | at << 16;
    };
    // For every RISC with code of its own in the kernel, one after the other: the parts and the configurations.
    const auto set_up_configs = [&](KernelDescriptor& kernel,
                                    std::initializer_list<FlatRisc> riscs,
                                    std::optional<NOC> noc = std::nullopt) {
        constexpr size_t MOST_RISCS = 3, FIRST_PARTS = 5;
        auto& args_ct = kernel.compile_time_args;
        args_ct = {
            static_cast<uint32_t>(kernel_steps.size()),
            num_cores,
            region.weight_area_tiles,
            region.zero_tiles,
            static_cast<uint32_t>(args.steps.size())};
        args_ct.resize(FIRST_PARTS + MOST_RISCS);  // where the parts for each of them are
        for (const FlatRisc* risc = riscs.begin(); risc != riscs.end(); ++risc) {
            const SharedConfigs shared(configs, *risc);
            args_ct[FIRST_PARTS + (risc - riscs.begin())] = args_ct.size();
            std::vector<std::array<uint32_t, 3>> flat_tensors;
            for (const auto& step : args.steps) {
                flat_tensors.push_back(
                    {flat_tensor(step.input, kernel, noc),
                     step.residual ? flat_tensor(*step.residual, kernel, noc) : 0,
                     flat_tensor(step.output, kernel, noc)});
            }
            const uint32_t table = 2 * kernel.common_runtime_args.size();
            for (uint32_t k = 0; k < kernel_steps.size(); ++k) {
                for (size_t s = kernel_steps[k].begin; s < kernel_steps[k].end; ++s) {  // Part in flat_conv_args.hpp
                    args_ct.insert(
                        args_ct.end(),
                        {k,
                         shared.index[config_index[s]],
                         flat_tensors[s][0],
                         flat_tensors[s][1],
                         flat_tensors[s][2],
                         table + shared.table_offset[config_index[s]],
                         static_cast<uint32_t>(kernel_steps[k].start)});
                }
            }
            args_ct.insert(args_ct.end(), shared.compile_time_args.begin(), shared.compile_time_args.end());
            kernel.common_runtime_args.insert(
                kernel.common_runtime_args.end(), shared.table.begin(), shared.table.end());
        }
    };

    const std::string dir = "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/";
    const NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());
    const NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    KernelDescriptor reader, writer, compute;
    reader.kernel_source = dir + "flat_conv_reader.cpp";
    reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = reader_noc};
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
            if (step.activation->op_type == ttnn::operations::unary::UnaryOpType::SILU && own_silu()) {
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
    set_up_configs(reader, {FlatRisc::DATA_MOVEMENT}, reader_noc);
    set_up_configs(writer, {FlatRisc::DATA_MOVEMENT}, writer_noc);
    set_up_configs(compute, {FlatRisc::UNPACK, FlatRisc::MATH, FlatRisc::PACK});
    for (auto* kernel : {&reader, &writer, &compute}) {
        kernel->core_ranges = all_cores;
    }

    // Multicast rectangle in the direction the NoC runs.
    const auto rectangle = [&](NOC noc, const CoreRange& cores) {
        auto start = device->worker_core_from_logical_core(cores.start_coord);
        auto end = device->worker_core_from_logical_core(cores.end_coord);
        if (noc == NOC::NOC_1) {
            std::swap(start, end);
        }
        return std::array<uint32_t, 4>{
            static_cast<uint32_t>(start.x),
            static_cast<uint32_t>(start.y),
            static_cast<uint32_t>(end.x),
            static_cast<uint32_t>(end.y)};
    };
    const auto cores_of = [&](const Conv2dFlatStep& step) {
        if (step.grid_rows == 0) {
            return every_core;
        }
        const CoreCoord first(step.first_grid_col, step.first_grid_row);
        return CoreRange(first, {first.x + step.grid_cols - 1, first.y + step.grid_rows - 1});
    };
    constexpr size_t NO_STEP = std::numeric_limits<size_t>::max();
    // Which of the args.steps side by side a core has.  Those outside all their rectangles have none; if all cores wait
    // for each other before the step, they do that as cores that the last one has no use for.
    const auto step_of = [&](const KernelStep& k, const CoreCoord& core) {
        for (size_t s = k.begin; s < k.end; ++s) {
            if (cores_of(args.steps[s]).contains(core)) {
                return s;
            }
        }
        return k.start == FlatStart::OWN ? NO_STEP : k.end - 1;
    };
    // The cores that wait for each other before a kernel step.
    const auto barrier_of = [&](const KernelStep& k, size_t s) {
        return k.start == FlatStart::OWN ? cores_of(args.steps[s]) : every_core;
    };
    // The multicasts of the weights: from one core of a channel group to its others (Writer::send_weights() in
    // kernels/flat_conv_writer.cpp).
    const auto group_cores = [&](size_t s, uint32_t group) {
        const auto& l = layouts[s];
        const CoreCoord first(
            cores_of(args.steps[s]).start_coord.x + group % l.groups_in_row * l.group_grid_cols,
            cores_of(args.steps[s]).start_coord.y + group / l.groups_in_row * l.group_grid_rows);
        return CoreRange(first, {first.x + l.group_grid_cols - 1, first.y + l.group_grid_rows - 1});
    };
    const auto sender_of = [&](const CoreRange& group) {
        return writer_noc == NOC::NOC_1 ? group.end_coord : group.start_coord;
    };
    const auto multicasts_of = [&](const KernelStep& k) {
        std::vector<CoreRange> result;
        for (size_t s = k.begin; s < k.end; ++s) {
            for (uint32_t g = 0; args.steps[s].kernel != CONV2D_FLAT_UPSAMPLE && g < layouts[s].groups; ++g) {
                if (layouts[s].group_cores > 1) {
                    result.push_back(group_cores(s, g));
                }
            }
        }
        return result;
    };
    // Those of a step may not meet those of the step before it.  Where the latter are not over when that step starts,
    // their senders tell those of the former: for every kernel step, the cores that each core tells, and how many tell
    // a core.
    const auto is_late = [&](size_t k) { return k == 0 || kernel_steps[k].start == FlatStart::ALL_THEN_WEIGHTS; };
    std::vector<std::map<CoreCoord, std::vector<CoreCoord>>> tells(kernel_steps.size());
    std::vector<std::map<CoreCoord, uint32_t>> told_by(kernel_steps.size());
    for (size_t k = 0; k + 1 < kernel_steps.size(); ++k) {
        if (!is_late(k) || is_late(k + 1)) {
            continue;
        }
        const auto next = multicasts_of(kernel_steps[k + 1]);
        for (const auto& group : multicasts_of(kernel_steps[k])) {
            for (const auto& next_group : next) {
                if (group.intersects(next_group) && sender_of(group) != sender_of(next_group)) {
                    tells[k][sender_of(group)].push_back(sender_of(next_group));
                    ++told_by[k + 1][sender_of(next_group)];
                }
            }
        }
    }
    // Whether a core sends the weights of the part of a kernel step that it has.
    const auto sends_weights_of = [&](size_t k, const CoreCoord& core) {
        const size_t s = step_of(kernel_steps[k], core);
        if (s == NO_STEP || args.steps[s].kernel == CONV2D_FLAT_UPSAMPLE) {
            return false;
        }
        const CoreRange part = cores_of(args.steps[s]);
        const auto* const c = part.contains(core)
                                  ? layouts[s].core_at(core.x - part.start_coord.x, core.y - part.start_coord.y)
                                  : nullptr;
        return c != nullptr && core == sender_of(group_cores(s, c->group));
    };
    // An upsample step: while it sends the next step's weights, the writer cannot copy pixels.
    const auto leaves_pixels_to_reader = [&](size_t k, const CoreCoord& core, const Conv2dFlatLayout::Core& c) {
        if (k + 1 == kernel_steps.size() || is_late(k + 1) || !sends_weights_of(k + 1, core)) {
            return false;
        }
        // Clocks to copy a pixel; to request a tile of the weights and to send it; until all cores have it.
        constexpr uint32_t PIXEL = 18, REQUEST = 25, SEND = 32, ARRIVE = 700;
        const auto& next = layouts[step_of(kernel_steps[k + 1], core)];
        const uint32_t tiles = next.cb_weights_tiles + next.cb_bias_tiles;
        const uint32_t half = c.tile_rows() * tt::constants::FACE_HEIGHT * PIXEL;
        return tiles * REQUEST + 2 * half < half + tiles * SEND + ARRIVE;
    };
    // The steps that a core may start as soon as those have finished the one before that it depends on; the others may
    // still be busy with that one (wait_for_step() in kernels/flat_conv_common.hpp).
    std::vector<std::optional<NearCores>> near(kernel_steps.size());
    const auto noc_coord = [&](const CoreCoord& core) { return device->worker_core_from_logical_core(core); };
    const auto has_all_cores = [&](const KernelStep& k) {
        return k.end - k.begin == 1 && k.start != FlatStart::OWN && cores_of(args.steps[k.begin]) == every_core;
    };
    bool any_near = may_start_near() && !args.memory.empty();
    // The writer goes from core to core by itself.
    for (uint32_t x = 0; x < grid.x; ++x) {
        any_near = any_near && noc_coord({x, 0}).x == noc_coord({0, 0}).x + x + (x >= COLUMNS_BEFORE_GAP ? GAP : 0);
    }
    for (uint32_t y = 0; y < grid_rows; ++y) {
        any_near = any_near && noc_coord({0, y}).y == noc_coord({0, 0}).y + y;
    }
    // Weights are read during the step before: not if one of the steps writes them.
    for (const auto& step : args.steps) {
        for (const auto& other : args.steps) {
            const auto writes = [&](uint32_t tensor) { return args.memory[other.output] == args.memory[tensor]; };
            any_near = any_near && (step.kernel == CONV2D_FLAT_UPSAMPLE || !writes(step.weights)) &&
                       (!step.bias.has_value() || !writes(*step.bias));
        }
    }
    for (size_t k = 1; any_near && k < kernel_steps.size(); ++k) {
        if (kernel_steps[k].start == FlatStart::ALL && has_all_cores(kernel_steps[k]) &&
            has_all_cores(kernel_steps[k - 1])) {
            const size_t s = kernel_steps[k].begin, before = kernel_steps[k - 1].begin;
            near[k] = starts_near(args.steps[before], layouts[before], args.steps[s], layouts[s], args.memory);
        }
    }
    // The semaphore of the messages to the first core of the barrier before a step.
    const auto finished_semaphore = [&](size_t k) {
        const uint32_t of_all = k % 2 == 0 ? SEM_FINISHED : SEM_FINISHED_ODD;
        return kernel_steps[k].start == FlatStart::OWN ? SEM_PART_FINISHED : of_all;
    };
    const auto entry = [](const auto& map, const CoreCoord& core) {
        const auto it = map.find(core);
        return it == map.end() ? std::decay_t<decltype(it->second)>{} : it->second;
    };

    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord coord(i % grid.x, i / grid.x);
        // FlatStepArg for every step (kernels/flat_conv_args.hpp).
        std::vector<std::variant<uint32_t, Buffer*>> reader_rt, rt;
        std::vector<uint32_t> compute_rt;
        // That this core has counted before a barrier, by semaphore, and from the cores near it before even and odd
        // steps (SEM_NEAR).
        std::array<uint32_t, NUM_FLAT_SEMAPHORES> messages{};
        std::array<uint32_t, 2> near_messages{};
        // And of senders of weights; and, behind the words of the steps, those that it tells.
        uint32_t told = 0;
        std::vector<uint32_t> next_senders;
        for (size_t k = 0; k < kernel_steps.size(); ++k) {
            const size_t begin = kernel_steps[k].begin, s = step_of(kernel_steps[k], coord);
            if (s == NO_STEP) {
                const auto add_none = [&](auto& of_kernel, size_t words) {
                    of_kernel.resize(of_kernel.size() + words, uint32_t{0});
                    of_kernel[of_kernel.size() - words + FLAT_ARG_PART] = FLAT_NO_PART;
                };
                add_none(compute_rt, FLAT_COMPUTE_STEP_ARGS);
                add_none(reader_rt, FLAT_READER_STEP_ARGS);
                add_none(rt, FLAT_WRITER_STEP_ARGS);
                continue;
            }
            const auto& step = args.steps[s];
            const auto& l = layouts[s];
            const CoreRange part = cores_of(step);
            const auto* const core =
                part.contains(coord) ? l.core_at(coord.x - part.start_coord.x, coord.y - part.start_coord.y) : nullptr;
            // Cores the step has no use for only take part in the barrier.
            const auto c = core != nullptr ? *core : Conv2dFlatLayout::Core{};
            const CoreRange group = group_cores(s, c.group);
            const bool sends_weights = sends_weights_of(k, coord);
            const std::array<uint32_t, FLAT_COMPUTE_STEP_ARGS + 1> work = {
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
                reader_rows(step, l, c, sends_weights && is_late(k))};
            // All kernels need the first ones.
            compute_rt.insert(compute_rt.end(), work.begin(), work.end() - 1);
            for (auto* const args_of : {&reader_rt, &rt}) {
                args_of->insert(args_of->end(), work.begin(), work.end());
                args_of->emplace_back(tensors[step.input].buffer());
                args_of->emplace_back(step.input_channel_offset / TW);
                args_of->emplace_back(tensors[step.residual.value_or(step.input)].buffer());
                if (step.kernel == CONV2D_FLAT_UPSAMPLE) {
                    args_of->emplace_back(c.tile_rows() * (leaves_pixels_to_reader(k, coord, c) ? 2 : 1));
                } else {
                    args_of->emplace_back(step.residual_channel_offset / 16);
                }
            }
            if (near[k].has_value()) {
                near_messages[k % 2] += core != nullptr ? near[k]->messages[c.index] : 0;
            }
            for (auto* const args_of : {&reader_rt, &rt}) {
                args_of->emplace_back(near[k].has_value() ? 1 + 2 * near_messages[k % 2] : 0);
            }
            // The first core of the barrier before the step lets the others go.
            const CoreRange barrier = barrier_of(kernel_steps[k], s);
            if (k > 0 && coord == barrier.start_coord) {
                const uint32_t semaphore = finished_semaphore(k);
                messages[semaphore] += barrier.size();
                const auto others = rectangle(reader_noc, barrier);
                reader_rt.emplace_back(
                    static_cast<uint32_t>(barrier.size() - 1) | semaphore << 8 | messages[semaphore] << 12);
                reader_rt.emplace_back(others[0] | others[1] << 8 | others[2] << 16 | others[3] << 24);
            } else {
                reader_rt.insert(reader_rt.end(), 2, uint32_t{0});
            }
            // WeightUnits in kernels/flat_conv_common.hpp.
            const uint32_t weights =
                !sends_weights ? 0 : l.cb_weights_tiles / l.cols | l.cols << 16 | uint32_t{step.bias.has_value()} << 31;
            reader_rt.emplace_back(weights);
            reader_rt.emplace_back(l.groups * l.cols);
            reader_rt.emplace_back(tensors[step.weights].buffer());
            reader_rt.emplace_back(tensors[step.bias.value_or(step.weights)].buffer());
            // Which is told by the core in the last step before that it has a part in.
            uint32_t finished = 0;
            for (size_t next = k + 1; next < kernel_steps.size() && finished == 0; ++next) {
                if (const size_t s = step_of(kernel_steps[next], coord); s != NO_STEP) {
                    const auto first =
                        device->worker_core_from_logical_core(barrier_of(kernel_steps[next], s).start_coord);
                    finished = static_cast<uint32_t>(first.x) | static_cast<uint32_t>(first.y) << 8 |
                               finished_semaphore(next) << 16 | 1u << 24;
                }
            }
            rt.emplace_back(finished);
            rt.emplace_back(tensors[step.output].buffer());
            rt.emplace_back(step.output_channel_offset / TW);
            told += entry(told_by[k], coord);
            const auto to = rectangle(writer_noc, group);
            const bool gets_weights = core != nullptr && step.kernel != CONV2D_FLAT_UPSAMPLE;
            rt.emplace_back(gets_weights ? (l.group_cores - 1) | uint32_t{sends_weights} << 8 | told << 9 : 0u);
            rt.emplace_back(to[0] | to[1] << 8 | to[2] << 16 | to[3] << 24);
            rt.emplace_back(weights);
            const auto next = entry(tells[k], coord);
            const uint32_t first_next = kernel_steps.size() * FLAT_WRITER_STEP_ARGS + next_senders.size();
            rt.emplace_back(next.empty() ? 0u : static_cast<uint32_t>(next.size()) | first_next << 8);
            // ARG_NEAR_CORES and ARG_NEAR_GRID.
            std::array<uint32_t, 2> readers{};
            if (k + 1 < kernel_steps.size() && near[k + 1].has_value() && core != nullptr &&
                near[k + 1]->groups[c.group] && near[k + 1]->readers[c.index].second > 0) {
                const auto& of = layouts[kernel_steps[k + 1].begin];
                const auto [first, count] = near[k + 1]->readers[c.index];
                const auto origin = noc_coord({0, 0});
                readers = {
                    first % of.group_grid_cols | first / of.group_grid_cols << 4 | count << 8 | of.groups << 16 |
                        of.groups_in_row << 24,
                    of.group_grid_cols | of.group_grid_rows << 8 | static_cast<uint32_t>(origin.x) << 16 |
                        static_cast<uint32_t>(origin.y) << 24};
            }
            rt.insert(rt.end(), readers.begin(), readers.end());
            for (const auto& sender : next) {
                const auto to_tell = device->worker_core_from_logical_core(sender);
                next_senders.push_back(static_cast<uint32_t>(to_tell.x) | static_cast<uint32_t>(to_tell.y) << 8);
            }
            TT_FATAL(
                compute_rt.size() == (k + 1) * FLAT_COMPUTE_STEP_ARGS &&
                    reader_rt.size() == (k + 1) * FLAT_READER_STEP_ARGS && rt.size() == (k + 1) * FLAT_WRITER_STEP_ARGS,
                "conv2d_flat: arguments of step {}",
                k);
        }
        reader.emplace_runtime_args(coord, reader_rt);
        rt.insert(rt.end(), next_senders.begin(), next_senders.end());
        writer.emplace_runtime_args(coord, rt);
        compute.runtime_args.emplace_back(coord, compute_rt);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
