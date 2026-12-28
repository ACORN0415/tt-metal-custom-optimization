// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Arguments of the three kernels of Conv2dFlatProgramFactory, and what they share to run several convs (steps) in one
// program.
//
// A step is one conv, or several ones side by side that do not depend on each other: its parts, each on some of the
// cores.  In several steps in a row a part can stay on the same cores and go on by itself, while other parts, or cores
// that have nothing left to do, are in another step (FlatStart::OWN).
//
// Compile time: a header, then the configuration index of every part, then the configurations: parts that differ
// only in runtime arguments (addresses, channel offsets, the core's share of the work) share one, and its code.  So do
// parts of the same kind with other sizes: what they do not have in common is not a constant for them but comes from a
// table (Word).  What is of the same kind differs between the threads of the compute kernel and the data-movement
// kernels (SharedConfigs in conv2d_flat_program_factory.cpp). Runtime: STEP_RT_ARGS words per step, about the core's
// part of it; and behind those of all steps, for the writer, the cores of ARG_NEXT_SENDERS.  Common: the table.
//
// All steps use the same circular buffer ids over one L1 region; at the start of a step every RISC points its own
// view of them at the places the step's configuration gives.  That is safe because no RISC of any core that this one
// has to do with still uses the previous step's data then: see wait_for_step() in flat_conv_common.hpp.
#pragma once

#include <cstdint>
#include <utility>

constexpr uint32_t NUM_STEPS = get_compile_time_arg_val(0);
constexpr uint32_t NUM_CORES = get_compile_time_arg_val(1);          // of the program
constexpr uint32_t WEIGHT_AREA_TILES = get_compile_time_arg_val(2);  // the most weights and bias of a step
constexpr uint32_t ZERO_TILES = get_compile_time_arg_val(3);         // zeros at the end of the region
constexpr uint32_t NUM_PARTS = get_compile_time_arg_val(4);          // of all steps
// Where the parts are, and behind them their configurations: each thread of the compute kernel has its own.
#ifdef COMPILE_FOR_TRISC
constexpr uint32_t PART_CT_BASE = get_compile_time_arg_val(5 + COMPILE_FOR_TRISC);
#else
constexpr uint32_t PART_CT_BASE = get_compile_time_arg_val(5);
#endif
constexpr uint32_t PART_CT_ARGS = 7;  // see Part
constexpr uint32_t CONFIG_CT_BASE = PART_CT_BASE + NUM_PARTS * PART_CT_ARGS;
constexpr uint32_t FLAT_UPSAMPLE = 2;  // the KERNEL of an upsample step
// Weights and bias of a step arrive while the step before it still runs: consecutive steps keep them in two areas in
// turn, at the start of the region.
constexpr uint32_t NUM_WEIGHT_AREAS = NUM_STEPS > 1 ? 2 : 1;

// Circular buffers, also the order in which a step lays them out.  Each has the same producer and the same consumer
// RISC in every step: they keep their tile counts to themselves.
enum FlatCb : uint32_t {
    CB_SRC,           // input tiles, on their way to the untilizer (3x3) or the activation matrix itself (1x1)
    CB_F,             // the flat image, and copies of it
    CB_READY_READER,  // tokens without data: F and its copies are ready
    CB_READY_WRITER,
    CB_ACT,  // 3x3: activation matrix.  FLAT_UPSAMPLE: the output image, untilized; no counters, only its place
    CB_WEIGHTS,
    CB_BIAS,
    CB_RESIDUAL,
    CB_OUT,
    NUM_FLAT_CBS
};

// Of the part that the kernel is busy with: the words of its configuration that it does not share.
static const uint16_t* part_words;

// A word of a configuration, in units of SCALE, that is not the same for all parts with this code: the SLOT-th such
// one.
template <uint32_t SLOT, uint32_t SCALE>
struct Word {
    FORCE_INLINE operator uint32_t() const { return part_words[SLOT] * SCALE; }
};
// Something that follows from such words: worked out where it is used, by the compiler if it can be.
template <typename F>
struct Derived {
    F f;
    FORCE_INLINE constexpr operator uint32_t() const { return f(); }
};
template <typename F>
Derived(F) -> Derived<F>;

// Must match config_of() in conv2d_flat_program_factory.cpp.
template <uint32_t C>
struct Config {
    static constexpr uint32_t WORDS = 17 + NUM_FLAT_CBS + 4, BASE = CONFIG_CT_BASE + C * (1 + WORDS);
    // Bit i: the parts that share this configuration have different words i.
    static constexpr uint32_t IN_TABLE = get_compile_time_arg_val(BASE);
    // A word that decides what code there is.
    template <uint32_t I>
    static constexpr uint32_t arg = get_compile_time_arg_val(BASE + 1 + I);
    // One that is a number to it.
    template <uint32_t I, uint32_t SCALE = 1>
    static constexpr auto number() {
        if constexpr ((IN_TABLE >> I & 1) != 0) {
            return Word<__builtin_popcount(IN_TABLE & ((1u << I) - 1)), SCALE>{};
        } else {
            return arg<I> * SCALE;
        }
    }

    // 1 or 3; FLAT_UPSAMPLE: no conv, but a nearest upsample.  The pack thread is told 3 for 1x1 convs, too.
    static constexpr uint32_t KERNEL = arg<0>;
    static constexpr uint32_t STRIDE = arg<1>;  // FLAT_UPSAMPLE: rows written per row read
    static constexpr auto Ct = number<2>();     // activation stick width in tiles
    static constexpr auto H = number<3>();
    static constexpr auto W = number<4>();
    static constexpr auto F_BYTES = number<5, 64>();  // stride 2: bytes of F, in front of the images
    static constexpr auto FACE_ROWS =
        number<5>();  // instead, stride 2 and IN_PLANES: most output rows of faces of a core
    static constexpr auto PLANE_BYTES = number<6, 64>();  // of a plane that is multiplied, or of an image
    // The channel window starts / ends in the middle of a tile: the other half belongs to someone else, read zeros.
    static constexpr bool SKIP_FIRST_HALF = (arg<7> & 1) != 0;
    static constexpr bool SKIP_LAST_HALF = (arg<7> & 2) != 0;
    static constexpr auto OUT_HALVES = number<8>();  // output channels / 16, rounded up
    static constexpr auto KT = number<9>();          // output (and weight) width in tiles
    static constexpr auto KC = number<10>();         // output tile columns per core
    static constexpr auto SUBBLOCK_W = number<11>();
    static constexpr auto SUBBLOCK_H = number<12>();
    static constexpr auto CHUNK_ROWS = number<13>();  // tile rows tilized before they are multiplied
    static constexpr bool HAS_BIAS = (arg<14> & 1) != 0;
    static constexpr bool HAS_ACTIVATION = (arg<14> & 2) != 0;
    // Whether CB_SRC / CB_OUT has room for all input / output tiles of a core.
    static constexpr bool HOLDS_INPUT = (arg<14> & 4) != 0;
    static constexpr bool HOLDS_OUTPUT = (arg<14> & 8) != 0;
    // F consists of planes of 16 channels.  Stride 1: they are multiplied as they are (flat_conv_planes.hpp), and there
    // are 16 pixels of zeros behind them.  Stride 2: the planes in CB_ACT are, which are made from F
    // (flat_conv_split.hpp).  Otherwise a single plane has all channels, and the activation matrix is tilized from it
    // and copies of it.
    static constexpr bool IN_PLANES = (arg<14> & 16) != 0;
    // The output of some cores begins or ends with half a row of tiles: FlatGeometry::from_lower_half().
    static constexpr bool HALF_ROWS = (arg<14> & 32) != 0;
    // Of the last output tile there may be only the first half.
    static constexpr bool ODD_HALVES = (arg<14> & 64) != 0;
    // The activation matrix is so wide that the unpacker's counters do not reach its next row (flat_conv_planes.hpp).
    static constexpr bool WIDE = (arg<14> & 128) != 0;
    static constexpr uint32_t SCALE_W = arg<15>;  // FLAT_UPSAMPLE: pixels written per pixel read
    // A residual that the math thread adds, from CB_RESIDUAL.
    static constexpr bool MATH_ADDS_RESIDUAL = arg<16> == 1;
    // One that the reader puts into CB_OUT, where the packer adds the output to it.  CB_RESIDUAL carries a token per
    // chunk.  Parts with one and parts without any share their code: only some of those with this may have it.
    static constexpr bool RESIDUAL_IN_OUTPUT = arg<16> == 2 || (IN_TABLE >> 16 & 1) != 0;
    static constexpr Derived HAS_RESIDUAL{[]() constexpr { return number<16>() != 0; }};
    template <uint32_t CB>
    static constexpr auto CB_TILES = number<17 + CB>();
    // Place of a circular buffer, in tiles from the end of the weight areas, where weights and bias are.  CB_SRC comes
    // first.
    template <uint32_t CB>
    static constexpr auto cb_start() {
        static_assert(CB == CB_SRC || CB == CB_F || CB == CB_ACT || CB == CB_RESIDUAL || CB == CB_OUT);
        if constexpr (CB == CB_SRC) {
            return uint32_t{0};
        } else {
            return number<17 + NUM_FLAT_CBS + (CB == CB_F ? 0 : CB == CB_ACT ? 1 : CB == CB_RESIDUAL ? 2 : 3)>();
        }
    }

    static constexpr Derived WEIGHT_ROWS{[]() constexpr { return KERNEL * KERNEL * Ct; }};
    static constexpr Derived SB{[]() constexpr { return Ct * 64; }};  // stick bytes
    static constexpr Derived PLANES{[]() constexpr { return IN_PLANES ? 2 * Ct : uint32_t{1}; }};
    static constexpr Derived IMG_BYTES{[]() constexpr { return PLANES * PLANE_BYTES; }};  // of one image, all planes
    static constexpr Derived PIXEL_BYTES{[]() constexpr { return IN_PLANES ? uint32_t{32} : Ct * 64; }};
    // Of a conv.
    static constexpr Derived OUT_PIXELS{
        []() constexpr { return ((H + STRIDE - 1) / STRIDE) * ((W + STRIDE - 1) / STRIDE); }};
};

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t MOST_SUBBLOCK_TILES = 8;  // that fit in half of DST
// Words of a step.
enum FlatStepArg : uint32_t {
    ARG_F0,  // first pixel of F (stride 1: may be negative, for zero rows above the image)
    ARG_V0,  // input tile rows [v0, v0 + nv) are read; IN_PLANES: rows of faces, 16 pixels
    ARG_NV,
    ARG_FIRST,  // output rows of faces [first, end)
    ARG_END,
    ARG_I0,  // stride 2: the images hold output rows [i0, i0 + in)
    ARG_IN,
    ARG_K0,         // first output tile column of this core
    ARG_PART,       // which part of the step the core has: 0 is the first one, NO_PART none
    ARG_SUBBLOCKS,  // rows of the first subblock, with HOLDS_OUTPUT; + 256: they are the last ones of the core
    COMPUTE_STEP_RT_ARGS,
    // Of the nv rows, how many the reader reads; the writer reads the rest.  Stride 2 and IN_PLANES: how many pixels,
    // of PairSpan.
    ARG_READER_ROWS = COMPUTE_STEP_RT_ARGS,
    ARG_IN_ADDR,
    ARG_IN_C0,  // first input tile column read
    ARG_RES_ADDR,
    ARG_RES_HALF0,  // first residual channel / 16
    // Upsample: of the core's rows of faces of the output, how many the reader makes; the writer makes the rest.
    ARG_READER_FACES = ARG_RES_HALF0,
    // 0: the step starts when all cores of its barrier have finished the one before.  Else already when those have that
    // wrote something this core reads: 1 + 2 * how many messages there have been from them then (SEM_NEAR).
    ARG_NEAR,
    DATA_MOVEMENT_STEP_RT_ARGS,
    // The reader: the barrier before the step, if this core lets the others go, else 0 (go_others(), go_semaphore() and
    // go_messages() in flat_conv_common.hpp).
    ARG_GO = DATA_MOVEMENT_STEP_RT_ARGS,
    ARG_GO_CORES,            // their multicast rectangle: x0, y0, x1, y1, a byte each
    ARG_WEIGHTS_TO_REQUEST,  // WeightUnits, 0: the core sends none
    ARG_WEIGHTS_PITCH,       // width of the tensor in tiles
    ARG_WEIGHTS_ADDR,
    ARG_BIAS_ADDR,
    READER_STEP_RT_ARGS,
    // The writer: who has to know that the core has finished the step, 0: nobody.
    ARG_FINISHED = DATA_MOVEMENT_STEP_RT_ARGS,
    ARG_OUT_ADDR,
    ARG_OUT_C0,  // first output tile column written
    // Its channel group: the number of other cores, + 256 if this one sends them the weights, + 512 * how many
    // multicasts have to be over before (SEM_SENT), 0 if it gets none; and the group's multicast rectangle: x0, y0, x1,
    // y1, a byte each.
    ARG_GROUP,
    ARG_GROUP_CORES,
    ARG_WEIGHTS_TO_SEND,  // as ARG_WEIGHTS_TO_REQUEST
    // Whom to tell when its multicast is over: how many, + 256 * the index of the first one among the runtime arguments
    // (x + 256 * y each).
    ARG_NEXT_SENDERS,
    // The cores that read what this one writes in the step, if the next step is ARG_NEAR, 0: none.  In every channel
    // group of that step the same ones, row by row: x + 16 * y of the first one within the group, + 256 * how many,
    // + 2^16 * the number of groups, + 2^24 * how many of them are next to each other.
    ARG_NEAR_CORES,
    ARG_NEAR_GRID,  // columns and rows of a group, and the first core of the grid, x and y; a byte each
    WRITER_STEP_RT_ARGS
};
constexpr uint32_t NO_PART = 255;
// The columns of the grid have consecutive x coordinates, but for the two that are no Tensix cores after so many of
// them.
constexpr uint32_t COLUMNS_BEFORE_GAP = 7, GAP = 2;
// A kernel gets the words up to its last one.
#if defined(COMPILE_FOR_TRISC)
constexpr uint32_t STEP_RT_ARGS = COMPUTE_STEP_RT_ARGS;
#elif defined(COMPILE_FOR_NCRISC)
constexpr uint32_t STEP_RT_ARGS = READER_STEP_RT_ARGS;
#else
constexpr uint32_t STEP_RT_ARGS = WRITER_STEP_RT_ARGS;
#endif
template <typename T = uint32_t>
FORCE_INLINE T step_arg(uint32_t step, uint32_t i) {
    return static_cast<T>(get_arg_val<uint32_t>(step * STEP_RT_ARGS + i));
}

struct FlatGeometry {
    int32_t f0;
    uint32_t v0, nv;
    uint32_t first, end;  // the core's output: rows of faces, 16 pixels.  None: both 0
    int32_t i0;
    uint32_t in;
    uint32_t t0, nt;  // the tile rows they are in
    uint32_t first_rows;
    bool last_rows_first;  // of SubblockRows

    // Only the lower half of tile row t0, the upper half of the last one: the other one belongs to another core.  In L1
    // and in DST the core's half is the upper one, and in the lower one there is nothing.  Only with Config::HALF_ROWS.
    bool from_lower_half() const { return first % 2 != 0; }
    bool to_upper_half() const { return end % 2 != 0; }
};
FORCE_INLINE FlatGeometry flat_geometry(uint32_t step) {
    const uint32_t first = step_arg(step, ARG_FIRST), end = step_arg(step, ARG_END), t0 = first / 2;
    const uint32_t subblocks = step_arg(step, ARG_SUBBLOCKS);
    return {
        step_arg<int32_t>(step, ARG_F0),
        step_arg(step, ARG_V0),
        step_arg(step, ARG_NV),
        first,
        end,
        step_arg<int32_t>(step, ARG_I0),
        step_arg(step, ARG_IN),
        t0,
        (end + 1) / 2 - t0,
        subblocks % 256,
        subblocks >= 256};
}

// Rows of tiles [row, row + rows) of a chunk of `chunk` rows of a core's output are multiplied, then packed, together:
// a row of subblocks.  In the order that the host has chosen for the core (Conv2dFlatLayout::Core in
// conv2d_flat_device_operation.hpp).  `left` rows, these included, are still to be done.
template <typename Cfg>
struct SubblockRows {
    const uint32_t chunk;
    uint32_t left, row, rows;

    FORCE_INLINE SubblockRows(const FlatGeometry& g, uint32_t chunk) :
        chunk(chunk), left(chunk), row(0), rows(at_most(chunk)) {
        if constexpr (Cfg::HOLDS_OUTPUT) {
            rows = at_most(g.first_rows);
            if (ANY_ORDER && g.last_rows_first) {
                row = chunk - rows;
            }
        }
    }
    FORCE_INLINE void next() {
        left -= rows;
        row += rows;
        if (ANY_ORDER && row == chunk) {
            row = 0;
        }
        rows = at_most(left);
    }

private:
    // Only planes are there as a whole when the first subblock is multiplied.
    static constexpr bool ANY_ORDER = Cfg::HOLDS_OUTPUT && Cfg::IN_PLANES;
    // Of n > 0 rows.  A constant if it can be one: the products are made for it.
    static FORCE_INLINE uint32_t at_most(uint32_t n) {
        const uint32_t H = Cfg::SUBBLOCK_H;
        return H == 1 || n > H ? H : n;
    }
};

// The compute kernel's view of the circular buffers for a step.  (The data-movement kernels only use their counters and
// take the addresses from FlatRegion.)  The counters carry on: at the end of a step everything that was pushed has
// been popped.  (The pack thread may be ahead of that, see Compute::wait_until_empty().)
#ifdef COMPILE_FOR_TRISC
#if COMPILE_FOR_TRISC == 1  // the math RISC has no use for them
FORCE_INLINE uint32_t cb_region_start() { return 0; }
FORCE_INLINE void init_circular_buffers() {}
template <typename Cfg>
FORCE_INLINE void set_up_circular_buffers(uint32_t, uint32_t) {}
#else
FORCE_INLINE uint32_t cb_region_start() {
    return get_local_cb_interface(0).fifo_limit - get_local_cb_interface(0).fifo_size;
}
FORCE_INLINE void set_circular_buffer(uint32_t id, uint32_t addr, uint32_t tiles) {
    constexpr uint32_t TILE = TILE_BYTES / 16;  // addresses are in 16-byte units here
    auto& cb = get_local_cb_interface(id);
    cb.fifo_size = tiles * TILE;
    cb.fifo_limit = addr + tiles * TILE;
#if COMPILE_FOR_TRISC == 0
    cb.fifo_rd_ptr = addr;
#else
    cb.fifo_num_pages = tiles;
    cb.fifo_wr_ptr = addr;
    cb.fifo_wr_tile_ptr = 0;
#endif
}
// Once per program: what does not depend on the step.  The firmware leaves all but the first CB to the kernels
// (CBDescriptorOptions::kernels_set_up_interfaces).
FORCE_INLINE void init_circular_buffers() {
    auto init = [](auto... ids) {
        ((get_local_cb_interface(ids).fifo_page_size = TILE_BYTES / 16), ...);
        ((get_local_cb_interface(ids).tiles_acked_received_init = 0), ...);
    };
#if COMPILE_FOR_TRISC == 0
    init(CB_F, CB_READY_READER, CB_READY_WRITER, CB_ACT, CB_WEIGHTS, CB_BIAS, CB_RESIDUAL);
    set_circular_buffer(CB_READY_READER, 0, 1);  // tokens: no data, any address
    set_circular_buffer(CB_READY_WRITER, 0, 1);
#else
    init(CB_F, CB_ACT, CB_OUT);
#endif
}
template <typename Cfg>
inline void set_up_circular_buffers(uint32_t region, uint32_t step) {
    constexpr uint32_t TILE = TILE_BYTES / 16;
    constexpr auto set = set_circular_buffer;
    const uint32_t others = region + NUM_WEIGHT_AREAS * WEIGHT_AREA_TILES * TILE;
    if constexpr (Cfg::KERNEL != 1) {
        set(CB_F, others + Cfg::template cb_start<CB_F>() * TILE, Cfg::template CB_TILES<CB_F>);
        set(CB_ACT, others + Cfg::template cb_start<CB_ACT>() * TILE, Cfg::template CB_TILES<CB_ACT>);
    }
#if COMPILE_FOR_TRISC == 0
    const uint32_t weights = region + step % NUM_WEIGHT_AREAS * WEIGHT_AREA_TILES * TILE;
    set(CB_SRC, others, Cfg::template CB_TILES<CB_SRC>);
    if constexpr (Cfg::KERNEL != FLAT_UPSAMPLE) {
        set(CB_WEIGHTS, weights, Cfg::template CB_TILES<CB_WEIGHTS>);
    }
    if constexpr (Cfg::HAS_BIAS) {
        set(CB_BIAS, weights + Cfg::template CB_TILES<CB_WEIGHTS> * TILE, Cfg::template CB_TILES<CB_BIAS>);
    }
    if constexpr (Cfg::MATH_ADDS_RESIDUAL || Cfg::RESIDUAL_IN_OUTPUT) {
        set(CB_RESIDUAL, others + Cfg::template cb_start<CB_RESIDUAL>() * TILE, Cfg::template CB_TILES<CB_RESIDUAL>);
    }
#else
    set(CB_OUT, others + Cfg::template cb_start<CB_OUT>() * TILE, Cfg::template CB_TILES<CB_OUT>);
#endif
}
#endif
#endif

// When the parts of a step may start (FlatStart in conv2d_flat_program_factory.cpp).
enum class FlatStart : uint32_t {
    ALL,               // when all cores have finished the step before, or those that ARG_NEAR counts
    OWN,               // when those of the part have; the other cores may be anywhere, and have no part in the step
    ALL_THEN_WEIGHTS,  // as ALL, but until then the cores were anywhere, so that no weights could be sent ahead
};

// A tensor of bf16 tiles, interleaved in DRAM or in L1, or by rows in the L1 of the cores (FlatPlace).
struct FlatTensor {
    uint32_t word;
    constexpr uint32_t width() const { return word % 0x10000 / 2; }  // in tiles
    constexpr bool in_l1() const { return word % 2 != 0; }
    constexpr uint32_t place() const { return word / 0x10000; }  // where in the table its FlatPlace is; or 0
};

// A part of a step: its configuration, and the tensors it reads and writes.  Those are no part of the configuration:
// the parts that differ in nothing else share their code.
template <uint32_t PART>
struct Part {
    static constexpr uint32_t BASE = PART_CT_BASE + PART * PART_CT_ARGS;
    using Cfg = Config<get_compile_time_arg_val(BASE + 1)>;
    static constexpr FlatTensor SRC{get_compile_time_arg_val(BASE + 2)};
    static constexpr FlatTensor RESIDUAL{get_compile_time_arg_val(BASE + 3)};
    static constexpr FlatTensor DST{get_compile_time_arg_val(BASE + 4)};
    // Where its words are in the table.
    static constexpr uint32_t WORDS = get_compile_time_arg_val(BASE + 5);
    static constexpr FlatStart START = static_cast<FlatStart>(get_compile_time_arg_val(BASE + 6));
    static FORCE_INLINE void select() {
        if constexpr (Cfg::IN_TABLE != 0) {
            part_words = reinterpret_cast<const uint16_t*>(get_common_arg_addr(0)) + WORDS;
        }
    }
};
// In which memories the tensors of the program are.  (All weights and biases are in DRAM.)
constexpr uint32_t IN_DRAM = 1, IN_L1 = 2, IN_PLACE = 4;  // or several of them
constexpr uint32_t TENSORS_IN = []<size_t... P>(std::index_sequence<P...>) {
    const auto in = [](FlatTensor t) {
        return t.width() == 0 ? 0 : t.place() != 0 ? IN_PLACE : t.in_l1() ? IN_L1 : IN_DRAM;  // 0: no residual
    };
    return ((in(Part<P>::SRC) | in(Part<P>::RESIDUAL) | in(Part<P>::DST)) | ...);
}(std::make_index_sequence<NUM_PARTS>{});
// Whether any of them has Config::HALF_ROWS: code for those does for the others, too.
constexpr bool ANY_HALF_ROWS = []<size_t... P>(std::index_sequence<P...>) {
    return (Part<P>::Cfg::HALF_ROWS || ...);
}(std::make_index_sequence<NUM_PARTS>{});
// The number of parts of the steps before STEP.
template <uint32_t STEP>
constexpr uint32_t parts_before() {
    return []<uint32_t... P>(std::integer_sequence<uint32_t, P...>) {
        return (uint32_t{get_compile_time_arg_val(PART_CT_BASE + P * PART_CT_ARGS) < STEP} + ...);
    }(std::make_integer_sequence<uint32_t, NUM_PARTS>{});
}

template <uint32_t STEP>
constexpr FlatStart start_of() {
    return Part<parts_before<STEP>()>::START;
}

// Whether its weights could not be sent during the step before.
template <uint32_t STEP>
constexpr bool weights_are_late() {
    return STEP == 0 || start_of<STEP>() == FlatStart::ALL_THEN_WEIGHTS;
}
// Whether there is such a step, and they are.
template <uint32_t STEP>
constexpr bool weights_are_ahead() {
    if constexpr (STEP < NUM_STEPS) {
        return !weights_are_late<STEP>();
    }
    return false;
}

// f<Part<p>>() for the part p of the step that this core has, if any, which is the one that Word goes by from then on.
template <uint32_t STEP, typename F>
FORCE_INLINE void with_part(F&& f) {
    constexpr uint32_t FIRST = parts_before<STEP>(), PARTS = parts_before<STEP + 1>() - FIRST;
    const auto run = [&]<typename P>() __attribute__((always_inline)) {
        P::select();
        f.template operator()<P>();
    };
    if constexpr (PARTS == 1 && Part<FIRST>::START != FlatStart::OWN) {
        run.template operator()<Part<FIRST>>();
    } else {
        const uint32_t part = step_arg(STEP, ARG_PART);
        [&]<uint32_t... P>(std::integer_sequence<uint32_t, P...>) {
            ((part == P ? run.template operator()<Part<FIRST + P>>() : void()), ...);
        }(std::make_integer_sequence<uint32_t, PARTS>{});
    }
}
// f<s>() for every step s.
template <typename F>
FORCE_INLINE void for_each_step(F&& f) {
    [&]<uint32_t... S>(std::integer_sequence<uint32_t, S...>) {
        (f.template operator()<S>(), ...);
    }(std::make_integer_sequence<uint32_t, NUM_STEPS>{});
}
