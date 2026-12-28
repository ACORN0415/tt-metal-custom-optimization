// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the two data-movement kernels of Conv2dFlatProgramFactory (3x3 conv, padding 1, stride 1 or 2; 1x1 conv,
// whose activation matrix is the input itself: nothing below applies to it).
//
// A core computes output tile rows [t0, t0 + nt), i.e. runs of 32 output pixels.  For a window column that stays
// inside the image, the 32 activation sticks of such a run are consecutive in a flat row-major image (no left /
// right border), so the compute kernel tilizes them in place, from an address offset; nothing is assembled per
// pixel.  Only the pixels at the row ends differ (the window leaves the image there), so a second copy of the image
// has those zeroed:
//   stride 1: window column 0 reads F, +1 reads F with the first pixel of every row zeroed, -1 reads F with the last
//             pixel of every row zeroed (three images: F, F+, F-).
//   stride 2: a pair of pixels (2 * SB bytes) is one stick.  Window row 0 reads the even source rows, +1 / -1 the odd
//             ones; window columns 0, +1 are the pair itself and -1 the second pixel of the pair before it, read
//             from a copy with the last pair of every row zeroed (four images: even, even-, odd, odd-).
// F is the core's own span of the input tile rows, read and untilized here: no halo exchange.
// With Config::IN_PLANES nothing is untilized, copied or tilized: F consists of planes of 16 channels, of
// which a face of an input tile is 16 consecutive pixels.  The data-movement kernels read the faces to where they
// belong, and the activations are multiplied from there (flat_conv_planes.hpp), with stride 2 after another step
// (flat_conv_split.hpp).
#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_args.hpp"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_split.hpp"

constexpr uint32_t FACE_BYTES = 512;

// Semaphores.  The last step whose weights have arrived, plus one.  Not for a group of a single core, whose own would
// not be in order with those that another core sends it for the step before or after.
constexpr uint32_t SEM_WEIGHTS = 0;
// How many of the multicasts that this core's own must not meet have been acknowledged (Writer::send_weights()).
constexpr uint32_t SEM_SENT = 1;
// The barrier before a step: of all cores, or only of those of a part, which goes on while the others are still busy
// with something else (FlatStart).  Every core tells the first one of them when it has finished the step before, and
// that one multicasts the number of the step that may start.  The first core of all may be waiting for its own part
// while other parts are through: it counts the messages of all cores and those of a part apart.
// If the step is ARG_NEAR, a core does not wait for that, but it does for the message of the step before it: no core is
// more than one step ahead of another one.  So that the messages of two steps are not taken for each other there is one
// semaphore for even steps and one for odd ones, SEM_FINISHED_ODD.
constexpr uint32_t SEM_FINISHED = 2;
constexpr uint32_t SEM_STEP = SEM_FINISHED + 1;
// Core-local: the number of steps whose share of the input the writer has read.
constexpr uint32_t SEM_INPUT = SEM_FINISHED + 2;
// Core-local: the number of steps for which the reader has cleared the pixels of F around the image.
constexpr uint32_t SEM_BORDER = SEM_FINISHED + 3;
constexpr uint32_t SEM_PART_FINISHED = SEM_FINISHED + 4;
// Core-local: what the reader has requested of the weights that this core sends, WeightUnits::requested().
constexpr uint32_t SEM_REQUESTED = SEM_FINISHED + 5;
constexpr uint32_t SEM_FINISHED_ODD = SEM_FINISHED + 6;
// Core-local: the number of steps that this core has finished.
constexpr uint32_t SEM_OWN_FINISHED = SEM_FINISHED + 7;
// Messages that a core has finished the step before an even one, and an odd one (+ 1), and that what this one reads
// from it has arrived: ARG_NEAR.
constexpr uint32_t SEM_NEAR = SEM_FINISHED + 8;
FORCE_INLINE volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

// ARG_GO: the number of cores besides this one that are to start, the semaphore that counts the messages, and how many
// there have been then.
FORCE_INLINE uint32_t go_others(uint32_t go) { return go & 0xff; }
FORCE_INLINE uint32_t go_semaphore(uint32_t go) { return go >> 8 & 0xf; }
FORCE_INLINE uint32_t go_messages(uint32_t go) { return go >> 12; }

// Hardly anything else uses the command buffers of the barrier's messages (Writer::tell_next_senders() does): once
// their registers are written, which is done before it matters and only when they change, all there is to do is to
// request to send.
template <uint32_t CMD_BUF>
FORCE_INLINE void send_again() {
    while (!noc_cmd_buf_ready(noc_index, CMD_BUF)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, CMD_BUF, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// Stores a value that the NoC is to send from L1 next.  It does not wait for a store that is still on its way there, so
// read it back.
template <typename T>
FORCE_INLINE void store_before_sending(uint32_t address, T value) {
    volatile tt_l1_ptr T* const word = reinterpret_cast<volatile tt_l1_ptr T*>(address);
    *word = value;
    do {
        invalidate_l1_cache();
    } while (*word != value);
}

#ifdef COMPILE_FOR_NCRISC
// The last step whose ARG_GO this core has seen to: it has let the others start it, or will (step_to_start).  And the
// cores that the last message went to: ARG_GO_CORES.
static uint32_t started_step, started_cores;
// An ARG_NEAR step that this core is in, but has not let the others start yet; or 0.
static uint32_t step_to_start;

// The reader of the first core lets the others go: it has nothing else to do before that, while a writer has just
// finished the step before.  Or, in an ARG_NEAR step, it has: then it looks from time to time (!wait).
__attribute__((noinline)) void start_step(uint32_t step, bool wait) {
    const uint32_t go = step_arg(step, ARG_GO);
    volatile tt_l1_ptr uint32_t* const finished = semaphore(go_semaphore(go));
    if (!wait) {
        invalidate_l1_cache();
        if (*finished < go_messages(go)) {
            return;
        }
    }
    step_to_start = 0;
    const uint32_t released = get_semaphore(SEM_STEP), others = go_others(go), cores = step_arg(step, ARG_GO_CORES);
    // This message may not set out before the last one has arrived: two multicasts can block each other's path.
    noc_async_write_barrier();
    if (others > 0 && cores != started_cores) {
        started_cores = cores;
        while (!noc_cmd_buf_ready(noc_index, write_reg_cmd_buf)) {
        }
        const uint64_t to =
            get_noc_multicast_addr(cores & 0xff, cores >> 8 & 0xff, cores >> 16 & 0xff, cores >> 24, released);
        // As ncrisc_noc_fast_write() would for noc_semaphore_set_multicast().
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_reg_cmd_buf,
            NOC_CTRL,
            NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_MULTICAST_WRITE_VC) |
                NOC_CMD_PATH_RESERVE | NOC_CMD_BRCST_PACKET | NOC_CMD_RESP_MARKED);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_TARG_ADDR_LO, released);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_RET_ADDR_LO, released);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_reg_cmd_buf,
            NOC_RET_ADDR_COORDINATE,
            static_cast<uint32_t>(to >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_AT_LEN_BE, sizeof(uint32_t));
    }
    noc_semaphore_wait_min(finished, go_messages(go));
    store_before_sending<uint32_t>(released, step);
    if (others > 0) {
        send_again<write_reg_cmd_buf>();
        noc_nonposted_writes_num_issued[noc_index] += 1;
        noc_nonposted_writes_acked[noc_index] += others;
    }
}
#endif
// Block until the cores of the barrier have finished the steps before this one: their outputs have arrived, so this
// step may read them (what other cores are still busy with has nothing to do with it), and, because a core's last
// output tile leaves L1 after everything else is done, its L1 is free on every one of them.
// ARG_NEAR: until this core has, and those have that wrote what it reads.  What others still read in the step before is
// not what this one writes (starts_near() in conv2d_flat_program_factory.cpp), and they have all finished the step
// before that one.
__attribute__((noinline)) void wait_for_other_cores(uint32_t step) {
    if (step == 0) {
        return;
    }
    const uint32_t near = step_arg(step, ARG_NEAR);
    if (near != 0) {
        noc_semaphore_wait_min(semaphore(SEM_OWN_FINISHED), step);
        noc_semaphore_wait_min(semaphore(SEM_NEAR + step % 2), near / 2);
    }
#ifdef COMPILE_FOR_NCRISC
    if (step_arg(step, ARG_GO) != 0) {
        if (step != started_step) {
            started_step = step;
            if (near != 0) {
                step_to_start = step;
            } else {
                start_step(step, true);
            }
        }
        return;
    }
#endif
    noc_semaphore_wait_min(semaphore(SEM_STEP), near != 0 ? step - 1 : step);
}
FORCE_INLINE void wait_for_step(uint32_t step) {
    if (NUM_STEPS > 1) {
        wait_for_other_cores(step);
    }
}

FORCE_INLINE uint64_t self(uint32_t l1_addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], l1_addr); }

// The data-movement kernels do not keep pointers of the circular buffers (FlatRegion has the addresses), so they only
// count: cb_push_back and cb_pop_front would also move a pointer that nobody resets, past the end of the buffer.
FORCE_INLINE void push_tiles(uint32_t cb, uint32_t tiles) { get_cb_tiles_received_ptr(cb)[0] += tiles; }
FORCE_INLINE void pop_tiles(uint32_t cb, uint32_t tiles) { get_cb_tiles_acked_ptr(cb)[0] += tiles; }

// Where the L1 region of the circular buffers starts, and the addresses in it for a step.
struct FlatRegion {
    const uint32_t start = get_local_cb_interface(0).fifo_limit - get_local_cb_interface(0).fifo_size;

    uint32_t zeros() const { return get_local_cb_interface(0).fifo_limit - ZERO_TILES * TILE_BYTES; }
    uint32_t weights(uint32_t step) const { return start + step % NUM_WEIGHT_AREAS * WEIGHT_AREA_TILES * TILE_BYTES; }
    template <typename Cfg, uint32_t CB>
    uint32_t at() const {
        return start + (NUM_WEIGHT_AREAS * WEIGHT_AREA_TILES + Cfg::template cb_start<CB>()) * TILE_BYTES;
    }
};

// Weights and bias of a step: one core of every channel group reads them from DRAM, and sends them to the others.  Its
// reader requests them, a unit after the other: some rows of the weights, at the end the bias.  Its writer sends every
// unit on as soon as it is there, while the others are still on their way.  It has to be the other one of them, with
// the other NoC, because all that is sent is one linked transaction, and in the middle of that a core can request
// nothing else from the same NoC (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_VC_LINKED).
//
// Every unit has its transaction id.  The NoC counts up to 255 reads for each, so no unit may have more tiles
// (conv2d_flat_layout()).
struct WeightUnits {
    static constexpr uint32_t MOST = 8, FIRST_ID = 1, END_ID = FIRST_ID + MOST;
    static constexpr uint32_t PACKET_TILES = NOC_MAX_BURST_SIZE / TILE_BYTES;

    uint32_t rows = 0, per_unit, kc;  // rows of the weights that are left; those of a unit; tiles in each of them
    uint32_t units = 0;               // that are left, with the bias
    uint32_t step, index;             // the next one

    WeightUnits() = default;
    // word: rows, + 65536 * kc, + 2^31 if there is a bias.
    WeightUnits(uint32_t step, uint32_t word) : rows(word & 0xffff), kc(word >> 16 & 0x7fff), step(step), index(0) {
        // Whole packets, if they can be filled.
        const uint32_t packet = PACKET_TILES > kc ? PACKET_TILES / kc : 1;
        per_unit = packet;
        while (per_unit * (MOST - 1) < rows) {
            per_unit += packet;
        }
        for (uint32_t left = rows; left > 0; left -= left < per_unit ? left : per_unit) {
            ++units;
        }
        units += word >> 31;
    }
    uint32_t id() const { return FIRST_ID + index; }
    // The rows of the next one.  0: it is the bias.
    uint32_t rows_of_next() const { return rows < per_unit ? rows : per_unit; }
    void next() {
        rows -= rows_of_next();
        ++index;
        --units;
    }
    // SEM_REQUESTED once the reader has requested all of the next unit.  Before all of them it is 1: the writer has
    // read the counters of the NoC, find_no_reads().
    uint32_t requested() const { return (step + 1) << 8 | (index + 1); }
};
#ifdef COMPILE_FOR_NCRISC
constexpr uint32_t READER_NOC = noc_index;
#else
constexpr uint32_t READER_NOC = 1 - noc_index;
#endif
constexpr uint32_t END_OF_IDS = 16;
// What the NoC has counted when no read is on its way: multicasts of any program before leave it at any number.
static uint8_t no_reads[END_OF_IDS];
FORCE_INLINE uint8_t reads_counted(uint32_t id) {
    return NOC_STATUS_READ_REG(READER_NOC, NIU_MST_REQS_OUTSTANDING_ID(id));
}
FORCE_INLINE void find_no_reads() {
    for (uint32_t id = 1; id < END_OF_IDS; ++id) {
        no_reads[id] = reads_counted(id);
    }
}
// The reads of the reader with a transaction id that are on their way.
FORCE_INLINE uint8_t reads_on_their_way(uint32_t id) { return reads_counted(id) - no_reads[id]; }

// A tensor of a step, and its address in the banks.
struct TensorAt {
    FlatTensor tensor;
    uint32_t address;
};
FORCE_INLINE TensorAt tensor_at(uint32_t step, FlatStepArg arg, FlatTensor tensor) {
    return {tensor, step_arg(step, arg)};
}
// What the table of the program has for tensors that are by rows in the L1 of the cores
// (Conv2dFlatParams::face_rows_per_core): core i has the rows of tiles that begin in the rows of faces
// [i * face_rows, + face_rows).  At the beginning of the table are the coordinates of all cores.
struct FlatPlace {
    uint32_t per_face_rows;  // 2^31 / face_rows, rounded up
    uint32_t face_rows;
};
// Where a page of a tensor is: the bank, by a pointer into a table of their coordinates, and the address in it.  (All
// banks of a memory begin at the same address on Blackhole.)  IN: in which memories it may be.
template <uint32_t IN>
struct TilePage {
    struct OneMemory {
        static constexpr uint32_t banks = IN == IN_DRAM ? NUM_DRAM_BANKS : IN == IN_L1 ? NUM_L1_BANKS : 0;
        static const bank_noc_xy_t* end() {
            return IN == IN_DRAM ? dram_bank_to_noc_xy[noc_index] + banks : l1_bank_to_noc_xy[noc_index] + banks;
        }
    };
    struct AnyMemory {
        uint32_t banks;  // 0: in a FlatPlace
        const bank_noc_xy_t* xy_end;
        const bank_noc_xy_t* end() const { return xy_end; }
    };
    const bank_noc_xy_t* xy;
    uint32_t bank_address;
    [[no_unique_address]] std::conditional_t<(IN & (IN - 1)) == 0, OneMemory, AnyMemory> memory;

    FORCE_INLINE void next() {  // on to the page after it; in a FlatPlace those of a row, and of a core, are together
        if ((IN & IN_PLACE) != 0 && memory.banks == 0) {
            bank_address += TILE_BYTES;
        } else if (++xy == memory.end()) {
            xy -= memory.banks;
            bank_address += TILE_BYTES;
        }
    }
};
template <uint32_t IN, bool DRAM = IN == IN_DRAM>
FORCE_INLINE TilePage<IN> find_interleaved_page(uint32_t address, uint32_t page) {
    constexpr uint32_t BANKS = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    const uint32_t bank_row = interleaved_addr_gen::get_bank_offset_index<DRAM>(page);
    const uint32_t bank = interleaved_addr_gen::get_bank_index<DRAM>(page, bank_row);
    const bank_noc_xy_t* const xy = DRAM ? dram_bank_to_noc_xy[noc_index] : l1_bank_to_noc_xy[noc_index];
    TilePage<IN> at{xy + bank, address + bank_row * TILE_BYTES, {}};
    if constexpr (!std::is_empty_v<decltype(at.memory)>) {
        at.memory = {BANKS, xy + BANKS};
    }
    return at;
}
FORCE_INLINE TilePage<TENSORS_IN> find_page(const TensorAt& t, uint32_t row, uint32_t column) {
    if ((TENSORS_IN & IN_PLACE) != 0 && (TENSORS_IN == IN_PLACE || t.tensor.place() != 0)) {
        const auto& place = *reinterpret_cast<const tt_l1_ptr FlatPlace*>(get_common_arg_addr(t.tensor.place()));
        const uint32_t core = (uint64_t{4 * row} * place.per_face_rows) >> 32;  // 2 * row / face_rows
        row -= (core * place.face_rows + 1) / 2;
        const auto* const cores = reinterpret_cast<const tt_l1_ptr bank_noc_xy_t*>(get_common_arg_addr(0));
        return {cores + core, t.address + (row * t.tensor.width() + column) * TILE_BYTES, {}};
    }
    const uint32_t page = row * t.tensor.width() + column;
    if ((TENSORS_IN & IN_DRAM) != 0 && ((TENSORS_IN & IN_L1) == 0 || !t.tensor.in_l1())) {
        return find_interleaved_page<TENSORS_IN, true>(t.address, page);
    }
    return find_interleaved_page<TENSORS_IN, false>(t.address, page);
}

// Reads a block of tile pages of a tensor into consecutive L1 tiles, one NoC packet each: `rows` rows (at least
// one) of `n` pages, the first of which is at `at`; next_row() finds the others.  Calls wait() when there is nothing
// left to do before the first request.  Compared with noc_async_read_one_packet(accessor.get_noc_addr(page), ...) the
// bank of a page follows from that of the one before, and only the NoC registers that change from page to page are
// written.
template <uint32_t BYTES = TILE_BYTES, uint32_t IN, typename NextRow, typename Wait>
FORCE_INLINE void read_pages(TilePage<IN> at, NextRow next_row, uint32_t rows, uint32_t n, uint32_t l1, Wait wait) {
    static_assert(noc_mode == DM_DEDICATED_NOC);  // of the counter below
    noc_reads_num_issued[noc_index] += rows * n;
    uint32_t end = l1 + n * TILE_BYTES;
    wait();
    while (true) {
        do {
            const uint32_t coordinate = *at.xy, source = at.bank_address;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            DEBUG_SANITIZE_NOC_READ_TRANSACTION(noc_index, get_noc_addr_helper(coordinate, source), l1, BYTES);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coordinate);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, source);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, l1);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
            at.next();
            l1 += TILE_BYTES;
        } while (l1 != end);
        if (--rows == 0) {
            return;
        }
        at = next_row();
        end += n * TILE_BYTES;
    }
}
constexpr auto NO_WAIT = []() __attribute__((always_inline)) {};
// Before the first of several read_tiles, and again after any other read: the registers that they leave alone.
FORCE_INLINE void begin_read_tiles() { noc_async_read_one_packet_set_state(0, TILE_BYTES); }
// Of an interleaved tensor in DRAM, `rows` rows of n pages, `pitch` pages apart, from `page` on.
FORCE_INLINE void read_weights(
    uint32_t address, uint32_t page, uint32_t pitch, uint32_t rows, uint32_t n, uint32_t dst) {
    if (n == pitch) {
        n *= rows;
        rows = 1;
    }
    const auto next_row = [&]() __attribute__((always_inline)) {
        page += pitch;
        return find_interleaved_page<IN_DRAM>(address, page);
    };
    read_pages(find_interleaved_page<IN_DRAM>(address, page), next_row, rows, n, dst, NO_WAIT);
}
// Of a tensor of a step, `rows` rows of n pages from (row, column) on, which is at `at`.
template <typename Wait>
FORCE_INLINE void read_tiles(
    const TensorAt& from,
    TilePage<TENSORS_IN> at,
    uint32_t row,
    uint32_t column,
    uint32_t rows,
    uint32_t n,
    uint32_t dst,
    Wait wait) {
    if (n == from.tensor.width() && ((TENSORS_IN & IN_PLACE) == 0 || from.tensor.place() == 0)) {
        n *= rows;
        rows = 1;
    }
    const auto next_row = [&]() __attribute__((always_inline)) { return find_page(from, ++row, column); };
    read_pages(at, next_row, rows, n, dst, wait);
}
// After begin_read_tiles, which it leaves in force: the lower halves of a row of n tiles, into the upper ones.
inline void read_lower_halves(TilePage<TENSORS_IN> at, uint32_t n, uint32_t l1) {
    constexpr uint32_t HALF = TILE_BYTES / 2;
    const auto set_length = [](uint32_t bytes) __attribute__((always_inline)) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, bytes);
    };
    set_length(HALF);
    at.bank_address += HALF;
    read_pages<HALF>(at, [&]() { return at; }, 1, n, l1, NO_WAIT);
    set_length(TILE_BYTES);
}

// Zero n bytes (at most as many as there are at `zeros`) at every `pitch` bytes of [dst, end).
FORCE_INLINE void zero_chunks(uint32_t dst, uint32_t end, uint32_t pitch, uint32_t n, uint32_t zeros = MEM_ZEROS_BASE) {
    // Only the destination changes from one read to the next.
    noc_async_read_one_packet_set_state(self(zeros), n);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, zeros);
    uint32_t issued = 0;
    for (; dst < end; dst += pitch, ++issued) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    }
    noc_reads_num_issued[noc_index] += issued;
}
// Zeros of the program's own, at the end of the region, from which one transfer clears what takes many from the 512 B
// of the firmware.  0 until the reader has written them, after the first step.
static uint32_t own_zeros = 0;
FORCE_INLINE void make_own_zeros(uint32_t zeros) {
    constexpr uint32_t BYTES = ZERO_TILES * TILE_BYTES;
    noc_async_read_one_packet(self(MEM_ZEROS_BASE), zeros, MEM_ZEROS_SIZE);
    for (uint32_t done = MEM_ZEROS_SIZE; done < BYTES; done *= 2) {
        noc_async_read_barrier();
        noc_async_read(self(zeros), zeros + done, done < BYTES - done ? done : BYTES - done);
    }
    noc_async_read_barrier();
    own_zeros = zeros;
}
inline void zero(uint32_t dst, uint32_t bytes) {
    if (own_zeros != 0 && bytes <= ZERO_TILES * TILE_BYTES) {
        if (bytes > 0) {
            noc_async_read(self(own_zeros), dst, bytes);
        }
        return;
    }

    const uint32_t rest = bytes % MEM_ZEROS_SIZE, end = dst + bytes - rest;
    if (dst < end) {
        zero_chunks(dst, end, MEM_ZEROS_SIZE, MEM_ZEROS_SIZE);
    }
    if (rest > 0) {
        noc_async_read_one_packet(self(MEM_ZEROS_BASE), end, rest);
    }
}

// A data-movement kernel's share of a step's input tile rows.
struct InputRows {
    TensorAt from;
    uint32_t row, column;  // the first page to read
    TilePage<TENSORS_IN> at;
};
// From row r (counted from v0) on.
FORCE_INLINE InputRows input_rows(uint32_t step, FlatTensor input, uint32_t r) {
    const TensorAt from = tensor_at(step, ARG_IN_ADDR, input);
    const uint32_t row = step_arg(step, ARG_V0) + r, column = step_arg(step, ARG_IN_C0);
    return {from, row, column, find_page(from, row, column)};
}
// After begin_read_tiles: issue the reads of the first n rows, as soon as wait() returns.
template <typename Cfg, typename Wait>
FORCE_INLINE void read_input_rows(const InputRows& in, uint32_t n, uint32_t dst, Wait wait) {
    read_tiles(in.from, in.at, in.row, in.column, n, Cfg::Ct, dst, wait);
}
// Once n rows of the input are at `dst`: zeros where the channels are not those of the conv.
template <typename Cfg>
FORCE_INLINE void clear_other_channels(uint32_t n, uint32_t dst) {
    const uint32_t Ct = Cfg::Ct, ROW_BYTES = Ct * TILE_BYTES;
    // Faces 0 and 2 hold the first half of the channels of a tile, 1 and 3 the second one.
    auto zero_half = [&](uint32_t tile, uint32_t half) {
        const uint32_t first = dst + tile * TILE_BYTES + half * FACE_BYTES, end = dst + n * ROW_BYTES;
        zero_chunks(first, end, ROW_BYTES, FACE_BYTES);
        zero_chunks(first + 2 * FACE_BYTES, end, ROW_BYTES, FACE_BYTES);
    };
    if constexpr (Cfg::SKIP_FIRST_HALF) {
        zero_half(0, 0);
    }
    if constexpr (Cfg::SKIP_LAST_HALF) {
        zero_half(Ct - 1, 1);
    }
}

// Zero n bytes at every `pitch` bytes of [dst, end).
inline void zero_every(uint32_t dst, uint32_t end, uint32_t pitch, uint32_t n) {
    constexpr uint32_t OWN =
        ZERO_TILES * TILE_BYTES < NOC_MAX_BURST_SIZE ? ZERO_TILES * TILE_BYTES : NOC_MAX_BURST_SIZE;
    const uint32_t zeros = own_zeros != 0 ? own_zeros : MEM_ZEROS_BASE, most = own_zeros != 0 ? OWN : MEM_ZEROS_SIZE;
    while (n > 0) {
        const uint32_t m = n < most ? n : most;
        zero_chunks(dst, end, pitch, m, zeros);
        dst += m;
        n -= m;
    }
}

// Stride 1: the pixels of F, counted from its start, that this core's windows touch, [first, end).  Those before
// `lead` lie above the image and those from `valid` on below it; the untilizer writes [lead, read), or, IN_PLANES, the
// data-movement kernels write nothing below the image.  Only the windows of output pixels in the image count: what the
// padding of the last output tiles is computed from does not matter.
struct FlatSpan {
    uint32_t first, lead, valid, read, end;
    bool has_border() const { return first < lead || valid < end; }
};
template <typename Cfg>
FORCE_INLINE FlatSpan flat_span(const FlatGeometry& g) {
    const uint32_t W = Cfg::W, HW = Cfg::H * W;
    const uint32_t first_read = g.v0 * (Cfg::IN_PLANES ? 16 : 32),
                   lead = static_cast<uint32_t>(static_cast<int32_t>(first_read) - g.f0);
    const uint32_t output = static_cast<uint32_t>(static_cast<int32_t>(g.first * 16) - g.f0);  // first output pixel
    const uint32_t below = lead + HW - first_read, output_end = output + (g.end - g.first) * 16;
    const uint32_t read = Cfg::IN_PLANES ? below : lead + g.nv * 32;
    const uint32_t end = (output_end < below ? output_end : below) + W + 1;
    return {output - W - 1, lead, below < end ? below : end, read, end};
}
// The pixels [first, end) of F, in all planes.
template <typename Cfg>
FORCE_INLINE void clear_pixels(uint32_t first, uint32_t end, uint32_t f) {
    const uint32_t PIXEL = Cfg::PIXEL_BYTES;
    if constexpr (Cfg::IN_PLANES) {
        zero_every(f + first * PIXEL, f + Cfg::IMG_BYTES, Cfg::PLANE_BYTES, (end - first) * PIXEL);
    } else {
        zero(f + first * PIXEL, (end - first) * PIXEL);
    }
}
// By the reader, in F: the pixels outside the image that the untilizer does not write.
template <typename Cfg>
FORCE_INLINE void clear_border(const FlatSpan& s, uint32_t f) {
    if (s.first < s.lead) {
        clear_pixels<Cfg>(s.first, s.lead, f);
    }
    if (s.read < s.end) {
        clear_pixels<Cfg>(s.read, s.end, f);
    }
}

// IN_PLANES: a data-movement kernel's share of the input, rows [row, end) of faces, straight from the tiles of
// the tensor to F.
struct FacesToRead {
    TensorAt from;
    uint32_t c0;  // the first tile column
    uint32_t f;   // where the first pixel of the image would be in F
    uint32_t row, end;
    TilePage<TENSORS_IN> at;  // the first tile of `row`
};
template <typename Cfg>
FORCE_INLINE FacesToRead
faces_to_read(uint32_t step, FlatTensor input, const FlatGeometry& g, uint32_t f, uint32_t r, uint32_t n) {
    const TensorAt from = tensor_at(step, ARG_IN_ADDR, input);
    const uint32_t c0 = step_arg(step, ARG_IN_C0), row = g.v0 + r;
    return {from, c0, f - static_cast<uint32_t>(g.f0) * Cfg::PIXEL_BYTES, row, row + n, find_page(from, row / 2, c0)};
}
// Issues the reads from the faces of one row of tiles, the first of which is at `at`, from `skip` bytes into a tile on:
// from all four, or (!BOTH) from the upper or the lower two.
template <bool BOTH, bool SKIP_FIRST_HALF, bool SKIP_LAST_HALF>
FORCE_INLINE void read_faces_of_tiles(
    const TilePage<TENSORS_IN>& at, uint32_t skip, uint32_t l1, uint32_t ct, uint32_t plane_bytes) {
    TilePage<TENSORS_IN> page = at;
    page.bank_address += skip;
    const auto wait = []() __attribute__((always_inline)) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
    };
    const auto read = [](uint32_t source, uint32_t destination) __attribute__((always_inline)) {
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, source);
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, destination);
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    };
    for (uint32_t left = ct; left > 0; --left) {
        const uint32_t coordinate = *page.xy, source = page.bank_address;
        wait();
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coordinate);
        if (!SKIP_FIRST_HALF || left != ct) {
            read(source, l1);
            if constexpr (BOTH) {
                wait();
                read(source + 2 * FACE_BYTES, l1 + FACE_BYTES);
            }
        }
        l1 += plane_bytes;
        if (!SKIP_LAST_HALF || left != 1) {
            if (!SKIP_FIRST_HALF || left != ct) {
                wait();
            }
            read(source + FACE_BYTES, l1);
            if constexpr (BOTH) {
                wait();
                read(source + 3 * FACE_BYTES, l1 + FACE_BYTES);
            }
        }
        l1 += plane_bytes;
        page.next();
    }
}
// After begin_read_planes, when `step` may start.  Of row `whole_rows` of the image's faces only the first last_bytes
// of a face are in the image.
template <bool SKIP_FIRST_HALF, bool SKIP_LAST_HALF>
__attribute__((noinline)) void read_faces(
    const FacesToRead& faces,
    uint32_t whole_rows,
    uint32_t last_bytes,
    uint32_t ct,
    uint32_t plane_bytes,
    uint32_t step) {
    const uint32_t end = faces.end, whole_end = whole_rows < end ? whole_rows : end;
    uint32_t row = faces.row, l1 = faces.f + row * FACE_BYTES;
    noc_reads_num_issued[noc_index] += (end - row) * (2 * ct - SKIP_FIRST_HALF - SKIP_LAST_HALF);
    TilePage<TENSORS_IN> at = faces.at;
    wait_for_step(step);
    while (true) {
        uint32_t rows = 1;
        if (row % 2 != 0 || row + 1 >= whole_end) {
            if (row == whole_rows) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, last_bytes);
            }
            read_faces_of_tiles<false, SKIP_FIRST_HALF, SKIP_LAST_HALF>(
                at, row % 2 * 2 * FACE_BYTES, l1, ct, plane_bytes);
        } else {
            read_faces_of_tiles<true, SKIP_FIRST_HALF, SKIP_LAST_HALF>(at, 0, l1, ct, plane_bytes);
            rows = 2;
        }
        row += rows;
        if (row == end) {
            return;
        }
        l1 += rows * FACE_BYTES;
        if (row % 2 == 0) {
            at = find_page(faces.from, row / 2, faces.c0);
        }
    }
}
// To be called before read_planes(), with no other read in between.
FORCE_INLINE void begin_read_planes() { noc_async_read_one_packet_set_state(0, FACE_BYTES); }
// Waits for the step, but not before everything else is done.
template <typename Cfg>
FORCE_INLINE void read_planes(const FacesToRead& faces, uint32_t step) {
    const uint32_t PIXELS = Cfg::H * Cfg::W;
    if (faces.row == faces.end) {
        wait_for_step(step);
        return;
    }
    read_faces<Cfg::SKIP_FIRST_HALF, Cfg::SKIP_LAST_HALF>(
        faces, PIXELS / 16, PIXELS % 16 * Cfg::PIXEL_BYTES, Cfg::Ct, Cfg::PLANE_BYTES, step);
}

// Stride 2 and IN_PLANES, see flat_conv_split.hpp.  Reads the pixels [first, end) of the rows of the image that are
// even (`odd`: odd), counted without the others, from the faces of the tensor to `l1`, in all planes.
template <bool SKIP_FIRST_HALF, bool SKIP_LAST_HALF>
__attribute__((noinline)) void read_pixels(
    const FacesToRead& faces,
    uint32_t w,
    bool odd,
    uint32_t first,
    uint32_t end,
    uint32_t l1,
    uint32_t planes,
    uint32_t plane_bytes) {
    constexpr uint32_t PIXEL = 32;
    const auto set_length = [](uint32_t bytes) __attribute__((always_inline)) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, bytes);
    };
    const auto page_of = [&](uint32_t pixel)
                             __attribute__((always_inline)) { return find_page(faces.from, pixel / 32, faces.c0); };
    uint32_t x = first % w, pixel = (first / w * 2 + odd) * w + x, rows_of_faces = 0;
    for (uint32_t left = end - first; left > 0; pixel += w, x = 0) {
        uint32_t of_row = w - x < left ? w - x : left;
        left -= of_row;
        do {
            if (pixel % 32 == 0 && of_row >= 32) {
                set_length(FACE_BYTES);
                do {
                    read_faces_of_tiles<true, SKIP_FIRST_HALF, SKIP_LAST_HALF>(
                        page_of(pixel), 0, l1, planes / 2, plane_bytes);
                    rows_of_faces += 2;
                    pixel += 32;
                    l1 += 32 * PIXEL;
                    of_row -= 32;
                } while (of_row >= 32);
            } else {
                const uint32_t in_face = pixel % 16, n = 16 - in_face < of_row ? 16 - in_face : of_row;
                set_length(n * PIXEL);
                read_faces_of_tiles<false, SKIP_FIRST_HALF, SKIP_LAST_HALF>(
                    page_of(pixel), pixel % 32 / 16 * 2 * FACE_BYTES + in_face * PIXEL, l1, planes / 2, plane_bytes);
                ++rows_of_faces;
                pixel += n;
                l1 += n * PIXEL;
                of_row -= n;
            }
        } while (of_row > 0);
    }
    noc_reads_num_issued[noc_index] += rows_of_faces * (planes - SKIP_FIRST_HALF - SKIP_LAST_HALF);
}
// The pixels of F that the windows of the core's output pixels touch: those of the odd rows [odd, end), where those
// before 0 are above the image, and those of the even rows [even, end).
struct PairSpan {
    int32_t odd;
    uint32_t even, end;
    uint32_t f_odd, f_even;  // where pixel 0 of the odd and of the even rows would be in F
};
template <typename Cfg>
FORCE_INLINE PairSpan pair_span(const FlatGeometry& g, uint32_t f) {
    using S = Split<Cfg>;
    const uint32_t PIXEL = Cfg::PIXEL_BYTES;
    const uint32_t first = g.first * 16, end = g.end * 16;
    // In front of the first output pixel of a row there is nothing.
    const uint32_t even = 2 * first - (first % S::OW != 0);
    return {
        static_cast<int32_t>(even - Cfg::W),
        even,
        2 * (end < Cfg::OUT_PIXELS ? end : Cfg::OUT_PIXELS),
        f + S::ODD_ROWS * S::PAIR - (2 * (first - 1) - Cfg::W) * PIXEL,
        f - 2 * (first - 1) * PIXEL};
}
// Issues the reads of a data-movement kernel's share of them: [begin, end) of the pixels in the image, the odd rows
// first.
template <typename Cfg>
FORCE_INLINE void read_pairs(uint32_t step, FlatTensor input, const PairSpan& s, uint32_t begin, uint32_t end) {
    constexpr auto read = read_pixels<Cfg::SKIP_FIRST_HALF, Cfg::SKIP_LAST_HALF>;
    const FacesToRead faces{.from = tensor_at(step, ARG_IN_ADDR, input), .c0 = step_arg(step, ARG_IN_C0)};
    noc_async_read_one_packet_set_state(0, FACE_BYTES);
    const uint32_t odd = s.odd < 0 ? 0 : s.odd, odd_pixels = s.end - odd, pixels = odd_pixels + s.end - s.even;
    if (end > pixels) {
        end = pixels;
    }
    const auto part = [&](bool of_odd_rows, uint32_t first, uint32_t a, uint32_t b, uint32_t f) {
        if (a < b) {
            read(
                faces,
                Cfg::W,
                of_odd_rows,
                first + a,
                first + b,
                f + (first + a) * Cfg::PIXEL_BYTES,
                Cfg::PLANES,
                Split<Cfg>::F_PLANE_BYTES);
        }
    };
    part(true, odd, begin, end < odd_pixels ? end : odd_pixels, s.f_odd);
    part(false, s.even, begin > odd_pixels ? begin - odd_pixels : 0, end > odd_pixels ? end - odd_pixels : 0, s.f_even);
}
constexpr uint32_t ALL_PIXELS = 0xffffffff;  // `end` of the last share

// Stride 1: waits for F, then writes the image of one window column: a copy with the last pixel of every row zeroed
// (LAST_PIXEL, column -1) or the first (column +1).  The reader makes the latter, and clears F around the image first.
template <typename Cfg, bool LAST_PIXEL>
inline void make_image_stride1(const FlatGeometry& g, uint32_t step, uint32_t f, uint32_t image) {
    const uint32_t W = Cfg::W, PIXEL = Cfg::PIXEL_BYTES;
    const FlatSpan s = flat_span<Cfg>(g);
    volatile tt_l1_ptr uint32_t* border = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BORDER));
    cb_wait_front(CB_F, g.nv * Cfg::Ct);
    if (s.has_border()) {
        if constexpr (LAST_PIXEL) {
            noc_semaphore_wait_min(border, step + 1);
        } else {
            if (s.valid < s.read) {
                clear_pixels<Cfg>(s.valid, s.read < s.end ? s.read : s.end, f);  // tile padding
            }
            noc_async_read_barrier();  // also for what clear_border() has written
            *border = step + 1;
        }
    }
    noc_async_read(self(f + s.first * PIXEL), image + s.first * PIXEL, (s.end - s.first) * PIXEL);
    noc_async_read_barrier();
    const uint32_t x0 = g.v0 * 32 % W;
    const uint32_t patch = LAST_PIXEL ? W - 1 - x0 : (x0 != 0 ? W - x0 : 0);
    zero_every(image + (s.lead + patch) * PIXEL, image + s.valid * PIXEL, W * PIXEL, PIXEL);
    noc_async_read_barrier();
}

// Stride 2 (H and W even): waits for F, then collects source rows 2 * o + ODD into `image`, and the same with the
// last pixel pair of every row zeroed into `image_prev`.
template <typename Cfg, uint32_t ODD>
inline void make_images_stride2(const FlatGeometry& g, uint32_t f, uint32_t image, uint32_t image_prev) {
    const uint32_t H = Cfg::H, W = Cfg::W, SB = Cfg::SB;
    const uint32_t ROW_BYTES = W * SB, OH = H / 2, OW = W / 2;
    const uint32_t above = g.i0 < 0 ? static_cast<uint32_t>(-g.i0) : 0;  // rows of zeros
    const uint32_t r0 = g.i0 < 0 ? 0 : g.i0;
    const uint32_t end_row = static_cast<uint32_t>(g.i0 + static_cast<int32_t>(g.in));
    const uint32_t r1 = end_row < OH ? end_row : OH;
    const uint32_t lead = above * ROW_BYTES, body = (r1 - r0) * ROW_BYTES;
    // The first pixel pair any window touches: one output row and one pair before the first output pixel.  The last one
    // is that of the last output pixel in the image (see FlatSpan).
    const int32_t origin = g.i0 * static_cast<int32_t>(OW);
    const uint32_t first = static_cast<uint32_t>(static_cast<int32_t>(g.t0 * 32 - OW - 1) - origin) * 2 * SB;
    const uint32_t tiles_end = (g.t0 + g.nt) * 32, last = tiles_end < OH * OW ? tiles_end : OH * OW;
    const uint32_t touched = static_cast<uint32_t>(static_cast<int32_t>(last) - origin) * 2 * SB;
    const uint32_t total = touched < g.in * ROW_BYTES ? touched : g.in * ROW_BYTES;
    if (first < lead) {
        zero(image + first, lead - first);
    }
    if (lead + body < total) {
        zero(image + lead + body, total - lead - body);
    }
    cb_wait_front(CB_F, g.nv * Cfg::Ct);
    uint32_t src = f + ((2 * r0 + ODD) * W - g.v0 * 32) * SB, dst = image + lead;
    for (uint32_t r = r0; r < r1; ++r, src += 2 * ROW_BYTES, dst += ROW_BYTES) {
        noc_async_read(self(src), dst, ROW_BYTES);
    }
    noc_async_read_barrier();
    noc_async_read(self(image + first), image_prev + first, total - first);
    noc_async_read_barrier();
    zero_every(image_prev + lead + ROW_BYTES - 2 * SB, image_prev + lead + body, ROW_BYTES, 2 * SB);
    noc_async_read_barrier();
}

// Upsample: waits for F, then writes the pixels [begin, end) of this core's part of the output image (begin 0 is its
// first tile row's).  Every input row repeats STRIDE times, every pixel of it SCALE_W times.
template <typename Cfg>
inline void upsample_pixels(const FlatGeometry& g, uint32_t begin, uint32_t end, uint32_t f, uint32_t image) {
    constexpr uint32_t SH = Cfg::STRIDE, SW = Cfg::SCALE_W;
    const uint32_t W = Cfg::W, SB = Cfg::SB, OW = W * SW;
    ASSERT(SB <= NOC_MAX_BURST_SIZE);
    const uint32_t first = g.t0 * 32, total = Cfg::H * SH * OW - first;  // output pixels from this core's first on
    const uint32_t valid = end < total ? end : total;
    if (valid < end) {
        const uint32_t from = begin > valid ? begin : valid;
        zero(image + from * SB, (end - from) * SB);  // tile padding
    }
    cb_wait_front(CB_F, g.nv * Cfg::Ct);
    if (begin < valid) {
        const uint32_t out_row = (first + begin) / OW, out_x = (first + begin) % OW;
        uint32_t row_repeat = out_row % SH, x = out_x / SW, pixel_repeat = out_x % SW;
        uint32_t row_addr = f + ((out_row / SH) * W - g.v0 * 32) * SB, src = row_addr + x * SB;
        noc_async_read_one_packet_set_state(self(src), SB);
        for (uint32_t dst = image + begin * SB, last = image + valid * SB; dst < last; dst += SB) {
            noc_async_read_one_packet_with_state(src, dst);
            if (++pixel_repeat < SW) {
                continue;
            }
            pixel_repeat = 0;
            src += SB;
            if (++x == W) {
                x = 0;
                if (++row_repeat == SH) {
                    row_repeat = 0;
                    row_addr += W * SB;
                }
                src = row_addr;
            }
        }
    }
    noc_async_read_barrier();
}
