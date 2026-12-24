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
// F is the core's own span of the input tile rows, read from DRAM and untilized here: no halo exchange.
#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/conv/conv2d/device/kernels/flat_conv_args.hpp"

constexpr uint32_t FACE_BYTES = 512;

// Semaphores.  One per weight slice and weight area: the last step whose slice has arrived, plus one.  Consecutive
// steps use different ones because a core without work in the first step sends the second step's weights at once,
// possibly before the first step's have reached everyone; steps two apart are kept in order by the barrier.
constexpr uint32_t MAX_WEIGHT_SLICES = 6;
FORCE_INLINE uint32_t weight_semaphore(uint32_t step, uint32_t slice) {
    return get_semaphore(step % NUM_WEIGHT_AREAS * MAX_WEIGHT_SLICES + slice);
}
// The barrier: a count of finished (core, step) pairs at the first core, and the number of steps every core has
// finished, which it multicasts.
constexpr uint32_t SEM_FINISHED = 2 * MAX_WEIGHT_SLICES;
constexpr uint32_t SEM_STEP = SEM_FINISHED + 1;
// Core-local: the number of steps whose share of the input the writer has read.
constexpr uint32_t SEM_INPUT = SEM_FINISHED + 2;

// Block until every core has finished the steps before this one: their outputs are in DRAM, so this step may read
// them, and, because a core's last output tile leaves L1 after everything else is done, its L1 is free on every core.
FORCE_INLINE void wait_for_step(uint32_t step) {
    if (step > 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_STEP)), step);
    }
}

FORCE_INLINE uint64_t self(uint32_t l1_addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], l1_addr); }

// Every tensor is a DRAM-interleaved one of bf16 tiles.
constexpr auto accessor_args = TensorAccessorArgs<ACCESSOR_CT_BASE>();

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = self(MEM_ZEROS_BASE);
    while (bytes > 0) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, dst, n);
        dst += n;
        bytes -= n;
    }
}

// Channels 16 * src_half .. + 16 of a tile page into channels 16 * dst_half .. + 16 of the tile at dst.
template <typename Accessor>
FORCE_INLINE void read_half_tile(
    const Accessor& src, uint32_t page, uint32_t src_half, uint32_t dst, uint32_t dst_half) {
    noc_async_read(src.get_noc_addr(page, src_half * FACE_BYTES), dst + dst_half * FACE_BYTES, FACE_BYTES);
    noc_async_read(
        src.get_noc_addr(page, (2 + src_half) * FACE_BYTES), dst + (2 + dst_half) * FACE_BYTES, FACE_BYTES);
}
FORCE_INLINE void zero_half_tile(uint32_t dst, uint32_t half) {
    zero(dst + half * FACE_BYTES, FACE_BYTES);
    zero(dst + (2 + half) * FACE_BYTES, FACE_BYTES);
}

// Issue the reads of n input tile rows from row r (counted from v0) on.
template <typename Cfg>
inline void read_input_rows(uint32_t step, uint32_t r, uint32_t n, uint32_t dst) {
    constexpr uint32_t Ct = Cfg::Ct;
    const auto src = TensorAccessor(accessor_args, step_arg(step, ARG_IN_ADDR), TILE_BYTES);
    uint32_t row_page = (step_arg(step, ARG_V0) + r) * Cfg::SRC_WT + step_arg(step, ARG_IN_C0);
    for (uint32_t i = 0; i < n; ++i, row_page += Cfg::SRC_WT) {
        uint32_t page = row_page;
        for (uint32_t c = 0; c < Ct; ++c, ++page, dst += TILE_BYTES) {
            if (Cfg::SKIP_FIRST_HALF && c == 0) {
                zero_half_tile(dst, 0);
                read_half_tile(src, page, 1, dst, 1);
            } else if (Cfg::SKIP_LAST_HALF && c == Ct - 1) {
                read_half_tile(src, page, 0, dst, 0);
                zero_half_tile(dst, 1);
            } else {
                noc_async_read_one_packet(src.get_noc_addr(page), dst, TILE_BYTES);
            }
        }
    }
}

// Zero n bytes at every step bytes of [dst, end).
inline void zero_every(uint32_t dst, uint32_t end, uint32_t step, uint32_t n) {
    while (n > 0) {
        const uint32_t m = n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE;
        noc_async_read_one_packet_set_state(self(MEM_ZEROS_BASE), m);
        for (uint32_t d = dst; d < end; d += step) {
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, d);
        }
        dst += m;
        n -= m;
    }
}

// Stride 1: waits for F, then writes the image of one window column.  LAST_PIXEL: zero the last pixel of every row
// (column -1), else the first (column +1); the kernel that makes the latter also clears F around the image.
template <typename Cfg, bool LAST_PIXEL>
inline void make_image_stride1(const FlatGeometry& g, uint32_t f, uint32_t image) {
    constexpr uint32_t H = Cfg::H, W = Cfg::W, SB = Cfg::SB, IMG_BYTES = Cfg::IMG_BYTES;
    const uint32_t first_px = g.v0 * 32, read_px = g.nv * 32;
    const uint32_t lead = static_cast<uint32_t>(static_cast<int32_t>(first_px) - g.f0) * SB;  // rows above the image
    const uint32_t valid_px = H * W - first_px < read_px ? H * W - first_px : read_px;
    const uint32_t valid = valid_px * SB, read = read_px * SB;
    zero(image, lead);
    zero(image + lead + valid, IMG_BYTES - lead - valid);
    if constexpr (!LAST_PIXEL) {
        zero(f, lead);
        zero(f + lead + read, IMG_BYTES - lead - read);
    }
    cb_wait_front(CB_F, g.nv * Cfg::Ct);
    if constexpr (!LAST_PIXEL) {
        zero(f + lead + valid, read - valid);  // padding rows of the last input tile row
    }
    noc_async_read(self(f + lead), image + lead, valid);
    noc_async_read_barrier();
    const uint32_t x0 = first_px % W;
    const uint32_t patch = LAST_PIXEL ? W - 1 - x0 : (x0 != 0 ? W - x0 : 0);
    zero_every(image + lead + patch * SB, image + lead + valid, W * SB, SB);
    noc_async_read_barrier();
}

// Stride 2 (H and W even): waits for F, then collects source rows 2 * o + ODD into `image`, and the same with the
// last pixel pair of every row zeroed into `image_prev`.
template <typename Cfg, uint32_t ODD>
inline void make_images_stride2(const FlatGeometry& g, uint32_t f, uint32_t image, uint32_t image_prev) {
    constexpr uint32_t H = Cfg::H, W = Cfg::W, SB = Cfg::SB, IMG_BYTES = Cfg::IMG_BYTES;
    constexpr uint32_t ROW_BYTES = W * SB, OH = H / 2;
    const uint32_t lead = g.i0 < 0 ? static_cast<uint32_t>(-g.i0) * ROW_BYTES : 0;
    const uint32_t r0 = g.i0 < 0 ? 0 : g.i0;
    const uint32_t end = static_cast<uint32_t>(g.i0 + static_cast<int32_t>(g.in));
    const uint32_t r1 = end < OH ? end : OH;
    const uint32_t body = (r1 - r0) * ROW_BYTES;
    zero(image, lead);
    zero(image_prev, lead);
    zero(image + lead + body, IMG_BYTES - lead - body);
    zero(image_prev + lead + body, IMG_BYTES - lead - body);
    cb_wait_front(CB_F, g.nv * Cfg::Ct);
    uint32_t src = f + ((2 * r0 + ODD) * W - g.v0 * 32) * SB, dst = image + lead;
    for (uint32_t r = r0; r < r1; ++r, src += 2 * ROW_BYTES, dst += ROW_BYTES) {
        noc_async_read(self(src), dst, ROW_BYTES);
    }
    noc_async_read_barrier();
    noc_async_read(self(image + lead), image_prev + lead, body);
    noc_async_read_barrier();
    zero_every(image_prev + lead + ROW_BYTES - 2 * SB, image_prev + lead + body, ROW_BYTES, 2 * SB);
    noc_async_read_barrier();
}
