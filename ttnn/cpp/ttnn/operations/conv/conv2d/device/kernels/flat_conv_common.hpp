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

constexpr uint32_t STRIDE = get_compile_time_arg_val(0);
constexpr uint32_t Ct = get_compile_time_arg_val(1);  // activation stick width in tiles
constexpr uint32_t H = get_compile_time_arg_val(2);
constexpr uint32_t W = get_compile_time_arg_val(3);
constexpr uint32_t F_BYTES = get_compile_time_arg_val(4);    // stride 2: bytes of F, in front of the images
constexpr uint32_t IMG_BYTES = get_compile_time_arg_val(5);  // bytes of one image
constexpr uint32_t KERNEL = get_compile_time_arg_val(6);     // 1 or 3
constexpr uint32_t COMMON_CT_ARGS = 7;

constexpr uint32_t SB = Ct * 64;  // stick bytes
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;

// Runtime args 0..6 of every kernel.
struct FlatGeometry {
    int32_t f0;   // first pixel of F (stride 1: may be negative, for zero rows above the image)
    uint32_t v0;  // input tile rows [v0, v0 + nv) are read
    uint32_t nv;
    uint32_t t0;  // output tile rows [t0, t0 + nt)
    uint32_t nt;
    int32_t i0;  // stride 2: the images hold output rows [i0, i0 + in)
    uint32_t in;
};
constexpr uint32_t GEOMETRY_RT_ARGS = 7;

FORCE_INLINE FlatGeometry flat_geometry() {
    return {
        static_cast<int32_t>(get_arg_val<uint32_t>(0)),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3),
        get_arg_val<uint32_t>(4),
        static_cast<int32_t>(get_arg_val<uint32_t>(5)),
        get_arg_val<uint32_t>(6)};
}

FORCE_INLINE uint64_t self(uint32_t l1_addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], l1_addr); }

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = self(MEM_ZEROS_BASE);
    while (bytes > 0) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, dst, n);
        dst += n;
        bytes -= n;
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
template <bool LAST_PIXEL>
inline void make_image_stride1(const FlatGeometry& g, uint32_t f, uint32_t image, uint32_t cb_f) {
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
    cb_wait_front(cb_f, g.nv * Ct);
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
template <uint32_t ODD>
inline void make_images_stride2(
    const FlatGeometry& g, uint32_t f, uint32_t image, uint32_t image_prev, uint32_t cb_f) {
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
    cb_wait_front(cb_f, g.nv * Ct);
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
