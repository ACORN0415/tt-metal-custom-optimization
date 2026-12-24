// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MaxPoolCascadeProgramFactory data movement.  Per 16-channel group (one face column of a tile column) the image
// is kept row-major in L1 as 32-byte sticks, padded by R = kernel/2 sticks of -inf on every side (Hp x Wp per
// image), in two buffers A and B of S sticks each.  The compute kernel reads its K shifted windows straight out of
// one buffer (a shift is just a stick offset: cb_buf has 32-byte pages) and packs the max into the other; the -inf
// border makes every out-of-image read harmless, so no shifted copies are made.  Passes alternate row (A to B) and
// column (B to A); after each column pass (a finished pool) this kernel restores the border of the result to -inf
// and, while the next row pass reads it, gathers its interior into the dense scratch and writes it to its channel
// window of the output tiles.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t SB = 32;  // stick bytes: 16 bf16 channels

void kernel_main() {
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);   // dense NHW sticks (tile-row padded)
    constexpr uint32_t cb_buf = get_compile_time_arg_val(1);   // A and B, 32-byte pages
    constexpr uint32_t cb_ninf = get_compile_time_arg_val(2);  // R*Wp + R sticks of -inf
    constexpr uint32_t cb_go = get_compile_time_arg_val(3);
    constexpr uint32_t cb_done = get_compile_time_arg_val(4);
    constexpr uint32_t Mt = get_compile_time_arg_val(5);
    constexpr uint32_t N = get_compile_time_arg_val(6);
    constexpr uint32_t H = get_compile_time_arg_val(7);
    constexpr uint32_t W = get_compile_time_arg_val(8);
    constexpr uint32_t R = get_compile_time_arg_val(9);
    constexpr uint32_t S = get_compile_time_arg_val(10);  // sticks per buffer
    constexpr uint32_t npools = get_compile_time_arg_val(11);
    constexpr uint32_t src_wt = get_compile_time_arg_val(12);
    constexpr uint32_t src_g0 = get_compile_time_arg_val(13);  // first input 16-channel group
    constexpr uint32_t dst_wt = get_compile_time_arg_val(14);
    constexpr uint32_t dst_g0 = get_compile_time_arg_val(15);  // first output 16-channel group
    constexpr uint32_t G = get_compile_time_arg_val(16);       // groups per pool output
    constexpr auto src_args = TensorAccessorArgs<17>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t Wp = W + 2 * R, Hp = H + 2 * R;
    constexpr uint32_t NHW = N * H * W;
    constexpr uint32_t NI = R * Wp + R;
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t g_begin = get_arg_val<uint32_t>(2);
    const uint32_t g_end = get_arg_val<uint32_t>(3);
    const uint32_t page_bytes = get_tile_size(cb_src);
    const auto src = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);

    const uint32_t dense = get_write_ptr(cb_src);
    const uint32_t buf = get_write_ptr(cb_buf);
    const uint32_t ninf = get_write_ptr(cb_ninf);
    const uint64_t me = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    auto local = [&](uint32_t from, uint32_t to, uint32_t nsticks) {
        noc_async_write(from, me | to, nsticks * SB);
    };
    auto fill = [](uint32_t addr, uint32_t nsticks, uint32_t word) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t i = 0; i < nsticks * (SB / 4); ++i) {
            p[i] = word;
        }
    };
    auto read_group = [&](uint32_t g) {
        const uint32_t gi = src_g0 + g;
        for (uint32_t mt = 0; mt < Mt; ++mt) {
            for (uint32_t fr = 0; fr < 2; ++fr) {
                noc_async_read(
                    src.get_noc_addr(mt * src_wt + gi / 2, (fr * 2 + gi % 2) * 512),
                    dense + (mt * 32 + fr * 16) * SB,
                    512);
            }
        }
    };
    auto interior = [&](uint32_t image, uint32_t r) {
        return image + (((r / H) * Hp + R + r % H) * Wp + R) * SB;
    };

    // Pool results are always in buffer A (every pool is two passes).
    auto write_pool = [&](uint32_t g, uint32_t pool) {
        for (uint32_t r = 0; r < N * H; ++r) {
            local(interior(buf, r), dense + r * W * SB, W);
        }
        noc_async_write_barrier();
        const uint32_t go = dst_g0 + pool * G + g;
        for (uint32_t mt = 0; mt < Mt; ++mt) {
            for (uint32_t fr = 0; fr < 2; ++fr) {
                noc_async_write(
                    dense + (mt * 32 + fr * 16) * SB,
                    dst.get_noc_addr(mt * dst_wt + go / 2, (fr * 2 + go % 2) * 512),
                    512);
            }
        }
        noc_async_write_barrier();
    };

    read_group(g_begin);
    fill(ninf, NI, 0xFF80FF80u);  // bf16 -inf pairs
    for (uint32_t off = 0; off < 2 * S; off += NI) {
        local(ninf, buf + off * SB, off + NI <= 2 * S ? NI : 2 * S - off);
    }
    noc_async_write_barrier();

    for (uint32_t g = g_begin; g < g_end; ++g) {
        if (g != g_begin) {
            read_group(g);
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < N * H; ++r) {
            local(dense + r * W * SB, interior(buf, r), W);
        }
        noc_async_write_barrier();
        fill(dense + NHW * SB, Mt * 32 - NHW, 0);  // the outputs' padding rows
        for (uint32_t pool = 0; pool < npools; ++pool) {
            for (uint32_t dir = 0; dir < 2; ++dir) {
                cb_reserve_back(cb_go, 1);
                cb_push_back(cb_go, 1);
                if (dir == 0 && pool > 0) {
                    // While the row pass reads the previous pool's result (in buffer A), write it out.
                    write_pool(g, pool - 1);
                }
                cb_wait_front(cb_done, 1);
                cb_pop_front(cb_done, 1);
            }
            if (pool + 1 < npools || g + 1 < g_end) {
                for (uint32_t n = 0; n < N; ++n) {
                    const uint32_t img = buf + n * Hp * Wp * SB;
                    local(ninf, img, NI);  // top border rows + left border of the first row
                    for (uint32_t h = 0; h + 1 < H; ++h) {
                        local(ninf, img + ((R + h) * Wp + R + W) * SB, 2 * R);
                    }
                    local(ninf, img + ((R + H - 1) * Wp + R + W) * SB, NI);  // right border + bottom rows
                }
                noc_async_write_barrier();
            }
        }
        write_pool(g, npools - 1);
    }
}
