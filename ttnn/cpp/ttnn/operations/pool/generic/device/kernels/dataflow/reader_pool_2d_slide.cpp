// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sliding max pool reader (stride 1): outputs are handled 32 at a time.  For each window offset j the reader
// gathers the 32 input sticks "top-left index of output r + offset j" (r = 0..31) into one 32-row row-major block,
// which the compute kernel tilizes; the element-wise max over the k blocks is the pooled 32-row tile.  Consecutive
// top-left indices (the common case) are gathered with one NoC read per run.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t in_cb = get_compile_time_arg_val(0);       // halo output shard (sticks), globally allocated
    constexpr uint32_t idx_cb = get_compile_time_arg_val(1);      // reader indices, globally allocated
    constexpr uint32_t work_cb = get_compile_time_arg_val(2);     // one 32-row block per page group
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t ntiles_c = get_compile_time_arg_val(4);
    constexpr uint32_t kernel_h = get_compile_time_arg_val(5);
    constexpr uint32_t kernel_w = get_compile_time_arg_val(6);
    constexpr uint32_t in_w_padded = get_compile_time_arg_val(7);
    constexpr uint32_t dilation_h = get_compile_time_arg_val(8);
    constexpr uint32_t dilation_w = get_compile_time_arg_val(9);

    const uint32_t in_base = get_read_ptr(in_cb);
    volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(idx_cb));
    const uint32_t num_segments = idx[0] & 0xffff;

    uint16_t tl[32];
    uint32_t n = 0;
    auto flush = [&]() {
        for (uint32_t kh = 0; kh < kernel_h; ++kh) {
            for (uint32_t kw = 0; kw < kernel_w; ++kw) {
                const uint32_t off = kh * dilation_h * in_w_padded + kw * dilation_w;
                cb_reserve_back(work_cb, ntiles_c);
                const uint32_t dst = get_write_ptr(work_cb);
                uint32_t r = 0;
                while (r < n) {
                    uint32_t len = 1;
                    while (r + len < n && tl[r + len] == tl[r] + len) {
                        ++len;
                    }
                    noc_async_read(
                        get_noc_addr(in_base + (tl[r] + off) * stick_bytes), dst + r * stick_bytes, len * stick_bytes);
                    r += len;
                }
                noc_async_read_barrier();
                cb_push_back(work_cb, ntiles_c);
            }
        }
        n = 0;
    };
    for (uint32_t s = 0; s < num_segments; ++s) {
        const uint32_t seg = idx[1 + s];
        const uint32_t start = seg & 0xffff;
        const uint32_t end = seg >> 16;
        for (uint32_t i = start; i <= end; ++i) {
            tl[n++] = static_cast<uint16_t>(i);
            if (n == 32) {
                flush();
            }
        }
    }
    if (n > 0) {
        flush();
    }
}
