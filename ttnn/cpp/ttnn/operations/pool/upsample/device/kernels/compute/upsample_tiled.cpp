// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// UpsampleTiledProgramFactory compute: untilize the input tile rows, then tilize the gathered output rows.
#include <cstdint>
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t Ct = get_compile_time_arg_val(4);
    const uint32_t n_in = get_arg_val<uint32_t>(0);
    const uint32_t n_out = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_in, cb_rm);
    compute_kernel_lib::untilize<Ct, cb_in, cb_rm>(n_in);
    compute_kernel_lib::tilize<
        Ct,
        cb_g,
        cb_out,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure>(n_out);
}
