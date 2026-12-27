// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttnn {

// Work an operation has accepted on this thread but not launched yet (a conv2d sequence collects convs into one
// program).  Whatever launches device operations, or reads, writes or frees device tensors, runs it first, so the
// deferral cannot be observed.  So should whatever plans with the L1 that is free, where the work may still hold
// tensors.
using DeferredWork = void (*)();
// l1_bytes: of a core's L1, what it needs for its programs.  A tensor whose allocation would leave less runs it first.
void set_deferred_work(DeferredWork work, std::uint64_t l1_bytes = 0);  // nullptr: none
bool has_deferred_work();
std::uint64_t deferred_work_l1_bytes();
void run_deferred_work();

}  // namespace ttnn
