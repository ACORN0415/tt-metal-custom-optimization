// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttnn {

// Work an operation has accepted on this thread but not launched yet (a conv2d sequence collects convs into one
// program).  Whatever launches device operations, or reads, writes or frees device tensors, runs it first, so the
// deferral cannot be observed.
using DeferredWork = void (*)();
void set_deferred_work(DeferredWork work);  // nullptr: none
bool has_deferred_work();
void run_deferred_work();

}  // namespace ttnn
