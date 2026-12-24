// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/deferred_work.hpp"

#include <utility>

namespace ttnn {

namespace {
thread_local DeferredWork deferred_work = nullptr;
}  // namespace

void set_deferred_work(DeferredWork work) { deferred_work = work; }

bool has_deferred_work() { return deferred_work != nullptr; }

void run_deferred_work() {
    if (deferred_work != nullptr) {
        std::exchange(deferred_work, nullptr)();  // it launches operations itself
    }
}

}  // namespace ttnn
