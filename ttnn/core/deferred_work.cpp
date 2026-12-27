// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/deferred_work.hpp"

#include <utility>

namespace ttnn {

namespace {
thread_local DeferredWork deferred_work = nullptr;
thread_local std::uint64_t l1_bytes_needed = 0;
}  // namespace

void set_deferred_work(DeferredWork work, std::uint64_t l1_bytes) {
    deferred_work = work;
    l1_bytes_needed = l1_bytes;
}

bool has_deferred_work() { return deferred_work != nullptr; }

std::uint64_t deferred_work_l1_bytes() { return l1_bytes_needed; }

void run_deferred_work() {
    if (deferred_work != nullptr) {
        std::exchange(deferred_work, nullptr)();  // it launches operations itself
    }
}

}  // namespace ttnn
