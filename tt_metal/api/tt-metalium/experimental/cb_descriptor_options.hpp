// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace tt::tt_metal::experimental {

// EXPERIMENTAL: options on a CBDescriptor that are not part of the stable API and may change or be removed.
struct CBDescriptorOptions {
    // The CB is globally allocated, but its `buffer`/`tensor` is named by a later descriptor applied to the
    // program (for example, a program compiled before its buffers are allocated). The program can't launch
    // until a descriptor names the buffer.
    bool globally_allocated_bound_later = false;

    // For kernels that divide the CB between many buffer indices themselves.  Before every program the firmware of each
    // RISC fills in the LocalCBInterface of every index, over 20 instructions each.  With this it does so for the lowest
    // index only, from which the kernels learn where the CB is; each kernel must fill in the others that it uses.  The
    // indices still have their data formats and may not be used by another CB.
    bool kernels_set_up_interfaces = false;
};

}  // namespace tt::tt_metal::experimental
