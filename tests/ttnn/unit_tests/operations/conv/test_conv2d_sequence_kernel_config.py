# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# A conv2d sequence on a device opened with a larger kernel config buffer (test_conv2d_flat.py has all other tests).
import pytest

import ttnn
from tests.ttnn.unit_tests.operations.conv.test_conv2d_flat import SILU, run_sequence_of_large_kernels


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768, "worker_l1_size": 1_300_000}], indirect=True)
def test_sequence_of_large_kernels(device):
    programs = run_sequence_of_large_kernels(device, SILU)
    if not ttnn.device.is_wormhole_b0(device):  # the reader's 16 KB of IRAM are the limit there
        assert programs == 1
