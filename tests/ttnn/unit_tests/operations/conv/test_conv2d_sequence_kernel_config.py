# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# A conv2d sequence on a device opened with a larger kernel config buffer (test_conv2d_flat.py has all other tests).
import pytest

from tests.ttnn.unit_tests.operations.conv.test_conv2d_flat import SILU, run_sequence_of_large_kernels
from tt_py_test_utils_common.utility_functions import run_for_blackhole


@run_for_blackhole("conv2d_flat's kernels are for Blackhole")
@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768, "worker_l1_size": 1_300_000}], indirect=True)
def test_sequence_of_large_kernels(device):
    assert run_sequence_of_large_kernels(device, SILU) == 1
