# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# First convs on a host image: folded or im2col'ed on the host, which must not change what the padding means.

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize("mode", ["Zeros", "Replicate"])
@pytest.mark.parametrize("c, k, stride", [(3, 3, 2), (4, 3, 1), (16, 3, 2), (32, 5, 2)])
def test_host_input_padding_modes(device, mode, c, k, stride):
    torch.manual_seed(0)
    h, pad = 32, k // 2
    x = torch.randn(1, h, h, c).bfloat16() + 1
    w, b = (torch.randn(32, c, k, k) / (c * k * k) ** 0.5).bfloat16(), torch.randn(1, 1, 1, 32).bfloat16()
    y = ttnn.conv2d(
        input_tensor=ttnn.from_torch(x.reshape(1, 1, h * h, c), ttnn.bfloat16),
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(b, ttnn.bfloat16),
        device=device,
        in_channels=c,
        out_channels=32,
        batch_size=1,
        input_height=h,
        input_width=h,
        kernel_size=(k, k),
        stride=(stride, stride),
        padding=(pad, pad),
        conv_config=ttnn.Conv2dConfig(padding_mode=getattr(ttnn.PaddingMode, mode)),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    padded = torch.nn.functional.pad(
        x.float().permute(0, 3, 1, 2), (pad,) * 4, mode="constant" if mode == "Zeros" else "replicate"
    )
    golden = torch.nn.functional.conv2d(padded, w.float(), b.float().flatten(), stride).permute(0, 2, 3, 1)
    y = ttnn.to_torch(y).float().reshape(golden.shape)
    # The whole output, and its rim, where the modes differ.
    for a, b in ((y, golden), (y[:, 0], golden[:, 0]), (y[:, :, 0], golden[:, :, 0]), (y[:, -1], golden[:, -1])):
        assert float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]) > 0.999


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_host_stem_in_a_sequence(device, bias, memory_config):
    # The im2col'ed image is multiplied by the same program that runs the next conv; again with the prepared weights.
    torch.manual_seed(0)
    h = 32
    x = torch.randn(1, h, h, 3).bfloat16()
    w1, w2 = (torch.randn(16, 3, 3, 3) / 5).bfloat16(), (torch.randn(32, 16, 3, 3) / 12).bfloat16()
    b1 = torch.randn(1, 1, 1, 16).bfloat16() if bias else None
    state = [[ttnn.from_torch(w1), ttnn.from_torch(b1) if bias else None], [ttnn.from_torch(w2), None]]

    def conv(i, x, c, k, h):
        y, state[i] = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=state[i][0],
            bias_tensor=state[i][1],
            device=device,
            in_channels=c,
            out_channels=k,
            batch_size=1,
            input_height=h,
            input_width=h,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            memory_config=memory_config,
            return_weights_and_bias=True,
        )
        if is_blackhole():  # as conv2d_flat; other paths may have it in DRAM only
            assert y.memory_config().buffer_type == memory_config.buffer_type
        return y

    y = torch.nn.functional.conv2d(x.float().permute(0, 3, 1, 2), w1.float(), b1.float().flatten() if bias else None, 2, 1)
    golden = torch.nn.functional.conv2d(y, w2.float(), None, 2, 1).permute(0, 2, 3, 1)
    for _ in range(3):
        with ttnn.conv2d_sequence():
            y = conv(1, conv(0, ttnn.from_torch(x.reshape(1, 1, h * h, 3)), 3, 16, h), 16, 32, h // 2)
        y = ttnn.to_torch(y).float().reshape(golden.shape)
        assert float(torch.corrcoef(torch.stack([y.flatten(), golden.flatten()]))[0, 1]) > 0.999


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize("wish", ["layout", "slice", "fp32"])
def test_host_stem_with_other_wishes(device, wish):
    # An output in L1 that conv2d_flat cannot produce.
    torch.manual_seed(0)
    h = 32
    x, w = torch.randn(1, h, h, 3).bfloat16(), (torch.randn(16, 3, 3, 3) / 5).bfloat16()
    layout = ttnn.ROW_MAJOR_LAYOUT if wish == "layout" else ttnn.TILE_LAYOUT
    y = ttnn.conv2d(
        input_tensor=ttnn.from_torch(x.reshape(1, 1, h * h, 3)),
        weight_tensor=ttnn.from_torch(w),
        device=device,
        in_channels=3,
        out_channels=16,
        batch_size=1,
        input_height=h,
        input_width=h,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        conv_config=ttnn.Conv2dConfig(output_layout=layout),
        compute_config=ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=wish == "fp32"),
        memory_config=ttnn.L1_MEMORY_CONFIG,
        slice_config=ttnn.Conv2dL1FullSliceConfig if wish != "fp32" else None,
    )
    assert y.layout == layout
    if wish != "fp32":
        assert y.memory_config().buffer_type == ttnn.BufferType.L1
    golden = torch.nn.functional.conv2d(x.float().permute(0, 3, 1, 2), w.float(), None, 1, 1).permute(0, 2, 3, 1)
    y = ttnn.to_torch(y).float().reshape(golden.shape)
    assert float(torch.corrcoef(torch.stack([y.flatten(), golden.flatten()]))[0, 1]) > 0.999
