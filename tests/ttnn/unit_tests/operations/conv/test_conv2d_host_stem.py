# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# First convs on a host image: folded or im2col'ed on the host, which must not change what the padding means.

import pytest
import torch
import ttnn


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
