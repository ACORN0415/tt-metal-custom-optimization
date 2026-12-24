# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


def _ref(x, n, h, w, c, s):
    t = x.reshape(n, h, w, c).repeat_interleave(s[0], 1).repeat_interleave(s[1], 2)
    return t.reshape(1, 1, n * h * s[0] * w * s[1], c)


@pytest.mark.parametrize(
    "n, h, w, c, s",
    [(1, 10, 10, 256, (2, 2)), (1, 20, 20, 128, (2, 2)), (1, 7, 7, 64, (2, 2)), (2, 5, 9, 32, (3, 2)), (1, 6, 11, 64, (1, 4))],
)
def test_upsample_tiled(device, n, h, w, c, s):
    torch.manual_seed(0)
    x = torch.randn(1, 1, n * h * w, c).bfloat16()
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(ttnn.upsample_tiled(t, n, h, w, list(s))), _ref(x, n, h, w, c, s))


def test_upsample_tiled_windows_and_program_cache(device):
    n, h, w, c, s = 1, 10, 10, 64, (2, 2)
    keep = []
    for it in range(3):
        torch.manual_seed(it)
        x = torch.randn(1, 1, n * h * w, 4 * c).bfloat16()
        z = torch.randn(1, 1, 4 * n * h * w, 3 * c).bfloat16()
        t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        o = ttnn.from_torch(z, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        keep += [t, o]
        ttnn.upsample_tiled(
            t, n, h, w, list(s), channels=c, input_channel_offset=2 * c, output_tensor=o, output_channel_offset=c
        )
        if it == 0:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries
        y = ttnn.to_torch(o)
        assert torch.equal(y[..., :c], z[..., :c]) and torch.equal(y[..., 2 * c :], z[..., 2 * c :])
        assert torch.equal(y[..., c : 2 * c], _ref(x[..., 2 * c : 3 * c], n, h, w, c, s))
