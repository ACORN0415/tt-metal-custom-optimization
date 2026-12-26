# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.fixture(autouse=True, params=["windows", "cascade"])
def program(request, monkeypatch):
    """With GMPOOL straight from the input (where it can), and pool after pool."""
    if request.param == "cascade":
        monkeypatch.setenv("TT_MAX_POOL_WINDOWS", "0")
    return request.param


def _ref(x, n, h, w, c, k, pools):
    t = x.float().reshape(n, h, w, c).permute(0, 3, 1, 2)
    outs = []
    for _ in range(pools):
        t = torch.nn.functional.max_pool2d(t, k, 1, k // 2)
        outs.append(t.permute(0, 2, 3, 1).reshape(1, 1, n * h * w, c))
    return outs


def _run(device, n, h, w, c, k, pools):
    torch.manual_seed(0)
    x = torch.randn(1, 1, n * h * w, c).bfloat16()
    tx = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(ttnn.max_pool2d_cascade(tx, n, h, w, c, k, pools)).float()
    for i, r in enumerate(_ref(x, n, h, w, c, k, pools)):
        assert torch.equal(y[..., i * c : (i + 1) * c], r), f"pool {i}"


@pytest.mark.parametrize(
    "n, h, w, c, k, pools",
    [
        (1, 10, 10, 128, 5, 3),  # YOLOv8n SPPF @320
        (1, 20, 20, 256, 5, 3),  # YOLOv8 SPPF @640
        (2, 7, 9, 48, 5, 2),
        (1, 6, 13, 16, 3, 1),
        (1, 4, 4, 64, 7, 2),  # window reaches past both sides of the image
        (2, 1, 9, 32, 5, 2),
        (2, 9, 1, 32, 5, 2),
        (1, 2, 2, 32, 9, 1),  # radius larger than the image
        (1, 9, 14, 16, 31, 2),
        (1, 10, 10, 16, 17, 1),
        (1, 16, 16, 32, 7, 3),
        (1, 17, 17, 32, 7, 3),  # window too large for one block of SrcA
        (1, 131, 6, 32, 5, 2),  # more lines than DST has room for
        (2, 3, 160, 16, 3, 3),
        (1, 128, 33, 16, 3, 2),
        (1, 70, 70, 32, 5, 3),  # one pool after the other, for lack of L1
    ],
)
def test_max_pool2d_cascade(device, n, h, w, c, k, pools):
    _run(device, n, h, w, c, k, pools)


def test_max_pool2d_cascade_several_groups_per_core(device):
    grid = device.compute_with_storage_grid_size()
    _run(device, 3, 5, 5, 16 * (2 * grid.x * grid.y + 4), 3, 2)


@pytest.mark.parametrize("in_place", [True, False])
def test_max_pool2d_cascade_windows_and_program_cache(device, in_place):
    # Read channels [32, 64) of a wide buffer, write the pools at 96, 128, 160; repeat with new buffers.
    n, h, w, c = 1, 10, 10, 32
    keep = []
    for it in range(3):
        torch.manual_seed(it)
        x = torch.randn(1, 1, n * h * w, 6 * c).bfloat16()
        z = x if in_place else torch.randn(1, 1, n * h * w, 6 * c).bfloat16()
        t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        o = t if in_place else ttnn.from_torch(z, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        keep += [t, o]  # keep the old buffers alive so that every iteration gets new addresses
        ttnn.max_pool2d_cascade(t, n, h, w, c, 5, 3, input_channel_offset=c, output_tensor=o, output_channel_offset=3 * c)
        if it == 0:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries
        y = ttnn.to_torch(o).float()
        assert torch.equal(y[..., : 3 * c], z[..., : 3 * c].float())
        for i, r in enumerate(_ref(x[..., c : 2 * c], n, h, w, c, 5, 3)):
            assert torch.equal(y[..., (3 + i) * c : (4 + i) * c], r), f"iteration {it} pool {i}"
        padded = o.cpu().to_torch_with_padded_shape()
        assert torch.all(padded[..., n * h * w :, 3 * c :] == 0)


def test_max_pool2d_cascade_rejects_bad_input(device):
    x = ttnn.from_torch(torch.zeros(1, 1, 100, 96).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(RuntimeError, match="must not overlap"):
        ttnn.max_pool2d_cascade(x, 1, 10, 10, 48, 5, 1, output_tensor=x, output_channel_offset=16)
    small = ttnn.from_torch(
        torch.zeros(1, 1, 100, 32).bfloat16(), layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((16, 32)), device=device
    )
    with pytest.raises(RuntimeError, match="32x32 tiles"):
        ttnn.max_pool2d_cascade(small, 1, 10, 10, 32, 5, 1)
