# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole


def _ref(x, n, h, w, c, s):
    t = x.reshape(n, h, w, c).repeat_interleave(s[0], 1).repeat_interleave(s[1], 2)
    return t.reshape(1, 1, n * h * s[0] * w * s[1], c)


@pytest.mark.parametrize(
    "n, h, w, c, s",
    [(1, 10, 10, 256, (2, 2)), (1, 20, 20, 128, (2, 2)), (1, 7, 7, 64, (2, 2)), (2, 5, 9, 32, (3, 2)), (1, 6, 11, 64, (1, 4)), (1, 6, 6, 288, (2, 2)), (1, 20, 20, 512, (2, 2))],
)
def test_upsample_tiled(device, n, h, w, c, s):
    torch.manual_seed(0)
    x = torch.randn(1, 1, n * h * w, c).bfloat16()
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(ttnn.upsample_tiled(t, n, h, w, list(s))), _ref(x, n, h, w, c, s))


@pytest.mark.parametrize("flat", ["1", "0"])
def test_upsample_tiled_windows_and_program_cache(device, monkeypatch, flat):
    monkeypatch.setenv("TT_UPSAMPLE_FLAT", flat)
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


@pytest.mark.parametrize("preallocated", [False, True])
def test_upsample_tiled_keeps_the_mesh_topology(device, monkeypatch, preallocated):
    labels = []
    for flat in ("1", "0"):
        monkeypatch.setenv("TT_UPSAMPLE_FLAT", flat)
        x = torch.randn(1, 1, 100, 32).bfloat16()
        mapper = ttnn.ShardTensorToMesh(device, dim=0)
        t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=mapper)
        o = None
        if preallocated:
            o = ttnn.from_torch(torch.zeros(1, 1, 400, 32).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
        y = ttnn.upsample_tiled(t, 1, 10, 10, [2, 2], output_tensor=o)
        labels.append(str(y.tensor_topology().placements()))
    assert "Shard" in labels[0] and labels[0] == labels[1]


def test_upsample_tiled_onto_itself(device):
    # Scale 1: the output may be the input; the flat op, which may split the work differently, leaves that alone.
    x = torch.randn(1, 1, 100, 64).bfloat16()
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.upsample_tiled(t, 1, 10, 10, [1, 1], output_tensor=t)
    assert torch.equal(ttnn.to_torch(t), x)


def test_upsample_tiled_too_large_for_one_step(device):
    # The output of a core does not fit in L1 at once on small grids: the op of its own does it row by row.
    torch.manual_seed(0)
    h, c = 80, 512
    x = torch.randn(1, 1, h * h, c).bfloat16()
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(ttnn.upsample_tiled(t, 1, h, h, [2, 2])), _ref(x, 1, h, h, c, (2, 2)))


@run_for_blackhole("the convs run as conv2d_flat")
@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
def test_upsample_tiled_between_convs(device):
    # A YOLO neck: conv, upsample into a concat buffer, conv from that buffer; one program, and nothing changes.
    torch.manual_seed(0)
    h, c = 10, 64

    def make(height, c_in, c_out, k):
        weight = ttnn.from_torch((torch.randn(c_out, c_in, k, k) / (c_in * k * k) ** 0.5).bfloat16(), ttnn.bfloat16)
        state = [weight, None]

        def run(x, **kwargs):
            y, state[:] = ttnn.conv2d(
                input_tensor=x,
                weight_tensor=state[0],
                device=device,
                in_channels=c_in,
                out_channels=c_out,
                batch_size=1,
                input_height=height,
                input_width=height,
                kernel_size=(k, k),
                padding=(k // 2, k // 2),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                return_weights_and_bias=True,
                **kwargs,
            )
            return y

        return run

    first, second = make(h, c, c, 3), make(2 * h, c + 32, c, 1)
    skip = torch.randn(1, 1, 4 * h * h, c + 32).bfloat16()

    def neck(x):
        cat = ttnn.from_torch(skip, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.synchronize_device(device)
        y = first(x)
        ttnn.upsample_tiled(y, 1, h, h, [2, 2], output_tensor=cat, output_channel_offset=32)
        return y, cat, second(cat)

    for it in range(3):
        x = torch.randn(1, 1, h * h, c).bfloat16()
        t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        alone = [ttnn.to_torch(o) for o in neck(t)]
        entries = device.num_program_cache_entries()
        with ttnn.conv2d_sequence():
            together = neck(t)
        assert device.num_program_cache_entries() == entries + (1 if it == 0 else 0)
        for a, b in zip(alone, together):
            assert torch.equal(a, ttnn.to_torch(b))
        assert torch.equal(alone[1][..., 32:], _ref(alone[0], 1, h, h, c, (2, 2)))
        assert torch.equal(alone[1][..., :32], skip[..., :32])
