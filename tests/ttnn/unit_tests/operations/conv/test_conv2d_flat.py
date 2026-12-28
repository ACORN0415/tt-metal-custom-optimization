# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# ttnn.conv2d running as ttnn::prim::conv2d_flat (1x1, or 3x3 with padding 1 and stride 1 or 2; TILE in and out,
# interleaved in DRAM or L1).

import itertools
import math
import os
import re
from contextlib import nullcontext

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = run_for_blackhole("conv2d_flat's kernels are for Blackhole")


@pytest.fixture
def device_params(request):
    return {"l1_small_size": 32768, **getattr(request, "param", {})}


SILU = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)


DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _to_device(x, device, memory_config=DRAM):
    return ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _allocate(device, rows, channels, memory_config=DRAM):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, channels]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
    )


class Conv:
    def __init__(self, device, h, w, c, k, stride=1, activation=SILU, bias=True, kernel=3, batch=1):
        self.device, self.h, self.w, self.c, self.k, self.stride, self.activation = device, h, w, c, k, stride, activation
        self.kernel, self.batch = kernel, batch
        self.weight = (torch.randn(k, c, kernel, kernel) / (kernel**2 * c) ** 0.5).bfloat16()
        self.bias = (torch.randn(1, 1, 1, k) * 0.1).bfloat16() if bias else None
        self.reset()

    def reset(self):
        self.tt_weight = ttnn.from_torch(self.weight, ttnn.bfloat16)
        self.tt_bias = ttnn.from_torch(self.bias, ttnn.bfloat16) if self.bias is not None else None

    def __call__(self, x, memory_config=DRAM, deallocate_activation=False, **kwargs):
        out, [self.tt_weight, self.tt_bias] = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.tt_weight,
            bias_tensor=self.tt_bias,
            device=self.device,
            in_channels=self.c,
            out_channels=self.k,
            batch_size=self.batch,
            input_height=self.h,
            input_width=self.w,
            kernel_size=(self.kernel, self.kernel),
            stride=(self.stride, self.stride),
            padding=(self.kernel // 2, self.kernel // 2),
            conv_config=ttnn.Conv2dConfig(
                activation=self.activation, deallocate_activation=deallocate_activation
            ),
            memory_config=memory_config,
            return_weights_and_bias=True,
            **kwargs,
        )
        return out

    def ran_flat(self):
        # The layout of the returned weights (3x3) or bias (1x1) tells.
        if self.kernel == 1:
            return self.tt_bias.shape[-2] == 32
        s = self.tt_weight.shape
        return len(s) == 4 and s[0] * s[1] == 9

    def golden(self, x):
        x = x.float().reshape(self.batch, self.h, self.w, self.c).permute(0, 3, 1, 2)
        bias = self.bias.float().flatten() if self.bias is not None else None
        y = torch.nn.functional.conv2d(x, self.weight.float(), bias, self.stride, self.kernel // 2)
        if self.activation is SILU:
            y = torch.nn.functional.silu(y)
        return y.permute(0, 2, 3, 1).reshape(1, 1, -1, self.k)


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.float().flatten(), b.float().flatten()]))[0, 1])


def _operations(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    graph = ttnn.graph.end_graph_capture()
    return out, [n["params"].get("name", "") for n in graph if n["node_type"] == "function_start"]


def _flat_steps(fn, *fields):
    # Of every program of flat convs that fn launches: some numbers of its Conv2dFlatSteps.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    programs = []
    for n in ttnn.graph.end_graph_capture():
        if n["node_type"] == "function_start" and n.get("arguments") and "Conv2dFlatParams(" in n["arguments"][0]:
            steps = re.findall(r"Conv2dFlatStep\(([\d, ]+)", n["arguments"][0])
            programs.append([tuple(int(step.split(", ")[i]) for i in fields) for step in steps])
    return out, programs


@pytest.mark.parametrize(
    "h, w, c, k, stride",
    [
        (40, 40, 64, 64, 1),
        (80, 80, 32, 32, 1),
        (20, 20, 128, 64, 1),
        (20, 20, 80, 80, 1),
        (10, 10, 256, 80, 1),
        (10, 10, 128, 128, 1),
        (160, 160, 16, 16, 1),
        (17, 23, 48, 24, 1),
        (1, 40, 32, 32, 1),
        (40, 2, 32, 32, 1),
        (5, 3, 32, 300, 1),
        (160, 160, 16, 32, 2),
        (40, 40, 64, 128, 2),
        (20, 20, 128, 256, 2),
        (6, 74, 48, 40, 2),
        (2, 2, 32, 32, 2),
        (66, 2, 32, 64, 2),
    ],
)
def test_flat_matches_golden(device, h, w, c, k, stride):
    torch.manual_seed(0)
    conv = Conv(device, h, w, c, k, stride)
    x = torch.randn(1, 1, h * w, c).bfloat16()
    y = ttnn.to_torch(conv(_to_device(x, device)))
    assert conv.ran_flat()
    assert _pcc(y, conv.golden(x)) > 0.999


@pytest.mark.parametrize("h, c, k, stride", [(40, 64, 64, 1), (20, 32, 80, 1), (40, 64, 128, 2), (80, 32, 64, 2)])
@pytest.mark.parametrize("residual", [False, True])
def test_flat_is_bit_identical_to_the_sharded_conv(device, monkeypatch, h, c, k, stride, residual):
    monkeypatch.setenv("TT_CONV_FLAT_SILU", "0")  # the sharded conv has the LLK's SiLU
    monkeypatch.setenv("TT_CONV_FLAT_FIDELITY", "4")  # and HiFi4
    monkeypatch.setenv("TT_CONV_FLAT_L1_ACC", "0")  # and adds the residual on the math engine
    torch.manual_seed(0)
    conv = Conv(device, h, h, c, k, stride)
    x = _to_device(torch.randn(1, 1, h * h, c), device)
    kwargs = {"residual_tensor": _to_device(torch.randn(1, 1, (h // stride) ** 2, k), device)} if residual else {}
    flat = ttnn.to_torch(conv(x, **kwargs))
    assert conv.ran_flat()
    monkeypatch.setenv("TT_CONV_FLAT", "0")
    conv.reset()
    sharded = ttnn.to_torch(conv(x, **kwargs))
    assert not conv.ran_flat()
    assert torch.equal(flat, sharded)


# Those of the LLK, unlike our SiLU, use all of the replay buffer, where the kernel keeps its MVMULs.
# Some go through DST by an address mode that the MVMULs use, too.
@pytest.mark.parametrize("h, c, k, kernel", [(40, 64, 128, 1), (20, 64, 256, 3), (40, 64, 64, 3)])
@pytest.mark.parametrize(
    "activation",
    [
        SILU,
        ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TANH, 0.0),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 1.0),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 0.0),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.RECIP),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.GTZ),
    ],
)
def test_flat_activation_is_bit_identical_to_the_unary_op(device, monkeypatch, h, c, k, kernel, activation):
    monkeypatch.setenv("TT_CONV_FLAT_SILU", "0")
    x = _to_device(torch.randn(1, 1, h * h, c, generator=torch.Generator().manual_seed(0)), device)
    outputs = []
    for fused in (None, activation):
        torch.manual_seed(1)
        conv = Conv(device, h, h, c, k, activation=fused, kernel=kernel)
        outputs.append(conv(x))
        assert conv.ran_flat()
    assert torch.equal(ttnn.to_torch(ttnn.unary_chain(outputs[0], [activation])), ttnn.to_torch(outputs[1]))


@pytest.mark.parametrize(
    "h, c, k, kernel",
    [
        (40, 64, 64, 3),
        (20, 32, 80, 3),
        (80, 16, 16, 3),
        (10, 128, 128, 1),
        (112, 1024, 32, 1),  # on 20 cores the activations of a core are read in chunks
    ],
)
@pytest.mark.parametrize("activation", [None, SILU, ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
def test_flat_residual_is_added_with_one_rounding(device, h, c, k, kernel, activation):
    # The packer adds the output to the residual in L1: the exact sum, rounded to nearest, ties to even.
    torch.manual_seed(0)
    conv = Conv(device, h, h, c, k, activation=activation, kernel=kernel)
    x, r = _to_device(torch.randn(1, 1, h * h, c), device), torch.randn(1, 1, h * h, k).bfloat16()
    y = ttnn.to_torch(conv(x))
    added = ttnn.to_torch(conv(x, residual_tensor=_to_device(r, device)))
    assert conv.kernel == 1 or conv.ran_flat()
    assert torch.equal(added, (y.float() + r.float()).bfloat16())


@pytest.mark.parametrize(
    "h, w, c, k, stride",
    [
        (80, 80, 16, 16, 1),
        (40, 40, 80, 80, 1),
        (10, 10, 256, 64, 1),
        (8, 8, 512, 32, 1),
        (7, 5, 48, 32, 1),
        (3, 100, 32, 64, 1),
        (100, 3, 32, 64, 1),
        (1, 64, 32, 32, 1),
        (70, 2, 32, 32, 1),
        (33, 17, 64, 96, 1),
        (20, 31, 32, 32, 1),
        (45, 33, 32, 256, 1),
        # On small grids the unpacker cannot count from one plane to the next in one step, or in two.
        (300, 290, 16, 16, 1),
        (400, 421, 32, 16, 1),
        (160, 160, 16, 32, 2),
        (80, 80, 32, 64, 2),
        (40, 40, 80, 128, 2),
        (20, 20, 128, 256, 2),
        (10, 6, 48, 32, 2),
        (6, 100, 32, 64, 2),
        (100, 2, 32, 64, 2),
        (2, 64, 32, 32, 2),
        (66, 34, 64, 96, 2),
        (38, 62, 512, 32, 2),
        (240, 200, 16, 32, 2),
    ],
)
def test_flat_planes_match_the_tilized_activations(device, monkeypatch, h, w, c, k, stride):
    torch.manual_seed(0)
    conv = Conv(device, h, w, c, k, stride=stride)
    # From another conv, whose bias is what the padding of the last tiles holds then.
    x = Conv(device, h, w, 32, c, kernel=1)(_to_device(torch.randn(1, 1, h * w, 32), device))
    y = ttnn.to_torch(conv(x))
    assert conv.ran_flat()
    monkeypatch.setenv("TT_CONV_FLAT_PLANES", "0")
    device.clear_program_cache()
    tilized = ttnn.to_torch(conv(x))
    if conv.ran_flat():
        assert torch.equal(tilized, y)
    else:  # it takes more L1, and the sharded conv rounds in another order
        assert torch.allclose(tilized.float(), y.float(), atol=0.1, rtol=0)


# Where only half of a tile's channels are in use, the other half is left out (or, on Wormhole, zeros are multiplied).
@pytest.mark.parametrize(
    "h, c, offset, k, stride, kernel",
    [
        (80, 16, 0, 16, 1, 3),
        (80, 16, 16, 16, 1, 3),
        (40, 80, 0, 80, 1, 3),
        (40, 64, 16, 48, 1, 3),
        (20, 48, 48, 80, 1, 3),
        (10, 80, 0, 144, 1, 3),
        (40, 16, 0, 48, 2, 3),
        (40, 64, 16, 80, 2, 3),
        (40, 80, 0, 80, 1, 1),
        (40, 48, 32, 80, 1, 1),
    ],
)
@pytest.mark.parametrize("config", ["default", "LoFi", "HiFi4", "throttled"])
def test_flat_half_tiles(device, h, c, offset, k, stride, kernel, config):
    torch.manual_seed(0)
    x = _to_device(torch.randn(1, 1, h * h, 128).bfloat16(), device)
    options = {
        "default": {},
        "LoFi": {"math_fidelity": ttnn.MathFidelity.LoFi},
        "HiFi4": {"math_fidelity": ttnn.MathFidelity.HiFi4},
        "throttled": {"math_fidelity": ttnn.MathFidelity.HiFi2, "throttle_level": ttnn.ThrottleLevel.LEVEL_5},
    }[config]
    kwargs = {"compute_config": ttnn.init_device_compute_kernel_config(device.arch(), **options)} if options else {}
    conv = Conv(device, h, h, c, k, stride, kernel=kernel)
    y = ttnn.to_torch(conv(x, input_channel_offset=offset, **kwargs))
    assert conv.ran_flat()
    # The same with whole tiles, whose other weights are 0.
    first = offset % 32
    whole = Conv(device, h, h, -(-(first + c) // 32) * 32, -(-k // 32) * 32, stride, kernel=kernel)
    whole.weight.zero_(), whole.bias.zero_()
    whole.weight[:k, first : first + c], whole.bias[..., :k] = conv.weight, conv.bias
    whole.reset()
    if config == "throttled":
        kwargs["compute_config"].throttle_level = ttnn.ThrottleLevel.NO_THROTTLE
    z = ttnn.to_torch(whole(x, input_channel_offset=offset - first, **kwargs))
    assert whole.ran_flat()
    assert torch.equal(z[..., :k], y) and torch.all(z[..., k:] == 0)


# The output is split between the cores by 16 pixels: the first or the last tile of a core may be half of one.
@pytest.mark.parametrize(
    "h, w, c, offset, k, stride, kernel",
    [
        (80, 40, 32, 0, 32, 1, 3),
        (40, 40, 64, 16, 80, 1, 3),
        (36, 30, 48, 0, 16, 1, 3),
        (20, 20, 80, 0, 64, 1, 3),
        (12, 7, 64, 32, 32, 1, 3),
        (3, 90, 32, 0, 128, 1, 3),
        (80, 80, 32, 0, 64, 2, 3),
        (40, 40, 48, 16, 128, 2, 3),
        (24, 18, 64, 0, 48, 2, 3),
        (40, 40, 96, 0, 64, 1, 1),
        (20, 20, 48, 0, 128, 1, 1),
        (31, 11, 64, 32, 80, 1, 1),
    ],
)
@pytest.mark.parametrize("residual_offset", [None, 0, 16])
@pytest.mark.parametrize(
    "activation, bias, fidelity",
    [
        (SILU, True, ttnn.MathFidelity.LoFi),
        (ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), False, ttnn.MathFidelity.HiFi2),
    ],
)
def test_flat_half_rows(
    device, monkeypatch, h, w, c, offset, k, stride, kernel, residual_offset, activation, bias, fidelity
):
    torch.manual_seed(0)
    x = _to_device(torch.randn(1, 1, h * w, 128).bfloat16(), device)
    kwargs = {"compute_config": ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fidelity)}
    pixels = (h // stride) * (w // stride)
    if residual_offset is not None:
        kwargs["residual_tensor"] = _to_device(torch.randn(1, 1, pixels, k + residual_offset).bfloat16(), device)
        kwargs["residual_channel_offset"] = residual_offset
    conv = Conv(device, h, w, c, k, stride, activation, bias, kernel)
    results = []
    for half_rows in "10":
        monkeypatch.setenv("TT_CONV_FLAT_HALF_ROWS", half_rows)
        device.clear_program_cache()
        # Whatever a core leaves in the other half of a tile would be seen.
        out = _to_device(torch.full((1, 1, pixels, k), 7.0), device)
        conv(x, input_channel_offset=offset, output_tensor=out, **kwargs)
        assert (kernel == 1 and not bias) or conv.ran_flat()
        results.append(ttnn.to_torch(out))
    assert torch.equal(*results)


@pytest.mark.parametrize("activation", [None, SILU, ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
@pytest.mark.parametrize("bias", [False, True])
def test_flat_activation_and_bias(device, activation, bias):
    torch.manual_seed(0)
    conv = Conv(device, 20, 20, 32, 64, 1, activation, bias)
    x = torch.randn(1, 1, 400, 32).bfloat16()
    y = ttnn.to_torch(conv(_to_device(x, device)))
    assert conv.ran_flat()
    golden = conv.golden(x)
    assert _pcc(y, golden if activation is None or activation is SILU else torch.relu(golden)) > 0.999


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("c, k, kernel", [(16, 32, 3), (64, 64, 3), (256, 64, 3), (512, 256, 1), (32, 32, 1)])
def test_flat_default_fidelity(device, monkeypatch, c, k, kernel, positive):
    # HiFi2 unless the caller asks for another one, and as exact as HiFi4 but for narrow 1x1 convs.
    torch.manual_seed(0)
    h = 10
    conv = Conv(device, h, h, c, k, activation=None, bias=False, kernel=kernel)
    x = torch.randn(1, 1, h * h, c)
    x = (torch.nn.functional.silu(x) if positive else x).bfloat16()
    golden = torch.nn.functional.conv2d(
        x.double().reshape(1, h, h, c).permute(0, 3, 1, 2), conv.weight.double(), padding=kernel // 2
    )
    golden = golden.permute(0, 2, 3, 1).reshape(1, 1, -1, k)

    def run(fidelity=None):
        config = (
            {"compute_config": ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fidelity)}
            if fidelity is not None
            else {}
        )
        return ttnn.to_torch(conv(_to_device(x, device), **config))

    def error(y):
        return float((y.double() - golden).pow(2).mean().sqrt() / golden.pow(2).mean().sqrt())

    default, hifi4 = run(), run(ttnn.MathFidelity.HiFi4)
    assert conv.kernel == 1 or conv.ran_flat()
    assert torch.equal(default, run(ttnn.MathFidelity.HiFi2))
    assert error(default) <= (1.05 * error(hifi4) if c * kernel**2 > 128 else 0.006)
    monkeypatch.setenv("TT_CONV_FLAT_FIDELITY", "4")
    assert torch.equal(run(), hifi4)


# With a residual SiLU runs on the math thread, without one on the pack thread.
@pytest.mark.parametrize("residual", [False, True])
def test_flat_silu_of_every_bfloat16(device, monkeypatch, residual):
    monkeypatch.setenv("TT_CONV_FLAT_FIDELITY", "4")  # HiFi2 leaves out the lowest bit of the activations
    x = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).double()
    x = torch.where((x.abs() <= 80) & (x.abs() >= 2.0**-120), x, 0.0)  # results are not denormal
    conv = Conv(device, 32, 64, 32, 32, kernel=1)
    conv.weight, conv.bias = torch.eye(32).reshape(32, 32, 1, 1).bfloat16(), torch.zeros(1, 1, 1, 32).bfloat16()
    conv.reset()
    zeros = _to_device(torch.zeros(1, 1, 2048, 32), device)
    y = conv(_to_device(x.reshape(1, 1, 2048, 32), device), **({"residual_tensor": zeros} if residual else {}))
    assert conv.ran_flat()
    golden = x * torch.sigmoid(x)
    ulp = 2.0 ** (golden.abs().clamp(min=2.0**-126).log2().floor() - 7)
    error = ((ttnn.to_torch(y).double().flatten() - golden) / ulp).abs()
    assert error.max() <= 2


@pytest.mark.parametrize("operation", ["min", "topk", "sort"])
def test_flat_silu_after_other_operations(device, operation):
    # These end with another LaneConfig in the SFPU of the cores they ran on.
    torch.manual_seed(0)
    conv = Conv(device, 40, 40, 64, 64)
    x = _to_device(torch.randn(1, 1, 1600, 64), device)
    expected = ttnn.to_torch(conv(x))
    grid = device.compute_with_storage_grid_size()
    other = _to_device(torch.randn(1, 1, 32 * grid.x * grid.y, 64), device)
    {"min": lambda: ttnn.min(other, dim=-1), "topk": lambda: ttnn.topk(other, 32), "sort": lambda: ttnn.sort(other)}[
        operation
    ]()
    assert torch.equal(ttnn.to_torch(conv(x)), expected)


@pytest.mark.parametrize("c, offset", [(32, 0), (32, 64), (64, 32), (16, 0), (16, 16), (48, 16), (48, 80), (96, 16)])
@pytest.mark.parametrize("stride", [1, 2])
def test_flat_input_window(device, c, offset, stride):
    # The channels around the window are inf: none of them may be used.
    torch.manual_seed(0)
    h, wide = 20, 128
    x = torch.randn(1, 1, h * h, c).bfloat16()
    t = torch.full((1, 1, h * h, wide), float("inf")).bfloat16()
    t[..., offset : offset + c] = x
    conv = Conv(device, h, h, c, 32, stride)
    y, ops = _operations(lambda: conv(_to_device(t, device), input_channel_offset=offset))
    assert conv.ran_flat() and not any("Slice" in o for o in ops)
    whole = Conv(device, h, h, c, 32, stride)
    whole.weight, whole.bias = conv.weight, conv.bias
    whole.reset()
    y = ttnn.to_torch(y)
    assert _pcc(y, conv.golden(x)) > 0.999
    if offset % 32 == 0:
        assert torch.equal(y, ttnn.to_torch(whole(_to_device(x, device))))


@pytest.mark.parametrize("c", [16, 32, 48, 64])
def test_flat_c2f_buffer_and_program_cache(device, c):
    # A YOLO C2f: input, residual and output are windows of one concat buffer.  Later rounds hit the program cache
    # with other buffer addresses.
    torch.manual_seed(0)
    h, n = 20, 2 if c % 32 == 0 else 1
    first, second = Conv(device, h, h, c, c), Conv(device, h, h, c, c)
    keep, entries = [], None
    for it in range(3):
        cat = torch.randn(1, 1, h * h, (2 + n) * c).bfloat16()
        t = _to_device(cat, device)
        keep += [t, _to_device(torch.zeros(1, 1, 32, 32 * (it + 1)), device)]
        expected = cat.float()
        for i in range(n):
            src, dst = (1 + i) * c, (2 + i) * c
            y = first(t, input_channel_offset=src)
            second(y, residual_tensor=t, residual_channel_offset=src, output_tensor=t, output_channel_offset=dst)
            assert first.ran_flat() and second.ran_flat()
            inner = first.golden(expected[..., src : src + c])
            expected[..., dst : dst + c] = second.golden(inner) + expected[..., src : src + c]
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries
        got = ttnn.to_torch(t).float()
        assert torch.equal(got[..., : 2 * c], cat[..., : 2 * c].float())
        for i in range(n):
            assert _pcc(got[..., (2 + i) * c : (3 + i) * c], expected[..., (2 + i) * c : (3 + i) * c]) > 0.999


@pytest.mark.parametrize("flat", ["0", "1"])
@pytest.mark.parametrize("h, w, c, k, stride", [(20, 20, 80, 144, 1), (24, 24, 32, 64, 2)])
def test_residual_is_added_behind_the_relu(device, monkeypatch, h, w, c, k, stride, flat):
    torch.manual_seed(0)
    monkeypatch.setenv("TT_CONV_FLAT", flat)
    conv = Conv(device, h, w, c, k, stride, ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    x = torch.randn(1, 1, h * w, c).bfloat16()
    residual = torch.randn(1, 1, h * w // stride**2, k).bfloat16()
    y = ttnn.to_torch(conv(_to_device(x, device), residual_tensor=_to_device(residual, device)))
    assert conv.ran_flat() == (flat == "1")
    assert _pcc(y, torch.relu(conv.golden(x)) + residual) > 0.999


def test_flat_residual_is_the_output(device):
    # y += conv(x), three times on new buffers.
    torch.manual_seed(0)
    conv = Conv(device, 20, 20, 32, 64)
    keep = []
    for _ in range(3):
        x, r = torch.randn(1, 1, 400, 32).bfloat16(), torch.randn(1, 1, 400, 64).bfloat16()
        tx, tr = _to_device(x, device), _to_device(r, device)
        keep += [tx, tr]
        conv(tx, residual_tensor=tr, output_tensor=tr)
        assert conv.ran_flat()
        assert _pcc(ttnn.to_torch(tr), conv.golden(x) + r.float()) > 0.999


@pytest.mark.parametrize(
    "h, c, k, stride, kernel, residual",
    [
        (20, 64, 64, 1, 3, True),
        (20, 64, 64, 1, 1, True),
        (40, 48, 64, 2, 3, True),
        (40, 128, 80, 1, 3, False),
        (10, 256, 64, 1, 1, False),
        (8, 32, 128, 1, 3, True),
    ],
)
def test_flat_in_either_memory(device, h, c, k, stride, kernel, residual):
    # Input, residual and output, each in DRAM or in L1: windows of wider tensors.  Each time the same comes out.
    if ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks < 4:
        pytest.skip("too few cores for tensors in L1")
    torch.manual_seed(0)
    conv = Conv(device, h, h, c, k, stride, kernel=kernel)
    rows, y_channels = h * h // stride**2, 32 + k + (32 if k % 32 == 0 else 0)
    x, r = torch.randn(1, 1, h * h, c + 64).bfloat16(), torch.randn(1, 1, rows, k + 16).bfloat16()
    expected = None
    for x_memory, r_memory, y_memory in itertools.product((DRAM, L1), (DRAM, L1) if residual else (DRAM,), (DRAM, L1)):
        t = _to_device(torch.ones(1, 1, rows, y_channels), device, y_memory)
        kwargs = dict(residual_tensor=_to_device(r, device, r_memory), residual_channel_offset=16) if residual else {}
        conv(
            _to_device(x, device, x_memory),
            input_channel_offset=32,
            output_tensor=t,
            output_channel_offset=32,
            **kwargs,
        )
        assert conv.ran_flat()
        y = ttnn.to_torch(t)
        assert torch.all(y[..., :32] == 1) and torch.all(y[..., 32 + k :] == 1)
        if expected is None:
            expected = y
            golden = conv.golden(x[..., 32 : 32 + c]) + (r[..., 16:].float() if residual else 0)
            assert _pcc(y[..., 32 : 32 + k], golden) > 0.999
        assert torch.equal(y, expected)


@pytest.mark.parametrize("in_sequence", [False, True])
def test_flat_deallocates_the_activation(device, in_sequence):
    # deallocate_activation is about tensors in L1, and not about those that the input is a window of.
    torch.manual_seed(0)
    conv = Conv(device, 20, 20, 32, 32)
    data = torch.randn(1, 1, 400, 64).bfloat16()
    with ttnn.conv2d_sequence() if in_sequence else nullcontext():
        in_l1, in_dram = _to_device(data[..., :32], device, L1), _to_device(data[..., :32], device)
        wide = _to_device(data, device, L1)
        a = conv(in_l1, L1, deallocate_activation=True)
        b = conv(in_dram, L1, deallocate_activation=True)
        c = conv(wide, L1, deallocate_activation=True, input_channel_offset=0)
    assert conv.ran_flat()
    assert not in_l1.is_allocated() and in_dram.is_allocated() and wide.is_allocated()
    y = ttnn.to_torch(a)
    assert _pcc(y, conv.golden(data[..., :32])) > 0.999
    assert torch.equal(y, ttnn.to_torch(b)) and torch.equal(y, ttnn.to_torch(c))


def test_flat_with_little_free_l1(device, monkeypatch):
    # The weights of all channels do not fit on a core next to what is in L1: more channel groups.
    torch.manual_seed(0)
    conv = Conv(device, 20, 20, 256, 256)
    x = _to_device(torch.randn(1, 1, 400, 256), device)
    GROUPS = 10  # its place in Conv2dFlatStep
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    if view.num_banks < 16:
        pytest.skip("too few cores for the weights")
    expected, [[(before,)]] = _flat_steps(lambda: conv(x), GROUPS)
    tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - 360 * 1024) // 2048
    filler = _allocate(device, 32 * tiles_per_bank, 32 * view.num_banks, L1)
    y, [[(after,)]] = _flat_steps(lambda: conv(x), GROUPS)
    assert conv.ran_flat() and after > before
    assert _pcc(ttnn.to_torch(y), ttnn.to_torch(expected)) > 0.999
    ttnn.deallocate(filler)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("planes", [False, True])
def test_flat_in_chunks(device, monkeypatch, planes, residual):
    # Little free L1: the activations of a core are tilized and multiplied a few tile rows at a time.  From planes, which
    # take less L1, they are multiplied so only when the output does not fit.
    monkeypatch.setenv("TT_CONV_FLAT_PLANES", str(int(planes)))
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    h = 80 if grid.x * grid.y <= 32 else 160
    conv = Conv(device, h, h, 64, 64)
    x, r = torch.randn(1, 1, h * h, 64).bfloat16(), torch.randn(1, 1, h * h, 64).bfloat16()
    tx = _to_device(x, device)
    kwargs = {"residual_tensor": _to_device(r, device)} if residual else {}
    whole = ttnn.to_torch(conv(tx, **kwargs))
    assert conv.ran_flat()
    assert _pcc(whole, conv.golden(x) + (r.float() if residual else 0)) > 0.999
    smaller_chunks = False
    for kb in range(1150, 1400, 10) if planes else range(500, 1300, 50):
        width = kb * 1024 // 2
        hog = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, grid.x * grid.y, width]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            device,
            ttnn.create_sharded_memory_config(
                (1, width),
                ttnn.CoreGrid(x=grid.x, y=grid.y),
                ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            ),
        )
        entries = device.num_program_cache_entries()
        try:
            y = ttnn.to_torch(conv(tx, **kwargs))
        except RuntimeError:
            break  # too little even for a chunk of one subblock, and for the sharded conv
        if not conv.ran_flat():
            break
        assert torch.equal(y, whole)
        smaller_chunks |= device.num_program_cache_entries() > entries  # the chunk size is part of the program
        hog.deallocate(True)
    assert smaller_chunks


def test_flat_large_image(device):
    # On small grids the activations of a core exceed its share of L1 without any other tensor around.
    torch.manual_seed(0)
    conv = Conv(device, 160, 160, 64, 64)
    x, r = torch.randn(1, 1, 160 * 160, 64).bfloat16(), torch.randn(1, 1, 160 * 160, 64).bfloat16()
    y = ttnn.to_torch(conv(_to_device(x, device), residual_tensor=_to_device(r, device)))
    assert conv.ran_flat()
    assert _pcc(y, conv.golden(x) + r.float()) > 0.999


def test_flat_leaves_l1_small_alone(device):
    # A cached pool keeps its reader indices in L1_SMALL.  Flat convs that want all of L1 run in between.
    torch.manual_seed(0)
    x = _to_device(torch.randn(1, 1, 20 * 20, 64), device)
    pool = lambda: ttnn.to_torch(
        ttnn.max_pool2d(
            x,
            batch_size=1,
            input_h=20,
            input_w=20,
            channels=64,
            kernel_size=[3, 3],
            stride=[1, 1],
            padding=[1, 1],
            dilation=[1, 1],
        )
    )
    before = pool()
    for h, w, c, k, stride in ((80, 80, 384, 32, 1), (90, 160, 96, 256, 1), (112, 112, 64, 128, 1), (160, 160, 64, 64, 1)):
        conv = Conv(device, h, w, c, k, stride)
        t = torch.randn(1, 1, h * w, c).bfloat16()
        assert _pcc(ttnn.to_torch(conv(_to_device(t, device))), conv.golden(t)) > 0.999
        assert torch.equal(pool(), before)


def test_flat_weights_fall_back(device, monkeypatch):
    # Weights prepared for the flat conv, then a call it cannot run: prepared again, same result.
    torch.manual_seed(0)
    for c, offset in ((32, None), (16, 16)):
        conv = Conv(device, 20, 20, c, 32)
        x = _to_device(torch.randn(1, 1, 400, 32), device)
        flat = ttnn.to_torch(conv(x, input_channel_offset=offset))
        assert conv.ran_flat()
        monkeypatch.setenv("TT_CONV_FLAT", "0")
        sharded = ttnn.to_torch(conv(x, input_channel_offset=offset))
        monkeypatch.delenv("TT_CONV_FLAT")
        assert not conv.ran_flat()
        assert _pcc(flat, sharded) > 0.9999


@pytest.mark.parametrize("tile", [ttnn.Tile((32, 16)), ttnn.Tile((32, 32), transpose_tile=True)])
def test_flat_weights_of_other_tiles(device, tile):
    # The matrix of a 1x1 conv as a matmul takes it, but not in the tiles that the flat conv reads.
    torch.manual_seed(0)
    conv = Conv(device, 32, 32, 64, 64, kernel=1, bias=False, activation=None)
    x = torch.randn(1, 1, 1024, 64).bfloat16()
    conv.tt_weight = ttnn.from_torch(
        conv.weight.reshape(64, 64).T.reshape(1, 1, 64, 64).contiguous(),
        ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=tile,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    y, ops = _operations(lambda: conv(_to_device(x, device)))
    assert _flat_programs(ops) == 0
    assert _pcc(ttnn.to_torch(y), conv.golden(x)) > 0.999


def test_windows_on_the_other_paths(device):
    # 1x1 conv: input and residual windows are sliced.
    torch.manual_seed(0)
    x, r = torch.randn(1, 1, 400, 96).bfloat16(), torch.randn(1, 1, 400, 128).bfloat16()
    w = torch.randn(32, 64, 1, 1).bfloat16()
    y = ttnn.conv2d(
        input_tensor=_to_device(x, device),
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
        device=device,
        in_channels=64,
        out_channels=32,
        batch_size=1,
        input_height=20,
        input_width=20,
        kernel_size=(1, 1),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        residual_tensor=_to_device(r, device),
        input_channel_offset=32,
        residual_channel_offset=64,
    )
    golden = x[..., 32:].float() @ w.float().reshape(32, 64).T + r[..., 64:96].float()
    assert _pcc(ttnn.to_torch(y), golden) > 0.999
    with pytest.raises(RuntimeError, match="input_channel_offset"):
        Conv(device, 20, 20, 64, 32)(_to_device(x, device), input_channel_offset=64)


@pytest.mark.parametrize(
    "h, w, c, k, batch",
    [(80, 80, 32, 32, 1), (40, 40, 192, 64, 1), (20, 20, 384, 128, 1), (10, 10, 512, 256, 1), (20, 20, 80, 80, 1),
     (10, 10, 48, 300, 1), (7, 9, 16, 24, 3), (160, 160, 32, 16, 1)],
)
@pytest.mark.parametrize("residual", [False, True])
def test_flat_1x1(device, monkeypatch, h, w, c, k, batch, residual):
    torch.manual_seed(0)
    conv = Conv(device, h, w, c, k, kernel=1, batch=batch)
    x, r = torch.randn(1, 1, batch * h * w, c).bfloat16(), torch.randn(1, 1, batch * h * w, k).bfloat16()
    kwargs = {"residual_tensor": _to_device(r, device)} if residual else {}
    tx = _to_device(x, device)
    y, ops = _operations(lambda: conv(tx, **kwargs))
    y = ttnn.to_torch(y)
    assert conv.ran_flat() and any("Conv2dFlat" in o for o in ops)
    assert _pcc(y, conv.golden(x) + (r.float() if residual else 0)) > 0.999
    # With the weights and bias it returned: again, then as a matmul.
    assert torch.equal(ttnn.to_torch(conv(tx, **kwargs)), y)
    monkeypatch.setenv("TT_CONV_FLAT", "0")
    z, ops = _operations(lambda: conv(tx, **kwargs))
    assert not any("Conv2dFlat" in o for o in ops)
    assert _pcc(ttnn.to_torch(z), y) > 0.9999


@pytest.mark.parametrize("ct, kt, flat", [(1, 257, False), (1, 256, True), (1, 255, True), (255, 1, True), (256, 1, True)])
def test_flat_1x1_with_very_many_channels(device, ct, kt, flat):
    # The NoC counts up to 255 reads for a transaction id, and the weights of 257 output tile columns, a prime number,
    # cannot be split between channel groups.
    torch.manual_seed(0)
    conv = Conv(device, 8, 80, ct * 32, kt * 32, 1, kernel=1)  # the core that sends the weights has work, too
    x = torch.randn(1, 1, 640, ct * 32).bfloat16()
    y, ops = _operations(lambda: conv(_to_device(x, device)))
    assert any("Conv2dFlat" in o for o in ops) == flat
    assert _pcc(ttnn.to_torch(y), conv.golden(x)) > (0.999 if ct == 1 else 0.99)


def test_flat_1x1_windows(device):
    torch.manual_seed(0)
    keep, entries = [], None
    conv = Conv(device, 20, 20, 64, 32, kernel=1)
    for it in range(3):
        cat = torch.randn(1, 1, 400, 224).bfloat16()
        t = _to_device(cat, device)
        keep += [t, _to_device(torch.zeros(1, 1, 32, 32 * (it + 1)), device)]
        conv(t, input_channel_offset=32, residual_tensor=t, residual_channel_offset=112, output_tensor=t,
             output_channel_offset=160)
        assert conv.ran_flat()
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries
        got, x = ttnn.to_torch(t).float(), cat.float()
        assert torch.equal(got[..., :160], x[..., :160]) and torch.equal(got[..., 192:], x[..., 192:])
        assert _pcc(got[..., 160:192], conv.golden(x[..., 32:96]) + x[..., 112:144]) > 0.999


def test_flat_program_cache_with_other_weights(device):
    # Two convs of one shape share a program; every tensor is at another address in every round.
    torch.manual_seed(0)
    convs = [Conv(device, 20, 20, 32, 64), Conv(device, 20, 20, 32, 64)]
    keep, entries = [], None
    for _ in range(3):
        for conv in convs:
            x, r = torch.randn(1, 1, 400, 32).bfloat16(), torch.randn(1, 1, 400, 64).bfloat16()
            tx, tr = _to_device(x, device), _to_device(r, device)
            keep += [tx, tr, conv(tx, residual_tensor=tr)]
            assert conv.ran_flat()
            assert _pcc(ttnn.to_torch(keep[-1]), conv.golden(x) + r.float()) > 0.999
            if entries is None:
                entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize(
    "change",
    [
        {"dilation": (2, 2)},
        {"padding": (0, 0)},
        {"padding": (1, 0)},
        {"stride": (2, 2), "input_height": 19},
        {"stride": (2, 1)},
        {"groups": 2},
        {"in_channels": 24},
        {"batch_size": 2},
    ],
)
def test_convs_it_does_not_cover(device, change):
    torch.manual_seed(0)
    p = dict(in_channels=32, out_channels=32, batch_size=1, input_height=20, input_width=20, kernel_size=(3, 3))
    p |= dict(stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1) | change
    n, h, w, c = p["batch_size"], p["input_height"], p["input_width"], p["in_channels"]
    weight = (torch.randn(32, c // p["groups"], 3, 3) / 17).bfloat16()
    x = torch.randn(1, 1, n * h * w, c).bfloat16()
    y, [tt_weight, _] = ttnn.conv2d(
        input_tensor=_to_device(x, device),
        weight_tensor=ttnn.from_torch(weight, ttnn.bfloat16),
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        return_weights_and_bias=True,
        **p,
    )
    assert tt_weight.shape[0] * tt_weight.shape[1] != 9
    golden = torch.nn.functional.conv2d(
        x.float().reshape(n, h, w, c).permute(0, 3, 1, 2), weight.float(), None, p["stride"], p["padding"], p["dilation"], p["groups"]
    ).permute(0, 2, 3, 1)
    assert _pcc(ttnn.to_torch(y).reshape(golden.shape), golden) > 0.999


def test_misuse_is_rejected(device):
    x = _to_device(torch.randn(1, 1, 400, 64), device)
    conv = Conv(device, 20, 20, 32, 32)
    conv(x, input_channel_offset=0)
    other = Conv(device, 20, 20, 64, 32)
    other.tt_weight, other.tt_bias = conv.tt_weight, conv.tt_bias
    with pytest.raises(RuntimeError, match="prepared for a different conv"):
        other(x)
    # Whole tiles are written: channels 48..63 would be lost.
    with pytest.raises(RuntimeError, match="output_tensor"):
        Conv(device, 20, 20, 32, 16)(x, input_channel_offset=0, output_tensor=x, output_channel_offset=32)


def _flat_programs(operations):
    return sum("Conv2dFlat" in o for o in operations)


def _c2f(device, c, n, memory_config=DRAM):
    # The convs of a YOLO C2f block, writing into one buffer.
    h = 20
    head = Conv(device, h, h, 2 * c, 2 * c, kernel=1)
    inner = [(Conv(device, h, h, c, c), Conv(device, h, h, c, c)) for _ in range(n)]
    tail = Conv(device, h, h, (2 + n) * c, 2 * c, kernel=1)

    def run(x):
        cat = _allocate(device, h * h, (2 + n) * c, memory_config)
        head(x, output_tensor=cat)
        for i, (first, second) in enumerate(inner):
            src = (1 + i) * c
            y = first(cat, memory_config, input_channel_offset=src)
            second(y, residual_tensor=cat, residual_channel_offset=src, output_tensor=cat, output_channel_offset=src + c)
        return tail(cat, memory_config)

    return run


@pytest.mark.parametrize("c, n", [(16, 1), (32, 2), (64, 3), (32, 7)])
@pytest.mark.parametrize("memory_config", [DRAM, L1], ids=["dram", "l1"])
def test_sequence_c2f(device, c, n, memory_config):
    torch.manual_seed(0)
    if memory_config is L1 and ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks < 4:
        pytest.skip("too few cores for tensors in L1")
    block = _c2f(device, c, n, memory_config)
    keep, entries = [], None
    for it in range(3):
        x = _to_device(torch.randn(1, 1, 400, 2 * c), device, memory_config)
        alone = ttnn.to_torch(block(x))
        with ttnn.conv2d_sequence():
            keep.append(block(x))
        keep += [x, _to_device(torch.zeros(1, 1, 32, 32 * (it + 1)), device)]
        assert torch.equal(ttnn.to_torch(keep[-3]), alone)
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries
    with ttnn.conv2d_sequence():
        _, ops = _operations(lambda: (block(x), ttnn.synchronize_device(device), ttnn.to_torch(x)))
    assert _flat_programs(ops) == 1


def test_sequence_frees_dram_when_it_runs_out(device):
    # The convs collected so far keep their inputs and outputs, also those the caller has dropped.
    torch.manual_seed(0)
    conv = Conv(device, 32, 32, 64, 64, kernel=1)
    x = _to_device(torch.randn(1, 1, 1024, 64), device)

    def chain():
        y = x
        for _ in range(12):
            y = conv(y)
        return y

    expected = ttnn.to_torch(chain())  # also prepares the weights
    free = lambda: ttnn.get_memory_view(device, ttnn.BufferType.DRAM).largest_contiguous_bytes_free_per_bank
    before = free()
    y = conv(x)
    size = before - free()
    ttnn.deallocate(y)
    # Leave room for four tensors.
    banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    tiles_per_bank = (free() - 4 * size) // 2048
    filler = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * banks]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    assert size > 0 and free() < 5 * size
    with ttnn.conv2d_sequence():
        y = chain()
    assert torch.equal(ttnn.to_torch(y), expected)
    ttnn.deallocate(filler)


def test_sequence_frees_l1_when_it_runs_out(device):
    # The same in L1, where the program itself needs room, too.
    torch.manual_seed(0)
    h, c = 64, 128
    conv = Conv(device, h, h, c, c, kernel=1)
    x = _to_device(torch.randn(1, 1, h * h, c), device)

    def chain(memory_config=L1):
        y = x
        for _ in range(12):
            y = conv(y, memory_config)
        return y

    expected = ttnn.to_torch(chain(DRAM))
    free = lambda: ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    before = free()
    y = conv(x, L1)
    size = before - free()
    ttnn.deallocate(y)
    if size > before // 16:
        pytest.skip("too few cores for tensors of this size")
    # Leave more and more room for tensors besides that for the programs.
    banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    programs = []
    for tensors in (before * 3 // 4 // size + 2, before * 3 // 4 // size + 4, before // size):
        tiles_per_bank = max(0, before - tensors * size) // 2048
        filler = _allocate(device, 32 * tiles_per_bank, 32 * banks, L1) if tiles_per_bank > 0 else None

        def run():
            with ttnn.conv2d_sequence():
                return chain()

        y, ops = _operations(run)
        assert conv.ran_flat() and torch.equal(ttnn.to_torch(y), expected)
        programs.append(_flat_programs(ops))
        ttnn.deallocate(y)
        if filler is not None:
            ttnn.deallocate(filler)
    assert programs[0] > programs[-1] and programs == sorted(programs, reverse=True)
    assert free() == before


def _tensors_in_l1(fn):
    # How many tensors were allocated in L1 meanwhile.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    graph = ttnn.graph.end_graph_capture()
    return out, sum(n["node_type"] == "buffer_allocate" and n["params"]["type"] == "L1" for n in graph)


@pytest.mark.parametrize("convs", [3, 60])
def test_sequence_puts_dropped_tensors_in_l1(device, monkeypatch, convs):
    # Those between the convs of a chain, which nobody can read: not the input, nor the output.
    torch.manual_seed(0)
    layers = [Conv(device, 16, 16, 32, 32, kernel=k) for k in (3, 1, 3)]
    x = _to_device(torch.randn(1, 1, 256, 32), device)

    def chain(moved, held=None):
        def run():
            with ttnn.conv2d_sequence():
                y = x
                for i in range(convs):
                    y = layers[i % 3](y)
                    if i == held:
                        kept.append(y)
                return y

        kept = []
        monkeypatch.setenv("TT_CONV_FLAT_L1", str(int(moved)))
        y, in_l1 = _tensors_in_l1(run)
        assert y.memory_config() == DRAM and all(t.memory_config() == DRAM for t in kept)
        return [ttnn.to_torch(t) for t in (y, *kept)], in_l1

    free = lambda: ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_free_per_bank
    [expected, middle], in_l1 = chain(False, held=1)
    assert in_l1 == 0 and all(conv.ran_flat() for conv in layers)
    before = free()
    [y], in_l1 = chain(True)
    # In the long one, some convs run while their last output is still in the caller's hands.
    assert torch.equal(y, expected) and (in_l1 == 2 if convs == 3 else convs - 4 <= in_l1 < convs)
    # The caller has one of them after all.
    [y, kept], fewer = chain(True, held=1)
    assert torch.equal(y, expected) and torch.equal(kept, middle) and fewer == in_l1 - 1
    assert free() == before


def _places(fn):
    # Of every program of flat convs that fn launches: the face_rows_per_core of its tensors.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    params = [
        n["arguments"][0]
        for n in ttnn.graph.end_graph_capture()
        if n["node_type"] == "function_start" and n.get("arguments") and "Conv2dFlatParams(" in n["arguments"][0]
    ]
    return out, [[int(rows) for rows in re.findall(r"\d+", p[p.rindex("{") :])] for p in params]


def test_sequence_chooses_other_groups(device, monkeypatch):
    # A conv with many weights after one with little work: more groups, so that more cores send them.
    GROUPS = 10
    torch.manual_seed(0)
    monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", "0")
    first, x = Conv(device, 8, 8, 32, 32, kernel=1), _to_device(torch.randn(1, 1, 64, 32), device)
    more = []
    for h, w, c, k, stride in [(40, 40, 64, 128, 2), (20, 20, 64, 128, 2), (20, 20, 32, 256, 1)]:
        second, y = Conv(device, h, w, c, k, stride), _to_device(torch.randn(1, 1, h * w, c), device)

        def convs():
            return first(x), second(y)

        def sequence():
            with ttnn.conv2d_sequence():
                return convs()

        expected = [ttnn.to_torch(t) for t in convs()]  # prepares the weights
        _, [[_], [(alone,)]] = _flat_steps(convs, GROUPS)
        out, [[_, (after_first,)]] = _flat_steps(sequence, GROUPS)
        assert all(torch.equal(ttnn.to_torch(t), e) for t, e in zip(out, expected))
        assert first.ran_flat() and second.ran_flat()
        more.append(after_first - alone)
    grid = device.compute_with_storage_grid_size()
    assert min(more) >= 0 and (max(more) > 0 or grid.x * grid.y == 1)


def test_sequence_follows_views(device, monkeypatch):
    # A step may start before all cores have finished the one before, but not before what it reads is there.  That may
    # have another name: a program for tensors that are not the same memory is not good for those that are.
    monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", "0")
    torch.manual_seed(0)
    h, w, c = 32, 32, 64
    first, second = Conv(device, h, w, c, c), Conv(device, h, w, c, c, kernel=1)
    flat, wide = Conv(device, 2 * h, w, c // 2, c, kernel=1), Conv(device, h // 2, w, 2 * c, c, kernel=1)
    x, other = (_to_device(torch.randn(1, 1, h * w, c), device) for _ in range(2))

    def convs(conv, source):
        y = first(x)
        views = {
            "other": lambda: other,
            "same": lambda: y,
            "view": lambda: ttnn.reshape(ttnn.reshape(y, (1, h, w, c)), (1, 1, h * w, c)),
            "width": lambda: ttnn.experimental.view(y, (1, 1, conv.h * conv.w, conv.c)),
        }
        return y, conv(views[source]())

    seen = set()
    calls = [(second, source) for source in ("other", "view", "same", "other", "view")]
    for conv, source in calls + [(flat, "width"), (wide, "width")]:
        expected = [ttnn.to_torch(t) for t in convs(conv, source)]
        entries = device.num_program_cache_entries()
        with ttnn.conv2d_sequence():
            out = convs(conv, source)
        assert all(torch.equal(ttnn.to_torch(t), e) for t, e in zip(out, expected)), source
        assert (device.num_program_cache_entries() > entries) == ((conv, source) not in seen), source
        seen.add((conv, source))


@pytest.mark.parametrize("memory_config", [DRAM, L1], ids=["dram", "l1"])
@pytest.mark.parametrize("h, w, c", [(20, 20, 64), (16, 8, 32), (40, 40, 32), (12, 28, 96)])
def test_sequence_leaves_tensors_on_the_cores_that_write_them(device, monkeypatch, h, w, c, memory_config):
    # Tensors between the convs, read as a whole, in windows (of whole tiles and not), as a residual, by convs that are
    # divided between the cores in other ways than those that wrote them, with a stride and by an upsample.
    if ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks < 4:
        pytest.skip("too few cores for the tensors in L1")
    torch.manual_seed(0)
    rows, channels = h * w, 2 * c + 3 * 32
    first, one = Conv(device, h, w, c, c), Conv(device, h, w, c, 2 * c, kernel=1)
    half, again = Conv(device, h, w, 16, 32), Conv(device, h, w, 32, 32)
    down, small = Conv(device, h, w, 2 * c, 2 * c, 2), Conv(device, h // 2, w // 2, 2 * c, 32)
    last = Conv(device, h, w, channels, 64, kernel=1)
    x = _to_device(torch.randn(1, 1, rows, c), device)
    kept = []

    def convs():
        cat = _allocate(device, rows, channels, memory_config)
        y = first(x, memory_config)
        y = first(y, memory_config, residual_tensor=y)
        one(y, output_tensor=cat)
        z = half(y, memory_config, input_channel_offset=16)
        again(z, residual_tensor=z, output_tensor=cat, output_channel_offset=2 * c)
        z = small(down(cat, memory_config, input_channel_offset=0), memory_config)
        ttnn.upsample_tiled(z, 1, h // 2, w // 2, [2, 2], channels=32, output_tensor=cat, output_channel_offset=2 * c + 32)
        z = again(cat, memory_config, input_channel_offset=2 * c)
        again(z, residual_tensor=cat, residual_channel_offset=2 * c + 32, output_tensor=cat, output_channel_offset=2 * c + 64)
        if keep:
            kept.append(y)
        return last(cat)

    def run():
        with ttnn.conv2d_sequence():
            return convs()  # whose variables are gone before the block ends

    keep = True
    monkeypatch.setenv("TT_CONV_FLAT_L1", "0")
    expected, middle = ttnn.to_torch(run()), ttnn.to_torch(kept.pop())  # prepares the weights
    monkeypatch.setenv("TT_CONV_FLAT_L1", "1")
    for on, keep in (("0", False), ("1", False), ("1", True), ("1", False)):
        monkeypatch.setenv("TT_CONV_FLAT_PLACES", on)
        y, places = _places(run)
        assert torch.equal(ttnn.to_torch(y), expected)
        assert all(torch.equal(ttnn.to_torch(t), middle) for t in kept)  # so it is not one of them
        kept.clear()
        assert any(map(any, places)) == (on == "1") and places[0][0] == 0  # the input
    assert all(conv.ran_flat() for conv in (first, one, half, again, down, small, last))


@pytest.mark.parametrize("change", [None, "view", "contents", "in place", "little L1"])
def test_sequence_leaves_other_tensors_in_dram(device, monkeypatch, change):
    # Two convs write a buffer, a third one reads it, and the caller drops it.  None: so it can be in L1.
    torch.manual_seed(0)
    first, last = Conv(device, 16, 16, 32, 32), Conv(device, 16, 16, 64, 32)
    x, data = _to_device(torch.randn(1, 1, 256, 32), device), torch.randn(1, 1, 256, 64).bfloat16()

    def run(moved):
        monkeypatch.setenv("TT_CONV_FLAT_L1", str(int(moved)))
        buffers = [_to_device(data, device)]
        view = ttnn.view(buffers[0], [1, 2, 128, 64]) if change == "view" else None

        def convs():
            with ttnn.conv2d_sequence():
                if change == "in place":
                    # What it adds to is what was there.
                    first(x, output_tensor=buffers[0], residual_tensor=buffers[0])
                else:
                    first(x, output_tensor=buffers[0])
                if change != "contents":
                    first(x, output_tensor=buffers[0], output_channel_offset=32)
                y = last(buffers[0])
                buffers.clear()
                return y

        y, in_l1 = _tensors_in_l1(convs)
        assert first.ran_flat() and last.ran_flat()
        return [ttnn.to_torch(t) for t in (y, view) if t is not None], in_l1

    filler = None
    if change == "little L1":
        l1 = ttnn.get_memory_view(device, ttnn.BufferType.L1)
        filler = _allocate(device, 32 * (l1.total_bytes_per_bank * 11 // 20 // 2048), 32 * l1.num_banks, L1)
    expected, in_l1 = run(False)
    assert in_l1 == 0
    y, in_l1 = run(True)
    assert all(torch.equal(a, b) for a, b in zip(y, expected))
    assert in_l1 == (1 if change is None else 0)
    if filler is not None:
        ttnn.deallocate(filler)


def test_sequence_moves_a_quarter_of_l1(device, monkeypatch):
    # Which tensors it puts there depends on the convs only, not on what the caller has in L1: otherwise the programs
    # would be others than in the run before, and a trace could not be captured.
    monkeypatch.setenv("TT_CONV_FLAT_L1", "1")
    torch.manual_seed(0)
    l1 = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    # 20 tensors between the convs, each of up to a twentieth of L1.
    size = int((l1.total_bytes_per_bank // 20 // 2048 * l1.num_banks / 128) ** 0.5)
    conv = Conv(device, 32 * size, 32 * size, 128, 128, kernel=1)
    x = _to_device(torch.randn(1, 1, (32 * size) ** 2, 128), device)

    def chain():
        with ttnn.conv2d_sequence():
            y = x
            for _ in range(21):
                y = conv(y)
            return y

    y, in_l1 = _tensors_in_l1(chain)
    expected, entries = ttnn.to_torch(y), device.num_program_cache_entries()
    assert conv.ran_flat() and 5 <= in_l1 < 20
    for part in (0.05, 0.2):
        filler = _allocate(device, 32 * int(l1.total_bytes_per_bank * part / 2048), 32 * l1.num_banks, L1)
        y, others = _tensors_in_l1(chain)
        assert torch.equal(ttnn.to_torch(y), expected) and others == in_l1
        assert device.num_program_cache_entries() == entries
        ttnn.deallocate(filler)
    # A capture that allocates nothing reports the same.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    chain()
    graph = ttnn.graph.end_graph_capture()
    assert sum(n["node_type"] == "buffer_allocate" and n["params"]["type"] == "L1" for n in graph) == in_l1


def test_sequence_leaves_the_top_of_l1(device, monkeypatch):
    # In a long sequence some tensors that it put into L1 wait there for their convs while the caller goes on.  They
    # must not push the caller's own output down.
    monkeypatch.setenv("TT_CONV_FLAT_L1", "1")
    torch.manual_seed(0)
    # Convs of many kinds, so that a program holds only some, and an output that does not fit where the tensors of a
    # program were: they take one to three pages per bank.
    size = 32 * math.ceil((70 * ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks / 32) ** 0.5)
    channels = [32, 160, 64, 192, 96, 128]
    small = [Conv(device, 16, 16, channels[i % 6], channels[(i + 1) % 6], kernel=3 - i // 6 * 2) for i in range(12)]
    large = Conv(device, size, size, 32, 32, kernel=1)
    x = _to_device(torch.randn(1, 1, 256, 32), device)
    x_large = _to_device(torch.randn(1, 1, size**2, 32), device)
    out = large(x_large, memory_config=L1)
    top, expected = out.buffer_address(), ttnn.to_torch(out)
    ttnn.deallocate(out)

    def convs():
        with ttnn.conv2d_sequence():
            y = x
            for i in range(80):
                y = small[i % 12](y)
            return y, large(x_large, memory_config=L1)

    [_, out], in_l1 = _tensors_in_l1(convs)
    assert all(conv.ran_flat() for conv in (*small, large)) and in_l1 > 40
    assert out.buffer_address() == top and torch.equal(ttnn.to_torch(out), expected)


def test_sequence_in_chunks(device):
    # With little free L1 a core holds only some of its input at a time.  While it is still multiplying the last of them
    # it must not get the weights of the step after the next one yet: they go where those of this one are.
    torch.manual_seed(0)
    h, c = 96, 256
    convs = [Conv(device, h, h, c, c, kernel=1) for _ in range(5)]
    x = _to_device(torch.randn(1, 1, h * h, c), device)

    def chain():
        y = x
        for conv in convs:
            y = conv(y)
        return y

    expected = ttnn.to_torch(chain())
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    for free_kb in (900, 700, 500, 400):
        tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - free_kb * 1024) // 2048
        filler = _allocate(device, 32 * tiles_per_bank, 32 * view.num_banks, L1)

        with ttnn.conv2d_sequence():
            y = chain()
        assert all(conv.ran_flat() for conv in convs) and torch.equal(ttnn.to_torch(y), expected)
        ttnn.deallocate(filler)
        ttnn.deallocate(y)


def test_sequence_makes_room_for_a_step(device):
    # An upsample that only just fits, behind convs that hold tensors in L1 which the caller has dropped.
    torch.manual_seed(0)
    conv, h, c = Conv(device, 32, 32, 64, 64, kernel=1), 40, 512
    x, image = _to_device(torch.randn(1, 1, 1024, 64), device), _to_device(torch.randn(1, 1, h * h, c), device)
    expected = ttnn.to_torch(conv(conv(conv(x))))
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    if view.num_banks < 4:
        pytest.skip("too few cores for this image")

    def upsample(free_tiles, before=lambda: None):
        tiles_per_bank = view.largest_contiguous_bytes_free_per_bank // 2048 - free_tiles
        filler = _allocate(device, 32 * tiles_per_bank, 32 * view.num_banks, L1)

        def run():
            with ttnn.conv2d_sequence():
                y = before()
                return y, ttnn.upsample_tiled(image, 1, h, h, [2, 2])

        (y, big), ops = _operations(run)
        ttnn.deallocate(filler)
        return y, ttnn.to_torch(big), any("Conv2dFlat" in o for o in ops), any("UpsampleTiled" in o for o in ops)

    # (The other upsample needs less, but not nothing either.)
    fits, does_not = 2 * view.largest_contiguous_bytes_free_per_bank // 2048 // 3, 170
    _, golden, flat, other = upsample(fits)
    if not flat or upsample(does_not)[2]:
        pytest.skip("not the number of cores for this image")
    assert not other
    while fits - does_not > 1:
        middle = (fits + does_not) // 2
        fits, does_not = (middle, does_not) if upsample(middle)[2] else (fits, middle)
    y, big, flat, other = upsample(fits, lambda: conv(conv(conv(x, L1), L1)))
    assert conv.ran_flat() and flat and not other
    assert torch.equal(ttnn.to_torch(y), expected) and torch.equal(big, golden)


def test_sequence_and_reallocate(device):
    # The sequence has a reference to the tensor, with which ttnn.move would leave it where it is.
    torch.manual_seed(0)
    conv = Conv(device, 20, 20, 32, 32)
    x = _to_device(torch.randn(1, 1, 400, 32), device)
    expected = ttnn.to_torch(conv(x))
    with ttnn.conv2d_sequence():
        above = _allocate(device, 400, 320, L1)
        y = conv(x, L1)
        address = y.buffer_address()
        ttnn.deallocate(above)
        y = ttnn.reallocate(y)
        assert y.buffer_address() > address
        z = ttnn.reallocate(conv(x, L1), DRAM)
        assert z.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert torch.equal(ttnn.to_torch(y), expected) and torch.equal(ttnn.to_torch(z), expected)


def test_sequence_of_different_convs(device):
    # Strides, sizes, channel splits, with and without bias and activation; more kinds than one program holds.
    torch.manual_seed(0)
    convs = [
        Conv(device, 40, 40, 32, 64, 2),
        *(Conv(device, 20, 20, 64, 64, 1, a, b, k) for k in (3, 1) for a in (SILU, RELU, None) for b in (True, False)),
        Conv(device, 20, 20, 64, 128, 2, None),
        Conv(device, 10, 10, 128, 128, 1, None),
        Conv(device, 10, 10, 128, 256, kernel=1, bias=True),
        Conv(device, 10, 10, 256, 80, 1, SILU, False),
        Conv(device, 10, 10, 80, 32),
        Conv(device, 10, 10, 32, 300, kernel=1),
    ]

    def run(x):
        outputs = []
        for conv in convs:
            x = conv(x)
            outputs.append(x)
        return outputs

    x = _to_device(torch.randn(1, 1, 1600, 32), device)
    alone = [ttnn.to_torch(y) for y in run(x)]
    for _ in range(2):
        with ttnn.conv2d_sequence():
            outputs, ops = _operations(lambda: [run(x), ttnn.to_torch(x)][0])
        assert 1 < _flat_programs(ops) < len(convs)
        for a, b in zip(alone, outputs):
            assert torch.equal(a, ttnn.to_torch(b))


def test_sequence_in_both_memories(device):
    # Convs and an upsample that go from one memory to the other, and side by side ones that use the same tensors.
    torch.manual_seed(0)
    h, c = 20, 64
    chain = [Conv(device, h, h, c, c, kernel=k) for k in (3, 1, 3, 3)]
    up, heads = Conv(device, 2 * h, 2 * h, c, c), [Conv(device, h, h, c, 32, kernel=k) for k in (1, 3, 1)]

    def run(x, memories):
        memories = iter(memories)
        for i, conv in enumerate(chain):
            x = conv(x, next(memories), **(dict(residual_tensor=x) if i % 2 == 1 else {}))
        big = ttnn.upsample_tiled(x, 1, h, h, [2, 2], memory_config=next(memories))
        return [up(big, next(memories))] + [head(x, next(memories)) for head in heads]

    data = torch.randn(1, 1, h * h, c)
    expected = [ttnn.to_torch(y) for y in run(_to_device(data, device), [DRAM] * 9)]
    for bits in (0b111111111, 0b101010101, 0b010101010, 0b000111011, 0b111000100):
        memories = [L1 if bits >> i & 1 else DRAM for i in range(9)]
        x = _to_device(data, device, memories[0])

        def in_sequence():
            with ttnn.conv2d_sequence():
                return run(x, memories)

        outputs, ops = _operations(in_sequence)
        few_cores = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks < 4  # the tensors fill their L1
        assert _flat_programs(ops) == 1 or few_cores
        assert [y.memory_config().buffer_type for y in outputs] == [m.buffer_type for m in memories[5:]]
        for a, b in zip(expected, outputs):
            assert torch.equal(a, ttnn.to_torch(b))


def test_sequence_with_groups_of_one_core(device):
    # Such a core reads the weights only for itself, while others may still be sending it those of the first step, for
    # which the program has not had a step before, or, if it has nothing to do in the first step, already those of the
    # second one.
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    many = 32 * (grid.x - 1) * grid.y  # and a column of cores is left
    x = _to_device(torch.randn(1, 1, 32, 64), device)
    a = Conv(device, 4, 8, 64, 32, kernel=1)
    b = Conv(device, 4, 8, 32, many, kernel=1)
    c = Conv(device, 4, 8, many, 128, kernel=1)
    y = a(x)
    for convs, start in (((a, b), x), ((b, c), y)):

        def run():
            outputs = [start]
            for conv in convs:
                outputs.append(conv(outputs[-1]))
            return outputs[1:]

        def run_in_sequence():
            with ttnn.conv2d_sequence():
                return run()

        alone = [ttnn.to_torch(t) for t in run()]
        for _ in range(20):
            outputs, programs = _flat_steps(run_in_sequence, 10)
            assert len(programs) == 1 and (many // 32,) in programs[0]  # channel groups
            for t, u in zip(alone, outputs):
                assert torch.equal(t, ttnn.to_torch(u))


def test_sequence_of_one_kind(device):
    # Convs that share their code but have other sizes; the last 16 of the input channels, or the first ones, are alone in
    # a tile.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 400, 192).bfloat16()
    t = _to_device(x, device)
    for kernel, offset, sizes in ((1, 0, ((48, 32), (80, 64), (16, 96))), (3, 16, ((16, 32), (48, 48), (80, 64)))):
        convs = [Conv(device, 20, 20, c, k, kernel=kernel) for c, k in sizes]
        run = lambda: [conv(t, input_channel_offset=offset) for conv in convs]
        alone = [ttnn.to_torch(y) for y in run()]
        with ttnn.conv2d_sequence():
            outputs, ops = _operations(lambda: [run(), ttnn.to_torch(t)][0])
        assert _flat_programs(ops) == 1
        for a, b in zip(alone, outputs):
            assert torch.equal(a, ttnn.to_torch(b))


def _detection_head(device, sizes, fidelity):
    # Per image two chains of convs, which write into one output: chains and images do not depend on each other.
    chains = [
        [
            (Conv(device, h, h, c, k), Conv(device, h, h, k, k), Conv(device, h, h, k, out, activation=None, kernel=1))
            for k, out in ((64, 64), (80, 80))
        ]
        for h, c in sizes
    ]
    config = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fidelity)

    def run(inputs):
        outputs = []
        for x, pair in zip(inputs, chains):
            y = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, x.shape[2], 144]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
            )
            for i, (first, second, last) in enumerate(pair):
                z = second(first(x, compute_config=config), compute_config=config)
                last(z, output_tensor=y, output_channel_offset=64 * i, compute_config=config)
            outputs.append(y)
        return outputs

    return run


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2])
@pytest.mark.parametrize("sizes", [[(20, 64), (10, 128)], [(14, 32), (12, 48), (7, 64)], [(3, 256), (40, 32)]])
def test_sequence_side_by_side(device, monkeypatch, sizes, fidelity):
    torch.manual_seed(0)
    head = _detection_head(device, sizes, fidelity)
    inputs = [_to_device(torch.randn(1, 1, h * h, c), device) for h, c in sizes]
    expected = [ttnn.to_torch(y) for y in head(inputs)]
    for mode in ("0", "1", "always", "always"):
        monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", mode)
        with ttnn.conv2d_sequence():
            outputs = head(inputs)
        for a, b in zip(expected, outputs):
            assert torch.equal(a, ttnn.to_torch(b))


@pytest.mark.parametrize("mode", ["1", "always"])
def test_sequence_side_by_side_keeps_the_order(device, monkeypatch, mode):
    # Convs that write what an earlier one reads, or the same channels, or read what an earlier one wrote.
    torch.manual_seed(0)
    h = 10
    convs = [Conv(device, h, h, 32, 32, kernel=1 + 2 * (i % 2)) for i in range(8)]
    data = torch.randn(1, 1, h * h, 160)

    def run():
        x, y = _to_device(data, device), _to_device(data, device)
        convs[0](x, input_channel_offset=0, output_tensor=y, output_channel_offset=32)
        convs[1](x, input_channel_offset=32, output_tensor=x, output_channel_offset=0)  # what the first one reads
        convs[2](x, input_channel_offset=64, output_tensor=y, output_channel_offset=32)  # where the first one writes
        convs[3](x, input_channel_offset=0, output_tensor=y, output_channel_offset=64)  # what the second one wrote
        convs[4](y, input_channel_offset=96, output_tensor=x, output_channel_offset=96)
        convs[5](y, input_channel_offset=128, output_tensor=y, output_channel_offset=96)  # what the fifth one reads
        convs[6](
            x,
            input_channel_offset=128,
            residual_tensor=y,
            residual_channel_offset=96,
            output_tensor=y,
            output_channel_offset=0,
        )
        convs[7](x, input_channel_offset=96, output_tensor=y, output_channel_offset=128)
        return x, y

    expected = [ttnn.to_torch(t) for t in run()]
    monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", mode)
    with ttnn.conv2d_sequence():
        outputs = run()
    for a, b in zip(expected, outputs):
        assert torch.equal(a, ttnn.to_torch(b))


@pytest.mark.parametrize(
    "device_params",
    # Also with room for 200 KB of kernels, for longer programs.
    [{}, {"worker_l1_size": ttnn.device.get_max_worker_l1_unreserved_size() - 200 * 1024}],
    indirect=True,
    ids=["default", "large_programs"],
)
def test_sequence_of_chains(device, monkeypatch):
    # Chains of convs of different lengths, which go on side by side by themselves; then a conv of what all of them have
    # written, whose weights nobody could send ahead, and chains again.
    torch.manual_seed(0)
    h = 16
    lengths = (5, 3, 2, 1)
    chains = [
        [
            Conv(device, h, h, 32, 32, 1, SILU if j % 3 else None, True, 1 if (i + j) % 3 == 0 else 3)
            for j in range(length)
        ]
        for i, length in enumerate(lengths)
    ]
    join = Conv(device, h, h, 128, 128, kernel=1)
    down = Conv(device, h, h, 64, 64, 2)
    data = torch.randn(1, 1, h * h, 128)

    def run():
        x, z = _to_device(data, device), _to_device(torch.zeros(1, 1, h * h, 128), device)

        def all_chains(x, z):
            for i, chain in enumerate(chains):
                y = x
                for j, conv in enumerate(chain[:-1]):
                    y = conv(y, input_channel_offset=32 * i if j == 0 else 0)
                chain[-1](
                    y,
                    input_channel_offset=32 * i if len(chain) == 1 else 0,
                    residual_tensor=x,
                    residual_channel_offset=32 * i,
                    output_tensor=z,
                    output_channel_offset=32 * i,
                )

        all_chains(x, z)
        y = join(z)
        all_chains(y, x)
        return x, y, z, down(x, input_channel_offset=64), down(z, input_channel_offset=0)

    expected = [ttnn.to_torch(t) for t in run()]
    def run_in_sequence():
        with ttnn.conv2d_sequence():
            return run()

    grid = device.compute_with_storage_grid_size()
    for mode in ("0", "1", "always", "always"):
        monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", mode)
        outputs, programs = _flat_steps(run_in_sequence, 17, 18)
        for a, b in zip(expected, outputs):
            assert torch.equal(a, ttnn.to_torch(b))
        assert sum(map(len, programs)) == 2 * sum(lengths) + 3
        beside, own = (sum(step[i] for steps in programs for step in steps) for i in (0, 1))
        if mode == "0":
            assert beside == own == 0
        elif mode == "always" and grid.x * grid.y > 1:
            assert beside > 0 and own > 0


def test_long_sequence(device, monkeypatch):
    # More convs than are collected before the first program is launched, with programs that do not take them in order.
    torch.manual_seed(0)
    h = 8
    convs = [Conv(device, h, h, 32, 32), Conv(device, h, h, 64, 32), Conv(device, h, h, 32, 64, kernel=1)]
    data = [torch.randn(1, 1, h * h, 256) for _ in range(2)]
    windows = []  # conv, input tensor and offset, output tensor and offset
    while len(windows) < 60:
        i, source, a, target, b = (int(torch.randint(n, ())) for n in (3, 2, 7, 2, 7))
        if source != target or abs(a - b) > 1:
            windows.append((convs[i], source, 32 * a, target, 32 * b))

    def run():
        tensors = [_to_device(d, device) for d in data]
        for conv, source, a, target, b in windows:
            conv(
                tensors[source], input_channel_offset=a, output_tensor=tensors[target], output_channel_offset=b
            )
        return tensors

    expected = [ttnn.to_torch(t) for t in run()]
    for mode in ("0", "1", "always"):
        monkeypatch.setenv("TT_CONV_FLAT_SIDE_BY_SIDE", mode)
        with ttnn.conv2d_sequence():
            outputs = run()
        for a, b in zip(expected, outputs):
            assert torch.equal(a, ttnn.to_torch(b))


def test_sequence_order_with_other_operations(device):
    # Other operations, reads, writes and deallocation inside a sequence see the convs before them, and those after.
    torch.manual_seed(0)
    first, second = Conv(device, 20, 20, 32, 32), Conv(device, 20, 20, 32, 32)
    data = torch.randn(1, 1, 400, 32).bfloat16()
    expected = second.golden(2 * first.golden(data))
    with ttnn.conv2d_sequence():
        x = _to_device(data, device)
        y = first(x)
        x.deallocate(True)  # used by a conv that has not run yet
        y = ttnn.add(y, y)
        z = second(y)
        assert _pcc(ttnn.to_torch(z), expected) > 0.999
        z = second(y)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros_like(data), layout=ttnn.TILE_LAYOUT), y)
        # A conv the flat op does not cover.
        w = ttnn.conv2d(
            input_tensor=z,
            weight_tensor=ttnn.from_torch(torch.ones(32, 1, 3, 3).bfloat16(), ttnn.bfloat16),
            device=device,
            in_channels=32,
            out_channels=32,
            batch_size=1,
            input_height=20,
            input_width=20,
            kernel_size=(3, 3),
            padding=(1, 1),
            groups=32,
        )
    assert _pcc(ttnn.to_torch(z), expected) > 0.999
    box = torch.nn.functional.avg_pool2d(expected.reshape(1, 20, 20, 32).permute(0, 3, 1, 2), 3, 1, 1) * 9
    assert _pcc(ttnn.to_torch(w).reshape(1, 20, 20, 32), box.permute(0, 2, 3, 1)) > 0.999


def test_sequence_is_dropped_on_an_exception(device):
    conv = Conv(device, 20, 20, 32, 32)
    x = _to_device(torch.randn(1, 1, 400, 32), device)
    with pytest.raises(ValueError):
        with ttnn.conv2d_sequence():
            conv(x)
            raise ValueError
    with ttnn.conv2d_sequence():
        y = conv(x)
    assert _pcc(ttnn.to_torch(y), conv.golden(ttnn.to_torch(x))) > 0.999
    with ttnn.conv2d_sequence(), pytest.raises(RuntimeError, match="is active"):
        with ttnn.conv2d_sequence():
            pass


def run_sequence_of_large_kernels(device, activation, recorded_before=False):
    # 3x3 convs of different kinds, by strides, channel windows and biases: none shares its code with another one.
    # Returns the number of programs they run as.
    torch.manual_seed(0)
    convs, tensors = [], []
    offsets = []
    for i in range(12):
        h, stride = 20 + 4 * i, 1 + i % 2
        offset, c = ((16, 48), (0, 48), (16, 32))[i // 2 % 3]
        offsets.append(offset)
        convs.append(Conv(device, h, h, c, 48, stride, activation, i < 6))
        x = _to_device(torch.randn(1, 1, h * h, 96), device)
        r = _to_device(torch.randn(1, 1, (h // stride) ** 2, 96), device)
        tensors.append((x, r, _to_device(torch.zeros(1, 1, (h // stride) ** 2, 48), device)))

    def run():
        return [
            conv(x, input_channel_offset=offset, residual_tensor=r, residual_channel_offset=16, output_tensor=y)
            for conv, offset, (x, r, y) in zip(convs, offsets, tensors)
        ]

    alone = [ttnn.to_torch(y) for y in run()]
    if recorded_before:
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        with ttnn.conv2d_sequence():
            run()
        ttnn.graph.end_graph_capture()
    for _ in range(2):
        with ttnn.conv2d_sequence():
            together, ops = _operations(lambda: [run(), ttnn.synchronize_device(device)][0])
        for a, b in zip(alone, together):
            assert torch.equal(a, ttnn.to_torch(b))
    return _flat_programs(ops)


GELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU)  # with more code than expected


@pytest.mark.parametrize("activation", [SILU, GELU])
def test_sequence_of_large_kernels(device, activation):
    # More than the kernel config buffer holds: smaller programs, the second time without trying the large ones again.
    assert 2 <= run_sequence_of_large_kernels(device, activation) <= 5


def test_sequence_of_large_kernels_after_a_capture(device):
    # Without dispatch nothing is compiled: that a program could be recorded does not mean that it fits.
    assert 2 <= run_sequence_of_large_kernels(device, GELU, recorded_before=True) <= 5


@pytest.mark.parametrize("in_sequence", [False, True])
def test_capture_of_a_chain_without_dispatch(device, in_sequence):
    # Nothing is allocated then: all buffers have the address 0, but they are not the same memory.
    h = 16
    convs = [Conv(device, h, h, 32, 32) for _ in range(3)]
    x = _to_device(torch.randn(1, 1, h * h, 32), device)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        with ttnn.conv2d_sequence() if in_sequence else nullcontext():
            y = x
            for conv in convs:
                y = conv(y)
    finally:
        ttnn.graph.end_graph_capture()
    assert tuple(y.shape) == (1, 1, h * h, 32)


def test_sequence_side_by_side_leaves_l1_small_alone(device):
    # Two convs that fit in L1 each, but the weights of the one and the buffers of the other do not fit together, and all
    # cores have the same buffers.
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    width = 28 * 1024 // 2  # of the 32 KB
    shard = ttnn.ShardSpec(cores, [1, width], ttnn.ShardOrientation.ROW_MAJOR)
    l1_small = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1_SMALL, shard)
    values = torch.randn(1, 1, grid.x * grid.y, width).bfloat16()
    kept = ttnn.from_torch(values, ttnn.bfloat16, device=device, memory_config=l1_small)
    shapes = [(20, 512, 256, 1), (28, 512, 128, 1)] if grid.y == 4 else [(160, 128, 256, 2), (20, 256, 512, 2)]
    convs = [Conv(device, h, h, c, k, stride, activation=None) for h, c, k, stride in shapes]
    inputs = [_to_device(torch.randn(1, 1, conv.h**2, conv.c), device) for conv in convs]
    alone = [ttnn.to_torch(conv(x)) for conv, x in zip(convs, inputs)]
    with ttnn.conv2d_sequence():
        together = [conv(x) for conv, x in zip(convs, inputs)]
    for a, b in zip(alone, together):
        assert torch.equal(a, ttnn.to_torch(b))
    assert torch.equal(ttnn.to_torch(kept), values)


@pytest.mark.parametrize(
    "what",
    ["synchronize", "allocate_l1", "graph_capture", "graph_capture_to_file", "command_queue", "sub_device_manager"],
)
def test_sequence_is_not_observable(device, what, tmp_path):
    # Things that are no operation on the convs' tensors, but must not overtake them.
    torch.manual_seed(0)
    conv = Conv(device, 40, 40, 64, 64)
    x = _to_device(torch.randn(1, 1, 1600, 64), device)
    expected = ttnn.to_torch(conv(conv(x)))
    grid = device.compute_with_storage_grid_size()

    def interfere():
        if what == "synchronize":
            ttnn.synchronize_device(device)
        elif what == "allocate_l1":
            # Most of L1, which the convs have been laid out in.
            width = 600 * 1024
            l1 = ttnn.create_sharded_memory_config(
                (1, width),
                ttnn.CoreGrid(x=grid.x, y=grid.y),
                ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            )
            shape = ttnn.Shape([1, 1, grid.x * grid.y, width])
            ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, l1).deallocate(True)
        elif what == "graph_capture":
            # What runs inside is only recorded.
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
            conv(x)
            ttnn.graph.end_graph_capture()
        elif what == "graph_capture_to_file":
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
            conv(x)
            ttnn.graph.end_graph_capture_to_file(tmp_path / "report.json")
            assert "Conv2dFlat" in (tmp_path / "report.json").read_text()
        elif what == "sub_device_manager":
            left, right = [
                ttnn.SubDevice([ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b))})])
                for a, b in [((0, 0), (0, grid.y - 1)), ((1, 0), (grid.x - 1, grid.y - 1))]
            ]
            manager = device.create_sub_device_manager([left, right], 0)
            slow_dispatch = os.environ.get("TT_METAL_SLOW_DISPATCH_MODE")  # which has none, but that comes after the convs
            with pytest.raises(RuntimeError, match="slow dispatch") if slow_dispatch else nullcontext():
                device.load_sub_device_manager(manager)
                device.clear_loaded_sub_device_manager()
            device.remove_sub_device_manager(manager)
        else:
            with ttnn.command_queue(0):
                ttnn.to_torch(x)

    with ttnn.conv2d_sequence():
        entries = device.num_program_cache_entries()
        y = conv(conv(x))
        assert device.num_program_cache_entries() == entries  # not launched yet
        interfere()
        assert device.num_program_cache_entries() > entries  # one program of two convs, a new one
        z = conv(conv(x))
    assert torch.equal(ttnn.to_torch(y), expected) and torch.equal(ttnn.to_torch(z), expected)


def test_sequence_dynamic_weights(device):
    # The output of a conv, large enough to take a while, is the weight matrix of the 1x1 conv after it.
    torch.manual_seed(0)
    h, w = 32, 32
    conv = Conv(device, h, w, 64, 32, kernel=1, bias=False)
    keep = []
    for _ in range(4):
        x, y = torch.randn(1, 1, h * w, 64).bfloat16(), torch.randn(1, 1, 64, h * w).bfloat16()
        tx, ty = _to_device(x, device), _to_device(y, device)
        keep += [tx, ty]
        with ttnn.conv2d_sequence():
            weights = conv(tx)
            z = ttnn.conv2d(
                input_tensor=ty,
                weight_tensor=weights,
                device=device,
                in_channels=h * w,
                out_channels=32,
                batch_size=1,
                input_height=8,
                input_width=8,
                kernel_size=(1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        golden = y.float() @ conv.golden(x).float()
        assert _pcc(ttnn.to_torch(z), golden) > 0.99
