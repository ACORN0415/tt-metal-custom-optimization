# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Checks the SFPLOADMACRO model of macro.patch with the operations of LLK that have a version with and one without it:
# saves their results (official simulator, TT_METAL_DISABLE_SFPLOADMACRO=1), then compares them (patched simulator, =0).
#   llk_compare.py <part>/<parts> save|cmp <file for the results>
import sys, torch, ttnn
def show(k, y, r):
    if isinstance(y, str) or isinstance(r, str): print("CASE", k, "ERR", y if isinstance(y, str) else "", "| ref", r if isinstance(r, str) else "ok", flush=True)
    else:
        same = (y == r) | ((y != y) & (r != r)); d = (y.double() - r.double()).abs()[~same]
        print("CASE", k, "EQUAL" if bool(same.all()) else f"DIFF {int((~same).sum())} of {y.numel()} max {float(d.max()):.4g}", flush=True)
part, parts = map(int, sys.argv[1].split("/")); mode = sys.argv[2]
torch.manual_seed(1)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
b = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
ok = b.float().abs(); b = torch.where((ok < 1e30) & (ok > 1e-30), b, torch.zeros_like(b)).reshape(1, 1, 256, 256)
f = (torch.randn(1, 1, 128, 128) * torch.exp2(torch.randint(-8, 9, (1, 1, 128, 128)).float()))
i32 = torch.randint(-(2**30), 2**30, (1, 1, 128, 128), dtype=torch.int32); u16 = torch.randint(0, 65535, (1, 1, 128, 128), dtype=torch.int32)
T = lambda x, t: ttnn.from_torch(x, dtype=t, layout=ttnn.TILE_LAYOUT, device=dev)
B, F, I, U16, U32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint16, ttnn.uint32, ttnn.bfloat8_b
bs = lambda: b[:, :, torch.randperm(256)]
small = lambda: T((torch.rand(1, 1, 128, 128) * 20 - 10).bfloat16(), B)
cases = {
    "maximum_scalar_bf16": lambda: ttnn.maximum(T(b, B), 0.75), "minimum_scalar_fp32": lambda: ttnn.minimum(T(f, F), -1.5),
    "maximum_scalar_i32": lambda: ttnn.maximum(T(i32, I), 12345), "minimum_scalar_i32": lambda: ttnn.minimum(T(i32, I), -777),
    "maximum_bf16": lambda: ttnn.maximum(T(b, B), T(bs(), B)), "minimum_fp32": lambda: ttnn.minimum(T(f, F), T(f.flip(3), F)),
    "maximum_i32": lambda: ttnn.maximum(T(i32, I), T(i32.flip(3), I)), "minimum_u32": lambda: ttnn.minimum(T(i32.abs(), U32), T(i32.abs().flip(3), U32)),
    "where_bf16": lambda: ttnn.where(T((b.float() > 1).bfloat16(), B), T(b, B), T(bs(), B)),
    "where_fp32": lambda: ttnn.where(T((f > 0).float(), F), T(f, F), T(f.flip(2), F)),
    "where_i32": lambda: ttnn.where(T((i32 > 0).int(), I), T(i32, I), T(i32.flip(2), I)),
    "reciprocal_bf16": lambda: ttnn.reciprocal(T(b, B)), "reciprocal_fp32": lambda: ttnn.reciprocal(T(f, F)),
    "exp_approx_bf16": lambda: ttnn.exp(small(), fast_and_approximate_mode=True), "exp_bf16": lambda: ttnn.exp(small()),
    "signbit_bf16": lambda: ttnn.signbit(T(b, B)), "signbit_fp32": lambda: ttnn.signbit(T(f, F)), "signbit_i32": lambda: ttnn.signbit(T(i32, I)),
    "mul_u16": lambda: ttnn.multiply(T(u16, U16), T(u16.flip(3), U16)), "mul_i32": lambda: ttnn.multiply(T(i32, I), T(i32.flip(3), I)),
    "gelu_approx": lambda: ttnn.gelu(small(), fast_and_approximate_mode=True), "gelu": lambda: ttnn.gelu(small()), "mish": lambda: ttnn.mish(small()),
    "silu": lambda: ttnn.silu(small()), "max_reduce_i32": lambda: ttnn.max(T(i32, I), dim=3), "min_reduce_i32": lambda: ttnn.min(T(i32, I), dim=2),
    "div_bf16": lambda: ttnn.divide(T(b, B), T(bs(), B)), "sqrt": lambda: ttnn.sqrt(T(f.abs(), F)),
}
NAMES = {"B": B, "F": F, "I": I, "U16": U16, "U32": U32, "B8": B8}
src = {"B": (torch.randn(1, 1, 128, 128) * 300).bfloat16(), "F": f, "I": i32, "U16": u16, "U32": i32.abs(), "B8": torch.randn(1, 1, 128, 128).bfloat16()}
for a in NAMES:
    for c in NAMES:
        if a != c: cases[f"typecast_{a}_{c}"] = lambda a=a, c=c: ttnn.typecast(T(src[a].abs() if c[0] == "U" else src[a], NAMES[a]), NAMES[c])
file = sys.argv[3]; res = {}; ref = torch.load(file, weights_only=False) if mode == "cmp" else {}
for n, (k, fn) in enumerate(cases.items()):
    if n % parts != part: continue
    torch.manual_seed(n)
    print("RUN", k, flush=True)
    try: res[k] = ttnn.to_torch(fn())
    except Exception as e: res[k] = "error: " + str(e).split("\n")[0][:150]
    if mode == "cmp": show(k, res[k], ref[k])
ttnn.close_device(dev)
if mode == "save": torch.save(res, file)
