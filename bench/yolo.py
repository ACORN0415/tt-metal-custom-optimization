"""YOLOv8n @320 forward on ttnn (random weights): total and per-layer sim clocks.  RES=1 fuses bottleneck adds."""
import sys, os, json; sys.path.insert(0, "/bench")
import torch, ttnn, simclock
dev = ttnn.open_device(device_id=0, l1_small_size=32768, worker_l1_size=(ttnn._ttnn.device.get_max_worker_l1_unreserved_size() - int(os.environ["KC"])*1024 if "KC" in os.environ else ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE)); torch.manual_seed(0)
MEM = ttnn.L1_MEMORY_CONFIG if os.environ.get("MEM") == "L1" else ttnn.DRAM_MEMORY_CONFIG  # of the tensors between the operations
S = int(os.environ.get("YS", "320")); USE_RES = os.environ.get("RES", "1") == "1"
convs = {}
def conv(name, x, H, W, C, K, k, s):
    key = name
    pad = k // 2
    kw = dict(device=dev, in_channels=C, out_channels=K, batch_size=1, input_height=H, input_width=W, kernel_size=(k, k),
              stride=(s, s), padding=(pad, pad), conv_config=ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)),
              memory_config=MEM)
    if "FID" in os.environ:  # e.g. FID=HiFi2; FID=HiFi2,HiFi3: the second for 1x1 convs of less than 4 input tiles
        fs = os.environ["FID"].split(","); f = fs[-1] if k == 1 and C < 97 else fs[0]
        kw["compute_config"] = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, f))
    if key not in convs:
        w = ttnn.from_torch((torch.randn(K, C, k, k) / (C * k * k) ** .5).bfloat16(), ttnn.bfloat16)
        b = ttnn.from_torch((torch.randn(1, 1, 1, K) * .1).bfloat16(), ttnn.bfloat16)
        convs[key] = (w, b, None)
    w, b, _ = convs[key]
    def run(t, r=None, o=None):
        extra = dict(output_tensor=o[0], output_channel_offset=o[1]) if o is not None else {}
        # (tensor, channel offset): a channel window of a wider tensor
        if isinstance(t, tuple): t, extra["input_channel_offset"] = t
        if isinstance(r, tuple): r, extra["residual_channel_offset"] = r
        out, [wd, bd] = ttnn.conv2d(input_tensor=t, weight_tensor=w, bias_tensor=b, return_weights_and_bias=True,
                                     residual_tensor=r, **kw, **extra)
        convs[key] = (wd, bd, None)
        return out
    Ho, Wo = (H + 2 * pad - k) // s + 1, (W + 2 * pad - k) // s + 1
    return run, Ho, Wo
def C(name, x, H, W, c1, c2, k=3, s=1, r=None, o=None):
    f, Ho, Wo = conv(name, x, H, W, c1, c2, k, s)
    return f(x, r, o), Ho, Wo
WIN = os.environ.get("CONV_WIN", "1") == "1"
def window(t, off, ch):
    return (t, off) if WIN else ttnn.slice(t, [0, 0, 0, off], [1, 1, t.shape[2], off + ch])
def tile(t):
    return t if t.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(t, ttnn.TILE_LAYOUT)
def c2f(name, x, H, W, c1, c2, n, shortcut, o=None):
    c = c2 // 2
    if os.environ.get("C2F_CAT", "1") == "1" and all((2 + i) * c % 32 == 0 for i in range(n)):
        # The convs write straight into the concat buffer (conv2d output_tensor); only the halves that feed the
        # bottlenecks are sliced out.
        cat = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, H * W, (2 + n) * c]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                             MEM)
        C(name + ".cv1", x, H, W, c1, 2 * c, 1, o=(cat, 0))
        prev = window(cat, c, c)
        for i in range(n):
            t, _, _ = C(f"{name}.m{i}.cv1", prev, H, W, c, c, 3)
            off = (2 + i) * c
            C(f"{name}.m{i}.cv2", tile(t), H, W, c, c, 3, r=prev if (shortcut and USE_RES) else None, o=(cat, off))
            if shortcut and not USE_RES:
                raise RuntimeError("C2F_CAT needs RES=1")
            if i + 1 < n:
                prev = window(cat, off, c)
        out, _, _ = C(name + ".cv2", cat, H, W, (2 + n) * c, c2, 1, o=o)
        return out if o is not None else tile(out)
    y, _, _ = C(name + ".cv1", x, H, W, c1, 2 * c, 1)
    y = tile(y)
    # concat([y[:, :c], y[:, c:], ...]) == concat([y, ...]): only the second half is needed as a tensor.
    whole = os.environ.get("C2F_WHOLE", "1") == "1"
    parts = ([y] if whole else [ttnn.slice(y, [0, 0, 0, 0], [1, 1, H * W, c])]) + [ttnn.slice(y, [0, 0, 0, c], [1, 1, H * W, 2 * c])]
    for i in range(n):
        t, _, _ = C(f"{name}.m{i}.cv1", parts[-1], H, W, c, c, 3)
        if shortcut and USE_RES:
            t, _, _ = C(f"{name}.m{i}.cv2", tile(t), H, W, c, c, 3, r=parts[-1])
        else:
            t, _, _ = C(f"{name}.m{i}.cv2", tile(t), H, W, c, c, 3)
            if shortcut: t = ttnn.add(tile(t), parts[-1])
        parts.append(tile(t))
    cat = ttnn.concat(parts[:1] + parts[2:] if whole else parts, dim=-1)
    out, _, _ = C(name + ".cv2", cat, H, W, (2 + n) * c, c2, 1)
    return tile(out)
def sppf(x, H, W, c1, c2, o=None):
    c = c1 // 2
    if os.environ.get("SPPF_CASCADE", "1") == "1":
        cat = buf(H, W, 4 * c)
        C("sppf.cv1", x, H, W, c1, c, 1, o=(cat, 0))
        ttnn.max_pool2d_cascade(cat, 1, H, W, c, 5, 3, output_tensor=cat, output_channel_offset=c)
        out, _, _ = C("sppf.cv2", cat, H, W, 4 * c, c2, 1, o=o)
        return out if o is not None else tile(out)
    y, _, _ = C("sppf.cv1", x, H, W, c1, c, 1)
    y = tile(y); ps = [y]
    for i in range(3):
        ps.append(ttnn.max_pool2d(ps[-1], batch_size=1, input_h=H, input_w=W, channels=c, kernel_size=[5, 5], stride=[1, 1],
                                  padding=[2, 2], dilation=[1, 1], output_layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    out, _, _ = C("sppf.cv2", ttnn.concat([tile(p) for p in ps], dim=-1), H, W, 4 * c, c2, 1, o=o)
    return out if o is not None else tile(out)
def up(x, H, W, Cc):
    if os.environ.get("UPTILED", "1") == "1":
        return ttnn.upsample_tiled(tile(x), 1, H, W, [2, 2], memory_config=MEM)
    t = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), [1, H, W, Cc])
    t = ttnn.upsample(t, 2)
    return tile(ttnn.reshape(t, [1, 1, 4 * H * W, Cc]))
def buf(H, W, ch):
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, H * W, ch]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, MEM)
def forward(x):
    # Consecutive convs run as one program; the other operations split the sequence.
    if os.environ.get("SEQ", "1") == "1":
        with ttnn.conv2d_sequence():
            return forward_(x)
    return forward_(x)
def forward_(x):
    if os.environ.get("NECK_CAT", "1") == "1":
        return forward_neck_cat(x)
    H = S
    x, H, W = C("0", x, H, H, 3, 16, 3, 2)
    x, H, W = C("1", tile(x), H, W, 16, 32, 3, 2)
    x = c2f("2", tile(x), H, W, 32, 32, 1, True)
    x, H, W = C("3", x, H, W, 32, 64, 3, 2)
    p3 = c2f("4", tile(x), H, W, 64, 64, 2, True); H3 = H
    x, H, W = C("5", p3, H, W, 64, 128, 3, 2)
    p4 = c2f("6", tile(x), H, W, 128, 128, 2, True); H4 = H
    x, H, W = C("7", p4, H, W, 128, 256, 3, 2)
    x = c2f("8", tile(x), H, W, 256, 256, 1, True)
    p5 = sppf(x, H, W, 256, 256); H5 = H
    n12 = c2f("12", ttnn.concat([up(p5, H5, H5, 256), p4], dim=-1), H4, H4, 384, 128, 1, False)
    n15 = c2f("15", ttnn.concat([up(n12, H4, H4, 128), p3], dim=-1), H3, H3, 192, 64, 1, False)
    d16, _, _ = C("16", n15, H3, H3, 64, 64, 3, 2)
    n18 = c2f("18", ttnn.concat([tile(d16), n12], dim=-1), H4, H4, 192, 128, 1, False)
    d19, _, _ = C("19", n18, H4, H4, 128, 128, 3, 2)
    n21 = c2f("21", ttnn.concat([tile(d19), p5], dim=-1), H5, H5, 384, 256, 1, False)
    return heads(n15, n18, n21, H3, H4, H5)
def forward_neck_cat(x):
    # The neck concats are buffers the producers write into (conv2d output_tensor, upsample_tiled output_tensor);
    # p5 and n12 are read from them by the upsamples (input_channel_offset).
    H = S
    x, H, W = C("0", x, H, H, 3, 16, 3, 2)
    x, H, W = C("1", tile(x), H, W, 16, 32, 3, 2)
    x = c2f("2", tile(x), H, W, 32, 32, 1, True)
    x, H, W = C("3", x, H, W, 32, 64, 3, 2)
    H3 = H; cat15 = buf(H3, H3, 128 + 64); cat18 = buf(H3 // 2, H3 // 2, 64 + 128)
    c2f("4", tile(x), H, W, 64, 64, 2, True, o=(cat15, 128))
    x, H, W = C("5", window(cat15, 128, 64), H, W, 64, 128, 3, 2)
    H4 = H; cat12 = buf(H4, H4, 256 + 128); cat21 = buf(H4 // 2, H4 // 2, 128 + 256)
    c2f("6", tile(x), H, W, 128, 128, 2, True, o=(cat12, 256))
    x, H, W = C("7", window(cat12, 256, 128), H, W, 128, 256, 3, 2)
    x = c2f("8", tile(x), H, W, 256, 256, 1, True)
    H5 = H
    sppf(x, H, W, 256, 256, o=(cat21, 128))
    ttnn.upsample_tiled(cat21, 1, H5, H5, [2, 2], channels=256, input_channel_offset=128, output_tensor=cat12, output_channel_offset=0)
    c2f("12", cat12, H4, H4, 384, 128, 1, False, o=(cat18, 64))
    ttnn.upsample_tiled(cat18, 1, H4, H4, [2, 2], channels=128, input_channel_offset=64, output_tensor=cat15, output_channel_offset=0)
    n15 = c2f("15", cat15, H3, H3, 192, 64, 1, False)
    C("16", n15, H3, H3, 64, 64, 3, 2, o=(cat18, 0))
    n18 = c2f("18", cat18, H4, H4, 192, 128, 1, False)
    C("19", n18, H4, H4, 128, 128, 3, 2, o=(cat21, 0))
    n21 = c2f("21", cat21, H5, H5, 384, 256, 1, False)
    return heads(n15, n18, n21, H3, H4, H5)
def heads(n15, n18, n21, H3, H4, H5):
    outs = []
    for i, (f, h, c) in enumerate([(n15, H3, 64), (n18, H4, 128), (n21, H5, 256)]):
        b, _, _ = C(f"det{i}.b0", f, h, h, c, 64); b, _, _ = C(f"det{i}.b1", tile(b), h, h, 64, 64); b, _, _ = C(f"det{i}.b2", tile(b), h, h, 64, 64, 1)
        k, _, _ = C(f"det{i}.c0", f, h, h, c, 80); k, _, _ = C(f"det{i}.c1", tile(k), h, h, 80, 80); k, _, _ = C(f"det{i}.c2", tile(k), h, h, 80, 80, 1)
        outs += [b, k]
    return outs
xin = ttnn.from_torch(torch.randn(1, 1, S * S, 3).bfloat16(), ttnn.bfloat16) if os.environ.get("HOSTIN", "1") == "1" else ttnn.from_torch(torch.randn(1, 1, S * S, 3).bfloat16(), ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
forward(xin); ttnn.synchronize_device(dev)
ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
simclock.reset(); c0 = simclock.clocks(); outs = forward(xin); ttnn.synchronize_device(dev); c = simclock.clocks() - c0
g = ttnn.graph.end_graph_capture()
segs = [s for s in simclock.segments() if s]
names = [n["params"].get("name", "").split("::")[-1] for n in g if n.get("node_type") == "function_start"]
ops = [n.replace("DeviceOperation", "").replace("Operation", "") for n in names if n.endswith(("Operation", "Pool2D"))]
if len(ops) != len(segs): print("WARNING: ops and segs are not aligned", len(ops), len(segs))
by = {}
if len(ops) == len(segs):
    for o, sg in zip(ops, segs): by[o] = by.get(o, 0) + sg
json.dump(dict(ops=ops,segs=segs,all=names),open(f"/bench/yolo_prof_{os.environ.get('TAG','x')}.json","w")); import collections; print("BYOP", json.dumps(sorted(by.items(), key=lambda kv: -kv[1])), len(ops), len(segs)); print("COUNT", dict(collections.Counter(ops))); print("SEGS", segs)
torch.save([ttnn.to_torch(o).float() for o in outs], f"/bench/yolo_out_{os.environ.get('TAG','x')}.pt")
print("YOLO", json.dumps(dict(size=S, clocks=c, nops=len(segs))))
ttnn.close_device(dev)
