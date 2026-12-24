"""Builds the README charts (SVG) from the measured ttsim clocks. Run: python3 make_charts.py"""
import os
OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE = "#257de0", "#f47230"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "font-family='Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif'"

def svg(w, h, body, title):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' {FONT}>"
            f"<rect width='{w}' height='{h}' fill='#ffffff'/>"
            f"<text x='16' y='26' font-size='16' font-weight='600' fill='{INK}'>{title}</text>{body}</svg>")

def bar(x, y, w, h, color, r=4):
    # rounded data-end on the right only, anchored at the baseline
    if w <= r: return f"<rect x='{x}' y='{y}' width='{max(w,1)}' height='{h}' fill='{color}'/>"
    return (f"<path d='M{x},{y} H{x+w-r} Q{x+w},{y} {x+w},{y+r} V{y+h-r} Q{x+w},{y+h} {x+w-r},{y+h} H{x} Z' fill='{color}'/>")

def speedup():
    rows = [("YOLOv8n 전체 @320 *", 21.2), ("slice 16채널 분할 @80", 31.2), ("concat 80x80 [16,16,16]", 10.1), ("stem conv 3→16 @320", 3.57),
            ("matmul K=48", 3.2), ("tilize 400행 패딩", 3.87), ("upsample 20x20x128", 2.19), ("SPPF maxpool @640", 3.1), ("C2f 블록 @80 전체", 4.63),
            ("YOLOv8n conv 20개 (120코어)", 2.75), ("YOLOv8n conv 20개 (20코어)", 2.60), ("matmul K=40", 2.5),
            ("3x3 conv DRAM 입력 @80", 2.86), ("1x1 conv 6개 + SiLU (120코어)", 1.92), ("1x1 conv 6개 + SiLU (20코어)", 1.56),
            ("SPPF 블록 @10", 1.24)]
    L, W, top, rh = 250, 420, 56, 26
    mx = 32.0; sx = lambda v: W * v / mx
    b = f"<text x='16' y='44' font-size='12' fill='{INK2}'>원본 대비 몇 배 빠른가 (ttsim 시뮬레이터 클럭, 클수록 좋음)</text>"
    for t in (1, 10, 20, 30):
        X = L + sx(t)
        b += f"<line x1='{X}' y1='{top-4}' x2='{X}' y2='{top+rh*len(rows)}' stroke='{GRID}'/>"
        b += f"<text x='{X}' y='{top+rh*len(rows)+16}' font-size='11' fill='{INK2}' text-anchor='middle'>{t}×</text>"
    for i, (n, v) in enumerate(rows):
        y = top + i * rh
        b += f"<text x='{L-8}' y='{y+15}' font-size='12' fill='{INK}' text-anchor='end'>{n}</text>"
        b += bar(L, y + 4, sx(v), rh - 8, BLUE)
        b += f"<text x='{L+sx(v)+6}' y='{y+15}' font-size='12' fill='{INK}'>{v:g}×</text>"
    b += f"<line x1='{L}' y1='{top-4}' x2='{L}' y2='{top+rh*len(rows)}' stroke='{INK2}'/>"
    open(f"{OUT}/speedup.svg", "w").write(svg(L + W + 60, top + rh * len(rows) + 30, b, "항목별 속도 향상"))

def c2f_progress():
    rows = [("원본", 136105), ("1~8번", 44032), ("9~11번", 38912), ("12번", 38147), ("13번", 35838), ("14번", 34302), ("15번", 31234), ("16번", 29366)]
    L, H, top, bw, gap = 70, 240, 60, 70, 34
    mx = 140000; sy = lambda v: H * v / mx
    b = f"<text x='16' y='44' font-size='12' fill='{INK2}'>YOLOv8n C2f 블록 @80, 20코어 — 패치를 쌓을 때마다의 전체 클럭 (작을수록 좋음)</text>"
    base = top + H
    for t in (0, 40000, 80000, 120000):
        Y = base - sy(t)
        b += f"<line x1='{L}' y1='{Y}' x2='{L+len(rows)*(bw+gap)}' y2='{Y}' stroke='{GRID}'/>"
        b += f"<text x='{L-6}' y='{Y+4}' font-size='11' fill='{INK2}' text-anchor='end'>{t//1000}k</text>"
    for i, (n, v) in enumerate(rows):
        x = L + gap / 2 + i * (bw + gap); h = sy(v); y = base - h
        c = ORANGE if i == 0 else BLUE
        b += (f"<path d='M{x},{base} V{y+4} Q{x},{y} {x+4},{y} H{x+bw-4} Q{x+bw},{y} {x+bw},{y+4} V{base} Z' fill='{c}'/>")
        b += f"<text x='{x+bw/2}' y='{y-6}' font-size='12' fill='{INK}' text-anchor='middle'>{v:,}</text>"
        b += f"<text x='{x+bw/2}' y='{base+18}' font-size='12' fill='{INK}' text-anchor='middle'>{n}</text>"
    b += f"<line x1='{L}' y1='{base}' x2='{L+len(rows)*(bw+gap)}' y2='{base}' stroke='{INK2}'/>"
    b += f"<text x='{L+len(rows)*(bw+gap)-4}' y='{top-2}' font-size='12' fill='{INK}' text-anchor='end'>136,105 → 29,366 (4.63×)</text>"
    open(f"{OUT}/c2f_progress.svg", "w").write(svg(L + len(rows) * (bw + gap) + 30, base + 34, b, "C2f 블록 누적 개선"))

def conv_ops():
    ops = ["InterleavedToSharded", "Halo", "Move", "Conv2d", "ShardedToInterleaved"]
    rows = [("12번 전", [1136, 1211, 720, 3259, 1274]), ("13번 후", [0, 1321, 0, 3437, 1306]), ("14번 후", [0, 1321, 0, 3843, 0])]
    L, W, top, rh = 110, 520, 84, 40
    mx = 8000; sx = lambda v: W * v / mx
    b = f"<text x='16' y='44' font-size='12' fill='{INK2}'>C2f 안의 3x3 conv 16→16 @80 하나, DRAM 입력, 20코어 — 연산별 클럭</text>"
    lx = 16
    for k, n in enumerate(ops):
        b += f"<rect x='{lx}' y='56' width='10' height='10' rx='2' fill='{CAT[k]}'/><text x='{lx+14}' y='65' font-size='11' fill='{INK}'>{n}</text>"
        lx += 14 + 7.2 * len(n) + 14
    for i, (n, segs) in enumerate(rows):
        y = top + i * (rh + 14); x = L
        b += f"<text x='{L-8}' y='{y+rh/2+4}' font-size='12' fill='{INK}' text-anchor='end'>{n}</text>"
        for k, v in enumerate(segs):
            if v == 0: continue
            w = sx(v)
            b += f"<rect x='{x}' y='{y}' width='{max(w-2,1)}' height='{rh}' fill='{CAT[k]}'/>"
            if w > 44: b += f"<text x='{x+w/2-1}' y='{y+rh/2+4}' font-size='11' fill='#ffffff' text-anchor='middle'>{v:,}</text>"
            x += w
        b += f"<text x='{x+6}' y='{y+rh/2+4}' font-size='12' font-weight='600' fill='{INK}'>{sum(segs):,}</text>"
    end = top + len(rows) * (rh + 14)
    for t in range(0, 8001, 2000):
        X = L + sx(t)
        b += f"<text x='{X}' y='{end+8}' font-size='11' fill='{INK2}' text-anchor='middle'>{t//1000}k</text>"
    open(f"{OUT}/conv_ops.svg", "w").write(svg(L + W + 80, end + 24, b, "conv 하나의 연산 구성: 복사 연산 세 개 제거"))

def matmul_k():
    rows = [("K=16", 1025, None), ("K=40", 10742, 4346), ("K=48", 7433, 2312), ("K=56", None, 3509), ("K=64", 1466, None)]
    L, W, top, rh = 60, 460, 70, 36
    mx = 12000; sx = lambda v: W * v / mx
    b = f"<text x='16' y='44' font-size='12' fill='{INK2}'>matmul [M,K]x[K,32] bf16 (K=16만 M=100, 나머지 M=6400), 20코어 — 클럭 (작을수록 좋음)</text>"
    b += f"<rect x='16' y='52' width='10' height='10' rx='2' fill='{ORANGE}'/><text x='30' y='61' font-size='11' fill='{INK}'>원본</text>"
    b += f"<rect x='70' y='52' width='10' height='10' rx='2' fill='{BLUE}'/><text x='84' y='61' font-size='11' fill='{INK}'>tt-opt</text>"
    for i, (n, a, c) in enumerate(rows):
        y = top + i * rh
        b += f"<text x='{L-8}' y='{y+rh/2+4}' font-size='12' fill='{INK}' text-anchor='end'>{n}</text>"
        for j, (v, col) in enumerate(((a, ORANGE), (c, BLUE))):
            if v is None: continue
            yy = y + 4 + j * 15
            b += bar(L, yy, sx(v), 13, col)
            b += f"<text x='{L+sx(v)+6}' y='{yy+11}' font-size='11' fill='{INK}'>{v:,}</text>"
    b += f"<line x1='{L}' y1='{top}' x2='{L}' y2='{top+rh*len(rows)}' stroke='{INK2}'/>"
    b += f"<text x='{L}' y='{top+rh*len(rows)+18}' font-size='11' fill='{INK2}'>K=16·64 는 패딩이 없어 바뀌지 않음(기준선). K=56 은 원본 미측정.</text>"
    open(f"{OUT}/matmul_k.svg", "w").write(svg(L + W + 80, top + rh * len(rows) + 30, b, "matmul: K 가 32의 배수가 아닐 때"))

speedup(); c2f_progress(); conv_ops(); matmul_k()
