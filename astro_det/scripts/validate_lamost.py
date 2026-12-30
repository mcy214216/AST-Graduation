# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:34
# 作者 : mcy
# 文件 : validate_lamost.py
import random
from pathlib import Path
from collections import Counter

RAW = Path(r"D:\code_study_program\code\pycharm\github_program\AST-Graduation\astro_det\data\raw")
LAM = RAW / "LAMOST"


def read_lines(p):
    return [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]


def read_gt(p):
    lines = read_lines(p)
    if not lines:
        return []
    n = int(float(lines[0]))
    rows = []
    for l in lines[1:1 + n]:
        parts = l.split()
        if len(parts) >= 5:
            x, y, w, h, v = map(float, parts[:5])
            rows.append((x, y, w, h, v))
    return rows


def read_annos(p):
    boxes = []
    for l in read_lines(p):
        parts = l.split()
        if len(parts) < 8:
            continue
        xs = [float(parts[i]) for i in range(0, 8, 2)]
        ys = [float(parts[i]) for i in range(1, 8, 2)]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0


def main():
    # 1. gt_norm 半宽半高规则校验：test 有 annos
    test_gt = LAM / "test" / "gt_norm"
    test_ann = LAM / "test" / "annos"
    common = sorted({p.stem for p in test_gt.glob("*.txt")} & {p.stem for p in test_ann.glob("*.txt")})
    random.seed(42)
    sample = random.sample(common, min(10, len(common)))
    print("=" * 70)
    print("gt_norm vs annos bbox check (test, 10 samples)")
    ratios_w, ratios_h, center_dx, center_dy = [], [], [], []
    for stem in sample:
        gt = read_gt(test_gt / f"{stem}.txt")
        ann = read_annos(test_ann / f"{stem}.txt")
        print(f"--- {stem}: gt={len(gt)}, ann={len(ann)}")
        for i in range(min(3, len(gt), len(ann))):
            gx, gy, gw, gh, gv = gt[i]
            ax1, ay1, ax2, ay2 = ann[i]
            acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
            aw, ah = ax2 - ax1, ay2 - ay1
            print(f"  gt  x={gx:.2f} y={gy:.2f} w={gw:.2f} h={gh:.2f}")
            print(f"  ann c=({acx:.2f},{acy:.2f}) w={aw:.2f} h={ah:.2f}")
            print(f"  dx={gx-acx:.2f} dy={gy-acy:.2f} 2w/aw={2*gw/aw if aw else 0:.3f} 2h/ah={2*gh/ah if ah else 0:.3f}")
            ratios_w.append(2 * gw / aw if aw else 0)
            ratios_h.append(2 * gh / ah if ah else 0)
            center_dx.append(abs(gx - acx))
            center_dy.append(abs(gy - acy))
    if ratios_w:
        print("median 2w/aw:", sorted(ratios_w)[len(ratios_w)//2],
              "median 2h/ah:", sorted(ratios_h)[len(ratios_h)//2],
              "median |dx|:", sorted(center_dx)[len(center_dx)//2],
              "median |dy|:", sorted(center_dy)[len(center_dy)//2])

    # 2. test SNR 分位数（snr_txt_1534）
    print("=" * 70)
    snr_dir = LAM / "test" / "snr_txt_1534"
    vals = []
    n_files = 0
    for p in snr_dir.glob("*.txt"):
        n_files += 1
        for l in read_lines(p):
            try:
                vals.append(float(l))
            except Exception:
                pass
    vals.sort()
    print(f"test snr_txt_1534 files={n_files}, total_targets={len(vals)}")
    if vals:
        for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]:
            idx = min(len(vals) - 1, int(q * (len(vals) - 1)))
            print(f"  p{int(q*100):02d}: {vals[idx]:.4f}")

    # 3. 每图目标数分布（test gt_norm）
    print("=" * 70)
    counts = []
    for p in (LAM / "test" / "gt_norm").glob("*.txt"):
        lines = read_lines(p)
        if lines:
            counts.append(int(float(lines[0])))
    print("test n_objects: min", min(counts), "median", sorted(counts)[len(counts)//2],
          "p90", sorted(counts)[int(0.9*len(counts))], "max", max(counts))
    print("top counts:", Counter(counts).most_common(10))

    # 4. sparse 目录结构
    print("=" * 70)
    sparse_files = list((LAM / "train" / "sparse").rglob("*"))
    sparse_files = [p for p in sparse_files if p.is_file()]
    print("train sparse files (recursive):", len(sparse_files))
    for p in sparse_files[:8]:
        print("  ", p.relative_to(LAM))
    if sparse_files:
        print("  sample content:", read_lines(sparse_files[0])[:5])

    # 5. tools 目录文件
    print("=" * 70)
    tools = [p for p in (LAM / "train" / "tools").rglob("*") if p.is_file()]
    print("train tools files:", len(tools))
    for p in tools[:20]:
        print("  ", p.relative_to(LAM))


if __name__ == "__main__":
    main()