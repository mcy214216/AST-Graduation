# -*- coding: utf-8 -*-
# 时间 : 2026/12/27 23:10
# 作者 : mcy
# 文件 : prepare_lamost_train_dev.py
# -*- coding: utf-8 -*-
"""
准备 LAMOST 预处理版 train/dev 数据集（YOLO 格式）
- 图像：灰度读取 -> 背景减除 -> 轻度去噪 -> asinh 拉伸 -> JPG
- 标签：gt_norm 旋转椭圆 -> 轴对齐 bbox -> 归一化 YOLO txt
输出：
  data/processed/lamost_pre/train/{images,labels}
  data/processed/lamost_pre/val/{images,labels}
  data/processed/lamost_test_pre/{images,labels}  # 复用已处理的 test 图，复制 test 标签
  configs/lamost_pre_yolo.yaml
"""
import csv
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "LAMOST"
PROC = ROOT / "data" / "processed"
META = ROOT / "data" / "meta"
CONF = ROOT / "configs"

W, H = 1042, 1042


def rot_ellipse_to_bbox(xc, yc, a, b, theta):
    ct, st = math.cos(theta), math.sin(theta)
    hw = math.sqrt((a * ct) ** 2 + (b * st) ** 2)
    hh = math.sqrt((a * st) ** 2 + (b * ct) ** 2)
    return xc - hw, yc - hh, xc + hw, yc + hh


def read_gt(path: Path):
    lines = [x.strip() for x in path.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    if not lines:
        return []
    n = int(float(lines[0]))
    rows = []
    for l in lines[1:1 + n]:
        parts = l.split()
        if len(parts) >= 5:
            rows.append(tuple(map(float, parts[:5])))
    return rows


def preprocess_gray(gray_u8, bg_sigma=20.0, denoise=True, sat_thresh=250):
    img = gray_u8.astype(np.float32)

    sat_mask = img >= sat_thresh
    if sat_mask.any():
        med5 = cv2.medianBlur(gray_u8, 5).astype(np.float32)
        img[sat_mask] = med5[sat_mask]

    bg = cv2.GaussianBlur(img, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    res = img - bg

    if denoise:
        res = cv2.GaussianBlur(res, (3, 3), sigmaX=0.8)

    pos = np.clip(res, 0, None)
    high = np.percentile(pos, 99.9)
    if high <= 1e-6:
        high = pos.max() + 1e-6
    norm = np.clip(pos / high, 0.0, 1.0)

    k = 5.0
    norm = np.arcsinh(k * norm) / np.arcsinh(k)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def convert_split(raw_split: str, out_split: str, max_images: int = 0):
    img_dir = RAW / raw_split / "images"
    gt_dir = RAW / raw_split / "gt_norm"
    out_img = PROC / "lamost_pre" / out_split / "images"
    out_lbl = PROC / "lamost_pre" / out_split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    gt_files = sorted(gt_dir.glob("*.txt"))
    if max_images > 0:
        gt_files = gt_files[:max_images]

    print(f"=== {raw_split} -> {out_split}, {len(gt_files)} images ===")
    done = 0
    for gt in gt_files:
        stem = gt.stem
        src_img = img_dir / f"{stem}.png"
        if not src_img.exists():
            continue

        gray = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        out = preprocess_gray(gray)
        cv2.imwrite(str(out_img / f"{stem}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])

        objs = read_gt(gt)
        yolo_lines = []
        for xc, yc, a, b, theta in objs:
            x1, y1, x2, y2 = rot_ellipse_to_bbox(xc, yc, a, b, theta)
            x1 = max(0.0, min(W, x1))
            x2 = max(0.0, min(W, x2))
            y1 = max(0.0, min(H, y1))
            y2 = max(0.0, min(H, y2))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            cx = (x1 + x2) / 2.0 / W
            cy = (y1 + y2) / 2.0 / H
            nw = min(bw / W, 1.0)
            nh = min(bh / H, 1.0)
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (out_lbl / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        done += 1
        if done % 500 == 0:
            print(f"  {raw_split}: {done}/{len(gt_files)}")


def prepare_test():
    # 复用 preprocess_lamost.py 已生成的 test 图
    src_img = PROC / "lamost_test_pre" / "images"
    dst_img = PROC / "lamost_pre" / "test" / "images"
    dst_lbl = PROC / "lamost_pre" / "test" / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    if src_img.exists():
        for p in sorted(src_img.glob("*.jpg")):
            target = dst_img / p.name
            if not target.exists():
                shutil.copy2(p, target)

    # test 标签在之前 prepare_yolo_dataset 已生成
    src_lbl = PROC / "lamost_test" / "labels"
    if src_lbl.exists():
        for p in sorted(src_lbl.glob("*.txt")):
            target = dst_lbl / p.name
            if not target.exists():
                shutil.copy2(p, target)
    print("test prepared")


def main():
    convert_split("train", "train")
    convert_split("dev", "val")
    prepare_test()

    yaml_text = f"""path: {(PROC / 'lamost_pre').as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: target
"""
    CONF.mkdir(parents=True, exist_ok=True)
    (CONF / "lamost_pre_yolo.yaml").write_text(yaml_text, encoding="utf-8")
    print("saved:", CONF / "lamost_pre_yolo.yaml")


if __name__ == "__main__":
    main()