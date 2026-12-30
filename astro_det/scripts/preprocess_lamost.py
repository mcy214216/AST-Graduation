# -*- coding: utf-8 -*-
# 时间 : 2026/12/25 22:08
# 作者 : mcy
# 文件 : preprocess_lamost.py
# -*- coding: utf-8 -*-
"""
LAMOST 测试集预处理对照脚本
===========================
流程：
  1. 灰度读取 1042×1042 图像
  2. 饱和亮星/坏像素抑制（高值区域用 5×5 中值替换）
  3. 背景估计（高斯大尺度背景，默认 sigma=20）
  4. 背景减除
  5. 轻度去噪（默认 3×3 高斯）
  6. 正残差 + 百分位裁剪 + asinh 拉伸，输出暗背景高对比度 JPG
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "processed" / "lamost_test" / "images"
OUT_DIR = ROOT / "data" / "processed" / "lamost_test_pre" / "images"
VIS_DIR = ROOT / "runs" / "eval" / "vis_pre"


def preprocess_one(img_u8, bg_sigma=20.0, denoise=True, sat_thresh=250):
    img = img_u8.astype(np.float32)

    # 1. 饱和/坏像素抑制
    sat_mask = img >= sat_thresh
    if sat_mask.any():
        med5 = cv2.medianBlur(img_u8, 5).astype(np.float32)
        img[sat_mask] = med5[sat_mask]

    # 2. 背景估计
    bg = cv2.GaussianBlur(img, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)

    # 3. 背景减除
    res = img - bg

    # 4. 去噪：只做轻度 3x3 高斯
    if denoise:
        res = cv2.GaussianBlur(res, (3, 3), sigmaX=0.8)

    # 5. 正残差拉伸，贴近 DeepSpace 的暗背景高对比
    pos = np.clip(res, 0, None)
    high = np.percentile(pos, 99.9)
    if high <= 1e-6:
        high = pos.max() + 1e-6
    norm = np.clip(pos / high, 0.0, 1.0)
    # asinh 拉伸，k=5 压缩亮星、提升暗弱正残差
    k = 5.0
    norm = np.arcsinh(k * norm) / np.arcsinh(k)
    out = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--bg-sigma", type=float, default=20.0)
    ap.add_argument("--no-denoise", action="store_true")
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("*.jpg"))
    print("source images:", len(files))
    for i, p in enumerate(files, 1):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print("read fail:", p)
            continue
        out = preprocess_one(gray, bg_sigma=args.bg_sigma,
                             denoise=not args.no_denoise)
        cv2.imwrite(str(out_dir / p.name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if i <= 3:
            print(f"{p.name}: before mean/std={gray.mean():.2f}/{gray.std():.2f}, "
                  f"after mean/std={out.mean():.2f}/{out.std():.2f}, "
                  f"min/max={out.min()}/{out.max()}")
            cv2.imwrite(str(VIS_DIR / p.name), out)
        if i % 300 == 0:
            print(f"  done {i}/{len(files)}")
    print("saved to:", out_dir)


if __name__ == "__main__":
    main()