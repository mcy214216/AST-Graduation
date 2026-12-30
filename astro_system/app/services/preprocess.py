# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 17:35
# 作者 : mcy
# 文件 : preprocess.py
# -*- coding: utf-8 -*-
import cv2
import numpy as np


def preprocess_lamost(gray_u8, bg_sigma=20.0, denoise=True, sat_thresh=250, asinh_k=5.0):
    """
    LAMOST 预处理：
      1. 饱和亮星/坏像素抑制
      2. 背景估计与减除
      3. 3x3 轻度去噪
      4. 正残差 asinh 拉伸
    返回 uint8 灰度图。
    """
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
    high = float(np.percentile(pos, 99.9))
    if high <= 1e-6:
        high = float(pos.max()) + 1e-6

    norm = np.clip(pos / high, 0.0, 1.0)
    norm = np.arcsinh(asinh_k * norm) / np.arcsinh(asinh_k)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)