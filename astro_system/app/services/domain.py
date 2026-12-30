# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 17:35
# 作者 : mcy
# 文件 : domain.py
# -*- coding: utf-8 -*-
import cv2
import numpy as np

from .config import get_float


def detect_domain(image_path):
    """
    启发式域识别（亮度优先，色差辅助）：
      暗背景 -> deepspace
      灰亮背景 -> lamost
      中间亮度且特征不典型 -> unknown
    返回 (domain, info_dict)
    """
    arr = cv2.imread(str(image_path))
    if arr is None:
        return "unknown", {"reason": "图像无法读取"}

    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32)
    mean_val = float(rgb.mean())
    rg = float(np.abs(rgb[:, :, 0] - rgb[:, :, 1]).mean())
    rb = float(np.abs(rgb[:, :, 0] - rgb[:, :, 2]).mean())
    gb = float(np.abs(rgb[:, :, 1] - rgb[:, :, 2]).mean())
    max_diff = max(rg, rb, gb)

    bright_low = get_float("domain_brightness_low", 60.0)
    bright_high = get_float("domain_brightness_high", 100.0)
    diff_thresh = get_float("domain_rgb_diff_thresh", 8.0)

    info = {
        "mean_val": round(mean_val, 2),
        "max_channel_diff": round(max_diff, 2),
        "bright_low": bright_low,
        "bright_high": bright_high,
        "diff_thresh": diff_thresh,
    }

    if mean_val < bright_low:
        # 暗背景：即使色差小，也归入 DeepSpace（部分深空图接近灰度）
        domain = "deepspace"
        if max_diff > diff_thresh:
            info["reason"] = f"暗背景(均值{mean_val:.1f})且有颜色差异({max_diff:.1f})"
        else:
            info["reason"] = f"暗背景(均值{mean_val:.1f})，色差较小({max_diff:.1f})，按暗背景归入 DeepSpace"
    elif mean_val > bright_high:
        # 灰亮背景：归入 LAMOST
        domain = "lamost"
        if max_diff < diff_thresh:
            info["reason"] = f"灰亮背景(均值{mean_val:.1f})且近灰度(差{max_diff:.1f})"
        else:
            info["reason"] = f"灰亮背景(均值{mean_val:.1f})，按高亮背景归入 LAMOST"
    else:
        # 中间亮度：看色差辅助判断
        if max_diff > diff_thresh:
            domain = "deepspace"
            info["reason"] = f"中等亮度(均值{mean_val:.1f})但有明显颜色差异({max_diff:.1f})"
        else:
            domain = "unknown"
            info["reason"] = f"特征不典型(均值{mean_val:.1f}, 通道差{max_diff:.1f})"

    return domain, info