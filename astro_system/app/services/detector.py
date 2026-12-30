# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:16
# 作者 : mcy
# 文件 : detector.py
# -*- coding: utf-8 -*-
import math
import time
from pathlib import Path

import cv2
import numpy as np
from django.core.files.base import ContentFile

from app.models import AlertItem, DetectionRecord
from app.services.config import get_bool, get_float, get_int
from app.services.domain import detect_domain
from app.services.model_loader import get_model
from app.services.preprocess import preprocess_lamost

LEVEL_ORDER = {"": 0, "watch": 1, "alert": 2, "severe": 3}


def _level_for_conf(conf, watch, alert, severe):
    if conf >= severe:
        return "severe"
    if conf >= alert:
        return "alert"
    if conf >= watch:
        return "watch"
    return ""


def _max_level(levels):
    best = ""
    for lv in levels:
        if LEVEL_ORDER.get(lv, 0) > LEVEL_ORDER.get(best, 0):
            best = lv
    return best


def _target_stats(gray, box):
    """计算目标级 SNR、尺寸、对比度。"""
    h_img, w_img = gray.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, int(math.floor(x1)))
    y1 = max(0, int(math.floor(y1)))
    x2 = min(w_img, int(math.ceil(x2)))
    y2 = min(h_img, int(math.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = gray[y1:y2, x1:x2].astype(np.float32)
    peak = float(np.max(patch))

    pad = max(5, int(max(x2 - x1, y2 - y1) * 1.5))
    ex1, ey1 = max(0, x1 - pad), max(0, y1 - pad)
    ex2, ey2 = min(w_img, x2 + pad), min(h_img, y2 + pad)

    ring = gray[ey1:ey2, ex1:ex2].astype(np.float32).copy()
    rx1, ry1 = x1 - ex1, y1 - ey1
    rx2, ry2 = x2 - ex1, y2 - ey1
    ring[ry1:ry2, rx1:rx2] = np.nan
    bg_pixels = ring[~np.isnan(ring)]

    if bg_pixels.size < 10:
        bg_pixels = gray.astype(np.float32).ravel()

    bg_med = float(np.median(bg_pixels))
    mad = float(np.median(np.abs(bg_pixels - bg_med)))
    sigma = 1.4826 * mad
    if sigma < 1e-3:
        sigma = float(np.std(bg_pixels)) + 1e-3

    snr = (peak - bg_med) / max(sigma, 1e-3)
    contrast = (peak - bg_med) / (peak + bg_med + 1e-3)
    size_px = float(max(x2 - x1, y2 - y1))

    return {
        "snr": float(snr),
        "contrast": float(contrast),
        "size_px": size_px,
    }


def _draw_result(infer_path, alerts):
    vis = cv2.imread(str(infer_path))
    if vis is None:
        return None
    colors = {
        "severe": (0, 0, 255),
        "alert": (0, 165, 255),
        "watch": (0, 255, 0),
    }
    for a in alerts:
        x1, y1, x2, y2 = int(a["x1"]), int(a["y1"]), int(a["x2"]), int(a["y2"])
        color = colors.get(a["level"], (255, 255, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        text = f"{a['level']} {a['confidence']:.2f}"
        cv2.putText(vis, text, (x1, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", vis)
    if not ok:
        return None
    return buf.tobytes()


def execute_detection(record: DetectionRecord, domain_override: str = None,
                      preprocess_override: dict = None, request=None):
    """
    对已有 DetectionRecord（original_image 已保存）执行完整检测流程，
    更新 record 并创建 AlertItem。
    """
    t_start = time.perf_counter()

    try:
        original_path = Path(record.original_image.path)
    except Exception as e:
        record.status = "failed"
        record.error_message = f"原始图像路径无效: {e}"
        record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        record.save()
        return record

    if not original_path.exists():
        record.status = "failed"
        record.error_message = "原始图像文件不存在"
        record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        record.save()
        return record

    # 1. 域识别
    domain_auto, info = detect_domain(original_path)
    domain = domain_override if domain_override in ("deepspace", "lamost") else domain_auto

    record.domain_auto = domain_auto
    record.domain_overridden = bool(domain_override and domain != domain_auto)
    record.domain = domain

    if domain == "unknown":
        record.status = "failed"
        record.error_message = f"无法自动识别图像域：{info.get('reason', '')}，请手动选择 DeepSpace 或 LAMOST 模型"
        record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        record.save()
        return record

    # 2. 阈值与预处理参数
    watch = get_float(f"{domain}_conf_watch", 0.25)
    alert = get_float(f"{domain}_conf_alert", 0.30)
    severe = get_float(f"{domain}_conf_severe", 0.50)

    record.conf_watch = watch
    record.conf_alert = alert
    record.conf_severe = severe

    # 3. 预处理 / 推理图
    infer_path = original_path
    processed_bytes = None
    preprocess_params = {}

    if domain == "lamost":
        bg_sigma = get_float("lamost_bg_sigma", 20.0)
        denoise = get_bool("lamost_denoise", True)
        sat_thresh = get_int("lamost_sat_thresh", 250)
        asinh_k = get_float("lamost_asinh_k", 5.0)

        if preprocess_override:
            if preprocess_override.get("bg_sigma") is not None:
                bg_sigma = float(preprocess_override["bg_sigma"])
            if preprocess_override.get("denoise") is not None:
                denoise = bool(preprocess_override["denoise"])
            if preprocess_override.get("sat_thresh") is not None:
                sat_thresh = int(preprocess_override["sat_thresh"])
            if preprocess_override.get("asinh_k") is not None:
                asinh_k = float(preprocess_override["asinh_k"])

        preprocess_params = {
            "bg_sigma": bg_sigma,
            "denoise": denoise,
            "sat_thresh": sat_thresh,
            "asinh_k": asinh_k,
        }

        gray = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            record.status = "invalid"
            record.error_message = "无法解码图像（LAMOST 预处理失败）"
            record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            record.save()
            return record

        pre_u8 = preprocess_lamost(
            gray, bg_sigma=bg_sigma, denoise=denoise,
            sat_thresh=sat_thresh, asinh_k=asinh_k
        )
        ok, buf = cv2.imencode(".jpg", pre_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            record.status = "failed"
            record.error_message = "预处理图像编码失败"
            record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            record.save()
            return record
        processed_bytes = buf.tobytes()

        processed_name = f"{original_path.stem}_pre.jpg"
        record.processed_image.save(processed_name, ContentFile(processed_bytes), save=False)
        infer_path = Path(record.processed_image.path)

    record.preprocess_params = preprocess_params

    # 4. 加载模型并推理
    try:
        model, meta = get_model(domain)
    except Exception as e:
        record.status = "failed"
        record.error_message = f"模型加载失败: {e}"
        record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        record.save()
        return record

    record.model_name = meta.name
    record.model_version = meta.name
    # 推理尺寸优先取「阈值与系统配置」中的值，未配置时回退到模型元信息
    try:
        infer_imgsz = get_int(f"{domain}_imgsz", meta.imgsz)
    except (TypeError, ValueError):
        infer_imgsz = meta.imgsz
    record.imgsz = infer_imgsz

    try:
        t0 = time.perf_counter()
        res = model.predict(
            source=str(infer_path),
            conf=watch,
            iou=0.7,
            imgsz=infer_imgsz,
            max_det=3000 if domain == "lamost" else 300,
            verbose=False,
            device=0,
        )[0]
        infer_ms = int((time.perf_counter() - t0) * 1000)
    except Exception as e:
        record.status = "failed"
        record.error_message = f"推理失败: {e}"
        record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        record.save()
        return record

    boxes = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for b, c in zip(xyxy, confs):
            boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)))

    # 5. 目标级统计 + 告警分级
    gray_for_stats = cv2.imread(str(infer_path), cv2.IMREAD_GRAYSCALE)
    if gray_for_stats is None:
        gray_for_stats = np.zeros((10, 10), dtype=np.uint8)

    alert_dicts = []
    for x1, y1, x2, y2, conf in boxes:
        level = _level_for_conf(conf, watch, alert, severe)
        if not level:
            continue
        stats = _target_stats(gray_for_stats, (x1, y1, x2, y2))
        if stats is None:
            continue
        is_weak = bool(stats["snr"] < 5.0 or stats["size_px"] < 16.0)
        alert_dicts.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "confidence": conf,
            "snr": stats["snr"],
            "size_px": stats["size_px"],
            "contrast": stats["contrast"],
            "is_weak": is_weak,
            "level": level,
        })

    # 6. 画叠加图
    result_bytes = _draw_result(infer_path, alert_dicts)
    if result_bytes is not None:
        result_name = f"{original_path.stem}_res.jpg"
        record.result_image.save(result_name, ContentFile(result_bytes), save=False)

    # 7. 更新 record 并创建 AlertItem
    record.n_objects = len(boxes)
    record.n_alerts = len(alert_dicts)
    record.max_level = _max_level([a["level"] for a in alert_dicts])
    record.status = "success"
    record.error_message = ""
    record.elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    record.save()

    alert_items = []
    for a in alert_dicts:
        alert_items.append(AlertItem(
            record=record,
            bbox_x1=a["x1"], bbox_y1=a["y1"],
            bbox_x2=a["x2"], bbox_y2=a["y2"],
            confidence=a["confidence"],
            snr=a["snr"],
            size_px=a["size_px"],
            contrast=a["contrast"],
            is_weak=a["is_weak"],
            level=a["level"],
        ))
    if alert_items:
        AlertItem.objects.bulk_create(alert_items)

    try:
        from app.services.notify import notify_detection_alerts
        notify_detection_alerts(record, request=request)
    except Exception:
        # 邮件通知是可选功能，失败不应影响检测结果与主流程
        pass

    return record


def create_detection_from_path(source_path: Path, user=None, domain_override: str = None,
                               original_name: str = None, preprocess_override: dict = None,
                               request=None):
    """从本地路径创建检测记录并执行检测（用于测试命令或批处理）。"""
    source_path = Path(source_path)
    record = DetectionRecord(
        user=user,
        status="failed",
        domain=domain_override or "unknown",
    )
    with source_path.open("rb") as f:
        record.original_image.save(
            original_name or source_path.name,
            ContentFile(f.read()),
            save=False,
        )
    record.save()
    return execute_detection(record, domain_override=domain_override,
                             preprocess_override=preprocess_override, request=request)
