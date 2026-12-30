# -*- coding: utf-8 -*-
# 时间 : 2026/12/26 20:43
# 作者 : mcy
# 文件 : eval_threshold_sweep.py
# -*- coding: utf-8 -*-
"""
DeepSpace test 置信度阈值扫描
============================
对多个模型一次推理，按不同 conf 阈值重算 P/R/FDR/F1，mAP 与阈值无关单独给出。
用法：
  python scripts/eval_threshold_sweep.py --models all
  python scripts/eval_threshold_sweep.py --models yolo26n_baseline rtdetr_l_baseline
输出：
  runs/eval/threshold_sweep/<tag>_sweep.csv
  runs/eval/threshold_sweep/summary_at_thresholds.csv
  runs/eval/threshold_sweep/summary_best_f1.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
try:
    from gcema import GCEMA, GCEMAWrapper  # noqa: F401
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_BASE = ROOT / "runs" / "eval" / "threshold_sweep"

CONF_MIN = 0.001
MAX_DET = 3000
IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)
SWEEP_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
SUMMARY_THRESHOLDS = [0.10, 0.25, 0.50]

MODEL_ZOO = {
    "yolo26n_baseline": ROOT / "runs" / "train" / "yolo26n_baseline" / "weights" / "best.pt",
    "yolo26n_gcema_v2_baseline": ROOT / "runs" / "train" / "yolo26n_gcema_v2_baseline" / "weights" / "best.pt",
    "yolov8n_baseline": ROOT / "runs" / "train" / "yolov8n_baseline" / "weights" / "best.pt",
    "yolov8s_baseline": ROOT / "runs" / "train" / "yolov8s_baseline" / "weights" / "best.pt",
    "rtdetr_l_baseline": ROOT / "runs" / "train" / "rtdetr_l_baseline" / "weights" / "best.pt",
    "yolo26n_gcema_v3_p34_baseline": ROOT / "runs" / "train" / "yolo26n_gcema_v3_p34_baseline" / "weights" / "best.pt",
}

def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    p = np.asarray(pred_boxes, dtype=np.float32)
    g = np.asarray(gt_boxes, dtype=np.float32)
    px1, py1, px2, py2 = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    ix1, iy1 = np.maximum(px1, gx1), np.maximum(py1, gy1)
    ix2, iy2 = np.minimum(px2, gx2), np.minimum(py2, gy2)
    iw, ih = np.maximum(0.0, ix2 - ix1), np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_p = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    area_g = np.maximum(0.0, gx2 - gx1) * np.maximum(0.0, gy2 - gy1)
    union = area_p + area_g - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_match_from_ious(ious, pred_scores, iou_thresh):
    n_pred, n_gt = ious.shape
    pred_matched_gt = np.full(n_pred, -1, dtype=np.int32)
    gt_matched = np.zeros(n_gt, dtype=bool)
    if n_pred == 0 or n_gt == 0:
        return pred_matched_gt, gt_matched
    order = np.argsort(-np.asarray(pred_scores))
    for pi in order:
        row = ious[pi].copy()
        row[gt_matched] = -1.0
        gi = int(np.argmax(row))
        if row[gi] >= iou_thresh:
            gt_matched[gi] = True
            pred_matched_gt[pi] = gi
    return pred_matched_gt, gt_matched


def compute_ap(conf_scores, is_tp, n_gt):
    if n_gt == 0 or len(conf_scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(conf_scores))
    tp = np.asarray(is_tp, dtype=np.float32)[order]
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / n_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    fdr = fp / (tp + fp) if tp + fp > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, fdr, f1


def read_yolo_label(path: Path, w: int, h: int):
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = map(float, parts[:5])
        boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                      (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def run_predict(model, image_paths, chunk_size=4):
    preds = {}
    for start in range(0, len(image_paths), chunk_size):
        chunk = image_paths[start:start + chunk_size]
        results = model.predict(
            source=[str(p) for p in chunk],
            conf=CONF_MIN,
            iou=0.7,
            imgsz=640,
            batch=len(chunk),
            max_det=MAX_DET,
            verbose=False,
            device=0,
            stream=False,
        )
        for img_path, r in zip(chunk, results):
            boxes, scores = [], []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                boxes = [tuple(map(float, b[:4])) for b in xyxy]
                scores = [float(c) for c in conf]
            preds[img_path.name] = (boxes, scores)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return preds


def sweep_one_model(tag, weights, images, gt_map, out_dir):
    print(f"\n=== {tag} ===")
    model = YOLO(str(weights))
    preds = run_predict(model, images)

    n_gt_total = sum(len(gt_map[p.name]) for p in images)

    # 全量预测按 IoU=0.5 匹配一次，记录每个预测匹配的 GT 索引
    per_img = []
    for p in images:
        gt_boxes = gt_map[p.name]
        pred_boxes, pred_scores = preds[p.name]
        ious = iou_matrix(pred_boxes, gt_boxes)
        pred_m, gt_m = greedy_match_from_ious(ious, pred_scores, 0.5)
        per_img.append((len(gt_boxes), pred_scores, pred_m))

    # 阈值扫描 P/R/FDR/F1
    sweep_rows = []
    for th in SWEEP_THRESHOLDS:
        tp = fp = 0
        matched_gts = set()
        for img_idx, (n_gt, scores, matched_gt) in enumerate(per_img):
            for s, mg in zip(scores, matched_gt):
                if s >= th:
                    if mg != -1:
                        tp += 1
                        matched_gts.add((img_idx, int(mg)))
                    else:
                        fp += 1
        fn = n_gt_total - len(matched_gts)
        p_val, r_val, fdr_val, f1_val = prf(tp, fp, fn)
        sweep_rows.append({
            "model_tag": tag,
            "conf_thresh": f"{th:.2f}",
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": f"{p_val:.4f}",
            "recall": f"{r_val:.4f}",
            "fdr": f"{fdr_val:.4f}",
            "f1": f"{f1_val:.4f}",
        })

    # mAP50 / mAP50-95（与阈值无关）
    ths = [float(t) for t in IOU_THRESHOLDS]
    per_th_scores = {t: [] for t in ths}
    per_th_tp = {t: [] for t in ths}
    for p in images:
        gt_boxes = gt_map[p.name]
        pred_boxes, pred_scores = preds[p.name]
        ious = iou_matrix(pred_boxes, gt_boxes)
        for t in ths:
            pred_m, _ = greedy_match_from_ious(ious, pred_scores, t)
            for s, mg in zip(pred_scores, pred_m):
                per_th_scores[t].append(s)
                per_th_tp[t].append(1 if mg != -1 else 0)
    aps = {t: compute_ap(per_th_scores[t], per_th_tp[t], n_gt_total) for t in ths}
    map50 = aps[0.5]
    map50_95 = float(np.mean(list(aps.values())))

    for row in sweep_rows:
        row["mAP50"] = f"{map50:.4f}"
        row["mAP50_95"] = f"{map50_95:.4f}"

    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = out_dir / f"{tag}_sweep.csv"
    with sweep_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    best = max(sweep_rows, key=lambda x: float(x["f1"]))
    print(f"  saved {sweep_path}")
    print(f"  best F1: conf={best['conf_thresh']}, F1={best['f1']}, "
          f"P={best['precision']}, R={best['recall']}, FDR={best['fdr']}")
    return sweep_rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"])
    args = ap.parse_args()

    tags = list(MODEL_ZOO.keys()) if args.models == ["all"] else args.models
    for tag in tags:
        if tag not in MODEL_ZOO:
            print("[SKIP] unknown tag:", tag)
            continue
        if not MODEL_ZOO[tag].exists():
            print("[SKIP] missing weights:", MODEL_ZOO[tag])
            continue

    img_dir = PROC / "deepspace" / "images" / "test"
    lbl_dir = PROC / "deepspace" / "labels" / "test"
    images = sorted(img_dir.glob("*.*"))
    gt_map = {}
    for p in images:
        with Image.open(p) as im:
            w, h = im.size
        gt_map[p.name] = read_yolo_label(lbl_dir / (p.stem + ".txt"), w, h)

    all_sweep = []
    best_rows = []
    for tag in tags:
        weights = MODEL_ZOO.get(tag)
        if weights is None or not weights.exists():
            continue
        sweep_rows, best = sweep_one_model(tag, weights, images, gt_map, OUT_BASE)
        all_sweep.extend(sweep_rows)
        best_rows.append({
            "model_tag": tag,
            "best_conf": best["conf_thresh"],
            "precision": best["precision"],
            "recall": best["recall"],
            "fdr": best["fdr"],
            "f1": best["f1"],
            "mAP50": best["mAP50"],
            "mAP50_95": best["mAP50_95"],
        })

    # 汇总：固定阈值 0.10/0.25/0.50
    summary_rows = []
    for row in all_sweep:
        if row["conf_thresh"] in [f"{t:.2f}" for t in SUMMARY_THRESHOLDS]:
            summary_rows.append(row)
    if summary_rows:
        with (OUT_BASE / "summary_at_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if best_rows:
        with (OUT_BASE / "summary_best_f1.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(best_rows[0].keys()))
            w.writeheader()
            w.writerows(best_rows)

    print("\nSaved to:", OUT_BASE)
    print("Files:")
    print("  summary_at_thresholds.csv")
    print("  summary_best_f1.csv")
    print("  <tag>_sweep.csv")


if __name__ == "__main__":
    main()