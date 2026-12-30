# -*- coding: utf-8 -*-
# 时间 : 2026/12/28 22:05
# 作者 : mcy
# 文件 : eval_threshold_sweep_lamost.py
# -*- coding: utf-8 -*-
"""
LAMOST 预处理测试集置信度阈值扫描
用法：
  python scripts/eval_threshold_sweep_lamost.py --models lamost_ft_yolo26n_50e lamost_gcema_v3_50e --imgsz 1024
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

# 反序列化 GCEMA 权重
try:
    from gcema import GCEMA, GCEMAWrapper  # noqa: F401
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_BASE = ROOT / "runs" / "eval" / "threshold_sweep_lamost"

CONF_MIN = 0.001
MAX_DET = 3000
IOU_THRESH = 0.5
SWEEP_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
SUMMARY_THRESHOLDS = [0.10, 0.25, 0.50]

MODEL_ZOO = {
    "lamost_ft_yolo26n_50e": ROOT / "runs" / "train" / "lamost_ft_yolo26n_50e" / "weights" / "best.pt",
    "lamost_gcema_v3_50e": ROOT / "runs" / "train" / "lamost_gcema_v3_50e" / "weights" / "best.pt",
    "lamost_gcema_v3_fixed_50e": ROOT / "runs" / "train" / "lamost_gcema_v3_fixed_50e" / "weights" / "best.pt",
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


def greedy_match(ious, pred_scores, thresh=0.5):
    n_pred, n_gt = ious.shape
    pred_m = np.full(n_pred, -1, dtype=np.int32)
    gt_m = np.zeros(n_gt, dtype=bool)
    if n_pred == 0 or n_gt == 0:
        return pred_m, gt_m
    order = np.argsort(-np.asarray(pred_scores))
    for pi in order:
        row = ious[pi].copy()
        row[gt_m] = -1.0
        gi = int(np.argmax(row))
        if row[gi] >= thresh:
            gt_m[gi] = True
            pred_m[pi] = gi
    return pred_m, gt_m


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


def run_predict(model, image_paths, chunk_size=2, imgsz=1024):
    preds = {}
    for start in range(0, len(image_paths), chunk_size):
        chunk = image_paths[start:start + chunk_size]
        try:
            results = model.predict(
                source=[str(p) for p in chunk],
                conf=CONF_MIN,
                iou=0.7,
                imgsz=imgsz,
                batch=len(chunk),
                max_det=MAX_DET,
                verbose=False,
                device=0,
                stream=False,
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if chunk_size > 1:
                print("  OOM, fallback to chunk_size=1")
                return run_predict(model, image_paths, chunk_size=1, imgsz=imgsz)
            raise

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
        if (start // max(chunk_size, 1)) % 100 == 0:
            print(f"  predicted {min(start + chunk_size, len(image_paths))}/{len(image_paths)}")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()

    tags = list(MODEL_ZOO.keys()) if args.models == ["all"] else args.models

    img_dir = PROC / "lamost_pre" / "test" / "images"
    lbl_dir = PROC / "lamost_pre" / "test" / "labels"
    images = sorted(img_dir.glob("*.jpg"))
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
            print("[SKIP]", tag, weights)
            continue

        print(f"\n=== {tag} ===")
        model = YOLO(str(weights))
        preds = run_predict(model, images, imgsz=args.imgsz)

        n_gt_total = sum(len(gt_map[p.name]) for p in images)

        per_img = []
        for p in images:
            gt_boxes = gt_map[p.name]
            pred_boxes, pred_scores = preds[p.name]
            ious = iou_matrix(pred_boxes, gt_boxes)
            pred_m, gt_m = greedy_match(ious, pred_scores, IOU_THRESH)
            per_img.append((len(gt_boxes), pred_scores, pred_m))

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

        best = max(sweep_rows, key=lambda x: float(x["f1"]))
        print(f"  best F1 @ conf={best['conf_thresh']}: "
              f"P={best['precision']}, R={best['recall']}, FDR={best['fdr']}, F1={best['f1']}")

        OUT_BASE.mkdir(parents=True, exist_ok=True)
        with (OUT_BASE / f"{tag}_sweep.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

        all_sweep.extend(sweep_rows)
        best_rows.append({
            "model_tag": tag,
            "best_conf": best["conf_thresh"],
            "precision": best["precision"],
            "recall": best["recall"],
            "fdr": best["fdr"],
            "f1": best["f1"],
        })

    if all_sweep:
        summary = [r for r in all_sweep
                   if r["conf_thresh"] in [f"{t:.2f}" for t in SUMMARY_THRESHOLDS]]
        with (OUT_BASE / "summary_at_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
    if best_rows:
        with (OUT_BASE / "summary_best_f1.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(best_rows[0].keys()))
            w.writeheader()
            w.writerows(best_rows)

    print("\nSaved to:", OUT_BASE)


if __name__ == "__main__":
    main()