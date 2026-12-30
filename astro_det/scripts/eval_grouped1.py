# -*- coding: utf-8 -*-
# 时间 : 2026/12/25 11:10
# 作者 : mcy
# 文件 : eval_grouped.py
# -*- coding: utf-8 -*-
"""
分组评测脚本（支持 --imgsz，适配 LAMOST 微调 1024 推理）
=====================================================
用法：
  python scripts/eval_grouped.py --weights runs/train/yolo26n_baseline/weights/best.pt --dataset deepspace --imgsz 640 --tag yolo26n_baseline_deepspace
  python scripts/eval_grouped.py --weights runs/train/lamost_ft_smoke-3/weights/best.pt --dataset lamost_pre --imgsz 1024 --tag lamost_ft_smoke_lamost_pre

dataset:
  deepspace  -> data/processed/deepspace/images/test
  lamost     -> data/processed/lamost_test/images
  lamost_pre -> data/processed/lamost_pre/test/images
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

# 反序列化 GCEMA 权重时需要
try:
    from gcema import GCEMA, GCEMAWrapper  # noqa: F401
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
META = ROOT / "data" / "meta"
OUT_BASE = ROOT / "runs" / "eval"

CONF_EVAL = 0.25
CONF_MIN = 0.001
MAX_DET = 3000
IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    p = np.asarray(pred_boxes, dtype=np.float32)
    g = np.asarray(gt_boxes, dtype=np.float32)
    px1, py1, px2, py2 = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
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
    return p, r, fdr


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


def run_predict(model, image_paths, chunk_size=4, imgsz=640):
    preds = {}
    model_ms_list = []
    t0 = time.perf_counter()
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
            if hasattr(r, "speed") and isinstance(r.speed, dict):
                ms = (r.speed.get("preprocess", 0.0)
                      + r.speed.get("inference", 0.0)
                      + r.speed.get("postprocess", 0.0))
                model_ms_list.append(float(ms))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (start // max(chunk_size, 1)) % 100 == 0:
            print(f"  predicted {min(start + chunk_size, len(image_paths))}/{len(image_paths)}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / max(len(image_paths), 1)
    model_ms = float(np.mean(model_ms_list)) if model_ms_list else avg_ms
    return preds, avg_ms, model_ms


def eval_deepspace(model, out_dir, imgsz=640):
    img_dir = PROC / "deepspace" / "images" / "test"
    lbl_dir = PROC / "deepspace" / "labels" / "test"
    images = sorted(img_dir.glob("*.*"))
    preds, avg_ms, model_ms = run_predict(model, images, imgsz=imgsz)

    n_gt_total = 0
    tp_pred = fp_pred = fn_pred = 0
    per_th_scores = {float(t): [] for t in IOU_THRESHOLDS}
    per_th_tp = {float(t): [] for t in IOU_THRESHOLDS}

    for img_path in images:
        with Image.open(img_path) as im:
            w, h = im.size
        gt_boxes = read_yolo_label(lbl_dir / (img_path.stem + ".txt"), w, h)
        pred_boxes, pred_scores = preds[img_path.name]
        n_gt_total += len(gt_boxes)
        ious = iou_matrix(pred_boxes, gt_boxes)

        for t in IOU_THRESHOLDS:
            t = float(t)
            pred_m, gt_m = greedy_match_from_ious(ious, pred_scores, t)
            for s, gi in zip(pred_scores, pred_m):
                per_th_scores[t].append(s)
                per_th_tp[t].append(1 if gi != -1 else 0)

            if abs(t - 0.5) < 1e-6:
                for s, gi in zip(pred_scores, pred_m):
                    if s < CONF_EVAL:
                        continue
                    if gi != -1:
                        tp_pred += 1
                    else:
                        fp_pred += 1
                high_conf_matched = sum(
                    1 for pi, gi in enumerate(pred_m)
                    if gi != -1 and pred_scores[pi] >= CONF_EVAL
                )
                fn_pred += max(0, len(gt_boxes) - high_conf_matched)

    p, r, fdr = prf(tp_pred, fp_pred, fn_pred)
    aps = {t: compute_ap(per_th_scores[t], per_th_tp[t], n_gt_total) for t in per_th_scores}
    map50 = aps[0.5]
    map50_95 = float(np.mean(list(aps.values())))
    e2e_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    model_fps = 1000.0 / model_ms if model_ms > 0 else 0.0

    row = {
        "dataset": "deepspace_test",
        "group": "all",
        "images": len(images),
        "gt": n_gt_total,
        "precision": f"{p:.4f}",
        "recall": f"{r:.4f}",
        "mAP50": f"{map50:.4f}",
        "mAP50_95": f"{map50_95:.4f}",
        "FDR": f"{fdr:.4f}",
        "model_fps": f"{model_fps:.2f}",
        "e2e_fps": f"{e2e_fps:.2f}",
        "avg_ms": f"{avg_ms:.2f}",
        "imgsz": imgsz,
    }
    with (out_dir / "deepspace_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    print("DeepSpace:", row)
    return row


def load_lamost_meta():
    by_image = defaultdict(lambda: {
        "gt": [], "snr_group": [], "size_group": [], "bg_group": []
    })
    with (META / "group_meta_lamost.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = row["image"]
            by_image[img]["gt"].append(
                (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            )
            by_image[img]["snr_group"].append(row["snr_group"])
            by_image[img]["size_group"].append(row["size_group"])
            by_image[img]["bg_group"].append(row["bg_group"])
    return by_image


def eval_lamost(model, img_dir: Path, out_dir: Path, dataset_name: str, imgsz=640):
    images = sorted(img_dir.glob("*.jpg"))
    meta = load_lamost_meta()
    preds, avg_ms, model_ms = run_predict(model, images, imgsz=imgsz)

    ths = [float(t) for t in IOU_THRESHOLDS]
    global_scores = {t: [] for t in ths}
    global_tp = {t: [] for t in ths}
    n_gt_total = 0
    global_tp_pred = global_fp_pred = global_fn_pred = 0

    obj_groups = defaultdict(lambda: {
        "n_gt": 0,
        "tp_gt": 0,
        "scores": {t: [] for t in ths},
        "tp": {t: [] for t in ths},
    })
    bg_groups = defaultdict(lambda: {
        "n_images": 0,
        "n_gt": 0,
        "tp_gt_all": 0,
        "tp_gt_conf": 0,
        "scores": {t: [] for t in ths},
        "tp": {t: [] for t in ths},
        "tp_pred_conf": 0,
        "fp_pred_conf": 0,
        "fn_conf": 0,
    })

    all_snr_vals = ["very_low", "low", "medium", "high", "unknown"]
    all_size_vals = ["tiny", "small", "medium", "large"]

    for img_path in images:
        name = img_path.name
        info = meta.get(name)
        if info is None:
            continue
        gt_boxes = info["gt"]
        pred_boxes, pred_scores = preds[name]
        n_gt = len(gt_boxes)
        n_gt_total += n_gt
        ious = iou_matrix(pred_boxes, gt_boxes)

        bg_val = info["bg_group"][0] if info["bg_group"] else "unknown"
        bgg = bg_groups[bg_val]
        bgg["n_images"] += 1
        bgg["n_gt"] += n_gt

        snr_arr = np.array(info["snr_group"], dtype=object)
        size_arr = np.array(info["size_group"], dtype=object)

        for t in ths:
            pred_m, gt_m = greedy_match_from_ious(ious, pred_scores, t)

            for s, gi in zip(pred_scores, pred_m):
                global_scores[t].append(s)
                global_tp[t].append(1 if gi != -1 else 0)

            for s, gi in zip(pred_scores, pred_m):
                bgg["scores"][t].append(s)
                bgg["tp"][t].append(1 if gi != -1 else 0)

            if abs(t - 0.5) < 1e-6:
                bgg["tp_gt_all"] += int(gt_m.sum())

                conf_matched_gt = set()
                img_tp = img_fp = 0
                for pi, gi in enumerate(pred_m):
                    if gi != -1 and pred_scores[pi] >= CONF_EVAL:
                        conf_matched_gt.add(gi)
                        img_tp += 1
                    elif pred_scores[pi] >= CONF_EVAL:
                        img_fp += 1
                bgg["tp_gt_conf"] += len(conf_matched_gt)
                bgg["tp_pred_conf"] += img_tp
                bgg["fp_pred_conf"] += img_fp
                img_fn = max(0, n_gt - len(conf_matched_gt))
                bgg["fn_conf"] += img_fn
                global_tp_pred += img_tp
                global_fp_pred += img_fp
                global_fn_pred += img_fn

            for gtype, arr, all_vals in [
                ("snr_group", snr_arr, all_snr_vals),
                ("size_group", size_arr, all_size_vals),
            ]:
                for gv in all_vals:
                    gs = obj_groups[(gtype, gv)]
                    idxs = np.where(arr == gv)[0]
                    if abs(t - 0.5) < 1e-6:
                        gs["n_gt"] += int(len(idxs))
                        if len(idxs) > 0:
                            gs["tp_gt"] += int(gt_m[idxs].sum())
                    in_g = np.zeros(len(gt_boxes), dtype=bool)
                    if len(idxs) > 0:
                        in_g[idxs] = True
                    for s, gi in zip(pred_scores, pred_m):
                        gs["scores"][t].append(s)
                        gs["tp"][t].append(1 if (gi != -1 and in_g[gi]) else 0)

    p, r, fdr = prf(global_tp_pred, global_fp_pred, global_fn_pred)
    aps = {t: compute_ap(global_scores[t], global_tp[t], n_gt_total) for t in ths}
    map50 = aps[0.5]
    map50_95 = float(np.mean(list(aps.values())))
    e2e_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    model_fps = 1000.0 / model_ms if model_ms > 0 else 0.0

    summary_row = {
        "dataset": dataset_name,
        "group": "all",
        "images": len(images),
        "gt": n_gt_total,
        "precision": f"{p:.4f}",
        "recall": f"{r:.4f}",
        "mAP50": f"{map50:.4f}",
        "mAP50_95": f"{map50_95:.4f}",
        "FDR": f"{fdr:.4f}",
        "model_fps": f"{model_fps:.2f}",
        "e2e_fps": f"{e2e_fps:.2f}",
        "avg_ms": f"{avg_ms:.2f}",
        "imgsz": imgsz,
    }
    with (out_dir / "lamost_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        w.writeheader()
        w.writerow(summary_row)
    print(f"LAMOST({dataset_name}) all:", summary_row)

    grouped_rows = []
    for (gtype, gv), gs in sorted(obj_groups.items()):
        if gs["n_gt"] == 0:
            continue
        gap = {t: compute_ap(gs["scores"][t], gs["tp"][t], gs["n_gt"]) for t in ths}
        gr = gs["tp_gt"] / gs["n_gt"] if gs["n_gt"] > 0 else 0.0
        grouped_rows.append({
            "group_type": gtype,
            "group_value": gv,
            "n_gt": gs["n_gt"],
            "tp_gt": gs["tp_gt"],
            "fn_gt": gs["n_gt"] - gs["tp_gt"],
            "recall": f"{gr:.4f}",
            "precision": "",
            "FDR": "",
            "mAP50": f"{gap[0.5]:.4f}",
            "mAP50_95": f"{float(np.mean(list(gap.values()))):.4f}",
        })

    for bgv, gs in sorted(bg_groups.items()):
        bp, _, bfdr = prf(gs["tp_pred_conf"], gs["fp_pred_conf"], 0)
        br = gs["tp_gt_conf"] / gs["n_gt"] if gs["n_gt"] > 0 else 0.0
        gap = {t: compute_ap(gs["scores"][t], gs["tp"][t], gs["n_gt"]) for t in ths}
        grouped_rows.append({
            "group_type": "bg_group",
            "group_value": bgv,
            "n_gt": gs["n_gt"],
            "tp_gt": gs["tp_gt_conf"],
            "fn_gt": gs["n_gt"] - gs["tp_gt_conf"],
            "recall": f"{br:.4f}",
            "precision": f"{bp:.4f}",
            "FDR": f"{bfdr:.4f}",
            "mAP50": f"{gap[0.5]:.4f}",
            "mAP50_95": f"{float(np.mean(list(gap.values()))):.4f}",
        })

    fieldnames = ["group_type", "group_value", "n_gt", "tp_gt", "fn_gt",
                  "recall", "precision", "FDR", "mAP50", "mAP50_95"]
    with (out_dir / "lamost_grouped.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(grouped_rows)
    print("grouped saved:", out_dir / "lamost_grouped.csv")
    return summary_row, grouped_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", choices=["deepspace", "lamost", "lamost_pre", "all"], default="all")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    out_dir = OUT_BASE / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    if args.dataset in ("deepspace", "all"):
        eval_deepspace(model, out_dir, imgsz=args.imgsz)
    if args.dataset in ("lamost", "all"):
        eval_lamost(model, PROC / "lamost_test" / "images", out_dir, "lamost_test_raw", imgsz=args.imgsz)
    if args.dataset in ("lamost_pre", "all"):
        pre_dir = PROC / "lamost_pre" / "test" / "images"
        if pre_dir.exists():
            eval_lamost(model, pre_dir, out_dir, "lamost_test_preprocessed", imgsz=args.imgsz)
        else:
            print("[SKIP] lamost_pre dir not exists:", pre_dir)


if __name__ == "__main__":
    main()