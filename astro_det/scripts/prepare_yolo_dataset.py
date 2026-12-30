# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:41
# 作者 : mcy
# 文件 : prepare_yolo_dataset.py.py
import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\code_study_program\code\pycharm\github_program\AST-Graduation\astro_det")
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
META = ROOT / "data" / "meta"
CONF = ROOT / "configs"

DEEP_AUG = RAW / "DeepSpace_augmented"
LAMOST_TEST = RAW / "LAMOST" / "test"

SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}


def parse_deep_label(p: Path):
    lines = [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    objs, whole, classes = [], False, set()
    for l in lines:
        parts = l.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        classes.add(c)
        cx, cy, w, h = map(float, parts[1:5])
        if w >= 0.99 and h >= 0.99:
            whole = True
        objs.append((c, cx, cy, w, h))
    return objs, whole, classes


def rot_ellipse_to_bbox(xc, yc, a, b, theta):
    ct, st = math.cos(theta), math.sin(theta)
    hw = math.sqrt((a * ct) ** 2 + (b * st) ** 2)
    hh = math.sqrt((a * st) ** 2 + (b * ct) ** 2)
    return xc - hw, yc - hh, xc + hw, yc + hh


def read_lamost_gt(p: Path):
    lines = [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    if not lines:
        return []
    n = int(float(lines[0]))
    rows = []
    for l in lines[1:1 + n]:
        parts = l.split()
        if len(parts) >= 5:
            rows.append(tuple(map(float, parts[:5])))
    return rows


def read_snr_file(p: Path):
    if not p.exists():
        return None
    vals = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            vals.append(float(s))
        except Exception:
            vals.append(float("nan"))
    return vals


def snr_group(v, has_snr):
    if not has_snr or v is None or not math.isfinite(v):
        return "unknown"
    if v < 1:
        return "very_low"
    if v < 5:
        return "low"
    if v < 20:
        return "medium"
    return "high"


def size_group(size_px):
    if size_px < 4:
        return "tiny"
    if size_px < 8:
        return "small"
    if size_px < 16:
        return "medium"
    return "large"


def bg_group(n_objects):
    if n_objects < 10:
        return "low"
    if n_objects < 50:
        return "medium"
    return "high"


def prepare_deepspace(dry_run: bool):
    rows = []
    stats = Counter()
    for raw_split, out_split in SPLIT_MAP.items():
        img_dir = DEEP_AUG / raw_split / "images"
        lbl_dir = DEEP_AUG / raw_split / "labels"
        out_img = PROC / "deepspace" / "images" / out_split
        out_lbl = PROC / "deepspace" / "labels" / out_split
        if not dry_run:
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)

        img_map = {p.stem: p for p in img_dir.glob("*.*")}
        for lbl in sorted(lbl_dir.glob("*.txt")):
            stem = lbl.stem
            img = img_map.get(stem)
            objs, whole, classes = parse_deep_label(lbl)
            if classes - {0}:
                stats["non_zero_class"] += 1
            if img is None:
                stats["missing_image"] += 1
                continue

            m = re.match(r"^(\d+)_", stem)
            prefix = m.group(1) if m else ""
            included = 1
            if raw_split == "train" and whole:
                included = 0
                stats["filtered_whole_box_train"] += 1

            if included and not dry_run:
                dst_img = out_img / img.name
                dst_lbl = out_lbl / (stem + ".txt")
                if not dst_img.exists():
                    shutil.copy2(img, dst_img)
                shutil.copy2(lbl, dst_lbl)
            rows.append({
                "image": img.name,
                "original_prefix": prefix,
                "split": out_split,
                "n_objects": len(objs),
                "is_whole_box": int(whole),
                "included": included,
            })
            stats[f"{out_split}_included"] += included
            stats[f"{out_split}_total"] += 1
    return rows, stats


def prepare_lamost(dry_run: bool):
    out_img = PROC / "lamost_test" / "images"
    out_lbl = PROC / "lamost_test" / "labels"
    if not dry_run:
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

    target_rows, image_rows = [], []
    stats = Counter()
    gt_files = sorted((LAMOST_TEST / "gt_norm").glob("*.txt"))
    for idx, gt in enumerate(gt_files, 1):
        stem = gt.stem
        img_src = LAMOST_TEST / "images" / (stem + ".png")
        if not img_src.exists():
            stats["missing_image"] += 1
            continue
        objs = read_lamost_gt(gt)
        snr_vals = read_snr_file(LAMOST_TEST / "snr_txt_1534" / (stem + ".txt"))
        if snr_vals is None:
            stats["missing_snr_file"] += 1

        with Image.open(img_src) as im:
            W, H = im.size
            if not dry_run:
                dst_img = out_img / (stem + ".jpg")
                if not dst_img.exists():
                    im.convert("RGB").save(dst_img, quality=95)

        yolo_lines = []
        for j, (xc, yc, a, b, theta) in enumerate(objs):
            x1, y1, x2, y2 = rot_ellipse_to_bbox(xc, yc, a, b, theta)
            x1, x2 = max(0.0, min(W, x1)), max(0.0, min(W, x2))
            y1, y2 = max(0.0, min(H, y1)), max(0.0, min(H, y2))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0 or not all(map(math.isfinite, [x1, y1, x2, y2])):
                stats["invalid_bbox"] += 1
                continue
            cx = (x1 + x2) / 2.0 / W
            cy = (y1 + y2) / 2.0 / H
            nw = bw / W
            nh = bh / H
            if nw <= 0 or nh <= 0:
                continue
            nw, nh = min(nw, 1.0), min(nh, 1.0)
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            snr = float("nan")
            has_snr = 0
            if snr_vals is not None and j < len(snr_vals) and math.isfinite(snr_vals[j]):
                snr = snr_vals[j]
                has_snr = 1
            else:
                stats["missing_snr_value"] += 1

            size_px = max(bw, bh)
            area_px = bw * bh
            sg = snr_group(snr, has_snr)
            zg = size_group(size_px)
            bg = bg_group(len(objs))
            target_rows.append({
                "image": stem + ".jpg",
                "target_idx": j,
                "xc": f"{xc:.3f}",
                "yc": f"{yc:.3f}",
                "a": f"{a:.3f}",
                "b": f"{b:.3f}",
                "theta": f"{theta:.6f}",
                "x1": f"{x1:.3f}",
                "y1": f"{y1:.3f}",
                "x2": f"{x2:.3f}",
                "y2": f"{y2:.3f}",
                "size_px": f"{size_px:.3f}",
                "area_px": f"{area_px:.3f}",
                "snr": "" if not math.isfinite(snr) else f"{snr:.6f}",
                "has_snr": has_snr,
                "snr_group": sg,
                "size_group": zg,
                "n_objects": len(objs),
                "bg_group": bg,
            })
            stats[f"snr_{sg}"] += 1
            stats[f"size_{zg}"] += 1
            stats[f"bg_{bg}"] += 1

        if not dry_run:
            (out_lbl / (stem + ".txt")).write_text("\n".join(yolo_lines), encoding="utf-8")

        image_rows.append({
            "image": stem + ".jpg",
            "n_objects": len(objs),
            "n_written": len(yolo_lines),
            "has_snr_file": int(snr_vals is not None),
            "n_snr": len(snr_vals) if snr_vals is not None else 0,
            "width": W,
            "height": H,
            "bg_group": bg_group(len(objs)),
        })
        stats["images_processed"] += 1
        if idx % 500 == 0:
            print(f"LAMOST {idx}/{len(gt_files)} ...")

    return target_rows, image_rows, stats


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("free space GB:", round(shutil.disk_usage(ROOT).free / 1e9, 2))
    print("dry_run:", args.dry_run)

    deep_rows, deep_stats = prepare_deepspace(args.dry_run)
    lam_rows, lam_img_rows, lam_stats = prepare_lamost(args.dry_run)

    if not args.dry_run:
        META.mkdir(parents=True, exist_ok=True)
        CONF.mkdir(parents=True, exist_ok=True)
        write_csv(META / "split_deepspace.csv", deep_rows,
                  ["image", "original_prefix", "split", "n_objects", "is_whole_box", "included"])
        write_csv(META / "group_meta_lamost.csv", lam_rows,
                  ["image", "target_idx", "xc", "yc", "a", "b", "theta", "x1", "y1", "x2", "y2",
                   "size_px", "area_px", "snr", "has_snr", "snr_group", "size_group",
                   "n_objects", "bg_group"])
        write_csv(META / "split_lamost.csv", lam_img_rows,
                  ["image", "n_objects", "n_written", "has_snr_file", "n_snr", "width", "height", "bg_group"])

        deep_yaml = f"""path: {(PROC / 'deepspace').as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: target
"""
        (CONF / "deepspace_yolo.yaml").write_text(deep_yaml, encoding="utf-8")

        lam_yaml = f"""path: {(PROC / 'lamost_test').as_posix()}
train: images
val: images
names:
  0: target
"""
        (CONF / "lamost_test.yaml").write_text(lam_yaml, encoding="utf-8")

        summary = {
            "deepspace": dict(deep_stats),
            "lamost": dict(lam_stats),
            "deepspace_images": len(deep_rows),
            "lamost_images": len(lam_img_rows),
            "lamost_targets": len(lam_rows),
        }
        (META / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("DEEPSPACE stats:", dict(deep_stats))
        print("LAMOST stats:", dict(lam_stats))
        print("LAMOST images:", len(lam_img_rows), "targets:", len(lam_rows))


if __name__ == "__main__":
    main()