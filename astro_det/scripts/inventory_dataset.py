# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 20:38
# 作者 : mcy
# 文件 : inventory_dataset.py
import argparse, csv, os
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".fits", ".fit"}
LBL_EXTS = {".txt"}

def count_labels(label_path):
    if not label_path.exists():
        return -1, []
    lines = [x.strip() for x in label_path.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    classes = []
    for line in lines:
        parts = line.split()
        if parts:
            try:
                classes.append(int(float(parts[0])))
            except Exception:
                pass
    return len(lines), classes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="原始数据根目录")
    ap.add_argument("--out", default="data/meta/inventory.csv")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        rel = p.relative_to(root)
        label = p.with_suffix(".txt")
        if not label.exists():
            label = p.parent.parent / "labels" / (p.stem + ".txt")
        n_obj, classes = count_labels(label)
        rows.append({
            "image": str(rel),
            "image_path": str(p),
            "label_path": str(label) if label.exists() else "",
            "has_label": int(label.exists()),
            "n_objects": n_obj,
            "classes": ";".join(map(str, sorted(set(classes)))),
            "size_bytes": p.stat().st_size,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"images: {len(rows)}")
    print(f"with label: {sum(r['has_label'] for r in rows)}")
    print(f"empty label: {sum(r['has_label'] and r['n_objects'] == 0 for r in rows)}")
    print(f"missing label: {sum(not r['has_label'] for r in rows)}")
    print("saved:", out)

if __name__ == "__main__":
    main()