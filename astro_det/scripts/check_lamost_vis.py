# -*- coding: utf-8 -*-
# 时间 : 2026/12/25 22:02
# 作者 : mcy
# 文件 : check_lamost_vis.py
# -*- coding: utf-8 -*-
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
META = ROOT / "data" / "meta"
OUT = ROOT / "runs" / "eval" / "vis"
OUT.mkdir(parents=True, exist_ok=True)

WEIGHTS = ROOT / "runs" / "train" / "yolo26n_baseline" / "weights" / "best.pt"


def stats(paths, name):
    print(f"=== {name} ===")
    for p in paths[:3]:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        print(p.name, "size=", im.size, "min/max/mean/std=",
              arr.min(), arr.max(), arr.mean().round(2), arr.std().round(2))


def load_lamost_meta():
    by_img = {}
    with (META / "group_meta_lamost.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_img.setdefault(row["image"], []).append(
                (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            )
    return by_img


def main():
    ds_imgs = sorted((PROC / "deepspace" / "images" / "test").glob("*.*"))[:3]
    lam_imgs = sorted((PROC / "lamost_test" / "images").glob("*.jpg"))[:3]
    stats(ds_imgs, "DeepSpace test")
    stats(lam_imgs, "LAMOST test")

    meta = load_lamost_meta()
    model = YOLO(str(WEIGHTS))

    # 看 5 张 LAMOST 的预测置信度和框大小
    sample_imgs = sorted((PROC / "lamost_test" / "images").glob("*.jpg"))[:5]
    for p in sample_imgs:
        r = model.predict(str(p), conf=0.001, iou=0.7, imgsz=640,
                          max_det=3000, verbose=False, device=0)[0]
        n = len(r.boxes) if r.boxes is not None else 0
        print(f"\n{p.name}: preds(conf>=0.001)={n}")
        if n:
            confs = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            order = np.argsort(-confs)[:5]
            for i in order:
                w = xyxy[i, 2] - xyxy[i, 0]
                h = xyxy[i, 3] - xyxy[i, 1]
                print(f"  conf={confs[i]:.5f} box=({xyxy[i,0]:.1f},{xyxy[i,1]:.1f},"
                      f"{xyxy[i,2]:.1f},{xyxy[i,3]:.1f}) wh=({w:.1f},{h:.1f})")

    # 存 3 张叠加图：绿=GT，红=预测
    for p in lam_imgs:
        img = Image.open(p).convert("RGB")
        draw = ImageDraw.Draw(img)
        for x1, y1, x2, y2 in meta.get(p.name, []):
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        r = model.predict(str(p), conf=0.01, iou=0.7, imgsz=640,
                          max_det=3000, verbose=False, device=0)[0]
        if r.boxes is not None:
            for b in r.boxes.xyxy.cpu().numpy():
                draw.rectangle(list(b[:4]), outline=(255, 0, 0), width=2)
        out = OUT / f"{p.stem}_vis.jpg"
        img.save(out)
        print("saved:", out)


if __name__ == "__main__":
    main()