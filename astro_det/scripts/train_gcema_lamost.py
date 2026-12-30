# -*- coding: utf-8 -*-
# 时间 : 2026/12/28 14:23
# 作者 : mcy
# 文件 : train_gcema_lamost.py
# -*- coding: utf-8 -*-
"""
GCEMA + LAMOST 微调
起点：DeepSpace 上训练好的 GCEMA v3 权重
数据：configs/lamost_pre_yolo.yaml（1024）
用法：
  python scripts/train_gcema_lamost.py --epochs 2 --batch 8 --imgsz 1024 --name lamost_gcema_smoke
  python scripts/train_gcema_lamost.py --epochs 50 --batch 8 --imgsz 1024 --name lamost_gcema_v3_50e
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from gcema2 import GCEMAWrapper

ROOT = Path(__file__).resolve().parents[1]


def resolve(p: str, base: Path) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    cand = base / path
    return str(cand) if cand.exists() else p


class GCEMADetectionTrainer(DetectionTrainer):
    gcema_layers = (16, 19)
    gcema_reduction = 8

    def _patch_layers(self, model):
        seq = model.model
        for idx in self.gcema_layers:
            orig = seq[idx]
            if isinstance(orig, GCEMAWrapper):
                continue
            if hasattr(orig, "cv2") and hasattr(orig.cv2, "conv"):
                out_c = orig.cv2.conv.out_channels
            elif hasattr(orig, "c2"):
                out_c = orig.c2
            else:
                raise RuntimeError(f"cannot infer out channels for layer {idx}")
            seq[idx] = GCEMAWrapper(orig, out_c, reduction=self.gcema_reduction)
            print(f"[GCEMA] patched layer {idx}: {type(orig).__name__} -> GCEMAWrapper, "
                  f"out_c={out_c}, reduction={self.gcema_reduction}")

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)

        weight_str = str(weights).lower() if weights is not None else ""
        is_gcema_ckpt = "gcema" in weight_str

        if is_gcema_ckpt:
            # GCEMA 权重：先打补丁再加载，保证 key 匹配
            self._patch_layers(model)
            if weights:
                model.load(weights)
                print(f"[GCEMA] loaded GCEMA checkpoint: {weights}")
        else:
            # 标准 yolo26n 权重：先加载再打补丁，保留预训练 C3k2 权重
            if weights:
                model.load(weights)
                print(f"[GCEMA] loaded standard checkpoint: {weights}")
            self._patch_layers(model)

        return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/train/yolo26n_gcema_v3_p34_baseline/weights/best.pt")
    ap.add_argument("--data", default="configs/lamost_pre_yolo.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--gcema-layers", default="16,19")
    ap.add_argument("--gcema-reduction", type=int, default=8)
    ap.add_argument("--name", default="lamost_gcema_v3_50e")
    args = ap.parse_args()

    weights_arg = resolve(args.weights, ROOT)
    data_arg = resolve(args.data, ROOT)
    project = str(ROOT / "runs" / "train")

    layers = tuple(int(x) for x in str(args.gcema_layers).split(",") if x.strip())
    GCEMADetectionTrainer.gcema_layers = layers
    GCEMADetectionTrainer.gcema_reduction = args.gcema_reduction

    print("=" * 60)
    print("GCEMA + LAMOST fine-tune config:")
    print("  weights  :", weights_arg)
    print("  data     :", data_arg)
    print("  layers   :", layers)
    print("  reduction:", args.gcema_reduction)
    print("  project  :", project)
    print("  name     :", args.name)
    print("  epochs   :", args.epochs)
    print("  imgsz    :", args.imgsz)
    print("  batch    :", args.batch)
    print("  seed     :", args.seed)
    print("=" * 60)

    model = YOLO(weights_arg)
    model.train(
        trainer=GCEMADetectionTrainer,
        data=data_arg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        project=project,
        name=args.name,
        exist_ok=False,
        workers=args.workers,
        device=args.device,
    )


if __name__ == "__main__":
    main()