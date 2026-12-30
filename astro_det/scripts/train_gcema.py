# -*- coding: utf-8 -*-
# 时间 : 2026/12/26 23:21
# 作者 : mcy
# 文件 : train_gcema.py
# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
训练真正生效的 GCEMA-YOLO26n
做法：自定义 DetectionTrainer.get_model，先加载 yolo26n.pt 权重，再把 backbone 第 8 层 C3k2 包装成 GCEMAWrapper。
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from gcema import GCEMAWrapper

ROOT = Path(__file__).resolve().parents[1]


def resolve(p: str, base: Path) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    cand = base / path
    return str(cand) if cand.exists() else p


class GCEMADetectionTrainer(DetectionTrainer):
    gcema_layer = 8
    gcema_reduction = 8

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)

        seq = model.model
        orig = seq[self.gcema_layer]
        if hasattr(orig, "cv2") and hasattr(orig.cv2, "conv"):
            out_c = orig.cv2.conv.out_channels
        elif hasattr(orig, "c2"):
            out_c = orig.c2
        else:
            raise RuntimeError(f"cannot infer out channels for layer {self.gcema_layer}")

        seq[self.gcema_layer] = GCEMAWrapper(orig, out_c, reduction=self.gcema_reduction)
        print(f"[GCEMA] patched layer {self.gcema_layer}: {type(orig).__name__} -> GCEMAWrapper, "
              f"out_c={out_c}, reduction={self.gcema_reduction}")
        return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--data", default="configs/deepspace_yolo.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="yolo26n_gcema_baseline")
    ap.add_argument("--gcema-layer", type=int, default=8)
    ap.add_argument("--gcema-reduction", type=int, default=8)
    args = ap.parse_args()

    weights_arg = resolve(args.weights, ROOT)
    data_arg = resolve(args.data, ROOT)
    project = str(ROOT / "runs" / "train")

    # 设置 trainer 类属性
    GCEMADetectionTrainer.gcema_layer = args.gcema_layer
    GCEMADetectionTrainer.gcema_reduction = args.gcema_reduction

    print("=" * 60)
    print("GCEMA training config:")
    print("  weights  :", weights_arg)
    print("  data     :", data_arg)
    print("  layer    :", args.gcema_layer)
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