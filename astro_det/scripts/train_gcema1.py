# -*- coding: utf-8 -*-
# 时间 : 2026/12/27 03:08
# 作者 : mcy
# 文件 : train_gcema1.py
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from gcema1 import GCEMAWrapper

ROOT = Path(__file__).resolve().parents[1]


def resolve(p: str, base: Path) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    cand = base / path
    return str(cand) if cand.exists() else p


class GCEMADetectionTrainer(DetectionTrainer):
    gcema_layers = (16, 19, 22)
    gcema_reduction = 8

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)

        seq = model.model
        for idx in self.gcema_layers:
            orig = seq[idx]
            if hasattr(orig, "cv2") and hasattr(orig.cv2, "conv"):
                out_c = orig.cv2.conv.out_channels
            elif hasattr(orig, "c2"):
                out_c = orig.c2
            else:
                raise RuntimeError(f"cannot infer out channels for layer {idx}")
            seq[idx] = GCEMAWrapper(orig, out_c, reduction=self.gcema_reduction)
            print(f"[GCEMA] patched layer {idx}: {type(orig).__name__} -> GCEMAWrapper, "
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
    ap.add_argument("--name", default="yolo26n_gcema_v2_baseline")
    ap.add_argument("--gcema-layers", default="16,19,22")
    ap.add_argument("--gcema-reduction", type=int, default=8)
    args = ap.parse_args()

    weights_arg = resolve(args.weights, ROOT)
    data_arg = resolve(args.data, ROOT)
    project = str(ROOT / "runs" / "train")

    layers = tuple(int(x) for x in str(args.gcema_layers).split(",") if x.strip())
    GCEMADetectionTrainer.gcema_layers = layers
    GCEMADetectionTrainer.gcema_reduction = args.gcema_reduction

    print("=" * 60)
    print("GCEMA v2 training config:")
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