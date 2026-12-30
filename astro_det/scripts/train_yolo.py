# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:49
# 作者 : mcy
# 文件 : train_yolo.py
"""
YOLO26 / 对比模型训练脚本
========================
用法示例：
  # 冒烟测试（2 epoch，验证数据/显存/权重保存链路）
  python scripts/train_yolo.py --model yolo26n.pt --epochs 2 --name yolo26n_smoke

  # 正式基线训练
  python scripts/train_yolo.py --model yolo26n.pt --epochs 100 --batch 16 --imgsz 640 --name yolo26n_baseline

  # 对比模型
  python scripts/train_yolo.py --model yolov8s.pt --epochs 100 --batch 16 --imgsz 640 --name yolov8s_baseline
  python scripts/train_yolo.py --model rtdetr-l.pt --epochs 100 --batch 8  --imgsz 640 --name rtdetr_l_baseline

参数说明（写论文时可对照此处）：
  --model   模型权重或配置文件。
            yolo26n.pt / yolo26s.pt：YOLO26 预训练权重；脚本会优先找 astro_det/yolo26n.pt，找不到才联网下载
            yolo26n.yaml：从头训练，不加载预训练
            yolov8s.pt / rtdetr-l.pt：对比模型
  --data    数据集配置文件，默认 astro_det/configs/deepspace_yolo.yaml
  --epochs  训练轮数。smoke 用 2；基线用 100
  --imgsz   输入图像尺寸（正方形边长）。640 是 YOLO 默认；暗弱小目标可试 1024，但显存吃紧
  --batch   每批图像数。RTX 4060 Laptop 8GB：640 分辨率下 16 一般可行；OOM 时降到 8
  --seed    随机种子，固定为 42，保证数据划分和增广可复现
  --workers Windows 下建议 4；如果 DataLoader 卡住，改成 0
  --device  0 表示第一块 GPU；cpu 表示用 CPU（仅调试）
  --name    实验名，输出保存在 astro_det/runs/train/<name>/

输出目录说明：
  astro_det/runs/train/<name>/
    ├─ weights/
    │    ├─ best.pt    验证集 mAP 最好的权重
    │    └─ last.pt    最后一个 epoch 的权重
    ├─ results.csv     每个 epoch 的 loss 和验证指标
    ├─ args.yaml       本次训练完整参数快照，写论文可直接查
    └─ labels.jpg 等   训练集标签分布可视化
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


# train_yolo.py 在 astro_det/scripts/ 下，parents[1] 就是 astro_det
ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "runs" / "train"


def resolve_path_or_name(value: str, base: Path) -> str:
    """
    如果传入的是相对路径/文件名，优先在 base 下找本地文件；
    找到就返回绝对路径，找不到就原样返回，让 Ultralytics 按模型名去处理/下载。
    """
    p = Path(value)
    if p.is_absolute():
        return str(p)
    candidate = base / p
    if candidate.exists():
        return str(candidate)
    return value


def main():
    ap = argparse.ArgumentParser(description="Train YOLO26 baseline and comparison models")

    # 模型：默认找 astro_det/yolo26n.pt；本地没有则让 Ultralytics 自动下载
    ap.add_argument("--model", default="yolo26n.pt",
                    help="模型权重或 yaml，如 yolo26n.pt / yolo26n.yaml / yolov8s.pt / rtdetr-l.pt")

    # 数据集配置：默认指向 astro_det/configs/deepspace_yolo.yaml
    ap.add_argument("--data", default="configs/deepspace_yolo.yaml",
                    help="数据集 yaml 路径")

    # 训练轮数：smoke=2，正式基线=100
    ap.add_argument("--epochs", type=int, default=100,
                    help="训练轮数")

    # 输入尺寸：640 是默认；暗弱目标若需更大分辨率可试 1024，但显存需足够
    ap.add_argument("--imgsz", type=int, default=640,
                    help="输入图像尺寸")

    # 批大小：8GB 显存下 640 分辨率 batch=16 一般安全；OOM 时降到 8
    ap.add_argument("--batch", type=int, default=16,
                    help="batch size")

    # 随机种子：固定 42，保证可复现
    ap.add_argument("--seed", type=int, default=42,
                    help="随机种子")

    # DataLoader 线程数：Windows 下 4 一般正常；卡住时改 0
    ap.add_argument("--workers", type=int, default=4,
                    help="DataLoader workers")

    # 设备：0=GPU0；cpu=CPU
    ap.add_argument("--device", default="0",
                    help="训练设备，0 或 cpu")

    # 实验名：输出目录 astro_det/runs/train/<name>
    ap.add_argument("--name", default="yolo26n_baseline",
                    help="实验名称，输出保存在 astro_det/runs/train/<name>")

    args = ap.parse_args()

    # 解析成绝对路径，避免相对路径再套一层 runs/detect/runs/train
    model_arg = resolve_path_or_name(args.model, ROOT)
    data_arg = resolve_path_or_name(args.data, ROOT)
    project_arg = str(RUNS_DIR)

    # 打印实际参数和绝对路径，方便直接复制进实验记录
    print("=" * 60)
    print("Training config:")
    print(f"  root_dir : {ROOT}")
    print(f"  model    : {model_arg}")
    print(f"  data     : {data_arg}")
    print(f"  project  : {project_arg}")
    print(f"  name     : {args.name}")
    print(f"  epochs   : {args.epochs}")
    print(f"  imgsz    : {args.imgsz}")
    print(f"  batch    : {args.batch}")
    print(f"  seed     : {args.seed}")
    print(f"  workers  : {args.workers}")
    print(f"  device   : {args.device}")
    print("=" * 60)

    model = YOLO(model_arg)
    model.train(
        data=data_arg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,          # 固定随机性，便于复现
        project=project_arg,         # 绝对路径，输出到 astro_det/runs/train/<name>
        name=args.name,              # 每次实验一个子目录
        exist_ok=False,              # 同名实验不覆盖，避免误删旧结果
        workers=args.workers,
        device=args.device,
    )


if __name__ == "__main__":
    main()