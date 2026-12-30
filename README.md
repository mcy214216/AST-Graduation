# 基于 YOLO26 的天文暗弱目标检测与预警系统设计与实现

本项目是本科毕业设计《基于 YOLO26 的天文暗弱目标检测与预警系统设计与实现》的完整工程。项目包含两条主线：

- **`astro_det/`**：数据集整理、YOLO26/对比模型训练、GCEMA 改进、LAMOST 跨域微调、分组评测和阈值扫描。
- **`astro_system/`**：Django + MySQL 的检测与预警原型系统，支持分析员和管理员两个角色。

项目使用 DeepSpaceYoloDataset 增强版作为主训练/测试域，使用 LAMOST-DET 作为第二个成像域：先验证 DeepSpace → LAMOST 的零样本跨域失效，再通过预处理 + 1024 分辨率微调、GCEMA 微调得到 LAMOST 域模型。

---

## 一、技术栈与运行环境

- Python 3.12（开发时使用 conda 环境 `model`）
- 深度学习：PyTorch 2.5.1 + CUDA 12.1、Ultralytics 8.4.254（YOLO26）
- 图像/数据处理：OpenCV、NumPy、Pandas、Pillow、Astropy、PyYAML
- 系统后端：Django 6.0.5、MySQL（数据库名 `astgrad`）、mysqlclient / PyMySQL
- 开发硬件：NVIDIA GeForce RTX 4060 Laptop 8GB

数据库连接、`MEDIA_ROOT`、时区、登录跳转、邮件后端都在 `astro_system/astro_system/settings.py` 中配置。
当前 `DATABASES` 写的是本机开发环境的 MySQL 账号密码，换机器运行时先改成自己的配置。

---

## 二、项目整体流程

```text
原始数据
├─ DeepSpace_augmented（train/valid/test）
│   └─ prepare_yolo_dataset.py
│       ├─ 过滤整图框训练样本（323 张）→ processed/deepspace（7163/469/466）
│       └─ split_deepspace.csv
├─ LAMOST train/dev
│   └─ prepare_lamost_train_dev.py → processed/lamost_pre（11134/3712/3711，1024 微调用）
├─ LAMOST test（原始）
│   └─ prepare_yolo_dataset.py → processed/lamost_test（3711 张，gt_norm → YOLO bbox）
│       └─ preprocess_lamost.py → processed/lamost_test_pre（预处理对照）
└─ 数据检查与文档：inspect_datasets / inspect_detail / validate_lamost / check_snr / check_lamost_vis

DeepSpace 训练与评测
├─ train_yolo.py → yolo26n_baseline / yolov8n_baseline / yolov8s_baseline / rtdetr_l_baseline
├─ train_gcema.py  （GCEMA v1，layer 8）
├─ train_gcema1.py （GCEMA v2，layers 16/19/22）
├─ train_gcema2.py （GCEMA v3，layers 16/19，最终方案）
├─ eval_grouped.py → runs/eval/<tag>（P/R/mAP/FDR/FPS，按 SNR/尺寸/密度分组）
└─ eval_threshold_sweep.py → runs/eval/threshold_sweep（最佳 F1 工作点）

LAMOST 跨域
├─ 零样本：eval_grouped.py --dataset lamost / lamost_pre（结果接近全 0）
├─ 微调：train_yolo.py（DeepSpace 权重 → LAMOST 预处理数据，1024）
├─ GCEMA+LAMOST：train_gcema_lamost.py（从 GCEMA v3 权重继续微调）
├─ 评测：eval_grouped1.py --imgsz 1024
└─ 阈值扫描：eval_threshold_sweep_lamost.py → runs/eval/threshold_sweep_lamost

系统集成
├─ init_system.py → 账号、SystemConfig、ModelMeta（两个域的最终权重）
├─ 分析员：登录 → 上传 → 域识别/预处理 → 模型推理 → 告警 → 记录/导出
├─ 管理员：用户 / 配置 / 模型切换 / 日志 / 记录删除
└─ tests.py（33 个自动化测试）+ check_models / diagnose_image / test_detect_pipeline
```

### 详细步骤

以下命令除特别说明外，均在 `astro_det/` 目录下执行；系统命令在 `astro_system/` 下执行。

#### 1. 环境与数据检查

```powershell
cd astro_det
python scripts/check_env.py
python scripts/inventory_dataset.py --root data/raw --out data/meta/inventory.csv
python scripts/inspect_datasets.py
python scripts/inspect_detail.py
python scripts/check_snr.py
python scripts/validate_lamost.py
```

第 1 步的输出用于确认三件事：数据齐全、标签格式正确、LAMOST 的 `gt_norm` 与 `annos` 可以对应。`validate_lamost.py` 验证了 `gt_norm` 的 x/y 是目标中心，旋转椭圆 (xc, yc, a, b, theta) 的外接轴对齐框就是 YOLO 标签的来源。

#### 2. 数据预处理与划分

```powershell
cd astro_det
python scripts/prepare_yolo_dataset.py
python scripts/prepare_lamost_train_dev.py
python scripts/preprocess_lamost.py
```

这一步完成后得到：

- `data/processed/deepspace/`：DeepSpace 增强版 train 7163 / val 469 / test 466，过滤了 323 张整图框训练样本。
- `data/processed/lamost_test/`：LAMOST 原始测试集，3711 张图，旋转椭圆标签转成轴对齐 YOLO bbox。
- `data/processed/lamost_test_pre/`：LAMOST 测试集预处理对照图。
- `data/processed/lamost_pre/`：LAMOST 训练用数据，train 11134 / val 3712 / test 3711，图像已做背景减除 + 去噪 + asinh 拉伸。
- `data/meta/`：分组元数据与数据划分清单。
- `configs/deepspace_yolo.yaml`、`configs/lamost_test.yaml`、`configs/lamost_pre_yolo.yaml` 数据集配置。

#### 3. DeepSpace 基线与对比模型

```powershell
python scripts/train_yolo.py --model yolo26n.pt --epochs 100 --batch 16 --imgsz 640 --name yolo26n_baseline
python scripts/train_yolo.py --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640 --name yolov8n_baseline
python scripts/train_yolo.py --model yolov8s.pt --epochs 100 --batch 8  --imgsz 640 --name yolov8s_baseline
python scripts/train_yolo.py --model rtdetr-l.pt --epochs 100 --batch 4 --imgsz 640 --name rtdetr_l_baseline
```

正式训练前可先用 `--epochs 2` 做一次 smoke test（如 `yolo26n_smoke`），确认数据加载、权重加载、显存和保存路径都正常。训练输出位于 `runs/train/<name>/`，包含 `weights/best.pt`、`weights/last.pt`、`results.csv`、`args.yaml` 等。

#### 4. GCEMA 改进

GCEMA 共迭代了三版（详见第四节脚本说明）：

| 版本 | 结构要点 | 训练脚本 | 结果 |
|---|---|---|---|
| v1 | 全局路径 + 局部多尺度卷积，简单门控 | `train_gcema.py` | 负收益，放弃 |
| v2 | 3×3/5×5/9×9 多尺度 + 空间门控 + 通道门控 | `train_gcema1.py` | 比 v1 好，但测试集提升不足 |
| **v3（最终）** | 残差式空间 + 通道 tanh 门控，零初始化（初始恒等），嵌入 P3/P4 第 16/19 层 | `train_gcema2.py` | 作为最终 DeepSpace 模型，定位为低虚警版本 |

最终 DeepSpace 模型训练命令：

```powershell
python scripts/train_gcema2.py --epochs 100 --batch 16 --imgsz 640 --gcema-layers 16,19 --name yolo26n_gcema_v3_p34_baseline
```

#### 5. DeepSpace 分组评测与阈值扫描

```powershell
python scripts/eval_grouped.py --weights runs/train/yolo26n_baseline/weights/best.pt --dataset deepspace --tag yolo26n_baseline_deepspace
python scripts/eval_grouped.py --weights runs/train/yolo26n_gcema_v3_p34_baseline/weights/best.pt --dataset deepspace --tag yolo26n_gcema_v3_p34_baseline_deepspace
python scripts/eval_threshold_sweep.py --models all
```

`eval_grouped.py` 输出总体与分组指标；`eval_threshold_sweep.py` 对多个模型的测试集预测按置信度阈值重算 P/R/FDR/F1，输出 `summary_best_f1.csv` 和 `summary_at_thresholds.csv`，用于确定系统里的三档告警阈值。

#### 6. LAMOST 跨域微调与评测

```powershell
# 零样本对照（DeepSpace 权重直接测 LAMOST）
python scripts/eval_grouped.py --weights runs/train/yolo26n_baseline/weights/best.pt --dataset lamost --tag yolo26n_baseline_lamost_raw
python scripts/eval_grouped.py --weights runs/train/yolo26n_baseline/weights/best.pt --dataset lamost_pre --tag yolo26n_baseline_lamost_pre
python scripts/check_lamost_vis.py

# 普通 YOLO26n 在 LAMOST 上微调
python scripts/train_yolo.py --model runs/train/yolo26n_baseline/weights/best.pt --data configs/lamost_pre_yolo.yaml --epochs 50 --batch 8 --imgsz 1024 --name lamost_ft_yolo26n_50e

# GCEMA v3 + LAMOST 微调（最终方案；必须先修好 v3 的 gcema2 模块）
python scripts/train_gcema_lamost.py --epochs 50 --batch 8 --imgsz 1024 --name lamost_gcema_v3_fixed_50e

# 评测（必须用支持 --imgsz 的 eval_grouped1.py）
python scripts/eval_grouped1.py --weights runs/train/lamost_gcema_v3_fixed_50e/weights/best.pt --dataset lamost_pre --imgsz 1024 --tag lamost_gcema_v3_fixed_50e_lamost_pre
python scripts/eval_threshold_sweep_lamost.py --models lamost_gcema_v3_fixed_50e --imgsz 1024
```

LAMOST 微调一轮 50 epoch 约 4～4.6 小时（1024 输入、batch=8）。`lamost_gcema_v3_50e` 是早期因模块版本错位保存成 v1 结构的模型，只保留作对比；**最终 LAMOST 模型是 `lamost_gcema_v3_fixed_50e`**。

#### 7. 记录实验

每次训练/评测后把日期、实验名、模型、数据集、epoch、imgsz、batch、seed、命令、mAP50、mAP50_95、备注追加到 `astro_det/docs/experiment_log.csv`。论文的表格、图表与结论都应以该文件和 `runs/eval/` 的实际输出为准。

#### 8. 启动系统

```powershell
cd astro_system
python manage.py migrate
python manage.py init_system
python manage.py check_models
python manage.py test app
python manage.py runserver
```

浏览器访问 `http://127.0.0.1:8000/`。`init_system` 会创建演示账号、阈值配置和两个域的 `ModelMeta`；演示账号为 `admin`（管理员）与 `analyst`（分析员），初始密码见 `app/management/commands/init_system.py`。仅用于本地演示，部署前请改密码与数据库配置。

---

## 三、根目录文件

| 路径 | 作用 |
|---|---|
| `README.md` | 项目总说明：结构、流程、每个文件的作用、运行方式 |
| `LICENSE` | 项目开源许可证 |
| `.gitignore` | Git 忽略规则（`__pycache__`、`*.pyc`、`.scratch/`） |
| `yolo26n.pt` | 根目录的 YOLO26n 官方预训练权重副本（早期下载/早期运行遗留）；训练脚本会优先使用 `astro_det/yolo26n.pt` |
| `.idea/` | PyCharm 项目配置，与运行无关 |

---

## 四、`astro_det/` 模型与实验目录

### 4.1 `astro_det/configs/`

| 文件 | 作用 |
|---|---|
| `deepspace_yolo.yaml` | DeepSpace 数据集配置。`path` 指向 `data/processed/deepspace`，train/val/test 分别为 `images/train`、`images/val`、`images/test`，单类 `target` |
| `lamost_pre_yolo.yaml` | LAMOST 预处理版数据集配置：`path` 指向 `data/processed/lamost_pre`，train/val/test 为 train/val/test 的 images，用于 1024 微调 |
| `lamost_test.yaml` | LAMOST 原始测试集配置（train/val 都指向 `data/processed/lamost_test/images`），用于零样本跨域对照 |
| `yolo26n_gcema.yaml` | `make_gcema_yaml.py` 生成的早期 YAML 改造文件：把 backbone 第 8 层改为 `C3k2_GCEMA`。最终训练改用运行时 `GCEMAWrapper`，此文件仅保留作实验记录 |

> 注意：这些 YAML 中的 `path:` 是开发机绝对路径，项目移动到其他目录后需要同步修改，或重新运行数据准备脚本生成。

### 4.2 `astro_det/docs/`

| 文件 | 作用 |
|---|---|
| `experiment_log.csv` | **实验总台账**。列为 `date,exp_name,model,data,epochs,imgsz,batch,seed,command,mAP50,mAP50_95,notes`，记录了从 smoke、基线、对比模型、GCEMA 各版本、LAMOST 微调到阈值扫描的实验 |
| `experiment_log.md` | 最早期 smoke 实验的文字记录（yolo26n_smoke 的目的、参数和结果） |

### 4.3 `astro_det/` 根目录下的预训练权重

| 文件 | 作用 |
|---|---|
| `yolo26n.pt` | YOLO26n 预训练权重，DeepSpace 基线、GCEMA 改进、LAMOST 微调的起点 |
| `yolov8n.pt`、`yolov8s.pt` | YOLOv8n / YOLOv8s 对比基线权重 |
| `rtdetr-l.pt` | RT-DETR-L 对比基线权重 |

### 4.4 `astro_det/scripts/` 逐个文件说明

#### 检查、盘点与标注验证

| 文件 | 作用 |
|---|---|
| `check_env.py` | 环境自检：打印 Python、系统、GPU（nvidia-smi）、torch/ultralytics/astropy/opencv/numpy/pandas 是否安装、CUDA 是否可用、`yolo version` |
| `inventory_dataset.py` | 原始数据清单工具：`--root` 指定数据根目录，`--out` 指定 CSV（默认 `data/meta/inventory.csv`）；递归查找图片，推断标签路径，统计 `image / label_path / has_label / n_objects / classes / size_bytes` |
| `inspect_datasets.py` | 原始数据集结构抽查：分别查看 DeepSpace 原始版、增强版、LAMOST 的图片数、标签数、标签样例行、类别和重复前 64KB MD5 等 |
| `inspect_detail.py` | 更深层的数据质量检查：增强版 `w,h>=0.99` 的整图框统计、train/valid/test 前缀重叠（泄漏检查）、原始版与增强版对应关系、标签类别分布等 |
| `validate_lamost.py` | LAMOST 标注核验：抽样比较 `gt_norm` 与 `annos` 的 bbox 中心/半宽比例；统计 `snr_txt_1534` 的 SNR 分位数；统计每图目标数分布；查看 `sparse`、`tools` 目录 |
| `check_snr.py` | 快速读取 `data/raw/LAMOST/test/snr_txt_1534/*.txt`，统计 bad/nan/empty 数值并输出 p0～p100 分位数 |
| `check_lamost_vis.py` | 跨域可视化：读取 `processed/lamost_test` 与分组元数据，打印 DeepSpace/LAMOST 图像统计，用 DeepSpace 基线在 LAMOST 前几张图上推理，输出预测框和 GT 绿框叠加图到 `runs/eval/vis/`，用于确认"零样本跨域失效"不是脚本 bug |

#### 数据预处理与格式转换

| 文件 | 作用 |
|---|---|
| `prepare_yolo_dataset.py` | **主数据准备脚本**（支持 `--dry-run`）：① DeepSpace 增强版 → `data/processed/deepspace`，过滤整图框训练样本（原 train 7486 → 7163）；② LAMOST test：`gt_norm` 旋转椭圆 → 轴对齐 bbox，PNG/RGBA → JPG，写 `processed/lamost_test`；③ 生成 `data/meta/group_meta_lamost.csv`、`split_deepspace.csv`、`split_lamost.csv`、`prepare_summary.json`；④ 写 `configs/deepspace_yolo.yaml`、`configs/lamost_test.yaml` |
| `preprocess_lamost.py` | LAMOST 测试集预处理对照：灰度读取 → 饱和/坏像素抑制（≥阈值用 5×5 中值替换）→ 高斯背景估计并减除 → 3×3 轻度去噪 → 正残差、99.9 百分位裁剪、asinh 拉伸 → `data/processed/lamost_test_pre/images`。参数：`--src --out --bg-sigma --no-denoise`；另在 `runs/eval/vis_pre/` 做可视化 |
| `prepare_lamost_train_dev.py` | 生成 LAMOST **训练用**预处理数据：对 train/dev 图像做与推理一致的预处理，`gt_norm` 转 YOLO bbox，输出 `data/processed/lamost_pre/{train,val,test}/{images,labels}`（11134/3712/3711），复制 test 到 `lamost_test_pre`，并写 `configs/lamost_pre_yolo.yaml` |
| `make_gcema_yaml.py` | 从 ultralytics 自带 `yolo26.yaml` 复制并生成 `configs/yolo26n_gcema.yaml`，把 backbone[8] 的 `C3k2` 换成 `C3k2_GCEMA`；是 GCEMA v1 的配置层尝试，最终方案不再使用该 YAML |

#### GCEMA 模块（三个版本）

| 文件 | 作用 |
|---|---|
| `gcema.py` | **GCEMA v1**：全局平均池化路径 + 3/5/9 局部多尺度卷积融合 + 通道权重门控；`GCEMAWrapper` 用于包装原来的 C3k2 层。v1 实测为负收益 |
| `gcema1.py` | **GCEMA v2**：局部 3×3/5×5/9×9 分组多尺度 → 空间门控（1 通道）+ 通道门控（Sigmoid），并保留 `GCEMAWrapper`；比 v1 好但测试集提升不足 |
| `gcema2.py` | **GCEMA v3（最终）**：`local_3/local_5/local_9` 多尺度局部卷积 + `spatial_conv`、`channel_conv`（tanh，权重/偏置零初始化，初始严格恒等）残差门控；`GCEMAWrapper` 兼容原层属性以支持 Ultralytics 前向。DeepSpace 最终模型与 LAMOST 最终模型都基于它 |

#### 训练脚本

| 文件 | 作用 |
|---|---|
| `train_yolo.py` | **通用训练脚本**：YOLO26n 基线、YOLOv8n/s、RT-DETR-L 对比模型、YOLO26n → LAMOST 微调都用它。参数 `--model --data --epochs --imgsz --batch --seed --workers --device --name`。会自动在 `astro_det/` 找本地权重，输出到 `runs/train/<name>/`（修复了早期相对路径多套一层 `runs/detect` 的问题） |
| `train_gcema.py` | GCEMA v1 训练：自定义 `DetectionTrainer.get_model`，先载入 `yolo26n.pt`，再把 backbone 第 8 层（`--gcema-layer`）包成 `GCEMAWrapper`；参数 `--gcema-reduction` |
| `train_gcema1.py` | GCEMA v2 训练：加载基线后包装多层，默认 `--gcema-layers 16,19,22` |
| `train_gcema2.py` | GCEMA v3 训练：同样在加载预训练权重后按 `--gcema-layers` 包装；最终用 `16,19` 两个 P3/P4 层 |
| `train_gcema_lamost.py` | GCEMA + LAMOST 微调：默认起点 `runs/train/yolo26n_gcema_v3_p34_baseline/weights/best.pt`，数据 `configs/lamost_pre_yolo.yaml`，默认 50 epoch / imgsz 1024 / batch 8。**必须加载真正的 v3 权重**（脚本内部用 `gcema2` 类），最终名称 `lamost_gcema_v3_fixed_50e` |

#### 评测与阈值扫描

| 文件 | 作用 |
|---|---|
| `eval_grouped.py` | DeepSpace / LAMOST 原始 / LAMOST 预处理的**统一分组评测脚本**：`--weights --dataset {deepspace,lamost,lamost_pre,all} --tag`。计算 Precision/Recall/FDR/mAP50/mAP50-95/model_fps/e2e_fps，并按 SNR 组、尺寸组、背景密度组输出统计；结果写到 `runs/eval/<tag>/` |
| `eval_grouped1.py` | `eval_grouped.py` 的增强版本，新增 `--imgsz`（适配 LAMOST 的 1024 输入）和分块推理/显存保护；LAMOST 微调模型评测全部用它：`--weights ... --dataset lamost_pre --imgsz 1024 --tag ...` |
| `eval_threshold_sweep.py` | DeepSpace 测试集阈值扫描：`--models all` 或指定模型名列表；按 `0.05～0.80` 多个 conf 阈值重算 P/R/FDR/F1（mAP 与阈值无关），输出 `runs/eval/threshold_sweep/<tag>_sweep.csv`、`summary_at_thresholds.csv`、`summary_best_f1.csv` |
| `eval_threshold_sweep_lamost.py` | LAMOST 预处理测试集阈值扫描：`--models ... --imgsz 1024`，输出目录 `runs/eval/threshold_sweep_lamost/`；用于最终告警阈值（关注/告警/严重）的工作点选取 |

### 4.5 `astro_det/data/` 数据目录

| 路径 | 内容与作用 |
|---|---|
| `data/raw/DeepSpaceYoloDataset/` | 原始 DeepSpaceYoloDataset：4696 张 RGB 图 + YOLO 标签 |
| `data/raw/DeepSpace_augmented/` | 增强版 DeepSpace_augmented：train 7486 / valid 469 / test 466 |
| `data/raw/LAMOST/` | LAMOST-DET 原始分区：train 11134 / dev 3712 / test 3711 张 1042×1042 图；同时有 `gt_norm`（旋转椭圆）、`annos`、`snr_txt`/`snr_txt_1534`、`sparse`、`tools` 等官方目录 |
| `data/processed/deepspace/` | `prepare_yolo_dataset.py` 产物：DeepSpace 增强版经过滤后的 train 7163 / val 469 / test 466，`images/` + `labels/` |
| `data/processed/lamost_test/` | LAMOST 原始测试集转换产物：3711 张 JPG + 轴对齐 bbox 标签 |
| `data/processed/lamost_test_pre/` | 对 `lamost_test` 做预处理的对照图（3711 张），用于证明"仅预处理不够" |
| `data/processed/lamost_pre/` | LAMOST 训练用预处理集：train 11134 / val 3712 / test 3711，`images/` + `labels/`，供 1024 微调 |
| `data/meta/group_meta_lamost.csv` | LAMOST 目标级元数据（约 21MB）：`image,target_idx,xc,yc,a,b,theta,x1,y1,x2,y2,size_px,area_px,snr,has_snr,snr_group,size_group,n_objects,bg_group`；分组评测、可视化依赖它 |
| `data/meta/split_deepspace.csv` | DeepSpace 每张图的分划、目标数、是否整图框、是否纳入训练（`included`）等 |
| `data/meta/split_lamost.csv` | LAMOST 测试集每张图的目标数、写入标签数、SNR、宽高、背景密度组 |
| `data/meta/prepare_summary.json` | 数据准备汇总：DeepSpace 7163/469/466、过滤 323 张整图框；LAMOST 3711 图、145619 个目标及分组计数 |

**分组口径（来自 `prepare_yolo_dataset.py`）**：

- SNR：`<1 very_low`、`<5 low`、`<20 medium`、`≥20 high`，无 SNR 为 `unknown`
- 尺寸 `size_px`：`<4 tiny`、`<8 small`、`<16 medium`、`≥16 large`
- 背景密度（按每图目标数）：`<10 low`、`<50 medium`、`≥50 high`

### 4.6 `astro_det/runs/` 运行输出

| 路径 | 作用 |
|---|---|
| `runs/train/<name>/` | 训练输出：`weights/best.pt`（val mAP 最好）、`weights/last.pt`、`results.csv`（每 epoch loss/指标）、`args.yaml`（完整参数快照）以及训练可视化 |
| `runs/eval/<tag>/` | `eval_grouped*.py` 输出：`deepspace_summary.csv` 或 `lamost_summary.csv`，以及 `lamost_grouped.csv` 分组明细 |
| `runs/eval/threshold_sweep/` | DeepSpace 模型阈值扫描结果：`*_sweep.csv`、`summary_at_thresholds.csv`、`summary_best_f1.csv` |
| `runs/eval/threshold_sweep_lamost/` | LAMOST 模型阈值扫描结果 |
| `runs/eval/vis/`、`runs/eval/vis_pre/` | 原始/预处理 LAMOST 的可视化叠图（GT 框与预测框） |
| `runs/detect/runs/train/yolo26n_smoke/` | 最早期 smoke 的输出（旧脚本相对路径导致多套了一层 `runs/detect`，仅作历史记录） |

主要训练目录与用途：

| 目录 | 用途 |
|---|---|
| `yolo26n_baseline` | DeepSpace 上 YOLO26n 正式基线（100 epoch，640） |
| `yolov8n_baseline`、`yolov8s_baseline`、`rtdetr_l_baseline` | DeepSpace 对比模型 |
| `yolo26n_gcema_baseline` | GCEMA v1（layer 8，负收益） |
| `yolo26n_gcema_v2_baseline`、`yolo26n_gcema_v2_check` | GCEMA v2 正式/2 epoch 冒烟 |
| `yolo26n_gcema_v3_p34_baseline` | **DeepSpace 最终模型**（GCEMA v3，第 16/19 层） |
| `yolo26n_gcema_v3_check` | GCEMA v3 2 epoch 冒烟 |
| `lamost_ft_smoke-3` | LAMOST 普通微调 2 epoch 冒烟 |
| `lamost_ft_yolo26n_50e` | LAMOST 普通 YOLO26n 微调 50 epoch 对照 |
| `lamost_gcema_smoke` | GCEMA + LAMOST 2 epoch 冒烟 |
| `lamost_gcema_v3_50e` | 早期 GCEMA + LAMOST 50 epoch（权重实际是 v1 结构，仅作对照） |
| `lamost_gcema_v3_fixed_smoke`、`lamost_gcema_v3_fixed_50e` | 修复为真正 GCEMA v3 的冒烟与正式模型；**最终 LAMOST 模型**是 `lamost_gcema_v3_fixed_50e` |

其余带 `check`/`smoke` 的目录为调试验证记录。完整列表以 `runs/train/` 实际目录为准。

---

## 五、`astro_system/` Django 系统

### 5.1 项目级文件

| 路径 | 作用 |
|---|---|
| `astro_system/manage.py` | Django 命令行入口：`runserver`、`migrate`、`test`、自定义 `manage.py <command>` |
| `astro_system/astro_system/settings.py` | Django 配置：INSTALLED_APPS、中间件、模板与上下文处理器、MySQL 数据库、`LANGUAGE_CODE=zh-hans`、`TIME_ZONE=Asia/Shanghai`、`MEDIA_URL/MEDIA_ROOT`、登录跳转、邮件后端（开发用 console backend） |
| `astro_system/astro_system/urls.py` | 根路由：`/admin/`、include `app.urls`、DEBUG 下静态托管 `MEDIA_URL` |
| `astro_system/astro_system/wsgi.py`、`asgi.py` | WSGI/ASGI 部署入口 |
| `astro_system/astro_system/__init__.py` | Django 项目包的包标记文件（空） |
| `astro_system/gcema.py` | 从 `astro_det/scripts/gcema2.py` 复制来的 **GCEMA v3**（`GCEMA` + `GCEMAWrapper`）。权重 pickle 中记录了类路径，必须保留 v3 结构，不能换成 v1/v2 类定义 |
| `astro_system/media/uploads/{original,processed,result}/YYYYMMDD/` | 系统运行时保存的原图、预处理图、检测叠加图；由 `DetectionRecord` 的 FileField 和 `MEDIA_ROOT` 管理 |

### 5.2 `astro_system/app/` 核心文件

| 文件 | 作用 |
|---|---|
| `app/models.py` | 6 个数据模型：`UserProfile`、`DetectionRecord`、`AlertItem`、`SystemConfig`、`OperationLog`、`ModelMeta`（字段见第六节） |
| `app/roles.py` | 统一角色判断 `get_role(user)` / `is_admin(user)`：超级用户/staff 视为 admin，否则取 `UserProfile.role` |
| `app/context_processors.py` | 模板上下文：`user_role`、`role_label`、`is_admin_role`、`is_analyst_role`，供导航与页面权限显示使用 |
| `app/forms.py` | `DetectionUploadForm` 上传表单：图像、检测域（自动/DeepSpace/LAMOST）、LAMOST 背景 sigma、饱和阈值、asinh k、是否去噪 |
| `app/views.py` | 分析员端视图：登录/登出、首页跳转、上传与检测执行、我的记录/全部记录列表、检测详情、告警确认、CSV/JSON 导出 |
| `app/views_admin.py` | 管理员端视图：用户管理（新建/改角色/停用启用/重置密码）、阈值与系统配置、模型激活切换、操作日志筛选、记录删除（含文件清理）；`admin_required` 做管理员校验，非管理员返回 403 |
| `app/urls.py` | 应用路由：`/login/ /logout/ / /upload/ /records/ /records/<pk>/ /records/<pk>/export/ /records/<pk>/delete/ /alerts/<pk>/confirm/ /manage/users/ /manage/configs/ /manage/models/ /manage/logs/` |
| `app/admin.py` | Django 自带 admin 后台的 6 个模型注册与列表字段配置（备用后台，自定义管理页在 `views_admin.py`） |
| `app/apps.py` | Django AppConfig |
| `app/tests.py` | **33 个自动化测试**：管理员页面权限、用户管理、配置校验、模型切换清缓存、记录权限/确认/导出/删除、邮件通知、上传异常、检测流程等 |
| `app/migrations/0001_initial.py` | 首次迁移生成的数据库表结构 |
| `app/__init__.py`、`app/services/__init__.py`、`app/management/__init__.py`、`commands/__init__.py`、`migrations/__init__.py` | Python 包标记（空文件） |

### 5.3 `astro_system/app/services/` 服务层

| 文件 | 作用 |
|---|---|
| `services/config.py` | 从 `SystemConfig` 表读取配置的封装：`get_config / get_float / get_int / get_bool / get_str`，带 `_DEFAULTS` 兜底 |
| `services/domain.py` | 启发式域识别 `detect_domain(image_path)`：按全图 RGB 均值和通道差判断 `deepspace`（暗背景）/ `lamost`（灰亮背景）/ `unknown`（中间亮度无色差），返回判定原因 info 供记录与调试 |
| `services/preprocess.py` | `preprocess_lamost(gray, bg_sigma, denoise, sat_thresh, asinh_k)`：与训练端一致的 LAMOST 预处理（饱和抑制、背景减除、3×3 去噪、正残差 asinh 拉伸） |
| `services/model_loader.py` | 模型加载与缓存：读取域的 active `ModelMeta` → `YOLO(weights_path)`；线程锁 + `_MODEL_CACHE` 懒加载；把 `gcema2` 模块别名到 `gcema`，兼容 DeepSpace 权重中保存的 `gcema2.GCEMAWrapper`；`clear_model_cache()` 清缓存并 `torch.cuda.empty_cache()` |
| `services/detector.py` | **检测主流水线**：原始图 → 域识别（可人工指定）→ LAMOST 预处理与保存 → 加载域模型 → `predict`（imgsz 取 SystemConfig 的 `deepspace_imgsz`/`lamost_imgsz`，默认回退 meta.imgsz）→ 计算每个目标的 SNR/size_px/contrast/is_weak → 按 `*_conf_watch/alert/severe` 分三级 → 画框叠加图 → 写 `DetectionRecord` 和 `AlertItem` → 调用可选邮件通知。`create_detection_from_path()` 供测试命令/批处理调用 |
| `services/notify.py` | 可选邮件通知：`email_enabled=true`、有告警、`email_only_severe=true` 时仅 severe 才发送；收件人为启用且有邮箱的管理员；发送结果写 `OperationLog`（`email_notify`）；SMTP 失败只记失败日志，不阻塞检测 |
| `services/oplog.py` | `write_log()`：写 `OperationLog`，自动记录操作人、IP（X-Forwarded-For 或 REMOTE_ADDR）、结果、详情；写日志异常静默，不影响主流程 |

### 5.4 `astro_system/app/management/commands/` 管理命令

| 命令文件 | 命令 | 作用 |
|---|---|---|
| `init_system.py` | `python manage.py init_system` | 初始化演示账号（admin/analyst）、18 项 `SystemConfig`（阈值、imgsz、域识别阈值、LAMOST 预处理、邮件开关、上传上限）、两个域的最终 `ModelMeta`；可重复执行，按 domain 更新默认模型并把同域其他模型停用 |
| `check_models.py` | `python manage.py check_models` | 加载两个域的 active 模型并各取一张测试图推理，打印权重路径、imgsz、框数、耗时，验证 Django 进程能加载 GCEMA 权重 |
| `diagnose_image.py` | `python manage.py diagnose_image <image> [--domain deepspace/lamost] [--out path]` | 单图诊断：打印尺寸/均值/方差、自动域识别 info、LAMOST 预处理前后统计、模型名/imgsz、前 10 个框的置信度，并输出诊断叠加图（黄=低于 watch，绿=≥ watch） |
| `test_detect_pipeline.py` | `python manage.py test_detect_pipeline` | 端到端冒烟：取一张 DeepSpace test + 一张 LAMOST 原始 PNG 走完整检测流水线，打印 domain/model/status/告警数/耗时及落盘文件 |
| `inspect_gcema.py` | `python manage.py inspect_gcema` | `torch.load` 两个 active 权重，检查 `GCEMAWrapper` 的模块名、子模块列表与属性，用于辨别权重是 GCEMA v1 还是 v3 |

### 5.5 模板文件 `astro_system/app/templates/app/`

| 模板 | 作用 |
|---|---|
| `base.html` | 公共布局：顶部导航（按角色显示分析员/管理员菜单）、CSS、角色标识、退出登录、全局消息提示 |
| `login.html` | 登录页：用户名/密码表单与错误提示 |
| `upload.html` | 分析员上传检测页：图像、检测域、LAMOST 预处理参数、表单错误提示 |
| `record_list.html` | 检测记录列表：按域/状态/最高等级筛选；分析员只看自己的记录、管理员看全部；管理员有删除按钮 |
| `record_detail.html` | 检测详情：原图/预处理图/叠加图、阈值与模型信息、告警表格、备注确认、导出 CSV/JSON、管理员删除 |
| `manage_users.html` | 管理员：用户列表、新建用户、设置角色、启用/停用、重置密码 |
| `manage_configs.html` | 管理员：阈值与系统配置编辑（三级阈值、imgsz、域识别、预处理、邮件、上传上限） |
| `manage_models.html` | 管理员：模型元信息列表、权重存在检查、启用/停用切换（同域只启用一个） |
| `manage_logs.html` | 管理员：操作日志筛选（动作/结果/关键字）与列表（最多显示最近 300 条，显示总数） |

### 5.6 主要 URL 与权限

| URL | 视图 | 说明 |
|---|---|---|
| `/login/`、`/logout/` | `views.login_view` / `logout_view` | 登录、登出，操作写入日志 |
| `/` | `views.home_view` | 分析员 → `/upload/`，管理员 → `/records/` |
| `/upload/` | `views.upload_view` | 上传并执行检测；校验扩展名、大小；任何异常落成失败记录 |
| `/records/` | `views.record_list_view` | 记录列表；分析员只查自己的，管理员全部 |
| `/records/<pk>/` | `views.record_detail_view` | 记录详情（他人记录 403） |
| `/records/<pk>/export/?format=csv\|json` | `views.record_export_view` | 导出 CSV（UTF-8 BOM）或 JSON，写操作日志 |
| `/records/<pk>/delete/` | `views_admin.record_delete_view` | 仅 POST + 管理员；删记录、告警关联和三个图像文件 |
| `/alerts/<pk>/confirm/` | `views.alert_confirm_view` | 分析员确认自己的告警或管理员确认；记录确认人、时间、备注 |
| `/manage/users/`、`/manage/configs/`、`/manage/models/`、`/manage/logs/` | `views_admin.*` | 管理员后台；分析员访问返回 403，未登录跳转登录页 |
| `/admin/` | Django admin | Django 自带后台，可编辑全部模型字段（备用） |
| `/media/...` | DEBUG 静态服务 | 原图、预处理图、结果图展示 |

---

## 六、数据库模型与系统业务流程

### 6.1 六个模型

| 模型 | 关键字段 | 作用 |
|---|---|---|
| `UserProfile` | `user`（OneToOne）、`role`（analyst/admin）、`email`、`created_at` | 扩展 Django User 的角色与通知邮箱 |
| `DetectionRecord` | `user`、`original_image/processed_image/result_image`、`domain/domain_auto/domain_overridden`、`model_name/model_version/imgsz`、`preprocess_params`、`conf_watch/conf_alert/conf_severe`、`status`（success/failed/invalid）、`error_message`、`elapsed_ms`、`n_objects/n_alerts/max_level`、`created_at` | 一次检测的完整快照 |
| `AlertItem` | `record`（FK，级联删除）、`bbox_x1..y2`、`confidence`、`snr`、`size_px`、`contrast`、`is_weak`、`level`（watch/alert/severe）、`is_confirmed`、`confirmed_by`、`confirmed_at`、`remark`、`created_at` | 每个目标级告警及其人工确认信息 |
| `SystemConfig` | `key`（唯一）、`value`、`description`、`updated_at`、`updated_by` | 可在线调整的阈值与系统参数（18 个 key） |
| `OperationLog` | `user`、`action`、`target_type/target_id`、`detail`、`ip_address`、`result`、`created_at` | 登录、上传、检测、导出、告警确认、用户/配置/模型管理、邮件通知等审计日志 |
| `ModelMeta` | `name`（唯一）、`domain`、`weights_path`、`imgsz`、`params_m`、`gflops`、`metrics`（JSON）、`description`、`is_active`、`created_at` | 每个域启用哪个模型、权重路径、指标摘要；同域只能有一个 active |

### 6.2 分析员使用流程

1. 打开 `/login/` 登录（或由管理员创建账号），登录成功后按角色跳转。
2. 进入 `/upload/`，选择图片（`.jpg/.jpeg/.png/.bmp/.tif/.tiff/.fits/.fit`，大小不超过 `max_upload_mb`，默认 20MB），可手动指定检测域（不指定则自动识别），并按需设置 LAMOST 预处理参数。
3. 系统保存原图 → `execute_detection`：
   - 域识别：暗背景 → `deepspace`；灰亮近灰度 → `lamost`；中间值 → `unknown`（可手动指定）。
   - `lamost`：图像经预处理保存为 processed_image，再送 1024 模型。
   - 模型预测：置信度 ≥ `conf_watch` 的框进入告警计算；每个框算 SNR、size_px、contrast、is_weak；按阈值分 `watch / alert / severe`；画等级着色框并保存 result_image。
   - 写 `DetectionRecord` + `AlertItem`；如果开启邮件且满足条件则通知管理员。
4. 跳转 `/records/<id>/` 查看原图、预处理图、叠加图、告警明细；可填写备注确认告警、导出 CSV/JSON。
5. 分析员在 `/records/` 只能看到自己的记录。

### 6.3 管理员使用流程

- `/records/`：全部记录、筛选、查看详情、删除记录（会同时删除原图/预处理图/结果图文件和告警）。
- `/manage/users/`：创建用户（选择角色）、角色切换、启用/停用、重置密码；不能停用当前登录账号或超级管理员，不能把当前管理员降级。
- `/manage/configs/`：修改三级阈值、imgsz、域识别阈值、LAMOST 预处理参数、邮件开关、上传上限。保存前整组校验：阈值需 0≤watch≤alert≤severe≤1，imgsz 为 32 的倍数，亮度 low<high，否则全部不保存并提示。
- `/manage/models/`：查看模型信息与权重是否存在，切换同域 active 模型；权重不存在时不允许启用；切换后立即清模型缓存。
- `/manage/logs/`：按动作、结果、用户名/详情关键字筛选操作日志。

### 6.4 告警与邮件

- 默认阈值（`init_system`）：LAMOST watch=0.20 / alert=0.30 / severe=0.50；DeepSpace watch=0.25 / alert=0.30 / severe=0.50；可在 `/manage/configs/` 调整。
- `SystemConfig` 中的 `email_enabled`（默认 false）、`email_only_severe`（默认 true）控制邮件通知；开发环境 `EMAIL_BACKEND` 为 console backend，邮件会打印到运行终端；要发真实邮件需改 settings 的 EMAIL_BACKEND / EMAIL_HOST 等配置。
- 每次检测的阈值快照、域识别结果、模型名、预处理参数都会存入 `DetectionRecord`，因此修改配置不会影响历史记录。

### 6.5 域识别与模型切换要点

- `domain_brightness_low=60`：均值 < 60 判为 `deepspace`（即使色差小）。
- 均值 > `domain_brightness_high=100`：判为 `lamost`。
- 中间亮度看 `domain_rgb_diff_thresh=8.0`：有明显色差 → deepspace，否则 unknown。
- 需要人工强制域时，用上传页的“检测域”下拉框，或 `diagnose_image --domain ...`。
- 两个域的权重都由 `ModelMeta` 管理；系统启动前 `init_system` 会指向最终权重：
  - DeepSpace → `astro_det/runs/train/yolo26n_gcema_v3_p34_baseline/weights/best.pt`（imgsz 640）
  - LAMOST → `astro_det/runs/train/lamost_gcema_v3_fixed_50e/weights/best.pt`（imgsz 1024）
- 实际推理 imgsz 优先读 `SystemConfig` 的 `deepspace_imgsz=640` / `lamost_imgsz=1024`；`ModelMeta.imgsz` 只作缺省回退/元信息展示。

---

## 七、关键实验结果摘要

以下数字来自 `docs/experiment_log.csv` 与 `runs/eval/`，完整表格以这些原始文件为准。

| 实验 | 数据集/口径 | P | R | mAP50 | mAP50-95 | FDR |
|---|---|---:|---:|---:|---:|---:|
| YOLO26n baseline | DeepSpace test，conf≥0.25，IoU=0.5 | 0.7101 | 0.6093 | 0.6802 | 0.4675 | 0.2899 |
| YOLOv8n baseline | DeepSpace test | — | — | 0.6385 | 0.4364 | — |
| YOLOv8s baseline | DeepSpace test | — | — | 0.6173 | 0.4182 | — |
| RT-DETR-L baseline | DeepSpace test | 0.3416 | 0.6861 | 0.6149 | 0.4247 | 0.6584 |
| GCEMA v3（最终 DeepSpace） | DeepSpace test | 0.7236 | 0.5943 | 0.6571 | 0.4640 | 0.2764 |
| YOLO26n 普通微调 | LAMOST pre test，1024 | 0.8639 | 0.6392 | 0.6938 | 0.4593 | 0.1361 |
| GCEMA v3 + LAMOST 微调（最终 LAMOST） | LAMOST pre test，1024 | 0.8884 | 0.6519 | 0.7016 | 0.4842 | 0.1116 |

- DeepSpace 上 GCEMA v3 的 P、FDR 优于基线，但 mAP50 略低于基线，定位是**低虚警版本**；其最佳 F1 工作点为 conf≈0.30（F1 0.6577，FDR 0.2245，基线为 0.2547）。
- DeepSpace 模型零样本迁移到 LAMOST：mAP≈0、Recall≈0，模型输出很多大框；单独做背景预处理仍为 0。用 LAMOST 预处理数据 + 1024 微调后恢复；GCEMA v3 微调相对普通微调在 P/R/mAP/FDR 上继续提升，最佳 F1=0.7525@conf=0.30。
- LAMOST 训练/推理建议 `imgsz=1024、batch=8`；`batch=16` 在 8GB 显存上风险大。

---

## 八、测试与常见问题

### 8.1 自动化测试

```powershell
cd astro_system
python manage.py test app
```

`app/tests.py` 使用 Django 临时测试数据库与临时 MEDIA_ROOT，不会动真实检测记录。覆盖范围包括：
管理员页面权限（200/403/登录跳转）、用户创建/角色/停用/密码重置、配置校验（阈值顺序、imgsz 等）、模型切换清缓存、记录详情权限、告警确认、CSV/JSON 导出、管理员删除记录及文件、邮件通知（成功/跳过/失败日志）、上传成功/非法扩展名/超大文件、检测流程（假模型，验证 imgsz 取配置、调用通知、通知异常不影响检测）、域识别与预处理冒烟。

其他自检：

```powershell
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py check_models
```

### 8.2 常见问题

- **`No module named gcema2` / `GCEMA has no attribute local_fuse`**：最终权重保存时模块名可能是 `gcema2`，`model_loader.py` 已把 `gcema2` 别名到 `gcema`（v3）；`astro_system/gcema.py` 必须是 v3（有 `local_fuse`、`spatial_conv`、`channel_conv`）。v1/v2 权重不要用于最终加载。
- **换电脑后模型文件找不到 / 数据路径错误**：检查 `astro_system/astro_system/settings.py` 的 `DATABASES` 和 `MEDIA_ROOT`，以及 `astro_det/configs/*.yaml` 中的 `path:`（当前是开发机绝对路径）；运行 `init_system` 会按当前目录重写 `ModelMeta.weights_path`。
- **模型管理里启用了别的模型但预测没变**：确认权重文件存在，切换动作会调用 `clear_model_cache()`；若直接改数据库（绕过管理页）需重启服务或手动清缓存。
- **改阈值后新检测不生效**：先确认是在 `/manage/configs/` 保存成功并通过校验；`DetectionRecord` 保存的是检测当时的阈值快照，旧记录不会变。
- **LAMOST 检测不走预处理**：只有 `domain == lamost` 才做预处理；如果自动识别成 unknown 或 deepspace，请用上传页手动选择 LAMOST 域，或检查 `domain_brightness_low/high` 配置。
- **上传 FITS**：后缀白名单虽然包含 `.fits/.fit`，但当前域识别、预处理和 Ultralytics 推理都通过 `cv2.imread` 读取，没有实现 FITS 专用解码，上传后通常会检测失败；目前请使用 JPG/PNG 等常规图片，后续可在 `domain.py` / `preprocess.py` 前增加 FITS 读取与图像转换层。
- **默认账号与密码**：`init_system.py` 中的 admin / analyst 仅为本地演示；若要上线，请改密码和 DB/SECRET_KEY，并把 `DEBUG` 改为 `False`。
- **早期 `lamost_gcema_v3_50e` 与 `lamost_gcema_v3_fixed_50e` 的区别**：前者训练时权重实例化成了 v1 结构（149 层、2.48M），后者修复后是真正 v3（135 层、2.492M、5.8 GFLOPs）。当前 `ModelMeta` 指向 `fixed`。

---

## 九、许可证

见根目录 `LICENSE`。
